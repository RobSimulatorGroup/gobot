/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/editor/scene_authoring.hpp"

#include "gobot/core/config/project_setting.hpp"
#include "gobot/core/io/resource_loader.hpp"
#include "gobot/core/io/scene_document_migration.hpp"
#include "gobot/editor/editor_viewport_renderer.hpp"
#include "gobot/physics/physics_scene_compiler.hpp"
#include "gobot/scene/attachment_pad_3d.hpp"
#include "gobot/scene/camera_3d.hpp"
#include "gobot/scene/collision_shape_3d.hpp"
#include "gobot/scene/joint_3d.hpp"
#include "gobot/scene/link_3d.hpp"
#include "gobot/scene/node.hpp"
#include "gobot/scene/node_3d.hpp"
#include "gobot/scene/node_path.hpp"
#include "gobot/scene/resources/packed_scene.hpp"
#include "gobot/scene/rigid_body_3d.hpp"
#include "gobot/scene/robot_3d.hpp"
#include "gobot/scene/sensor_3d.hpp"
#include "gobot/scene/terrain_3d.hpp"

#include "imgui.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <queue>
#include <unordered_map>
#include <unordered_set>

namespace gobot {
namespace {

struct CachedSceneAssetEntry {
    bool has_mtime{false};
    std::filesystem::file_time_type mtime{};
    std::uintmax_t file_size{0};
    SceneAssetSummary summary;
};

std::mutex g_asset_cache_mutex;
std::unordered_map<std::string, CachedSceneAssetEntry> g_asset_cache;

std::string NormalizeScenePath(const std::string& raw_path) {
    if (raw_path.empty()) {
        return {};
    }
    if (ProjectSettings::HasInstance()) {
        if (auto* settings = ProjectSettings::GetInstance(); settings != nullptr) {
            return settings->LocalizePath(raw_path);
        }
    }
    return raw_path;
}

std::string ResolveGlobalScenePath(const std::string& raw_path) {
    if (raw_path.empty()) {
        return {};
    }
    if (ProjectSettings::HasInstance()) {
        if (auto* settings = ProjectSettings::GetInstance(); settings != nullptr) {
            return settings->GlobalizePath(raw_path);
        }
    }
    return raw_path;
}

std::string ExtractFilename(const std::string& path) {
    const std::size_t slash = path.find_last_of("/\\");
    if (slash == std::string::npos || slash + 1 >= path.size()) {
        return path;
    }
    return path.substr(slash + 1);
}

bool HasJscnExtension(const std::filesystem::path& path) {
    std::string ext = path.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return ext == ".jscn";
}

bool SubtreeContainsJoint3D(const Node* node) {
    if (node == nullptr) {
        return false;
    }
    if (Object::PointerCastTo<Joint3D>(node) != nullptr) {
        return true;
    }
    for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
        if (SubtreeContainsJoint3D(node->GetChild(static_cast<int>(i)))) {
            return true;
        }
    }
    return false;
}

void CollectRobotStructure(const Node* node,
                           const Robot3D* root_robot,
                           bool under_joint,
                           std::vector<const Link3D*>* all_links,
                           std::vector<const Link3D*>* top_level_links,
                           std::vector<const Joint3D*>* all_joints) {
    if (node == nullptr) {
        return;
    }
    if (node != root_robot) {
        if (Object::PointerCastTo<RigidBody3D>(node) != nullptr) {
            return;
        }
        if (const auto* sub_robot = Object::PointerCastTo<Robot3D>(node);
            sub_robot != nullptr && !sub_robot->IsMountedSubRobot()) {
            return;
        }
    }

    if (const auto* link = Object::PointerCastTo<Link3D>(node)) {
        all_links->push_back(link);
        if (!under_joint) {
            top_level_links->push_back(link);
        }
    }
    bool next_under_joint = under_joint;
    if (const auto* joint = Object::PointerCastTo<Joint3D>(node)) {
        all_joints->push_back(joint);
        next_under_joint = true;
    }

    for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
        CollectRobotStructure(node->GetChild(static_cast<int>(i)),
                              root_robot,
                              next_under_joint,
                              all_links,
                              top_level_links,
                              all_joints);
    }
}

void AnalyzeRobotRootLinks(const Robot3D* robot, SceneAssetSummary* summary) {
    if (robot == nullptr || summary == nullptr) {
        return;
    }
    std::vector<const Link3D*> all_links;
    std::vector<const Link3D*> top_level_links;
    std::vector<const Joint3D*> all_joints;
    CollectRobotStructure(robot, robot, false, &all_links, &top_level_links, &all_joints);

    summary->link_count = all_links.size();
    summary->joint_count = all_joints.size();

    std::unordered_set<std::string> driven_child_links;
    for (const Joint3D* joint : all_joints) {
        if (!joint->GetChildLink().empty()) {
            driven_child_links.insert(joint->GetChildLink());
        }
    }

    std::vector<const Link3D*> root_candidates;
    for (const Link3D* link : top_level_links) {
        if (!driven_child_links.contains(link->GetName())) {
            root_candidates.push_back(link);
        }
    }

    // Match PhysicsSceneCompiler's VirtualRoot normalization: a single VirtualRoot link
    // connected via a single Fixed/Floating dummy joint to one physical root Link3D.
    if (root_candidates.size() == 1 && root_candidates.front()->GetName() == "VirtualRoot") {
        const Link3D* vr = root_candidates.front();
        const Joint3D* dummy_joint = nullptr;
        std::size_t direct_joint_count = 0;
        for (std::size_t i = 0; i < vr->GetChildCount(); ++i) {
            if (const auto* j = Object::PointerCastTo<Joint3D>(vr->GetChild(static_cast<int>(i)))) {
                ++direct_joint_count;
                dummy_joint = j;
            }
        }
        if (direct_joint_count == 1 && dummy_joint != nullptr &&
            (dummy_joint->GetJointType() == JointType::Fixed ||
             dummy_joint->GetJointType() == JointType::Floating)) {
            if (!dummy_joint->GetChildLink().empty()) {
                summary->root_physical_link_count = 1;
                summary->single_root_link_name = dummy_joint->GetChildLink();
                return;
            }
            for (std::size_t i = 0; i < dummy_joint->GetChildCount(); ++i) {
                if (const auto* child_link =
                            Object::PointerCastTo<Link3D>(dummy_joint->GetChild(static_cast<int>(i)))) {
                    summary->root_physical_link_count = 1;
                    summary->single_root_link_name = child_link->GetName();
                    return;
                }
            }
        }
    }

    summary->root_physical_link_count = root_candidates.size();
    if (root_candidates.size() == 1) {
        summary->single_root_link_name = root_candidates.front()->GetName();
    }
}

void InspectJointDirectChildren(const Joint3D* joint,
                                const Robot3D** out_mounted_robot,
                                const Link3D** out_direct_link,
                                const Joint3D** out_direct_joint = nullptr) {
    if (out_mounted_robot != nullptr) {
        *out_mounted_robot = nullptr;
    }
    if (out_direct_link != nullptr) {
        *out_direct_link = nullptr;
    }
    if (out_direct_joint != nullptr) {
        *out_direct_joint = nullptr;
    }
    if (joint == nullptr) {
        return;
    }
    for (std::size_t i = 0; i < joint->GetChildCount(); ++i) {
        const Node* child = joint->GetChild(static_cast<int>(i));
        if (child == nullptr) {
            continue;
        }
        if (const auto* sub_robot = Object::PointerCastTo<Robot3D>(child)) {
            if (out_mounted_robot != nullptr && *out_mounted_robot == nullptr) {
                *out_mounted_robot = sub_robot;
            }
        } else if (const auto* link = Object::PointerCastTo<Link3D>(child)) {
            if (out_direct_link != nullptr && *out_direct_link == nullptr) {
                *out_direct_link = link;
            }
        } else if (const auto* child_joint = Object::PointerCastTo<Joint3D>(child)) {
            if (out_direct_joint != nullptr && *out_direct_joint == nullptr) {
                *out_direct_joint = child_joint;
            }
        }
    }
}

bool ValidateRobotMountCompatibility(const SceneAssetSummary& asset,
                                     const Joint3D* mount_joint,
                                     const Node* ignore_existing_child,
                                     std::string* out_error,
                                     bool* out_update_child_link,
                                     std::string* out_resolved_child_link) {
    if (out_update_child_link != nullptr) {
        *out_update_child_link = false;
    }
    if (out_resolved_child_link != nullptr) {
        out_resolved_child_link->clear();
    }
    if (mount_joint == nullptr || !asset.root_is_robot3d) {
        return true;
    }

    for (std::size_t i = 0; i < mount_joint->GetChildCount(); ++i) {
        const Node* child = mount_joint->GetChild(static_cast<int>(i));
        if (child == nullptr || child == ignore_existing_child) {
            continue;
        }
        if (const auto* existing_robot = Object::PointerCastTo<Robot3D>(child)) {
            if (out_error != nullptr) {
                *out_error = "Joint3D '" + mount_joint->GetName() + "' already mounts '" +
                             existing_robot->GetName() +
                             "'; use Replace Scene Instance in Inspector or remove it first.";
            }
            return false;
        }
        if (const auto* existing_link = Object::PointerCastTo<Link3D>(child)) {
            if (out_error != nullptr) {
                *out_error = "Joint3D '" + mount_joint->GetName() + "' already drives Link3D '" +
                             existing_link->GetName() +
                             "'; mount sub-robots on an unoccupied terminal Joint3D.";
            }
            return false;
        }
        if (const auto* existing_joint = Object::PointerCastTo<Joint3D>(child)) {
            if (out_error != nullptr) {
                *out_error = "Joint3D '" + mount_joint->GetName() +
                             "' is part of a multi-joint chain (drives child Joint3D '" +
                             existing_joint->GetName() +
                             "'); mount sub-robots on an unoccupied terminal Joint3D.";
            }
            return false;
        }
    }

    if (asset.root_physical_link_count != 1) {
        if (out_error != nullptr) {
            *out_error = "Mounted Robot3D '" + asset.file_name +
                         "' must have exactly one root Link3D (found " +
                         std::to_string(asset.root_physical_link_count) + ").";
        }
        return false;
    }

    const std::string& authored_child_link = mount_joint->GetChildLink();
    if (!authored_child_link.empty() && !asset.single_root_link_name.empty() &&
        authored_child_link != asset.single_root_link_name) {
        if (out_update_child_link != nullptr) {
            *out_update_child_link = true;
        }
        if (out_resolved_child_link != nullptr) {
            *out_resolved_child_link = asset.single_root_link_name;
        }
    }
    return true;
}

void CollectMountJointCandidatesRecursive(const Node* node,
                                          std::vector<SceneMountCandidate>* out_candidates) {
    if (node == nullptr || out_candidates == nullptr) {
        return;
    }
    if (const auto* joint = Object::PointerCastTo<Joint3D>(node)) {
        const Robot3D* owning_robot = Robot3D::FindOwningRobot(joint);
        if (owning_robot != nullptr) {
            const Robot3D* mounted_robot = nullptr;
            const Link3D* direct_link = nullptr;
            const Joint3D* direct_joint = nullptr;
            InspectJointDirectChildren(joint, &mounted_robot, &direct_link, &direct_joint);
            // Eligible mount sockets are terminal Joint3D nodes inside a robot
            // (neither driving a direct Link3D nor chained to a child Joint3D in a multi-joint body).
            if (direct_link == nullptr && direct_joint == nullptr) {
                SceneMountCandidate cand;
                cand.joint_id = joint->GetInstanceId();
                cand.joint_name = joint->GetName();
                cand.owning_robot_name = owning_robot->GetName();
                cand.world_transform = joint->GetGlobalTransform();
                cand.world_position = cand.world_transform.translation();
                cand.occupied_by_mounted_robot = (mounted_robot != nullptr);
                if (mounted_robot != nullptr) {
                    cand.mounted_robot_id = mounted_robot->GetInstanceId();
                    cand.mounted_robot_name = mounted_robot->GetName();
                }
                cand.motion_locked = joint->IsMotionEditLocked() || !joint->CanEditChildren(nullptr);
                out_candidates->push_back(std::move(cand));
            }
        }
    }
    for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
        CollectMountJointCandidatesRecursive(node->GetChild(static_cast<int>(i)), out_candidates);
    }
}

void CollectInstanceOverrideDiagnosticsRecursive(const Node* node,
                                                 const Node* scene_root,
                                                 SceneAssemblyReport* report) {
    if (node == nullptr || report == nullptr) {
        return;
    }
    if (node->GetSceneInstance().IsValid() && !Node::IsInheritedSceneInstanceNode(node, scene_root)) {
        const std::string node_path =
                (scene_root != nullptr && node != scene_root)
                        ? static_cast<std::string>(scene_root->GetPathTo(node))
                        : node->GetName();
        for (const PropertyOverride& entry : node->GetPropertyOverrides()) {
            if (entry.status == PropertyOverrideStatus::Unresolved) {
                ++report->warning_count;
                report->diagnostics.push_back({
                        false,
                        node_path,
                        "Unresolved override '" + static_cast<std::string>(entry.target) + ":" +
                                entry.property + "' on scene instance '" + node->GetName() + "'."});
            } else if (entry.status == PropertyOverrideStatus::Rejected) {
                ++report->warning_count;
                report->diagnostics.push_back({
                        false,
                        node_path,
                        "Rejected override '" + static_cast<std::string>(entry.target) + ":" +
                                entry.property + "' on scene instance '" + node->GetName() + "'."});
            }
        }
        for (const UnresolvedInstanceAttachment& attachment : node->GetUnresolvedInstanceAttachments()) {
            ++report->warning_count;
            report->diagnostics.push_back({
                    false,
                    node_path,
                    "Unresolved local attachment '" + attachment.node_name + "' (parent '" +
                            static_cast<std::string>(attachment.parent_subpath) +
                            "') on scene instance '" + node->GetName() + "'."});
        }
    }
    for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
        CollectInstanceOverrideDiagnosticsRecursive(node->GetChild(static_cast<int>(i)), scene_root, report);
    }
}

void CollectLocalChildrenInsideInstance(const Node* node,
                                        const Node* instance_root,
                                        std::vector<std::string>* out_paths) {
    if (node == nullptr || instance_root == nullptr || out_paths == nullptr) {
        return;
    }
    for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
        const Node* child = node->GetChild(static_cast<int>(i));
        if (child == nullptr) {
            continue;
        }
        if (!child->IsInheritedFromSceneInstance()) {
            const std::string rel_path = static_cast<std::string>(instance_root->GetPathTo(child));
            out_paths->push_back(rel_path.empty() ? child->GetName() : rel_path);
            continue;
        }
        CollectLocalChildrenInsideInstance(child, instance_root, out_paths);
    }
}

} // namespace

SceneAssetSummary SceneAuthoring::InspectSceneAsset(const std::string& scene_path) {
    SceneAssetSummary summary;
    const std::string normalized = NormalizeScenePath(scene_path);
    summary.normalized_path = normalized;
    summary.file_name = ExtractFilename(normalized);
    if (normalized.empty()) {
        summary.error_message = "Scene path is empty.";
        return summary;
    }

    const std::string global_path = ResolveGlobalScenePath(normalized);
    bool has_file_stat = false;
    std::filesystem::file_time_type mtime{};
    std::uintmax_t file_size = 0;
    {
        std::error_code ec;
        if (!global_path.empty() && std::filesystem::is_regular_file(global_path, ec)) {
            mtime = std::filesystem::last_write_time(global_path, ec);
            if (!ec) {
                file_size = std::filesystem::file_size(global_path, ec);
                has_file_stat = !ec;
            }
        }
    }

    {
        std::lock_guard<std::mutex> lock(g_asset_cache_mutex);
        if (const auto it = g_asset_cache.find(normalized); it != g_asset_cache.end()) {
            if (it->second.has_mtime == has_file_stat &&
                (!has_file_stat || (it->second.mtime == mtime && it->second.file_size == file_size))) {
                return it->second.summary;
            }
        }
    }

    Ref<Resource> resource =
            ResourceLoader::Load(normalized, "PackedScene", ResourceFormatLoader::CacheMode::Reuse);
    Ref<PackedScene> packed_scene = dynamic_pointer_cast<PackedScene>(resource);
    if (!packed_scene.IsValid()) {
        summary.error_message = "Cannot load '" + summary.file_name + "' as a PackedScene.";
        return summary;
    }

    Node* probe_root = packed_scene->InstantiateDeferred(nullptr);
    if (probe_root == nullptr) {
        summary.error_message = "Cannot instantiate scene '" + summary.file_name + "'.";
        return summary;
    }

    summary.valid = true;
    summary.root_name = probe_root->GetName();
    summary.root_type_name = probe_root->GetType().get_name().data();

    if (auto* root_3d = Object::PointerCastTo<Node3D>(probe_root)) {
        summary.root_is_node3d = true;
        summary.root_default_local_transform = root_3d->GetTransform();
        // Reset root transform to identity while collecting local-space bounds and preview meshes.
        root_3d->SetTransform(Affine3::Identity());
    }

    if (auto* robot = Object::PointerCastTo<Robot3D>(probe_root)) {
        summary.root_is_robot3d = true;
        summary.has_articulated_joints = SubtreeContainsJoint3D(robot);
        AnalyzeRobotRootLinks(robot, &summary);
    } else {
        summary.has_articulated_joints = SubtreeContainsJoint3D(probe_root);
    }

    SceneRenderItems render_items = CollectSceneRenderItems(probe_root);
    bool has_bounds = false;
    Vector3 local_min = Vector3::Constant(std::numeric_limits<RealType>::max());
    Vector3 local_max = Vector3::Constant(std::numeric_limits<RealType>::lowest());
    for (const VisualMeshRenderItem& item : render_items.visual_meshes) {
        if (!item.world_bounds.IsValid()) {
            continue;
        }
        has_bounds = true;
        local_min = local_min.cwiseMin(item.world_bounds.GetMin());
        local_max = local_max.cwiseMax(item.world_bounds.GetMax());
    }
    if (has_bounds && local_min.allFinite() && local_max.allFinite()) {
        summary.has_local_bounds = true;
        summary.local_bounds_min = local_min;
        summary.local_bounds_max = local_max;
    }

    summary.preview_meshes = std::move(render_items.visual_meshes);

    Object::Delete(probe_root);

    {
        std::lock_guard<std::mutex> lock(g_asset_cache_mutex);
        g_asset_cache[normalized] = CachedSceneAssetEntry{has_file_stat, mtime, file_size, summary};
    }
    return summary;
}

void SceneAuthoring::InvalidateAssetCache() {
    std::lock_guard<std::mutex> lock(g_asset_cache_mutex);
    g_asset_cache.clear();
}

SceneDropValidation SceneAuthoring::InspectSceneResourceDrop(
        const std::string& scene_path,
        const Node* target_parent,
        const Node* edited_scene_root,
        const std::string& owner_scene_path,
        bool is_read_only) {
    SceneDropValidation out;
    if (is_read_only) {
        out.reason = "Scene is read-only while Play Mode is active.";
        return out;
    }
    if (edited_scene_root == nullptr) {
        out.reason = "No active edited scene.";
        return out;
    }

    const Node* parent = target_parent != nullptr ? target_parent : edited_scene_root;
    if (parent->IsDeletedInUndo() || (parent != edited_scene_root && !edited_scene_root->IsAncestorOf(parent))) {
        out.reason = "Drop target is not part of the active edited scene.";
        return out;
    }
    out.target_parent_id = parent->GetInstanceId();
    out.target_parent_name = parent->GetName();

    const SceneAssetSummary asset = InspectSceneAsset(scene_path);
    if (!asset.valid) {
        out.reason = asset.error_message;
        return out;
    }

    Ref<Resource> resource =
            ResourceLoader::Load(asset.normalized_path, "PackedScene", ResourceFormatLoader::CacheMode::Reuse);
    Ref<PackedScene> packed_scene = dynamic_pointer_cast<PackedScene>(resource);
    if (!packed_scene.IsValid()) {
        out.reason = "Cannot load '" + asset.file_name + "' as a PackedScene.";
        return out;
    }
    if (packed_scene->GetPath().empty()) {
        packed_scene->SetPath(asset.normalized_path, false);
    }

    if (!owner_scene_path.empty()) {
        std::string cycle_chain;
        if (PackedScene::WouldCreateSceneDependencyCycle(owner_scene_path, packed_scene, &cycle_chain)) {
            out.reason = "Cyclic scene dependency detected (" + cycle_chain + ").";
            return out;
        }
    }

    // Validate CanEditChildren against a lightweight matching probe without firing scene hooks.
    std::string edit_error;
    bool can_edit = false;
    if (asset.has_articulated_joints || asset.root_is_robot3d) {
        Node* probe = packed_scene->InstantiateDeferred(nullptr);
        if (probe != nullptr) {
            can_edit = parent->CanEditChildren(probe, &edit_error);
            Object::Delete(probe);
        } else {
            edit_error = "Cannot instantiate '" + asset.file_name + "'.";
        }
    } else {
        const Node probe;
        can_edit = parent->CanEditChildren(&probe, &edit_error);
    }
    if (!can_edit) {
        out.reason = edit_error.empty()
                ? ("Cannot add child under '" + parent->GetName() + "'.")
                : edit_error;
        return out;
    }

    const auto* mount_joint = Object::PointerCastTo<Joint3D>(parent);
    const Robot3D* owning_robot = mount_joint != nullptr ? Robot3D::FindOwningRobot(mount_joint) : nullptr;
    if (mount_joint != nullptr && owning_robot != nullptr && asset.root_is_robot3d) {
        std::string mount_error;
        if (!ValidateRobotMountCompatibility(asset,
                                             mount_joint,
                                             nullptr,
                                             &mount_error,
                                             &out.update_mount_child_link,
                                             &out.resolved_mount_child_link)) {
            out.reason = mount_error;
            return out;
        }
        out.valid = true;
        out.action_kind = SceneDropActionKind::MountRobotOnJoint;
        out.summary = "Mount '" + asset.file_name + "' on Joint3D '" + mount_joint->GetName() + "'";
        if (out.update_mount_child_link) {
            out.advisory_warning = "Mount Joint3D '" + mount_joint->GetName() +
                                   "' child_link will be updated to '" +
                                   out.resolved_mount_child_link + "'.";
        }
        return out;
    }

    out.valid = true;
    out.action_kind = SceneDropActionKind::InstantiateUnderNode;
    out.summary = "Add '" + asset.file_name + "' under '" + parent->GetName() + "'";
    if (asset.root_is_robot3d &&
        (Object::PointerCastTo<Link3D>(parent) != nullptr ||
         Object::PointerCastTo<Robot3D>(parent) != nullptr)) {
        out.advisory_warning =
                "Robot3D under '" + parent->GetName() +
                "' creates an independent robot; drop onto a Joint3D to mount as an articulated sub-robot.";
    }
    return out;
}

std::vector<SceneMountCandidate> SceneAuthoring::CollectMountJointCandidates(const Node* scene_root) {
    std::vector<SceneMountCandidate> candidates;
    CollectMountJointCandidatesRecursive(scene_root, &candidates);
    return candidates;
}

ViewportSceneDropResult SceneAuthoring::ResolveViewportSceneDrop(
        const std::string& scene_path,
        Node* scene_root,
        const Camera3D* camera,
        const ImVec2& viewport_position,
        const ImVec2& viewport_size,
        const ImVec2& mouse_position,
        const EditorViewportRenderer* viewport_renderer,
        const std::string& owner_scene_path,
        bool is_read_only) {
    ViewportSceneDropResult result;
    result.asset = InspectSceneAsset(scene_path);
    if (!result.asset.valid) {
        result.validation.reason = result.asset.error_message;
        return result;
    }
    if (scene_root == nullptr || camera == nullptr) {
        result.validation.reason = "3D viewport is unavailable.";
        return result;
    }

    // 1. When dragging a Robot3D asset, check for proximity snap onto any terminal mount Joint3D.
    if (result.asset.root_is_robot3d) {
        result.mount_candidates = CollectMountJointCandidates(scene_root);
        const SceneMountCandidate* best_candidate = nullptr;
        float best_dist_sq = kViewportMountSnapRadiusPx * kViewportMountSnapRadiusPx;
        RealType best_cam_dist_sq = std::numeric_limits<RealType>::max();
        const Vector3 cam_pos = camera->GetGlobalPosition();

        for (const SceneMountCandidate& cand : result.mount_candidates) {
            ImVec2 screen{};
            if (!EditorViewportRenderer::ProjectWorldPoint(
                        camera, cand.world_position, viewport_position, viewport_size, &screen)) {
                continue;
            }
            const float dx = screen.x - mouse_position.x;
            const float dy = screen.y - mouse_position.y;
            const float dist_sq = dx * dx + dy * dy;
            if (dist_sq <= best_dist_sq) {
                const RealType cam_dist_sq = (cand.world_position - cam_pos).squaredNorm();
                if (best_candidate == nullptr || dist_sq < best_dist_sq - 4.0f ||
                    cam_dist_sq < best_cam_dist_sq) {
                    best_dist_sq = dist_sq;
                    best_cam_dist_sq = cam_dist_sq;
                    best_candidate = &cand;
                }
            }
        }

        if (best_candidate != nullptr) {
            auto* mount_joint = Object::PointerCastTo<Joint3D>(ObjectDB::GetInstance(best_candidate->joint_id));
            if (mount_joint != nullptr && !mount_joint->IsDeletedInUndo()) {
                result.snapped_to_mount_joint = true;
                result.placement_point = best_candidate->world_position;
                result.ghost_world_transform =
                        best_candidate->world_transform * result.asset.root_default_local_transform;

                // If the mount socket already holds an editable outermost scene instance, resolve as an
                // explicit ReplaceMountedInstance action validated by InspectReplaceSceneInstance!
                if (best_candidate->occupied_by_mounted_robot && best_candidate->mounted_robot_id.IsValid()) {
                    auto* mounted = Object::PointerCastTo<Robot3D>(
                            ObjectDB::GetInstance(best_candidate->mounted_robot_id));
                    if (mounted != nullptr && !mounted->IsDeletedInUndo() &&
                        mounted->GetSceneInstance().IsValid() &&
                        !Node::IsInheritedSceneInstanceNode(mounted, scene_root)) {
                        const ReplaceSceneInstancePreview rep = InspectReplaceSceneInstance(
                                mounted, scene_path, scene_root, owner_scene_path, is_read_only);
                        result.validation.target_parent_id = mount_joint->GetInstanceId();
                        result.validation.target_parent_name = mount_joint->GetName();
                        result.validation.replace_target_node_id = mounted->GetInstanceId();
                        if (!rep.valid) {
                            result.validation.valid = false;
                            result.validation.action_kind = SceneDropActionKind::Invalid;
                            result.validation.reason = rep.reason;
                        } else if (rep.old_scene_path == rep.new_scene_path) {
                            result.validation.valid = false;
                            result.validation.action_kind = SceneDropActionKind::Invalid;
                            result.validation.reason = "Joint3D '" + mount_joint->GetName() +
                                                       "' already mounts '" + result.asset.file_name + "'.";
                        } else {
                            result.validation.valid = true;
                            result.validation.action_kind = SceneDropActionKind::ReplaceMountedInstance;
                            result.validation.replace_requires_confirmation = rep.HasPotentialDataLoss();
                            result.validation.update_mount_child_link = rep.update_mount_child_link;
                            result.validation.resolved_mount_child_link = rep.resolved_mount_child_link;
                            result.validation.summary = "Replace '" + mounted->GetName() + "' with '" +
                                                        result.asset.file_name + "' on '" +
                                                        mount_joint->GetName() + "'";
                            if (rep.HasPotentialDataLoss()) {
                                result.validation.advisory_warning =
                                        "Confirmation required: " +
                                        std::to_string(rep.incompatible_overrides.size()) +
                                        " incompatible override(s), " +
                                        std::to_string(rep.local_child_count) + " local child(ren).";
                            }
                        }
                        return result;
                    }
                }

                result.validation = InspectSceneResourceDrop(
                        scene_path, mount_joint, scene_root, owner_scene_path, is_read_only);
                return result;
            }
        }
    }

    // 2. General placement under scene_root (or direct hover replacement on an editable mounted tool):
    //    pick existing surface mesh first, then intersect z = 0 ground.
    Vector3 base_point = Vector3::Zero();
    Node* hit_node = nullptr;
    bool hit_surface = false;
    const bool have_point = ResolveViewportPlacementPoint(
            scene_root,
            camera,
            viewport_position,
            viewport_size,
            mouse_position,
            viewport_renderer,
            &base_point,
            &hit_node,
            &hit_surface);
    result.hit_surface = hit_surface;

    // If dragging a Robot3D tool directly onto an editable mounted tool's meshes in 3D Viewport,
    // snap and resolve as ReplaceMountedInstance!
    if (result.asset.root_is_robot3d && hit_node != nullptr) {
        for (Node* cursor = hit_node; cursor != nullptr && cursor != scene_root; cursor = cursor->GetParent()) {
            auto* mounted_robot = Object::PointerCastTo<Robot3D>(cursor);
            if (mounted_robot != nullptr && mounted_robot->GetSceneInstance().IsValid() &&
                !Node::IsInheritedSceneInstanceNode(mounted_robot, scene_root)) {
                auto* parent_joint = Object::PointerCastTo<Joint3D>(mounted_robot->GetParent());
                if (parent_joint != nullptr && Robot3D::FindOwningRobot(parent_joint) != nullptr) {
                    const ReplaceSceneInstancePreview rep = InspectReplaceSceneInstance(
                            mounted_robot, scene_path, scene_root, owner_scene_path, is_read_only);
                    result.snapped_to_mount_joint = true;
                    result.placement_point = parent_joint->GetGlobalPosition();
                    result.ghost_world_transform =
                            parent_joint->GetGlobalTransform() * result.asset.root_default_local_transform;
                    result.validation.target_parent_id = parent_joint->GetInstanceId();
                    result.validation.target_parent_name = parent_joint->GetName();
                    result.validation.replace_target_node_id = mounted_robot->GetInstanceId();
                    if (!rep.valid) {
                        result.validation.valid = false;
                        result.validation.action_kind = SceneDropActionKind::Invalid;
                        result.validation.reason = rep.reason;
                    } else if (rep.old_scene_path == rep.new_scene_path) {
                        result.validation.valid = false;
                        result.validation.action_kind = SceneDropActionKind::Invalid;
                        result.validation.reason = "Joint3D '" + parent_joint->GetName() +
                                                   "' already mounts '" + result.asset.file_name + "'.";
                    } else {
                        result.validation.valid = true;
                        result.validation.action_kind = SceneDropActionKind::ReplaceMountedInstance;
                        result.validation.replace_requires_confirmation = rep.HasPotentialDataLoss();
                        result.validation.update_mount_child_link = rep.update_mount_child_link;
                        result.validation.resolved_mount_child_link = rep.resolved_mount_child_link;
                        result.validation.summary = "Replace '" + mounted_robot->GetName() + "' with '" +
                                                    result.asset.file_name + "' on '" +
                                                    parent_joint->GetName() + "'";
                        if (rep.HasPotentialDataLoss()) {
                            result.validation.advisory_warning =
                                    "Confirmation required: " +
                                    std::to_string(rep.incompatible_overrides.size()) +
                                    " incompatible override(s), " +
                                    std::to_string(rep.local_child_count) + " local child(ren).";
                        }
                    }
                    return result;
                }
            }
        }
    }
    (void)have_point;

    // Rest the asset's bottom flush on the picked surface or ground plane.
    RealType z_lift = static_cast<RealType>(0.0);
    if (result.asset.has_local_bounds &&
        (result.hit_surface || result.asset.local_bounds_min.z() < static_cast<RealType>(0.0))) {
        z_lift = -result.asset.local_bounds_min.z();
    }
    Vector3 placed = base_point;
    placed.z() += z_lift;
    result.placement_point = placed;
    result.ghost_world_transform = Affine3::Identity();
    result.ghost_world_transform.translation() = placed;
    result.ghost_world_transform.linear() = result.asset.root_default_local_transform.linear();

    result.validation = InspectSceneResourceDrop(
            scene_path, scene_root, scene_root, owner_scene_path, is_read_only);
    return result;
}

bool SceneAuthoring::ResolveViewportPlacementPoint(
        Node* scene_root,
        const Camera3D* camera,
        const ImVec2& viewport_position,
        const ImVec2& viewport_size,
        const ImVec2& mouse_position,
        const EditorViewportRenderer* viewport_renderer,
        Vector3* out_point,
        Node** out_hit_node,
        bool* out_hit_surface) {
    if (out_point != nullptr) *out_point = Vector3::Zero();
    if (out_hit_node != nullptr) *out_hit_node = nullptr;
    if (out_hit_surface != nullptr) *out_hit_surface = false;
    if (scene_root == nullptr || camera == nullptr) {
        return false;
    }

    if (viewport_renderer != nullptr) {
        Vector3 hit_point = Vector3::Zero();
        Node* hit_node = viewport_renderer->PickNode(
                scene_root,
                camera,
                viewport_position,
                viewport_size,
                mouse_position,
                &hit_point,
                /*prefer_mesh=*/true,
                /*surface_only=*/true,
                JointHandleDisplayMode::Hidden,
                nullptr);
        if (hit_node != nullptr && hit_point.allFinite()) {
            if (out_point != nullptr) *out_point = hit_point;
            if (out_hit_node != nullptr) *out_hit_node = hit_node;
            if (out_hit_surface != nullptr) *out_hit_surface = true;
            return true;
        }
    }

    Vector3 ray_origin = Vector3::Zero();
    Vector3 ray_dir = Vector3::UnitX();
    if (EditorViewportRenderer::ScreenPointToWorldRay(
                camera, viewport_position, viewport_size, mouse_position, &ray_origin, &ray_dir)) {
        if (std::abs(ray_dir.z()) > static_cast<RealType>(1e-5)) {
            const RealType t = -ray_origin.z() / ray_dir.z();
            if (t > static_cast<RealType>(0.0) && t < static_cast<RealType>(500.0)) {
                Vector3 pt = ray_origin + ray_dir * t;
                pt.z() = static_cast<RealType>(0.0);
                if (out_point != nullptr) *out_point = pt;
                return true;
            }
        }
        Vector3 pt = ray_origin + ray_dir * static_cast<RealType>(2.5);
        pt.z() = static_cast<RealType>(0.0);
        if (out_point != nullptr) *out_point = pt;
        return true;
    }
    return false;
}

void SceneAuthoring::BuildDropPreviewOverlays(
        const ViewportSceneDropResult& drop,
        std::vector<VisualMeshRenderItem>* out_meshes,
        DebugPrimitivesData* out_primitives) {
    const Color valid_albedo(0.18f, 0.86f, 0.62f, 0.45f);
    const Color valid_emissive(0.05f, 0.24f, 0.16f, 1.0f);
    const Color replace_albedo(0.22f, 0.78f, 0.96f, 0.48f);
    const Color replace_emissive(0.06f, 0.22f, 0.30f, 1.0f);
    const Color warn_albedo(0.95f, 0.72f, 0.20f, 0.48f);
    const Color warn_emissive(0.28f, 0.20f, 0.04f, 1.0f);
    const Color invalid_albedo(0.95f, 0.26f, 0.26f, 0.48f);
    const Color invalid_emissive(0.30f, 0.06f, 0.06f, 1.0f);

    const bool is_replace = drop.validation.valid &&
                            drop.validation.action_kind == SceneDropActionKind::ReplaceMountedInstance;
    const Color& albedo = !drop.validation.valid
            ? invalid_albedo
            : (is_replace
                       ? (drop.validation.replace_requires_confirmation ? warn_albedo : replace_albedo)
                       : valid_albedo);
    const Color& emissive = !drop.validation.valid
            ? invalid_emissive
            : (is_replace
                       ? (drop.validation.replace_requires_confirmation ? warn_emissive : replace_emissive)
                       : valid_emissive);

    if (out_meshes != nullptr && drop.asset.valid) {
        const Matrix4 root_model = drop.ghost_world_transform.matrix();
        for (const VisualMeshRenderItem& src : drop.asset.preview_meshes) {
            VisualMeshRenderItem ghost = src;
            ghost.model = root_model * src.model;
            ghost.material.albedo = albedo;
            ghost.material.emissive = emissive;
            ghost.material.albedo_texture = {};
            ghost.material.alpha_mode = AlphaMode::Blend;
            ghost.cast_shadow = false;
            out_meshes->push_back(std::move(ghost));
        }
    }

    if (out_primitives != nullptr) {
        const Vector3 origin = drop.ghost_world_transform.translation();
        const Matrix3 rot = drop.ghost_world_transform.linear();
        const RealType axis_len = drop.snapped_to_mount_joint
                ? static_cast<RealType>(0.12)
                : static_cast<RealType>(0.18);
        out_primitives->lines.push_back(
                {origin, origin + rot.col(0) * axis_len, Color(0.95f, 0.28f, 0.28f, 0.95f), 2.5f});
        out_primitives->lines.push_back(
                {origin, origin + rot.col(1) * axis_len, Color(0.28f, 0.92f, 0.36f, 0.95f), 2.5f});
        out_primitives->lines.push_back(
                {origin, origin + rot.col(2) * axis_len, Color(0.28f, 0.56f, 0.98f, 0.95f), 2.5f});

        if (drop.snapped_to_mount_joint) {
            out_primitives->spheres.push_back(
                    {drop.placement_point,
                     static_cast<RealType>(0.03),
                     drop.validation.valid ? Color(0.20f, 0.95f, 0.65f, 0.95f)
                                           : Color(0.98f, 0.28f, 0.28f, 0.95f),
                     2.0f});
        }
    }
}

ReplaceSceneInstancePreview SceneAuthoring::InspectReplaceSceneInstance(
        const Node* instance_root,
        const std::string& new_scene_path,
        const Node* edited_scene_root,
        const std::string& owner_scene_path,
        bool is_read_only) {
    ReplaceSceneInstancePreview preview;
    preview.new_scene_path = NormalizeScenePath(new_scene_path);

    if (is_read_only) {
        preview.reason = "Cannot replace scene instance while Play Mode is active.";
        return preview;
    }
    if (instance_root == nullptr || edited_scene_root == nullptr) {
        preview.reason = "No scene instance selected.";
        return preview;
    }
    if (!instance_root->GetSceneInstance().IsValid() ||
        Node::IsInheritedSceneInstanceNode(instance_root, edited_scene_root)) {
        preview.reason = "Selected node is not an editable outermost scene instance root.";
        return preview;
    }
    preview.old_scene_path = instance_root->GetSceneInstance()->GetPath();
    CollectLocalChildrenInsideInstance(instance_root, instance_root, &preview.local_child_paths);
    preview.local_child_count = preview.local_child_paths.size();

    const Node* parent = instance_root->GetParent();
    if (parent == nullptr) {
        preview.reason = "Cannot replace the root node of the edited scene.";
        return preview;
    }
    {
        std::string edit_error;
        if (!parent->CanEditChildren(instance_root, &edit_error)) {
            preview.reason = edit_error.empty()
                    ? ("Parent '" + parent->GetName() + "' is read-only.")
                    : edit_error;
            return preview;
        }
    }

    preview.replacement_asset = InspectSceneAsset(preview.new_scene_path);
    if (!preview.replacement_asset.valid) {
        preview.reason = preview.replacement_asset.error_message;
        return preview;
    }

    Ref<Resource> resource = ResourceLoader::Load(
            preview.new_scene_path, "PackedScene", ResourceFormatLoader::CacheMode::Reuse);
    Ref<PackedScene> packed_scene = dynamic_pointer_cast<PackedScene>(resource);
    if (!packed_scene.IsValid()) {
        preview.reason = "Cannot load '" + preview.replacement_asset.file_name + "' as a PackedScene.";
        return preview;
    }
    if (packed_scene->GetPath().empty()) {
        packed_scene->SetPath(preview.new_scene_path, false);
    }

    if (!owner_scene_path.empty()) {
        std::string cycle_chain;
        if (PackedScene::WouldCreateSceneDependencyCycle(owner_scene_path, packed_scene, &cycle_chain)) {
            preview.reason = "Cyclic scene dependency detected (" + cycle_chain + ").";
            return preview;
        }
    }

    const auto* mount_joint = Object::PointerCastTo<Joint3D>(parent);
    const Robot3D* owning_robot = mount_joint != nullptr ? Robot3D::FindOwningRobot(mount_joint) : nullptr;
    if (mount_joint != nullptr && owning_robot != nullptr && preview.replacement_asset.root_is_robot3d) {
        preview.is_joint_mount_replacement = true;
        std::string mount_error;
        if (!ValidateRobotMountCompatibility(preview.replacement_asset,
                                             mount_joint,
                                             instance_root,
                                             &mount_error,
                                             &preview.update_mount_child_link,
                                             &preview.resolved_mount_child_link)) {
            preview.reason = mount_error;
            return preview;
        }
    }

    Node* probe_new = packed_scene->InstantiateDeferred(nullptr);
    if (probe_new == nullptr) {
        preview.reason = "Cannot instantiate replacement scene '" + preview.replacement_asset.file_name + "'.";
        return preview;
    }
    std::string new_edit_error;
    if (!parent->CanEditChildren(probe_new, &new_edit_error)) {
        Object::Delete(probe_new);
        preview.reason = new_edit_error.empty()
                ? ("Cannot attach replacement under '" + parent->GetName() + "'.")
                : new_edit_error;
        return preview;
    }

    // Check which existing overrides on instance_root are compatible with the replacement scene.
    for (const PropertyOverride& entry : instance_root->GetPropertyOverrides()) {
        const std::string target_str = static_cast<std::string>(entry.target);
        if (target_str == "." &&
            (entry.property == "position" || entry.property == "rotation_degrees" ||
             entry.property == "scale")) {
            if (Object::PointerCastTo<Node3D>(probe_new) != nullptr) {
                ++preview.compatible_override_count;
            } else {
                preview.incompatible_overrides.push_back(target_str + ":" + entry.property);
            }
            continue;
        }
        if (entry.status != PropertyOverrideStatus::Applied) {
            preview.incompatible_overrides.push_back(target_str + ":" + entry.property);
            continue;
        }
        const Node* target_in_new = probe_new->GetNodeOrNull(entry.target);
        Variant resolved_value;
        if (target_in_new != nullptr &&
            PackedScene::ResolvePropertyOverrideValueForTarget(
                    target_in_new, entry.property, entry, &resolved_value, nullptr)) {
            ++preview.compatible_override_count;
        } else {
            preview.incompatible_overrides.push_back(target_str + ":" + entry.property);
        }
    }

    Object::Delete(probe_new);
    preview.valid = true;
    return preview;
}

SceneAssemblyReport SceneAuthoring::ValidateSceneAssembly(const Node* scene_root) {
    SceneAssemblyReport report;
    if (scene_root == nullptr) {
        return report;
    }

    CompiledPhysicsScene compiled;
    std::string compile_error;
    report.compile_ok = PhysicsSceneCompiler::Compile(scene_root, &compiled, &compile_error);
    for (const PhysicsSceneCompileDiagnostic& diag : compiled.diagnostics) {
        const bool is_err = (diag.severity == PhysicsSceneCompileSeverity::Error);
        if (is_err) {
            ++report.error_count;
        } else {
            ++report.warning_count;
        }
        report.diagnostics.push_back({is_err, diag.path, diag.message});
    }
    if (!report.compile_ok && report.error_count == 0 && !compile_error.empty()) {
        ++report.error_count;
        report.diagnostics.push_back({true, {}, compile_error});
    }

    // Ensure invalid or stale collision_exclusions are always surfaced even if the compiler
    // deferred exclusion rejection to physics backends.
    for (const auto& robot_snap : compiled.snapshot.robots) {
        std::unordered_set<std::string> link_names;
        for (const auto& link : robot_snap.links) {
            link_names.insert(link.name);
        }
        for (const auto& pair : robot_snap.collision_exclusions) {
            const bool unknown_a = !link_names.contains(pair[0]);
            const bool unknown_b = !link_names.contains(pair[1]);
            const bool same_link = (pair[0] == pair[1]);
            if (!unknown_a && !unknown_b && !same_link) {
                continue;
            }
            const std::string msg = "Invalid collision exclusion ('" + pair[0] + "', '" +
                                    pair[1] + "') on robot '" + robot_snap.name + "'.";
            const bool already_reported = std::any_of(
                    report.diagnostics.begin(),
                    report.diagnostics.end(),
                    [&](const SceneAssemblyDiagnostic& existing) {
                        return existing.message.find(pair[0]) != std::string::npos &&
                               existing.message.find(pair[1]) != std::string::npos;
                    });
            if (!already_reported) {
                ++report.warning_count;
                report.diagnostics.push_back({false, robot_snap.name, msg});
            }
        }
    }

    CollectInstanceOverrideDiagnosticsRecursive(scene_root, scene_root, &report);
    return report;
}

std::vector<std::string> SceneAuthoring::FindProjectSceneFiles() {
    std::vector<std::string> scenes;
    if (!ProjectSettings::HasInstance()) {
        return scenes;
    }
    auto* settings = ProjectSettings::GetInstance();
    if (settings == nullptr) {
        return scenes;
    }
    const std::string root_path = settings->GetProjectPath();
    if (root_path.empty()) {
        return scenes;
    }

    std::error_code ec;
    if (!std::filesystem::exists(root_path, ec) || !std::filesystem::is_directory(root_path, ec)) {
        return scenes;
    }

    const auto opts = std::filesystem::directory_options::skip_permission_denied;
    for (std::filesystem::recursive_directory_iterator it(root_path, opts, ec), end;
         !ec && it != end;
         it.increment(ec)) {
        if (it->is_directory(ec)) {
            const std::string dir_name = it->path().filename().string();
            if (!dir_name.empty() && dir_name.front() == '.') {
                it.disable_recursion_pending();
            }
            continue;
        }
        if (!it->is_regular_file(ec) || !HasJscnExtension(it->path())) {
            continue;
        }
        scenes.push_back(settings->LocalizePath(it->path().string()));
    }
    std::sort(scenes.begin(), scenes.end());
    return scenes;
}

namespace {

void CollectSubtreeNodes(const Node* root, std::unordered_set<const Node*>* out_nodes) {
    if (root == nullptr || out_nodes == nullptr) {
        return;
    }
    out_nodes->insert(root);
    for (std::size_t i = 0; i < root->GetChildCount(); ++i) {
        CollectSubtreeNodes(root->GetChild(static_cast<int>(i)), out_nodes);
    }
}

std::string CanonicalAbsolutePathForComparison(const std::string& raw_path) {
    const std::string global = ResolveGlobalScenePath(raw_path);
    if (global.empty()) {
        return {};
    }
    std::error_code ec;
    const std::filesystem::path p(global);
    const std::filesystem::path weak = std::filesystem::weakly_canonical(p, ec);
    if (!ec && !weak.empty()) {
        return weak.lexically_normal().generic_string();
    }
    const std::filesystem::path abs = std::filesystem::absolute(p, ec);
    if (!ec && !abs.empty()) {
        return abs.lexically_normal().generic_string();
    }
    return p.lexically_normal().generic_string();
}

bool HasLinkAncestorInsideSet(const Node* node, const std::unordered_set<const Node*>& allowed_nodes) {
    for (const Node* cursor = node != nullptr ? node->GetParent() : nullptr;
         cursor != nullptr;
         cursor = cursor->GetParent()) {
        if (!allowed_nodes.contains(cursor)) {
            return false;
        }
        if (Object::PointerCastTo<Link3D>(cursor) != nullptr) {
            return true;
        }
    }
    return false;
}

bool HasLinkAncestorOutsideSet(const Node* node, const std::unordered_set<const Node*>& excluded_nodes) {
    for (const Node* cursor = node != nullptr ? node->GetParent() : nullptr;
         cursor != nullptr;
         cursor = cursor->GetParent()) {
        if (excluded_nodes.contains(cursor)) {
            continue;
        }
        if (Object::PointerCastTo<Link3D>(cursor) != nullptr) {
            return true;
        }
    }
    return false;
}

void InspectSubtreeNodePathsAndPhysicsRefs(
        const Node* branch_root,
        const Node* edited_scene_root,
        const std::unordered_set<const Node*>& branch_nodes,
        SaveBranchAsScenePreview* preview) {
    if (branch_root == nullptr || edited_scene_root == nullptr || preview == nullptr) {
        return;
    }

    // Collect link & joint names per owning Robot3D inside branch_root (and outside branch_root).
    std::unordered_map<const Robot3D*, std::unordered_set<std::string>> inside_links_by_robot;
    std::unordered_map<const Robot3D*, std::unordered_set<std::string>> inside_joints_by_robot;
    std::unordered_map<const Robot3D*, std::unordered_set<std::string>> outside_links_by_robot;
    std::unordered_map<const Robot3D*, std::unordered_set<std::string>> outside_joints_by_robot;

    auto classify_scene = [&](const Node* node, auto&& self_ref) -> void {
        if (node == nullptr) {
            return;
        }
        const bool in_branch = branch_nodes.contains(node);
        if (const auto* link = Object::PointerCastTo<Link3D>(node)) {
            const Robot3D* owner = Robot3D::FindOwningRobot(link);
            if (in_branch) {
                inside_links_by_robot[owner].insert(link->GetName());
            } else {
                outside_links_by_robot[owner].insert(link->GetName());
            }
        }
        if (const auto* joint = Object::PointerCastTo<Joint3D>(node)) {
            const Robot3D* owner = Robot3D::FindOwningRobot(joint);
            if (in_branch) {
                inside_joints_by_robot[owner].insert(joint->GetName());
            } else {
                outside_joints_by_robot[owner].insert(joint->GetName());
            }
        }
        for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
            self_ref(node->GetChild(static_cast<int>(i)), self_ref);
        }
    };
    classify_scene(edited_scene_root, classify_scene);

    // 1. Check all nodes inside branch_root for outgoing NodePath / Joint3D / Robot3D references.
    auto check_inside = [&](const Node* node, auto&& self_ref) -> void {
        if (node == nullptr) {
            return;
        }
        const std::string node_scene_path = CanonicalScenePath(node, edited_scene_root);
        const Type node_type = Object::GetDerivedTypeByInstance(Instance(const_cast<Node*>(node)));
        if (node_type.is_valid()) {
            for (const auto& prop : node_type.get_properties()) {
                if (prop.is_readonly() || prop.get_type() != Type::get<NodePath>()) {
                    continue;
                }
                const std::string prop_name = prop.get_name().data();
                const Variant value = const_cast<Node*>(node)->Get(prop_name);
                if (!value.is_valid() || !value.is_type<NodePath>()) {
                    continue;
                }
                const NodePath np = value.get_value<NodePath>();
                if (np.IsEmpty()) {
                    continue;
                }
                const Node* resolved = node->GetNodeOrNull(np);
                const std::string np_str = static_cast<std::string>(np);
                if (resolved != nullptr && !branch_nodes.contains(resolved)) {
                    preview->blocking_external_references.push_back({
                            node_scene_path,
                            prop_name,
                            CanonicalScenePath(resolved, edited_scene_root),
                            "NodePath '" + prop_name + "' on '" + node_scene_path +
                                    "' references external node '" +
                                    CanonicalScenePath(resolved, edited_scene_root) + "'."});
                } else if (resolved == nullptr &&
                           (np.IsAbsolute() || np_str == ".." || np_str.starts_with("../"))) {
                    preview->blocking_external_references.push_back({
                            node_scene_path,
                            prop_name,
                            np_str,
                            "NodePath '" + prop_name + "' ('" + np_str + "') on '" +
                                    node_scene_path + "' escapes the extracted branch."});
                }
            }
        }

        if (const auto* joint = Object::PointerCastTo<Joint3D>(node)) {
            const Robot3D* owner = Robot3D::FindOwningRobot(joint);
            const auto& in_links = inside_links_by_robot[owner];
            const auto& out_links = outside_links_by_robot[owner];
            const auto& in_joints = inside_joints_by_robot[owner];
            const auto& out_joints = outside_joints_by_robot[owner];

            auto check_link_ref = [&](const std::string& prop_name, const std::string& link_name) {
                if (link_name.empty()) {
                    return;
                }
                if (!in_links.contains(link_name) && out_links.contains(link_name)) {
                    preview->blocking_external_references.push_back({
                            node_scene_path,
                            prop_name,
                            link_name,
                            "Joint3D '" + node_scene_path + "' property '" + prop_name +
                                    "' references external Link3D '" + link_name + "'."});
                }
            };
            check_link_ref("parent_link", joint->GetParentLink());
            check_link_ref("child_link", joint->GetChildLink());

            const std::string& mimic = joint->GetMimicJoint();
            if (!mimic.empty() && !in_joints.contains(mimic) && out_joints.contains(mimic)) {
                preview->blocking_external_references.push_back({
                        node_scene_path,
                        "mimic_joint",
                        mimic,
                        "Joint3D '" + node_scene_path + "' mimics external Joint3D '" + mimic + "'."});
            }
        }

        if (const auto* robot = Object::PointerCastTo<Robot3D>(node)) {
            const auto& in_links = inside_links_by_robot[robot];
            const auto& out_links = outside_links_by_robot[robot];
            for (const auto& pair : robot->GetCollisionExclusions()) {
                for (const std::string& link_name : pair) {
                    if (!link_name.empty() && !in_links.contains(link_name) && out_links.contains(link_name)) {
                        preview->blocking_external_references.push_back({
                                node_scene_path,
                                "collision_exclusions",
                                link_name,
                                "Robot3D '" + node_scene_path +
                                        "' collision_exclusions references external link '" + link_name + "'."});
                    }
                }
            }
        }

        if (Object::PointerCastTo<AttachmentPad3D>(node) != nullptr ||
            Object::PointerCastTo<Sensor3D>(node) != nullptr) {
            if (!HasLinkAncestorInsideSet(node, branch_nodes) &&
                HasLinkAncestorOutsideSet(node, branch_nodes)) {
                preview->warnings.push_back(
                        "Node '" + node_scene_path +
                        "' depends on a parent Link3D outside the extracted branch; mount it under a Link3D when reusing.");
            }
        }

        for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
            self_ref(node->GetChild(static_cast<int>(i)), self_ref);
        }
    };
    check_inside(branch_root, check_inside);

    // 2. Check nodes OUTSIDE branch_root for incoming NodePath references pointing INTO branch_root.
    auto check_outside = [&](const Node* node, auto&& self_ref) -> void {
        if (node == nullptr || branch_nodes.contains(node)) {
            return;
        }
        const std::string node_scene_path = CanonicalScenePath(node, edited_scene_root);
        const Type node_type = Object::GetDerivedTypeByInstance(Instance(const_cast<Node*>(node)));
        if (node_type.is_valid()) {
            for (const auto& prop : node_type.get_properties()) {
                if (prop.is_readonly() || prop.get_type() != Type::get<NodePath>()) {
                    continue;
                }
                const std::string prop_name = prop.get_name().data();
                const Variant value = const_cast<Node*>(node)->Get(prop_name);
                if (!value.is_valid() || !value.is_type<NodePath>()) {
                    continue;
                }
                const NodePath np = value.get_value<NodePath>();
                if (np.IsEmpty()) {
                    continue;
                }
                const Node* resolved = node->GetNodeOrNull(np);
                if (resolved != nullptr && branch_nodes.contains(resolved)) {
                    preview->incoming_external_references.push_back({
                            node_scene_path,
                            prop_name,
                            CanonicalScenePath(resolved, edited_scene_root),
                            "External node '" + node_scene_path + "' (" + prop_name + ") references '" +
                                    CanonicalScenePath(resolved, edited_scene_root) + "' inside branch."});
                }
            }
        }
        for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
            self_ref(node->GetChild(static_cast<int>(i)), self_ref);
        }
    };
    check_outside(edited_scene_root, check_outside);

    if (!preview->incoming_external_references.empty()) {
        preview->warnings.push_back(
                std::to_string(preview->incoming_external_references.size()) +
                " external NodePath reference(s) point into this branch (preserved when replaced in-place with the same node names).");
    }
}

std::size_t CountAuthoredDescendantIdentities(const Node* branch_root, const Node* edited_scene_root) {
    if (branch_root == nullptr) {
        return 0;
    }
    std::size_t count = 0;
    auto visit = [&](const Node* node, auto&& self_ref) -> void {
        if (node == nullptr) {
            return;
        }
        if (node != branch_root) {
            const ResolvedStableIdentity resolved = ResolveNodeStableIdentity(node, edited_scene_root);
            if (resolved.source == StableIdentitySource::Authored) {
                ++count;
            }
        }
        for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
            self_ref(node->GetChild(static_cast<int>(i)), self_ref);
        }
    };
    visit(branch_root, visit);
    return count;
}

} // namespace

SaveBranchAsScenePreview SceneAuthoring::InspectSaveBranchAsScene(
        const Node* branch_root,
        const std::string& target_scene_path,
        const Node* edited_scene_root,
        const std::string& owner_scene_path,
        bool is_read_only,
        const SaveBranchAsSceneOptions& options) {
    SaveBranchAsScenePreview preview;
    if (is_read_only) {
        preview.reason = "Cannot save branch as scene while Play Mode is active.";
        return preview;
    }
    if (branch_root == nullptr || edited_scene_root == nullptr) {
        preview.reason = "No branch node selected.";
        return preview;
    }
    if (branch_root == edited_scene_root || branch_root->GetParent() == nullptr) {
        preview.reason = "Cannot save the scene root as a branch; use File -> Save Scene As instead.";
        return preview;
    }
    if (!edited_scene_root->IsAncestorOf(branch_root)) {
        preview.reason = "Selected node does not belong to the active edited scene.";
        return preview;
    }
    if (Node::IsInheritedSceneInstanceNode(branch_root, edited_scene_root)) {
        preview.reason = "Cannot extract an inherited read-only node inside a scene instance. Edit its source scene instead.";
        return preview;
    }
    if (options.replace_with_instance) {
        std::string edit_error;
        if (!branch_root->GetParent()->CanEditChildren(branch_root, &edit_error)) {
            preview.reason = edit_error.empty()
                    ? ("Parent '" + branch_root->GetParent()->GetName() + "' is read-only.")
                    : edit_error;
            return preview;
        }
    }

    preview.branch_root_name = branch_root->GetName();
    preview.branch_root_type = branch_root->GetClassStringName();

    std::unordered_set<const Node*> branch_nodes;
    CollectSubtreeNodes(branch_root, &branch_nodes);
    preview.node_count = branch_nodes.size();

    std::string trimmed = target_scene_path;
    while (!trimmed.empty() && std::isspace(static_cast<unsigned char>(trimmed.front()))) {
        trimmed.erase(trimmed.begin());
    }
    while (!trimmed.empty() && std::isspace(static_cast<unsigned char>(trimmed.back()))) {
        trimmed.pop_back();
    }
    if (trimmed.empty()) {
        preview.reason = "Target .jscn scene path is empty.";
        return preview;
    }

    std::string normalized = NormalizeScenePath(trimmed);
    if (!HasJscnExtension(std::filesystem::path(normalized))) {
        normalized += ".jscn";
    }
    preview.normalized_target_path = normalized;
    preview.global_target_path = ResolveGlobalScenePath(normalized);
    if (preview.global_target_path.empty()) {
        preview.reason = "Unable to resolve target scene file path '" + normalized + "'.";
        return preview;
    }

    std::error_code fs_ec;
    const std::filesystem::path target_fs(preview.global_target_path);
    if (std::filesystem::is_directory(target_fs, fs_ec)) {
        preview.reason = "Target path '" + normalized + "' is a directory, not a .jscn file.";
        return preview;
    }
    preview.target_file_exists = std::filesystem::exists(target_fs, fs_ec) && !fs_ec;
    preview.requires_overwrite_confirmation = preview.target_file_exists && !options.allow_overwrite;

    const std::string canonical_target = CanonicalAbsolutePathForComparison(preview.global_target_path);
    const std::string canonical_owner = CanonicalAbsolutePathForComparison(owner_scene_path);
    if (!canonical_owner.empty() && canonical_target == canonical_owner) {
        preview.reason = "Refusing to overwrite the currently open authored scene '" + owner_scene_path + "'.";
        return preview;
    }

    // Check whether saving to target_scene_path would create a cyclic scene dependency inside branch_root.
    {
        std::unordered_set<std::string> branch_refs;
        std::string scan_err;
        if (!PackedScene::CollectReferencedScenePaths(branch_root, &branch_refs, &scan_err)) {
            preview.reason = "Cannot verify nested scene dependencies inside branch (" +
                             (scan_err.empty() ? std::string("incomplete dependency scan") : scan_err) + ").";
            return preview;
        }
        if (branch_refs.contains(canonical_target)) {
            preview.reason = "Cyclic scene dependency: branch already references '" + normalized + "'.";
            return preview;
        }
    }

    // Check external NodePath & physics references.
    InspectSubtreeNodePathsAndPhysicsRefs(branch_root, edited_scene_root, branch_nodes, &preview);
    if (!preview.blocking_external_references.empty()) {
        preview.reason = preview.blocking_external_references.front().message;
        return preview;
    }

    // Check Robot3D mounted under parent Joint3D compatibility.
    const auto* mount_joint = Object::PointerCastTo<Joint3D>(branch_root->GetParent());
    const Robot3D* owning_robot = mount_joint != nullptr ? Robot3D::FindOwningRobot(mount_joint) : nullptr;
    const auto* branch_robot = Object::PointerCastTo<Robot3D>(branch_root);
    if (mount_joint != nullptr && owning_robot != nullptr && branch_robot != nullptr) {
        preview.is_mounted_robot_under_joint = true;
        preview.mount_joint_name = mount_joint->GetName();

        SceneAssetSummary synthetic_asset;
        synthetic_asset.valid = true;
        synthetic_asset.file_name = ExtractFilename(normalized);
        synthetic_asset.root_is_robot3d = true;
        synthetic_asset.root_is_node3d = true;
        AnalyzeRobotRootLinks(branch_robot, &synthetic_asset);

        std::string mount_error;
        if (!ValidateRobotMountCompatibility(synthetic_asset,
                                             mount_joint,
                                             branch_root,
                                             &mount_error,
                                             &preview.update_mount_child_link,
                                             &preview.resolved_mount_child_link)) {
            preview.reason = mount_error;
            return preview;
        }
    }

    if (options.replace_with_instance && options.preserve_existing_identities) {
        preview.will_preserve_identity_override_count =
                CountAuthoredDescendantIdentities(branch_root, edited_scene_root);
    }
    if (preview.target_file_exists) {
        preview.warnings.push_back("Target file '" + normalized + "' already exists and will be overwritten.");
    }
    if (preview.requires_overwrite_confirmation) {
        preview.reason = "Target file '" + normalized + "' already exists. Confirm overwrite to replace it.";
        return preview;
    }

    preview.valid = true;
    return preview;
}

bool SceneAuthoring::PackBranchForSave(
        Node* branch_root,
        bool normalize_root_transform,
        Ref<PackedScene>* out_packed,
        std::string* out_error) {
    if (out_error != nullptr) {
        out_error->clear();
    }
    if (branch_root == nullptr || out_packed == nullptr) {
        if (out_error != nullptr) {
            *out_error = "Invalid arguments for PackBranchForSave.";
        }
        return false;
    }

    Ref<PackedScene> packed = MakeRef<PackedScene>();
    if (!packed->Pack(branch_root, PackedScene::PackMode::Authoring)) {
        if (out_error != nullptr) {
            *out_error = "PackedScene::Pack failed for branch '" + branch_root->GetName() + "'.";
        }
        return false;
    }

    if (normalize_root_transform && Object::PointerCastTo<Node3D>(branch_root) != nullptr) {
        const Ref<SceneState> src_state = packed->GetState();
        if (src_state.IsValid() && src_state->GetNodeCount() > 0) {
            Ref<SceneState> norm_state = MakeRef<SceneState>();
            for (std::size_t i = 0; i < src_state->GetNodeCount(); ++i) {
                const SceneState::NodeData* data = src_state->GetNodeData(i);
                if (data == nullptr) {
                    continue;
                }
                SceneState::NodeData copy = *data;
                if (i == 0) {
                    if (!copy.instance.IsValid()) {
                        auto set_prop = [&](const std::string& prop_name, const Variant& val) {
                            for (auto& prop : copy.properties) {
                                if (prop.name == prop_name) {
                                    prop.value = val;
                                    return;
                                }
                            }
                            copy.properties.push_back({prop_name, val});
                        };
                        const Vector3 zero_vec = Vector3::Zero();
                        const Vector3 ones_vec = Vector3::Ones();
                        set_prop("position", Variant(zero_vec));
                        set_prop("rotation_degrees", Variant(zero_vec));
                        set_prop("scale", Variant(ones_vec));
                    } else {
                        // Drop local "." transform overrides when normalizing an instanced branch root,
                        // and explicitly override to identity only if the source scene had non-identity defaults.
                        copy.overrides.erase(
                                std::remove_if(copy.overrides.begin(),
                                               copy.overrides.end(),
                                               [](const PropertyOverride& ov) {
                                                   const std::string t = static_cast<std::string>(ov.target);
                                                   return t == "." &&
                                                          (ov.property == "position" ||
                                                           ov.property == "rotation_degrees" ||
                                                           ov.property == "scale");
                                               }),
                                copy.overrides.end());
                        auto ensure_identity_override = [&](const std::string& prop_name, const Vector3& identity_val) {
                            Variant inherited;
                            if (copy.instance->TryGetInheritedProperty(NodePath("."), prop_name, &inherited) &&
                                inherited.is_valid() && inherited.is_type<Vector3>()) {
                                const Vector3 v = inherited.get_value<Vector3>();
                                if ((v - identity_val).norm() > static_cast<RealType>(1e-6)) {
                                    PropertyOverride ov;
                                    ov.target = NodePath(".");
                                    ov.property = prop_name;
                                    ov.value = Variant(identity_val);
                                    ov.status = PropertyOverrideStatus::Applied;
                                    copy.overrides.push_back(std::move(ov));
                                }
                            }
                        };
                        ensure_identity_override("position", Vector3::Zero());
                        ensure_identity_override("rotation_degrees", Vector3::Zero());
                        ensure_identity_override("scale", Vector3::Ones());
                    }
                }
                norm_state->AddNode(copy);
            }
            packed->SetState(norm_state);
        }
    }

    *out_packed = std::move(packed);
    return true;
}

namespace {

bool HasLinkOrRigidBodyAncestor(const Node* node, const Node* stop_at_root) {
    for (const Node* cursor = node != nullptr ? node->GetParent() : nullptr;
         cursor != nullptr;
         cursor = cursor->GetParent()) {
        if (Object::PointerCastTo<Link3D>(cursor) != nullptr ||
            Object::PointerCastTo<RigidBody3D>(cursor) != nullptr) {
            return true;
        }
        if (cursor == stop_at_root) {
            break;
        }
    }
    return false;
}

bool IsEligibleAutoStableIdEntity(const Node* node,
                                  const Node* edited_scene_root,
                                  bool include_attached_collision_shapes) {
    if (node == nullptr) {
        return false;
    }
    if (node->GetSceneInstance().IsValid() &&
        !Node::IsInheritedSceneInstanceNode(node, edited_scene_root)) {
        return true;
    }
    if (Object::PointerCastTo<Robot3D>(node) != nullptr ||
        Object::PointerCastTo<Link3D>(node) != nullptr ||
        Object::PointerCastTo<Joint3D>(node) != nullptr ||
        Object::PointerCastTo<AttachmentPad3D>(node) != nullptr ||
        Object::PointerCastTo<Camera3D>(node) != nullptr ||
        Object::PointerCastTo<Sensor3D>(node) != nullptr ||
        Object::PointerCastTo<RigidBody3D>(node) != nullptr ||
        Object::PointerCastTo<Terrain3D>(node) != nullptr) {
        return true;
    }
    if (Object::PointerCastTo<CollisionShape3D>(node) != nullptr) {
        return include_attached_collision_shapes || !HasLinkOrRigidBodyAncestor(node, edited_scene_root);
    }
    return false;
}

std::string SanitizeStableIdSlug(std::string_view name) {
    std::string out;
    out.reserve(name.size() + 4);
    bool last_underscore = true;
    for (std::size_t i = 0; i < name.size(); ++i) {
        const unsigned char ch = static_cast<unsigned char>(name[i]);
        if (std::isalnum(ch)) {
            const bool is_upper = std::isupper(ch) != 0;
            if (is_upper && !out.empty() && !last_underscore) {
                const unsigned char prev = static_cast<unsigned char>(name[i - 1]);
                const bool prev_lower_or_digit = std::islower(prev) != 0 || std::isdigit(prev) != 0;
                const bool next_lower = (i + 1 < name.size()) &&
                                        (std::islower(static_cast<unsigned char>(name[i + 1])) != 0);
                if (prev_lower_or_digit || (std::isupper(prev) != 0 && next_lower)) {
                    out.push_back('_');
                }
            }
            out.push_back(static_cast<char>(std::tolower(ch)));
            last_underscore = false;
        } else if (!last_underscore) {
            out.push_back('_');
            last_underscore = true;
        }
    }
    while (!out.empty() && out.back() == '_') {
        out.pop_back();
    }
    if (out.empty()) {
        out = "entity";
    }
    constexpr std::size_t kMaxBaseLen = Node::kMaxStableIdLength > 16 ? (Node::kMaxStableIdLength - 16) : 32;
    if (out.size() > kMaxBaseLen) {
        out.resize(kMaxBaseLen);
        while (!out.empty() && out.back() == '_') {
            out.pop_back();
        }
        if (out.empty()) {
            out = "entity";
        }
    }
    return out;
}

} // namespace

AssignStableIdsPlan SceneAuthoring::PlanAssignMissingStableIds(
        const Node* scope_root,
        const Node* edited_scene_root,
        bool include_inherited_descendants,
        bool include_attached_collision_shapes) {
    AssignStableIdsPlan plan;
    if (scope_root == nullptr || edited_scene_root == nullptr) {
        return plan;
    }

    // Collect every existing authored stable_id and resolved stable_key across the scene
    // so newly assigned slugs are guaranteed globally unique.
    std::unordered_set<std::string> used_tokens;
    std::unordered_set<std::uint64_t> used_hashes;
    auto collect_existing = [&](const Node* node, auto&& self_ref) -> void {
        if (node == nullptr) {
            return;
        }
        if (!node->GetStableId().empty()) {
            used_tokens.insert(node->GetStableId());
        }
        const ResolvedStableIdentity resolved = ResolveNodeStableIdentity(node, edited_scene_root);
        if (!resolved.stable_key.empty()) {
            used_tokens.insert(resolved.stable_key);
        }
        if (resolved.stable_id != 0) {
            used_hashes.insert(resolved.stable_id);
        }
        for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
            self_ref(node->GetChild(static_cast<int>(i)), self_ref);
        }
    };
    collect_existing(edited_scene_root, collect_existing);

    auto visit_scope = [&](const Node* node, auto&& self_ref) -> void {
        if (node == nullptr) {
            return;
        }
        const bool is_inherited = Node::IsInheritedSceneInstanceNode(node, edited_scene_root);
        if (IsEligibleAutoStableIdEntity(node, edited_scene_root, include_attached_collision_shapes)) {
            if (!node->GetStableId().empty()) {
                ++plan.skipped_already_authored;
            } else if (is_inherited && !include_inherited_descendants) {
                ++plan.skipped_inherited_descendants;
            } else if (node->CanEditProperty("stable_id")) {
                const std::string base = SanitizeStableIdSlug(node->GetName());
                std::string candidate = base;
                std::size_t suffix = 2;
                while (!Node::IsValidStableId(candidate) ||
                       used_tokens.contains(candidate) ||
                       used_hashes.contains(HashStableIdentityFnv1a64("uid:" + candidate))) {
                    candidate = base + "_" + std::to_string(suffix++);
                }
                used_tokens.insert(candidate);
                used_hashes.insert(HashStableIdentityFnv1a64("uid:" + candidate));
                plan.assignments.push_back({
                        node->GetInstanceId(),
                        CanonicalScenePath(node, edited_scene_root),
                        node->GetName(),
                        std::string(node->GetClassStringName()),
                        std::move(candidate)});
            }
        }
        for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
            self_ref(node->GetChild(static_cast<int>(i)), self_ref);
        }
    };
    visit_scope(scope_root, visit_scope);
    return plan;
}

namespace {

struct DirectSceneEdge {
    std::string referrer;
    std::string target;
    std::string node_path;
    std::string node_name;
    std::string node_stable_id;
    bool target_missing{false};
};

struct ProjectSceneRefGraph {
    std::size_t scanned_count{0};
    std::unordered_map<std::string, std::vector<DirectSceneEdge>> forward_edges;
    std::unordered_map<std::string, std::vector<DirectSceneEdge>> reverse_edges;
    std::vector<SceneReferenceIssue> issues;
};

bool SceneFileExistsOnDisk(const std::string& scene_path) {
    const std::string global = ResolveGlobalScenePath(scene_path);
    if (global.empty()) {
        return false;
    }
    std::error_code ec;
    return std::filesystem::is_regular_file(std::filesystem::path(global), ec) && !ec;
}

std::string NormalizeSceneRefPath(const std::string& raw_path) {
    if (raw_path.empty()) {
        return {};
    }
    std::string norm = NormalizeScenePath(raw_path);
    std::replace(norm.begin(), norm.end(), '\\', '/');
    return norm;
}

std::string ExtractNodeStableIdFromJson(const Json& node_json) {
    if (node_json.contains("overrides") && node_json["overrides"].is_object()) {
        const Json& ov = node_json["overrides"];
        if (ov.contains(".") && ov["."].is_object() &&
            ov["."].contains("stable_id") && ov["."]["stable_id"].is_string()) {
            return ov["."]["stable_id"].get<std::string>();
        }
    }
    if (node_json.contains("properties") && node_json["properties"].is_object()) {
        const Json& props = node_json["properties"];
        if (props.contains("stable_id") && props["stable_id"].is_string()) {
            return props["stable_id"].get<std::string>();
        }
    }
    return {};
}

void ScanSingleSceneDocumentEdges(const std::string& scene_path, ProjectSceneRefGraph* graph) {
    if (graph == nullptr || scene_path.empty()) {
        return;
    }
    const std::string global_path = ResolveGlobalScenePath(scene_path);
    std::error_code ec;
    if (global_path.empty() || !std::filesystem::is_regular_file(std::filesystem::path(global_path), ec) || ec) {
        return;
    }
    ++graph->scanned_count;

    std::ifstream in(global_path, std::ios::binary);
    if (!in.is_open()) {
        graph->issues.push_back({
                SceneReferenceIssueKind::UnreadableSceneFile,
                scene_path,
                {},
                {},
                "Cannot open scene file '" + scene_path + "' for reference scanning."});
        return;
    }

    Json doc;
    try {
        in >> doc;
    } catch (const std::exception& e) {
        graph->issues.push_back({
                SceneReferenceIssueKind::InvalidSceneJson,
                scene_path,
                {},
                {},
                "Invalid JSON in '" + scene_path + "': " + e.what()});
        return;
    }
    if (!doc.is_object()) {
        graph->issues.push_back({
                SceneReferenceIssueKind::InvalidSceneJson,
                scene_path,
                {},
                {},
                "Scene file '" + scene_path + "' root JSON value is not an object."});
        return;
    }

    std::vector<SceneDocumentExternalResourceEntry> ext_entries;
    std::string ext_err;
    if (!ParseSceneDocumentExternalResources(doc, scene_path, &ext_entries, &ext_err)) {
        graph->issues.push_back({
                SceneReferenceIssueKind::InvalidSceneJson,
                scene_path,
                {},
                {},
                "Malformed __EXT_RESOURCES__ in '" + scene_path + "': " + ext_err});
        return;
    }

    std::unordered_map<std::string, std::string> ext_scene_by_id;
    std::unordered_set<std::string> emitted_ext_ids;
    for (const SceneDocumentExternalResourceEntry& entry : ext_entries) {
        if (entry.type != "PackedScene") {
            continue;
        }
        const std::string resolved = NormalizeSceneRefPath(
                entry.resolved_path.empty() ? entry.raw_path : entry.resolved_path);
        if (!entry.id.empty() && !resolved.empty()) {
            ext_scene_by_id.emplace(entry.id, resolved);
        }
    }

    auto record_edge = [&](const std::string& target_path,
                           const std::string& node_path,
                           const std::string& node_name,
                           const std::string& node_stable_id) {
        const bool missing = !SceneFileExistsOnDisk(target_path);
        DirectSceneEdge edge{scene_path, target_path, node_path, node_name, node_stable_id, missing};
        graph->forward_edges[scene_path].push_back(edge);
        graph->reverse_edges[target_path].push_back(edge);
        if (missing) {
            graph->issues.push_back({
                    SceneReferenceIssueKind::MissingReferencedScene,
                    scene_path,
                    target_path,
                    node_path,
                    "Scene '" + scene_path + "' references missing scene '" + target_path +
                            (node_path.empty() ? "'." : ("' at node '" + node_path + "'."))});
        }
    };

    if (doc.contains("__NODES__") && doc["__NODES__"].is_array()) {
        const Json& nodes = doc["__NODES__"];
        const std::size_t node_count = nodes.size();
        std::vector<std::string> node_names(node_count);
        std::vector<int> parent_indices(node_count, -1);
        std::vector<std::string> parent_subpaths(node_count);

        for (std::size_t i = 0; i < node_count; ++i) {
            const Json& n = nodes[i];
            if (!n.is_object()) {
                continue;
            }
            if (n.contains("name") && n["name"].is_string()) {
                node_names[i] = n["name"].get<std::string>();
            }
            if (n.contains("parent")) {
                int p = -1;
                if (ReadSceneDocumentParentIndex(n["parent"], node_count, p)) {
                    parent_indices[i] = p;
                }
            }
            if (n.contains("parent_subpath") && n["parent_subpath"].is_string()) {
                parent_subpaths[i] = n["parent_subpath"].get<std::string>();
            }
        }

        auto build_node_path = [&](std::size_t idx) -> std::string {
            std::vector<std::string> segments;
            std::unordered_set<std::size_t> visited;
            std::size_t cur = idx;
            while (cur < node_count && visited.insert(cur).second) {
                if (!node_names[cur].empty()) {
                    segments.push_back(node_names[cur]);
                }
                if (!parent_subpaths[cur].empty() && parent_subpaths[cur] != ".") {
                    segments.push_back(parent_subpaths[cur]);
                }
                const int p = parent_indices[cur];
                if (p < 0 || static_cast<std::size_t>(p) >= node_count) {
                    break;
                }
                cur = static_cast<std::size_t>(p);
            }
            std::string full;
            for (auto it = segments.rbegin(); it != segments.rend(); ++it) {
                full.push_back('/');
                full += *it;
            }
            return full.empty() ? std::string("/") : full;
        };

        for (std::size_t i = 0; i < node_count; ++i) {
            const Json& n = nodes[i];
            if (!n.is_object() || !n.contains("instance")) {
                continue;
            }
            bool is_external = false;
            std::string ref_id;
            if (!ParseSceneDocumentResourceReference(n["instance"], &is_external, &ref_id) ||
                !is_external) {
                continue;
            }
            const auto it = ext_scene_by_id.find(ref_id);
            if (it == ext_scene_by_id.end()) {
                continue;
            }
            emitted_ext_ids.insert(ref_id);
            record_edge(it->second, build_node_path(i), node_names[i], ExtractNodeStableIdFromJson(n));
        }
    }

    // Also include any external PackedScene declarations not bound to a node's "instance" field.
    for (const auto& [ext_id, target_path] : ext_scene_by_id) {
        if (emitted_ext_ids.contains(ext_id)) {
            continue;
        }
        record_edge(target_path, "(external_resource)", {}, {});
    }
}

void DetectCyclesInGraph(const ProjectSceneRefGraph& graph,
                         const std::vector<std::string>& start_scenes,
                         std::vector<SceneReferenceIssue>* out_issues) {
    if (out_issues == nullptr) {
        return;
    }
    std::unordered_map<std::string, int> color; // 0=unvisited, 1=visiting, 2=done
    std::vector<std::string> stack;
    std::unordered_set<std::string> reported_cycles;

    auto dfs = [&](const std::string& u, auto&& self_ref) -> void {
        color[u] = 1;
        stack.push_back(u);
        if (const auto it = graph.forward_edges.find(u); it != graph.forward_edges.end()) {
            std::unordered_set<std::string> seen_targets;
            for (const DirectSceneEdge& edge : it->second) {
                const std::string& v = edge.target;
                if (!seen_targets.insert(v).second) {
                    continue;
                }
                const int v_color = color[v];
                if (v_color == 1) {
                    auto cycle_start = std::find(stack.begin(), stack.end(), v);
                    std::string chain_str;
                    if (cycle_start != stack.end()) {
                        for (auto cit = cycle_start; cit != stack.end(); ++cit) {
                            if (!chain_str.empty()) {
                                chain_str += " -> ";
                            }
                            chain_str += *cit;
                        }
                        chain_str += " -> " + v;
                    } else {
                        chain_str = u + " -> " + v;
                    }
                    if (reported_cycles.insert(chain_str).second) {
                        out_issues->push_back({
                                SceneReferenceIssueKind::CyclicSceneReference,
                                u,
                                v,
                                edge.node_path,
                                "Cyclic scene dependency detected: " + chain_str});
                    }
                } else if (v_color == 0) {
                    self_ref(v, self_ref);
                }
            }
        }
        stack.pop_back();
        color[u] = 2;
    };

    for (const std::string& scene : start_scenes) {
        if (color[scene] == 0) {
            dfs(scene, dfs);
        }
    }
}

ProjectSceneRefGraph BuildProjectSceneRefGraph(const std::string& extra_scene_path = {}) {
    ProjectSceneRefGraph graph;
    std::vector<std::string> all_scenes = SceneAuthoring::FindProjectSceneFiles();
    std::unordered_set<std::string> seen(all_scenes.begin(), all_scenes.end());
    if (!extra_scene_path.empty()) {
        const std::string norm = NormalizeSceneRefPath(extra_scene_path);
        if (!norm.empty() && seen.insert(norm).second) {
            all_scenes.push_back(norm);
        }
    }
    std::sort(all_scenes.begin(), all_scenes.end());
    for (const std::string& scene : all_scenes) {
        ScanSingleSceneDocumentEdges(scene, &graph);
    }
    return graph;
}

void SortOccurrences(std::vector<SceneReferenceOccurrence>* items) {
    std::sort(items->begin(), items->end(), [](const SceneReferenceOccurrence& a, const SceneReferenceOccurrence& b) {
        if (a.referrer_scene_path != b.referrer_scene_path) {
            return a.referrer_scene_path < b.referrer_scene_path;
        }
        if (a.target_scene_path != b.target_scene_path) {
            return a.target_scene_path < b.target_scene_path;
        }
        if (a.node_path != b.node_path) {
            return a.node_path < b.node_path;
        }
        return a.dependency_chain < b.dependency_chain;
    });
}

void SortIssues(std::vector<SceneReferenceIssue>* items) {
    std::sort(items->begin(), items->end(), [](const SceneReferenceIssue& a, const SceneReferenceIssue& b) {
        if (a.kind != b.kind) {
            return static_cast<int>(a.kind) < static_cast<int>(b.kind);
        }
        if (a.scene_path != b.scene_path) {
            return a.scene_path < b.scene_path;
        }
        if (a.referenced_path != b.referenced_path) {
            return a.referenced_path < b.referenced_path;
        }
        return a.message < b.message;
    });
}

} // namespace

SceneReferencesReport SceneAuthoring::FindSceneReferences(const std::string& target_scene_path) {
    SceneReferencesReport report;
    const std::string norm_target = NormalizeSceneRefPath(target_scene_path);
    report.target_scene_path = norm_target;
    if (norm_target.empty()) {
        return report;
    }

    report.target_exists = SceneFileExistsOnDisk(norm_target);
    const ProjectSceneRefGraph graph = BuildProjectSceneRefGraph(norm_target);
    report.scanned_scene_count = graph.scanned_count;

    // 1. Direct & transitive forward dependencies (scenes that norm_target depends on).
    std::unordered_set<std::string> forward_closure;
    forward_closure.insert(norm_target);
    if (const auto it = graph.forward_edges.find(norm_target); it != graph.forward_edges.end()) {
        std::queue<std::pair<std::string, std::vector<std::string>>> q;
        std::unordered_set<std::string> enqueued_forward;
        enqueued_forward.insert(norm_target);
        for (const DirectSceneEdge& edge : it->second) {
            report.forward_direct.push_back({
                    edge.referrer,
                    edge.target,
                    edge.node_path,
                    edge.node_name,
                    edge.node_stable_id,
                    /*is_direct=*/true,
                    edge.target_missing,
                    {norm_target, edge.target}});
            forward_closure.insert(edge.target);
            if (enqueued_forward.insert(edge.target).second) {
                q.push({edge.target, {norm_target, edge.target}});
            }
        }
        std::unordered_set<std::string> recorded_transitive_targets;
        while (!q.empty()) {
            auto [cur, chain] = std::move(q.front());
            q.pop();
            const auto cur_it = graph.forward_edges.find(cur);
            if (cur_it == graph.forward_edges.end()) {
                continue;
            }
            for (const DirectSceneEdge& edge : cur_it->second) {
                if (edge.target == norm_target) {
                    continue; // Cycle back to target handled by cycle diagnostics.
                }
                std::vector<std::string> next_chain = chain;
                next_chain.push_back(edge.target);
                forward_closure.insert(edge.target);
                const std::string dedup_key = edge.referrer + "->" + edge.target + "@" + edge.node_path;
                if (recorded_transitive_targets.insert(dedup_key).second) {
                    report.forward_transitive.push_back({
                            edge.referrer,
                            edge.target,
                            edge.node_path,
                            edge.node_name,
                            edge.node_stable_id,
                            /*is_direct=*/false,
                            edge.target_missing,
                            next_chain});
                }
                if (enqueued_forward.insert(edge.target).second) {
                    q.push({edge.target, std::move(next_chain)});
                }
            }
        }
    }

    // 2. Direct & transitive reverse references (scenes that depend on norm_target).
    std::unordered_set<std::string> reverse_closure;
    reverse_closure.insert(norm_target);
    if (const auto it = graph.reverse_edges.find(norm_target); it != graph.reverse_edges.end()) {
        std::queue<std::pair<std::string, std::vector<std::string>>> q;
        std::unordered_set<std::string> enqueued_reverse;
        enqueued_reverse.insert(norm_target);
        for (const DirectSceneEdge& edge : it->second) {
            report.reverse_direct.push_back({
                    edge.referrer,
                    edge.target,
                    edge.node_path,
                    edge.node_name,
                    edge.node_stable_id,
                    /*is_direct=*/true,
                    edge.target_missing,
                    {edge.referrer, norm_target}});
            reverse_closure.insert(edge.referrer);
            if (enqueued_reverse.insert(edge.referrer).second) {
                q.push({edge.referrer, {edge.referrer, norm_target}});
            }
        }
        std::unordered_set<std::string> recorded_transitive_referrers;
        while (!q.empty()) {
            auto [cur, chain] = std::move(q.front());
            q.pop();
            const auto cur_it = graph.reverse_edges.find(cur);
            if (cur_it == graph.reverse_edges.end()) {
                continue;
            }
            for (const DirectSceneEdge& edge : cur_it->second) {
                if (edge.referrer == norm_target) {
                    continue; // Cycle back to target handled by cycle diagnostics.
                }
                std::vector<std::string> next_chain;
                next_chain.reserve(chain.size() + 1);
                next_chain.push_back(edge.referrer);
                next_chain.insert(next_chain.end(), chain.begin(), chain.end());
                reverse_closure.insert(edge.referrer);
                const std::string dedup_key = edge.referrer + "->" + edge.target + "@" + edge.node_path;
                if (recorded_transitive_referrers.insert(dedup_key).second) {
                    report.reverse_transitive.push_back({
                            edge.referrer,
                            norm_target,
                            edge.node_path,
                            edge.node_name,
                            edge.node_stable_id,
                            /*is_direct=*/false,
                            !report.target_exists,
                            next_chain});
                }
                if (enqueued_reverse.insert(edge.referrer).second) {
                    q.push({edge.referrer, std::move(next_chain)});
                }
            }
        }
    }

    // 3. Collect relevant missing/parse/cycle diagnostics for target and its dependency closures.
    for (const SceneReferenceIssue& issue : graph.issues) {
        if (forward_closure.contains(issue.scene_path) ||
            issue.referenced_path == norm_target) {
            report.issues.push_back(issue);
        }
    }
    DetectCyclesInGraph(graph, {norm_target}, &report.issues);

    SortOccurrences(&report.forward_direct);
    SortOccurrences(&report.forward_transitive);
    SortOccurrences(&report.reverse_direct);
    SortOccurrences(&report.reverse_transitive);
    SortIssues(&report.issues);
    return report;
}

std::vector<SceneReferenceIssue> SceneAuthoring::ScanProjectSceneReferenceIssues() {
    const ProjectSceneRefGraph graph = BuildProjectSceneRefGraph();
    std::vector<SceneReferenceIssue> issues = graph.issues;
    const std::vector<std::string> all_scenes = FindProjectSceneFiles();
    DetectCyclesInGraph(graph, all_scenes, &issues);
    SortIssues(&issues);
    return issues;
}

} // namespace gobot
