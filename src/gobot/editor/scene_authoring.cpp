/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/editor/scene_authoring.hpp"

#include "gobot/core/config/project_setting.hpp"
#include "gobot/core/io/resource_loader.hpp"
#include "gobot/editor/editor_viewport_renderer.hpp"
#include "gobot/physics/physics_scene_compiler.hpp"
#include "gobot/scene/camera_3d.hpp"
#include "gobot/scene/joint_3d.hpp"
#include "gobot/scene/link_3d.hpp"
#include "gobot/scene/node.hpp"
#include "gobot/scene/node_3d.hpp"
#include "gobot/scene/resources/packed_scene.hpp"
#include "gobot/scene/rigid_body_3d.hpp"
#include "gobot/scene/robot_3d.hpp"

#include "imgui.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <limits>
#include <mutex>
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
                result.validation = InspectSceneResourceDrop(
                        scene_path, mount_joint, scene_root, owner_scene_path, is_read_only);
                return result;
            }
        }
    }

    // 2. General placement under scene_root: pick existing surface mesh first, then intersect z = 0 ground.
    Vector3 base_point = Vector3::Zero();
    bool have_point = false;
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
            base_point = hit_point;
            result.hit_surface = true;
            have_point = true;
        }
    }

    if (!have_point) {
        Vector3 ray_origin = Vector3::Zero();
        Vector3 ray_dir = Vector3::UnitX();
        if (EditorViewportRenderer::ScreenPointToWorldRay(
                    camera, viewport_position, viewport_size, mouse_position, &ray_origin, &ray_dir)) {
            if (std::abs(ray_dir.z()) > static_cast<RealType>(1e-5)) {
                const RealType t = -ray_origin.z() / ray_dir.z();
                if (t > static_cast<RealType>(0.0) && t < static_cast<RealType>(500.0)) {
                    base_point = ray_origin + ray_dir * t;
                    base_point.z() = static_cast<RealType>(0.0);
                    have_point = true;
                }
            }
            if (!have_point) {
                base_point = ray_origin + ray_dir * static_cast<RealType>(2.5);
                base_point.z() = static_cast<RealType>(0.0);
                have_point = true;
            }
        }
    }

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

void SceneAuthoring::BuildDropPreviewOverlays(
        const ViewportSceneDropResult& drop,
        std::vector<VisualMeshRenderItem>* out_meshes,
        DebugPrimitivesData* out_primitives) {
    const Color valid_albedo(0.18f, 0.86f, 0.62f, 0.45f);
    const Color valid_emissive(0.05f, 0.24f, 0.16f, 1.0f);
    const Color invalid_albedo(0.95f, 0.26f, 0.26f, 0.48f);
    const Color invalid_emissive(0.30f, 0.06f, 0.06f, 1.0f);

    const Color& albedo = drop.validation.valid ? valid_albedo : invalid_albedo;
    const Color& emissive = drop.validation.valid ? valid_emissive : invalid_emissive;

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

} // namespace gobot
