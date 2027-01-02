/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/simulation/simulation_server.hpp"
#include "gobot/simulation/physics_world_executor.hpp"

#include <chrono>
#include <cmath>
#include <utility>

#include "gobot/core/profile.hpp"
#include "gobot/core/registration.hpp"
#include "gobot/error_macros.hpp"
#include "gobot/log.hpp"
#include "gobot/physics/backends/null_physics_world.hpp"
#include "gobot/scene/deformable_body_3d.hpp"
#include "gobot/scene/joint_3d.hpp"
#include "gobot/scene/link_3d.hpp"
#include "gobot/scene/node.hpp"
#include "gobot/scene/rigid_body_3d.hpp"
#include "gobot/scene/robot_3d.hpp"
#include "gobot/simulation/queued_physics_world.hpp"

namespace gobot {
namespace {

struct PreStepDispatchGuard {
    int& depth;
    bool& cancelled;
    bool previous_cancelled{false};

    PreStepDispatchGuard(int& d, bool& c)
        : depth(d), cancelled(c), previous_cancelled(c) {
        ++depth;
        if (depth == 1) {
            cancelled = false;
        }
    }

    ~PreStepDispatchGuard() {
        --depth;
        if (depth == 0) {
            cancelled = false;
        } else {
            cancelled = previous_cancelled || cancelled;
        }
    }
};

const PhysicsRobotSnapshot* FindRobotSnapshot(const PhysicsSceneSnapshot& snapshot,
                                              std::size_t robot_index,
                                              const std::string& robot_name) {
    if (robot_index < snapshot.robots.size()) {
        return &snapshot.robots[robot_index];
    }

    for (const PhysicsRobotSnapshot& robot_snapshot : snapshot.robots) {
        if (robot_snapshot.name == robot_name) {
            return &robot_snapshot;
        }
    }

    return nullptr;
}

const PhysicsLinkState* FindLinkState(const PhysicsRobotState& robot_state,
                                      const std::string& link_name) {
    for (const PhysicsLinkState& link_state : robot_state.links) {
        if (link_state.link_name == link_name) {
            return &link_state;
        }
    }

    return nullptr;
}

const PhysicsLinkSnapshot* FindLinkSnapshot(const PhysicsRobotSnapshot& robot_snapshot,
                                            const std::string& link_name) {
    for (const PhysicsLinkSnapshot& link_snapshot : robot_snapshot.links) {
        if (link_snapshot.name == link_name) {
            return &link_snapshot;
        }
    }

    return nullptr;
}

struct ResolvedRobotSceneBinding {
    Robot3D* robot{nullptr};
    RigidBody3D* rigid_body{nullptr};
    std::vector<Link3D*> links;
    std::vector<Joint3D*> joints;
};

struct ResolvedSceneBindings {
    Node* scene_root{nullptr};
    std::vector<ResolvedRobotSceneBinding> robots;
    std::vector<DeformableBody3D*> deformables;
};

template <typename NodeType = Node>
NodeType* ResolveLiveNode(ObjectID object_id) {
    auto* node = Object::PointerCastTo<NodeType>(ObjectDB::GetInstance(object_id));
    return (node != nullptr && !node->IsDeletedInUndo()) ? node : nullptr;
}

bool IsOwnedBySceneRoot(const Node* scene_root, const Node* node) {
    return scene_root != nullptr && node != nullptr &&
           !scene_root->IsDeletedInUndo() && !node->IsDeletedInUndo() &&
           (scene_root == node || scene_root->IsAncestorOf(node));
}

template <typename NodeType>
NodeType* ResolveBoundNode(ObjectID object_id, Node* scene_root) {
    auto* node = ResolveLiveNode<NodeType>(object_id);
    return IsOwnedBySceneRoot(scene_root, node) ? node : nullptr;
}

bool ResolveSceneBindings(const PhysicsSceneBindings& bindings,
                          const PhysicsSceneSnapshot& snapshot,
                          ResolvedSceneBindings* resolved,
                          std::string* error) {
    *resolved = {};
    resolved->scene_root = ResolveLiveNode<Node>(bindings.scene_root_id);
    if (resolved->scene_root == nullptr) {
        *error = "Compiled physics scene root is no longer alive.";
        return false;
    }
    if (bindings.robots.size() != snapshot.robots.size()) {
        *error = "Physics scene robot bindings do not match the compiled snapshot.";
        return false;
    }
    if (bindings.deformable_ids.size() != snapshot.deformables.size()) {
        *error = "Physics scene deformable bindings do not match the compiled snapshot.";
        return false;
    }

    resolved->robots.reserve(bindings.robots.size());
    for (std::size_t robot_index = 0; robot_index < bindings.robots.size(); ++robot_index) {
        const PhysicsRobotSceneBinding& binding = bindings.robots[robot_index];
        const PhysicsRobotSnapshot& robot_snapshot = snapshot.robots[robot_index];
        if (binding.link_ids.size() != robot_snapshot.links.size() ||
            binding.joint_ids.size() != robot_snapshot.joints.size()) {
            *error = fmt::format(
                    "Physics scene bindings for robot '{}' do not match the compiled snapshot.",
                    robot_snapshot.name);
            return false;
        }

        ResolvedRobotSceneBinding robot_binding;
        robot_binding.robot = ResolveBoundNode<Robot3D>(binding.robot_id, resolved->scene_root);
        robot_binding.rigid_body =
                ResolveBoundNode<RigidBody3D>(binding.robot_id, resolved->scene_root);
        if (robot_binding.robot == nullptr && robot_binding.rigid_body == nullptr) {
            *error = fmt::format(
                    "Physics scene rigid system '{}' is no longer alive inside the compiled scene root.",
                    robot_snapshot.name);
            return false;
        }

        robot_binding.links.reserve(binding.link_ids.size());
        for (std::size_t link_index = 0; link_index < binding.link_ids.size(); ++link_index) {
            Link3D* link = ResolveBoundNode<Link3D>(binding.link_ids[link_index], resolved->scene_root);
            if (link == nullptr) {
                *error = fmt::format(
                        "Physics scene link '{}.{}' is no longer alive inside the compiled scene root.",
                        robot_snapshot.name,
                        robot_snapshot.links[link_index].name);
                return false;
            }
            robot_binding.links.push_back(link);
        }

        robot_binding.joints.reserve(binding.joint_ids.size());
        for (std::size_t joint_index = 0; joint_index < binding.joint_ids.size(); ++joint_index) {
            Joint3D* joint = ResolveBoundNode<Joint3D>(binding.joint_ids[joint_index], resolved->scene_root);
            if (joint == nullptr) {
                *error = fmt::format(
                        "Physics scene joint '{}.{}' is no longer alive inside the compiled scene root.",
                        robot_snapshot.name,
                        robot_snapshot.joints[joint_index].name);
                return false;
            }
            robot_binding.joints.push_back(joint);
        }
        resolved->robots.push_back(std::move(robot_binding));
    }

    resolved->deformables.reserve(bindings.deformable_ids.size());
    for (std::size_t index = 0; index < bindings.deformable_ids.size(); ++index) {
        DeformableBody3D* deformable = ResolveBoundNode<DeformableBody3D>(
                bindings.deformable_ids[index], resolved->scene_root);
        if (deformable == nullptr) {
            *error = fmt::format(
                    "Physics scene deformable '{}' is no longer alive inside the compiled scene root.",
                    snapshot.deformables[index].name);
            return false;
        }
        resolved->deformables.push_back(deformable);
    }
    return true;
}

void ClearDeformableRuntimeVertices(const PhysicsSceneBindings& bindings) {
    for (const ObjectID deformable_id : bindings.deformable_ids) {
        if (auto* deformable = Object::PointerCastTo<DeformableBody3D>(
                    ObjectDB::GetInstance(deformable_id))) {
            deformable->ClearRuntimeVertices();
        }
    }
}

ResolvedRobotSceneBinding* FindRobotSceneBinding(ResolvedSceneBindings& bindings,
                                                 const PhysicsSceneSnapshot& snapshot,
                                                 std::size_t robot_index,
                                                 const std::string& robot_name) {
    if (robot_index < bindings.robots.size() &&
        robot_index < snapshot.robots.size() &&
        snapshot.robots[robot_index].name == robot_name) {
        return &bindings.robots[robot_index];
    }

    for (std::size_t index = 0; index < snapshot.robots.size() && index < bindings.robots.size(); ++index) {
        if (snapshot.robots[index].name == robot_name) {
            return &bindings.robots[index];
        }
    }
    return nullptr;
}

Joint3D* FindJointSceneNode(const ResolvedRobotSceneBinding& binding,
                           const PhysicsRobotSnapshot& snapshot,
                           const std::string& joint_name) {
    for (std::size_t index = 0; index < snapshot.joints.size() && index < binding.joints.size(); ++index) {
        if (snapshot.joints[index].name == joint_name) {
            return binding.joints[index];
        }
    }
    return nullptr;
}

Link3D* FindLinkSceneNode(const ResolvedRobotSceneBinding& binding,
                         const PhysicsRobotSnapshot& snapshot,
                         const std::string& link_name) {
    for (std::size_t index = 0; index < snapshot.links.size() && index < binding.links.size(); ++index) {
        if (snapshot.links[index].name == link_name) {
            return binding.links[index];
        }
    }
    return nullptr;
}

const char* BackendName(PhysicsBackendType backend_type) {
    switch (backend_type) {
        case PhysicsBackendType::Null:
            return "Null";
        case PhysicsBackendType::MuJoCoCpu:
            return "MuJoCo CPU";
    }

    return "Unknown";
}

void ApplyLinkGlobalTransform(Link3D* link, const Affine3& global_transform) {
    if (link == nullptr) {
        return;
    }

    if (link->IsInsideTree()) {
        link->SetGlobalTransform(global_transform);
    } else {
        link->SetTransform(global_transform);
    }
}

void ApplyNodeGlobalTransform(Node3D* node, const Affine3& global_transform) {
    if (node == nullptr) {
        return;
    }

    if (node->IsInsideTree()) {
        node->SetGlobalTransform(global_transform);
    } else {
        node->SetTransform(global_transform);
    }
}

} // namespace

SimulationServer* SimulationServer::s_singleton = nullptr;

SimulationServer::SimulationServer(PhysicsBackendType backend_type, bool register_singleton)
    : backend_type_(backend_type),
      registered_singleton_(register_singleton) {
    if (registered_singleton_) {
        s_singleton = this;
    }
}

SimulationServer::~SimulationServer() {
    ClearWorld();
    if (s_singleton == this) {
        s_singleton = nullptr;
    }
}

SimulationServer* SimulationServer::GetInstance() {
    ERR_FAIL_COND_V_MSG(s_singleton == nullptr, nullptr, "Must call this after initializing SimulationServer.");
    return s_singleton;
}

bool SimulationServer::HasInstance() {
    return s_singleton != nullptr;
}

PhysicsBackendType SimulationServer::GetBackendType() const {
    return backend_type_;
}

void SimulationServer::SetBackendType(PhysicsBackendType backend_type) {
    if (backend_type_ == backend_type) {
        return;
    }

    backend_type_ = backend_type;
    ClearWorld();
}

const PhysicsWorldSettings& SimulationServer::GetPhysicsWorldSettings() const {
    return physics_world_settings_;
}

const PhysicsWorldSettings& SimulationServer::GetEffectivePhysicsSettings() const {
    return physics_world_settings_;
}

const PhysicsWorldSettings& SimulationServer::GetConfiguredPhysicsSettings() const {
    return configured_physics_world_settings_;
}

bool SimulationServer::HasPendingBuildTimePhysicsSettings() const {
    return !pending_rebuild_fields_.empty();
}

const std::vector<std::string>& SimulationServer::GetPendingBuildTimePhysicsSettingNames() const {
    return pending_rebuild_fields_;
}

bool SimulationServer::HasSceneAuthoredPhysicsSettings() const {
    return scene_authored_world_settings_.has_value();
}

const std::string& SimulationServer::GetSceneAuthoredPhysicsSettingsPath() const {
    return scene_authored_world_settings_path_;
}

const PhysicsWorldSettings& SimulationServer::GetImperativePhysicsWorldSettings() const {
    return imperative_world_settings_;
}

const PhysicsWorldSettingsOverrideMask& SimulationServer::GetPhysicsSettingsOverrideMask() const {
    return imperative_override_mask_;
}

void SimulationServer::RestoreImperativePhysicsSettingsState(
        const PhysicsWorldSettings& imperative_settings,
        const PhysicsWorldSettingsOverrideMask& override_mask) {
    imperative_world_settings_ = imperative_settings;
    imperative_override_mask_ = override_mask;
    RecomputeEffectivePhysicsWorldSettings();
}

PhysicsWorldSettings SimulationServer::ResolveEffectiveSettingsForSnapshot(
        const PhysicsSceneSnapshot& snapshot) const {
    return ResolveEffectivePhysicsWorldSettings(
            imperative_world_settings_,
            imperative_override_mask_,
            snapshot.authored_world_settings);
}

void SimulationServer::RecomputeEffectivePhysicsWorldSettings() {
    configured_physics_world_settings_ = ResolveEffectivePhysicsWorldSettings(
            imperative_world_settings_,
            imperative_override_mask_,
            scene_authored_world_settings_);
    PhysicsWorldSettings active = configured_physics_world_settings_;
    std::vector<std::string> next_pending;
    if (world_.IsValid() &&
        built_memory_size_mb_.has_value() &&
        built_dynamic_attachment_pool_.has_value()) {
        // Keep build-time-only settings pinned to the live world's actual compiled configuration
        // until BuildWorldFromScene / RebuildWorldFromScene is invoked.
        active.mujoco_solver.memory_size_mb = *built_memory_size_mb_;
        active.dynamic_attachment_pool = *built_dynamic_attachment_pool_;
        if (configured_physics_world_settings_.mujoco_solver.memory_size_mb != *built_memory_size_mb_) {
            next_pending.emplace_back("mujoco_solver.memory_size_mb");
        }
        const auto& cfg_pool = configured_physics_world_settings_.dynamic_attachment_pool;
        const auto& built_pool = *built_dynamic_attachment_pool_;
        if (cfg_pool.mode != built_pool.mode ||
            cfg_pool.weld_slot_capacity != built_pool.weld_slot_capacity ||
            cfg_pool.connect_slot_capacity != built_pool.connect_slot_capacity) {
            next_pending.emplace_back("dynamic_attachment_pool");
        }
        for (const std::string& field : next_pending) {
            if (std::find(pending_rebuild_fields_.begin(), pending_rebuild_fields_.end(), field) ==
                pending_rebuild_fields_.end()) {
                LOG_WARN("Build-time physics setting '{}' modified while a physics world is already built; "
                         "rebuild the physics world (BuildWorldFromScene / build_world) for it to take effect.",
                         field);
            }
        }
    }
    if (external_driver_.IsValid() && external_fixed_time_step_.has_value()) {
        // An active external simulation session owns the effective step size; debug visualization
        // or other setting recomputations must never overwrite it with the underlying imperative
        // or scene-authored fixed_time_step.
        active.fixed_time_step = *external_fixed_time_step_;
    }
    pending_rebuild_fields_ = std::move(next_pending);
    physics_world_settings_ = std::move(active);
    if (world_.IsValid()) {
        world_->SetSettings(physics_world_settings_);
    }
}

void SimulationServer::SetPhysicsWorldSettings(const PhysicsWorldSettings& settings) {
    std::string validation_error;
    if (!ValidatePhysicsWorldSettings(settings, &validation_error)) {
        SetLastError(std::move(validation_error));
        return;
    }
    if (external_driver_.IsValid() &&
        settings.fixed_time_step != physics_world_settings_.fixed_time_step) {
        SetLastError("Cannot change the fixed time step while an external simulation session is active.");
        return;
    }

    // Always propagate non-scene-authored runtime settings.
    imperative_world_settings_.default_joint_gains = settings.default_joint_gains;
    imperative_world_settings_.debug_draw_contacts = settings.debug_draw_contacts;
    imperative_world_settings_.debug_draw_contact_forces = settings.debug_draw_contact_forces;
    imperative_world_settings_.debug_contact_force_scale = settings.debug_contact_force_scale;
    imperative_world_settings_.debug_contact_force_max_length = settings.debug_contact_force_max_length;

    // Diff overridable fields against the active/configured settings (live effective for runtime
    // fields, configured/staged for build-time fields). Callers updating only debug visualization
    // options should use SetDebugVisualizationSettings() or start from
    // GetConfiguredPhysicsSettings() so staged build-time settings are never overwritten.
    if (settings.gravity != physics_world_settings_.gravity) {
        imperative_world_settings_.gravity = settings.gravity;
        imperative_override_mask_.gravity = true;
    }
    if (settings.fixed_time_step != physics_world_settings_.fixed_time_step) {
        imperative_world_settings_.fixed_time_step = settings.fixed_time_step;
        imperative_override_mask_.fixed_time_step = true;
    }
    if (settings.dynamic_attachment_pool.mode != configured_physics_world_settings_.dynamic_attachment_pool.mode ||
        settings.dynamic_attachment_pool.weld_slot_capacity !=
                configured_physics_world_settings_.dynamic_attachment_pool.weld_slot_capacity ||
        settings.dynamic_attachment_pool.connect_slot_capacity !=
                configured_physics_world_settings_.dynamic_attachment_pool.connect_slot_capacity) {
        imperative_world_settings_.dynamic_attachment_pool = settings.dynamic_attachment_pool;
        imperative_override_mask_.dynamic_attachment_pool = true;
    }

    const auto& src = settings.mujoco_solver;
    const auto& cur = physics_world_settings_.mujoco_solver;
    auto& dst = imperative_world_settings_.mujoco_solver;
    auto& mask = imperative_override_mask_;
    auto sync_field = [&](const auto& new_val, const auto& cur_val, auto& dst_val, bool& flag) {
        if (new_val != cur_val) {
            dst_val = new_val;
            flag = true;
        }
    };
    sync_field(src.solver, cur.solver, dst.solver, mask.solver);
    sync_field(src.integrator, cur.integrator, dst.integrator, mask.integrator);
    sync_field(src.cone, cur.cone, dst.cone, mask.cone);
    sync_field(src.jacobian, cur.jacobian, dst.jacobian, mask.jacobian);
    sync_field(src.iterations, cur.iterations, dst.iterations, mask.iterations);
    sync_field(src.line_search_iterations, cur.line_search_iterations, dst.line_search_iterations, mask.line_search_iterations);
    sync_field(src.no_slip_iterations, cur.no_slip_iterations, dst.no_slip_iterations, mask.no_slip_iterations);
    sync_field(src.convex_collision_iterations, cur.convex_collision_iterations, dst.convex_collision_iterations, mask.convex_collision_iterations);
    sync_field(src.tolerance, cur.tolerance, dst.tolerance, mask.tolerance);
    sync_field(src.line_search_tolerance, cur.line_search_tolerance, dst.line_search_tolerance, mask.line_search_tolerance);
    sync_field(src.no_slip_tolerance, cur.no_slip_tolerance, dst.no_slip_tolerance, mask.no_slip_tolerance);
    sync_field(src.convex_collision_tolerance, cur.convex_collision_tolerance, dst.convex_collision_tolerance, mask.convex_collision_tolerance);
    sync_field(src.impedance_ratio, cur.impedance_ratio, dst.impedance_ratio, mask.impedance_ratio);
    sync_field(src.enable_multiccd, cur.enable_multiccd, dst.enable_multiccd, mask.enable_multiccd);
    sync_field(src.disable_nativeccd, cur.disable_nativeccd, dst.disable_nativeccd, mask.disable_nativeccd);
    sync_field(src.disable_gravity, cur.disable_gravity, dst.disable_gravity, mask.disable_gravity);
    sync_field(src.enable_sleep, cur.enable_sleep, dst.enable_sleep, mask.enable_sleep);
    sync_field(src.enable_contact_override, cur.enable_contact_override, dst.enable_contact_override, mask.enable_contact_override);
    sync_field(src.override_margin, cur.override_margin, dst.override_margin, mask.override_margin);
    sync_field(src.override_solref, cur.override_solref, dst.override_solref, mask.override_solref);
    sync_field(src.override_solimp, cur.override_solimp, dst.override_solimp, mask.override_solimp);
    sync_field(src.override_friction, cur.override_friction, dst.override_friction, mask.override_friction);
    sync_field(src.memory_size_mb, configured_physics_world_settings_.mujoco_solver.memory_size_mb, dst.memory_size_mb, mask.memory_size_mb);

    RecomputeEffectivePhysicsWorldSettings();
    if (!faulted_) {
        last_error_.clear();
    }
}

void SimulationServer::SetDebugVisualizationSettings(bool draw_contacts,
                                                     bool draw_contact_forces,
                                                     RealType contact_force_scale,
                                                     RealType contact_force_max_length) {
    if (!std::isfinite(contact_force_scale) ||
        contact_force_scale < static_cast<RealType>(0.0)) {
        SetLastError("Physics debug contact_force_scale must be finite and non-negative.");
        return;
    }
    if (!std::isfinite(contact_force_max_length) ||
        contact_force_max_length < static_cast<RealType>(0.0)) {
        SetLastError("Physics debug contact_force_max_length must be finite and non-negative.");
        return;
    }
    imperative_world_settings_.debug_draw_contacts = draw_contacts;
    imperative_world_settings_.debug_draw_contact_forces = draw_contact_forces;
    imperative_world_settings_.debug_contact_force_scale = contact_force_scale;
    imperative_world_settings_.debug_contact_force_max_length = contact_force_max_length;
    RecomputeEffectivePhysicsWorldSettings();
    if (!faulted_) {
        last_error_.clear();
    }
}

void SimulationServer::SetGravity(const Vector3& gravity) {
    if (!gravity.allFinite()) {
        SetLastError("Simulation gravity must be finite.");
        return;
    }
    imperative_world_settings_.gravity = gravity;
    imperative_override_mask_.gravity = true;
    RecomputeEffectivePhysicsWorldSettings();
    if (!faulted_) {
        last_error_.clear();
    }
}

void SimulationServer::SetMuJoCoSolverSettings(const MuJoCoSolverSettings& settings) {
    PhysicsWorldSettingsOverrideMask mask;
    mask.SetAllMuJoCoSolver(true);
    SetMuJoCoSolverSettingsMasked(settings, mask);
}

void SimulationServer::SetMuJoCoSolverSettingsMasked(
        const MuJoCoSolverSettings& settings,
        const PhysicsWorldSettingsOverrideMask& mask) {
    std::string validation_error;
    if (!ValidateMuJoCoSolverSettings(settings, &validation_error)) {
        SetLastError(std::move(validation_error));
        return;
    }
    auto& dst = imperative_world_settings_.mujoco_solver;
    auto& dst_mask = imperative_override_mask_;
    auto apply_field = [&](bool set, const auto& val, auto& dst_val, bool& flag) {
        if (set) {
            dst_val = val;
            flag = true;
        }
    };
    apply_field(mask.solver, settings.solver, dst.solver, dst_mask.solver);
    apply_field(mask.integrator, settings.integrator, dst.integrator, dst_mask.integrator);
    apply_field(mask.cone, settings.cone, dst.cone, dst_mask.cone);
    apply_field(mask.jacobian, settings.jacobian, dst.jacobian, dst_mask.jacobian);
    apply_field(mask.iterations, settings.iterations, dst.iterations, dst_mask.iterations);
    apply_field(mask.line_search_iterations, settings.line_search_iterations, dst.line_search_iterations, dst_mask.line_search_iterations);
    apply_field(mask.no_slip_iterations, settings.no_slip_iterations, dst.no_slip_iterations, dst_mask.no_slip_iterations);
    apply_field(mask.convex_collision_iterations, settings.convex_collision_iterations, dst.convex_collision_iterations, dst_mask.convex_collision_iterations);
    apply_field(mask.tolerance, settings.tolerance, dst.tolerance, dst_mask.tolerance);
    apply_field(mask.line_search_tolerance, settings.line_search_tolerance, dst.line_search_tolerance, dst_mask.line_search_tolerance);
    apply_field(mask.no_slip_tolerance, settings.no_slip_tolerance, dst.no_slip_tolerance, dst_mask.no_slip_tolerance);
    apply_field(mask.convex_collision_tolerance, settings.convex_collision_tolerance, dst.convex_collision_tolerance, dst_mask.convex_collision_tolerance);
    apply_field(mask.impedance_ratio, settings.impedance_ratio, dst.impedance_ratio, dst_mask.impedance_ratio);
    apply_field(mask.enable_multiccd, settings.enable_multiccd, dst.enable_multiccd, dst_mask.enable_multiccd);
    apply_field(mask.disable_nativeccd, settings.disable_nativeccd, dst.disable_nativeccd, dst_mask.disable_nativeccd);
    apply_field(mask.disable_gravity, settings.disable_gravity, dst.disable_gravity, dst_mask.disable_gravity);
    apply_field(mask.enable_sleep, settings.enable_sleep, dst.enable_sleep, dst_mask.enable_sleep);
    apply_field(mask.enable_contact_override, settings.enable_contact_override, dst.enable_contact_override, dst_mask.enable_contact_override);
    apply_field(mask.override_margin, settings.override_margin, dst.override_margin, dst_mask.override_margin);
    apply_field(mask.override_solref, settings.override_solref, dst.override_solref, dst_mask.override_solref);
    apply_field(mask.override_solimp, settings.override_solimp, dst.override_solimp, dst_mask.override_solimp);
    apply_field(mask.override_friction, settings.override_friction, dst.override_friction, dst_mask.override_friction);
    apply_field(mask.memory_size_mb, settings.memory_size_mb, dst.memory_size_mb, dst_mask.memory_size_mb);

    RecomputeEffectivePhysicsWorldSettings();
    if (!faulted_) {
        last_error_.clear();
    }
}

void SimulationServer::SetDynamicAttachmentPoolSettings(const DynamicAttachmentPoolSettings& pool) {
    imperative_world_settings_.dynamic_attachment_pool = pool;
    imperative_override_mask_.dynamic_attachment_pool = true;
    RecomputeEffectivePhysicsWorldSettings();
    if (!faulted_) {
        last_error_.clear();
    }
}

void SimulationServer::ClearPhysicsWorldSettingsOverrides() {
    const PhysicsWorldSettings defaults;
    imperative_world_settings_.gravity = defaults.gravity;
    imperative_world_settings_.fixed_time_step = defaults.fixed_time_step;
    imperative_world_settings_.mujoco_solver = defaults.mujoco_solver;
    imperative_world_settings_.dynamic_attachment_pool = defaults.dynamic_attachment_pool;
    imperative_override_mask_.Clear();
    RecomputeEffectivePhysicsWorldSettings();
    if (!faulted_) {
        last_error_.clear();
    }
}

const JointControllerGains& SimulationServer::GetDefaultJointGains() const {
    return physics_world_settings_.default_joint_gains;
}

void SimulationServer::SetDefaultJointGains(const JointControllerGains& gains) {
    imperative_world_settings_.default_joint_gains = gains;
    RecomputeEffectivePhysicsWorldSettings();
    if (!faulted_) {
        last_error_.clear();
    }
}

RealType SimulationServer::GetFixedTimeStep() const {
    return physics_world_settings_.fixed_time_step;
}

void SimulationServer::SetFixedTimeStep(RealType fixed_time_step) {
    if (!std::isfinite(fixed_time_step) || fixed_time_step <= 0.0) {
        SetLastError("Simulation fixed time step must be finite and greater than zero.");
        return;
    }
    if (external_driver_.IsValid()) {
        if (fixed_time_step == physics_world_settings_.fixed_time_step) {
            if (!faulted_) {
                last_error_.clear();
            }
            return;
        }
        SetLastError("Cannot change the fixed time step while an external simulation session is active.");
        return;
    }

    imperative_world_settings_.fixed_time_step = fixed_time_step;
    imperative_override_mask_.fixed_time_step = true;
    RecomputeEffectivePhysicsWorldSettings();
    if (!faulted_) {
        last_error_.clear();
    }
}

RealType SimulationServer::GetTimeScale() const {
    return time_scale_;
}

void SimulationServer::SetTimeScale(RealType time_scale) {
    if (!std::isfinite(time_scale) || time_scale < 0.0) {
        SetLastError("Simulation time scale must be finite and non-negative.");
        return;
    }

    time_scale_ = time_scale;
    if (!faulted_) {
        last_error_.clear();
    }
}

int SimulationServer::GetMaxSubSteps() const {
    return max_sub_steps_;
}

void SimulationServer::SetMaxSubSteps(int max_sub_steps) {
    if (max_sub_steps <= 0) {
        SetLastError("Simulation max sub-steps must be greater than zero.");
        return;
    }
    if (external_driver_.IsValid()) {
        if (max_sub_steps == max_sub_steps_) {
            if (!faulted_) {
                last_error_.clear();
            }
            return;
        }
        SetLastError("Cannot change max sub-steps while an external simulation session is active.");
        return;
    }

    max_sub_steps_ = max_sub_steps;
    if (!faulted_) {
        last_error_.clear();
    }
}

int SimulationServer::GetLastStepCount() const {
    return last_step_count_;
}

bool SimulationServer::IsPaused() const {
    return paused_;
}

void SimulationServer::SetPaused(bool paused) {
    paused_ = paused;
    if (paused_) {
        accumulator_ = 0.0;
    }
}

SimulationServer::FixedStepCompletedCallbackId SimulationServer::SetFixedStepCompletedCallback(
        FixedStepCompletedCallback callback,
        bool bind_to_current_epoch) {
    if (!callback) {
        ClearFixedStepCompletedCallback();
        return 0;
    }
    FixedStepCompletedCallbackId id = next_fixed_step_completed_callback_id_++;
    if (id == 0) {
        id = next_fixed_step_completed_callback_id_++;
    }
    fixed_step_completed_callback_ =
            std::make_shared<FixedStepCompletedCallback>(std::move(callback));
    fixed_step_completed_callback_id_ = id;
    if (bind_to_current_epoch) {
        fixed_step_completed_bound_epoch_ = session_clock_epoch_;
    } else {
        fixed_step_completed_bound_epoch_.reset();
    }
    return id;
}

bool SimulationServer::IsFixedStepCompletedCallbackActive(
        FixedStepCompletedCallbackId callback_id) const {
    if (callback_id == 0 || fixed_step_completed_callback_id_ != callback_id) {
        return false;
    }
    return HasActiveFixedStepCompletedCallback();
}

bool SimulationServer::ClearFixedStepCompletedCallback(FixedStepCompletedCallbackId callback_id) {
    if (callback_id == 0 || fixed_step_completed_callback_id_ != callback_id) {
        return false;
    }
    ClearFixedStepCompletedCallback();
    return true;
}

void SimulationServer::ClearFixedStepCompletedCallback() {
    fixed_step_completed_callback_.reset();
    fixed_step_completed_callback_id_ = 0;
    fixed_step_completed_bound_epoch_.reset();
}

bool SimulationServer::HasActiveFixedStepCompletedCallback() const {
    if (!fixed_step_completed_callback_ || !(*fixed_step_completed_callback_)) {
        return false;
    }
    if (fixed_step_completed_bound_epoch_.has_value() &&
        *fixed_step_completed_bound_epoch_ != session_clock_epoch_) {
        return false;
    }
    return true;
}

std::shared_ptr<const SimulationStateFrame> SimulationServer::CaptureCompletedExternalStateFrame(
        const Ref<ExternalSimulationDriver>& driver,
        std::uint64_t expected_epoch,
        std::uint64_t expected_tick,
        RealType expected_time,
        const PhysicsStepResult& step_result) const {
    std::shared_ptr<const SimulationStateFrame> driver_frame;
    if (driver.IsValid()) {
        try {
            driver_frame = driver->CaptureStateFrame();
        } catch (const std::exception& error) {
            LOG_WARN("External driver CaptureStateFrame threw after completed step: {}", error.what());
        } catch (...) {
            LOG_WARN("External driver CaptureStateFrame threw an unknown exception after completed step.");
        }
    }

    auto make_clock_only_frame = [&]() {
        auto frame = std::make_shared<SimulationStateFrame>();
        frame->epoch = expected_epoch;
        frame->tick = expected_tick;
        frame->simulation_time = expected_time;
        frame->step = step_result;
        frame->has_full_physics_state = false;
        frame->has_contact_state = false;
        frame->episode_id = episode_id_;
        frame->physics_tick = expected_tick;
        frame->control_tick = expected_tick;
        return std::shared_ptr<const SimulationStateFrame>(std::move(frame));
    };

    if (!driver_frame) {
        return make_clock_only_frame();
    }

    // Require strict proof that the external state frame matches both the current server
    // session clock epoch (>= 1) and the just-completed step tick (>= 1). Never allow
    // epoch==0 or tick==0 (e.g., initialization/reset/default frames) or unmapped provider
    // epochs to impersonate freshly captured state for a completed step.
    if (driver_frame->epoch != expected_epoch ||
        driver_frame->tick != expected_tick ||
        (!driver_frame->has_full_physics_state && !driver_frame->has_contact_state)) {
        return make_clock_only_frame();
    }

    const std::uint64_t resolved_physics_tick =
            driver_frame->physics_tick > 0
                    ? driver_frame->physics_tick
                    : (driver_frame->state.physics_tick > 0
                               ? driver_frame->state.physics_tick
                               : expected_tick);

    if (driver_frame->epoch == expected_epoch &&
        driver_frame->tick == expected_tick &&
        driver_frame->simulation_time == expected_time &&
        driver_frame->episode_id == episode_id_ &&
        driver_frame->physics_tick == resolved_physics_tick &&
        driver_frame->control_tick == expected_tick &&
        driver_frame->state.physics_tick == resolved_physics_tick &&
        driver_frame->step.completed == step_result.completed &&
        driver_frame->step.state_valid == step_result.state_valid) {
        return driver_frame;
    }

    auto normalized = std::make_shared<SimulationStateFrame>();
    normalized->epoch = expected_epoch;
    normalized->tick = expected_tick;
    normalized->simulation_time = expected_time;
    normalized->step = step_result;
    normalized->state = driver_frame->state;
    normalized->state.physics_tick = resolved_physics_tick;
    normalized->has_full_physics_state = driver_frame->has_full_physics_state;
    normalized->has_contact_state = driver_frame->has_contact_state;
    normalized->episode_id = episode_id_;
    normalized->physics_tick = resolved_physics_tick;
    normalized->control_tick = expected_tick;
    return normalized;
}

void SimulationServer::NotifyFixedStepCompleted(
        const std::shared_ptr<const SimulationStateFrame>& frame) {
    if (!fixed_step_completed_callback_ || !(*fixed_step_completed_callback_)) {
        return;
    }
    if (fixed_step_completed_bound_epoch_.has_value() &&
        *fixed_step_completed_bound_epoch_ != session_clock_epoch_) {
        ClearFixedStepCompletedCallback();
        return;
    }
    if (!frame || frame->epoch != session_clock_epoch_) {
        return;
    }

    const std::uint64_t callback_epoch = session_clock_epoch_;
    const std::shared_ptr<FixedStepCompletedCallback> callback = fixed_step_completed_callback_;

    struct CompletedDispatchGuard {
        int& depth;
        explicit CompletedDispatchGuard(int& d) : depth(d) { ++depth; }
        ~CompletedDispatchGuard() { --depth; }
    } guard(completed_callback_dispatch_depth_);

    try {
        GOBOT_PROFILE_ZONE("SimulationServer::FixedStepCompletedCallback");
        (*callback)(frame);
    } catch (const std::exception& error) {
        if (session_clock_epoch_ == callback_epoch) {
            SetLastError(error.what());
            LatchFailure("fixed step completed callback");
        } else {
            LOG_ERROR("FixedStepCompleted callback threw after switching simulation session: {}", error.what());
        }
    } catch (...) {
        if (session_clock_epoch_ == callback_epoch) {
            SetLastError("Simulation fixed step completed callback threw an unknown exception.");
            LatchFailure("fixed step completed callback");
        } else {
            LOG_ERROR("FixedStepCompleted callback threw an unknown exception after switching simulation session.");
        }
    }
}

bool SimulationServer::IsFaulted() const {
    return faulted_;
}

bool SimulationServer::ShouldSyncSceneOnFixedStep() const {
    return sync_scene_on_fixed_step_;
}

void SimulationServer::SetSyncSceneOnFixedStep(bool sync_scene_on_fixed_step) {
    sync_scene_on_fixed_step_ = sync_scene_on_fixed_step;
}

bool SimulationServer::BuildWorldFromScene(const Node* scene_root) {
    if (IsWorkerRetiring() || (async_stepping_enabled_ && world_.IsValid())) {
        SetLastError("Clear the current asynchronous world and let it retire before building another world.");
        return false;
    }
    if (scene_root != nullptr && scene_root->IsDeletedInUndo()) {
        SetLastError("Physics scene root is no longer alive.");
        return false;
    }
    const ObjectID requested_scene_root_id =
            scene_root != nullptr ? scene_root->GetInstanceId() : ObjectID{};
    ClearExternalSession();
    scene_root = ResolveLiveNode<Node>(requested_scene_root_id);
    if (requested_scene_root_id != ObjectID{} && scene_root == nullptr) {
        SetLastError("Physics scene root was deleted while closing the previous simulation session.");
        return false;
    }
    ClearDeformableRuntimeVertices(scene_bindings_);
    runtime_scene_.Clear();
    scene_bindings_ = {};
    if (!PhysicsServer::IsBackendAvailable(backend_type_)) {
        SetLastError(fmt::format("Requested physics backend '{}' is not available or implemented.",
                                 BackendName(backend_type_)));
        scene_authored_world_settings_.reset();
        scene_authored_world_settings_path_.clear();
        RecomputeEffectivePhysicsWorldSettings();
        world_.Reset();
        return false;
    }

    CompiledPhysicsScene compiled_scene;
    std::string compile_error;
    if (!PhysicsSceneCompiler::Compile(scene_root, &compiled_scene, &compile_error)) {
        SetLastError(std::move(compile_error));
        scene_authored_world_settings_.reset();
        scene_authored_world_settings_path_.clear();
        RecomputeEffectivePhysicsWorldSettings();
        world_.Reset();
        return false;
    }

    scene_authored_world_settings_ = compiled_scene.snapshot.authored_world_settings;
    scene_authored_world_settings_path_ = compiled_scene.snapshot.authored_world_settings_path;
    built_memory_size_mb_.reset();
    built_dynamic_attachment_pool_.reset();
    pending_rebuild_fields_.clear();
    configured_physics_world_settings_ = ResolveEffectivePhysicsWorldSettings(
            imperative_world_settings_, imperative_override_mask_, scene_authored_world_settings_);
    physics_world_settings_ = configured_physics_world_settings_;

    world_ = async_stepping_enabled_ ? Ref<PhysicsWorld>(MakeRef<NullPhysicsWorld>())
                                    : PhysicsServer::CreateWorld(backend_type_, physics_world_settings_);
    if (!world_.IsValid()) {
        SetLastError("Failed to create physics world.");
        scene_authored_world_settings_.reset();
        scene_authored_world_settings_path_.clear();
        RecomputeEffectivePhysicsWorldSettings();
        return false;
    }
    if (!async_stepping_enabled_ && world_->GetBackendType() != backend_type_) {
        SetLastError(fmt::format("Requested physics backend '{}' is not available or implemented.",
                                 BackendName(backend_type_)));
        world_.Reset();
        scene_authored_world_settings_.reset();
        scene_authored_world_settings_path_.clear();
        RecomputeEffectivePhysicsWorldSettings();
        return false;
    }
    world_->SetSettings(physics_world_settings_);

    if (!world_->Build(std::move(compiled_scene.snapshot))) {
        SetLastError(world_->GetLastError());
        world_.Reset();
        scene_authored_world_settings_.reset();
        scene_authored_world_settings_path_.clear();
        RecomputeEffectivePhysicsWorldSettings();
        return false;
    }
    built_memory_size_mb_ = physics_world_settings_.mujoco_solver.memory_size_mb;
    built_dynamic_attachment_pool_ = physics_world_settings_.dynamic_attachment_pool;
    pending_rebuild_fields_.clear();
    scene_bindings_ = std::move(compiled_scene.bindings);

    ResetClock();
    if (!AttachWorker()) {
        world_.Reset();
        built_memory_size_mb_.reset();
        built_dynamic_attachment_pool_.reset();
        pending_rebuild_fields_.clear();
        scene_authored_world_settings_.reset();
        scene_authored_world_settings_path_.clear();
        RecomputeEffectivePhysicsWorldSettings();
        return false;
    }

    if (!runtime_scene_.Initialize(world_, scene_root)) {
        SetLastError(runtime_scene_.GetLastError());
        ClearWorld();
        return false;
    }

    last_error_.clear();
    return true;
}

bool SimulationServer::RebuildWorldFromScene(const Node* scene_root, bool preserve_state) {
    if (async_stepping_enabled_) {
        SetLastError("Stop asynchronous playback before rebuilding the authored scene.");
        return false;
    }
    if (scene_root != nullptr && scene_root->IsDeletedInUndo()) {
        SetLastError("Physics scene root is no longer alive.");
        return false;
    }
    const ObjectID requested_scene_root_id =
            scene_root != nullptr ? scene_root->GetInstanceId() : ObjectID{};
    ClearExternalSession();
    scene_root = ResolveLiveNode<Node>(requested_scene_root_id);
    if (requested_scene_root_id != ObjectID{} && scene_root == nullptr) {
        SetLastError("Physics scene root was deleted while closing the previous simulation session.");
        return false;
    }
    PhysicsSceneState previous_state;
    if (preserve_state && world_.IsValid()) {
        previous_state = world_->GetSceneState();
    }

    ClearDeformableRuntimeVertices(scene_bindings_);
    runtime_scene_.Clear();
    scene_bindings_ = {};

    CompiledPhysicsScene compiled_scene;
    std::string compile_error;
    if (!PhysicsSceneCompiler::Compile(scene_root, &compiled_scene, &compile_error)) {
        SetLastError(std::move(compile_error));
        scene_authored_world_settings_.reset();
        scene_authored_world_settings_path_.clear();
        RecomputeEffectivePhysicsWorldSettings();
        world_.Reset();
        return false;
    }

    scene_authored_world_settings_ = compiled_scene.snapshot.authored_world_settings;
    scene_authored_world_settings_path_ = compiled_scene.snapshot.authored_world_settings_path;
    built_memory_size_mb_.reset();
    built_dynamic_attachment_pool_.reset();
    pending_rebuild_fields_.clear();
    configured_physics_world_settings_ = ResolveEffectivePhysicsWorldSettings(
            imperative_world_settings_, imperative_override_mask_, scene_authored_world_settings_);
    physics_world_settings_ = configured_physics_world_settings_;

    world_ = PhysicsServer::CreateWorld(backend_type_, physics_world_settings_);
    if (!world_.IsValid()) {
        SetLastError("Failed to create physics world.");
        scene_authored_world_settings_.reset();
        scene_authored_world_settings_path_.clear();
        RecomputeEffectivePhysicsWorldSettings();
        return false;
    }
    if (world_->GetBackendType() != backend_type_) {
        SetLastError(fmt::format("Requested physics backend '{}' is not available or implemented.",
                                 BackendName(backend_type_)));
        world_.Reset();
        scene_authored_world_settings_.reset();
        scene_authored_world_settings_path_.clear();
        RecomputeEffectivePhysicsWorldSettings();
        return false;
    }
    if (!world_->Build(std::move(compiled_scene.snapshot))) {
        SetLastError(world_->GetLastError());
        world_.Reset();
        scene_authored_world_settings_.reset();
        scene_authored_world_settings_path_.clear();
        RecomputeEffectivePhysicsWorldSettings();
        return false;
    }
    built_memory_size_mb_ = physics_world_settings_.mujoco_solver.memory_size_mb;
    built_dynamic_attachment_pool_ = physics_world_settings_.dynamic_attachment_pool;
    pending_rebuild_fields_.clear();
    scene_bindings_ = std::move(compiled_scene.bindings);

    if (preserve_state && !world_->RestoreCompatibleState(previous_state)) {
        SetLastError(world_->GetLastError());
        world_.Reset();
        built_memory_size_mb_.reset();
        built_dynamic_attachment_pool_.reset();
        pending_rebuild_fields_.clear();
        scene_authored_world_settings_.reset();
        scene_authored_world_settings_path_.clear();
        RecomputeEffectivePhysicsWorldSettings();
        return false;
    }

    if (!runtime_scene_.Initialize(world_, scene_root)) {
        SetLastError(runtime_scene_.GetLastError());
        world_.Reset();
        built_memory_size_mb_.reset();
        built_dynamic_attachment_pool_.reset();
        pending_rebuild_fields_.clear();
        scene_authored_world_settings_.reset();
        scene_authored_world_settings_path_.clear();
        RecomputeEffectivePhysicsWorldSettings();
        return false;
    }

    ResetClock();
    if (!ApplyWorldStateToScene()) {
        return false;
    }
    last_error_.clear();
    return true;
}

const Node* SimulationServer::GetSceneRoot() const {
    if (external_driver_.IsValid()) {
        return ResolveLiveNode<Node>(external_scene_root_id_);
    }
    return ResolveLiveNode<Node>(scene_bindings_.scene_root_id);
}

void SimulationServer::ClearWorld() {
    ClearExternalSession();
    if (auto queued = dynamic_pointer_cast<QueuedPhysicsWorld>(world_)) queued->Retire();
    if (worker_ && !worker_->CanInstall()) worker_->Retire();
    completed_checkpoint_ = {};
    ClearDeformableRuntimeVertices(scene_bindings_);
    runtime_scene_.Clear();
    scene_bindings_ = {};
    world_.Reset();
    built_memory_size_mb_.reset();
    built_dynamic_attachment_pool_.reset();
    pending_rebuild_fields_.clear();
    scene_authored_world_settings_.reset();
    scene_authored_world_settings_path_.clear();
    RecomputeEffectivePhysicsWorldSettings();
    ResetClock();
}

bool SimulationServer::HasWorld() const {
    return world_.IsValid();
}

bool SimulationServer::IsWorldReady() const {
    if (!world_.IsValid() || faulted_) return false;
    if (auto queued = dynamic_pointer_cast<QueuedPhysicsWorld>(world_)) return queued->IsBackendReady();
    return world_->IsAvailable();
}

bool SimulationServer::HasExternalSession() const {
    return external_driver_.IsValid();
}

bool SimulationServer::IsSessionReady() const {
    return external_driver_.IsValid() ? external_session_ready_ && !faulted_ : IsWorldReady();
}

bool SimulationServer::IsSessionAsynchronous() const {
    return external_driver_.IsValid() ? external_driver_->IsAsynchronous() :
            dynamic_pointer_cast<QueuedPhysicsWorld>(world_).IsValid();
}

bool SimulationServer::HasActiveSession() const {
    return world_.IsValid() || external_driver_.IsValid();
}

std::uint64_t SimulationServer::BeginExternalSession(Ref<ExternalSimulationDriver> driver,
                                                     const Node* scene_root,
                                                     RealType fixed_time_step,
                                                     int max_sub_steps) {
    if (external_session_transitioning_) {
        SetLastError("Cannot begin an external simulation session while another session is closing.");
        return 0;
    }
    if (!driver.IsValid()) {
        SetLastError("External simulation session requires a driver.");
        return 0;
    }
    if (scene_root == nullptr || scene_root->IsDeletedInUndo()) {
        SetLastError("External simulation session requires a live scene root.");
        return 0;
    }
    const ObjectID requested_scene_root_id = scene_root->GetInstanceId();
    if (!std::isfinite(fixed_time_step) || fixed_time_step <= 0.0 || max_sub_steps <= 0) {
        SetLastError(
                "External simulation timing must use a finite positive fixed time step and positive max sub-steps.");
        return 0;
    }

    ClearWorld();
    scene_root = ResolveLiveNode<Node>(requested_scene_root_id);
    if (scene_root == nullptr) {
        SetLastError(
                "External simulation scene root was deleted while closing the previous session.");
        return 0;
    }
    saved_fixed_time_step_ = physics_world_settings_.fixed_time_step;
    saved_max_sub_steps_ = max_sub_steps_;
    external_timing_saved_ = true;
    external_fixed_time_step_ = fixed_time_step;
    physics_world_settings_.fixed_time_step = fixed_time_step;
    max_sub_steps_ = max_sub_steps;
    external_driver_ = std::move(driver);
    external_session_ready_ = !external_driver_->IsAsynchronous();
    external_reset_pending_ = false;
    external_scene_root_id_ = requested_scene_root_id;
    external_session_token_ = next_session_token_++;
    if (external_session_token_ == 0) {
        external_session_token_ = next_session_token_++;
    }
    const Ref<ExternalSimulationDriver> active_driver = external_driver_;
    const std::uint64_t active_token = external_session_token_;
    ResetClock();
    try {
        active_driver->OnSessionClockEpochChanged(session_clock_epoch_);
    } catch (const std::exception& error) {
        LOG_WARN("External driver OnSessionClockEpochChanged threw on session start: {}", error.what());
    } catch (...) {
        LOG_WARN("External driver OnSessionClockEpochChanged threw an unknown exception on session start.");
    }
    if (!IsExternalSessionCurrent(active_driver, active_token)) {
        SetLastError("Simulation session changed during external clock epoch notification.");
        return 0;
    }
    last_error_.clear();
    return active_token;
}

bool SimulationServer::EndExternalSession(std::uint64_t session_token) {
    if (!external_driver_.IsValid() || session_token == 0 || session_token != external_session_token_) {
        SetLastError("External simulation session token is stale.");
        return false;
    }
    ClearExternalSession();
    ResetClock();
    last_error_.clear();
    return true;
}

bool SimulationServer::ResetExternalSession(std::uint64_t session_token) {
    if (!external_driver_.IsValid() || session_token == 0 || session_token != external_session_token_) {
        SetLastError("External simulation session token is stale.");
        return false;
    }
    if (!EnsureActiveSessionReady()) {
        return false;
    }
    Ref<ExternalSimulationDriver> driver = external_driver_;
    const bool reset_succeeded = driver->Reset();
    if (!IsExternalSessionCurrent(driver, session_token)) {
        SetLastError("Simulation session changed during an external reset callback.");
        return false;
    }
    if (!reset_succeeded) {
        external_reset_pending_ = false;
        SetLastError(driver->GetLastError());
        LatchFailure("external reset");
        return false;
    }
    ResetClock(/*preserve_episodes=*/true);
    try {
        driver->OnSessionClockEpochChanged(session_clock_epoch_);
    } catch (const std::exception& error) {
        LOG_WARN("External driver OnSessionClockEpochChanged threw on reset: {}", error.what());
    } catch (...) {
        LOG_WARN("External driver OnSessionClockEpochChanged threw an unknown exception on reset.");
    }
    if (!IsExternalSessionCurrent(driver, session_token)) {
        SetLastError("Simulation session changed during an external clock epoch notification.");
        return false;
    }
    if (driver->IsAsynchronous()) {
        external_session_ready_ = false;
        external_reset_pending_ = true;
        last_error_.clear();
        return true;
    }
    if (!EnsureActiveSessionReady()) {
        LatchFailure("external reset synchronization");
        return false;
    }
    const bool sync_succeeded = driver->SyncScene();
    if (!IsExternalSessionCurrent(driver, session_token)) {
        SetLastError("Simulation session changed during an external scene sync callback.");
        return false;
    }
    if (!sync_succeeded) {
        SetLastError(driver->GetLastError());
        LatchFailure("external reset synchronization");
        return false;
    }
    ++episode_id_;
    if (!environment_clocks_.empty()) {
        environment_clocks_[0].episode = episode_id_;
    }
    last_error_.clear();
    return true;
}

bool SimulationServer::SyncExternalSession(std::uint64_t session_token) {
    if (!external_driver_.IsValid() || session_token == 0 || session_token != external_session_token_) {
        SetLastError("External simulation session token is stale.");
        return false;
    }
    return SyncSceneFromWorld();
}

bool SimulationServer::SetExternalSessionDiagnostics(
        std::uint64_t session_token,
        ExternalSessionDiagnostics diagnostics) {
    if (!external_driver_.IsValid() || session_token == 0 ||
        session_token != external_session_token_) {
        SetLastError("External simulation session token is stale.");
        return false;
    }
    diagnostics.last_step_latency_ms = external_diagnostics_.last_step_latency_ms;
    diagnostics.average_step_latency_ms = external_diagnostics_.average_step_latency_ms;
    external_diagnostics_ = std::move(diagnostics);
    last_error_.clear();
    return true;
}

const ExternalSessionDiagnostics& SimulationServer::GetExternalSessionDiagnostics() const {
    return external_diagnostics_;
}

Ref<PhysicsWorld> SimulationServer::GetWorld() const {
    return world_;
}

std::shared_ptr<const SimulationStateFrame> SimulationServer::CaptureStateFrame() const {
    if (external_driver_.IsValid()) {
        std::shared_ptr<const SimulationStateFrame> driver_frame =
                external_driver_->CaptureStateFrame();
        if (!driver_frame) {
            return {};
        }
        const std::uint64_t resolved_physics_tick =
                driver_frame->physics_tick > 0
                        ? driver_frame->physics_tick
                        : (driver_frame->state.physics_tick > 0
                                   ? driver_frame->state.physics_tick
                                   : driver_frame->tick);
        const std::uint64_t resolved_control_tick = driver_frame->tick;
        const std::uint64_t resolved_episode_id =
                driver_frame->epoch == session_clock_epoch_
                        ? episode_id_
                        : driver_frame->episode_id;
        if (driver_frame->episode_id == resolved_episode_id &&
            driver_frame->physics_tick == resolved_physics_tick &&
            driver_frame->control_tick == resolved_control_tick &&
            driver_frame->state.physics_tick == resolved_physics_tick) {
            return driver_frame;
        }
        auto normalized = std::make_shared<SimulationStateFrame>(*driver_frame);
        normalized->episode_id = resolved_episode_id;
        normalized->physics_tick = resolved_physics_tick;
        normalized->control_tick = resolved_control_tick;
        normalized->state.physics_tick = resolved_physics_tick;
        return normalized;
    }
    if (!world_.IsValid()) {
        return {};
    }
    if (auto queued = dynamic_pointer_cast<QueuedPhysicsWorld>(world_)) return queued->GetFrame();
    const PhysicsSceneState& scene_state = world_->GetSceneState();
    auto frame = std::make_shared<SimulationStateFrame>();
    frame->epoch = session_clock_epoch_;
    frame->tick = frame_count_;
    frame->simulation_time = simulation_time_;
    frame->step = last_physics_step_result_;
    frame->state = scene_state;
    frame->episode_id = episode_id_;
    frame->physics_tick = scene_state.physics_tick;
    frame->control_tick = frame_count_;
    return frame;
}

bool SimulationServer::CaptureSimulationPoseSnapshot(
        std::size_t environment_index,
        SimulationPoseSnapshot* out_snapshot,
        std::string* out_error) const {
    auto fail = [out_error](std::string message) {
        if (out_error != nullptr) {
            *out_error = std::move(message);
        }
        return false;
    };
    if (out_snapshot == nullptr) {
        return fail("SimulationPoseSnapshot output pointer is null.");
    }
    *out_snapshot = {};

    if (external_driver_.IsValid()) {
        if (environment_index != 0) {
            return fail("External simulation sessions only expose environment 0.");
        }
        const Node* root = ResolveLiveNode<Node>(external_scene_root_id_);
        if (root == nullptr) {
            return fail("External simulation scene is no longer alive.");
        }
        const auto frame = external_driver_->CaptureStateFrame();
        out_snapshot->scene_root = root;
        if (frame) {
            out_snapshot->physics_state =
                    std::shared_ptr<const PhysicsSceneState>(frame, &frame->state);
        }
        out_snapshot->simulation_time = frame ? static_cast<double>(frame->simulation_time)
                                              : static_cast<double>(simulation_time_);
        out_snapshot->simulation_tick = frame ? frame->tick : frame_count_;
        out_snapshot->simulation_epoch = frame ? frame->epoch : session_clock_epoch_;
        out_snapshot->environment_epoch = GetEnvironmentEpoch(0);
        out_snapshot->environment_id = 0;
        out_snapshot->has_simulation_state = true;
        return true;
    }

    if (!world_.IsValid()) {
        return fail("Simulation world has not been built from a scene.");
    }
    const Node* root = ResolveLiveNode<Node>(scene_bindings_.scene_root_id);
    if (root == nullptr) {
        return fail("Compiled physics scene root is no longer alive.");
    }

    const std::size_t env_count = std::max<std::size_t>(world_->GetEnvironmentCount(), 1u);
    if (environment_index >= env_count) {
        return fail(fmt::format("Environment index {} out of range (count={}).",
                                environment_index, env_count));
    }

    std::shared_ptr<const SimulationStateFrame> state_frame;
    const PhysicsSceneState* scene_state = nullptr;
    double sim_time = static_cast<double>(simulation_time_);
    std::uint64_t sim_tick = frame_count_;
    std::uint64_t sim_epoch = session_clock_epoch_;

    if (environment_index == 0) {
        state_frame = CaptureStateFrame();
        if (!state_frame) {
            return fail("Simulation state frame is not available.");
        }
        scene_state = &state_frame->state;
        sim_time = static_cast<double>(state_frame->simulation_time);
        sim_tick = state_frame->tick;
        sim_epoch = state_frame->epoch;
        if (!environment_clocks_.empty() && environment_clocks_[0].tick > sim_tick) {
            sim_time = environment_clocks_[0].simulation_time;
            sim_tick = environment_clocks_[0].tick;
        }
    } else {
        scene_state = world_->GetEnvironmentState(environment_index);
        if (scene_state == nullptr) {
            return fail(fmt::format("Physics state for environment {} is not available.",
                                    environment_index));
        }
        if (environment_index < environment_clocks_.size()) {
            sim_time = environment_clocks_[environment_index].simulation_time;
            sim_tick = environment_clocks_[environment_index].tick;
        } else {
            sim_time = 0.0;
            sim_tick = 0;
        }
    }

    const PhysicsSceneSnapshot& scene_snapshot = world_->GetSceneSnapshot();
    ResolvedSceneBindings resolved_bindings;
    std::string binding_error;
    if (!ResolveSceneBindings(scene_bindings_, scene_snapshot, &resolved_bindings, &binding_error)) {
        return fail(std::move(binding_error));
    }

    std::unordered_map<const Node3D*, Affine3> overrides;
    for (std::size_t robot_index = 0; robot_index < scene_state->robots.size(); ++robot_index) {
        const PhysicsRobotState& robot_state = scene_state->robots[robot_index];
        const PhysicsRobotSnapshot* robot_snapshot =
                FindRobotSnapshot(scene_snapshot, robot_index, robot_state.name);
        ResolvedRobotSceneBinding* scene_binding =
                FindRobotSceneBinding(resolved_bindings, scene_snapshot, robot_index, robot_state.name);
        Robot3D* robot = scene_binding != nullptr ? scene_binding->robot : nullptr;
        RigidBody3D* rigid_body =
                scene_binding != nullptr ? scene_binding->rigid_body : nullptr;
        if (robot == nullptr && rigid_body == nullptr) {
            continue;
        }

        if (rigid_body != nullptr) {
            if (const PhysicsLinkState* body_state =
                        FindLinkState(robot_state, rigid_body->GetName())) {
                overrides.insert_or_assign(rigid_body, body_state->global_transform);
            }
            continue;
        }

        if (robot_snapshot != nullptr && scene_binding != nullptr) {
            for (const PhysicsJointSnapshot& joint_snapshot : robot_snapshot->joints) {
                if (static_cast<JointType>(joint_snapshot.joint_type) != JointType::Floating) {
                    continue;
                }
                const PhysicsLinkState* floating_link_state =
                        FindLinkState(robot_state, joint_snapshot.child_link);
                if (floating_link_state == nullptr) {
                    continue;
                }
                Joint3D* joint =
                        FindJointSceneNode(*scene_binding, *robot_snapshot, joint_snapshot.name);
                const PhysicsLinkSnapshot* floating_link_snapshot =
                        FindLinkSnapshot(*robot_snapshot, joint_snapshot.child_link);
                if (joint != nullptr && floating_link_snapshot != nullptr) {
                    const Affine3 joint_to_child =
                            joint_snapshot.global_transform.inverse() *
                            floating_link_snapshot->global_transform;
                    overrides.insert_or_assign(
                            joint, floating_link_state->global_transform * joint_to_child.inverse());
                }
            }
        }

        for (const PhysicsLinkState& link_state : robot_state.links) {
            if (link_state.role == PhysicsLinkRole::VirtualRoot) {
                continue;
            }
            Link3D* link = robot_snapshot != nullptr && scene_binding != nullptr
                                   ? FindLinkSceneNode(
                                             *scene_binding, *robot_snapshot, link_state.link_name)
                                   : nullptr;
            if (link != nullptr) {
                overrides.insert_or_assign(link, link_state.global_transform);
            }
        }
    }

    out_snapshot->scene_root = root;
    out_snapshot->world_transform_overrides = std::move(overrides);
    if (state_frame) {
        out_snapshot->physics_state =
                std::shared_ptr<const PhysicsSceneState>(state_frame, &state_frame->state);
    } else if (scene_state != nullptr) {
        out_snapshot->physics_state = std::make_shared<PhysicsSceneState>(*scene_state);
    }
    out_snapshot->simulation_time = sim_time;
    out_snapshot->simulation_tick = sim_tick;
    out_snapshot->simulation_epoch = sim_epoch;
    out_snapshot->environment_epoch = GetEnvironmentEpoch(environment_index);
    out_snapshot->environment_id = static_cast<std::uint32_t>(environment_index);
    out_snapshot->has_simulation_state = true;
    return true;
}

std::uint64_t SimulationServer::GetEnvironmentEpoch(std::size_t environment_index) const {
    if (environment_index < environment_clocks_.size()) {
        return environment_clocks_[environment_index].epoch;
    }
    if (environment_index < environment_epoch_watermarks_.size() &&
        environment_epoch_watermarks_[environment_index] > 0) {
        return environment_epoch_watermarks_[environment_index];
    }
    return 1;
}

std::uint64_t SimulationServer::GetEpisodeId(std::size_t environment_index) const {
    if (environment_index < environment_clocks_.size()) {
        return environment_clocks_[environment_index].episode;
    }
    return environment_index == 0 ? episode_id_ : 0;
}

SimulationScene* SimulationServer::GetRuntimeScene() {
    return runtime_scene_.IsValid() ? &runtime_scene_ : nullptr;
}

const SimulationScene* SimulationServer::GetRuntimeScene() const {
    return runtime_scene_.IsValid() ? &runtime_scene_ : nullptr;
}

bool SimulationServer::Reset() {
    if (!EnsureActiveSessionReady()) {
        return false;
    }

    if (external_driver_.IsValid()) {
        return ResetExternalSession(external_session_token_);
    }

    // Both synchronous and asynchronous resets write the reset state back into the authoring scene.
    if (!EnsureCompiledSceneRootLive()) {
        return false;
    }

    if (auto queued = dynamic_pointer_cast<QueuedPhysicsWorld>(world_)) {
        SimulationWorker::Request request;
        request.operation = SimulationWorker::Operation::Reset;
        request.epoch = session_clock_epoch_ + 1;
        if (request.epoch == 0) ++request.epoch;
        request.settings = physics_world_settings_;
        if (!worker_->RequestControl(std::move(request))) {
            SetLastError("A simulation reset or restore is already pending.");
            return false;
        }
        ResetClock(/*preserve_episodes=*/true);
        for (EnvironmentClock& clock : environment_clocks_) {
            ++clock.episode;
        }
        episode_id_ = environment_clocks_.empty() ? (episode_id_ + 1) : environment_clocks_[0].episode;
        queued->DiscardCommands();
        completed_checkpoint_ = {};
        last_error_.clear();
        return true;
    }

    world_->Reset();
    if (!world_->GetLastError().empty()) {
        SetLastError(world_->GetLastError());
        LatchFailure("reset");
        return false;
    }
    ResetClock(/*preserve_episodes=*/true);
    for (EnvironmentClock& clock : environment_clocks_) {
        ++clock.episode;
    }
    episode_id_ = environment_clocks_.empty() ? (episode_id_ + 1) : environment_clocks_[0].episode;
    if (!ApplyWorldStateToScene()) {
        LatchFailure("reset synchronization");
        return false;
    }
    last_error_.clear();
    return true;
}

void SimulationServer::CancelCurrentFixedStep() {
    if (pre_step_callback_dispatch_depth_ > 0) {
        cancel_pending_fixed_step_ = true;
    }
}

bool SimulationServer::StepOnce() {
    return StepOnce(FixedStepCallback{});
}

bool SimulationServer::StepOnce(const FixedStepCallback& fixed_step_callback) {
    if (completed_callback_dispatch_depth_ > 0) {
        SetLastError("Cannot recursively step simulation from inside a fixed-step completed callback.");
        return false;
    }
    if (pre_step_callback_dispatch_depth_ > 0) {
        SetLastError("Cannot recursively step simulation from inside a pre-step fixed-step callback.");
        return false;
    }
    if (dynamic_pointer_cast<QueuedPhysicsWorld>(world_).IsValid() ||
        (external_driver_.IsValid() && external_driver_->IsAsynchronous())) {
        SetLastError("Use RequestStep for asynchronous playback; StepOnce remains a synchronous headless API.");
        return false;
    }
    if (faulted_) {
        last_step_count_ = 0;
        return false;
    }
    const std::uint64_t step_epoch = session_clock_epoch_;
    const FixedStepResult result = StepFixed(
            fixed_step_callback ? &fixed_step_callback : nullptr);
    if (result.post_step_session_changed) {
        return true;
    }
    if (result.session_changed || session_clock_epoch_ != step_epoch) {
        if (session_clock_epoch_ == step_epoch) {
            ResetClock();
        }
        return false;
    }
    if (result.cancelled) {
        last_step_count_ = 0;
        return false;
    }

    if (result.advanced) {
        accumulator_ = 0.0;
        last_step_count_ = 1;
    } else {
        last_step_count_ = 0;
    }
    if (!result.succeeded) {
        LatchFailure("fixed step");
        return false;
    }

    last_error_.clear();
    return true;
}

int SimulationServer::Step(RealType delta_time) {
    return Step(delta_time, FixedStepCallback{});
}

int SimulationServer::Step(RealType delta_time, const FixedStepCallback& fixed_step_callback) {
    if (completed_callback_dispatch_depth_ > 0) {
        SetLastError("Cannot recursively step simulation from inside a fixed-step completed callback.");
        return 0;
    }
    if (pre_step_callback_dispatch_depth_ > 0) {
        SetLastError("Cannot recursively step simulation from inside a pre-step fixed-step callback.");
        return 0;
    }
    if (dynamic_pointer_cast<QueuedPhysicsWorld>(world_).IsValid() ||
        (external_driver_.IsValid() && external_driver_->IsAsynchronous())) {
        return AdvanceRealtime(delta_time, fixed_step_callback);
    }
    GOBOT_PROFILE_ZONE("SimulationServer::Step");
    if (!std::isfinite(delta_time)) {
        SetLastError("Simulation frame delta must be finite.");
        last_step_count_ = 0;
        LatchFailure("frame step");
        return 0;
    }
    if (paused_ || delta_time <= 0.0 || time_scale_ <= 0.0) {
        last_step_count_ = 0;
        return 0;
    }

    if (faulted_) {
        paused_ = true;
        accumulator_ = 0.0;
        last_step_count_ = 0;
        return 0;
    }

    if (!EnsureActiveSessionReady()) {
        last_step_count_ = 0;
        LatchFailure("fixed step");
        return 0;
    }

    const std::uint64_t step_epoch = session_clock_epoch_;
    accumulator_ += delta_time * time_scale_;

    int steps = 0;
    while (!paused_ && !faulted_ &&
           accumulator_ + CMP_EPSILON >= physics_world_settings_.fixed_time_step &&
           steps < max_sub_steps_) {
        const RealType fixed_delta = physics_world_settings_.fixed_time_step;
        const FixedStepResult result = StepFixed(
                fixed_step_callback ? &fixed_step_callback : nullptr);
        if (result.post_step_session_changed) {
            if (result.advanced) {
                ++steps;
            }
            return steps;
        }
        if (result.session_changed || session_clock_epoch_ != step_epoch) {
            if (session_clock_epoch_ == step_epoch) {
                ResetClock();
            }
            return 0;
        }
        if (result.cancelled) {
            break;
        }
        if (result.advanced) {
            accumulator_ = std::max<RealType>(0.0, accumulator_ - fixed_delta);
            ++steps;
        }
        if (!result.succeeded) {
            last_step_count_ = steps;
            LatchFailure("fixed step");
            return steps;
        }
    }

    if (paused_ || faulted_) {
        accumulator_ = 0.0;
    } else if (steps == max_sub_steps_ && accumulator_ >= physics_world_settings_.fixed_time_step) {
        accumulator_ = 0.0;
    }

    if (steps > 0 && !faulted_) {
        last_error_.clear();
    }

    last_step_count_ = steps;
    GOBOT_PROFILE_PLOT("physics_steps_per_frame", steps);
    return steps;
}

bool SimulationServer::ConfigureEnvironmentBatch(std::size_t environment_count) {
    if (!EnsureWorldReady()) {
        return false;
    }

    if (!world_->ConfigureEnvironmentBatch(environment_count)) {
        SetLastError(world_->GetLastError());
        return false;
    }

    const std::size_t actual_count = std::max<std::size_t>(world_->GetEnvironmentCount(), 1u);
    environment_clocks_.resize(actual_count);
    for (std::size_t i = 0; i < actual_count; ++i) {
        environment_clocks_[i] = EnvironmentClock{0.0, 0, AllocateNextEnvironmentEpoch(i), 0};
    }
    simulation_time_ = 0.0;
    frame_count_ = 0;
    episode_id_ = 0;

    last_error_.clear();
    return true;
}

bool SimulationServer::SetAsyncSteppingEnabled(bool enabled) {
    if (enabled == async_stepping_enabled_) return true;
    if (HasActiveSession() || IsWorkerRetiring()) {
        SetLastError("Change scheduling mode only after the current simulation session has stopped.");
        return false;
    }
    async_stepping_enabled_ = enabled;
    last_error_.clear();
    return true;
}

bool SimulationServer::IsWorkerRetiring() const {
    return worker_ && !world_.IsValid() && !worker_->CanInstall();
}

bool SimulationServer::IsAsyncOperationPending() const {
    if (external_driver_.IsValid() && external_driver_->IsAsynchronous()) {
        try { return !external_driver_->CanRequestStep(); } catch (...) { return false; }
    }
    return worker_ && dynamic_pointer_cast<QueuedPhysicsWorld>(world_).IsValid() && worker_->IsPending();
}

bool SimulationServer::AttachWorker() {
    if (!async_stepping_enabled_) return true;
    if (!worker_) worker_ = std::make_unique<SimulationWorker>();
    if (!worker_->CanInstall()) {
        SetLastError("The previous physics world is still retiring.");
        return false;
    }
    auto initial_frame = std::make_shared<SimulationStateFrame>();
    initial_frame->epoch = session_clock_epoch_;
    initial_frame->tick = frame_count_;
    initial_frame->simulation_time = simulation_time_;
    initial_frame->state = world_->GetSceneState();
    initial_frame->episode_id = episode_id_;
    initial_frame->physics_tick = initial_frame->state.physics_tick;
    initial_frame->control_tick = frame_count_;
    std::shared_ptr<const SimulationStateFrame> frame = std::move(initial_frame);
    auto queued = MakeRef<QueuedPhysicsWorld>(backend_type_, *world_.Get(), frame);
    SimulationWorker::Request request;
    request.operation = SimulationWorker::Operation::Install;
    request.epoch = session_clock_epoch_;
    request.settings = physics_world_settings_;
    request.backend = backend_type_;
    request.install_snapshot = world_->GetSceneSnapshot();
    if (!worker_->Submit(std::move(request))) {
        SetLastError("Physics worker could not accept the compiled world.");
        return false;
    }
    world_ = queued;
    return true;
}

int SimulationServer::PollWorker() {
    if (completed_callback_dispatch_depth_ > 0) {
        SetLastError("Cannot recursively poll simulation worker from inside a fixed-step completed callback.");
        return 0;
    }
    if (pre_step_callback_dispatch_depth_ > 0) {
        SetLastError("Cannot recursively poll simulation worker from inside a pre-step fixed-step callback.");
        return 0;
    }
    if (external_driver_.IsValid() && external_driver_->IsAsynchronous()) return PollExternalWorker();
    if (!worker_) return 0;
    auto completion = worker_->Poll();
    auto queued = dynamic_pointer_cast<QueuedPhysicsWorld>(world_);
    if (!queued) return 0;
    if (!completion) {
        if (deferred_scene_sync_pending_ && !faulted_ && !IsCompiledSceneRootTombstoned()) {
            if (!SyncSceneFromWorld()) {
                LatchFailure("scene synchronization");
            }
        }
        return 0;
    }
    if (completion->frame->epoch != session_clock_epoch_) return 0;
    const auto& frame = completion->frame;
    last_physics_step_result_ = frame->step;
    simulation_time_ = frame->simulation_time;
    frame_count_ = frame->tick;
    episode_id_ = frame->episode_id;
    if (!environment_clocks_.empty()) {
        environment_clocks_[0].simulation_time = static_cast<double>(simulation_time_);
        environment_clocks_[0].tick = frame_count_;
        environment_clocks_[0].episode = episode_id_;
    }
    const int advanced = completion->operation == SimulationWorker::Operation::Step &&
            frame->step.completed && frame->step.state_valid ? 1 : 0;
    const bool backend_initialized = frame->step.completed && frame->step.state_valid &&
            (completion->operation == SimulationWorker::Operation::Install ||
             completion->operation == SimulationWorker::Operation::Reset ||
             completion->operation == SimulationWorker::Operation::RestoreCheckpoint);
    if (backend_initialized) queued->SetBackendReady(completion->capabilities, std::move(completion->artifact));
    if (frame->step.state_valid) {
        queued->Publish(frame);
        if (sync_scene_on_fixed_step_ || backend_initialized || !frame->step.completed ||
            deferred_scene_sync_pending_) {
            if (IsCompiledSceneRootTombstoned()) {
                // Undo can still revive the root with the same ObjectID; defer the scene write
                // instead of faulting the world. Permanent destruction faults on the next poll
                // or SyncSceneFromWorld().
                deferred_scene_sync_pending_ = true;
            } else if (!SyncSceneFromWorld()) {
                LatchFailure("scene synchronization");
                return advanced;
            }
        }
    }
    if (!frame->step.completed || !frame->step.state_valid) {
        SetLastError(frame->step.error.empty() ? "Asynchronous physics operation failed." : frame->step.error);
        LatchFailure("asynchronous physics");
        return advanced;
    }
    if (completion->operation == SimulationWorker::Operation::CaptureCheckpoint) {
        completed_checkpoint_ = std::move(completion->checkpoint);
    }
    if (advanced > 0 && HasActiveFixedStepCompletedCallback()) {
        NotifyFixedStepCompleted(frame);
    }
    return advanced;
}

int SimulationServer::PollExternalWorker() {
    if (completed_callback_dispatch_depth_ > 0) {
        SetLastError("Cannot recursively poll external simulation worker from inside a fixed-step completed callback.");
        return 0;
    }
    if (pre_step_callback_dispatch_depth_ > 0) {
        SetLastError("Cannot recursively poll external simulation worker from inside a pre-step fixed-step callback.");
        return 0;
    }
    const auto driver = external_driver_;
    const auto token = external_session_token_;
    const auto epoch = session_clock_epoch_;
    std::optional<ExternalSimulationCompletion> result;
    try {
        result = driver->PollCompletion();
    } catch (const std::exception& error) {
        if (IsExternalSessionCurrent(driver, token) && session_clock_epoch_ == epoch) {
            external_reset_pending_ = false;
            SetLastError(error.what());
            LatchFailure("provider completion");
        }
        return 0;
    } catch (...) {
        if (IsExternalSessionCurrent(driver, token) && session_clock_epoch_ == epoch) {
            external_reset_pending_ = false;
            SetLastError("Provider completion threw an unknown exception.");
            LatchFailure("provider completion");
        }
        return 0;
    }
    if (!result || !IsExternalSessionCurrent(driver, token) || session_clock_epoch_ != epoch) return 0;
    const auto& step = result->step;
    const auto dt = physics_world_settings_.fixed_time_step;
    const auto tolerance = std::max(RealType(1e-8), dt * RealType(1e-5));
    const auto clock_tolerance = std::max(tolerance, std::numeric_limits<RealType>::epsilon() *
            std::max(std::abs(result->simulation_time), std::abs(simulation_time_)) * RealType(4));
    if (!std::isfinite(result->simulation_time) || result->simulation_time < 0 ||
        !std::isfinite(step.advanced_time) || step.advanced_time < 0 ||
        step.advanced_time > dt + tolerance ||
        (result->physics_step && (result->tick < frame_count_ || result->tick > frame_count_ + 1 ||
         std::abs(result->simulation_time - simulation_time_ - step.advanced_time) > clock_tolerance ||
         (step.completed && (!step.state_valid || result->tick != frame_count_ + 1 ||
                            std::abs(step.advanced_time - dt) > tolerance))))) {
        external_reset_pending_ = false;
        SetLastError("Provider returned an invalid asynchronous clock or advancement.");
        LatchFailure("provider completion");
        return 0;
    }
    const bool completing_async_reset = external_reset_pending_ && !result->physics_step;
    if (!result->physics_step) {
        external_reset_pending_ = false;
    }
    last_physics_step_result_ = step;
    if (!result->physics_step && step.completed && step.state_valid) external_session_ready_ = true;
    simulation_time_ = result->simulation_time;
    frame_count_ = result->tick;
    if (!environment_clocks_.empty()) {
        environment_clocks_[0].simulation_time = static_cast<double>(simulation_time_);
        environment_clocks_[0].tick = frame_count_;
    }
    const int advanced = result->physics_step && step.completed && step.state_valid ? 1 : 0;
    external_diagnostics_.last_step_latency_ms = step.diagnostics.total_step_time_seconds * 1000;
    if (result->physics_step) {
        external_step_latency_sum_ms_ += external_diagnostics_.last_step_latency_ms;
        ++external_step_latency_count_;
        external_diagnostics_.average_step_latency_ms = external_step_latency_sum_ms_ / external_step_latency_count_;
    }
    if (step.state_valid && (sync_scene_on_fixed_step_ || !result->physics_step || !step.completed)) {
        if (!EnsureActiveSessionReady()) {
            LatchFailure("provider scene synchronization");
            return advanced;
        }
        bool synchronized = false;
        std::string synchronization_error;
        try { synchronized = driver->SyncScene(); }
        catch (const std::exception& error) { synchronization_error = error.what(); }
        catch (...) { synchronization_error = "Provider scene synchronization threw an unknown exception."; }
        if (!IsExternalSessionCurrent(driver, token) || session_clock_epoch_ != epoch) return advanced;
        if (!synchronized) {
            SetLastError(synchronization_error.empty() ? driver->GetLastError() : synchronization_error);
            LatchFailure("provider scene synchronization");
            return advanced;
        }
    }
    if (!step.completed || !step.state_valid) {
        SetLastError(step.error.empty() ? "Asynchronous provider failed." : step.error);
        LatchFailure("asynchronous provider");
        return advanced;
    }
    if (completing_async_reset) {
        ++episode_id_;
        if (!environment_clocks_.empty()) {
            environment_clocks_[0].episode = episode_id_;
        }
    }
    if (advanced > 0 && HasActiveFixedStepCompletedCallback()) {
        const auto completed_frame = CaptureCompletedExternalStateFrame(
                driver, epoch, frame_count_, simulation_time_, last_physics_step_result_);
        NotifyFixedStepCompleted(completed_frame);
    }
    return advanced;
}

int SimulationServer::AdvanceRealtime(RealType delta_time, const FixedStepCallback& callback) {
    if (completed_callback_dispatch_depth_ > 0) {
        SetLastError("Cannot recursively advance simulation from inside a fixed-step completed callback.");
        return 0;
    }
    if (pre_step_callback_dispatch_depth_ > 0) {
        SetLastError("Cannot recursively advance simulation from inside a pre-step fixed-step callback.");
        return 0;
    }
    const bool external_async = external_driver_.IsValid() && external_driver_->IsAsynchronous();
    if (!dynamic_pointer_cast<QueuedPhysicsWorld>(world_).IsValid() && !external_async) return Step(delta_time, callback);
    const auto epoch = session_clock_epoch_;
    const int polled = PollWorker();
    if (epoch != session_clock_epoch_) return polled;
    last_step_count_ = polled;
    if (!std::isfinite(delta_time)) {
        SetLastError("Simulation frame delta must be finite.");
        LatchFailure("frame step");
        return last_step_count_;
    }
    if (paused_ || faulted_ || delta_time <= 0 || time_scale_ <= 0) return last_step_count_;
    const RealType dt = physics_world_settings_.fixed_time_step;
    // Bound wall-time debt. Overload slows simulation time, never changes the physics timestep.
    accumulator_ = std::min(accumulator_ + delta_time * time_scale_, dt * RealType(max_sub_steps_));
    if (accumulator_ + CMP_EPSILON >= dt) {
        if (RequestStep(callback)) accumulator_ = std::max(RealType(0), accumulator_ - dt);
    }
    return last_step_count_;
}

bool SimulationServer::RequestStep(const FixedStepCallback& callback) {
    if (completed_callback_dispatch_depth_ > 0) {
        SetLastError("Cannot recursively request a simulation step from inside a fixed-step completed callback.");
        return false;
    }
    if (pre_step_callback_dispatch_depth_ > 0) {
        SetLastError("Cannot recursively request a simulation step from inside a pre-step fixed-step callback.");
        return false;
    }
    if (external_driver_.IsValid() && external_driver_->IsAsynchronous()) {
        const auto driver = external_driver_;
        const auto token = external_session_token_;
        const auto epoch = session_clock_epoch_;
        const bool was_paused = paused_;
        try {
            if (faulted_ || !driver->CanRequestStep() || !EnsureActiveSessionReady()) return false;
            bool step_cancelled = false;
            if (callback) {
                PreStepDispatchGuard pre_guard(pre_step_callback_dispatch_depth_, cancel_pending_fixed_step_);
                callback(physics_world_settings_.fixed_time_step);
                step_cancelled = cancel_pending_fixed_step_;
            }
            if (!IsExternalSessionCurrent(driver, token) || session_clock_epoch_ != epoch ||
                faulted_ || step_cancelled || (!was_paused && paused_) || !EnsureActiveSessionReady()) {
                return false;
            }
            const bool accepted = driver->Step(physics_world_settings_.fixed_time_step);
            if (!IsExternalSessionCurrent(driver, token) || session_clock_epoch_ != epoch) return false;
            if (!accepted) {
                SetLastError(driver->GetLastError());
                LatchFailure("provider command submission");
            }
            return accepted;
        } catch (const std::exception& error) {
            if (IsExternalSessionCurrent(driver, token) && session_clock_epoch_ == epoch) {
                SetLastError(error.what());
                LatchFailure("provider command submission");
            }
            return false;
        } catch (...) {
            if (IsExternalSessionCurrent(driver, token) && session_clock_epoch_ == epoch) {
                SetLastError("Provider command submission threw an unknown exception.");
                LatchFailure("provider command submission");
            }
            return false;
        }
    }
    auto queued = dynamic_pointer_cast<QueuedPhysicsWorld>(world_);
    if (!queued) return StepOnce(callback);
    if (faulted_ || !queued->IsBackendReady() || !worker_->CanSubmit() || !EnsureWorldReady() ||
        (sync_scene_on_fixed_step_ && !EnsureCompiledSceneRootLive())) {
        return false;
    }
    const auto epoch = session_clock_epoch_;
    const bool was_paused = paused_;
    bool step_cancelled = false;
    if (callback) {
        try {
            PreStepDispatchGuard pre_guard(pre_step_callback_dispatch_depth_, cancel_pending_fixed_step_);
            callback(physics_world_settings_.fixed_time_step);
            step_cancelled = cancel_pending_fixed_step_;
        } catch (const std::exception& error) {
            SetLastError(error.what());
            LatchFailure("control callback");
            return false;
        } catch (...) {
            SetLastError("Simulation control callback threw an unknown exception.");
            LatchFailure("control callback");
            return false;
        }
    }
    if (session_clock_epoch_ != epoch || world_.Get() != queued.Get() || faulted_) return false;
    if (step_cancelled || (!was_paused && paused_)) {
        queued->DiscardCommands();
        return false;
    }
    if (!EnsureWorldReady() || (sync_scene_on_fixed_step_ && !EnsureCompiledSceneRootLive())) {
        queued->DiscardCommands();
        return false;
    }
    SimulationWorker::Request request;
    request.epoch = epoch;
    request.tick = frame_count_;
    request.simulation_time = simulation_time_;
    request.settings = physics_world_settings_;
    if (!queued->TakeCommands(&request.commands)) {
        SetLastError(queued->GetLastError());
        LatchFailure("command submission");
        return false;
    }
    if (!worker_->Submit(std::move(request))) {
        SetLastError("Physics worker refused a prepared tick.");
        LatchFailure("command submission");
        return false;
    }
    last_error_.clear();
    return true;
}

bool SimulationServer::RequestCheckpoint() {
    if (faulted_ || !EnsureWorldReady()) return false;
    auto queued = dynamic_pointer_cast<QueuedPhysicsWorld>(world_);
    if (!queued) {
        completed_checkpoint_ = {world_->CaptureCheckpoint(), frame_count_, simulation_time_, {}, {}, episode_id_, {}};
        if (!environment_clocks_.empty()) {
            completed_checkpoint_.environment_ticks.reserve(environment_clocks_.size());
            completed_checkpoint_.environment_times.reserve(environment_clocks_.size());
            completed_checkpoint_.environment_episodes.reserve(environment_clocks_.size());
            for (const EnvironmentClock& clock : environment_clocks_) {
                completed_checkpoint_.environment_ticks.push_back(clock.tick);
                completed_checkpoint_.environment_times.push_back(clock.simulation_time);
                completed_checkpoint_.environment_episodes.push_back(clock.episode);
            }
        }
        return completed_checkpoint_.physics.IsValid();
    }
    if (!worker_->CanSubmit()) return false;
    SimulationWorker::Request request;
    request.operation = SimulationWorker::Operation::CaptureCheckpoint;
    request.epoch = session_clock_epoch_;
    request.tick = frame_count_;
    request.simulation_time = simulation_time_;
    request.settings = physics_world_settings_;
    if (!queued->TakeCommands(&request.commands)) {
        SetLastError(queued->GetLastError());
        LatchFailure("checkpoint command submission");
        return false;
    }
    completed_checkpoint_ = {};
    return worker_->Submit(std::move(request));
}

bool SimulationServer::RequestRestoreCheckpoint(const SimulationCheckpoint& checkpoint) {
    // Both synchronous and asynchronous checkpoint restores write back into the authoring scene.
    if (!checkpoint.physics.IsValid() || !EnsureWorldReady() || !EnsureCompiledSceneRootLive()) {
        return false;
    }
    if (!dynamic_pointer_cast<QueuedPhysicsWorld>(world_).IsValid()) {
        if (!world_->RestoreCheckpoint(checkpoint.physics)) {
            SetLastError(world_->GetLastError());
            return false;
        }
        ResetClock(/*preserve_episodes=*/true);
        frame_count_ = checkpoint.tick;
        simulation_time_ = checkpoint.simulation_time;
        episode_id_ = checkpoint.episode_id;
        const std::size_t env_count = std::max<std::size_t>(world_->GetEnvironmentCount(), 1u);
        EnsureEnvironmentClocks(env_count);
        if (!checkpoint.environment_ticks.empty() &&
            checkpoint.environment_ticks.size() == checkpoint.environment_times.size()) {
            const std::size_t count = std::min(env_count, checkpoint.environment_ticks.size());
            for (std::size_t i = 0; i < count; ++i) {
                environment_clocks_[i].tick = checkpoint.environment_ticks[i];
                environment_clocks_[i].simulation_time = checkpoint.environment_times[i];
                if (i < checkpoint.environment_episodes.size()) {
                    environment_clocks_[i].episode = checkpoint.environment_episodes[i];
                }
            }
        } else if (!environment_clocks_.empty()) {
            environment_clocks_[0].tick = checkpoint.tick;
            environment_clocks_[0].simulation_time = static_cast<double>(checkpoint.simulation_time);
            environment_clocks_[0].episode = checkpoint.episode_id;
        }
        return ApplyWorldStateToScene();
    }
    SimulationWorker::Request request;
    request.operation = SimulationWorker::Operation::RestoreCheckpoint;
    request.epoch = session_clock_epoch_ + 1;
    if (request.epoch == 0) ++request.epoch;
    request.settings = physics_world_settings_;
    request.checkpoint = checkpoint;
    if (!worker_->RequestControl(std::move(request))) return false;
    ResetClock();
    dynamic_pointer_cast<QueuedPhysicsWorld>(world_)->DiscardCommands();
    return true;
}

std::size_t SimulationServer::GetEnvironmentCount() const {
    if (!world_.IsValid()) {
        return 0;
    }

    return world_->GetEnvironmentCount();
}

const PhysicsSceneState* SimulationServer::GetEnvironmentState(std::size_t environment_index) const {
    if (!world_.IsValid()) {
        return nullptr;
    }

    return world_->GetEnvironmentState(environment_index);
}

bool SimulationServer::ResetEnvironment(std::size_t environment_index) {
    if (!EnsureWorldReady()) {
        return false;
    }

    if (!runtime_scene_.ResetEnvironment(environment_index)) {
        SetLastError(runtime_scene_.GetLastError());
        return false;
    }
    const std::size_t env_count =
            std::max<std::size_t>(world_->GetEnvironmentCount(), environment_index + 1);
    EnsureEnvironmentClocks(env_count);
    environment_clocks_[environment_index].simulation_time = 0.0;
    environment_clocks_[environment_index].tick = 0;
    environment_clocks_[environment_index].epoch = AllocateNextEnvironmentEpoch(environment_index);
    ++environment_clocks_[environment_index].episode;
    if (environment_index == 0) {
        simulation_time_ = 0.0;
        frame_count_ = 0;
        episode_id_ = environment_clocks_[0].episode;
    }

    last_error_.clear();
    return true;
}

bool SimulationServer::StepEnvironment(std::size_t environment_index, std::uint64_t ticks) {
    if (!EnsureWorldReady()) {
        return false;
    }

    for (std::uint64_t tick = 0; tick < ticks; ++tick) {
        if (!runtime_scene_.StepEnvironment(environment_index, physics_world_settings_.fixed_time_step)) {
            SetLastError(runtime_scene_.GetLastError());
            return false;
        }
    }
    const std::size_t env_count = std::max<std::size_t>(world_->GetEnvironmentCount(), 1u);
    EnsureEnvironmentClocks(env_count);
    if (environment_index < environment_clocks_.size()) {
        environment_clocks_[environment_index].simulation_time +=
                static_cast<double>(ticks) * static_cast<double>(physics_world_settings_.fixed_time_step);
        environment_clocks_[environment_index].tick += ticks;
    }
    if (environment_index == 0) {
        simulation_time_ += static_cast<RealType>(ticks) * physics_world_settings_.fixed_time_step;
        frame_count_ += ticks;
    }

    last_error_.clear();
    return true;
}

bool SimulationServer::StepEnvironmentBatch(std::uint64_t ticks, std::size_t worker_count) {
    if (!EnsureWorldReady()) {
        return false;
    }

    if (!runtime_scene_.StepEnvironmentBatch(physics_world_settings_.fixed_time_step, ticks, worker_count)) {
        SetLastError(runtime_scene_.GetLastError());
        return false;
    }
    const std::size_t env_count = std::max<std::size_t>(world_->GetEnvironmentCount(), 1u);
    EnsureEnvironmentClocks(env_count);
    const double dt_total =
            static_cast<double>(ticks) * static_cast<double>(physics_world_settings_.fixed_time_step);
    for (std::size_t i = 0; i < env_count; ++i) {
        environment_clocks_[i].simulation_time += dt_total;
        environment_clocks_[i].tick += ticks;
    }
    simulation_time_ += static_cast<RealType>(dt_total);
    frame_count_ += ticks;

    last_error_.clear();
    return true;
}

std::size_t SimulationServer::ResolveEnvironmentBatchWorkerCount(std::size_t worker_count) const {
    if (!world_.IsValid()) {
        return 0;
    }

    return world_->ResolveEnvironmentBatchWorkerCount(worker_count);
}

bool SimulationServer::SyncSceneFromWorld() {
    if (!EnsureActiveSessionReady()) {
        return false;
    }

    if (external_driver_.IsValid()) {
        Ref<ExternalSimulationDriver> driver = external_driver_;
        const std::uint64_t session_token = external_session_token_;
        const bool sync_succeeded = driver->SyncScene();
        if (!IsExternalSessionCurrent(driver, session_token)) {
            SetLastError("Simulation session changed during an external scene sync callback.");
            return false;
        }
        if (!sync_succeeded) {
            SetLastError(driver->GetLastError());
            LatchFailure("scene synchronization");
            return false;
        }
        last_error_.clear();
        return true;
    }

    if (!EnsureCompiledSceneRootLive()) {
        return false;
    }
    const auto queued = dynamic_pointer_cast<QueuedPhysicsWorld>(world_);
    const auto frame = queued ? queued->GetFrame() : std::shared_ptr<const SimulationStateFrame>{};
    if (frame && (frame->epoch != session_clock_epoch_ ||
                  (!deferred_scene_sync_pending_ && last_applied_frame_.lock() == frame))) {
        return true;
    }
    if (!ApplyWorldStateToScene()) {
        LatchFailure("scene synchronization");
        return false;
    }
    last_applied_frame_ = frame;
    deferred_scene_sync_pending_ = false;
    return true;
}

RealType SimulationServer::GetSimulationTime() const {
    return simulation_time_;
}

std::uint64_t SimulationServer::GetFrameCount() const {
    return frame_count_;
}

RealType SimulationServer::GetAccumulator() const {
    return accumulator_;
}

const std::string& SimulationServer::GetLastError() const {
    return last_error_;
}

bool SimulationServer::EnsureWorldReady() {
    if (!world_.IsValid()) {
        SetLastError("Simulation world has not been built from a scene.");
        return false;
    }

    if (!world_->IsAvailable()) {
        SetLastError(world_->GetLastError());
        return false;
    }

    return true;
}

bool SimulationServer::EnsureCompiledSceneRootLive() {
    if (!scene_bindings_.scene_root_id.IsNull() &&
        ResolveLiveNode<Node>(scene_bindings_.scene_root_id) == nullptr) {
        SetLastError("Compiled physics scene root is no longer alive.");
        return false;
    }
    return true;
}

bool SimulationServer::IsCompiledSceneRootTombstoned() const {
    if (scene_bindings_.scene_root_id.IsNull()) {
        return false;
    }
    auto* node = Object::PointerCastTo<Node>(ObjectDB::GetInstance(scene_bindings_.scene_root_id));
    return node != nullptr && node->IsDeletedInUndo();
}

bool SimulationServer::EnsureActiveSessionReady() {
    if (external_driver_.IsValid()) {
        if (ResolveLiveNode<Node>(external_scene_root_id_) == nullptr) {
            SetLastError("External simulation scene is no longer alive.");
            return false;
        }
        return true;
    }
    return EnsureWorldReady();
}

bool SimulationServer::IsExternalSessionCurrent(
        const Ref<ExternalSimulationDriver>& driver,
        std::uint64_t session_token) const {
    return driver.IsValid() && external_driver_ == driver && session_token != 0 &&
           external_session_token_ == session_token && !world_.IsValid();
}

void SimulationServer::ClearExternalSession() {
    Ref<ExternalSimulationDriver> driver = std::move(external_driver_);
    external_scene_root_id_ = ObjectID{};
    external_session_token_ = 0;
    external_session_ready_ = false;
    external_reset_pending_ = false;
    external_diagnostics_ = {};
    external_step_latency_sum_ms_ = 0.0;
    external_step_latency_count_ = 0;
    external_fixed_time_step_.reset();
    if (external_timing_saved_) {
        physics_world_settings_.fixed_time_step = saved_fixed_time_step_;
        max_sub_steps_ = saved_max_sub_steps_;
        external_timing_saved_ = false;
    }
    if (driver.IsValid()) {
        external_session_transitioning_ = true;
        try {
            driver->Close();
        } catch (const std::exception& error) {
            SetLastError(fmt::format("External simulation close failed: {}", error.what()));
            LOG_ERROR("{}", last_error_);
        } catch (...) {
            SetLastError("External simulation close failed with an unknown error.");
            LOG_ERROR("{}", last_error_);
        }
        external_session_transitioning_ = false;
    }
}

SimulationServer::FixedStepResult SimulationServer::StepFixed(
        const FixedStepCallback* fixed_step_callback) {
    GOBOT_PROFILE_ZONE("SimulationServer::StepFixed");
    if (!EnsureActiveSessionReady()) {
        return {};
    }
    // Only reject before advancing when this tick will write back into the authoring scene.
    const auto scene_sync_ready = [this]() {
        return external_driver_.IsValid() || !sync_scene_on_fixed_step_ || EnsureCompiledSceneRootLive();
    };
    if (!scene_sync_ready()) {
        return {};
    }

    const RealType fixed_delta = physics_world_settings_.fixed_time_step;
    const Ref<ExternalSimulationDriver> active_external_driver = external_driver_;
    const Ref<PhysicsWorld> active_world = world_;
    const std::uint64_t active_external_token = external_session_token_;
    const std::uint64_t active_epoch = session_clock_epoch_;
    const auto session_is_current = [&]() {
        if (session_clock_epoch_ != active_epoch) {
            return false;
        }
        if (active_external_driver.IsValid()) {
            return IsExternalSessionCurrent(active_external_driver, active_external_token);
        }
        return active_world.IsValid() && world_ == active_world && !external_driver_.IsValid();
    };
    const auto fail_if_session_changed = [&]() {
        if (session_is_current()) {
            return false;
        }
        SetLastError("Simulation session changed during a fixed step; the tick was aborted.");
        return true;
    };

    const bool was_paused = paused_;
    if (fixed_step_callback != nullptr) {
        GOBOT_PROFILE_ZONE("SimulationServer::FixedStepCallback");
        bool step_cancelled = false;
        {
            PreStepDispatchGuard pre_guard(pre_step_callback_dispatch_depth_, cancel_pending_fixed_step_);
            (*fixed_step_callback)(fixed_delta);
            step_cancelled = cancel_pending_fixed_step_;
        }
        if (fail_if_session_changed()) {
            return {.session_changed = true};
        }
        if (step_cancelled || (!was_paused && paused_)) {
            return {.succeeded = true, .advanced = false, .cancelled = true};
        }
        if (!EnsureActiveSessionReady() || !scene_sync_ready()) {
            return {};
        }
    }

    PhysicsStepResult physics_result;
    const auto physics_started = std::chrono::steady_clock::now();
    try {
    if (active_external_driver.IsValid()) {
        GOBOT_PROFILE_ZONE("SimulationServer::ExternalDriverStep");
        const auto step_started_at = std::chrono::steady_clock::now();
        physics_result = active_external_driver->StepWithResult(fixed_delta);
        const double step_latency_ms = std::chrono::duration<double, std::milli>(
                                               std::chrono::steady_clock::now() - step_started_at)
                                               .count();
        external_diagnostics_.last_step_latency_ms = step_latency_ms;
        external_step_latency_sum_ms_ += step_latency_ms;
        ++external_step_latency_count_;
        external_diagnostics_.average_step_latency_ms =
                external_step_latency_sum_ms_ /
                static_cast<double>(external_step_latency_count_);
    } else {
        GOBOT_PROFILE_ZONE("SimulationServer::WorldStep");
        if (!native_session_ || native_executor_->GetWorld() != active_world ||
            native_session_->GetFixedTimeStep() != fixed_delta) {
            native_session_.reset();
            native_executor_ = std::make_shared<PhysicsWorldExecutor>(active_world);
            native_session_ = std::make_shared<SimulationSession>(native_executor_, 1, fixed_delta);
            native_session_->SetRestoredClocks({{.tick = frame_count_, .microstep = frame_count_,
                                                .time = simulation_time_}});
        }
        // A backend callback can retire the server's active session. Keep the
        // in-flight executor alive until Step returns and the epoch is checked.
        const auto session = native_session_;
        const auto executor = native_executor_;
        physics_result = executor->Resolve(session->Step());
    }
    } catch (const std::exception& error) {
        physics_result = {.state_valid = false, .error = error.what()};
    } catch (...) {
        physics_result = {.state_valid = false, .error = "Physics step threw an unknown exception."};
    }
    physics_result.diagnostics.total_step_time_seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - physics_started).count();
    if (fail_if_session_changed()) {
        return {.session_changed = true};
    }
    const RealType tolerance = std::max(RealType(1e-8), fixed_delta * RealType(1e-5));
    if (!std::isfinite(physics_result.advanced_time) || physics_result.advanced_time < 0.0 ||
        physics_result.advanced_time > fixed_delta + tolerance ||
        (physics_result.completed && std::abs(physics_result.advanced_time - fixed_delta) > tolerance)) {
        physics_result = {.state_valid = false, .error = "Physics backend returned an invalid step advancement."};
    }
    last_physics_step_result_ = physics_result;
    simulation_time_ += physics_result.advanced_time;
    if (!physics_result.completed || !physics_result.state_valid) {
        SetLastError(physics_result.error.empty() ? "Physics step did not complete." : physics_result.error);
        return {};
    }
    ++frame_count_;
    if (!environment_clocks_.empty()) {
        environment_clocks_[0].simulation_time = static_cast<double>(simulation_time_);
        environment_clocks_[0].tick = frame_count_;
    }
    if (sync_scene_on_fixed_step_) {
        GOBOT_PROFILE_ZONE("SimulationServer::ApplyWorldStateToScene");
        if (active_external_driver.IsValid()) {
            if (!EnsureActiveSessionReady()) {
                return {.advanced = true};
            }
            const bool sync_succeeded = active_external_driver->SyncScene();
            if (fail_if_session_changed()) {
                return {.advanced = true, .session_changed = true};
            }
            if (!sync_succeeded) {
                SetLastError(active_external_driver->GetLastError());
                return {.advanced = true};
            }
        } else {
            const bool sync_succeeded = ApplyWorldStateToScene();
            if (fail_if_session_changed()) {
                return {.advanced = true, .session_changed = true};
            }
            if (!sync_succeeded) {
                return {.advanced = true};
            }
        }
    }
    if (HasActiveFixedStepCompletedCallback()) {
        std::shared_ptr<const SimulationStateFrame> completed_frame =
                active_external_driver.IsValid()
                        ? CaptureCompletedExternalStateFrame(
                                  active_external_driver,
                                  active_epoch,
                                  frame_count_,
                                  simulation_time_,
                                  last_physics_step_result_)
                        : CaptureStateFrame();
        NotifyFixedStepCompleted(completed_frame);
        if (!session_is_current()) {
            return {.succeeded = true, .advanced = true, .post_step_session_changed = true};
        }
        if (faulted_) {
            return {.succeeded = false, .advanced = true};
        }
    }
    return {.succeeded = true, .advanced = true};
}

bool SimulationServer::ApplyWorldStateToScene() {
    GOBOT_PROFILE_ZONE("SimulationServer::ApplyWorldStateToScene");
    if (!world_.IsValid()) {
        return false;
    }

    const PhysicsSceneState& scene_state = world_->GetSceneState();
    const PhysicsSceneSnapshot& scene_snapshot = world_->GetSceneSnapshot();
    ResolvedSceneBindings resolved_bindings;
    std::string binding_error;
    if (!ResolveSceneBindings(scene_bindings_, scene_snapshot, &resolved_bindings, &binding_error)) {
        SetLastError(std::move(binding_error));
        return false;
    }

    for (std::size_t robot_index = 0; robot_index < scene_state.robots.size(); ++robot_index) {
        const PhysicsRobotState& robot_state = scene_state.robots[robot_index];
        const PhysicsRobotSnapshot* robot_snapshot =
                FindRobotSnapshot(scene_snapshot, robot_index, robot_state.name);
        ResolvedRobotSceneBinding* scene_binding =
                FindRobotSceneBinding(resolved_bindings, scene_snapshot, robot_index, robot_state.name);
        Robot3D* robot = scene_binding != nullptr ? scene_binding->robot : nullptr;
        RigidBody3D* rigid_body =
                scene_binding != nullptr ? scene_binding->rigid_body : nullptr;
        if ((robot == nullptr && rigid_body == nullptr) ||
            (robot != nullptr && robot->GetMode() != RobotMode::Motion)) {
            continue;
        }

        if (rigid_body != nullptr) {
            const PhysicsLinkState* body_state =
                    FindLinkState(robot_state, rigid_body->GetName());
            if (body_state != nullptr) {
                ApplyLinkGlobalTransform(rigid_body, body_state->global_transform);
            }
            continue;
        }

        std::string floating_base_link;
        if (robot_snapshot != nullptr && scene_binding != nullptr) {
            for (const PhysicsJointSnapshot& joint_snapshot : robot_snapshot->joints) {
                if (static_cast<JointType>(joint_snapshot.joint_type) != JointType::Floating) {
                    continue;
                }
                floating_base_link = joint_snapshot.child_link;

                const PhysicsLinkState* floating_link_state =
                        FindLinkState(robot_state, joint_snapshot.child_link);
                if (floating_link_state == nullptr) {
                    continue;
                }

                Joint3D* joint =
                        FindJointSceneNode(*scene_binding, *robot_snapshot, joint_snapshot.name);
                Link3D* floating_link =
                        FindLinkSceneNode(*scene_binding, *robot_snapshot, floating_link_state->link_name);
                const PhysicsLinkSnapshot* floating_link_snapshot =
                        FindLinkSnapshot(*robot_snapshot, joint_snapshot.child_link);
                if (joint != nullptr && floating_link != nullptr && floating_link_snapshot != nullptr) {
                    const Affine3 joint_to_child =
                            joint_snapshot.global_transform.inverse() * floating_link_snapshot->global_transform;
                    ApplyNodeGlobalTransform(joint, floating_link_state->global_transform * joint_to_child.inverse());
                    floating_link->SetTransform(joint_to_child);
                } else {
                    ApplyLinkGlobalTransform(floating_link, floating_link_state->global_transform);
                }
            }
        }

        for (const PhysicsJointState& joint_state : robot_state.joints) {
            Joint3D* joint = robot_snapshot != nullptr && scene_binding != nullptr
                                     ? FindJointSceneNode(
                                               *scene_binding, *robot_snapshot, joint_state.joint_name)
                                     : nullptr;
            if (joint && joint->IsMotionModeEnabled() && joint->GetJointType() != JointType::Floating) {
                joint->SetJointPosition(joint_state.position);
            }
        }

        for (const PhysicsLinkState& link_state : robot_state.links) {
            if (link_state.role == PhysicsLinkRole::VirtualRoot) {
                continue;
            }
            if (!floating_base_link.empty() && link_state.link_name == floating_base_link) {
                continue;
            }

            Link3D* link = robot_snapshot != nullptr && scene_binding != nullptr
                                   ? FindLinkSceneNode(
                                             *scene_binding, *robot_snapshot, link_state.link_name)
                                   : nullptr;
            if (link != nullptr) {
                ApplyLinkGlobalTransform(link, link_state.global_transform);
            }
        }
    }

    if (scene_state.deformables.size() != resolved_bindings.deformables.size()) {
        SetLastError("Physics deformable runtime state does not match the compiled scene bindings.");
        return false;
    }
    for (std::size_t index = 0; index < scene_state.deformables.size(); ++index) {
        if (index >= scene_snapshot.deformables.size() ||
            scene_state.deformables[index].stable_id != scene_snapshot.deformables[index].stable_id) {
            SetLastError("Physics deformable runtime state has an incompatible stable ID ordering.");
            return false;
        }
        resolved_bindings.deformables[index]->SetRuntimeVertices(
                scene_state.deformables[index].local_vertices);
    }

    if (!faulted_) last_error_.clear();
    return true;
}

void SimulationServer::ResetClock(bool preserve_episodes) {
    native_session_.reset();
    native_executor_.reset();
    ++session_clock_epoch_;
    if (session_clock_epoch_ == 0) {
        ++session_clock_epoch_;
    }
    if (fixed_step_completed_bound_epoch_.has_value() &&
        *fixed_step_completed_bound_epoch_ != session_clock_epoch_) {
        ClearFixedStepCompletedCallback();
    }
    accumulator_ = 0.0;
    simulation_time_ = 0.0;
    frame_count_ = 0;
    if (!preserve_episodes) {
        episode_id_ = 0;
    }
    last_step_count_ = 0;
    faulted_ = false;
    deferred_scene_sync_pending_ = false;
    last_physics_step_result_ = {};
    const std::size_t env_count = world_.IsValid()
                                          ? std::max<std::size_t>(world_->GetEnvironmentCount(), 1u)
                                          : std::max<std::size_t>(environment_clocks_.size(), 1u);
    std::vector<std::uint64_t> prev_episodes;
    if (preserve_episodes) {
        prev_episodes.reserve(environment_clocks_.size());
        for (const EnvironmentClock& clock : environment_clocks_) {
            prev_episodes.push_back(clock.episode);
        }
    }
    environment_clocks_.resize(env_count);
    for (std::size_t i = 0; i < env_count; ++i) {
        const std::uint64_t ep = (preserve_episodes && i < prev_episodes.size()) ? prev_episodes[i] : 0;
        environment_clocks_[i] = EnvironmentClock{0.0, 0, AllocateNextEnvironmentEpoch(i), ep};
    }
}

std::uint64_t SimulationServer::AllocateNextEnvironmentEpoch(std::size_t environment_index) {
    if (environment_index >= environment_epoch_watermarks_.size()) {
        environment_epoch_watermarks_.resize(environment_index + 1, 0);
    }
    std::uint64_t& watermark = environment_epoch_watermarks_[environment_index];
    ++watermark;
    if (watermark == 0) {
        ++watermark;
    }
    return watermark;
}

void SimulationServer::EnsureEnvironmentClocks(std::size_t environment_count) {
    const std::size_t target = std::max<std::size_t>(environment_count, 1u);
    const std::size_t previous = environment_clocks_.size();
    if (previous >= target) {
        return;
    }
    environment_clocks_.resize(target);
    for (std::size_t i = previous; i < target; ++i) {
        environment_clocks_[i] = EnvironmentClock{0.0, 0, AllocateNextEnvironmentEpoch(i)};
    }
}

void SimulationServer::LatchFailure(const char* operation) {
    if (last_error_.empty()) {
        SetLastError("Simulation fixed step failed.");
    }
    if (!faulted_) {
        LOG_ERROR("Simulation paused after {} failure: {}", operation, last_error_);
    }
    faulted_ = true;
    paused_ = true;
    accumulator_ = 0.0;
}

void SimulationServer::SetLastError(std::string error) {
    last_error_ = std::move(error);
}

} // namespace gobot

GOBOT_REGISTRATION {
    Class_<SimulationServer>("SimulationServer")
            .constructor()(CtorAsRawPtr)
            .property("backend_type", &SimulationServer::GetBackendType, &SimulationServer::SetBackendType)
            .property("fixed_time_step", &SimulationServer::GetFixedTimeStep, &SimulationServer::SetFixedTimeStep)
            .property("default_joint_gains", &SimulationServer::GetDefaultJointGains, &SimulationServer::SetDefaultJointGains)
            .property("time_scale", &SimulationServer::GetTimeScale, &SimulationServer::SetTimeScale)
            .property("max_sub_steps", &SimulationServer::GetMaxSubSteps, &SimulationServer::SetMaxSubSteps)
            .property_readonly("last_step_count", &SimulationServer::GetLastStepCount)
            .property("paused", &SimulationServer::IsPaused, &SimulationServer::SetPaused)
            .method("build_world_from_scene", &SimulationServer::BuildWorldFromScene)
            .method("rebuild_world_from_scene", &SimulationServer::RebuildWorldFromScene)
            .method("clear_world", &SimulationServer::ClearWorld)
            .method("has_world", &SimulationServer::HasWorld)
            .method("reset", &SimulationServer::Reset)
            .method("step_once", static_cast<bool (SimulationServer::*)()>(&SimulationServer::StepOnce))
            .method("step", static_cast<int (SimulationServer::*)(RealType)>(&SimulationServer::Step))
            .method("configure_environment_batch", &SimulationServer::ConfigureEnvironmentBatch)
            .method("get_environment_count", &SimulationServer::GetEnvironmentCount)
            .method("reset_environment", &SimulationServer::ResetEnvironment)
            .method("step_environment", &SimulationServer::StepEnvironment)
            .method("sync_scene_from_world", &SimulationServer::SyncSceneFromWorld)
            .method("get_simulation_time", &SimulationServer::GetSimulationTime)
            .method("get_frame_count", &SimulationServer::GetFrameCount)
            .method("get_last_error", &SimulationServer::GetLastError);

};
