/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/editor/trajectory_execution_session.hpp"

#include "gobot/core/object.hpp"
#include "gobot/editor/editor.hpp"
#include "gobot/editor/motion_planning_session.hpp"
#include "gobot/editor/planning_scene_bridge.hpp"
#include "gobot/editor/scene_play_session.hpp"
#include "gobot/log.hpp"
#include "gobot/main/engine_context.hpp"
#include "gobot/physics/physics_server.hpp"
#include "gobot/physics/physics_world.hpp"
#include "gobot/scene/joint_3d.hpp"
#include "gobot/scene/link_3d.hpp"
#include "gobot/scene/node.hpp"
#include "gobot/scene/robot_3d.hpp"
#include "gobot/simulation/simulation_scene.hpp"
#include "gobot/simulation/simulation_state_frame.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <cmath>
#include <queue>
#include <unordered_map>
#include <utility>

namespace gobot {
namespace {

bool IsSingleDofMovableJointType(JointType type) noexcept {
    return type == JointType::Revolute ||
           type == JointType::Continuous ||
           type == JointType::Prismatic;
}

bool IsUnitGearVector(const std::vector<RealType>& gear) noexcept {
    if (gear.empty()) {
        return true;
    }
    if (std::abs(static_cast<double>(gear[0]) - 1.0) > 1e-6) {
        return false;
    }
    for (std::size_t i = 1; i < gear.size(); ++i) {
        if (std::abs(static_cast<double>(gear[i])) > 1e-6) {
            return false;
        }
    }
    return true;
}

void CollectRobotJointsRecursive(Node* node, const Robot3D* owning_robot, std::vector<Joint3D*>* out_joints) {
    if (node == nullptr || out_joints == nullptr) {
        return;
    }
    if (node != owning_robot && Object::PointerCastTo<Robot3D>(node) != nullptr &&
        !Robot3D::IsMountedSubRobot(node)) {
        return;
    }
    if (auto* joint = Object::PointerCastTo<Joint3D>(node)) {
        out_joints->push_back(joint);
    }
    for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
        CollectRobotJointsRecursive(node->GetChild(static_cast<int>(i)), owning_robot, out_joints);
    }
}

void CollectRobotLinksRecursive(Node* node,
                                const Robot3D* owning_robot,
                                std::unordered_map<std::string, Link3D*>* out_links,
                                const std::string& scope_prefix = {}) {
    if (node == nullptr || out_links == nullptr) {
        return;
    }
    std::string child_scope = scope_prefix;
    if (const auto* sub_robot = Object::PointerCastTo<Robot3D>(node);
        sub_robot != nullptr && node != owning_robot) {
        if (!sub_robot->IsMountedSubRobot()) {
            return;
        }
        if (const auto* mount_joint = Object::PointerCastTo<Joint3D>(sub_robot->GetParent());
            mount_joint != nullptr && !mount_joint->GetName().empty()) {
            child_scope = scope_prefix + mount_joint->GetName() + "/";
        }
    }
    if (auto* link = Object::PointerCastTo<Link3D>(node)) {
        if (!link->GetName().empty()) {
            out_links->emplace(scope_prefix + link->GetName(), link);
        }
    }
    for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
        CollectRobotLinksRecursive(node->GetChild(static_cast<int>(i)), owning_robot, out_links, child_scope);
    }
}

double EffectiveLinkMassForInertiaEstimate(const Link3D* link) {
    if (link == nullptr) {
        return 1.0;
    }
    if (link->HasInertial() && link->GetMass() > 0.0) {
        return static_cast<double>(link->GetMass());
    }
    return 1.0;
}

std::unordered_map<std::string, double> EstimateRuntimeJointEffectiveInertias(
        Robot3D* robot,
        const std::vector<Joint3D*>& joints) {
    std::unordered_map<std::string, double> result;
    if (robot == nullptr) {
        return result;
    }

    std::unordered_map<std::string, Link3D*> links_by_name;
    CollectRobotLinksRecursive(robot, robot, &links_by_name);

    std::unordered_map<std::string, std::vector<std::pair<Joint3D*, std::string>>> outgoing_joints;
    const auto scoped_joint_name = [&](const Joint3D* j) {
        return Robot3D::GetMountedScopePrefix(j, robot) + j->GetName();
    };
    const auto resolve_joint_parent_link = [&](const Joint3D* j) -> std::string {
        const std::string scope = Robot3D::GetMountedScopePrefix(j, robot);
        if (!j->GetParentLink().empty()) {
            return scope + j->GetParentLink();
        }
        if (const auto* parent_link = Object::PointerCastTo<Link3D>(j->GetParent())) {
            return scope + parent_link->GetName();
        }
        return {};
    };
    const auto resolve_joint_child_link = [&](const Joint3D* j) -> std::string {
        const std::string scope = Robot3D::GetMountedScopePrefix(j, robot);
        for (std::size_t i = 0; i < j->GetChildCount(); ++i) {
            if (const auto* mounted = Object::PointerCastTo<Robot3D>(j->GetChild(static_cast<int>(i)));
                mounted != nullptr && mounted->IsMountedSubRobot()) {
                const std::string sub_scope = scope + j->GetName() + "/";
                if (!j->GetChildLink().empty()) {
                    return sub_scope + j->GetChildLink();
                }
                for (std::size_t k = 0; k < mounted->GetChildCount(); ++k) {
                    if (const auto* root_link = Object::PointerCastTo<Link3D>(mounted->GetChild(static_cast<int>(k)))) {
                        return sub_scope + root_link->GetName();
                    }
                }
            }
        }
        if (!j->GetChildLink().empty()) {
            return scope + j->GetChildLink();
        }
        return {};
    };
    for (Joint3D* joint : joints) {
        if (joint == nullptr) {
            continue;
        }
        const std::string p_link = resolve_joint_parent_link(joint);
        const std::string c_link = resolve_joint_child_link(joint);
        if (!p_link.empty() && !c_link.empty()) {
            outgoing_joints[p_link].push_back({joint, c_link});
        }
    }

    for (Joint3D* joint : joints) {
        if (joint == nullptr || !IsSingleDofMovableJointType(joint->GetJointType())) {
            continue;
        }
        double inertia_est = std::max(0.0, static_cast<double>(joint->GetArmature()));
        const Affine3 joint_xf = joint->GetGlobalTransform();
        const Vector3 joint_pos = joint_xf.translation();
        Vector3 joint_axis = joint_xf.linear() * joint->GetAxis();
        const RealType axis_norm = joint_axis.norm();
        if (axis_norm > CMP_EPSILON) {
            joint_axis /= axis_norm;
        } else {
            joint_axis = Vector3(0.0, 0.0, 1.0);
        }

        // Sum rigid-body inertia of the entire downstream link subtree about this joint's axis
        // (matching MuJoCoSceneCompiler default mass=1.0, I=0.01*mass when inertial is unauthored).
        // Proximal joints with large lever arms retain full industrial gains, while coaxial/distal
        // wrist roll joints (e.g. M10iA J4/J6, Panda J7) naturally reflect their low axial inertia.
        std::unordered_set<std::string> visited_links;
        std::queue<std::string> q;
        const std::string start_child_link = resolve_joint_child_link(joint);
        if (!start_child_link.empty()) {
            visited_links.insert(start_child_link);
            q.push(start_child_link);
        }
        while (!q.empty()) {
            const std::string cur_link = q.front();
            q.pop();

            if (const auto lit = links_by_name.find(cur_link); lit != links_by_name.end() && lit->second != nullptr) {
                const Link3D* link = lit->second;
                const double mass = EffectiveLinkMassForInertiaEstimate(link);
                if (joint->GetJointType() == JointType::Prismatic) {
                    inertia_est += mass;
                } else {
                    const Vector3 raw_i = link->GetInertiaDiagonal();
                    const double ix = (link->HasInertial() && raw_i.x() > 0.0)
                                              ? static_cast<double>(raw_i.x())
                                              : mass * 0.01;
                    const double iy = (link->HasInertial() && raw_i.y() > 0.0)
                                              ? static_cast<double>(raw_i.y())
                                              : mass * 0.01;
                    const double iz = (link->HasInertial() && raw_i.z() > 0.0)
                                              ? static_cast<double>(raw_i.z())
                                              : mass * 0.01;
                    const Affine3 link_xf = link->GetGlobalTransform();
                    const Matrix3 inertia_rot = link_xf.linear() * link->GetInertiaOrientation().toRotationMatrix();
                    const Vector3 axis_local = inertia_rot.transpose() * joint_axis;
                    const double i_com = static_cast<double>(axis_local.x() * axis_local.x()) * ix +
                                         static_cast<double>(axis_local.y() * axis_local.y()) * iy +
                                         static_cast<double>(axis_local.z() * axis_local.z()) * iz;
                    const Vector3 com_world = link_xf * link->GetCenterOfMass();
                    const Vector3 r = com_world - joint_pos;
                    const Vector3 r_perp = r - joint_axis * r.dot(joint_axis);
                    inertia_est += i_com + mass * static_cast<double>(r_perp.squaredNorm());
                }
            }

            if (const auto oit = outgoing_joints.find(cur_link); oit != outgoing_joints.end()) {
                for (const auto& [child_joint, child_link_name] : oit->second) {
                    if (child_joint != nullptr && visited_links.insert(child_link_name).second) {
                        q.push(child_link_name);
                    }
                }
            }
        }

        result[scoped_joint_name(joint)] = std::max(inertia_est, 1e-4);
    }
    return result;
}

Robot3D* FindRobotByNameRecursive(Node* node, const std::string& robot_name) {
    if (node == nullptr || robot_name.empty()) {
        return nullptr;
    }
    if (auto* robot = Object::PointerCastTo<Robot3D>(node);
        robot != nullptr && robot->GetName() == robot_name) {
        return robot;
    }
    for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
        if (auto* found = FindRobotByNameRecursive(node->GetChild(static_cast<int>(i)), robot_name)) {
            return found;
        }
    }
    return nullptr;
}

Robot3D* MapRobotToRuntimeTree(const Node* edited_root,
                               const Robot3D* edited_robot,
                               Node* runtime_root,
                               const std::string& robot_name) {
    if (edited_root != nullptr && edited_robot != nullptr && runtime_root != nullptr) {
        if (edited_robot == edited_root) {
            return Object::PointerCastTo<Robot3D>(runtime_root);
        }
        if (edited_root->IsAncestorOf(edited_robot)) {
            const NodePath rel = edited_root->GetPathTo(edited_robot);
            if (!rel.IsEmpty()) {
                if (Node* mapped = runtime_root->GetNodeOrNull(rel)) {
                    if (auto* robot = Object::PointerCastTo<Robot3D>(mapped)) {
                        return robot;
                    }
                }
            }
        }
    }
    return FindRobotByNameRecursive(runtime_root, robot_name);
}

std::unordered_set<std::string> CollectStaticBaseLinks(const std::vector<Joint3D*>& robot_joints,
                                                       const std::string& base_link_name) {
    std::unordered_set<std::string> static_links;
    if (base_link_name.empty()) {
        return static_links;
    }

    // If base_link itself has an incoming movable joint (e.g. Floating base), it is not statically mounted.
    for (const Joint3D* joint : robot_joints) {
        if (joint != nullptr &&
            joint->GetChildLink() == base_link_name &&
            joint->GetJointType() != JointType::Fixed) {
            return static_links;
        }
    }

    std::unordered_map<std::string, std::vector<std::string>> fixed_children;
    for (const Joint3D* joint : robot_joints) {
        if (joint != nullptr && joint->GetJointType() == JointType::Fixed &&
            !joint->GetParentLink().empty() && !joint->GetChildLink().empty()) {
            fixed_children[joint->GetParentLink()].push_back(joint->GetChildLink());
        }
    }

    std::queue<std::string> q;
    static_links.insert(base_link_name);
    q.push(base_link_name);
    while (!q.empty()) {
        const std::string cur = std::move(q.front());
        q.pop();
        if (const auto it = fixed_children.find(cur); it != fixed_children.end()) {
            for (const std::string& child : it->second) {
                if (static_links.insert(child).second) {
                    q.push(child);
                }
            }
        }
    }
    return static_links;
}

const PhysicsRobotState* FindRobotState(const PhysicsSceneState& scene_state,
                                        const std::string& robot_name) {
    for (const PhysicsRobotState& robot : scene_state.robots) {
        if (robot.name == robot_name) {
            return &robot;
        }
    }
    return nullptr;
}

const PhysicsRobotSnapshot* FindRobotSnapshot(const PhysicsSceneSnapshot& scene_snapshot,
                                              const std::string& robot_name) {
    for (const PhysicsRobotSnapshot& robot : scene_snapshot.robots) {
        if (robot.name == robot_name) {
            return &robot;
        }
    }
    return nullptr;
}

} // namespace

TrajectoryExecutionSession::~TrajectoryExecutionSession() {
    CancelPendingRestart(/*clear_status_to_cancelled=*/false);
    if (SimulationServer::HasInstance()) {
        SimulationServer* simulation = SimulationServer::GetInstance();
        DetachCompletedCallback(simulation);
        RestoreSavedFixedTimeStep(simulation);
    }
}

bool TrajectoryExecutionSession::IsAvailable() noexcept {
#if defined(GOBOT_HAS_PLANNING)
    return true;
#else
    return false;
#endif
}

void TrajectoryExecutionSession::SetConfig(const TrajectoryExecutionConfig& config) {
    config_ = config;
    if (IsActive()) {
        // Keep physics, gain, and safety parameters immutable for the active run;
        // only pure viewport visualization toggles take effect live.
        active_config_.show_reference_ee_path = config.show_reference_ee_path;
        active_config_.show_actual_ee_trail = config.show_actual_ee_trail;
        active_config_.show_reference_ghost = config.show_reference_ghost;
    }
}

void TrajectoryExecutionSession::SetVisualOverlayOptions(bool show_reference_ee_path,
                                                         bool show_actual_ee_trail,
                                                         bool show_reference_ghost) {
    config_.show_reference_ee_path = show_reference_ee_path;
    config_.show_actual_ee_trail = show_actual_ee_trail;
    config_.show_reference_ghost = show_reference_ghost;
    active_config_.show_reference_ee_path = show_reference_ee_path;
    active_config_.show_actual_ee_trail = show_actual_ee_trail;
    active_config_.show_reference_ghost = show_reference_ghost;
}

JointControllerGains TrajectoryExecutionSession::ResolveJointGainsForConfig(
        const TrajectoryExecutionConfig& config,
        const std::string& joint_name,
        double joint_effort_limit,
        double effective_inertia) {
    if (const auto it = config.per_joint_gains.find(joint_name); it != config.per_joint_gains.end()) {
        return it->second;
    }
    if (config.gain_preset == TrajectoryGainPreset::Custom) {
        return config.custom_gains;
    }
    // Scale distal/light-actuator joints (e.g. Panda wrist effort_limit=12 Nm) conservatively
    // for explicit-Euler stability at dt=0.002 s while keeping proximal/industrial joints crisp.
    const bool light_actuator = (joint_effort_limit > 0.0 && joint_effort_limit <= 20.0);
    JointControllerGains gains;
    switch (config.gain_preset) {
        case TrajectoryGainPreset::Soft:
            gains = light_actuator ? JointControllerGains{80.0, 5.0, 0.0, 0.0}
                                   : JointControllerGains{120.0, 10.0, 0.0, 0.0};
            break;
        case TrajectoryGainPreset::Stiff:
            gains = light_actuator ? JointControllerGains{180.0, 8.0, 0.0, 0.0}
                                   : JointControllerGains{420.0, 22.0, 0.0, 0.0};
            break;
        case TrajectoryGainPreset::Default:
        default:
            gains = light_actuator ? JointControllerGains{120.0, 6.0, 0.0, 0.0}
                                   : JointControllerGains{260.0, 16.0, 0.0, 0.0};
            break;
    }
    // Scale heavy/long-reach proximal joints (effective_inertia > 1 kg*m^2, e.g. industrial arms)
    // proportionally with inertia so closed-loop natural frequency and damping ratio stay invariant.
    if (!light_actuator && effective_inertia > 1.0) {
        const double inertia_scale = std::clamp(effective_inertia, 1.0, 6.0);
        gains.position_stiffness = static_cast<RealType>(static_cast<double>(gains.position_stiffness) * inertia_scale);
        gains.velocity_damping = static_cast<RealType>(static_cast<double>(gains.velocity_damping) * inertia_scale);
    }
    // Explicit-Euler stability bound for C++ PD torque applied through qfrc_applied:
    // keep dt * kd / I_eff <= ~0.7 even under coaxial wrist dynamic coupling (e.g. M10iA J4/J6).
    if (effective_inertia > 0.0 && config.fixed_time_step > 0.0) {
        const double kd_euler_max = 0.35 * effective_inertia / config.fixed_time_step;
        if (gains.velocity_damping > kd_euler_max) {
            gains.velocity_damping = static_cast<RealType>(std::max(0.2, kd_euler_max));
            const double kp_damped_max =
                    (static_cast<double>(gains.velocity_damping) * static_cast<double>(gains.velocity_damping)) /
                    (2.0 * effective_inertia);
            gains.position_stiffness = static_cast<RealType>(
                    std::min(static_cast<double>(gains.position_stiffness), std::max(40.0, kp_damped_max)));
        }
    }
    return gains;
}

bool TrajectoryExecutionSession::ValidateConfig(std::string* out_error) const {
    auto fail = [&](std::string msg) {
        if (out_error != nullptr) {
            *out_error = std::move(msg);
        }
        return false;
    };
    if (!std::isfinite(config_.fixed_time_step) || config_.fixed_time_step <= 0.0) {
        return fail("Trajectory execution fixed_time_step must be finite and positive.");
    }
    if (!std::isfinite(config_.start_alignment_tolerance_rad) || config_.start_alignment_tolerance_rad < 0.0) {
        return fail("Trajectory execution start_alignment_tolerance_rad must be finite and non-negative.");
    }
    if (!std::isfinite(config_.unexpected_contact_force_threshold_n) ||
        config_.unexpected_contact_force_threshold_n < 0.0) {
        return fail("Trajectory execution unexpected_contact_force_threshold_n must be finite and non-negative.");
    }
    if (!std::isfinite(config_.max_joint_error_abort_rad)) {
        return fail("Trajectory execution max_joint_error_abort_rad must be finite.");
    }
    if (!std::isfinite(config_.settling_window_s) || config_.settling_window_s < 0.0) {
        return fail("Trajectory execution settling_window_s must be finite and non-negative.");
    }
    std::string gain_error;
    if (!ValidateJointControllerGains(config_.custom_gains, &gain_error)) {
        return fail("Invalid custom_gains: " + gain_error);
    }
    for (const auto& [jname, gains] : config_.per_joint_gains) {
        if (!ValidateJointControllerGains(gains, &gain_error)) {
            return fail(fmt::format("Invalid per_joint_gains for '{}': {}", jname, gain_error));
        }
    }
    return true;
}

void TrajectoryExecutionSession::ResetRunData() {
    abort_reason_ = TrajectoryExecutionAbortReason::None;
    status_message_.clear();
    last_error_.clear();

    robot_name_.clear();
    base_link_name_.clear();
    ee_link_name_.clear();
    ee_link_id_ = -1;
    joint_names_.clear();
    active_mask_.clear();
    joint_effort_limits_.clear();
    joint_effective_inertias_.clear();
    runtime_joint_effective_inertias_.clear();
    extra_locked_joints_.clear();
    static_base_links_.clear();
    cached_joint_state_indices_.clear();

    q_start_.resize(0);
    q_goal_.resize(0);
    q_init_.resize(0);
    last_reference_q_.resize(0);
    last_measured_q_.resize(0);
    abort_hold_q_.resize(0);

    t0_ = 0.0;
    duration_ = 0.0;
    commanded_time_s_ = 0.0;
    holding_goal_enter_time_s_ = 0.0;
    last_telemetry_sample_time_s_ = -std::numeric_limits<double>::infinity();
    prev_step_effort_saturated_ = false;
    prev_step_unexpected_contact_ = false;
    telemetry_window_any_saturated_ = false;
    telemetry_window_unexpected_contact_ = false;
    start_paused_after_init_ = false;
    is_asynchronous_ = false;
    sum_sq_joint_err_ = 0.0;
    total_joint_samples_ = 0;
    sum_sq_ee_err_ = 0.0;
    total_ee_samples_ = 0;
    bound_fixed_time_step_ = 0.0;
    bound_session_epoch_ = 0;

    stats_ = {};
    telemetry_samples_.clear();
    actual_ee_path_points_.clear();
    reference_ee_path_points_.clear();

#if defined(GOBOT_HAS_PLANNING)
    trajectory_ = {};
    planned_snapshot_.reset();
    fk_bpos_scratch_.clear();
    fk_brot_scratch_.clear();
#endif
}

void TrajectoryExecutionSession::DetachCompletedCallback(SimulationServer* simulation) {
    if (completed_callback_id_ != 0 && simulation != nullptr) {
        (void)simulation->ClearFixedStepCompletedCallback(completed_callback_id_);
    }
    completed_callback_id_ = 0;
}

void TrajectoryExecutionSession::RestoreSavedFixedTimeStep(SimulationServer* simulation) {
    if (saved_fixed_time_step_.has_value()) {
        const RealType saved_dt = *saved_fixed_time_step_;
        saved_fixed_time_step_.reset();
        if (simulation != nullptr && !simulation->HasExternalSession()) {
            simulation->SetFixedTimeStep(saved_dt);
        }
    }
}

void TrajectoryExecutionSession::AcquirePendingRestartPlayLock(EngineContext* context) {
    if (context == nullptr) {
        return;
    }
    if (pending_restart_lock_context_ == context) {
        return;
    }
    ReleasePendingRestartPlayLock();
    context->AcquireScenePlayLock();
    pending_restart_lock_context_ = context;
}

void TrajectoryExecutionSession::ReleasePendingRestartPlayLock() {
    if (pending_restart_lock_context_ != nullptr) {
        pending_restart_lock_context_->ReleaseScenePlayLock();
        pending_restart_lock_context_ = nullptr;
    }
}

void TrajectoryExecutionSession::CancelPendingRestart(bool clear_status_to_cancelled) {
    const bool was_pending = pending_restart_;
    pending_restart_ = false;
    pending_restart_editor_ = nullptr;
    pending_restart_planning_session_ = nullptr;
    ReleasePendingRestartPlayLock();
    if (was_pending) {
        if (state_ == TrajectoryExecutionState::Initializing) {
            state_ = TrajectoryExecutionState::Idle;
        }
        if (clear_status_to_cancelled) {
            last_error_.clear();
            status_message_ = "Trajectory execution restart cancelled.";
        }
    }
}

void TrajectoryExecutionSession::CleanupFailedStart(Editor* editor,
                                                    SimulationServer* simulation,
                                                    std::string error) {
    DetachCompletedCallback(simulation);
    if (editor != nullptr && editor->IsPlayActiveOrResetPending()) {
        editor->StopScene();
    } else if (simulation != nullptr) {
        simulation->SetPaused(true);
        simulation->ClearWorld();
    }
    RestoreSavedFixedTimeStep(simulation);
    state_ = TrajectoryExecutionState::Idle;
    bound_fixed_time_step_ = 0.0;
    bound_session_epoch_ = 0;
    editor_ = nullptr;
    last_error_ = std::move(error);
    status_message_ = last_error_;
}

bool TrajectoryExecutionSession::Start(Editor* editor, MotionPlanningSession* planning_session) {
#if !defined(GOBOT_HAS_PLANNING)
    (void)editor;
    (void)planning_session;
    last_error_ = "Trajectory execution requires GOB_BUILD_COAL=ON.";
    status_message_ = last_error_;
    return false;
#else
    if (editor == nullptr || planning_session == nullptr) {
        last_error_ = "Trajectory execution requires valid Editor and MotionPlanningSession.";
        status_message_ = last_error_;
        return false;
    }
    if (IsActive()) {
        last_error_ = "Trajectory execution is already active. Stop it before starting another run.";
        status_message_ = last_error_;
        return false;
    }
    if (editor->IsPlayActiveOrResetPending()) {
        last_error_ = "Stop Play Mode (or wait for pending Reset) before executing a trajectory in MuJoCo.";
        status_message_ = last_error_;
        return false;
    }
    if (!SimulationServer::HasInstance()) {
        last_error_ = "SimulationServer is unavailable.";
        status_message_ = last_error_;
        return false;
    }
    SimulationServer* simulation = SimulationServer::GetInstance();
    if (simulation->IsWorkerRetiring()) {
        last_error_ = "Previous physics worker is still stopping; wait before starting trajectory execution.";
        status_message_ = last_error_;
        return false;
    }
    if (!PhysicsServer::IsBackendAvailable(PhysicsBackendType::MuJoCoCpu)) {
        last_error_ = "MuJoCo CPU physics backend is unavailable.";
        status_message_ = last_error_;
        return false;
    }

    std::string cfg_error;
    if (!ValidateConfig(&cfg_error)) {
        last_error_ = std::move(cfg_error);
        status_message_ = last_error_;
        return false;
    }

    Node3D* edited_root = editor->GetEditedSceneRoot();
    EngineContext* engine_context = editor->GetEngineContext();
    if (edited_root == nullptr || engine_context == nullptr) {
        last_error_ = "No edited scene available for trajectory execution.";
        status_message_ = last_error_;
        return false;
    }

    // Resolve the target robot in the edited scene (respecting explicit pinned ObjectID).
    Robot3D* target_robot = nullptr;
    if (const ObjectID pinned_id = planning_session->GetPinnedRobotId(); pinned_id.IsValid()) {
        if (auto* pinned = Object::PointerCastTo<Robot3D>(ObjectDB::GetInstance(pinned_id));
            pinned != nullptr && !pinned->IsDeletedInUndo() &&
            (pinned == edited_root || edited_root->IsAncestorOf(pinned))) {
            target_robot = pinned;
        }
    }
    if (target_robot == nullptr) {
        target_robot = editor->ResolvePlanningRobot(edited_root);
    }
    if (target_robot == nullptr) {
        last_error_ = "No Robot3D found in the edited scene.";
        status_message_ = last_error_;
        return false;
    }

    // 1. Pre-execution re-sync & 6-gate re-certification on the latest live edited snapshot.
    planning_session->GetBridge().InvalidateSyncCache();
    planning_session->Update(edited_root,
                             target_robot,
                             engine_context->GetSceneEpoch(),
                             editor->GetSceneChangeVersion(),
                             /*is_play_mode=*/false,
                             0.0);

    if (planning_session->GetStatus() == MotionPlanningStatus::Planning) {
        last_error_ = "Cannot execute in MuJoCo while motion planning is still in progress.";
        status_message_ = last_error_;
        return false;
    }
    if (!planning_session->HasTrajectory() || planning_session->GetTrajectoryNative() == nullptr) {
        last_error_ = "No planned or imported trajectory available to execute.";
        status_message_ = last_error_;
        return false;
    }
    if (planning_session->GetStatus() != MotionPlanningStatus::Ready) {
        const MotionPlanningDiagnostics diag = planning_session->GetDiagnostics();
        last_error_ = diag.status == MotionPlanningStatus::Stale
                              ? "Trajectory is stale after scene or config changes; re-plan before executing in MuJoCo."
                              : (diag.status_message.empty()
                                         ? "Motion planning session is not Ready for execution."
                                         : diag.status_message);
        status_message_ = last_error_;
        return false;
    }

    const PlanningSceneBridge& bridge = planning_session->GetBridge();
    if (!bridge.IsReady()) {
        last_error_ = bridge.HasSyncError() ? bridge.GetLastSyncError()
                                            : "Planning scene bridge is not synchronized.";
        status_message_ = last_error_;
        return false;
    }

    const Eigen::VectorXd current_q = bridge.GetCurrentJointPositions();
    // Pass nullptr for expected_locked_q so continuous locked-joint certification verifies invariance
    // around traj.positions(0, j) (consistent with StartPlan / ImportTrajectoryFromJsonFile and immune
    // to float32 Joint3D storage quantization); start pose alignment when reset_robot_to_start==false
    // is enforced explicitly below against config_.start_alignment_tolerance_rad.
    const TrajectoryExecutionEligibility eligibility =
            planning_session->RevalidateExecutionEligibility(nullptr);
    if (!eligibility.executable_in_mujoco || !planning_session->IsTrajectoryExecutable()) {
        last_error_ = eligibility.reason.empty()
                              ? "Trajectory failed pre-execution 6-gate MuJoCo certification."
                              : eligibility.reason;
        status_message_ = last_error_;
        return false;
    }

    const planning::TrajectoryNative* traj_ptr = planning_session->GetTrajectoryNative();
    const std::shared_ptr<const planning::WorldSnapshot> live_snap = bridge.CaptureSnapshot();
    if (traj_ptr == nullptr || !live_snap || traj_ptr->num_waypoints() < 2 || traj_ptr->num_joints() <= 0) {
        last_error_ = "Trajectory or planning snapshot is invalid.";
        status_message_ = last_error_;
        return false;
    }

    const std::vector<std::string> joint_names = bridge.GetJointNames();
    const int J = traj_ptr->num_joints();
    if (static_cast<int>(joint_names.size()) != J || current_q.size() != J) {
        last_error_ = "Trajectory joint count does not match the synchronized robot.";
        status_message_ = last_error_;
        return false;
    }

    for (const auto& [jname, _] : config_.per_joint_gains) {
        if (std::find(joint_names.begin(), joint_names.end(), jname) == joint_names.end()) {
            last_error_ = fmt::format(
                    "Trajectory execution per_joint_gains references unknown joint '{}' on robot '{}'.",
                    jname,
                    bridge.GetRobotName());
            status_message_ = last_error_;
            return false;
        }
    }

    const Eigen::VectorXd q_start = traj_ptr->positions.row(0).transpose();
    const Eigen::VectorXd q_goal = traj_ptr->positions.row(traj_ptr->num_waypoints() - 1).transpose();
    if (!q_start.allFinite() || !q_goal.allFinite()) {
        last_error_ = "Trajectory start or goal configuration contains non-finite values.";
        status_message_ = last_error_;
        return false;
    }

    if (!config_.reset_robot_to_start) {
        const double start_mismatch = (current_q - q_start).cwiseAbs().maxCoeff();
        if (!std::isfinite(start_mismatch) || start_mismatch > config_.start_alignment_tolerance_rad) {
            last_error_ = fmt::format(
                    "Robot start pose deviates from trajectory start by {:.4f} rad (tolerance {:.4f} rad). "
                    "Enable Reset Robot to Start or align joints before executing.",
                    start_mismatch,
                    config_.start_alignment_tolerance_rad);
            status_message_ = last_error_;
            return false;
        }
    }

    // Snapshot immutable execution data before entering Play Mode.
    ResetRunData();
    active_config_ = config_;
    editor_ = editor;
    trajectory_ = *traj_ptr;
    planned_snapshot_ = live_snap;
    robot_name_ = bridge.GetRobotName();
    base_link_name_ = bridge.GetBaseLinkName();
    joint_names_ = joint_names;
    active_mask_ = planning_session->GetActiveJointMask();
    if (active_mask_.size() != joint_names_.size()) {
        active_mask_.assign(joint_names_.size(), 1);
    }
    ee_link_id_ = planning_session->GetResolvedEndEffectorLinkId();
    if (ee_link_id_ < 0 || ee_link_id_ >= planned_snapshot_->kin.num_bodies()) {
        ee_link_id_ = planned_snapshot_->kin.num_bodies() - 1;
    }
    if (ee_link_id_ >= 0 && static_cast<std::size_t>(ee_link_id_) < bridge.GetLinkNames().size()) {
        ee_link_name_ = bridge.GetLinkNames()[static_cast<std::size_t>(ee_link_id_)];
    }
    fk_bpos_scratch_.resize(static_cast<std::size_t>(planned_snapshot_->kin.num_bodies()));
    fk_brot_scratch_.resize(static_cast<std::size_t>(planned_snapshot_->kin.num_bodies()));

    q_start_ = q_start;
    q_goal_ = q_goal;
    q_init_ = config_.reset_robot_to_start ? q_start_ : current_q;
    last_reference_q_ = q_start_;
    last_measured_q_ = q_init_;
    abort_hold_q_ = q_init_;
    t0_ = trajectory_.times(0);
    duration_ = std::max(0.0, trajectory_.duration());
    stats_.trajectory_duration_s = duration_;
    stats_.per_joint_peak_error_rad.assign(static_cast<std::size_t>(J), 0.0);
    stats_.per_joint_peak_abs_effort.assign(static_cast<std::size_t>(J), 0.0);
    stats_.per_joint_last_error_rad.assign(static_cast<std::size_t>(J), 0.0);
    stats_.per_joint_last_effort.assign(static_cast<std::size_t>(J), 0.0);
    reference_ee_path_points_ = planning_session->GetDebugOverlayData().ee_path_points;
    start_paused_after_init_ = config_.start_paused;

    // 2. Launch Play Mode runtime SceneTree with NodeScripts disabled & MuJoCoCpu forced.
    //    Start ScenePlaySession BEFORE mutating SimulationServer::SetFixedTimeStep so ScenePlaySession
    //    snapshots the true pre-play imperative settings and override mask (not this run's temporary dt),
    //    then apply config_.fixed_time_step before BuildWorldFromScene(runtime_root).
    ScenePlayStartOptions play_opts;
    play_opts.run_node_scripts = false;
    play_opts.override_backend = PhysicsBackendType::MuJoCoCpu;
    if (!editor->StartScenePlaySession(play_opts)) {
        const std::string err = editor->GetScenePlaySessionLastError();
        CleanupFailedStart(editor, simulation,
                           err.empty() ? "Failed to start isolated Play runtime scene." : err);
        return false;
    }

    saved_fixed_time_step_ = simulation->GetFixedTimeStep();
    simulation->SetFixedTimeStep(static_cast<RealType>(config_.fixed_time_step));
    bound_fixed_time_step_ = simulation->GetFixedTimeStep();
    const double applied_dt_tol = std::max(1e-9, 1e-6 * config_.fixed_time_step);
    if (!std::isfinite(static_cast<double>(bound_fixed_time_step_)) ||
        std::abs(static_cast<double>(bound_fixed_time_step_) - config_.fixed_time_step) > applied_dt_tol) {
        CleanupFailedStart(editor, simulation,
                           "Failed to apply configured fixed time step to SimulationServer.");
        return false;
    }

    // Keep MotionPlanningSession suspended immediately (without waiting for the next ImGui frame).
    editor->UpdatePlanningSessions(0.0);

    Node* runtime_root = editor->GetActiveSceneRoot();
    Robot3D* runtime_robot = MapRobotToRuntimeTree(edited_root, target_robot, runtime_root, robot_name_);
    if (runtime_root == nullptr || runtime_robot == nullptr || !editor->IsRuntimeNode(runtime_robot)) {
        CleanupFailedStart(editor, simulation,
                           fmt::format("Failed to locate runtime clone for robot '{}'.", robot_name_));
        return false;
    }

    // 3. Inspect runtime robot joints: pre-validate actuator topologies, collect static base links,
    //    record per-joint effort limits, and align the runtime clone to q=0 rest link geometry +
    //    joint_position=q_init BEFORE BuildWorldFromScene(runtime_root) (zero double-rotation!).
    std::vector<Joint3D*> runtime_joints;
    CollectRobotJointsRecursive(runtime_robot, runtime_robot, &runtime_joints);
    static_base_links_ = CollectStaticBaseLinks(runtime_joints, base_link_name_);

    std::unordered_map<std::string, std::size_t> joint_name_to_idx;
    joint_name_to_idx.reserve(joint_names_.size());
    for (std::size_t j = 0; j < joint_names_.size(); ++j) {
        joint_name_to_idx.emplace(joint_names_[j], j);
    }

    joint_effort_limits_.assign(joint_names_.size(), 0.0);
    std::unordered_map<Joint3D*, double> extra_joint_initial_positions;
    for (Joint3D* joint : runtime_joints) {
        if (joint == nullptr || !IsSingleDofMovableJointType(joint->GetJointType())) {
            continue;
        }
        if (joint->IsAffineActuatorEnabled()) {
            CleanupFailedStart(editor, simulation,
                               fmt::format("Composite tracking control is unsupported for affine actuator on joint '{}::{}'.",
                                           robot_name_, joint->GetName()));
            return false;
        }
        if (joint->GetDriveMode() != JointDriveMode::Passive && !IsUnitGearVector(joint->GetGear())) {
            CleanupFailedStart(editor, simulation,
                               fmt::format("Composite tracking control is unsupported for non-unit gear on joint '{}::{}'.",
                                           robot_name_, joint->GetName()));
            return false;
        }
        if (const auto it = joint_name_to_idx.find(joint->GetName()); it != joint_name_to_idx.end()) {
            joint_effort_limits_[it->second] = static_cast<double>(joint->GetEffortLimit());
        } else {
            extra_joint_initial_positions.emplace(joint, static_cast<double>(joint->GetJointPosition()));
        }
    }

    // Restore zero-angle assembly link transforms on the runtime clone so MuJoCoSceneCompiler builds
    // exact q=0 rest kinematics (matching PlanningSceneBridge FK), while setting joint_position = q_init
    // so MuJoCoPhysicsWorld::Build() initializes data->qpos = q_init cleanly with zero shock.
    runtime_robot->SetMode(RobotMode::Assembly);
    runtime_joint_effective_inertias_ = EstimateRuntimeJointEffectiveInertias(runtime_robot, runtime_joints);
    joint_effective_inertias_.assign(joint_names_.size(), 0.0);
    for (std::size_t j = 0; j < joint_names_.size(); ++j) {
        if (const auto iit = runtime_joint_effective_inertias_.find(joint_names_[j]);
            iit != runtime_joint_effective_inertias_.end()) {
            joint_effective_inertias_[j] = iit->second;
        }
    }
    for (Joint3D* joint : runtime_joints) {
        if (joint == nullptr || !IsSingleDofMovableJointType(joint->GetJointType())) {
            continue;
        }
        joint->RestoreMotionReferenceState(0.0, true, false);
        if (const auto it = joint_name_to_idx.find(joint->GetName()); it != joint_name_to_idx.end()) {
            const RealType q_val = static_cast<RealType>(q_init_[static_cast<Eigen::Index>(it->second)]);
            joint->SetJointPosition(q_val);
            joint->SetInitialPosition(q_val);
        } else if (const auto eit = extra_joint_initial_positions.find(joint);
                   eit != extra_joint_initial_positions.end()) {
            const RealType q_val = static_cast<RealType>(eit->second);
            joint->SetJointPosition(q_val);
            joint->SetInitialPosition(q_val);
        }
    }

    // 4. Build MuJoCo physics world from the aligned runtime clone.
    simulation->SetPaused(true);
    simulation->ClearWorld();
    simulation->SetSyncSceneOnFixedStep(false);
    if (!simulation->BuildWorldFromScene(runtime_root)) {
        const std::string err = simulation->GetLastError();
        CleanupFailedStart(editor, simulation,
                           err.empty() ? "Failed to build MuJoCo physics world for trajectory execution." : err);
        return false;
    }

    // Enable Motion mode on the runtime clone so SyncSceneFromWorld() animates links & joints during Play.
    runtime_robot->SetMode(RobotMode::Motion);

    is_asynchronous_ = simulation->IsSessionAsynchronous();
    bound_session_epoch_ = simulation->GetSessionClockEpoch();

    // Register epoch-bound FixedStepCompleted callback via B-3a ID contract.
    completed_callback_id_ = simulation->SetFixedStepCompletedCallback(
            [this](const std::shared_ptr<const SimulationStateFrame>& frame) {
                OnFixedStepCompleted(frame);
            },
            /*bind_to_current_epoch=*/true);
    if (completed_callback_id_ == 0 ||
        !simulation->IsFixedStepCompletedCallbackActive(completed_callback_id_)) {
        CleanupFailedStart(editor, simulation,
                           "Failed to register FixedStepCompleted safety monitor callback.");
        return false;
    }

    if (is_asynchronous_) {
        // Stay paused in Initializing until SimulationWorker completes Operation::Install
        // and PollInitialization() verifies q(0) alignment + queues gains & initial hold commands.
        state_ = TrajectoryExecutionState::Initializing;
        status_message_ = "Initializing asynchronous MuJoCo world...";
        // If worker already finished synchronously (rare), promote immediately.
        (void)PollInitialization();
        return state_ == TrajectoryExecutionState::Initializing ||
               state_ == TrajectoryExecutionState::Executing;
    }

    // Synchronous MuJoCoCpu: world is immediately ready; verify start alignment and install
    // gains + initial Position(q_init, dq=0, compensate_bias) BEFORE the first physics step.
    const std::shared_ptr<const SimulationStateFrame> init_frame = simulation->CaptureStateFrame();
    if (!init_frame) {
        CleanupFailedStart(editor, simulation, "Failed to capture initial MuJoCo physics state frame.");
        return false;
    }
    double max_start_err = 0.0;
    std::string align_error;
    if (!VerifyStartAlignmentAndCollectExtraJoints(*init_frame, &max_start_err, &align_error)) {
        CleanupFailedStart(editor, simulation, std::move(align_error));
        return false;
    }
    stats_.start_position_error_rad = max_start_err;

    std::string install_error;
    if (!InstallInitialGainsAndHoldCommands(simulation, &install_error)) {
        CleanupFailedStart(editor, simulation, std::move(install_error));
        return false;
    }

    if (const PhysicsRobotState* robot_state = FindRobotState(init_frame->state, robot_name_)) {
        Vector3 init_ee = Vector3::Zero();
        if (ExtractMeasuredEndEffectorPosition(*robot_state, last_measured_q_, &init_ee)) {
            RecordActualEePoint(init_ee, /*force=*/true);
        }
    }

    state_ = TrajectoryExecutionState::Executing;
    status_message_ = "Executing trajectory in MuJoCo...";
    (void)editor->SyncRuntimeSceneFromSimulation();
    simulation->SetPaused(config_.start_paused);
    return true;
#endif
}

bool TrajectoryExecutionSession::Stop() {
    Editor* active_editor = editor_ != nullptr ? editor_ : pending_restart_editor_;
    SimulationServer* simulation = SimulationServer::HasInstance()
                                           ? SimulationServer::GetInstance()
                                           : nullptr;
    if (active_editor != nullptr && active_editor->IsPlayActiveOrResetPending()) {
        // Editor::StopScene() invokes OnPlaySessionStopped() (cancelling any pending restart
        // and releasing its bridge play lock) before tearing down the world/play session.
        return active_editor->StopScene();
    }
    OnPlaySessionStopped();
    if (simulation != nullptr) {
        simulation->SetPaused(true);
    }
    return true;
}

bool TrajectoryExecutionSession::Restart(Editor* editor, MotionPlanningSession* planning_session) {
#if !defined(GOBOT_HAS_PLANNING)
    (void)editor;
    (void)planning_session;
    last_error_ = "Trajectory execution requires GOB_BUILD_COAL=ON.";
    status_message_ = last_error_;
    return false;
#else
    if (editor == nullptr || planning_session == nullptr) {
        last_error_ = "Trajectory execution requires valid Editor and MotionPlanningSession.";
        status_message_ = last_error_;
        return false;
    }
    if (pending_restart_) {
        pending_restart_editor_ = editor;
        pending_restart_planning_session_ = planning_session;
        AcquirePendingRestartPlayLock(editor->GetEngineContext());
        (void)PollPendingRestart();
        return IsActive();
    }

    // Hold EngineContext's ref-counted scene play lock continuously across Stop() -> pending-wait
    // or immediate Start() so the edited scene cannot be mutated during the restart handoff.
    EngineContext* context = editor->GetEngineContext();
    struct ScopedPlayLock {
        EngineContext* ctx = nullptr;
        explicit ScopedPlayLock(EngineContext* c) : ctx(c) {
            if (ctx != nullptr) {
                ctx->AcquireScenePlayLock();
            }
        }
        ~ScopedPlayLock() {
            if (ctx != nullptr) {
                ctx->ReleaseScenePlayLock();
            }
        }
    } handoff_lock(context);

    if (IsActive()) {
        (void)Stop();
    }
    if (editor->IsPlayActiveOrResetPending()) {
        (void)editor->StopScene();
    }

    SimulationServer* simulation = SimulationServer::HasInstance()
                                           ? SimulationServer::GetInstance()
                                           : nullptr;
    const bool must_wait_for_retire =
            (simulation != nullptr && simulation->IsWorkerRetiring()) ||
            editor->IsScenePlaySessionRunning() ||
            editor->HasPendingDeferredPlayReset();
    if (must_wait_for_retire) {
        pending_restart_ = true;
        pending_restart_editor_ = editor;
        pending_restart_planning_session_ = planning_session;
        AcquirePendingRestartPlayLock(context);
        state_ = TrajectoryExecutionState::Initializing;
        abort_reason_ = TrajectoryExecutionAbortReason::None;
        is_asynchronous_ = simulation != nullptr && simulation->IsAsyncSteppingEnabled();
        last_error_.clear();
        status_message_ = "Waiting for previous physics worker to stop before restarting...";
        editor->UpdatePlanningSessions(0.0);
        // Opportunistically advance immediately if retirement already completed.
        (void)PollPendingRestart();
        return IsActive();
    }

    return Start(editor, planning_session);
#endif
}

bool TrajectoryExecutionSession::PollPendingRestart() {
#if !defined(GOBOT_HAS_PLANNING)
    CancelPendingRestart(/*clear_status_to_cancelled=*/false);
    return false;
#else
    if (!pending_restart_) {
        return false;
    }
    Editor* target_editor = pending_restart_editor_;
    MotionPlanningSession* target_planning = pending_restart_planning_session_;
    if (target_editor == nullptr || target_planning == nullptr) {
        CancelPendingRestart(/*clear_status_to_cancelled=*/false);
        last_error_ = "Trajectory execution restart target became unavailable.";
        status_message_ = last_error_;
        return false;
    }
    SimulationServer* simulation = SimulationServer::HasInstance()
                                           ? SimulationServer::GetInstance()
                                           : nullptr;
    if ((simulation != nullptr && simulation->IsWorkerRetiring()) ||
        target_editor->IsScenePlaySessionRunning() ||
        target_editor->HasPendingDeferredPlayReset()) {
        return false;
    }

    // Transfer bridge play lock into a local RAII guard so IsScenePlayActive() stays continuously
    // true across Start() -> StartScenePlaySession(), and releases cleanly on any failure path.
    EngineContext* lock_context = pending_restart_lock_context_;
    pending_restart_lock_context_ = nullptr;
    struct PendingRestartLockReleaseGuard {
        EngineContext* ctx = nullptr;
        void Release() {
            if (ctx != nullptr) {
                ctx->ReleaseScenePlayLock();
                ctx = nullptr;
            }
        }
        ~PendingRestartLockReleaseGuard() { Release(); }
    } bridge_lock_release{lock_context};

    pending_restart_ = false;
    pending_restart_editor_ = nullptr;
    pending_restart_planning_session_ = nullptr;
    state_ = TrajectoryExecutionState::Idle;

    const bool started = Start(target_editor, target_planning);
    if (!started) {
        bridge_lock_release.Release();
        target_editor->UpdatePlanningSessions(0.0);
        return false;
    }
    return state_ == TrajectoryExecutionState::Executing;
#endif
}

bool TrajectoryExecutionSession::HasRegisteredCompletedCallback() const {
    if (completed_callback_id_ == 0 || !SimulationServer::HasInstance()) {
        return false;
    }
    return SimulationServer::GetInstance()->IsFixedStepCompletedCallbackActive(completed_callback_id_);
}

bool TrajectoryExecutionSession::ValidateRuntimeIntegrity() {
    if (state_ == TrajectoryExecutionState::Idle || pending_restart_) {
        return true;
    }
    if (state_ == TrajectoryExecutionState::Aborted ||
        state_ == TrajectoryExecutionState::Faulted) {
        return false;
    }
    if (!SimulationServer::HasInstance()) {
        TransitionToFaulted(nullptr,
                            TrajectoryExecutionAbortReason::ExternalSessionInterrupted,
                            "SimulationServer became unavailable during trajectory execution.");
        return false;
    }
    return ValidateRuntimeIntegrity(SimulationServer::GetInstance());
}

bool TrajectoryExecutionSession::ValidateRuntimeIntegrity(SimulationServer* simulation) {
    if (state_ == TrajectoryExecutionState::Idle || pending_restart_) {
        return true;
    }
    if (state_ == TrajectoryExecutionState::Aborted ||
        state_ == TrajectoryExecutionState::Faulted) {
        return false;
    }
    if (simulation == nullptr) {
        TransitionToFaulted(nullptr,
                            TrajectoryExecutionAbortReason::ExternalSessionInterrupted,
                            "SimulationServer became unavailable during trajectory execution.");
        return false;
    }
    if (simulation->IsFaulted()) {
        const std::string err = simulation->GetLastError();
        TransitionToFaulted(simulation,
                            TrajectoryExecutionAbortReason::SimulationFaulted,
                            err.empty() ? "SimulationServer faulted during trajectory execution." : err);
        return false;
    }
    if (!simulation->HasWorld() || simulation->GetSessionClockEpoch() != bound_session_epoch_) {
        TransitionToFaulted(
                simulation,
                TrajectoryExecutionAbortReason::ExternalSessionInterrupted,
                "Simulation world was reset, replaced, or cleared externally during trajectory execution.");
        return false;
    }
    if (completed_callback_id_ == 0 ||
        !simulation->IsFixedStepCompletedCallbackActive(completed_callback_id_)) {
        TransitionToFaulted(
                simulation,
                TrajectoryExecutionAbortReason::ExternalSessionInterrupted,
                "Trajectory execution safety monitor callback was replaced or cleared externally.");
        return false;
    }
    const double expected_dt = static_cast<double>(bound_fixed_time_step_);
    const double actual_dt = static_cast<double>(simulation->GetFixedTimeStep());
    const double dt_tol = std::max(1e-9, 1e-6 * std::max(expected_dt, 1e-6));
    if (!std::isfinite(actual_dt) || actual_dt <= 0.0 ||
        std::abs(actual_dt - expected_dt) > dt_tol) {
        TransitionToFaulted(
                simulation,
                TrajectoryExecutionAbortReason::ExternalSessionInterrupted,
                fmt::format("Simulation fixed time step changed externally from {:.6f} s to {:.6f} s during trajectory execution.",
                            expected_dt,
                            actual_dt));
        return false;
    }
    return true;
}

bool TrajectoryExecutionSession::PollInitialization() {
#if !defined(GOBOT_HAS_PLANNING)
    return false;
#else
    if (pending_restart_) {
        return PollPendingRestart();
    }
    if (state_ != TrajectoryExecutionState::Initializing) {
        return false;
    }
    if (!ValidateRuntimeIntegrity()) {
        return false;
    }
    SimulationServer* simulation = SimulationServer::GetInstance();
    if (!simulation->IsWorldReady() || simulation->IsAsyncOperationPending()) {
        return false;
    }

    const std::shared_ptr<const SimulationStateFrame> init_frame = simulation->CaptureStateFrame();
    if (!init_frame || init_frame->epoch != bound_session_epoch_) {
        TransitionToFaulted(simulation,
                            TrajectoryExecutionAbortReason::StartAlignmentFailed,
                            "Installed asynchronous MuJoCo state frame is missing or stale.");
        return false;
    }

    double max_start_err = 0.0;
    std::string align_error;
    if (!VerifyStartAlignmentAndCollectExtraJoints(*init_frame, &max_start_err, &align_error)) {
        TransitionToFaulted(simulation,
                            TrajectoryExecutionAbortReason::StartAlignmentFailed,
                            std::move(align_error));
        return false;
    }
    stats_.start_position_error_rad = max_start_err;

    std::string install_error;
    if (!InstallInitialGainsAndHoldCommands(simulation, &install_error)) {
        TransitionToFaulted(simulation,
                            TrajectoryExecutionAbortReason::CommandRejected,
                            std::move(install_error));
        return false;
    }

    if (const PhysicsRobotState* robot_state = FindRobotState(init_frame->state, robot_name_)) {
        Vector3 init_ee = Vector3::Zero();
        if (ExtractMeasuredEndEffectorPosition(*robot_state, last_measured_q_, &init_ee)) {
            RecordActualEePoint(init_ee, /*force=*/true);
        }
    }

    state_ = TrajectoryExecutionState::Executing;
    status_message_ = "Executing trajectory in MuJoCo...";
    if (editor_ != nullptr) {
        (void)editor_->SyncRuntimeSceneFromSimulation();
    }
    simulation->SetPaused(start_paused_after_init_);
    return true;
#endif
}

bool TrajectoryExecutionSession::VerifyStartAlignmentAndCollectExtraJoints(
        const SimulationStateFrame& frame,
        double* out_max_error,
        std::string* out_error) {
    if (!frame.has_full_physics_state) {
        if (out_error != nullptr) {
            *out_error = "Initial physics state frame does not contain full robot state.";
        }
        return false;
    }
    const PhysicsRobotState* robot_state = FindRobotState(frame.state, robot_name_);
    if (robot_state == nullptr) {
        if (out_error != nullptr) {
            *out_error = fmt::format("Robot '{}' missing from compiled MuJoCo physics world.", robot_name_);
        }
        return false;
    }

    std::unordered_map<std::string, std::size_t> phys_name_to_idx;
    phys_name_to_idx.reserve(robot_state->joints.size());
    for (std::size_t i = 0; i < robot_state->joints.size(); ++i) {
        phys_name_to_idx.emplace(robot_state->joints[i].joint_name, i);
    }

    const std::size_t J = joint_names_.size();
    cached_joint_state_indices_.assign(J, std::numeric_limits<std::size_t>::max());
    Eigen::VectorXd q_meas(static_cast<Eigen::Index>(J));
    std::unordered_set<std::string> known_traj_joints(joint_names_.begin(), joint_names_.end());

    double max_err = 0.0;
    for (std::size_t j = 0; j < J; ++j) {
        const auto it = phys_name_to_idx.find(joint_names_[j]);
        if (it == phys_name_to_idx.end()) {
            if (out_error != nullptr) {
                *out_error = fmt::format("Planned joint '{}::{}' missing from compiled MuJoCo world.",
                                         robot_name_, joint_names_[j]);
            }
            return false;
        }
        cached_joint_state_indices_[j] = it->second;
        const double qm = static_cast<double>(robot_state->joints[it->second].position);
        if (!std::isfinite(qm)) {
            if (out_error != nullptr) {
                *out_error = fmt::format("Initial measured position for joint '{}::{}' is non-finite.",
                                         robot_name_, joint_names_[j]);
            }
            return false;
        }
        q_meas[static_cast<Eigen::Index>(j)] = qm;
        const double err = std::abs(qm - q_start_[static_cast<Eigen::Index>(j)]);
        max_err = std::max(max_err, err);
    }

    if (max_err > active_config_.start_alignment_tolerance_rad) {
        if (out_error != nullptr) {
            *out_error = fmt::format(
                    "Initial MuJoCo joint alignment error {:.5f} rad exceeds tolerance {:.5f} rad.",
                    max_err,
                    active_config_.start_alignment_tolerance_rad);
        }
        return false;
    }

    // Collect any extra controllable 1-DOF joints present in MuJoCo but not in trajectory joint list.
    extra_locked_joints_.clear();
    const PhysicsRobotSnapshot* robot_snap = nullptr;
    if (SimulationServer::HasInstance()) {
        if (const Ref<PhysicsWorld> world = SimulationServer::GetInstance()->GetWorld(); world.IsValid()) {
            robot_snap = FindRobotSnapshot(world->GetSceneSnapshot(), robot_name_);
        }
    }
    for (const PhysicsJointState& js : robot_state->joints) {
        if (known_traj_joints.contains(js.joint_name)) {
            continue;
        }
        if (!IsSingleDofMovableJointType(static_cast<JointType>(js.joint_type))) {
            continue;
        }
        double effort_lim = 0.0;
        if (robot_snap != nullptr) {
            for (const PhysicsJointSnapshot& jsnap : robot_snap->joints) {
                if (jsnap.name == js.joint_name) {
                    effort_lim = static_cast<double>(jsnap.effort_limit);
                    break;
                }
            }
        }
        const double pos = std::isfinite(static_cast<double>(js.position))
                                   ? static_cast<double>(js.position)
                                   : 0.0;
        double eff_inertia = 0.0;
        if (const auto iit = runtime_joint_effective_inertias_.find(js.joint_name);
            iit != runtime_joint_effective_inertias_.end()) {
            eff_inertia = iit->second;
        }
        extra_locked_joints_.push_back({js.joint_name, pos, effort_lim, eff_inertia});
    }

    last_measured_q_ = q_meas;
    abort_hold_q_ = q_meas;
    if (out_max_error != nullptr) {
        *out_max_error = max_err;
    }
    return true;
}

bool TrajectoryExecutionSession::InstallInitialGainsAndHoldCommands(SimulationServer* simulation,
                                                                    std::string* out_error) {
    SimulationScene* runtime_scene = simulation != nullptr ? simulation->GetRuntimeScene() : nullptr;
    if (runtime_scene == nullptr || !runtime_scene->IsValid()) {
        if (out_error != nullptr) {
            *out_error = "Simulation runtime scene is unavailable for installing tracking gains.";
        }
        return false;
    }

    for (std::size_t j = 0; j < joint_names_.size(); ++j) {
        const double eff_inertia = j < joint_effective_inertias_.size() ? joint_effective_inertias_[j] : 0.0;
        const JointControllerGains gains =
                ResolveJointGainsForConfig(active_config_, joint_names_[j], joint_effort_limits_[j], eff_inertia);
        if (!runtime_scene->SetJointGains(robot_name_, joint_names_[j], gains)) {
            if (out_error != nullptr) {
                *out_error = runtime_scene->GetLastError();
            }
            return false;
        }
        JointControllerCommand cmd;
        cmd.mode = PhysicsJointControlMode::Position;
        cmd.target_position = static_cast<RealType>(q_init_[static_cast<Eigen::Index>(j)]);
        cmd.target_velocity = 0.0;
        cmd.target_effort = 0.0;
        cmd.compensate_bias = active_config_.compensate_bias;
        if (!runtime_scene->SetJointCommand(robot_name_, joint_names_[j], cmd)) {
            if (out_error != nullptr) {
                *out_error = runtime_scene->GetLastError();
            }
            return false;
        }
    }

    for (const ExtraLockedJoint& extra : extra_locked_joints_) {
        const JointControllerGains gains =
                ResolveJointGainsForConfig(active_config_, extra.name, extra.effort_limit, extra.effective_inertia);
        if (!runtime_scene->SetJointGains(robot_name_, extra.name, gains)) {
            if (out_error != nullptr) {
                *out_error = runtime_scene->GetLastError();
            }
            return false;
        }
        JointControllerCommand cmd;
        cmd.mode = PhysicsJointControlMode::Position;
        cmd.target_position = static_cast<RealType>(extra.position);
        cmd.target_velocity = 0.0;
        cmd.target_effort = 0.0;
        cmd.compensate_bias = active_config_.compensate_bias;
        if (!runtime_scene->SetJointCommand(robot_name_, extra.name, cmd)) {
            if (out_error != nullptr) {
                *out_error = runtime_scene->GetLastError();
            }
            return false;
        }
    }
    return true;
}

bool TrajectoryExecutionSession::SubmitTrackingCommands(SimulationServer* simulation,
                                                        const Eigen::VectorXd& q_d,
                                                        const Eigen::VectorXd& dq_d,
                                                        std::string* out_error) {
    SimulationScene* runtime_scene = simulation != nullptr ? simulation->GetRuntimeScene() : nullptr;
    if (runtime_scene == nullptr || !runtime_scene->IsValid()) {
        if (out_error != nullptr) {
            *out_error = "Simulation runtime scene is unavailable for submitting tracking commands.";
        }
        return false;
    }

    for (std::size_t j = 0; j < joint_names_.size(); ++j) {
        const bool is_active = (j < active_mask_.size()) ? (active_mask_[j] != 0) : true;
        JointControllerCommand cmd;
        cmd.mode = PhysicsJointControlMode::Position;
        cmd.target_position = static_cast<RealType>(
                is_active ? q_d[static_cast<Eigen::Index>(j)] : q_start_[static_cast<Eigen::Index>(j)]);
        cmd.target_velocity = static_cast<RealType>(
                is_active ? dq_d[static_cast<Eigen::Index>(j)] : 0.0);
        cmd.target_effort = 0.0;
        cmd.compensate_bias = active_config_.compensate_bias;
        if (!runtime_scene->SetJointCommand(robot_name_, joint_names_[j], cmd)) {
            if (out_error != nullptr) {
                *out_error = runtime_scene->GetLastError();
            }
            return false;
        }
    }

    for (const ExtraLockedJoint& extra : extra_locked_joints_) {
        JointControllerCommand cmd;
        cmd.mode = PhysicsJointControlMode::Position;
        cmd.target_position = static_cast<RealType>(extra.position);
        cmd.target_velocity = 0.0;
        cmd.target_effort = 0.0;
        cmd.compensate_bias = active_config_.compensate_bias;
        if (!runtime_scene->SetJointCommand(robot_name_, extra.name, cmd)) {
            if (out_error != nullptr) {
                *out_error = runtime_scene->GetLastError();
            }
            return false;
        }
    }
    return true;
}

bool TrajectoryExecutionSession::SubmitSafeHoldCommands(SimulationServer* simulation,
                                                        const Eigen::VectorXd& hold_q,
                                                        std::string* out_error) {
    const Eigen::VectorXd zero_vel = Eigen::VectorXd::Zero(hold_q.size());
    SimulationScene* runtime_scene = simulation != nullptr ? simulation->GetRuntimeScene() : nullptr;
    if (runtime_scene == nullptr || !runtime_scene->IsValid()) {
        if (out_error != nullptr) {
            *out_error = "Simulation runtime scene is unavailable for submitting safe hold commands.";
        }
        return false;
    }
    for (std::size_t j = 0; j < joint_names_.size(); ++j) {
        const double q_target = (static_cast<Eigen::Index>(j) < hold_q.size() &&
                                 std::isfinite(hold_q[static_cast<Eigen::Index>(j)]))
                                        ? hold_q[static_cast<Eigen::Index>(j)]
                                        : q_start_[static_cast<Eigen::Index>(j)];
        JointControllerCommand cmd;
        cmd.mode = PhysicsJointControlMode::Position;
        cmd.target_position = static_cast<RealType>(q_target);
        cmd.target_velocity = static_cast<RealType>(zero_vel.size() > static_cast<Eigen::Index>(j) ? 0.0 : 0.0);
        cmd.target_effort = 0.0;
        cmd.compensate_bias = active_config_.compensate_bias;
        if (!runtime_scene->SetJointCommand(robot_name_, joint_names_[j], cmd)) {
            if (out_error != nullptr) {
                *out_error = runtime_scene->GetLastError();
            }
            return false;
        }
    }
    for (const ExtraLockedJoint& extra : extra_locked_joints_) {
        JointControllerCommand cmd;
        cmd.mode = PhysicsJointControlMode::Position;
        cmd.target_position = static_cast<RealType>(extra.position);
        cmd.target_velocity = 0.0;
        cmd.target_effort = 0.0;
        cmd.compensate_bias = active_config_.compensate_bias;
        if (!runtime_scene->SetJointCommand(robot_name_, extra.name, cmd)) {
            if (out_error != nullptr) {
                *out_error = runtime_scene->GetLastError();
            }
            return false;
        }
    }
    return true;
}

void TrajectoryExecutionSession::OnFixedStepPre(double fixed_delta) {
#if !defined(GOBOT_HAS_PLANNING)
    (void)fixed_delta;
    return;
#else
    if (state_ == TrajectoryExecutionState::Idle) {
        return;
    }
    if (!SimulationServer::HasInstance()) {
        return;
    }
    SimulationServer* simulation = SimulationServer::GetInstance();
    if (state_ == TrajectoryExecutionState::Initializing ||
        state_ == TrajectoryExecutionState::Aborted ||
        state_ == TrajectoryExecutionState::Faulted) {
        simulation->CancelCurrentFixedStep();
        simulation->SetPaused(true);
        return;
    }

    if (!ValidateRuntimeIntegrity(simulation)) {
        return;
    }

    const double expected_dt = static_cast<double>(bound_fixed_time_step_);
    const double dt_tol = std::max(1e-9, 1e-6 * std::max(expected_dt, 1e-6));
    if (std::isfinite(fixed_delta) && fixed_delta > 0.0 &&
        std::abs(fixed_delta - expected_dt) > dt_tol) {
        TransitionToFaulted(
                simulation,
                TrajectoryExecutionAbortReason::ExternalSessionInterrupted,
                fmt::format("Physics step delta {:.6f} s mismatched trajectory execution fixed time step {:.6f} s.",
                            fixed_delta,
                            expected_dt));
        return;
    }

    const double dt = (std::isfinite(fixed_delta) && fixed_delta > 0.0)
                              ? fixed_delta
                              : static_cast<double>(simulation->GetFixedTimeStep());
    const double sim_now = std::max(0.0, static_cast<double>(simulation->GetSimulationTime()));
    const double next_t = sim_now + dt;

    Eigen::VectorXd q_d;
    Eigen::VectorXd dq_d;
    if (state_ == TrajectoryExecutionState::HoldingGoal || next_t >= duration_ - 1e-12) {
        q_d = q_goal_;
        dq_d = Eigen::VectorXd::Zero(q_goal_.size());
    } else {
        const double target_t = std::min(next_t, duration_);
        if (!EvaluateReferenceAtTime(target_t, &q_d, &dq_d)) {
            TransitionToFaulted(simulation,
                                TrajectoryExecutionAbortReason::NonFiniteState,
                                "Failed to evaluate reference trajectory spline.");
            return;
        }
    }

    std::string cmd_err;
    if (!SubmitTrackingCommands(simulation, q_d, dq_d, &cmd_err)) {
        TransitionToFaulted(simulation,
                            TrajectoryExecutionAbortReason::CommandRejected,
                            cmd_err.empty() ? "Physics backend rejected trajectory tracking command." : cmd_err);
        return;
    }

    commanded_time_s_ = next_t;
    stats_.commanded_time_s = commanded_time_s_;
#endif
}

void TrajectoryExecutionSession::OnFixedStepCompleted(
        const std::shared_ptr<const SimulationStateFrame>& frame) {
#if !defined(GOBOT_HAS_PLANNING)
    (void)frame;
    return;
#else
    if (state_ != TrajectoryExecutionState::Executing &&
        state_ != TrajectoryExecutionState::HoldingGoal) {
        return;
    }
    if (!SimulationServer::HasInstance()) {
        return;
    }
    SimulationServer* simulation = SimulationServer::GetInstance();
    if (simulation->GetSessionClockEpoch() != bound_session_epoch_) {
        return;
    }
    if (!frame || frame->epoch != bound_session_epoch_) {
        return;
    }
    if (frame->tick <= stats_.last_completed_tick) {
        return;
    }
    if (!frame->has_full_physics_state || !frame->step.completed || !frame->step.state_valid ||
        !std::isfinite(static_cast<double>(frame->simulation_time))) {
        TransitionToFaulted(simulation,
                            TrajectoryExecutionAbortReason::NonFiniteState,
                            "Completed step frame lacked authoritative full physics state.");
        return;
    }

    const PhysicsRobotState* robot_state = FindRobotState(frame->state, robot_name_);
    if (robot_state == nullptr) {
        TransitionToFaulted(simulation,
                            TrajectoryExecutionAbortReason::NonFiniteState,
                            fmt::format("Tracked robot '{}' missing from completed physics state frame.", robot_name_));
        return;
    }

    const std::size_t J = joint_names_.size();
    const double sim_time = static_cast<double>(frame->simulation_time);
    stats_.last_completed_tick = frame->tick;
    ++stats_.executed_steps;
    stats_.current_time_s = sim_time;

    Eigen::VectorXd q_meas(static_cast<Eigen::Index>(J));
    Eigen::VectorXd dq_meas(static_cast<Eigen::Index>(J));
    Eigen::VectorXd effort_meas(static_cast<Eigen::Index>(J));
    std::uint64_t step_saturated_joints = 0;
    double step_max_abs_effort = 0.0;
    bool any_non_finite = false;

    for (std::size_t j = 0; j < J; ++j) {
        const PhysicsJointState* js = nullptr;
        if (j < cached_joint_state_indices_.size() &&
            cached_joint_state_indices_[j] < robot_state->joints.size() &&
            robot_state->joints[cached_joint_state_indices_[j]].joint_name == joint_names_[j]) {
            js = &robot_state->joints[cached_joint_state_indices_[j]];
        } else {
            for (std::size_t k = 0; k < robot_state->joints.size(); ++k) {
                if (robot_state->joints[k].joint_name == joint_names_[j]) {
                    if (j < cached_joint_state_indices_.size()) {
                        cached_joint_state_indices_[j] = k;
                    }
                    js = &robot_state->joints[k];
                    break;
                }
            }
        }
        if (js == nullptr) {
            TransitionToFaulted(simulation,
                                TrajectoryExecutionAbortReason::NonFiniteState,
                                fmt::format("Joint '{}::{}' missing from physics state frame.",
                                            robot_name_, joint_names_[j]));
            return;
        }
        const double qm = static_cast<double>(js->position);
        const double dqm = static_cast<double>(js->velocity);
        const double ef = static_cast<double>(js->effort);
        if (!std::isfinite(qm) || !std::isfinite(dqm) || !std::isfinite(ef)) {
            any_non_finite = true;
        }
        q_meas[static_cast<Eigen::Index>(j)] = qm;
        dq_meas[static_cast<Eigen::Index>(j)] = dqm;
        effort_meas[static_cast<Eigen::Index>(j)] = ef;
        const double abs_ef = std::isfinite(ef) ? std::abs(ef) : 0.0;
        step_max_abs_effort = std::max(step_max_abs_effort, abs_ef);
        if (js->effort_saturated) {
            ++step_saturated_joints;
        }
        stats_.per_joint_last_effort[j] = ef;
        stats_.per_joint_peak_abs_effort[j] = std::max(stats_.per_joint_peak_abs_effort[j], abs_ef);
    }

    if (any_non_finite) {
        TriggerSafetyAbort(simulation,
                           TrajectoryExecutionAbortReason::NonFiniteState,
                           "Non-finite joint position, velocity, or effort detected during execution.",
                           last_reference_q_,
                           sim_time);
        return;
    }

    if (step_saturated_joints > 0) {
        ++stats_.effort_saturation_steps;
        stats_.effort_saturation_joint_events += step_saturated_joints;
    }

    // Evaluate reference at frame->simulation_time (clamped to [0, duration]).
    const double ref_t = std::clamp(sim_time, 0.0, duration_);
    Eigen::VectorXd q_ref;
    Eigen::VectorXd dq_ref;
    if (ref_t >= duration_ - 1e-12) {
        q_ref = q_goal_;
        dq_ref = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(J));
    } else if (!EvaluateReferenceAtTime(ref_t, &q_ref, &dq_ref)) {
        TriggerSafetyAbort(simulation,
                           TrajectoryExecutionAbortReason::NonFiniteState,
                           "Reference trajectory spline evaluation produced non-finite values.",
                           q_meas,
                           sim_time);
        return;
    }

    double step_max_joint_err = 0.0;
    std::size_t step_worst_joint = 0;
    double step_sum_sq_err = 0.0;
    for (std::size_t j = 0; j < J; ++j) {
        const double err = std::abs(q_meas[static_cast<Eigen::Index>(j)] -
                                    q_ref[static_cast<Eigen::Index>(j)]);
        stats_.per_joint_last_error_rad[j] = err;
        stats_.per_joint_peak_error_rad[j] = std::max(stats_.per_joint_peak_error_rad[j], err);
        step_sum_sq_err += err * err;
        if (err > step_max_joint_err) {
            step_max_joint_err = err;
            step_worst_joint = j;
        }
    }

    bool peak_updated = false;
    if (step_max_joint_err > stats_.peak_joint_error_rad) {
        stats_.peak_joint_error_rad = step_max_joint_err;
        stats_.peak_joint_error_time_s = sim_time;
        stats_.peak_joint_error_joint_name = joint_names_[step_worst_joint];
        peak_updated = true;
    }
    sum_sq_joint_err_ += step_sum_sq_err;
    total_joint_samples_ += J;
    stats_.rms_joint_error_rad = (total_joint_samples_ > 0)
                                         ? std::sqrt(sum_sq_joint_err_ / static_cast<double>(total_joint_samples_))
                                         : 0.0;

    // End-effector tracking error (measured link pose vs FK reference pose).
    double step_ee_err_m = 0.0;
    Vector3 ee_ref_pos = Vector3::Zero();
    Vector3 ee_meas_pos = Vector3::Zero();
    const bool has_ref_ee = ComputeFkEndEffectorPosition(q_ref, &ee_ref_pos);
    const bool has_meas_ee = ExtractMeasuredEndEffectorPosition(*robot_state, q_meas, &ee_meas_pos);
    if (has_ref_ee && has_meas_ee) {
        step_ee_err_m = static_cast<double>((ee_meas_pos - ee_ref_pos).norm());
        if (step_ee_err_m > stats_.peak_ee_error_m) {
            stats_.peak_ee_error_m = step_ee_err_m;
            stats_.peak_ee_error_time_s = sim_time;
            peak_updated = true;
        }
        sum_sq_ee_err_ += step_ee_err_m * step_ee_err_m;
        ++total_ee_samples_;
        stats_.rms_ee_error_m = std::sqrt(sum_sq_ee_err_ / static_cast<double>(total_ee_samples_));
    }

    last_reference_q_ = q_ref;
    last_measured_q_ = q_meas;

    // Unexpected contact filter: ignore legal static base-link support contacts with static environment;
    // flag movable-link contacts (or self-contacts involving any movable link) above force threshold.
    bool step_unexpected_contact = false;
    double step_peak_contact_force = 0.0;
    std::string step_contact_pair;
    if (frame->has_contact_state) {
        for (const PhysicsContactState& contact : frame->state.contacts) {
            const bool a_is_robot = (contact.robot_name == robot_name_);
            const bool b_is_robot = (contact.other_robot_name == robot_name_);
            if (!a_is_robot && !b_is_robot) {
                continue;
            }
            const bool self_contact = a_is_robot && b_is_robot;
            bool is_legal_base_support = false;
            if (!self_contact) {
                const std::string& robot_link = a_is_robot ? contact.link_name : contact.other_link_name;
                const std::string& other_robot = a_is_robot ? contact.other_robot_name : contact.robot_name;
                if (other_robot.empty() && static_base_links_.contains(robot_link)) {
                    is_legal_base_support = true;
                }
            }
            if (is_legal_base_support) {
                continue;
            }

            const double normal_f = std::isfinite(static_cast<double>(contact.normal_force))
                                            ? static_cast<double>(contact.normal_force)
                                            : 0.0;
            const double total_f = contact.force.allFinite()
                                           ? static_cast<double>(contact.force.norm())
                                           : 0.0;
            const double contact_force_n = std::max(normal_f, total_f);
            const bool exceeds_threshold = (active_config_.unexpected_contact_force_threshold_n > 0.0)
                                                   ? (contact_force_n > active_config_.unexpected_contact_force_threshold_n)
                                                   : (contact_force_n > 0.0 || contact.distance < 0.0);
            if (!exceeds_threshold) {
                continue;
            }

            step_unexpected_contact = true;
            ++stats_.unexpected_contact_count;
            if (contact_force_n >= step_peak_contact_force) {
                step_peak_contact_force = contact_force_n;
                const std::string side_a = contact.link_name.empty() ? contact.shape_name : contact.link_name;
                const std::string side_b = contact.other_link_name.empty() ? contact.other_shape_name : contact.other_link_name;
                step_contact_pair = fmt::format("{} <-> {}",
                                                side_a.empty() ? "robot" : side_a,
                                                side_b.empty() ? "world" : side_b);
            }
        }
    }
    if (step_unexpected_contact) {
        ++stats_.unexpected_contact_steps;
        if (step_peak_contact_force >= stats_.peak_unexpected_contact_force_n) {
            stats_.peak_unexpected_contact_force_n = step_peak_contact_force;
        }
        if (!step_contact_pair.empty()) {
            stats_.last_unexpected_contact_pair = step_contact_pair;
        }
    }

    // Check Executing -> HoldingGoal transition.
    bool just_reached_goal = false;
    if (state_ == TrajectoryExecutionState::Executing && sim_time >= duration_ - 1e-9) {
        state_ = TrajectoryExecutionState::HoldingGoal;
        holding_goal_enter_time_s_ = sim_time;
        stats_.goal_reached = true;
        stats_.goal_reached_time_s = sim_time;
        status_message_ = "Goal reached; holding target pose.";
        just_reached_goal = true;
    }

    // Settling error stats once 0.2 s (active_config_.settling_window_s) of goal-holding has elapsed.
    if (state_ == TrajectoryExecutionState::HoldingGoal &&
        (sim_time - holding_goal_enter_time_s_) >= active_config_.settling_window_s - 1e-9) {
        if (!stats_.settling_window_completed) {
            stats_.settling_window_completed = true;
            stats_.max_settled_ee_error_m = step_ee_err_m;
            stats_.max_settled_joint_error_rad = step_max_joint_err;
        } else {
            stats_.max_settled_ee_error_m = std::max(stats_.max_settled_ee_error_m, step_ee_err_m);
            stats_.max_settled_joint_error_rad =
                    std::max(stats_.max_settled_joint_error_rad, step_max_joint_err);
        }
        stats_.settling_ee_error_m = step_ee_err_m;
        stats_.settling_joint_error_rad = step_max_joint_err;
    }

    // Determine whether a safety abort triggers on this step.
    const bool abort_contact = active_config_.abort_on_unexpected_contact && step_unexpected_contact;
    const bool abort_error = (active_config_.max_joint_error_abort_rad > 0.0) &&
                             (step_max_joint_err > active_config_.max_joint_error_abort_rad);
    const bool step_any_saturated = (step_saturated_joints > 0);
    const bool saturation_rising_edge = step_any_saturated && !prev_step_effort_saturated_;
    const bool contact_rising_edge = step_unexpected_contact && !prev_step_unexpected_contact_;
    prev_step_effort_saturated_ = step_any_saturated;
    prev_step_unexpected_contact_ = step_unexpected_contact;

    telemetry_window_any_saturated_ = telemetry_window_any_saturated_ || step_any_saturated;
    telemetry_window_unexpected_contact_ =
            telemetry_window_unexpected_contact_ || step_unexpected_contact;

    const bool force_sample = (stats_.executed_steps == 1) || peak_updated || just_reached_goal ||
                              abort_contact || abort_error;
    const bool force_telemetry_sample =
            force_sample || saturation_rising_edge || contact_rising_edge;

    if (has_meas_ee) {
        RecordActualEePoint(ee_meas_pos, force_sample);
    }

    // Downsampled telemetry ring buffer with lossless event capture:
    // - Rising edges of saturation / unexpected contact force an immediate sample so even a single
    //   2 ms physics tick event (or pause right after it) is recorded at its exact timestamp/effort.
    // - Sustained multi-tick events aggregate into window flags across the periodic sample interval
    //   so long saturated runs still preserve the full ring-buffer time horizon.
    const double sample_tol = std::max(
            1e-6,
            8.0 * static_cast<double>(std::numeric_limits<RealType>::epsilon()) *
                    std::max(1.0, sim_time));
    if (active_config_.max_telemetry_samples > 0 &&
        (force_telemetry_sample ||
         (sim_time - last_telemetry_sample_time_s_) >=
                 active_config_.telemetry_sample_interval_s - sample_tol)) {
        TrajectoryExecutionTelemetrySample sample;
        sample.time_s = sim_time;
        sample.max_joint_error_rad = step_max_joint_err;
        sample.ee_error_m = step_ee_err_m;
        sample.max_abs_effort = step_max_abs_effort;
        sample.any_effort_saturated = telemetry_window_any_saturated_;
        sample.unexpected_contact = telemetry_window_unexpected_contact_;
        sample.q_ref = q_ref;
        sample.q_meas = q_meas;
        sample.effort_meas = effort_meas;
        if (telemetry_samples_.size() >= active_config_.max_telemetry_samples) {
            telemetry_samples_.pop_front();
        }
        telemetry_samples_.push_back(std::move(sample));
        last_telemetry_sample_time_s_ = sim_time;
        telemetry_window_any_saturated_ = false;
        telemetry_window_unexpected_contact_ = false;
    }

    if (abort_contact) {
        TriggerSafetyAbort(
                simulation,
                TrajectoryExecutionAbortReason::UnexpectedContact,
                fmt::format("Safety abort: unexpected contact ({}, {:.2f} N > {:.2f} N) at t={:.3f} s.",
                            step_contact_pair.empty() ? "unknown" : step_contact_pair,
                            step_peak_contact_force,
                            active_config_.unexpected_contact_force_threshold_n,
                            sim_time),
                q_meas,
                sim_time);
        return;
    }
    if (abort_error) {
        TriggerSafetyAbort(
                simulation,
                TrajectoryExecutionAbortReason::JointTrackingErrorExceeded,
                fmt::format("Safety abort: joint '{}' tracking error {:.4f} rad exceeded limit {:.4f} rad at t={:.3f} s.",
                            joint_names_[step_worst_joint],
                            step_max_joint_err,
                            active_config_.max_joint_error_abort_rad,
                            sim_time),
                q_meas,
                sim_time);
        return;
    }
#endif
}

void TrajectoryExecutionSession::TriggerSafetyAbort(SimulationServer* simulation,
                                                    TrajectoryExecutionAbortReason reason,
                                                    std::string message,
                                                    const Eigen::VectorXd& hold_q,
                                                    double event_time_s) {
    state_ = TrajectoryExecutionState::Aborted;
    abort_reason_ = reason;
    stats_.abort_time_s = event_time_s;
    abort_hold_q_ = hold_q;
    last_error_ = message;
    status_message_ = std::move(message);

    DetachCompletedCallback(simulation);
    if (simulation != nullptr) {
        std::string hold_err;
        (void)SubmitSafeHoldCommands(simulation, abort_hold_q_, &hold_err);
        // Immediately halt remaining sync substeps in this frame and prevent next async submission.
        simulation->CancelCurrentFixedStep();
        simulation->SetPaused(true);
    }
    LOG_WARN("TrajectoryExecutionSession aborted: {}", status_message_);
}

void TrajectoryExecutionSession::TransitionToFaulted(SimulationServer* simulation,
                                                     TrajectoryExecutionAbortReason reason,
                                                     std::string message) {
    state_ = TrajectoryExecutionState::Faulted;
    abort_reason_ = reason;
    last_error_ = message;
    status_message_ = std::move(message);
    DetachCompletedCallback(simulation);
    if (simulation != nullptr) {
        simulation->CancelCurrentFixedStep();
        simulation->SetPaused(true);
    }
    LOG_ERROR("TrajectoryExecutionSession faulted: {}", status_message_);
}

void TrajectoryExecutionSession::SyncPostTickState() {
    if (state_ == TrajectoryExecutionState::Idle ||
        state_ == TrajectoryExecutionState::Aborted ||
        state_ == TrajectoryExecutionState::Faulted) {
        return;
    }
    if (state_ == TrajectoryExecutionState::Initializing) {
        (void)PollInitialization();
        return;
    }
    if (!SimulationServer::HasInstance()) {
        OnPlaySessionStopped();
        return;
    }
    (void)ValidateRuntimeIntegrity(SimulationServer::GetInstance());
}

void TrajectoryExecutionSession::OnPlaySessionStopped() {
    CancelPendingRestart(/*clear_status_to_cancelled=*/true);
    SimulationServer* simulation = SimulationServer::HasInstance()
                                           ? SimulationServer::GetInstance()
                                           : nullptr;
    DetachCompletedCallback(simulation);
    RestoreSavedFixedTimeStep(simulation);
    state_ = TrajectoryExecutionState::Idle;
    bound_fixed_time_step_ = 0.0;
    bound_session_epoch_ = 0;
    editor_ = nullptr;
}

bool TrajectoryExecutionSession::EvaluateReferenceAtTime(double t_rel,
                                                         Eigen::VectorXd* out_q,
                                                         Eigen::VectorXd* out_dq) const {
#if !defined(GOBOT_HAS_PLANNING)
    (void)t_rel;
    (void)out_q;
    (void)out_dq;
    return false;
#else
    if (out_q == nullptr || trajectory_.num_waypoints() < 2 || trajectory_.num_joints() <= 0) {
        return false;
    }
    const double t_query = t0_ + std::clamp(t_rel, 0.0, duration_);
    trajectory_.sample_single(t_query, *out_q, out_dq, nullptr, nullptr);
    if (!out_q->allFinite()) {
        return false;
    }
    if (out_dq != nullptr && !out_dq->allFinite()) {
        return false;
    }
    return true;
#endif
}

bool TrajectoryExecutionSession::ComputeFkEndEffectorPosition(const Eigen::VectorXd& q,
                                                              Vector3* out_pos) const {
#if !defined(GOBOT_HAS_PLANNING)
    (void)q;
    (void)out_pos;
    return false;
#else
    if (out_pos == nullptr || !planned_snapshot_ ||
        ee_link_id_ < 0 || ee_link_id_ >= planned_snapshot_->kin.num_bodies() ||
        q.size() != planned_snapshot_->kin.num_joints()) {
        return false;
    }
    const std::size_t B = static_cast<std::size_t>(planned_snapshot_->kin.num_bodies());
    if (fk_bpos_scratch_.size() != B) {
        fk_bpos_scratch_.resize(B);
        fk_brot_scratch_.resize(B);
    }
    planned_snapshot_->kin.fk_single(q.data(), fk_bpos_scratch_.data(), fk_brot_scratch_.data());
    *out_pos = fk_bpos_scratch_[static_cast<std::size_t>(ee_link_id_)].template cast<RealType>();
    return out_pos->allFinite();
#endif
}

bool TrajectoryExecutionSession::ExtractMeasuredEndEffectorPosition(const PhysicsRobotState& robot_state,
                                                                    const Eigen::VectorXd& q_meas,
                                                                    Vector3* out_pos) const {
    if (out_pos == nullptr) {
        return false;
    }
    if (!ee_link_name_.empty()) {
        for (const PhysicsLinkState& link : robot_state.links) {
            if (link.link_name == ee_link_name_) {
                const Vector3 pos = link.global_transform.translation();
                if (pos.allFinite()) {
                    *out_pos = pos;
                    return true;
                }
                break;
            }
        }
    }
    return ComputeFkEndEffectorPosition(q_meas, out_pos);
}

void TrajectoryExecutionSession::RecordActualEePoint(const Vector3& pt, bool force) {
    if (!pt.allFinite() || active_config_.max_ee_trail_points == 0) {
        return;
    }
    if (!force && !actual_ee_path_points_.empty()) {
        const double dist = static_cast<double>((pt - actual_ee_path_points_.back()).norm());
        if (dist < active_config_.ee_trail_min_step_m) {
            return;
        }
    }
    if (actual_ee_path_points_.size() >= active_config_.max_ee_trail_points) {
        actual_ee_path_points_.erase(actual_ee_path_points_.begin());
    }
    actual_ee_path_points_.push_back(pt);
}

TrajectoryExecutionDiagnostics TrajectoryExecutionSession::GetDiagnostics() const {
    TrajectoryExecutionDiagnostics diag;
    diag.state = state_;
    diag.abort_reason = abort_reason_;
    diag.robot_name = robot_name_;
    diag.ee_link_name = ee_link_name_;
    diag.status_message = status_message_;
    diag.last_error = last_error_;
    diag.is_asynchronous = is_asynchronous_;
    diag.restart_pending = pending_restart_;
    diag.bound_session_epoch = bound_session_epoch_;
    diag.stats = stats_;
    return diag;
}

std::vector<VisualMeshRenderItem> TrajectoryExecutionSession::BuildReferenceGhostOverlayMeshes(
        const MotionPlanningSession* planning_session,
        const Color& tint_color,
        const Color& emissive_color) const {
#if !defined(GOBOT_HAS_PLANNING)
    (void)planning_session;
    (void)tint_color;
    (void)emissive_color;
    return {};
#else
    if (!IsActive() || pending_restart_ || planning_session == nullptr || !planned_snapshot_ ||
        last_reference_q_.size() != planned_snapshot_->kin.num_joints()) {
        return {};
    }
    return planning_session->GetBridge().BuildGhostOverlayMeshes(
            *planned_snapshot_, last_reference_q_, tint_color, emissive_color);
#endif
}

} // namespace gobot
