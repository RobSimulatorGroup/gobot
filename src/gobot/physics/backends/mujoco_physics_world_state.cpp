/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/physics/backends/mujoco_physics_world.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <unordered_map>

#include "gobot/core/profile.hpp"
#include "gobot/physics/joint_controller.hpp"
#include "mujoco_physics_world_internal.hpp"

namespace gobot {
#ifdef GOBOT_HAS_MUJOCO
namespace {

using namespace mujoco_detail;

Quaternion ReadMuJoCoQuaternion(const mjtNum* source) {
    Quaternion quaternion(source[0], source[1], source[2], source[3]);
    if (quaternion.norm() <= CMP_EPSILON) {
        return Quaternion::Identity();
    }
    quaternion.normalize();
    return quaternion;
}

Vector3 WorldAngularVelocityToFreeJointQvel(const mjtNum* qpos, const Vector3& angular_velocity_world) {
    return ReadMuJoCoQuaternion(qpos).conjugate() * angular_velocity_world;
}

Vector3 FreeJointQvelToWorldAngularVelocity(const mjtNum* qpos, const Vector3& angular_velocity_body) {
    return ReadMuJoCoQuaternion(qpos) * angular_velocity_body;
}

} // namespace
#endif

bool MuJoCoPhysicsWorld::ResetJointState(const std::string& robot_name,
                                         const std::string& joint_name,
                                         RealType position,
                                         RealType velocity) {
    if (!PhysicsWorld::ResetJointState(robot_name, joint_name, position, velocity)) {
        return false;
    }

#ifdef GOBOT_HAS_MUJOCO
    mujoco_detail::MuJoCoBatch::Lease runtime_access(batch_runtime_.get(), 0);
    if (ModelForEnvironment(0) && DataForEnvironment(0)) {
        if (!environment_states_.empty()) {
            environment_states_[0] = scene_state_;
        }
        SyncStateToMuJoCo(0);
        SyncStateFromMuJoCo(0);
    }
#endif

    return true;
}

bool MuJoCoPhysicsWorld::ResetEnvironmentJointState(std::size_t environment_index,
                                                    const std::string& robot_name,
                                                    const std::string& joint_name,
                                                    RealType position,
                                                    RealType velocity) {
#ifdef GOBOT_HAS_MUJOCO
    if (!IsEnvironmentIndexValid(environment_index)) {
        SetLastError(fmt::format("Environment index {} is out of range.", environment_index));
        return false;
    }

    PhysicsSceneState& state = EnvironmentState(environment_index);
    if (!ResetJointStateIn(state, robot_name, joint_name, position, velocity)) {
        return false;
    }

#ifdef GOBOT_HAS_MUJOCO
    SyncStateToMuJoCo(environment_index);
    SyncStateFromMuJoCo(environment_index);
#endif
    last_error_.clear();
    return true;
#else
    GOB_UNUSED(environment_index);
    GOB_UNUSED(robot_name);
    GOB_UNUSED(joint_name);
    GOB_UNUSED(position);
    GOB_UNUSED(velocity);
    return false;
#endif
}

bool MuJoCoPhysicsWorld::ResetLinkState(const std::string& robot_name,
                                        const std::string& link_name,
                                        const Vector3& position,
                                        const Quaternion& orientation,
                                        const Vector3& linear_velocity,
                                        const Vector3& angular_velocity) {
    if (!PhysicsWorld::ResetLinkState(robot_name,
                                      link_name,
                                      position,
                                      orientation,
                                      linear_velocity,
                                      angular_velocity)) {
        return false;
    }

#ifdef GOBOT_HAS_MUJOCO
    mujoco_detail::MuJoCoBatch::Lease runtime_access(batch_runtime_.get(), 0);
    if (ModelForEnvironment(0) && DataForEnvironment(0)) {
        if (!environment_states_.empty()) {
            environment_states_[0] = scene_state_;
        }
        SyncStateToMuJoCo(0);
        SyncStateFromMuJoCo(0);
    }
#endif

    return true;
}

bool MuJoCoPhysicsWorld::ResetEnvironmentLinkState(std::size_t environment_index,
                                                   const std::string& robot_name,
                                                   const std::string& link_name,
                                                   const Vector3& position,
                                                   const Quaternion& orientation,
                                                   const Vector3& linear_velocity,
                                                   const Vector3& angular_velocity) {
#ifdef GOBOT_HAS_MUJOCO
    if (!IsEnvironmentIndexValid(environment_index)) {
        SetLastError(fmt::format("Environment index {} is out of range.", environment_index));
        return false;
    }

    PhysicsSceneState& state = EnvironmentState(environment_index);
    if (!ResetLinkStateIn(state,
                          robot_name,
                          link_name,
                          position,
                          orientation,
                          linear_velocity,
                          angular_velocity)) {
        return false;
    }

#ifdef GOBOT_HAS_MUJOCO
    SyncStateToMuJoCo(environment_index);
    SyncStateFromMuJoCo(environment_index);
#endif
    last_error_.clear();
    return true;
#else
    GOB_UNUSED(environment_index);
    GOB_UNUSED(robot_name);
    GOB_UNUSED(link_name);
    GOB_UNUSED(position);
    GOB_UNUSED(orientation);
    GOB_UNUSED(linear_velocity);
    GOB_UNUSED(angular_velocity);
    return false;
#endif
}

bool MuJoCoPhysicsWorld::WriteEnvironmentLinkVelocity(std::size_t environment_index,
                                                      const std::string& robot_name,
                                                      const std::string& link_name,
                                                      const Vector3& linear_velocity,
                                                      const Vector3& angular_velocity) {
#ifdef GOBOT_HAS_MUJOCO
    if (!IsEnvironmentIndexValid(environment_index)) {
        SetLastError(fmt::format("Environment index {} is out of range.", environment_index));
        return false;
    }

    std::size_t robot_index = scene_snapshot_.robots.size();
    for (std::size_t index = 0; index < scene_snapshot_.robots.size(); ++index) {
        const PhysicsRobotSnapshot& robot = scene_snapshot_.robots[index];
        if (robot.name != robot_name) {
            continue;
        }
        const bool has_link = std::any_of(
                robot.links.begin(),
                robot.links.end(),
                [&link_name](const PhysicsLinkSnapshot& link) { return link.name == link_name; });
        if (!has_link) {
            SetLastError(fmt::format("Cannot set velocity for missing link '{}::{}'.", robot_name, link_name));
            return false;
        }
        robot_index = index;
        break;
    }
    if (robot_index >= scene_snapshot_.robots.size()) {
        SetLastError(fmt::format("Cannot set velocity for missing robot '{}'.", robot_name));
        return false;
    }

    mujoco_detail::MuJoCoBatch::Lease runtime_access(batch_runtime_.get(), static_cast<int>(environment_index));
    auto* model = static_cast<mjModel*>(ModelForEnvironment(environment_index));
    auto* data = static_cast<mjData*>(DataForEnvironment(environment_index));
    if (model == nullptr || data == nullptr) {
        SetLastError("MuJoCo floating base velocity state is unavailable.");
        return false;
    }

    int qpos_address = -1;
    int dof_address = -1;
    for (const MuJoCoJointBinding& binding : joint_bindings_) {
        if (binding.robot_index != robot_index ||
            binding.joint_type != mjJNT_FREE ||
            binding.joint_index >= scene_snapshot_.robots[robot_index].joints.size()) {
            continue;
        }
        const PhysicsJointSnapshot& joint =
                scene_snapshot_.robots[robot_index].joints[binding.joint_index];
        if (joint.child_link == link_name) {
            qpos_address = binding.qpos_address;
            dof_address = binding.dof_address;
            break;
        }
    }
    const PhysicsRobotSnapshot& robot = scene_snapshot_.robots[robot_index];
    if (qpos_address < 0 && robot.standalone_rigid_body &&
        robot.links.size() == 1 && robot.links.front().name == link_name) {
        const std::string joint_name = GetRobotPrefix(robot_index) + "free_joint";
        const int joint_id = mj_name2id(model, mjOBJ_JOINT, joint_name.c_str());
        if (joint_id >= 0 && model->jnt_type[joint_id] == mjJNT_FREE) {
            qpos_address = model->jnt_qposadr[joint_id];
            dof_address = model->jnt_dofadr[joint_id];
        }
    }
    if (qpos_address < 0 || dof_address < 0) {
        SetLastError(fmt::format("Link '{}::{}' is not driven by a floating joint.",
                                 robot_name,
                                 link_name));
        return false;
    }

    if (qpos_address + 6 >= model->nq || dof_address + 5 >= model->nv) {
        SetLastError("MuJoCo floating base velocity state is unavailable.");
        return false;
    }

    const int dof = dof_address;
    data->qvel[dof + 0] = linear_velocity.x();
    data->qvel[dof + 1] = linear_velocity.y();
    data->qvel[dof + 2] = linear_velocity.z();
    const Vector3 angular_velocity_body = WorldAngularVelocityToFreeJointQvel(
            data->qpos + qpos_address + 3,
            angular_velocity);
    data->qvel[dof + 3] = angular_velocity_body.x();
    data->qvel[dof + 4] = angular_velocity_body.y();
    data->qvel[dof + 5] = angular_velocity_body.z();
    last_error_.clear();
    return true;
#else
    GOB_UNUSED(environment_index);
    GOB_UNUSED(robot_name);
    GOB_UNUSED(link_name);
    GOB_UNUSED(linear_velocity);
    GOB_UNUSED(angular_velocity);
    return false;
#endif
}

bool MuJoCoPhysicsWorld::ResetEnvironmentRobotStates(const std::vector<PhysicsEnvironmentRobotResetState>& reset_states) {
#ifdef GOBOT_HAS_MUJOCO
    for (const PhysicsEnvironmentRobotResetState& reset_state : reset_states) {
        if (!IsEnvironmentIndexValid(reset_state.environment_index)) {
            SetLastError(fmt::format("Environment index {} is out of range.", reset_state.environment_index));
            return false;
        }
        if (reset_state.joint_positions.size() != reset_state.joint_names.size() ||
            reset_state.joint_velocities.size() != reset_state.joint_names.size()) {
            SetLastError(fmt::format("Expected {} joint reset value(s) for robot '{}', got {} position(s) and {} velocity value(s).",
                                     reset_state.joint_names.size(),
                                     reset_state.robot_name,
                                     reset_state.joint_positions.size(),
                                     reset_state.joint_velocities.size()));
            return false;
        }
        if (!reset_state.joint_position_targets.empty() &&
            reset_state.joint_position_targets.size() != reset_state.joint_names.size()) {
            SetLastError(fmt::format("Expected {} joint target value(s) for robot '{}', got {}.",
                                     reset_state.joint_names.size(),
                                     reset_state.robot_name,
                                     reset_state.joint_position_targets.size()));
            return false;
        }
    }

    for (const PhysicsEnvironmentRobotResetState& reset_state : reset_states) {
        const std::size_t environment_index = reset_state.environment_index;
        mujoco_detail::MuJoCoBatch::Lease runtime_access(batch_runtime_.get(), static_cast<int>(environment_index));
        auto* model = static_cast<mjModel*>(ModelForEnvironment(environment_index));
        auto* data = static_cast<mjData*>(DataForEnvironment(environment_index));
        if (!model || !data) {
            SetLastError("MuJoCo environment data is unavailable.");
            return false;
        }
        RestoreBaselineActuatorGains(static_cast<const mjModel*>(model_), model);
        EnvironmentState(environment_index) = MakeSceneStateFromSnapshot();
        PhysicsSceneState& state = EnvironmentState(environment_index);
        for (MuJoCoJointBinding& binding : joint_bindings_) {
            if (environment_index < binding.controllers.size()) {
                binding.controllers[environment_index].Reset();
            }
        }
        mujoco_detail::MuJoCoBatch::Reset(model, data);
        if (!ResetLinkStateIn(state,
                              reset_state.robot_name,
                              reset_state.base_link_name,
                              reset_state.base_position,
                              reset_state.base_orientation,
                              reset_state.base_linear_velocity,
                              reset_state.base_angular_velocity)) {
            return false;
        }
        for (std::size_t joint_index = 0; joint_index < reset_state.joint_names.size(); ++joint_index) {
            if (!ResetJointStateIn(state,
                                   reset_state.robot_name,
                                   reset_state.joint_names[joint_index],
                                   reset_state.joint_positions[joint_index],
                                   reset_state.joint_velocities[joint_index])) {
                return false;
            }
            const RealType target = reset_state.joint_position_targets.empty()
                                            ? reset_state.joint_positions[joint_index]
                                            : reset_state.joint_position_targets[joint_index];
            if (!SetJointControlIn(state,
                                   reset_state.robot_name,
                                   reset_state.joint_names[joint_index],
                                   PhysicsJointControlMode::Position,
                                   target)) {
                return false;
            }
        }
        SyncStateToMuJoCo(environment_index);
        SyncStateFromMuJoCo(environment_index);
    }

    last_error_.clear();
    return true;
#else
    GOB_UNUSED(reset_states);
    return false;
#endif
}

bool MuJoCoPhysicsWorld::SetEnvironmentJointControl(std::size_t environment_index,
                                                    const std::string& robot_name,
                                                    const std::string& joint_name,
                                                    PhysicsJointControlMode control_mode,
                                                    RealType target) {
#ifdef GOBOT_HAS_MUJOCO
    if (!IsEnvironmentIndexValid(environment_index)) {
        SetLastError(fmt::format("Environment index {} is out of range.", environment_index));
        return false;
    }

    PhysicsSceneState& state = EnvironmentState(environment_index);
    if (!SetJointControlIn(state, robot_name, joint_name, control_mode, target)) {
        return false;
    }
    if (environment_index == 0 && !environment_states_.empty()) {
        environment_states_[0] = scene_state_;
    }

    last_error_.clear();
    return true;
#else
    GOB_UNUSED(environment_index);
    GOB_UNUSED(robot_name);
    GOB_UNUSED(joint_name);
    GOB_UNUSED(control_mode);
    GOB_UNUSED(target);
    return false;
#endif
}

bool MuJoCoPhysicsWorld::SetJointCommand(const std::string& robot_name,
                                         const std::string& joint_name,
                                         const JointControllerCommand& command) {
    return SetEnvironmentJointCommand(0, robot_name, joint_name, command);
}

bool MuJoCoPhysicsWorld::SetEnvironmentJointCommand(std::size_t environment_index,
                                                    const std::string& robot_name,
                                                    const std::string& joint_name,
                                                    const JointControllerCommand& command) {
#ifdef GOBOT_HAS_MUJOCO
    if (!IsEnvironmentIndexValid(environment_index)) {
        SetLastError(fmt::format("Environment index {} is out of range.", environment_index));
        return false;
    }
    std::string error;
    if (!ValidateJointControllerCommand(command, &error)) {
        SetLastError(std::move(error));
        return false;
    }
    PhysicsSceneState& state = EnvironmentState(environment_index);
    if (FindJointStateIn(state, robot_name, joint_name) == nullptr) {
        SetLastError(fmt::format("Cannot set command for missing joint '{}::{}'.", robot_name, joint_name));
        return false;
    }
    if (RequiresUnifiedTorqueControl(command) &&
        !ValidateUnifiedTorqueControlTopology(robot_name, joint_name, &error)) {
        SetLastError(std::move(error));
        return false;
    }
    if (!SetJointCommandIn(state, robot_name, joint_name, command)) {
        return false;
    }
    if (environment_index == 0 && !environment_states_.empty()) {
        environment_states_[0] = scene_state_;
    }
    last_error_.clear();
    return true;
#else
    GOB_UNUSED(environment_index);
    GOB_UNUSED(robot_name);
    GOB_UNUSED(joint_name);
    GOB_UNUSED(command);
    SetLastError(GetUnavailableReason());
    return false;
#endif
}

bool MuJoCoPhysicsWorld::SetJointGains(const std::string& robot_name,
                                       const std::string& joint_name,
                                       const JointControllerGains& gains) {
    return SetEnvironmentJointGains(0, robot_name, joint_name, gains);
}

bool MuJoCoPhysicsWorld::SetEnvironmentJointGains(std::size_t environment_index,
                                                  const std::string& robot_name,
                                                  const std::string& joint_name,
                                                  const JointControllerGains& gains) {
#ifdef GOBOT_HAS_MUJOCO
    if (!IsEnvironmentIndexValid(environment_index)) {
        SetLastError(fmt::format("Environment index {} is out of range.", environment_index));
        return false;
    }
    std::string error;
    if (!ValidateJointControllerGains(gains, &error)) {
        SetLastError(std::move(error));
        return false;
    }
    PhysicsSceneState& state = EnvironmentState(environment_index);
    if (FindJointStateIn(state, robot_name, joint_name) == nullptr) {
        SetLastError(fmt::format("Cannot set gains for missing joint '{}::{}'.", robot_name, joint_name));
        return false;
    }
    if (!ValidateUnifiedTorqueControlTopology(robot_name, joint_name, &error)) {
        SetLastError(std::move(error));
        return false;
    }
    if (!SetJointGainsIn(state, robot_name, joint_name, gains)) {
        return false;
    }
    if (environment_index == 0 && !environment_states_.empty()) {
        environment_states_[0] = scene_state_;
    }
    last_error_.clear();
    return true;
#else
    GOB_UNUSED(environment_index);
    GOB_UNUSED(robot_name);
    GOB_UNUSED(joint_name);
    GOB_UNUSED(gains);
    SetLastError(GetUnavailableReason());
    return false;
#endif
}

bool MuJoCoPhysicsWorld::ClearJointGains(const std::string& robot_name,
                                         const std::string& joint_name) {
    return ClearEnvironmentJointGains(0, robot_name, joint_name);
}

bool MuJoCoPhysicsWorld::ClearEnvironmentJointGains(std::size_t environment_index,
                                                    const std::string& robot_name,
                                                    const std::string& joint_name) {
#ifdef GOBOT_HAS_MUJOCO
    if (!IsEnvironmentIndexValid(environment_index)) {
        SetLastError(fmt::format("Environment index {} is out of range.", environment_index));
        return false;
    }
    PhysicsSceneState& state = EnvironmentState(environment_index);
    if (!ClearJointGainsIn(state, robot_name, joint_name)) {
        return false;
    }
    if (environment_index == 0 && !environment_states_.empty()) {
        environment_states_[0] = scene_state_;
    }
    last_error_.clear();
    return true;
#else
    GOB_UNUSED(environment_index);
    GOB_UNUSED(robot_name);
    GOB_UNUSED(joint_name);
    SetLastError(GetUnavailableReason());
    return false;
#endif
}

bool MuJoCoPhysicsWorld::SetEnvironmentJointControls(const std::string& robot_name,
                                                     const std::vector<std::string>& joint_names,
                                                     PhysicsJointControlMode control_mode,
                                                     const std::vector<RealType>& targets,
                                                     std::size_t environment_count) {
#ifdef GOBOT_HAS_MUJOCO
    if (environment_count != GetEnvironmentCount()) {
        SetLastError(fmt::format("Expected targets for {} MuJoCo environment(s), got {}.",
                                 GetEnvironmentCount(),
                                 environment_count));
        return false;
    }
    if (targets.size() != environment_count * joint_names.size()) {
        SetLastError(fmt::format("Expected {} batched joint target value(s), got {}.",
                                 environment_count * joint_names.size(),
                                 targets.size()));
        return false;
    }
    if (joint_names.empty()) {
        last_error_.clear();
        return true;
    }
    for (std::size_t environment_index = 0; environment_index < environment_count; ++environment_index) {
        if (!IsEnvironmentIndexValid(environment_index)) {
            SetLastError(fmt::format("Environment index {} is out of range.", environment_index));
            return false;
        }
        PhysicsSceneState& state = EnvironmentState(environment_index);
        const std::size_t row_offset = environment_index * joint_names.size();
        for (std::size_t joint_index = 0; joint_index < joint_names.size(); ++joint_index) {
            if (!SetJointControlIn(state,
                                   robot_name,
                                   joint_names[joint_index],
                                   control_mode,
                                   targets[row_offset + joint_index])) {
                return false;
            }
        }
    }

    last_error_.clear();
    return true;
#else
    GOB_UNUSED(robot_name);
    GOB_UNUSED(joint_names);
    GOB_UNUSED(control_mode);
    GOB_UNUSED(targets);
    GOB_UNUSED(environment_count);
    return false;
#endif
}

#ifdef GOBOT_HAS_MUJOCO
void MuJoCoPhysicsWorld::ApplyControlsToMuJoCo(std::size_t environment_index, RealType delta_time) {
    mujoco_detail::MuJoCoBatch::Lease runtime_access(batch_runtime_.get(), static_cast<int>(environment_index));
    auto* model = static_cast<mjModel*>(ModelForEnvironment(environment_index));
    auto* data = static_cast<mjData*>(DataForEnvironment(environment_index));
    const auto* baseline_model = static_cast<const mjModel*>(model_);
    if (!model || !data) {
        return;
    }

    PhysicsSceneState& state = EnvironmentState(environment_index);
    for (int velocity_index = 0; velocity_index < model->nv; ++velocity_index) {
        data->qfrc_applied[velocity_index] = 0.0;
    }

    // Compute zero-acceleration inverse-dynamics bias C(q, qdot)*qdot + g(q) on demand
    // without mutating qpos, qvel, or qacc.
    bool need_bias_forces = false;
    for (const MuJoCoJointBinding& binding : joint_bindings_) {
        if (binding.robot_index >= state.robots.size()) {
            continue;
        }
        const PhysicsRobotState& robot_state = state.robots[binding.robot_index];
        if (binding.joint_index >= robot_state.joints.size()) {
            continue;
        }
        const PhysicsJointState& joint_state = robot_state.joints[binding.joint_index];
        if (binding.joint_type == mjJNT_FREE || binding.joint_type == mjJNT_BALL ||
            binding.dof_address < 0 || binding.dof_address >= model->nv ||
            !binding.supports_unified_torque_control) {
            continue;
        }
        if (joint_state.control_mode != PhysicsJointControlMode::Passive &&
            joint_state.compensate_bias) {
            need_bias_forces = true;
            break;
        }
    }

    std::vector<mjtNum> bias_forces;
    if (need_bias_forces) {
        mj_kinematics(model, data);
        mj_comPos(model, data);
        mj_comVel(model, data);
        bias_forces.resize(static_cast<std::size_t>(model->nv), 0.0);
        mj_rne(model, data, 0, bias_forces.data());
    }

    for (MuJoCoJointBinding& binding : joint_bindings_) {
        if (binding.robot_index >= state.robots.size()) {
            continue;
        }

        PhysicsRobotState& robot_state = state.robots[binding.robot_index];
        if (binding.joint_index >= robot_state.joints.size()) {
            continue;
        }

        PhysicsJointState& joint_state = robot_state.joints[binding.joint_index];
        if (binding.joint_type == mjJNT_FREE || binding.joint_type == mjJNT_BALL) {
            continue;
        }

        if (binding.dof_address < 0 || binding.dof_address >= model->nv) {
            continue;
        }

        JointControllerState controller_state = MakeJointControllerState(joint_state);
        if (binding.qpos_address >= 0 && binding.qpos_address < model->nq) {
            controller_state.position = static_cast<RealType>(data->qpos[binding.qpos_address]);
        }
        controller_state.velocity = static_cast<RealType>(data->qvel[binding.dof_address]);

        if (binding.controllers.size() <= environment_index) {
            binding.controllers.resize(environment_index + 1, JointController(settings_.default_joint_gains));
        }
        JointController& controller = binding.controllers[environment_index];
        controller.SetGains(settings_.default_joint_gains);
        SetActuatorControl(model, data, binding.motor_actuator_id, 0.0);
        SetActuatorControl(model, data, binding.position_actuator_id, 0.0);
        SetActuatorControl(model, data, binding.velocity_actuator_id, 0.0);

        const PhysicsJointSnapshot* joint_snapshot = nullptr;
        JointControllerLimits limits;
        if (binding.robot_index < scene_snapshot_.robots.size() &&
            binding.joint_index < scene_snapshot_.robots[binding.robot_index].joints.size()) {
            joint_snapshot = &scene_snapshot_.robots[binding.robot_index].joints[binding.joint_index];
            limits = MakeJointControllerLimits(*joint_snapshot);
            controller.SetActuatorModel(joint_snapshot->actuator_model);
        }

        const auto publish_telemetry = [&joint_state, &controller]() {
            const JointControllerTelemetry& telemetry = controller.GetTelemetry();
            joint_state.commanded_target = telemetry.commanded_target;
            joint_state.applied_target = telemetry.applied_target;
            joint_state.tracking_error = telemetry.tracking_error;
            joint_state.applied_effort = telemetry.applied_effort;
            joint_state.command_delayed = telemetry.delayed;
            joint_state.command_deadband_applied = telemetry.deadband_applied;
            joint_state.command_rate_limited = telemetry.rate_limited;
            joint_state.effort_saturated = telemetry.effort_saturated;
        };

        const bool use_unified_torque_control =
                binding.supports_unified_torque_control &&
                RequiresUnifiedTorqueControl(joint_state);

        if (use_unified_torque_control) {
            for (int actuator_id : binding.all_actuator_ids) {
                if (actuator_id == binding.motor_actuator_id) {
                    RestoreActuatorFromBaseline(baseline_model, model, actuator_id);
                } else {
                    MuteActuator(model, data, actuator_id);
                }
            }

            JointControllerGains effective_gains = settings_.default_joint_gains;
            if (joint_state.joint_gains_override.has_value()) {
                effective_gains = *joint_state.joint_gains_override;
            } else {
                if (binding.position_stiffness > 0.0) {
                    effective_gains.position_stiffness = binding.position_stiffness;
                }
                if (joint_state.control_mode == PhysicsJointControlMode::Position) {
                    if (binding.position_damping > 0.0) {
                        effective_gains.velocity_damping = binding.position_damping;
                    } else if (binding.velocity_actuator_id >= 0 &&
                               settings_.default_joint_gains.velocity_damping > 0.0) {
                        effective_gains.velocity_damping =
                                binding.velocity_damping > 0.0
                                        ? binding.velocity_damping
                                        : settings_.default_joint_gains.velocity_damping;
                    } else if (binding.position_actuator_id >= 0 &&
                               binding.passive_damping > 0.0) {
                        effective_gains.velocity_damping = 0.0;
                    }
                } else if (joint_state.control_mode == PhysicsJointControlMode::Velocity &&
                           binding.velocity_damping > 0.0) {
                    effective_gains.velocity_damping = binding.velocity_damping;
                }
            }
            controller.SetGains(effective_gains);

            const auto tighten_limit = [&limits](RealType bound) {
                if (std::isfinite(bound) && bound > RealType{0.0}) {
                    limits.effort_limit = limits.effort_limit > RealType{0.0}
                                                  ? std::min(limits.effort_limit, bound)
                                                  : bound;
                }
            };
            if (joint_snapshot != nullptr &&
                joint_snapshot->force_upper_limit > joint_snapshot->force_lower_limit) {
                tighten_limit(joint_snapshot->force_upper_limit);
            }
            if (binding.motor_actuator_id >= 0 && binding.motor_actuator_id < model->nu) {
                if (model->actuator_forcelimited[binding.motor_actuator_id]) {
                    tighten_limit(static_cast<RealType>(
                            model->actuator_forcerange[2 * binding.motor_actuator_id + 1]));
                }
                if (model->actuator_ctrllimited[binding.motor_actuator_id]) {
                    tighten_limit(static_cast<RealType>(
                            model->actuator_ctrlrange[2 * binding.motor_actuator_id + 1]));
                }
            }

            const RealType bias_effort =
                    (joint_state.compensate_bias &&
                     binding.dof_address < static_cast<int>(bias_forces.size()))
                            ? static_cast<RealType>(bias_forces[binding.dof_address])
                            : RealType{0.0};
            const RealType effort = controller.ComputeEffort(
                    controller_state,
                    MakeJointControllerCommand(joint_state),
                    limits,
                    delta_time,
                    bias_effort);
            if (binding.motor_actuator_id >= 0) {
                SetMotorActuator(model, data, binding.motor_actuator_id, effort);
            } else {
                data->qfrc_applied[binding.dof_address] = effort;
            }
            publish_telemetry();
            continue;
        }

        if (baseline_model != nullptr && binding.supports_unified_torque_control) {
            for (int actuator_id : binding.all_actuator_ids) {
                RestoreActuatorFromBaseline(baseline_model, model, actuator_id);
            }
        }

        const bool has_native_actuator =
                binding.motor_actuator_id >= 0 ||
                binding.position_actuator_id >= 0 ||
                binding.velocity_actuator_id >= 0;

        if (has_native_actuator) {
            switch (joint_state.control_mode) {
                case PhysicsJointControlMode::Passive:
                    controller.ProcessCommand(
                            controller_state, MakeJointControllerCommand(joint_state), delta_time);
                    break;
                case PhysicsJointControlMode::Effort:
                    {
                    if (binding.supports_unified_torque_control) {
                        for (int actuator_id : binding.all_actuator_ids) {
                            if (actuator_id != binding.motor_actuator_id) {
                                MuteActuator(model, data, actuator_id);
                            }
                        }
                    }
                    const JointControllerCommand command = controller.ProcessCommand(
                            controller_state, MakeJointControllerCommand(joint_state), delta_time);
                    const RealType effort = controller.ApplyEffortEnvelope(
                            command.target_effort, controller_state, limits);
                    if (binding.motor_actuator_id >= 0) {
                        SetMotorActuator(model, data, binding.motor_actuator_id, effort);
                    } else {
                        data->qfrc_applied[binding.dof_address] = effort;
                    }
                    break;
                    }
                case PhysicsJointControlMode::Position:
                    if (binding.position_actuator_id >= 0) {
                        const JointControllerCommand command = controller.ProcessCommand(
                                controller_state, MakeJointControllerCommand(joint_state), delta_time);
                        const RealType strength_scale =
                                controller.GetStrengthScaleAtVelocity(controller_state.velocity);
                        const RealType stiffness = binding.position_stiffness > 0.0
                                                           ? binding.position_stiffness
                                                           : settings_.default_joint_gains.position_stiffness;
                        SetPositionActuator(model,
                                            data,
                                            binding.position_actuator_id,
                                            command.target_position,
                                            stiffness * strength_scale,
                                            binding.position_actuator_is_standard,
                                            binding.position_damping > 0.0
                                                    ? binding.position_damping * strength_scale
                                                    : -1.0);
                        if (binding.velocity_actuator_id >= 0 && settings_.default_joint_gains.velocity_damping > 0.0) {
                            const RealType damping = binding.velocity_damping > 0.0
                                                             ? binding.velocity_damping
                                                             : settings_.default_joint_gains.velocity_damping;
                            SetVelocityActuator(model,
                                                data,
                                                binding.velocity_actuator_id,
                                                command.target_velocity,
                                                damping * strength_scale,
                                                binding.velocity_actuator_is_standard);
                        } else if (binding.position_damping <= 0.0 &&
                                   binding.passive_damping <= 0.0 &&
                                   settings_.default_joint_gains.velocity_damping > 0.0) {
                            data->qfrc_applied[binding.dof_address] -=
                                    settings_.default_joint_gains.velocity_damping * controller_state.velocity;
                        }
                    } else {
                        if (binding.supports_unified_torque_control) {
                            for (int actuator_id : binding.all_actuator_ids) {
                                if (actuator_id != binding.motor_actuator_id) {
                                    MuteActuator(model, data, actuator_id);
                                }
                            }
                        }
                        const RealType effort = controller.ComputeEffort(controller_state,
                                                                         MakeJointControllerCommand(joint_state),
                                                                         limits,
                                                                         delta_time);
                        if (binding.motor_actuator_id >= 0) {
                            SetMotorActuator(model, data, binding.motor_actuator_id, effort);
                        } else {
                            data->qfrc_applied[binding.dof_address] = effort;
                        }
                    }
                    break;
                case PhysicsJointControlMode::Velocity:
                    if (binding.velocity_actuator_id >= 0) {
                        const JointControllerCommand command = controller.ProcessCommand(
                                controller_state, MakeJointControllerCommand(joint_state), delta_time);
                        const RealType damping = binding.velocity_damping > 0.0
                                                         ? binding.velocity_damping
                                                         : settings_.default_joint_gains.velocity_damping;
                        SetVelocityActuator(model,
                                            data,
                                            binding.velocity_actuator_id,
                                            command.target_velocity,
                                            damping * controller.GetStrengthScaleAtVelocity(
                                                              controller_state.velocity),
                                            binding.velocity_actuator_is_standard);
                    } else {
                        if (binding.supports_unified_torque_control) {
                            for (int actuator_id : binding.all_actuator_ids) {
                                if (actuator_id != binding.motor_actuator_id) {
                                    MuteActuator(model, data, actuator_id);
                                }
                            }
                        }
                        const RealType effort = controller.ComputeEffort(controller_state,
                                                                         MakeJointControllerCommand(joint_state),
                                                                         limits,
                                                                         delta_time);
                        if (binding.motor_actuator_id >= 0) {
                            SetMotorActuator(model, data, binding.motor_actuator_id, effort);
                        } else {
                            data->qfrc_applied[binding.dof_address] = effort;
                        }
                    }
                    break;
            }
            publish_telemetry();
            continue;
        }

        const RealType effort = controller.ComputeEffort(controller_state,
                                                         MakeJointControllerCommand(joint_state),
                                                         limits,
                                                         delta_time);
        data->qfrc_applied[binding.dof_address] = effort;
        publish_telemetry();
    }
}

void MuJoCoPhysicsWorld::ApplyExternalForcesToMuJoCo(std::size_t environment_index) {
    mujoco_detail::MuJoCoBatch::Lease runtime_access(batch_runtime_.get(), static_cast<int>(environment_index));
    auto* model = static_cast<mjModel*>(ModelForEnvironment(environment_index));
    auto* data = static_cast<mjData*>(DataForEnvironment(environment_index));
    if (model == nullptr || data == nullptr || model->nbody <= 0) {
        return;
    }

    const PhysicsSceneState& state = EnvironmentState(environment_index);
    mju_zero(data->xfrc_applied, 6 * model->nbody);
    if (external_forces_.empty()) {
        return;
    }

    // Refresh body poses, COMs, and spatial velocities so spring/wrench
    // computations between consecutive ticks observe post-integration state.
    mj_kinematics(model, data);
    mj_comPos(model, data);
    mj_comVel(model, data);

    for (const PhysicsExternalForce& external_force : external_forces_) {
        auto binding_iter = std::find_if(link_bindings_.begin(),
                                         link_bindings_.end(),
                                         [&](const MuJoCoLinkBinding& binding) {
                                             if (binding.robot_index >= state.robots.size()) {
                                                 return false;
                                             }
                                             const PhysicsRobotState& robot = state.robots[binding.robot_index];
                                             if (binding.link_index >= robot.links.size()) {
                                                 return false;
                                             }
                                             return robot.name == external_force.robot_name &&
                                                    robot.links[binding.link_index].link_name == external_force.link_name;
                                         });
        if (binding_iter == link_bindings_.end() ||
            binding_iter->body_id <= 0 ||
            binding_iter->body_id >= model->nbody) {
            continue;
        }

        const int body_id = binding_iter->body_id;
        const Vector3 body_position{static_cast<RealType>(data->xpos[3 * body_id + 0]),
                                    static_cast<RealType>(data->xpos[3 * body_id + 1]),
                                    static_cast<RealType>(data->xpos[3 * body_id + 2])};
        Matrix3 body_rotation;
        body_rotation << data->xmat[9 * body_id + 0],
                         data->xmat[9 * body_id + 1],
                         data->xmat[9 * body_id + 2],
                         data->xmat[9 * body_id + 3],
                         data->xmat[9 * body_id + 4],
                         data->xmat[9 * body_id + 5],
                         data->xmat[9 * body_id + 6],
                         data->xmat[9 * body_id + 7],
                         data->xmat[9 * body_id + 8];
        const Vector3 body_com{static_cast<RealType>(data->xipos[3 * body_id + 0]),
                               static_cast<RealType>(data->xipos[3 * body_id + 1]),
                               static_cast<RealType>(data->xipos[3 * body_id + 2])};
        const Vector3 world_point = external_force.use_spring
                ? body_position + body_rotation * external_force.local_point
                : external_force.point;

        Vector3 force = external_force.force;
        if (external_force.use_spring) {
            const Vector3 point_velocity =
                    ComputeMuJoCoWorldPointVelocity(model, data, body_id, world_point);
            const RealType mass = model->body_mass[body_id] > mjMINVAL
                    ? static_cast<RealType>(model->body_mass[body_id])
                    : 1.0;
            constexpr RealType stiffness = 100.0;
            constexpr RealType damping = 10.0;
            force = (external_force.target_point - world_point) * (stiffness * mass) -
                    point_velocity * (damping * mass);
            if (external_force.force.squaredNorm() > CMP_EPSILON2) {
                const Vector3 axis = external_force.force.normalized();
                force = axis * force.dot(axis);
            }
        }

        const Vector3 torque = (world_point - body_com).cross(force);
        data->xfrc_applied[6 * body_id + 0] += force.x();
        data->xfrc_applied[6 * body_id + 1] += force.y();
        data->xfrc_applied[6 * body_id + 2] += force.z();
        data->xfrc_applied[6 * body_id + 3] += torque.x();
        data->xfrc_applied[6 * body_id + 4] += torque.y();
        data->xfrc_applied[6 * body_id + 5] += torque.z();
    }
}

void MuJoCoPhysicsWorld::SyncStateFromMuJoCo(std::size_t environment_index) {
    GOBOT_PROFILE_ZONE("MuJoCoPhysicsWorld::SyncStateFromMuJoCo");
    mujoco_detail::MuJoCoBatch::Lease runtime_access(batch_runtime_.get(), static_cast<int>(environment_index));
    auto* model = static_cast<mjModel*>(ModelForEnvironment(environment_index));
    auto* data = static_cast<mjData*>(DataForEnvironment(environment_index));
    if (!model || !data) {
        return;
    }

    PhysicsSceneState& state = EnvironmentState(environment_index);
    for (const MuJoCoLinkBinding& binding : link_bindings_) {
        if (binding.robot_index >= state.robots.size()) {
            continue;
        }

        PhysicsRobotState& robot_state = state.robots[binding.robot_index];
        if (binding.link_index >= robot_state.links.size()) {
            continue;
        }

        if (binding.body_id < 0 || binding.body_id >= model->nbody) {
            continue;
        }

        PhysicsLinkState& link_state = robot_state.links[binding.link_index];
        Affine3 transform = Affine3::Identity();
        transform.translation() = Vector3(data->xpos[3 * binding.body_id + 0],
                                          data->xpos[3 * binding.body_id + 1],
                                          data->xpos[3 * binding.body_id + 2]);
        Matrix3 rotation;
        rotation << data->xmat[9 * binding.body_id + 0],
                    data->xmat[9 * binding.body_id + 1],
                    data->xmat[9 * binding.body_id + 2],
                    data->xmat[9 * binding.body_id + 3],
                    data->xmat[9 * binding.body_id + 4],
                    data->xmat[9 * binding.body_id + 5],
                    data->xmat[9 * binding.body_id + 6],
                    data->xmat[9 * binding.body_id + 7],
                    data->xmat[9 * binding.body_id + 8];
        transform.linear() = rotation;
        link_state.global_transform = transform;
        link_state.angular_velocity = Vector3(data->cvel[6 * binding.body_id + 0],
                                              data->cvel[6 * binding.body_id + 1],
                                              data->cvel[6 * binding.body_id + 2]);
        link_state.linear_velocity = ComputeMuJoCoWorldPointVelocity(
                model, data, binding.body_id, transform.translation());
    }

    for (const MuJoCoJointBinding& binding : joint_bindings_) {
        if (binding.robot_index >= state.robots.size()) {
            continue;
        }

        PhysicsRobotState& robot_state = state.robots[binding.robot_index];
        if (binding.joint_index >= robot_state.joints.size()) {
            continue;
        }

        PhysicsJointState& joint_state = robot_state.joints[binding.joint_index];
        if (binding.joint_type == mjJNT_FREE) {
            if (binding.qpos_address >= 0 && binding.qpos_address + 6 < model->nq) {
                joint_state.position = static_cast<RealType>(data->qpos[binding.qpos_address + 2]);
            }
            if (binding.dof_address >= 0 && binding.dof_address + 5 < model->nv) {
                joint_state.velocity = Vector3(data->qvel[binding.dof_address + 0],
                                               data->qvel[binding.dof_address + 1],
                                               data->qvel[binding.dof_address + 2]).norm();
            }
            if (binding.robot_index < scene_snapshot_.robots.size() &&
                binding.joint_index < scene_snapshot_.robots[binding.robot_index].joints.size()) {
                const PhysicsJointSnapshot& joint_snapshot =
                        scene_snapshot_.robots[binding.robot_index].joints[binding.joint_index];
                for (PhysicsLinkState& link_state : robot_state.links) {
                    if (link_state.link_name != joint_snapshot.child_link) {
                        continue;
                    }
                    if (binding.qpos_address >= 0 && binding.qpos_address + 6 < model->nq &&
                        binding.dof_address >= 0 && binding.dof_address + 5 < model->nv) {
                        link_state.linear_velocity = Vector3(data->qvel[binding.dof_address + 0],
                                                             data->qvel[binding.dof_address + 1],
                                                             data->qvel[binding.dof_address + 2]);
                        link_state.angular_velocity = FreeJointQvelToWorldAngularVelocity(
                                data->qpos + binding.qpos_address + 3,
                                Vector3(data->qvel[binding.dof_address + 3],
                                        data->qvel[binding.dof_address + 4],
                                        data->qvel[binding.dof_address + 5]));
                    }
                    break;
                }
            }
            continue;
        }
        if (binding.joint_type == mjJNT_BALL) {
            continue;
        }

        if (binding.qpos_address >= 0 && binding.qpos_address < model->nq) {
            joint_state.position = static_cast<RealType>(data->qpos[binding.qpos_address]);
        }
        if (binding.dof_address >= 0 && binding.dof_address < model->nv) {
            joint_state.velocity = static_cast<RealType>(data->qvel[binding.dof_address]);
            joint_state.effort = static_cast<RealType>(
                    data->qfrc_actuator[binding.dof_address] +
                    data->qfrc_applied[binding.dof_address]);
            joint_state.applied_effort = joint_state.effort;
        }
    }

    {
        GOBOT_PROFILE_ZONE("MuJoCoPhysicsWorld::SyncContactsFromMuJoCo");
        SyncContactsFromMuJoCo(environment_index);
    }
    {
        GOBOT_PROFILE_ZONE("MuJoCoPhysicsWorld::SyncSensorsFromMuJoCo");
        SyncSensorsFromMuJoCo(environment_index);
    }
    {
        GOBOT_PROFILE_ZONE("MuJoCoPhysicsWorld::UpdateSensorGlobalTransformsAndRaycasts");
        UpdateSensorGlobalTransformsAndRaycastSensors(state, static_cast<RealType>(data->time), environment_index);
    }
    if (environment_index == 0 && !environment_states_.empty()) {
        GOBOT_PROFILE_ZONE("MuJoCoPhysicsWorld::ExportRuntimeState");
        environment_states_[0] = scene_state_;
    }
}

void MuJoCoPhysicsWorld::SyncStateToMuJoCo(std::size_t environment_index) {
    GOBOT_PROFILE_ZONE("MuJoCoPhysicsWorld::SyncStateToMuJoCo");
    mujoco_detail::MuJoCoBatch::Lease runtime_access(batch_runtime_.get(), static_cast<int>(environment_index));
    auto* model = static_cast<mjModel*>(ModelForEnvironment(environment_index));
    auto* data = static_cast<mjData*>(DataForEnvironment(environment_index));
    if (!model || !data) {
        return;
    }

    const PhysicsSceneState& state = EnvironmentState(environment_index);
    for (const MuJoCoJointBinding& binding : joint_bindings_) {
        if (binding.robot_index >= state.robots.size()) {
            continue;
        }

        const PhysicsRobotState& robot_state = state.robots[binding.robot_index];
        if (binding.joint_index >= robot_state.joints.size()) {
            continue;
        }

        const PhysicsJointState& joint_state = robot_state.joints[binding.joint_index];
        if (binding.joint_type == mjJNT_FREE) {
            const PhysicsJointSnapshot* joint_snapshot = nullptr;
            const PhysicsLinkSnapshot* child_link_snapshot = nullptr;
            const PhysicsLinkState* child_link_state = nullptr;
            if (binding.robot_index < scene_snapshot_.robots.size() &&
                binding.joint_index < scene_snapshot_.robots[binding.robot_index].joints.size()) {
                joint_snapshot = &scene_snapshot_.robots[binding.robot_index].joints[binding.joint_index];
                child_link_snapshot = FindLinkSnapshot(scene_snapshot_.robots[binding.robot_index],
                                                       joint_snapshot->child_link);
                for (const PhysicsLinkState& link_state : robot_state.links) {
                    if (link_state.link_name == joint_snapshot->child_link) {
                        child_link_state = &link_state;
                        break;
                    }
                }
            }

            const Affine3 initial_transform = child_link_state != nullptr
                                                      ? child_link_state->global_transform
                                                      : (child_link_snapshot != nullptr
                                                                 ? child_link_snapshot->global_transform
                                                                 : (joint_snapshot != nullptr
                                                                            ? joint_snapshot->global_transform
                                                                            : Affine3::Identity()));
            const Quaternion orientation(initial_transform.linear());
            if (joint_snapshot != nullptr && binding.qpos_address >= 0 && binding.qpos_address + 6 < model->nq) {
                const Vector3 position = initial_transform.translation();
                data->qpos[binding.qpos_address + 0] = position.x();
                data->qpos[binding.qpos_address + 1] = position.y();
                data->qpos[binding.qpos_address + 2] = position.z();
                data->qpos[binding.qpos_address + 3] = orientation.w();
                data->qpos[binding.qpos_address + 4] = orientation.x();
                data->qpos[binding.qpos_address + 5] = orientation.y();
                data->qpos[binding.qpos_address + 6] = orientation.z();
            }
            if (child_link_state != nullptr && binding.dof_address >= 0 && binding.dof_address + 5 < model->nv) {
                data->qvel[binding.dof_address + 0] = child_link_state->linear_velocity.x();
                data->qvel[binding.dof_address + 1] = child_link_state->linear_velocity.y();
                data->qvel[binding.dof_address + 2] = child_link_state->linear_velocity.z();
                const Vector3 angular_velocity_body =
                        orientation.normalized().conjugate() * child_link_state->angular_velocity;
                data->qvel[binding.dof_address + 3] = angular_velocity_body.x();
                data->qvel[binding.dof_address + 4] = angular_velocity_body.y();
                data->qvel[binding.dof_address + 5] = angular_velocity_body.z();
            }
            continue;
        }
        if (binding.joint_type == mjJNT_BALL) {
            continue;
        }

        if (binding.qpos_address >= 0 && binding.qpos_address < model->nq) {
            data->qpos[binding.qpos_address] = joint_state.position;
        }
        if (binding.dof_address >= 0 && binding.dof_address < model->nv) {
            data->qvel[binding.dof_address] = joint_state.velocity;
        }
    }

    for (std::size_t robot_index = 0;
         robot_index < scene_snapshot_.robots.size() &&
         robot_index < state.robots.size();
         ++robot_index) {
        const PhysicsRobotSnapshot& robot_snapshot =
                scene_snapshot_.robots[robot_index];
        const PhysicsRobotState& robot_state = state.robots[robot_index];
        if (!robot_snapshot.standalone_rigid_body ||
            robot_snapshot.links.size() != 1 || robot_state.links.size() != 1) {
            continue;
        }
        const std::string joint_name = GetRobotPrefix(robot_index) + "free_joint";
        const int joint_id = mj_name2id(model, mjOBJ_JOINT, joint_name.c_str());
        if (joint_id < 0 || model->jnt_type[joint_id] != mjJNT_FREE) {
            continue;
        }
        const int qpos = model->jnt_qposadr[joint_id];
        const int dof = model->jnt_dofadr[joint_id];
        if (qpos < 0 || qpos + 6 >= model->nq ||
            dof < 0 || dof + 5 >= model->nv) {
            continue;
        }
        const PhysicsLinkState& link_state = robot_state.links.front();
        Quaternion orientation(link_state.global_transform.linear());
        orientation.normalize();
        const Vector3 position = link_state.global_transform.translation();
        data->qpos[qpos + 0] = position.x();
        data->qpos[qpos + 1] = position.y();
        data->qpos[qpos + 2] = position.z();
        data->qpos[qpos + 3] = orientation.w();
        data->qpos[qpos + 4] = orientation.x();
        data->qpos[qpos + 5] = orientation.y();
        data->qpos[qpos + 6] = orientation.z();
        data->qvel[dof + 0] = link_state.linear_velocity.x();
        data->qvel[dof + 1] = link_state.linear_velocity.y();
        data->qvel[dof + 2] = link_state.linear_velocity.z();
        const Vector3 angular_velocity_body =
                orientation.conjugate() * link_state.angular_velocity;
        data->qvel[dof + 3] = angular_velocity_body.x();
        data->qvel[dof + 4] = angular_velocity_body.y();
        data->qvel[dof + 5] = angular_velocity_body.z();
    }

    mujoco_detail::MuJoCoBatch::Forward(model, data);
    UpdateSensorGlobalTransformsAndRaycastSensors(EnvironmentState(environment_index),
                                                  static_cast<RealType>(data->time),
                                                  environment_index);
}

void MuJoCoPhysicsWorld::SyncContactsFromMuJoCo(std::size_t environment_index) {
    GOBOT_PROFILE_ZONE("MuJoCoPhysicsWorld::SyncContactsFromMuJoCo");
    mujoco_detail::MuJoCoBatch::Lease runtime_access(batch_runtime_.get(), static_cast<int>(environment_index));
    auto* model = static_cast<mjModel*>(ModelForEnvironment(environment_index));
    auto* data = static_cast<mjData*>(DataForEnvironment(environment_index));
    PhysicsSceneState& state = EnvironmentState(environment_index);
    state.contacts.clear();
    if (!model || !data) {
        return;
    }

    auto find_link_binding_for_body = [this](int body_id) -> const MuJoCoLinkBinding* {
        for (const MuJoCoLinkBinding& binding : link_bindings_) {
            if (binding.body_id == body_id) {
                return &binding;
            }
        }

        return nullptr;
    };
    auto find_shape_binding_for_geom = [this](int geom_id) -> const MuJoCoShapeBinding* {
        for (const MuJoCoShapeBinding& binding : shape_bindings_) {
            if (binding.geom_id == geom_id) {
                return &binding;
            }
        }
        return nullptr;
    };

    for (int contact_index = 0; contact_index < static_cast<int>(batch_runtime_->Contacts(static_cast<int>(environment_index)).size()); ++contact_index) {
        const mjContact& contact = batch_runtime_->Contacts(static_cast<int>(environment_index))[contact_index].value;
        const int geom_id_a = contact.geom[0];
        const int geom_id_b = contact.geom[1];
        if (geom_id_a < 0 || geom_id_a >= model->ngeom || geom_id_b < 0 || geom_id_b >= model->ngeom) {
            continue;
        }

        const int body_id_a = model->geom_bodyid[geom_id_a];
        const int body_id_b = model->geom_bodyid[geom_id_b];
        const MuJoCoLinkBinding* binding_a = find_link_binding_for_body(body_id_a);
        const MuJoCoLinkBinding* binding_b = find_link_binding_for_body(body_id_b);
        const MuJoCoShapeBinding* shape_binding_a = find_shape_binding_for_geom(geom_id_a);
        const MuJoCoShapeBinding* shape_binding_b = find_shape_binding_for_geom(geom_id_b);
        if (binding_a == nullptr && binding_b == nullptr) {
            continue;
        }

        mjtNum force6[6] = {};
        std::copy_n(batch_runtime_->Contacts(static_cast<int>(environment_index))[contact_index].force.data(), 6, force6);
        const Vector3 frame_x(contact.frame[0], contact.frame[1], contact.frame[2]);
        const Vector3 frame_y(contact.frame[3], contact.frame[4], contact.frame[5]);
        const Vector3 frame_z(contact.frame[6], contact.frame[7], contact.frame[8]);
        const Vector3 world_force = frame_x * static_cast<RealType>(force6[0]) +
                                    frame_y * static_cast<RealType>(force6[1]) +
                                    frame_z * static_cast<RealType>(force6[2]);
        const Vector3 world_torque = frame_x * static_cast<RealType>(force6[3]) +
                                     frame_y * static_cast<RealType>(force6[4]) +
                                     frame_z * static_cast<RealType>(force6[5]);

        auto add_contact = [&](const MuJoCoLinkBinding& link_binding,
                               const MuJoCoLinkBinding* other_binding,
                               const MuJoCoShapeBinding* shape_binding,
                               const MuJoCoShapeBinding* other_shape_binding,
                               RealType normal_sign) {
            if (link_binding.robot_index >= state.robots.size()) {
                return;
            }

            const PhysicsRobotState& robot_state = state.robots[link_binding.robot_index];
            if (link_binding.link_index >= robot_state.links.size()) {
                return;
            }

            PhysicsContactState contact_state;
            contact_state.robot_name = robot_state.name;
            contact_state.link_name = robot_state.links[link_binding.link_index].link_name;
            if (other_binding != nullptr &&
                other_binding->robot_index < state.robots.size() &&
                other_binding->link_index < state.robots[other_binding->robot_index].links.size()) {
                const PhysicsRobotState& other_robot_state = state.robots[other_binding->robot_index];
                contact_state.other_robot_name = other_robot_state.name;
                contact_state.other_link_name = other_robot_state.links[other_binding->link_index].link_name;
            }
            const auto assign_shape = [&](const MuJoCoShapeBinding* binding,
                                          std::string* name,
                                          std::string* path,
                                          std::uint64_t* stable_id) {
                if (binding == nullptr) {
                    return;
                }
                *name = binding->name;
                *path = binding->scene_path;
                *stable_id = binding->stable_id;
            };
            assign_shape(shape_binding,
                         &contact_state.shape_name,
                         &contact_state.shape_path,
                         &contact_state.shape_stable_id);
            assign_shape(other_shape_binding,
                         &contact_state.other_shape_name,
                         &contact_state.other_shape_path,
                         &contact_state.other_shape_stable_id);
            contact_state.position = Vector3(contact.pos[0], contact.pos[1], contact.pos[2]);
            contact_state.normal = -normal_sign * Vector3(contact.frame[0], contact.frame[1], contact.frame[2]);
            contact_state.force = -normal_sign * world_force;
            contact_state.torque = -normal_sign * world_torque;
            contact_state.normal_force = std::max<RealType>(0.0, contact_state.force.dot(contact_state.normal));
            contact_state.tangent_force = contact_state.force - contact_state.normal * contact_state.normal_force;
            contact_state.normal_impulse = contact_state.normal_force * settings_.fixed_time_step;
            contact_state.distance = contact.dist;
            state.contacts.emplace_back(std::move(contact_state));
        };

        if (binding_a != nullptr) {
            add_contact(*binding_a, binding_b, shape_binding_a, shape_binding_b, 1.0);
        }
        if (binding_b != nullptr) {
            add_contact(*binding_b, binding_a, shape_binding_b, shape_binding_a, -1.0);
        }
    }
}

void MuJoCoPhysicsWorld::SyncSensorsFromMuJoCo(std::size_t environment_index) {
    GOBOT_PROFILE_ZONE("MuJoCoPhysicsWorld::SyncSensorsFromMuJoCo");
    mujoco_detail::MuJoCoBatch::Lease runtime_access(batch_runtime_.get(), static_cast<int>(environment_index));
    auto* model = static_cast<mjModel*>(ModelForEnvironment(environment_index));
    auto* data = static_cast<mjData*>(DataForEnvironment(environment_index));
    PhysicsSceneState& state = EnvironmentState(environment_index);
    if (!model || !data) {
        return;
    }

    const RealType timestamp = static_cast<RealType>(data->time);
    for (const MuJoCoSensorBinding& binding : sensor_bindings_) {
        if (binding.robot_index >= state.robots.size()) {
            continue;
        }

        PhysicsRobotState& robot_state = state.robots[binding.robot_index];
        if (binding.sensor_index >= robot_state.sensors.size()) {
            continue;
        }

        PhysicsSensorState& sensor_state = robot_state.sensors[binding.sensor_index];
        if (!sensor_state.enabled) {
            continue;
        }
        if (binding.robot_index >= scene_snapshot_.robots.size() ||
            binding.sensor_index >= scene_snapshot_.robots[binding.robot_index].sensors.size()) {
            continue;
        }
        const PhysicsSensorSnapshot& sensor_snapshot =
                scene_snapshot_.robots[binding.robot_index].sensors[binding.sensor_index];
        if (!ShouldSampleSensor(sensor_state, sensor_snapshot, timestamp)) {
            continue;
        }

        for (const MuJoCoSensorComponentBinding& component : binding.components) {
            const int sensor_id = component.sensor_id;
            if (sensor_id < 0 || sensor_id >= model->nsensor) {
                continue;
            }

            const int address = model->sensor_adr[sensor_id];
            const int dimension = model->sensor_dim[sensor_id];
            if (address < 0 || dimension < 0 || address + dimension > model->nsensordata) {
                continue;
            }

            const std::size_t value_offset = component.value_offset;
            const std::size_t writable_count = sensor_state.values.size() > value_offset
                                                       ? sensor_state.values.size() - value_offset
                                                       : 0;
            const std::size_t count = std::min<std::size_t>(static_cast<std::size_t>(dimension), writable_count);
            for (std::size_t value_index = 0; value_index < count; ++value_index) {
                sensor_state.values[value_offset + value_index] =
                        static_cast<RealType>(data->sensordata[address + static_cast<int>(value_index)]);
            }
        }

        ApplySensorNoise(sensor_state, sensor_snapshot, timestamp, environment_index);
        sensor_state.timestamp = timestamp;
    }
}
#endif

} // namespace gobot
