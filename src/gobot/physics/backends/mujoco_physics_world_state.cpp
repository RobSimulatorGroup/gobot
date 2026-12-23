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
    ResetJointControllerState(0, robot_name, joint_name);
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

    mujoco_detail::MuJoCoBatch::Lease runtime_access(
            batch_runtime_.get(), static_cast<int>(environment_index));
    ResetJointControllerState(environment_index, robot_name, joint_name);
    SyncStateToMuJoCo(environment_index);
    SyncStateFromMuJoCo(environment_index);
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
        RestoreBaselineDynamicEqualities(environment_index);
        EnvironmentState(environment_index) = MakeSceneStateFromSnapshot();
        InitializeDynamicAttachmentStatesForEnvironment(environment_index);
        AdvanceDynamicAttachmentGenerationBarrier(environment_index);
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

    // Phase 1: Consume each controllable joint's command delay/filter queue exactly ONCE
    // and determine control-path routing and bias-compensation demand from the effective
    // command that actually takes effect on this physics step.
    struct PreparedJointControl {
        std::size_t binding_index{0};
        PhysicsJointState* joint_state{nullptr};
        const PhysicsJointSnapshot* joint_snapshot{nullptr};
        JointController* controller{nullptr};
        JointControllerState controller_state;
        JointControllerCommand effective_command;
        JointControllerLimits limits;
        bool use_unified_torque_control{false};
    };
    std::vector<PreparedJointControl> prepared_joints;
    prepared_joints.reserve(joint_bindings_.size());

    bool need_bias_forces = false;
    for (std::size_t binding_index = 0; binding_index < joint_bindings_.size(); ++binding_index) {
        MuJoCoJointBinding& binding = joint_bindings_[binding_index];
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
        const PhysicsJointSnapshot* joint_snapshot = nullptr;
        JointControllerLimits limits;
        if (binding.robot_index < scene_snapshot_.robots.size() &&
            binding.joint_index < scene_snapshot_.robots[binding.robot_index].joints.size()) {
            joint_snapshot = &scene_snapshot_.robots[binding.robot_index].joints[binding.joint_index];
            limits = MakeJointControllerLimits(*joint_snapshot);
            controller.SetActuatorModel(joint_snapshot->actuator_model);
        }

        const JointControllerCommand effective_command = controller.ProcessCommand(
                controller_state, MakeJointControllerCommand(joint_state), delta_time);

        const bool use_unified_torque_control =
                binding.supports_unified_torque_control &&
                effective_command.mode != PhysicsJointControlMode::Passive &&
                (joint_state.joint_gains_override.has_value() ||
                 RequiresUnifiedTorqueControl(effective_command));

        if (use_unified_torque_control && effective_command.compensate_bias) {
            need_bias_forces = true;
        }

        prepared_joints.push_back({
                binding_index,
                &joint_state,
                joint_snapshot,
                &controller,
                controller_state,
                effective_command,
                limits,
                use_unified_torque_control,
        });
    }

    // Phase 1.5: Compute zero-acceleration inverse-dynamics bias C(q, qdot)*qdot + g(q)
    // on demand without mutating qpos, qvel, or qacc.
    std::vector<mjtNum> bias_forces;
    if (need_bias_forces) {
        mj_kinematics(model, data);
        mj_comPos(model, data);
        mj_comVel(model, data);
        bias_forces.resize(static_cast<std::size_t>(model->nv), 0.0);
        mj_rne(model, data, 0, bias_forces.data());
    }

    // Phase 2: Dispatch unified torque control or legacy actuator control strictly
    // from each joint's effective command.
    for (PreparedJointControl& prepared : prepared_joints) {
        const MuJoCoJointBinding& binding = joint_bindings_[prepared.binding_index];
        PhysicsJointState& joint_state = *prepared.joint_state;
        const PhysicsJointSnapshot* joint_snapshot = prepared.joint_snapshot;
        JointController& controller = *prepared.controller;
        const JointControllerState& controller_state = prepared.controller_state;
        const JointControllerCommand& effective_command = prepared.effective_command;
        JointControllerLimits limits = prepared.limits;

        controller.SetGains(settings_.default_joint_gains);
        SetActuatorControl(model, data, binding.motor_actuator_id, 0.0);
        SetActuatorControl(model, data, binding.position_actuator_id, 0.0);
        SetActuatorControl(model, data, binding.velocity_actuator_id, 0.0);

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

        if (prepared.use_unified_torque_control) {
            for (int actuator_id : binding.all_actuator_ids) {
                if (actuator_id == binding.motor_actuator_id) {
                    RestoreActuatorFromBaseline(baseline_model, model, actuator_id);
                } else {
                    MuteActuator(model, data, actuator_id);
                }
            }

            controller.SetGains(ResolveEffectiveJointGains(
                    binding, joint_state, effective_command.mode));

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
                    (effective_command.compensate_bias &&
                     binding.dof_address < static_cast<int>(bias_forces.size()))
                            ? static_cast<RealType>(bias_forces[binding.dof_address])
                            : RealType{0.0};
            const RealType effort = controller.ComputeEffortFromProcessedCommand(
                    controller_state,
                    effective_command,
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
            switch (effective_command.mode) {
                case PhysicsJointControlMode::Passive:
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
                    const RealType effort = controller.ApplyEffortEnvelope(
                            effective_command.target_effort, controller_state, limits);
                    if (binding.motor_actuator_id >= 0) {
                        SetMotorActuator(model, data, binding.motor_actuator_id, effort);
                    } else {
                        data->qfrc_applied[binding.dof_address] = effort;
                    }
                    break;
                    }
                case PhysicsJointControlMode::Position:
                    if (binding.position_actuator_id >= 0) {
                        const RealType strength_scale =
                                controller.GetStrengthScaleAtVelocity(controller_state.velocity);
                        const RealType stiffness = binding.position_stiffness > 0.0
                                                           ? binding.position_stiffness
                                                           : settings_.default_joint_gains.position_stiffness;
                        SetPositionActuator(model,
                                            data,
                                            binding.position_actuator_id,
                                            effective_command.target_position,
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
                                                effective_command.target_velocity,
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
                        const RealType effort = controller.ComputeEffortFromProcessedCommand(
                                controller_state, effective_command, limits, delta_time);
                        if (binding.motor_actuator_id >= 0) {
                            SetMotorActuator(model, data, binding.motor_actuator_id, effort);
                        } else {
                            data->qfrc_applied[binding.dof_address] = effort;
                        }
                    }
                    break;
                case PhysicsJointControlMode::Velocity:
                    if (binding.velocity_actuator_id >= 0) {
                        const RealType damping = binding.velocity_damping > 0.0
                                                         ? binding.velocity_damping
                                                         : settings_.default_joint_gains.velocity_damping;
                        SetVelocityActuator(model,
                                            data,
                                            binding.velocity_actuator_id,
                                            effective_command.target_velocity,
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
                        const RealType effort = controller.ComputeEffortFromProcessedCommand(
                                controller_state, effective_command, limits, delta_time);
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

        const RealType effort = controller.ComputeEffortFromProcessedCommand(
                controller_state, effective_command, limits, delta_time);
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
        GOBOT_PROFILE_ZONE("MuJoCoPhysicsWorld::SyncDynamicAttachmentsFromMuJoCo");
        SyncDynamicAttachmentsFromMuJoCo(environment_index);
    }
    {
        GOBOT_PROFILE_ZONE("MuJoCoPhysicsWorld::SyncSensorsFromMuJoCo");
        SyncSensorsFromMuJoCo(environment_index);
    }
    {
        GOBOT_PROFILE_ZONE("MuJoCoPhysicsWorld::UpdateSensorGlobalTransformsAndRaycasts");
        UpdateSensorGlobalTransformsAndRaycastSensors(state, static_cast<RealType>(data->time), environment_index);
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

DynamicAttachmentPoolCapacity MuJoCoPhysicsWorld::GetDynamicAttachmentPoolCapacity() const {
    return dynamic_attachment_capacity_;
}

bool MuJoCoPhysicsWorld::ResolveDynamicAttachmentBodyId(const DynamicAttachmentBodyRef& ref,
                                                        int* out_body_id,
                                                        std::string* out_error) const {
    if (ref.IsWorld()) {
        *out_body_id = 0;
        return true;
    }
    std::string key;
    key.reserve(ref.robot_name.size() + 1 + ref.link_name.size());
    key.append(ref.robot_name);
    key.push_back('\0');
    key.append(ref.link_name);
    const auto it = link_body_id_lookup_.find(key);
    if (it == link_body_id_lookup_.end()) {
        if (out_error != nullptr) {
            *out_error = fmt::format(
                    "Dynamic attachment target link '{}::{}' was not found in compiled MuJoCo model.",
                    ref.robot_name,
                    ref.link_name);
        }
        return false;
    }
    *out_body_id = it->second;
    return true;
}

bool MuJoCoPhysicsWorld::ValidateDynamicAttachmentSpec(
        const DynamicAttachmentSpec& spec,
        std::size_t environment_index,
        std::optional<std::uint32_t> ignore_slot_for_duplicate_id,
        int* out_body_a_id,
        int* out_body_b_id,
        std::string* out_error) const {
    if (!available_ || model_ == nullptr || !batch_runtime_) {
        if (out_error != nullptr) *out_error = "MuJoCo world has not been built.";
        return false;
    }
    if (!IsEnvironmentIndexValid(environment_index) ||
        environment_index >= env_dynamic_attachments_.size()) {
        if (out_error != nullptr) {
            *out_error = fmt::format("Environment index {} is out of range.", environment_index);
        }
        return false;
    }
    if (spec.type != DynamicAttachmentType::Weld && spec.type != DynamicAttachmentType::Connect) {
        if (out_error != nullptr) *out_error = "Unsupported dynamic attachment type.";
        return false;
    }
    if (!ValidateDynamicAttachmentCompliance(spec.compliance, spec.type, out_error)) {
        return false;
    }
    if (!spec.anchor_a_local.allFinite() || !spec.anchor_b_local.allFinite()) {
        if (out_error != nullptr) *out_error = "Dynamic attachment local anchors must be finite.";
        return false;
    }
    if (!spec.capture_current_relative_pose && spec.type == DynamicAttachmentType::Weld) {
        if (!spec.rel_quat_a_to_b.coeffs().allFinite() ||
            spec.rel_quat_a_to_b.norm() <= 1.0e-12) {
            if (out_error != nullptr) {
                *out_error = "Dynamic attachment relative quaternion must be finite and non-zero.";
            }
            return false;
        }
    }
    int body_a_id = -1;
    int body_b_id = -1;
    if (!ResolveDynamicAttachmentBodyId(spec.body_a, &body_a_id, out_error) ||
        !ResolveDynamicAttachmentBodyId(spec.body_b, &body_b_id, out_error)) {
        return false;
    }
    if (body_a_id == body_b_id) {
        if (out_error != nullptr) {
            *out_error = "Dynamic attachment cannot bind a body to itself or world to world.";
        }
        return false;
    }
    if (!spec.attachment_id.empty()) {
        const auto& slots = env_dynamic_attachments_[environment_index];
        for (std::size_t s = 0; s < slots.size(); ++s) {
            if (ignore_slot_for_duplicate_id.has_value() &&
                s == static_cast<std::size_t>(*ignore_slot_for_duplicate_id)) {
                continue;
            }
            if (slots[s].active && slots[s].attachment_id == spec.attachment_id) {
                if (out_error != nullptr) {
                    *out_error = fmt::format(
                            "Duplicate active dynamic attachment_id '{}' in environment {}.",
                            spec.attachment_id,
                            environment_index);
                }
                return false;
            }
        }
    }
    *out_body_a_id = body_a_id;
    *out_body_b_id = body_b_id;
    return true;
}

bool MuJoCoPhysicsWorld::WriteDynamicAttachmentSlot(
        std::size_t environment_index,
        std::uint32_t slot,
        DynamicAttachmentHandle handle,
        const DynamicAttachmentSpec& spec,
        int body_a_id,
        int body_b_id,
        std::string* out_error) {
    mujoco_detail::MuJoCoBatch::Lease runtime_access(
            batch_runtime_.get(), static_cast<int>(environment_index));
    auto* model = static_cast<mjModel*>(ModelForEnvironment(environment_index));
    auto* data = static_cast<mjData*>(DataForEnvironment(environment_index));
    if (model == nullptr || data == nullptr) {
        if (out_error != nullptr) *out_error = "MuJoCo environment model or data is unavailable.";
        return false;
    }
    const int eq_id = dynamic_attachment_eq_ids_[slot];
    if (eq_id < 0 || eq_id >= model->neq) {
        if (out_error != nullptr) *out_error = "Compiled dynamic equality slot index is out of range.";
        return false;
    }
    const auto read_body_pos = [&](int body_id) {
        return Vector3d(static_cast<double>(data->xpos[3 * body_id + 0]),
                        static_cast<double>(data->xpos[3 * body_id + 1]),
                        static_cast<double>(data->xpos[3 * body_id + 2]));
    };
    const auto read_body_rot = [&](int body_id) {
        Eigen::Matrix3d rot;
        const mjtNum* xm = data->xmat + 9 * body_id;
        rot << static_cast<double>(xm[0]), static_cast<double>(xm[1]), static_cast<double>(xm[2]),
               static_cast<double>(xm[3]), static_cast<double>(xm[4]), static_cast<double>(xm[5]),
               static_cast<double>(xm[6]), static_cast<double>(xm[7]), static_cast<double>(xm[8]);
        return rot;
    };
    const auto read_body_quat = [&](int body_id) {
        const mjtNum* xq = data->xquat + 4 * body_id;
        return Quaterniond(static_cast<double>(xq[0]),
                           static_cast<double>(xq[1]),
                           static_cast<double>(xq[2]),
                           static_cast<double>(xq[3]));
    };

    const Vector3d pos_a = read_body_pos(body_a_id);
    const Vector3d pos_b = read_body_pos(body_b_id);
    const Eigen::Matrix3d rot_a = read_body_rot(body_a_id);
    const Eigen::Matrix3d rot_b = read_body_rot(body_b_id);
    const Quaterniond q_a = read_body_quat(body_a_id);
    const Quaterniond q_b = read_body_quat(body_b_id);
    if (!pos_a.allFinite() || !pos_b.allFinite() || !rot_a.allFinite() || !rot_b.allFinite() ||
        !q_a.coeffs().allFinite() || !q_b.coeffs().allFinite() ||
        q_a.norm() <= 1.0e-12 || q_b.norm() <= 1.0e-12) {
        if (out_error != nullptr) {
            *out_error = "Cannot create dynamic attachment on bodies with non-finite or degenerate world pose.";
        }
        return false;
    }

    const Vector3d anchor_a_local = spec.anchor_a_local;
    Vector3d anchor_b_local = spec.anchor_b_local;
    Quaterniond q_rel = spec.rel_quat_a_to_b;
    if (spec.capture_current_relative_pose) {
        const Vector3d p_a_world = pos_a + rot_a * anchor_a_local;
        anchor_b_local = rot_b.transpose() * (p_a_world - pos_b);
        if (spec.type == DynamicAttachmentType::Weld) {
            q_rel = q_a.normalized().conjugate() * q_b.normalized();
            q_rel.normalize();
        }
    } else if (spec.type == DynamicAttachmentType::Weld) {
        q_rel.normalize();
    }
    if (!anchor_b_local.allFinite() ||
        (spec.type == DynamicAttachmentType::Weld && !q_rel.coeffs().allFinite())) {
        if (out_error != nullptr) {
            *out_error = "Computed dynamic attachment relative pose is non-finite.";
        }
        return false;
    }

    // Mutate strictly this environment's expanded parameter row; template model_ is never touched.
    model->eq_obj1id[eq_id] = body_a_id;
    model->eq_obj2id[eq_id] = body_b_id;
    mjtNum* eq_data = model->eq_data + mjNEQDATA * eq_id;
    if (spec.type == DynamicAttachmentType::Weld) {
        // MuJoCo mjEQ_WELD layout: data[0..2]=anchor_b_local, data[3..5]=anchor_a_local,
        // data[6..9]=relpose(w,x,y,z), data[10]=torquescale.
        // In MuJoCo 3.17+ (mjNEQDATA == 12), data[11] == 0.0 marks relpose as explicit so
        // mj_setConst() / mjb_setConst() (checkpoint restore, worker resize, domain rand)
        // never overwrites runtime-bound eq_data[3..9] back to qpos0.
        eq_data[0] = anchor_b_local.x();
        eq_data[1] = anchor_b_local.y();
        eq_data[2] = anchor_b_local.z();
        eq_data[3] = anchor_a_local.x();
        eq_data[4] = anchor_a_local.y();
        eq_data[5] = anchor_a_local.z();
        eq_data[6] = q_rel.w();
        eq_data[7] = q_rel.x();
        eq_data[8] = q_rel.y();
        eq_data[9] = q_rel.z();
        eq_data[10] = spec.compliance.torquescale;
        if constexpr (mjNEQDATA > 11) {
            eq_data[11] = 0.0;
        }
    } else {
        // MuJoCo mjEQ_CONNECT layout: data[0..2]=anchor_a_local, data[3..5]=anchor_b_local.
        // Preserve higher eq_data entries untouched!
        eq_data[0] = anchor_a_local.x();
        eq_data[1] = anchor_a_local.y();
        eq_data[2] = anchor_a_local.z();
        eq_data[3] = anchor_b_local.x();
        eq_data[4] = anchor_b_local.y();
        eq_data[5] = anchor_b_local.z();
    }
    model->eq_solref[mjNREF * eq_id + 0] = spec.compliance.solref[0];
    model->eq_solref[mjNREF * eq_id + 1] = spec.compliance.solref[1];
    for (int k = 0; k < mjNIMP; ++k) {
        model->eq_solimp[mjNIMP * eq_id + k] = spec.compliance.solimp[static_cast<std::size_t>(k)];
    }
    data->eq_active[eq_id] = 1;
    batch_runtime_->ClearDynamicEqualityWrench(static_cast<int>(environment_index), slot);

    MuJoCoDynamicAttachmentSlot& runtime_slot = env_dynamic_attachments_[environment_index][slot];
    runtime_slot.active = true;
    runtime_slot.pending_first_step = true;
    runtime_slot.type = spec.type;
    runtime_slot.handle = handle;
    runtime_slot.body_a_id = body_a_id;
    runtime_slot.body_b_id = body_b_id;
    runtime_slot.attachment_id = spec.attachment_id;
    runtime_slot.body_a = spec.body_a;
    runtime_slot.body_b = spec.body_b;
    runtime_slot.attached_at_time_s = static_cast<double>(data->time);
    runtime_slot.compliance = spec.compliance;
    if (environment_index < env_dynamic_attachment_generation_watermarks_.size() &&
        slot < env_dynamic_attachment_generation_watermarks_[environment_index].size() &&
        handle.generation > env_dynamic_attachment_generation_watermarks_[environment_index][slot]) {
        env_dynamic_attachment_generation_watermarks_[environment_index][slot] = handle.generation;
    }

    PhysicsSceneState& state = EnvironmentState(environment_index);
    if (slot < state.dynamic_attachments.size()) {
        DynamicAttachmentState& pub = state.dynamic_attachments[slot];
        pub.handle = handle;
        pub.attachment_id = spec.attachment_id;
        pub.type = spec.type;
        pub.active = true;
        pub.body_a = spec.body_a;
        pub.body_b = spec.body_b;
        pub.attached_at_time_s = runtime_slot.attached_at_time_s;
        pub.measured_time_s = runtime_slot.attached_at_time_s;
        pub.wrench_validity = AttachmentWrenchValidity::PendingFirstStep;
        pub.invalid_reason = AttachmentWrenchInvalidReason::None;
        pub.anchor_a_world = pos_a + rot_a * anchor_a_local;
        pub.anchor_b_world = pos_b + rot_b * anchor_b_local;
        pub.force_world.setZero();
        pub.torque_world.setZero();
        pub.compliance = spec.compliance;
    }
    return true;
}

void MuJoCoPhysicsWorld::ResetDynamicAttachmentSlotInMuJoCo(std::size_t environment_index,
                                                            std::uint32_t slot) {
    if (!batch_runtime_ || model_ == nullptr || slot >= dynamic_attachment_eq_ids_.size()) {
        return;
    }
    const auto* baseline = static_cast<const mjModel*>(model_);
    const int eq_id = dynamic_attachment_eq_ids_[slot];
    if (eq_id < 0 || eq_id >= baseline->neq) {
        return;
    }
    mujoco_detail::MuJoCoBatch::Lease runtime_access(
            batch_runtime_.get(), static_cast<int>(environment_index));
    auto* env_model = static_cast<mjModel*>(ModelForEnvironment(environment_index));
    auto* env_data = static_cast<mjData*>(DataForEnvironment(environment_index));
    if (env_model == nullptr || env_data == nullptr) {
        return;
    }
    env_data->eq_active[eq_id] = 0;
    env_model->eq_obj1id[eq_id] = baseline->eq_obj1id[eq_id];
    env_model->eq_obj2id[eq_id] = baseline->eq_obj2id[eq_id];
    std::copy_n(baseline->eq_data + mjNEQDATA * eq_id,
                mjNEQDATA,
                env_model->eq_data + mjNEQDATA * eq_id);
    std::copy_n(baseline->eq_solref + mjNREF * eq_id,
                mjNREF,
                env_model->eq_solref + mjNREF * eq_id);
    std::copy_n(baseline->eq_solimp + mjNIMP * eq_id,
                mjNIMP,
                env_model->eq_solimp + mjNIMP * eq_id);
    batch_runtime_->ClearDynamicEqualityWrench(static_cast<int>(environment_index), slot);
}

void MuJoCoPhysicsWorld::RestoreBaselineDynamicEqualities(std::size_t environment_index) {
    if (dynamic_attachment_eq_ids_.empty()) {
        return;
    }
    for (std::uint32_t slot = 0;
         slot < static_cast<std::uint32_t>(dynamic_attachment_eq_ids_.size());
         ++slot) {
        ResetDynamicAttachmentSlotInMuJoCo(environment_index, slot);
    }
}

void MuJoCoPhysicsWorld::InitializeDynamicAttachmentStatesForEnvironment(std::size_t environment_index) {
    const std::size_t slot_count = dynamic_attachment_eq_ids_.size();
    if (environment_index < env_dynamic_attachments_.size()) {
        auto& slots = env_dynamic_attachments_[environment_index];
        slots.resize(slot_count);
        for (std::size_t s = 0; s < slot_count; ++s) {
            slots[s] = {};
            slots[s].type = s < dynamic_attachment_capacity_.weld_slots
                                    ? DynamicAttachmentType::Weld
                                    : DynamicAttachmentType::Connect;
        }
    }
    PhysicsSceneState& state = EnvironmentState(environment_index);
    state.dynamic_attachments.resize(slot_count);
    for (std::size_t s = 0; s < slot_count; ++s) {
        state.dynamic_attachments[s] = {};
        state.dynamic_attachments[s].type = s < dynamic_attachment_capacity_.weld_slots
                                                    ? DynamicAttachmentType::Weld
                                                    : DynamicAttachmentType::Connect;
    }
}

std::uint64_t MuJoCoPhysicsWorld::AllocateNextDynamicAttachmentGeneration(
        std::size_t environment_index,
        std::uint32_t slot) const {
    std::uint64_t next = AllocateDynamicAttachmentGeneration();
    if (environment_index < env_dynamic_attachment_generation_watermarks_.size() &&
        slot < env_dynamic_attachment_generation_watermarks_[environment_index].size()) {
        const std::uint64_t watermark =
                env_dynamic_attachment_generation_watermarks_[environment_index][slot];
        if (next <= watermark && watermark < std::numeric_limits<std::uint64_t>::max()) {
            next = watermark + 1;
        }
    }
    return next;
}

void MuJoCoPhysicsWorld::AdvanceDynamicAttachmentGenerationBarrier(
        std::size_t environment_index,
        std::uint64_t min_barrier) {
    if (environment_index >= env_dynamic_attachment_generation_watermarks_.size()) {
        return;
    }
    const std::uint64_t barrier =
            min_barrier > 0 ? min_barrier : AllocateDynamicAttachmentGeneration();
    for (std::uint64_t& watermark : env_dynamic_attachment_generation_watermarks_[environment_index]) {
        if (barrier > watermark) {
            watermark = barrier;
        }
    }
}

void MuJoCoPhysicsWorld::MarkDynamicAttachmentsStepped(std::size_t environment_index) {
    if (environment_index >= env_dynamic_attachments_.size()) {
        return;
    }
    for (MuJoCoDynamicAttachmentSlot& slot : env_dynamic_attachments_[environment_index]) {
        if (slot.active) {
            slot.pending_first_step = false;
        }
    }
}

void MuJoCoPhysicsWorld::SyncDynamicAttachmentsFromMuJoCo(std::size_t environment_index) {
    if (dynamic_attachment_eq_ids_.empty() ||
        !batch_runtime_ ||
        environment_index >= env_dynamic_attachments_.size()) {
        return;
    }
    auto* model = static_cast<mjModel*>(ModelForEnvironment(environment_index));
    auto* data = static_cast<mjData*>(DataForEnvironment(environment_index));
    if (model == nullptr || data == nullptr) {
        return;
    }
    PhysicsSceneState& state = EnvironmentState(environment_index);
    const auto& slots = env_dynamic_attachments_[environment_index];
    const auto& cached = batch_runtime_->DynamicEqualityWrenches(static_cast<int>(environment_index));
    const std::size_t slot_count = slots.size();
    if (state.dynamic_attachments.size() != slot_count) {
        state.dynamic_attachments.resize(slot_count);
    }

    // Hot path: strictly in-place numeric updates on pre-allocated state entries (zero heap allocs).
    for (std::size_t s = 0; s < slot_count; ++s) {
        const MuJoCoDynamicAttachmentSlot& runtime_slot = slots[s];
        DynamicAttachmentState& pub = state.dynamic_attachments[s];
        if (!runtime_slot.active) {
            pub.active = false;
            pub.handle = {};
            pub.wrench_validity = AttachmentWrenchValidity::Unattached;
            pub.invalid_reason = AttachmentWrenchInvalidReason::None;
            pub.force_world.setZero();
            pub.torque_world.setZero();
            continue;
        }
        pub.active = true;
        pub.handle = runtime_slot.handle;
        pub.attached_at_time_s = runtime_slot.attached_at_time_s;
        if (runtime_slot.pending_first_step) {
            const int eq_id = dynamic_attachment_eq_ids_[s];
            const int obj1 = model->eq_obj1id[eq_id];
            const int obj2 = model->eq_obj2id[eq_id];
            const mjtNum* eq_data = model->eq_data + mjNEQDATA * eq_id;
            const bool is_weld = runtime_slot.type == DynamicAttachmentType::Weld;
            if (obj1 >= 0 && obj1 < model->nbody && obj2 >= 0 && obj2 < model->nbody) {
                const Vector3d a_loc(static_cast<double>(is_weld ? eq_data[3] : eq_data[0]),
                                     static_cast<double>(is_weld ? eq_data[4] : eq_data[1]),
                                     static_cast<double>(is_weld ? eq_data[5] : eq_data[2]));
                const Vector3d b_loc(static_cast<double>(is_weld ? eq_data[0] : eq_data[3]),
                                     static_cast<double>(is_weld ? eq_data[1] : eq_data[4]),
                                     static_cast<double>(is_weld ? eq_data[2] : eq_data[5]));
                Eigen::Matrix3d rot_a;
                Eigen::Matrix3d rot_b;
                const mjtNum* xm1 = data->xmat + 9 * obj1;
                const mjtNum* xm2 = data->xmat + 9 * obj2;
                rot_a << xm1[0], xm1[1], xm1[2], xm1[3], xm1[4], xm1[5], xm1[6], xm1[7], xm1[8];
                rot_b << xm2[0], xm2[1], xm2[2], xm2[3], xm2[4], xm2[5], xm2[6], xm2[7], xm2[8];
                pub.anchor_a_world = Vector3d(data->xpos[3 * obj1 + 0],
                                              data->xpos[3 * obj1 + 1],
                                              data->xpos[3 * obj1 + 2]) +
                                     rot_a * a_loc;
                pub.anchor_b_world = Vector3d(data->xpos[3 * obj2 + 0],
                                              data->xpos[3 * obj2 + 1],
                                              data->xpos[3 * obj2 + 2]) +
                                     rot_b * b_loc;
            }
            pub.measured_time_s = static_cast<double>(data->time);
            pub.wrench_validity = AttachmentWrenchValidity::PendingFirstStep;
            pub.invalid_reason = AttachmentWrenchInvalidReason::None;
            pub.force_world.setZero();
            pub.torque_world.setZero();
            continue;
        }
        const auto& w = cached[s];
        pub.measured_time_s = w.measured_time_s;
        if (w.valid) {
            pub.wrench_validity = AttachmentWrenchValidity::Valid;
            pub.invalid_reason = AttachmentWrenchInvalidReason::None;
            pub.anchor_a_world = Vector3d(w.anchor_a_world[0], w.anchor_a_world[1], w.anchor_a_world[2]);
            pub.anchor_b_world = Vector3d(w.anchor_b_world[0], w.anchor_b_world[1], w.anchor_b_world[2]);
            pub.force_world = Vector3d(w.force_world[0], w.force_world[1], w.force_world[2]);
            pub.torque_world = Vector3d(w.torque_world[0], w.torque_world[1], w.torque_world[2]);
        } else {
            pub.wrench_validity = AttachmentWrenchValidity::Invalid;
            pub.invalid_reason = static_cast<AttachmentWrenchInvalidReason>(w.invalid_reason);
            pub.force_world.setZero();
            pub.torque_world.setZero();
        }
    }
}

DynamicAttachmentHandle MuJoCoPhysicsWorld::CreateDynamicAttachment(
        const DynamicAttachmentSpec& spec,
        std::size_t environment_index,
        std::string* out_error) {
    int body_a_id = -1;
    int body_b_id = -1;
    std::string error;
    if (!ValidateDynamicAttachmentSpec(
                spec, environment_index, std::nullopt, &body_a_id, &body_b_id, &error)) {
        SetLastError(error);
        if (out_error != nullptr) *out_error = error;
        return {};
    }
    const std::size_t begin = spec.type == DynamicAttachmentType::Weld
                                      ? 0
                                      : dynamic_attachment_capacity_.weld_slots;
    const std::size_t end = spec.type == DynamicAttachmentType::Weld
                                    ? dynamic_attachment_capacity_.weld_slots
                                    : dynamic_attachment_capacity_.TotalSlots();
    const auto& slots = env_dynamic_attachments_[environment_index];
    std::size_t chosen = end;
    for (std::size_t s = begin; s < end; ++s) {
        if (!slots[s].active) {
            chosen = s;
            break;
        }
    }
    if (chosen == end) {
        error = spec.type == DynamicAttachmentType::Weld
                        ? fmt::format(
                                  "Dynamic Weld attachment pool ({} slot(s)) is full in environment {} "
                                  "(runtime auto-expansion is disabled).",
                                  dynamic_attachment_capacity_.weld_slots,
                                  environment_index)
                        : fmt::format(
                                  "Dynamic Connect attachment pool ({} slot(s)) is full in environment {} "
                                  "(runtime auto-expansion is disabled).",
                                  dynamic_attachment_capacity_.connect_slots,
                                  environment_index);
        SetLastError(error);
        if (out_error != nullptr) *out_error = error;
        return {};
    }
    const DynamicAttachmentHandle handle{
            static_cast<std::uint32_t>(chosen),
            AllocateNextDynamicAttachmentGeneration(
                    environment_index, static_cast<std::uint32_t>(chosen))};
    if (!WriteDynamicAttachmentSlot(
                environment_index,
                static_cast<std::uint32_t>(chosen),
                handle,
                spec,
                body_a_id,
                body_b_id,
                &error)) {
        SetLastError(error);
        if (out_error != nullptr) *out_error = error;
        return {};
    }
    last_error_.clear();
    if (out_error != nullptr) out_error->clear();
    return handle;
}

bool MuJoCoPhysicsWorld::ApplyDynamicAttachmentCreateWithHandle(
        DynamicAttachmentHandle handle,
        const DynamicAttachmentSpec& spec,
        std::size_t environment_index,
        std::string* out_error) {
    int body_a_id = -1;
    int body_b_id = -1;
    std::string error;
    if (!ValidateDynamicAttachmentSpec(
                spec, environment_index, std::nullopt, &body_a_id, &body_b_id, &error)) {
        SetLastError(error);
        if (out_error != nullptr) *out_error = error;
        return false;
    }
    const auto& slots = env_dynamic_attachments_[environment_index];
    if (!handle.IsValid() || handle.slot >= slots.size()) {
        error = "Dynamic attachment handle slot is out of range.";
        SetLastError(error);
        if (out_error != nullptr) *out_error = error;
        return false;
    }
    if (slots[handle.slot].type != spec.type) {
        error = "Dynamic attachment handle slot type does not match requested constraint type.";
        SetLastError(error);
        if (out_error != nullptr) *out_error = error;
        return false;
    }
    if (slots[handle.slot].active) {
        error = "Dynamic attachment handle slot is already active.";
        SetLastError(error);
        if (out_error != nullptr) *out_error = error;
        return false;
    }
    if (environment_index < env_dynamic_attachment_generation_watermarks_.size() &&
        handle.slot < env_dynamic_attachment_generation_watermarks_[environment_index].size() &&
        handle.generation <= env_dynamic_attachment_generation_watermarks_[environment_index][handle.slot]) {
        error = fmt::format(
                "Stale or previously consumed dynamic attachment generation {} rejected for slot {} in environment {} (watermark {}).",
                handle.generation,
                handle.slot,
                environment_index,
                env_dynamic_attachment_generation_watermarks_[environment_index][handle.slot]);
        SetLastError(error);
        if (out_error != nullptr) *out_error = error;
        return false;
    }
    if (!WriteDynamicAttachmentSlot(
                environment_index, handle.slot, handle, spec, body_a_id, body_b_id, &error)) {
        SetLastError(error);
        if (out_error != nullptr) *out_error = error;
        return false;
    }
    last_error_.clear();
    if (out_error != nullptr) out_error->clear();
    return true;
}

bool MuJoCoPhysicsWorld::RebindDynamicAttachment(
        DynamicAttachmentHandle handle,
        const DynamicAttachmentSpec& spec,
        std::size_t environment_index,
        DynamicAttachmentHandle* out_new_handle,
        std::string* out_error) {
    if (out_new_handle != nullptr) *out_new_handle = {};
    const DynamicAttachmentHandle new_handle{
            handle.slot, AllocateNextDynamicAttachmentGeneration(environment_index, handle.slot)};
    if (!ApplyDynamicAttachmentRebindWithHandle(
                handle, new_handle, spec, environment_index, out_error)) {
        return false;
    }
    if (out_new_handle != nullptr) *out_new_handle = new_handle;
    return true;
}

bool MuJoCoPhysicsWorld::ApplyDynamicAttachmentRebindWithHandle(
        DynamicAttachmentHandle old_handle,
        DynamicAttachmentHandle new_handle,
        const DynamicAttachmentSpec& spec,
        std::size_t environment_index,
        std::string* out_error) {
    std::string error;
    if (!IsEnvironmentIndexValid(environment_index) ||
        environment_index >= env_dynamic_attachments_.size()) {
        error = fmt::format("Environment index {} is out of range.", environment_index);
        SetLastError(error);
        if (out_error != nullptr) *out_error = error;
        return false;
    }
    const auto& slots = env_dynamic_attachments_[environment_index];
    if (!old_handle.IsValid() || old_handle.slot >= slots.size() ||
        !slots[old_handle.slot].active || slots[old_handle.slot].handle != old_handle) {
        error = "Stale or inactive dynamic attachment handle cannot be rebound.";
        SetLastError(error);
        if (out_error != nullptr) *out_error = error;
        return false;
    }
    if (!new_handle.IsValid() || new_handle.slot != old_handle.slot ||
        new_handle.generation == old_handle.generation) {
        error = "Invalid replacement dynamic attachment handle.";
        SetLastError(error);
        if (out_error != nullptr) *out_error = error;
        return false;
    }
    if (environment_index < env_dynamic_attachment_generation_watermarks_.size() &&
        old_handle.slot < env_dynamic_attachment_generation_watermarks_[environment_index].size() &&
        new_handle.generation <= env_dynamic_attachment_generation_watermarks_[environment_index][old_handle.slot]) {
        error = fmt::format(
                "Stale or non-monotonic replacement dynamic attachment generation {} rejected for slot {} in environment {} (watermark {}).",
                new_handle.generation,
                old_handle.slot,
                environment_index,
                env_dynamic_attachment_generation_watermarks_[environment_index][old_handle.slot]);
        SetLastError(error);
        if (out_error != nullptr) *out_error = error;
        return false;
    }
    if (slots[old_handle.slot].type != spec.type) {
        error = "Cannot rebind a dynamic attachment across separate Weld and Connect pools.";
        SetLastError(error);
        if (out_error != nullptr) *out_error = error;
        return false;
    }
    int body_a_id = -1;
    int body_b_id = -1;
    if (!ValidateDynamicAttachmentSpec(
                spec, environment_index, old_handle.slot, &body_a_id, &body_b_id, &error)) {
        SetLastError(error);
        if (out_error != nullptr) *out_error = error;
        return false;
    }
    if (!WriteDynamicAttachmentSlot(
                environment_index, old_handle.slot, new_handle, spec, body_a_id, body_b_id, &error)) {
        SetLastError(error);
        if (out_error != nullptr) *out_error = error;
        return false;
    }
    last_error_.clear();
    if (out_error != nullptr) out_error->clear();
    return true;
}

bool MuJoCoPhysicsWorld::ReleaseDynamicAttachment(
        DynamicAttachmentHandle handle,
        std::size_t environment_index,
        std::string* out_error) {
    std::string error;
    if (!IsEnvironmentIndexValid(environment_index) ||
        environment_index >= env_dynamic_attachments_.size()) {
        error = fmt::format("Environment index {} is out of range.", environment_index);
        SetLastError(error);
        if (out_error != nullptr) *out_error = error;
        return false;
    }
    auto& slots = env_dynamic_attachments_[environment_index];
    if (!handle.IsValid() || handle.slot >= slots.size() ||
        !slots[handle.slot].active || slots[handle.slot].handle != handle) {
        error = "Stale or inactive dynamic attachment handle rejected on release.";
        SetLastError(error);
        if (out_error != nullptr) *out_error = error;
        return false;
    }
    const DynamicAttachmentType slot_type = slots[handle.slot].type;
    ResetDynamicAttachmentSlotInMuJoCo(environment_index, handle.slot);
    slots[handle.slot] = {};
    slots[handle.slot].type = slot_type;

    PhysicsSceneState& state = EnvironmentState(environment_index);
    if (handle.slot < state.dynamic_attachments.size()) {
        state.dynamic_attachments[handle.slot] = {};
        state.dynamic_attachments[handle.slot].type = slot_type;
    }
    last_error_.clear();
    if (out_error != nullptr) out_error->clear();
    return true;
}

bool MuJoCoPhysicsWorld::UpdateDynamicAttachmentCompliance(
        DynamicAttachmentHandle handle,
        const DynamicAttachmentCompliance& compliance,
        std::size_t environment_index,
        std::string* out_error) {
    std::string error;
    if (!IsEnvironmentIndexValid(environment_index) ||
        environment_index >= env_dynamic_attachments_.size()) {
        error = fmt::format("Environment index {} is out of range.", environment_index);
        SetLastError(error);
        if (out_error != nullptr) *out_error = error;
        return false;
    }
    auto& slots = env_dynamic_attachments_[environment_index];
    if (!handle.IsValid() || handle.slot >= slots.size() ||
        !slots[handle.slot].active || slots[handle.slot].handle != handle) {
        error = "Stale or inactive dynamic attachment handle rejected on compliance update.";
        SetLastError(error);
        if (out_error != nullptr) *out_error = error;
        return false;
    }
    auto& runtime_slot = slots[handle.slot];
    if (!ValidateDynamicAttachmentCompliance(compliance, runtime_slot.type, &error)) {
        SetLastError(error);
        if (out_error != nullptr) *out_error = error;
        return false;
    }
    const int eq_id = dynamic_attachment_eq_ids_[handle.slot];
    {
        mujoco_detail::MuJoCoBatch::Lease runtime_access(
                batch_runtime_.get(), static_cast<int>(environment_index));
        auto* model = static_cast<mjModel*>(ModelForEnvironment(environment_index));
        if (model == nullptr || eq_id < 0 || eq_id >= model->neq) {
            error = "MuJoCo environment model or equality slot is unavailable.";
            SetLastError(error);
            if (out_error != nullptr) *out_error = error;
            return false;
        }
        model->eq_solref[mjNREF * eq_id + 0] = compliance.solref[0];
        model->eq_solref[mjNREF * eq_id + 1] = compliance.solref[1];
        for (int k = 0; k < mjNIMP; ++k) {
            model->eq_solimp[mjNIMP * eq_id + k] = compliance.solimp[static_cast<std::size_t>(k)];
        }
        if (runtime_slot.type == DynamicAttachmentType::Weld) {
            model->eq_data[mjNEQDATA * eq_id + 10] = compliance.torquescale;
        }
    }
    runtime_slot.compliance = compliance;
    PhysicsSceneState& state = EnvironmentState(environment_index);
    if (handle.slot < state.dynamic_attachments.size()) {
        state.dynamic_attachments[handle.slot].compliance = compliance;
    }
    last_error_.clear();
    if (out_error != nullptr) out_error->clear();
    return true;
}

void MuJoCoPhysicsWorld::ClearDynamicAttachments(std::size_t environment_index) {
    ApplyDynamicAttachmentClearWithBarrier(environment_index, 0);
}

void MuJoCoPhysicsWorld::ApplyDynamicAttachmentClearWithBarrier(
        std::size_t environment_index,
        std::uint64_t generation_barrier) {
    if (!IsEnvironmentIndexValid(environment_index) ||
        environment_index >= env_dynamic_attachments_.size()) {
        return;
    }
    RestoreBaselineDynamicEqualities(environment_index);
    InitializeDynamicAttachmentStatesForEnvironment(environment_index);
    AdvanceDynamicAttachmentGenerationBarrier(environment_index, generation_barrier);
}

const DynamicAttachmentState* MuJoCoPhysicsWorld::GetDynamicAttachmentState(
        DynamicAttachmentHandle handle,
        std::size_t environment_index) const {
    if (!handle.IsValid() || !IsEnvironmentIndexValid(environment_index) ||
        environment_index >= env_dynamic_attachments_.size()) {
        return nullptr;
    }
    const auto& slots = env_dynamic_attachments_[environment_index];
    if (handle.slot >= slots.size() || !slots[handle.slot].active ||
        slots[handle.slot].handle != handle) {
        return nullptr;
    }
    const PhysicsSceneState& state = EnvironmentState(environment_index);
    if (handle.slot >= state.dynamic_attachments.size()) {
        return nullptr;
    }
    return &state.dynamic_attachments[handle.slot];
}
#else
DynamicAttachmentPoolCapacity MuJoCoPhysicsWorld::GetDynamicAttachmentPoolCapacity() const {
    return {};
}
DynamicAttachmentHandle MuJoCoPhysicsWorld::CreateDynamicAttachment(
        const DynamicAttachmentSpec& spec,
        std::size_t environment_index,
        std::string* out_error) {
    return PhysicsWorld::CreateDynamicAttachment(spec, environment_index, out_error);
}
bool MuJoCoPhysicsWorld::RebindDynamicAttachment(
        DynamicAttachmentHandle handle,
        const DynamicAttachmentSpec& spec,
        std::size_t environment_index,
        DynamicAttachmentHandle* out_new_handle,
        std::string* out_error) {
    return PhysicsWorld::RebindDynamicAttachment(
            handle, spec, environment_index, out_new_handle, out_error);
}
bool MuJoCoPhysicsWorld::ReleaseDynamicAttachment(
        DynamicAttachmentHandle handle,
        std::size_t environment_index,
        std::string* out_error) {
    return PhysicsWorld::ReleaseDynamicAttachment(handle, environment_index, out_error);
}
bool MuJoCoPhysicsWorld::UpdateDynamicAttachmentCompliance(
        DynamicAttachmentHandle handle,
        const DynamicAttachmentCompliance& compliance,
        std::size_t environment_index,
        std::string* out_error) {
    return PhysicsWorld::UpdateDynamicAttachmentCompliance(
            handle, compliance, environment_index, out_error);
}
void MuJoCoPhysicsWorld::ClearDynamicAttachments(std::size_t environment_index) {
    PhysicsWorld::ClearDynamicAttachments(environment_index);
}
const DynamicAttachmentState* MuJoCoPhysicsWorld::GetDynamicAttachmentState(
        DynamicAttachmentHandle handle,
        std::size_t environment_index) const {
    return PhysicsWorld::GetDynamicAttachmentState(handle, environment_index);
}
bool MuJoCoPhysicsWorld::ApplyDynamicAttachmentCreateWithHandle(
        DynamicAttachmentHandle handle,
        const DynamicAttachmentSpec& spec,
        std::size_t environment_index,
        std::string* out_error) {
    return PhysicsWorld::ApplyDynamicAttachmentCreateWithHandle(
            handle, spec, environment_index, out_error);
}
bool MuJoCoPhysicsWorld::ApplyDynamicAttachmentRebindWithHandle(
        DynamicAttachmentHandle old_handle,
        DynamicAttachmentHandle new_handle,
        const DynamicAttachmentSpec& spec,
        std::size_t environment_index,
        std::string* out_error) {
    return PhysicsWorld::ApplyDynamicAttachmentRebindWithHandle(
            old_handle, new_handle, spec, environment_index, out_error);
}
void MuJoCoPhysicsWorld::ApplyDynamicAttachmentClearWithBarrier(
        std::size_t environment_index,
        std::uint64_t generation_barrier) {
    PhysicsWorld::ApplyDynamicAttachmentClearWithBarrier(environment_index, generation_barrier);
}
#endif

} // namespace gobot
