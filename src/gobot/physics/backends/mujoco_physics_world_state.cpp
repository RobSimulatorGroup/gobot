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

bool ReadMuJoCoPadWorldFrame(const mjModel* model,
                             const mjData* data,
                             int host_body_id,
                             const Vector3d& pad_in_link_position,
                             const Quaterniond& pad_in_link_rotation,
                             const Vector3d& pad_normal_local,
                             Vector3d* out_pad_origin_world,
                             Eigen::Matrix3d* out_pad_rotation_world,
                             Vector3d* out_pad_normal_world) noexcept {
    if (model == nullptr || data == nullptr || host_body_id <= 0 || host_body_id >= model->nbody) {
        return false;
    }
    const mjtNum* host_xpos = data->xpos + 3 * host_body_id;
    const mjtNum* host_xmat = data->xmat + 9 * host_body_id;
    Eigen::Matrix3d rot_world_link;
    rot_world_link << static_cast<double>(host_xmat[0]), static_cast<double>(host_xmat[1]), static_cast<double>(host_xmat[2]),
            static_cast<double>(host_xmat[3]), static_cast<double>(host_xmat[4]), static_cast<double>(host_xmat[5]),
            static_cast<double>(host_xmat[6]), static_cast<double>(host_xmat[7]), static_cast<double>(host_xmat[8]);
    const Vector3d pos_world_link(static_cast<double>(host_xpos[0]),
                                  static_cast<double>(host_xpos[1]),
                                  static_cast<double>(host_xpos[2]));
    if (!pos_world_link.allFinite() || !rot_world_link.allFinite()) {
        return false;
    }
    const Eigen::Matrix3d rot_world_pad = rot_world_link * pad_in_link_rotation.toRotationMatrix();
    const Vector3d pad_origin_world = pos_world_link + rot_world_link * pad_in_link_position;
    Vector3d pad_normal_world = rot_world_pad * pad_normal_local;
    if (!pad_origin_world.allFinite() || !rot_world_pad.allFinite() ||
        !pad_normal_world.allFinite() || pad_normal_world.squaredNorm() <= 1.0e-18) {
        return false;
    }
    pad_normal_world.normalize();
    if (out_pad_origin_world != nullptr) *out_pad_origin_world = pad_origin_world;
    if (out_pad_rotation_world != nullptr) *out_pad_rotation_world = rot_world_pad;
    if (out_pad_normal_world != nullptr) *out_pad_normal_world = pad_normal_world;
    return true;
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
        SyncStateFromMuJoCo(0, true);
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
    SyncStateFromMuJoCo(environment_index, true);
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
    if (!ResetLinkStateIn(scene_state_,
                          robot_name,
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
        SyncStateFromMuJoCo(0, true);
        return true;
    }
#endif

    scene_state_.has_step_interval = false;
    scene_state_.dynamics_interval_start_time_s = scene_state_.simulation_time_s;
    scene_state_.dynamics_interval_end_time_s = scene_state_.simulation_time_s;
    UpdateSensorGlobalTransformsAndRaycastSensors(
            scene_state_, scene_state_.simulation_time_s, 0, true);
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

    mujoco_detail::MuJoCoBatch::Lease runtime_access(
            batch_runtime_.get(), static_cast<int>(environment_index));
    SyncStateToMuJoCo(environment_index);
    SyncStateFromMuJoCo(environment_index, true);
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
        if (environment_index < env_external_forces_.size()) {
            env_external_forces_[environment_index].clear();
            if (GetEnvironmentCount() == 1 && environment_index == 0) {
                external_forces_.clear();
            }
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
        if (model->nu > 0 && data->ctrl != nullptr &&
            authoritative_initial_ctrl_.size() == static_cast<std::size_t>(model->nu)) {
            std::copy_n(authoritative_initial_ctrl_.data(), model->nu, data->ctrl);
        }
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
            if (const MuJoCoJointBinding* binding =
                        FindJointBinding(reset_state.robot_name, reset_state.joint_names[joint_index]);
                binding != nullptr && data->ctrl != nullptr) {
                for (int actuator_id : binding->all_actuator_ids) {
                    if (actuator_id >= 0 && actuator_id < model->nu) {
                        data->ctrl[actuator_id] = 0.0;
                    }
                }
                if (binding->position_actuator_id >= 0 &&
                    binding->position_actuator_id < model->nu) {
                    data->ctrl[binding->position_actuator_id] = static_cast<mjtNum>(target);
                }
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
    ApplyControlsToMuJoCoInternal(environment_index, delta_time, /*advance_controller_state=*/true);
}

void MuJoCoPhysicsWorld::ApplyControlsToMuJoCoInternal(std::size_t environment_index,
                                                       RealType delta_time,
                                                       bool advance_controller_state) {
    mujoco_detail::MuJoCoBatch::Lease runtime_access(batch_runtime_.get(), static_cast<int>(environment_index));
    auto* model = static_cast<mjModel*>(ModelForEnvironment(environment_index));
    auto* data = static_cast<mjData*>(DataForEnvironment(environment_index));
    const auto* baseline_model = static_cast<const mjModel*>(model_);
    if (!model || !data) {
        return;
    }

    const RealType effective_dt = advance_controller_state ? delta_time : RealType{0.0};

    PhysicsSceneState& state = EnvironmentState(environment_index);
    for (int velocity_index = 0; velocity_index < model->nv; ++velocity_index) {
        data->qfrc_applied[velocity_index] = 0.0;
    }

    // Phase 1: Resolve each controllable joint's effective command and routing.
    // During normal stepping (advance_controller_state == true), consume each joint's
    // delay/filter queue exactly ONCE. During stateless initialization/rebuild
    // (advance_controller_state == false), evaluate on a scratch copy with dt = 0 so
    // actuator muting, gains, effort envelopes, and bias compensation match stepping
    // without advancing delay queues, slew-rate filters, integrators, or telemetry.
    struct PreparedJointControl {
        std::size_t binding_index{0};
        PhysicsJointState* joint_state{nullptr};
        const PhysicsJointSnapshot* joint_snapshot{nullptr};
        JointController* controller{nullptr};
        std::optional<JointController> preview_controller;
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
        JointController& live_controller = binding.controllers[environment_index];
        const PhysicsJointSnapshot* joint_snapshot = nullptr;
        JointControllerLimits limits;
        if (binding.robot_index < scene_snapshot_.robots.size() &&
            binding.joint_index < scene_snapshot_.robots[binding.robot_index].joints.size()) {
            joint_snapshot = &scene_snapshot_.robots[binding.robot_index].joints[binding.joint_index];
            limits = MakeJointControllerLimits(*joint_snapshot);
            live_controller.SetActuatorModel(joint_snapshot->actuator_model);
        }

        std::optional<JointController> preview_controller;
        JointControllerCommand effective_command;
        if (advance_controller_state) {
            effective_command = live_controller.ProcessCommand(
                    controller_state, MakeJointControllerCommand(joint_state), effective_dt);
        } else {
            preview_controller.emplace(live_controller);
            effective_command = preview_controller->ProcessCommand(
                    controller_state, MakeJointControllerCommand(joint_state), RealType{0.0});
            if (joint_snapshot != nullptr &&
                joint_snapshot->actuator_model.command_slew_rate > RealType{0.0}) {
                // At elapsed time dt = 0, a slew-rate-limited target cannot instantaneously
                // jump away from the filter's baseline target (previous_target_ when initialized
                // for the same mode, otherwise current position / velocity / 0.0).
                const JointControllerRuntimeState runtime_before = live_controller.CaptureRuntimeState();
                RealType baseline_target = RealType{0.0};
                if (runtime_before.has_previous_target &&
                    runtime_before.previous_mode == effective_command.mode) {
                    baseline_target = runtime_before.previous_target;
                } else if (effective_command.mode == PhysicsJointControlMode::Position) {
                    baseline_target = controller_state.position;
                } else if (effective_command.mode == PhysicsJointControlMode::Velocity) {
                    baseline_target = controller_state.velocity;
                }
                switch (effective_command.mode) {
                    case PhysicsJointControlMode::Position:
                        effective_command.target_position = baseline_target;
                        break;
                    case PhysicsJointControlMode::Velocity:
                        effective_command.target_velocity = baseline_target;
                        break;
                    case PhysicsJointControlMode::Effort:
                        effective_command.target_effort = baseline_target;
                        break;
                    case PhysicsJointControlMode::Passive:
                        break;
                }
            }
        }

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
                &live_controller,
                std::move(preview_controller),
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
        JointController& controller =
                advance_controller_state ? *prepared.controller : *prepared.preview_controller;
        const JointControllerState& controller_state = prepared.controller_state;
        const JointControllerCommand& effective_command = prepared.effective_command;
        JointControllerLimits limits = prepared.limits;

        controller.SetGains(settings_.default_joint_gains);
        SetActuatorControl(model, data, binding.motor_actuator_id, 0.0);
        SetActuatorControl(model, data, binding.position_actuator_id, 0.0);
        SetActuatorControl(model, data, binding.velocity_actuator_id, 0.0);

        const auto publish_telemetry = [&joint_state, &controller, advance_controller_state]() {
            if (!advance_controller_state) {
                return;
            }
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
                    effective_dt,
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
                                controller_state, effective_command, limits, effective_dt);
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
                                controller_state, effective_command, limits, effective_dt);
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
                controller_state, effective_command, limits, effective_dt);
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
    if (environment_index >= env_external_forces_.size() ||
        env_external_forces_[environment_index].empty()) {
        return;
    }

    // Refresh body poses, COMs, and spatial velocities so spring/wrench
    // computations between consecutive ticks observe post-integration state.
    mj_kinematics(model, data);
    mj_comPos(model, data);
    mj_comVel(model, data);

    for (const PhysicsExternalForce& external_force : env_external_forces_[environment_index]) {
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

void MuJoCoPhysicsWorld::SyncStateFromMuJoCo(std::size_t environment_index, bool force_sensor_resample) {
    GOBOT_PROFILE_ZONE("MuJoCoPhysicsWorld::SyncStateFromMuJoCo");
    mujoco_detail::MuJoCoBatch::Lease runtime_access(batch_runtime_.get(), static_cast<int>(environment_index));
    auto* model = static_cast<mjModel*>(ModelForEnvironment(environment_index));
    auto* data = static_cast<mjData*>(DataForEnvironment(environment_index));
    if (!model || !data) {
        return;
    }

    PhysicsSceneState& state = EnvironmentState(environment_index);
    const auto& timing = batch_runtime_->GetDynamicsTiming(static_cast<int>(environment_index));
    state.physics_tick = timing.physics_tick;
    state.simulation_time_s = static_cast<RealType>(data->time);
    state.has_step_interval = timing.from_step;
    state.dynamics_interval_start_time_s = static_cast<RealType>(timing.interval_start_time_s);
    state.dynamics_interval_end_time_s = static_cast<RealType>(timing.interval_end_time_s);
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
        GOBOT_PROFILE_ZONE("MuJoCoPhysicsWorld::SyncAttachmentPadStatesFromMuJoCo");
        SyncAttachmentPadStatesFromMuJoCo(environment_index);
    }
    {
        GOBOT_PROFILE_ZONE("MuJoCoPhysicsWorld::SyncSensorsFromMuJoCo");
        SyncSensorsFromMuJoCo(environment_index, force_sensor_resample);
    }
    {
        GOBOT_PROFILE_ZONE("MuJoCoPhysicsWorld::UpdateSensorGlobalTransformsAndRaycasts");
        UpdateSensorGlobalTransformsAndRaycastSensors(
                state, static_cast<RealType>(data->time), environment_index, force_sensor_resample);
    }
}

void MuJoCoPhysicsWorld::WriteStateToMuJoCoBuffers(std::size_t environment_index) {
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
}

void MuJoCoPhysicsWorld::SyncStateToMuJoCo(std::size_t environment_index) {
    GOBOT_PROFILE_ZONE("MuJoCoPhysicsWorld::SyncStateToMuJoCo");
    mujoco_detail::MuJoCoBatch::Lease runtime_access(batch_runtime_.get(), static_cast<int>(environment_index));
    auto* model = static_cast<mjModel*>(ModelForEnvironment(environment_index));
    auto* data = static_cast<mjData*>(DataForEnvironment(environment_index));
    if (!model || !data) {
        return;
    }
    WriteStateToMuJoCoBuffers(environment_index);
    mujoco_detail::MuJoCoBatch::Forward(model, data);
}

void MuJoCoPhysicsWorld::RestoreAuthoritativeInitialStateToMuJoCo(std::size_t environment_index) {
    GOBOT_PROFILE_ZONE("MuJoCoPhysicsWorld::RestoreAuthoritativeInitialStateToMuJoCo");
    mujoco_detail::MuJoCoBatch::Lease runtime_access(
            batch_runtime_.get(), static_cast<int>(environment_index));
    auto* model = static_cast<mjModel*>(ModelForEnvironment(environment_index));
    auto* data = static_cast<mjData*>(DataForEnvironment(environment_index));
    if (!model || !data) {
        return;
    }

    if (model->na > 0 && data->act != nullptr) {
        mju_zero(data->act, model->na);
    }
    if (model->nv > 0 && data->qacc_warmstart != nullptr) {
        mju_zero(data->qacc_warmstart, model->nv);
    }
    if (model->nv > 0 && data->qfrc_applied != nullptr) {
        mju_zero(data->qfrc_applied, model->nv);
    }
    if (model->nbody > 0 && data->xfrc_applied != nullptr) {
        mju_zero(data->xfrc_applied, 6 * model->nbody);
    }
    if (model->nu > 0 && data->ctrl != nullptr) {
        mju_zero(data->ctrl, model->nu);
    }
    for (const int eq_id : dynamic_attachment_eq_ids_) {
        if (eq_id >= 0 && eq_id < model->neq && data->eq_active != nullptr) {
            data->eq_active[eq_id] = 0;
        }
    }
    std::memset(data->warning, 0, sizeof(data->warning));

    if (model->nu > 0 && data->ctrl != nullptr &&
        authoritative_initial_ctrl_.size() == static_cast<std::size_t>(model->nu)) {
        std::copy_n(authoritative_initial_ctrl_.data(), model->nu, data->ctrl);
    }

    if (!has_bundle_initial_state_) {
        SyncStateToMuJoCo(environment_index);
        return;
    }

    if (model->nq > 0 && data->qpos != nullptr &&
        bundle_initial_qpos_.size() == static_cast<std::size_t>(model->nq)) {
        std::copy_n(bundle_initial_qpos_.data(), model->nq, data->qpos);
    }
    if (model->nv > 0 && data->qvel != nullptr &&
        bundle_initial_qvel_.size() == static_cast<std::size_t>(model->nv)) {
        std::copy_n(bundle_initial_qvel_.data(), model->nv, data->qvel);
    }

    mujoco_detail::MuJoCoBatch::Forward(model, data);
}

void MuJoCoPhysicsWorld::SyncContactsFromMuJoCo(std::size_t environment_index) {
    GOBOT_PROFILE_ZONE("MuJoCoPhysicsWorld::SyncContactsFromMuJoCo");
    mujoco_detail::MuJoCoBatch::Lease runtime_access(batch_runtime_.get(), static_cast<int>(environment_index));
    auto* model = static_cast<mjModel*>(ModelForEnvironment(environment_index));
    auto* data = static_cast<mjData*>(DataForEnvironment(environment_index));
    PhysicsSceneState& state = EnvironmentState(environment_index);
    auto* recycle_pool =
            environment_index < env_contact_recycle_pools_.size()
                    ? &env_contact_recycle_pools_[environment_index]
                    : nullptr;
    auto trim_contacts_to = [&](std::size_t new_size) {
        if (recycle_pool != nullptr) {
            while (state.contacts.size() > new_size) {
                recycle_pool->push_back(std::move(state.contacts.back()));
                state.contacts.pop_back();
            }
        } else {
            state.contacts.resize(new_size);
        }
    };
    if (!model || !data) {
        trim_contacts_to(0);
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

    std::size_t write_index = 0;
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

            if (write_index >= state.contacts.size()) {
                if (recycle_pool != nullptr && !recycle_pool->empty()) {
                    state.contacts.push_back(std::move(recycle_pool->back()));
                    recycle_pool->pop_back();
                } else {
                    state.contacts.emplace_back();
                }
            }
            PhysicsContactState& contact_state = state.contacts[write_index++];
            contact_state.robot_name.assign(robot_state.name);
            contact_state.link_name.assign(robot_state.links[link_binding.link_index].link_name);
            if (other_binding != nullptr &&
                other_binding->robot_index < state.robots.size() &&
                other_binding->link_index < state.robots[other_binding->robot_index].links.size()) {
                const PhysicsRobotState& other_robot_state = state.robots[other_binding->robot_index];
                contact_state.other_robot_name.assign(other_robot_state.name);
                contact_state.other_link_name.assign(other_robot_state.links[other_binding->link_index].link_name);
            } else {
                contact_state.other_robot_name.clear();
                contact_state.other_link_name.clear();
            }
            const auto assign_shape = [&](const MuJoCoShapeBinding* binding,
                                          std::string* name,
                                          std::string* path,
                                          std::uint64_t* stable_id) {
                if (binding == nullptr) {
                    name->clear();
                    path->clear();
                    *stable_id = 0;
                    return;
                }
                name->assign(binding->name);
                path->assign(binding->scene_path);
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
        };

        if (binding_a != nullptr) {
            add_contact(*binding_a, binding_b, shape_binding_a, shape_binding_b, 1.0);
        }
        if (binding_b != nullptr) {
            add_contact(*binding_b, binding_a, shape_binding_b, shape_binding_a, -1.0);
        }
    }
    trim_contacts_to(write_index);
}

void MuJoCoPhysicsWorld::SyncSensorsFromMuJoCo(std::size_t environment_index, bool force_sensor_resample) {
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
        if (!sensor_state.enabled || sensor_state.values.empty() || binding.components.empty()) {
            continue;
        }
        if (binding.robot_index >= scene_snapshot_.robots.size() ||
            binding.sensor_index >= scene_snapshot_.robots[binding.robot_index].sensors.size()) {
            continue;
        }
        const PhysicsSensorSnapshot& sensor_snapshot =
                scene_snapshot_.robots[binding.robot_index].sensors[binding.sensor_index];
        if (!ShouldSampleSensor(sensor_state, sensor_snapshot, timestamp, force_sensor_resample)) {
            continue;
        }

        std::size_t total_dimension = 0;
        bool sample_valid = true;
        for (const MuJoCoSensorComponentBinding& component : binding.components) {
            const int sensor_id = component.sensor_id;
            if (sensor_id < 0 || sensor_id >= model->nsensor) {
                sample_valid = false;
                break;
            }
            const int address = model->sensor_adr[sensor_id];
            const int dimension = model->sensor_dim[sensor_id];
            if (address < 0 || dimension <= 0 ||
                address + dimension > model->nsensordata ||
                component.value_offset > sensor_state.values.size() ||
                static_cast<std::size_t>(dimension) > sensor_state.values.size() - component.value_offset) {
                sample_valid = false;
                break;
            }
            for (int value_index = 0; value_index < dimension; ++value_index) {
                if (!std::isfinite(static_cast<double>(data->sensordata[address + value_index]))) {
                    sample_valid = false;
                    break;
                }
            }
            if (!sample_valid) {
                break;
            }
            total_dimension += static_cast<std::size_t>(dimension);
        }
        if (!sample_valid || total_dimension == 0 || total_dimension != sensor_state.values.size()) {
            continue;
        }

        for (const MuJoCoSensorComponentBinding& component : binding.components) {
            const int sensor_id = component.sensor_id;
            const int address = model->sensor_adr[sensor_id];
            const int dimension = model->sensor_dim[sensor_id];
            for (int value_index = 0; value_index < dimension; ++value_index) {
                sensor_state.values[component.value_offset + static_cast<std::size_t>(value_index)] =
                        static_cast<RealType>(data->sensordata[address + value_index]);
            }
        }

        if (sensor_snapshot.type == PhysicsSensorType::Contact &&
            sensor_snapshot.min_threshold > 0.0 &&
            !sensor_state.values.empty() &&
            sensor_state.values[0] < sensor_snapshot.min_threshold) {
            sensor_state.values[0] = 0.0;
        }

        ApplySensorNoise(sensor_state, sensor_snapshot, timestamp, environment_index);
        sensor_state.timestamp = timestamp;
        sensor_state.sample_time_s = timestamp;
        sensor_state.sample_tick = state.physics_tick;
        sensor_state.valid = true;
        sensor_state.state_time_s = timestamp;
        if (sensor_snapshot.type == PhysicsSensorType::IMU) {
            sensor_state.timing_domain = PhysicsSensorTimingDomain::MixedStateAndStepDynamics;
            sensor_state.dynamics_interval_start_time_s = state.dynamics_interval_start_time_s;
            sensor_state.dynamics_interval_end_time_s = state.dynamics_interval_end_time_s;
        } else if (sensor_snapshot.type == PhysicsSensorType::Contact) {
            sensor_state.timing_domain = PhysicsSensorTimingDomain::CompletedStepInterval;
            sensor_state.dynamics_interval_start_time_s = state.dynamics_interval_start_time_s;
            sensor_state.dynamics_interval_end_time_s = state.dynamics_interval_end_time_s;
        } else {
            sensor_state.timing_domain = PhysicsSensorTimingDomain::CurrentState;
            sensor_state.dynamics_interval_start_time_s = timestamp;
            sensor_state.dynamics_interval_end_time_s = timestamp;
        }
    }
}

bool MuJoCoPhysicsWorld::HasEnabledBatchSensors() const {
    return !sensor_bindings_.empty() || !raycast_sensor_bindings_.empty();
}

bool MuJoCoPhysicsWorld::HasAnySensorDueForEnvironment(std::size_t environment_index) const {
    const auto* data = static_cast<const mjData*>(DataForEnvironment(environment_index));
    if (data == nullptr) {
        return false;
    }
    const RealType timestamp = static_cast<RealType>(data->time);
    const PhysicsSceneState& state = EnvironmentState(environment_index);
    for (const MuJoCoSensorBinding& binding : sensor_bindings_) {
        if (binding.robot_index >= state.robots.size() ||
            binding.robot_index >= scene_snapshot_.robots.size()) {
            continue;
        }
        const PhysicsRobotState& robot_state = state.robots[binding.robot_index];
        const PhysicsRobotSnapshot& robot_snapshot = scene_snapshot_.robots[binding.robot_index];
        if (binding.sensor_index >= robot_state.sensors.size() ||
            binding.sensor_index >= robot_snapshot.sensors.size()) {
            continue;
        }
        const PhysicsSensorState& sensor_state = robot_state.sensors[binding.sensor_index];
        if (!sensor_state.enabled || sensor_state.values.empty()) {
            continue;
        }
        if (ShouldSampleSensor(sensor_state, robot_snapshot.sensors[binding.sensor_index], timestamp, false)) {
            return true;
        }
    }
    for (const MuJoCoRaycastSensorBinding& binding : raycast_sensor_bindings_) {
        if (binding.is_loose) {
            if (binding.sensor_index >= state.loose_sensors.size() ||
                binding.sensor_index >= scene_snapshot_.loose_sensors.size()) {
                continue;
            }
            const PhysicsSensorState& sensor_state = state.loose_sensors[binding.sensor_index];
            const PhysicsSensorSnapshot& sensor_snapshot = scene_snapshot_.loose_sensors[binding.sensor_index];
            if (sensor_state.enabled && !sensor_snapshot.sample_offsets.empty() &&
                ShouldSampleSensor(sensor_state, sensor_snapshot, timestamp, false)) {
                return true;
            }
        } else {
            if (binding.robot_index >= state.robots.size() ||
                binding.robot_index >= scene_snapshot_.robots.size()) {
                continue;
            }
            const PhysicsRobotState& robot_state = state.robots[binding.robot_index];
            const PhysicsRobotSnapshot& robot_snapshot = scene_snapshot_.robots[binding.robot_index];
            if (binding.sensor_index >= robot_state.sensors.size() ||
                binding.sensor_index >= robot_snapshot.sensors.size()) {
                continue;
            }
            const PhysicsSensorState& sensor_state = robot_state.sensors[binding.sensor_index];
            const PhysicsSensorSnapshot& sensor_snapshot = robot_snapshot.sensors[binding.sensor_index];
            if (sensor_state.enabled && !sensor_snapshot.sample_offsets.empty() &&
                ShouldSampleSensor(sensor_state, sensor_snapshot, timestamp, false)) {
                return true;
            }
        }
    }
    return false;
}

void MuJoCoPhysicsWorld::SyncSensorsForBatchTick(std::size_t environment_index) {
    GOBOT_PROFILE_ZONE("MuJoCoPhysicsWorld::SyncSensorsForBatchTick");
    auto* model = static_cast<mjModel*>(ModelForEnvironment(environment_index));
    auto* data = static_cast<mjData*>(DataForEnvironment(environment_index));
    if (!model || !data) {
        return;
    }

    PhysicsSceneState& state = EnvironmentState(environment_index);
    const auto& timing = batch_runtime_->GetDynamicsTiming(static_cast<int>(environment_index));
    state.physics_tick = timing.physics_tick;
    state.simulation_time_s = static_cast<RealType>(data->time);
    state.has_step_interval = timing.from_step;
    state.dynamics_interval_start_time_s = static_cast<RealType>(timing.interval_start_time_s);
    state.dynamics_interval_end_time_s = static_cast<RealType>(timing.interval_end_time_s);

    if (!sensor_bindings_.empty()) {
        SyncSensorsFromMuJoCo(environment_index, false);
    }

    if (raycast_sensor_bindings_.empty()) {
        return;
    }

    const RealType timestamp = static_cast<RealType>(data->time);
    for (const MuJoCoRaycastSensorBinding& binding : raycast_sensor_bindings_) {
        if (binding.is_loose) {
            if (binding.sensor_index >= state.loose_sensors.size() ||
                binding.sensor_index >= scene_snapshot_.loose_sensors.size()) {
                continue;
            }
            UpdateRaycastSensorState(state.loose_sensors[binding.sensor_index],
                                     scene_snapshot_.loose_sensors[binding.sensor_index],
                                     Affine3::Identity(),
                                     timestamp,
                                     environment_index,
                                     state.physics_tick,
                                     false);
            continue;
        }
        if (binding.robot_index >= state.robots.size() ||
            binding.robot_index >= scene_snapshot_.robots.size()) {
            continue;
        }
        PhysicsRobotState& robot_state = state.robots[binding.robot_index];
        const PhysicsRobotSnapshot& robot_snapshot = scene_snapshot_.robots[binding.robot_index];
        if (binding.sensor_index >= robot_state.sensors.size() ||
            binding.sensor_index >= robot_snapshot.sensors.size()) {
            continue;
        }
        Affine3 parent_transform = Affine3::Identity();
        if (binding.parent_body_id >= 0 && binding.parent_body_id < model->nbody) {
            parent_transform.translation() = Vector3(
                    data->xpos[3 * binding.parent_body_id + 0],
                    data->xpos[3 * binding.parent_body_id + 1],
                    data->xpos[3 * binding.parent_body_id + 2]);
            Matrix3 rotation;
            rotation << data->xmat[9 * binding.parent_body_id + 0],
                        data->xmat[9 * binding.parent_body_id + 1],
                        data->xmat[9 * binding.parent_body_id + 2],
                        data->xmat[9 * binding.parent_body_id + 3],
                        data->xmat[9 * binding.parent_body_id + 4],
                        data->xmat[9 * binding.parent_body_id + 5],
                        data->xmat[9 * binding.parent_body_id + 6],
                        data->xmat[9 * binding.parent_body_id + 7],
                        data->xmat[9 * binding.parent_body_id + 8];
            parent_transform.linear() = rotation;
        } else if (binding.parent_link_index < robot_state.links.size()) {
            parent_transform = robot_state.links[binding.parent_link_index].global_transform;
        }
        UpdateRaycastSensorState(robot_state.sensors[binding.sensor_index],
                                 robot_snapshot.sensors[binding.sensor_index],
                                 parent_transform,
                                 timestamp,
                                 environment_index,
                                 state.physics_tick,
                                 false);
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
    InitializeAttachmentPadStatesForEnvironment(environment_index);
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
    NotifyDynamicAttachmentRebound(
            environment_index,
            old_handle,
            new_handle,
            spec,
            slots[old_handle.slot].attached_at_time_s);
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
    NotifyDynamicAttachmentReleasedOrCleared(environment_index, handle);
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

void MuJoCoPhysicsWorld::InitializeAttachmentPadStatesForEnvironment(std::size_t environment_index) {
    if (environment_index < env_attachment_pads_.size()) {
        auto& pad_slots = env_attachment_pads_[environment_index];
        pad_slots.assign(attachment_pad_bindings_.size(), MuJoCoAttachmentPadRuntimeSlot{});
        for (std::size_t p = 0; p < attachment_pad_bindings_.size(); ++p) {
            pad_slots[p].wrench.constraint_type = attachment_pad_bindings_[p].constraint_type;
            pad_slots[p].wrench.wrench_validity = AttachmentWrenchValidity::Unattached;
            pad_slots[p].overload = {};
            pad_slots[p].overload.status = AttachmentPadLoadStatus::Unattached;
            pad_slots[p].overload.overload_break_time_s =
                    attachment_pad_bindings_[p].overload_limits.overload_break_time_s;
        }
    }
    PhysicsSceneState& state = EnvironmentState(environment_index);
    state.attachment_pads.resize(attachment_pad_bindings_.size());
    for (std::size_t p = 0; p < attachment_pad_bindings_.size(); ++p) {
        const MuJoCoAttachmentPadBinding& binding = attachment_pad_bindings_[p];
        AttachmentPadState& pub = state.attachment_pads[p];
        pub.pad.robot_name = binding.robot_name;
        pub.pad.pad_name = binding.pad_name;
        pub.host_link_name = binding.host_link_name;
        pub.mechanism = binding.mechanism;
        pub.constraint_type = binding.constraint_type;
        pub.enabled = binding.enabled;
        pub.attached = false;
        pub.active_handle = {};
        pub.attached_body.robot_name.clear();
        pub.attached_body.link_name.clear();
        pub.attached_at_time_s = 0.0;
        pub.wrench = {};
        pub.wrench.constraint_type = binding.constraint_type;
        pub.wrench.wrench_validity = AttachmentWrenchValidity::Unattached;
        pub.overload = {};
        pub.overload.status = AttachmentPadLoadStatus::Unattached;
        pub.overload.overload_break_time_s = binding.overload_limits.overload_break_time_s;
    }
}

namespace {

// Returns the tree hop count >= 0 if body_id is ancestor_body_id or a descendant of it, else -1.
// Strictly zero heap allocation and cycle-safe.
int BodySubtreeDepthDistance(const mjModel* model, int body_id, int ancestor_body_id) noexcept {
    if (model == nullptr || ancestor_body_id <= 0 || body_id <= 0 ||
        ancestor_body_id >= model->nbody || body_id >= model->nbody) {
        return -1;
    }
    int cur = body_id;
    for (int hops = 0; hops < model->nbody; ++hops) {
        if (cur == ancestor_body_id) {
            return hops;
        }
        const int parent = model->body_parentid[cur];
        if (parent <= 0 || parent == cur || parent >= model->nbody) {
            break;
        }
        cur = parent;
    }
    return -1;
}

} // namespace

void MuJoCoPhysicsWorld::EvaluateAttachmentPadsAfterStep(std::size_t environment_index,
                                                         double sim_dt_s) {
    if (attachment_pad_bindings_.empty() ||
        !batch_runtime_ ||
        environment_index >= env_attachment_pads_.size() ||
        environment_index >= env_dynamic_attachments_.size()) {
        return;
    }
    auto* model = static_cast<mjModel*>(ModelForEnvironment(environment_index));
    auto* data = static_cast<mjData*>(DataForEnvironment(environment_index));
    if (model == nullptr || data == nullptr) {
        return;
    }
    auto& pad_slots = env_attachment_pads_[environment_index];
    auto& dyn_slots = env_dynamic_attachments_[environment_index];
    const auto& cached = batch_runtime_->DynamicEqualityWrenches(static_cast<int>(environment_index));
    const auto& cached_contacts = batch_runtime_->Contacts(static_cast<int>(environment_index));
    const double current_time_s = static_cast<double>(data->time);

    // Pass 1 (hot path, zero heap allocs): resolve each pad's current world frame, attachment
    // liveness, and reset direct unilateral contact accumulators.
    for (std::size_t p = 0; p < pad_slots.size(); ++p) {
        const MuJoCoAttachmentPadBinding& binding = attachment_pad_bindings_[p];
        MuJoCoAttachmentPadRuntimeSlot& runtime_pad = pad_slots[p];
        runtime_pad.last_direct_contact_valid = false;
        runtime_pad.last_direct_contact_count = 0;
        runtime_pad.last_direct_contact_force_world.setZero();
        runtime_pad.last_direct_contact_torque_pad_origin_world.setZero();

        Vector3d pad_origin_world = Vector3d::Zero();
        Eigen::Matrix3d pad_rot_world = Eigen::Matrix3d::Identity();
        const bool frame_ok = ReadMuJoCoPadWorldFrame(
                model,
                data,
                binding.host_body_id,
                binding.pad_in_link_position,
                binding.pad_in_link_rotation,
                binding.pad_normal_local,
                &pad_origin_world,
                &pad_rot_world,
                nullptr);

        if (runtime_pad.attached) {
            const bool still_active =
                    runtime_pad.active_handle.IsValid() &&
                    runtime_pad.active_handle.slot < dyn_slots.size() &&
                    dyn_slots[runtime_pad.active_handle.slot].active &&
                    dyn_slots[runtime_pad.active_handle.slot].handle == runtime_pad.active_handle;
            if (!still_active) {
                runtime_pad.attached = false;
                runtime_pad.active_handle = {};
                runtime_pad.attached_body.robot_name.clear();
                runtime_pad.attached_body.link_name.clear();
                runtime_pad.attached_at_time_s = 0.0;
                runtime_pad.has_measured_pad_frame = false;
            }
        }

        if (frame_ok) {
            runtime_pad.has_measured_pad_frame = runtime_pad.attached;
            runtime_pad.last_pad_origin_world = pad_origin_world;
            runtime_pad.last_pad_rotation_world = pad_rot_world;
            if (runtime_pad.attached) {
                runtime_pad.last_direct_contact_valid = true;
            }
        } else {
            runtime_pad.has_measured_pad_frame = false;
        }
    }

    // Pass 2 (hot path, zero heap allocs): attribute each completed-step unilateral contact between
    // a pad's host subtree and its currently attached payload body to AT MOST ONE active pad.
    // Unique attribution order: (1) deepest host link subtree (smallest tree hop distance),
    // (2) nearest pad_origin_world to contact.pos, (3) lowest pad index (deterministic tie-break).
    for (std::size_t ci = 0; ci < cached_contacts.size(); ++ci) {
        const auto& ce = cached_contacts[ci];
        const int g1 = ce.value.geom[0];
        const int g2 = ce.value.geom[1];
        if (g1 < 0 || g1 >= model->ngeom || g2 < 0 || g2 >= model->ngeom) {
            continue;
        }
        const int b1 = model->geom_bodyid[g1];
        const int b2 = model->geom_bodyid[g2];
        if (b1 < 0 || b1 >= model->nbody || b2 < 0 || b2 >= model->nbody || b1 == b2) {
            continue;
        }

        const Vector3d c_pos(static_cast<double>(ce.value.pos[0]),
                             static_cast<double>(ce.value.pos[1]),
                             static_cast<double>(ce.value.pos[2]));
        const bool pos_finite = c_pos.allFinite();

        std::size_t best_p = pad_slots.size();
        int best_depth = model->nbody + 1;
        double best_dist2 = std::numeric_limits<double>::infinity();
        double best_sign = 0.0;

        for (std::size_t p = 0; p < pad_slots.size(); ++p) {
            MuJoCoAttachmentPadRuntimeSlot& runtime_pad = pad_slots[p];
            if (!runtime_pad.attached || !runtime_pad.has_measured_pad_frame) {
                continue;
            }
            const std::uint32_t slot = runtime_pad.active_handle.slot;
            if (slot >= dyn_slots.size() || !dyn_slots[slot].active || dyn_slots[slot].pending_first_step) {
                continue;
            }
            const int attached_bid = dyn_slots[slot].body_b_id;
            const int host_bid = attachment_pad_bindings_[p].host_body_id;
            if (attached_bid < 0 || attached_bid >= model->nbody ||
                host_bid <= 0 || host_bid >= model->nbody) {
                continue;
            }
            if (BodySubtreeDepthDistance(model, attached_bid, host_bid) >= 0) {
                continue;
            }

            int depth = -1;
            double sign = 0.0;
            if (b1 == attached_bid) {
                depth = BodySubtreeDepthDistance(model, b2, host_bid);
                sign = 1.0; // MuJoCo mj_contactForce is geom1(payload) ON geom2(host) == PayloadOnPad
            } else if (b2 == attached_bid) {
                depth = BodySubtreeDepthDistance(model, b1, host_bid);
                sign = -1.0; // Negate geom1(host) ON geom2(payload) -> PayloadOnPad
            }
            if (depth < 0) {
                continue;
            }

            if (!pos_finite) {
                runtime_pad.last_direct_contact_valid = false;
                continue;
            }

            const double dist2 = (c_pos - runtime_pad.last_pad_origin_world).squaredNorm();
            if (!std::isfinite(dist2)) {
                runtime_pad.last_direct_contact_valid = false;
                continue;
            }
            if (depth < best_depth || (depth == best_depth && dist2 < best_dist2)) {
                best_p = p;
                best_depth = depth;
                best_dist2 = dist2;
                best_sign = sign;
            }
        }

        if (best_p >= pad_slots.size() || !pos_finite) {
            continue;
        }
        MuJoCoAttachmentPadRuntimeSlot& winner = pad_slots[best_p];
        if (!winner.last_direct_contact_valid) {
            continue;
        }

        bool frame_and_force_finite = true;
        for (int k = 0; k < 9; ++k) {
            if (!std::isfinite(static_cast<double>(ce.value.frame[k]))) {
                frame_and_force_finite = false;
                break;
            }
        }
        for (int k = 0; k < 6 && frame_and_force_finite; ++k) {
            if (!std::isfinite(static_cast<double>(ce.force[k]))) {
                frame_and_force_finite = false;
                break;
            }
        }
        if (!frame_and_force_finite) {
            winner.last_direct_contact_valid = false;
            continue;
        }

        const Vector3d fx(static_cast<double>(ce.value.frame[0]),
                          static_cast<double>(ce.value.frame[1]),
                          static_cast<double>(ce.value.frame[2]));
        const Vector3d fy(static_cast<double>(ce.value.frame[3]),
                          static_cast<double>(ce.value.frame[4]),
                          static_cast<double>(ce.value.frame[5]));
        const Vector3d fz(static_cast<double>(ce.value.frame[6]),
                          static_cast<double>(ce.value.frame[7]),
                          static_cast<double>(ce.value.frame[8]));
        const Vector3d fc_world = best_sign * (fx * static_cast<double>(ce.force[0]) +
                                               fy * static_cast<double>(ce.force[1]) +
                                               fz * static_cast<double>(ce.force[2]));
        const Vector3d tc_world = best_sign * (fx * static_cast<double>(ce.force[3]) +
                                               fy * static_cast<double>(ce.force[4]) +
                                               fz * static_cast<double>(ce.force[5]));
        const Vector3d lever = c_pos - winner.last_pad_origin_world;
        const Vector3d total_tc_world = tc_world + lever.cross(fc_world);
        if (!fc_world.allFinite() || !total_tc_world.allFinite()) {
            winner.last_direct_contact_valid = false;
            continue;
        }
        winner.last_direct_contact_force_world += fc_world;
        winner.last_direct_contact_torque_pad_origin_world += total_tc_world;
        ++winner.last_direct_contact_count;
    }

    // Pass 3 (hot path, zero heap allocs): decompose constraint wrench, attach direct/combined
    // contact wrenches, and evaluate overload strictly on the pure constraint wrench.
    for (std::size_t p = 0; p < pad_slots.size(); ++p) {
        const MuJoCoAttachmentPadBinding& binding = attachment_pad_bindings_[p];
        MuJoCoAttachmentPadRuntimeSlot& runtime_pad = pad_slots[p];
        const bool frame_ok =
                runtime_pad.attached ? runtime_pad.has_measured_pad_frame
                                     : ReadMuJoCoPadWorldFrame(model,
                                                               data,
                                                               binding.host_body_id,
                                                               binding.pad_in_link_position,
                                                               binding.pad_in_link_rotation,
                                                               binding.pad_normal_local,
                                                               &runtime_pad.last_pad_origin_world,
                                                               &runtime_pad.last_pad_rotation_world,
                                                               nullptr);
        const Vector3d pad_origin_world = runtime_pad.last_pad_origin_world;
        const Eigen::Matrix3d pad_rot_world = runtime_pad.last_pad_rotation_world;

        if (!runtime_pad.attached) {
            runtime_pad.has_measured_pad_frame = false;
            if (runtime_pad.overload.observation_fault_active) {
                runtime_pad.wrench = DecomposeAttachmentPadWrench(
                        binding.constraint_type,
                        AttachmentWrenchValidity::Invalid,
                        runtime_pad.overload.observation_fault_reason,
                        current_time_s,
                        frame_ok ? pad_origin_world : Vector3d::Zero(),
                        frame_ok ? pad_rot_world : Eigen::Matrix3d::Identity(),
                        binding.pad_normal_local,
                        Vector3d::Zero(),
                        Vector3d::Zero(),
                        Vector3d::Zero());
            } else if (frame_ok) {
                runtime_pad.wrench = DecomposeAttachmentPadWrench(
                        binding.constraint_type,
                        AttachmentWrenchValidity::Unattached,
                        AttachmentWrenchInvalidReason::None,
                        current_time_s,
                        pad_origin_world,
                        pad_rot_world,
                        binding.pad_normal_local,
                        Vector3d::Zero(),
                        Vector3d::Zero(),
                        Vector3d::Zero());
            } else {
                runtime_pad.wrench = {};
                runtime_pad.wrench.constraint_type = binding.constraint_type;
                runtime_pad.wrench.wrench_validity = AttachmentWrenchValidity::Invalid;
                runtime_pad.wrench.invalid_reason = AttachmentWrenchInvalidReason::InvalidBodyFrame;
                runtime_pad.wrench.measured_time_s = current_time_s;
            }
            EvaluateAttachmentPadOverloadStep(
                    false,
                    runtime_pad.wrench,
                    binding.overload_limits,
                    sim_dt_s,
                    current_time_s,
                    runtime_pad.overload);
            continue;
        }

        const std::uint32_t slot = runtime_pad.active_handle.slot;
        MuJoCoDynamicAttachmentSlot& dyn_slot = dyn_slots[slot];
        if (slot >= cached.size()) {
            runtime_pad.has_measured_pad_frame = false;
            runtime_pad.last_direct_contact_valid = false;
            runtime_pad.wrench = {};
            runtime_pad.wrench.constraint_type = dyn_slot.type;
            runtime_pad.wrench.wrench_validity = AttachmentWrenchValidity::Invalid;
            runtime_pad.wrench.invalid_reason = AttachmentWrenchInvalidReason::MissingEqualityRows;
            runtime_pad.wrench.measured_time_s = current_time_s;
            EvaluateAttachmentPadOverloadStep(
                    true,
                    runtime_pad.wrench,
                    binding.overload_limits,
                    sim_dt_s,
                    current_time_s,
                    runtime_pad.overload);
            continue;
        }

        const auto& w = cached[slot];
        if (!frame_ok) {
            runtime_pad.has_measured_pad_frame = false;
            runtime_pad.last_direct_contact_valid = false;
            runtime_pad.wrench = {};
            runtime_pad.wrench.constraint_type = dyn_slot.type;
            runtime_pad.wrench.wrench_validity = AttachmentWrenchValidity::Invalid;
            runtime_pad.wrench.invalid_reason = AttachmentWrenchInvalidReason::InvalidBodyFrame;
            runtime_pad.wrench.measured_time_s = w.measured_time_s;
            EvaluateAttachmentPadOverloadStep(
                    true,
                    runtime_pad.wrench,
                    binding.overload_limits,
                    sim_dt_s,
                    current_time_s,
                    runtime_pad.overload);
            continue;
        }

        AttachmentWrenchValidity source_validity =
                w.valid ? AttachmentWrenchValidity::Valid : AttachmentWrenchValidity::Invalid;
        AttachmentWrenchInvalidReason source_reason =
                static_cast<AttachmentWrenchInvalidReason>(w.invalid_reason);
        if (runtime_pad.overload.observation_fault_active) {
            source_validity = AttachmentWrenchValidity::Invalid;
            source_reason = runtime_pad.overload.observation_fault_reason !=
                                            AttachmentWrenchInvalidReason::None
                                    ? runtime_pad.overload.observation_fault_reason
                                    : AttachmentWrenchInvalidReason::MissingEqualityRows;
        }

        runtime_pad.wrench = DecomposeAttachmentPadWrench(
                dyn_slot.type,
                source_validity,
                source_reason,
                w.measured_time_s,
                pad_origin_world,
                pad_rot_world,
                binding.pad_normal_local,
                Vector3d(w.anchor_a_world[0], w.anchor_a_world[1], w.anchor_a_world[2]),
                Vector3d(w.force_world[0], w.force_world[1], w.force_world[2]),
                Vector3d(w.torque_world[0], w.torque_world[1], w.torque_world[2]));

        ApplyAttachmentPadDirectContactWrench(
                runtime_pad.wrench,
                pad_rot_world,
                runtime_pad.last_direct_contact_count,
                runtime_pad.last_direct_contact_force_world,
                runtime_pad.last_direct_contact_torque_pad_origin_world,
                runtime_pad.last_direct_contact_valid);

        const bool should_break = EvaluateAttachmentPadOverloadStep(
                true,
                runtime_pad.wrench,
                binding.overload_limits,
                sim_dt_s,
                current_time_s,
                runtime_pad.overload);

        if (should_break) {
            // Physically release the underlying MuJoCo equality constraint in-place (zero alloc).
            ResetDynamicAttachmentSlotInMuJoCo(environment_index, slot);
            dyn_slot.active = false;
            dyn_slot.pending_first_step = false;
            dyn_slot.handle = {};
            dyn_slot.body_a_id = -1;
            dyn_slot.body_b_id = -1;
            dyn_slot.attachment_id.clear();
            dyn_slot.body_a.robot_name.clear();
            dyn_slot.body_a.link_name.clear();
            dyn_slot.body_b.robot_name.clear();
            dyn_slot.body_b.link_name.clear();
            dyn_slot.attached_at_time_s = 0.0;

            runtime_pad.attached = false;
            runtime_pad.active_handle = {};
            runtime_pad.attached_body.robot_name.clear();
            runtime_pad.attached_body.link_name.clear();
            runtime_pad.attached_at_time_s = 0.0;
            runtime_pad.has_measured_pad_frame = false;
            runtime_pad.last_direct_contact_valid = false;
            runtime_pad.last_direct_contact_count = 0;
            runtime_pad.last_direct_contact_force_world.setZero();
            runtime_pad.last_direct_contact_torque_pad_origin_world.setZero();
            runtime_pad.wrench = DecomposeAttachmentPadWrench(
                    binding.constraint_type,
                    AttachmentWrenchValidity::Unattached,
                    AttachmentWrenchInvalidReason::None,
                    current_time_s,
                    pad_origin_world,
                    pad_rot_world,
                    binding.pad_normal_local,
                    Vector3d::Zero(),
                    Vector3d::Zero(),
                    Vector3d::Zero());
        }
    }
}

void MuJoCoPhysicsWorld::SyncAttachmentPadStatesFromMuJoCo(std::size_t environment_index) {
    if (attachment_pad_bindings_.empty() ||
        environment_index >= env_attachment_pads_.size() ||
        environment_index >= env_dynamic_attachments_.size()) {
        return;
    }
    auto* model = static_cast<mjModel*>(ModelForEnvironment(environment_index));
    auto* data = static_cast<mjData*>(DataForEnvironment(environment_index));
    auto& pad_slots = env_attachment_pads_[environment_index];
    const auto& dyn_slots = env_dynamic_attachments_[environment_index];
    PhysicsSceneState& state = EnvironmentState(environment_index);
    if (state.attachment_pads.size() != pad_slots.size()) {
        InitializeAttachmentPadStatesForEnvironment(environment_index);
    }
    const double current_time_s = data != nullptr ? static_cast<double>(data->time) : 0.0;
    // Hot path: strictly in-place checks/updates on pre-allocated entries (zero heap allocs).
    for (std::size_t p = 0; p < pad_slots.size(); ++p) {
        const MuJoCoAttachmentPadBinding& binding = attachment_pad_bindings_[p];
        MuJoCoAttachmentPadRuntimeSlot& runtime_pad = pad_slots[p];
        AttachmentPadState& pub = state.attachment_pads[p];
        if (runtime_pad.attached) {
            const bool still_active =
                    runtime_pad.active_handle.IsValid() &&
                    runtime_pad.active_handle.slot < dyn_slots.size() &&
                    dyn_slots[runtime_pad.active_handle.slot].active &&
                    dyn_slots[runtime_pad.active_handle.slot].handle == runtime_pad.active_handle;
            if (!still_active) {
                runtime_pad.attached = false;
                runtime_pad.active_handle = {};
                runtime_pad.attached_body.robot_name.clear();
                runtime_pad.attached_body.link_name.clear();
                runtime_pad.attached_at_time_s = 0.0;
                runtime_pad.has_measured_pad_frame = false;
                runtime_pad.last_direct_contact_valid = false;
                runtime_pad.last_direct_contact_count = 0;
                runtime_pad.last_direct_contact_force_world.setZero();
                runtime_pad.last_direct_contact_torque_pad_origin_world.setZero();
            }
        }
        if (pub.attached != runtime_pad.attached || pub.active_handle != runtime_pad.active_handle) {
            pub.attached = runtime_pad.attached;
            pub.active_handle = runtime_pad.active_handle;
            pub.attached_at_time_s = runtime_pad.attached_at_time_s;
            if (!runtime_pad.attached) {
                pub.attached_body.robot_name.clear();
                pub.attached_body.link_name.clear();
            }
        }

        if (!runtime_pad.attached) {
            runtime_pad.has_measured_pad_frame = false;
            runtime_pad.last_direct_contact_valid = false;
            runtime_pad.last_direct_contact_count = 0;
            runtime_pad.last_direct_contact_force_world.setZero();
            runtime_pad.last_direct_contact_torque_pad_origin_world.setZero();
            Vector3d pad_origin_world = Vector3d::Zero();
            Eigen::Matrix3d pad_rot_world = Eigen::Matrix3d::Identity();
            const bool frame_ok = ReadMuJoCoPadWorldFrame(
                    model,
                    data,
                    binding.host_body_id,
                    binding.pad_in_link_position,
                    binding.pad_in_link_rotation,
                    binding.pad_normal_local,
                    &pad_origin_world,
                    &pad_rot_world,
                    nullptr);
            if (runtime_pad.overload.observation_fault_active) {
                runtime_pad.wrench = DecomposeAttachmentPadWrench(
                        binding.constraint_type,
                        AttachmentWrenchValidity::Invalid,
                        runtime_pad.overload.observation_fault_reason,
                        current_time_s,
                        frame_ok ? pad_origin_world : Vector3d::Zero(),
                        frame_ok ? pad_rot_world : Eigen::Matrix3d::Identity(),
                        binding.pad_normal_local,
                        Vector3d::Zero(),
                        Vector3d::Zero(),
                        Vector3d::Zero());
            } else if (frame_ok) {
                runtime_pad.wrench = DecomposeAttachmentPadWrench(
                        binding.constraint_type,
                        AttachmentWrenchValidity::Unattached,
                        AttachmentWrenchInvalidReason::None,
                        current_time_s,
                        pad_origin_world,
                        pad_rot_world,
                        binding.pad_normal_local,
                        Vector3d::Zero(),
                        Vector3d::Zero(),
                        Vector3d::Zero());
            } else {
                runtime_pad.wrench = {};
                runtime_pad.wrench.constraint_type = binding.constraint_type;
                runtime_pad.wrench.wrench_validity = AttachmentWrenchValidity::Invalid;
                runtime_pad.wrench.invalid_reason = AttachmentWrenchInvalidReason::InvalidBodyFrame;
                runtime_pad.wrench.measured_time_s = current_time_s;
            }
            if (runtime_pad.overload.observation_fault_active || !frame_ok) {
                runtime_pad.overload.status = AttachmentPadLoadStatus::InvalidObservation;
                runtime_pad.overload.overload_elapsed_s = 0.0;
                ClearAttachmentPadOverloadFlags(runtime_pad.overload);
            } else if (runtime_pad.overload.status != AttachmentPadLoadStatus::BrokenOverload) {
                runtime_pad.overload.status = AttachmentPadLoadStatus::Unattached;
            }
            pub.wrench = runtime_pad.wrench;
            pub.overload = runtime_pad.overload;
            continue;
        }

        const std::uint32_t slot = runtime_pad.active_handle.slot;
        const MuJoCoDynamicAttachmentSlot& dyn_slot = dyn_slots[slot];
        if (dyn_slot.pending_first_step) {
            runtime_pad.has_measured_pad_frame = false;
            runtime_pad.last_direct_contact_valid = false;
            runtime_pad.last_direct_contact_count = 0;
            runtime_pad.last_direct_contact_force_world.setZero();
            runtime_pad.last_direct_contact_torque_pad_origin_world.setZero();
            Vector3d pad_origin_world = Vector3d::Zero();
            Eigen::Matrix3d pad_rot_world = Eigen::Matrix3d::Identity();
            const Vector3d anchor_a_world =
                    slot < state.dynamic_attachments.size()
                            ? state.dynamic_attachments[slot].anchor_a_world
                            : Vector3d::Zero();
            const bool frame_ok = ReadMuJoCoPadWorldFrame(
                    model,
                    data,
                    binding.host_body_id,
                    binding.pad_in_link_position,
                    binding.pad_in_link_rotation,
                    binding.pad_normal_local,
                    &pad_origin_world,
                    &pad_rot_world,
                    nullptr);
            if (runtime_pad.overload.observation_fault_active) {
                runtime_pad.wrench = DecomposeAttachmentPadWrench(
                        dyn_slot.type,
                        AttachmentWrenchValidity::Invalid,
                        runtime_pad.overload.observation_fault_reason,
                        current_time_s,
                        frame_ok ? pad_origin_world : Vector3d::Zero(),
                        frame_ok ? pad_rot_world : Eigen::Matrix3d::Identity(),
                        binding.pad_normal_local,
                        anchor_a_world,
                        Vector3d::Zero(),
                        Vector3d::Zero());
                runtime_pad.overload.status = AttachmentPadLoadStatus::InvalidObservation;
            } else if (frame_ok) {
                runtime_pad.wrench = DecomposeAttachmentPadWrench(
                        dyn_slot.type,
                        AttachmentWrenchValidity::PendingFirstStep,
                        AttachmentWrenchInvalidReason::None,
                        current_time_s,
                        pad_origin_world,
                        pad_rot_world,
                        binding.pad_normal_local,
                        anchor_a_world,
                        Vector3d::Zero(),
                        Vector3d::Zero());
                runtime_pad.overload.status = AttachmentPadLoadStatus::PendingFirstStep;
            } else {
                runtime_pad.wrench = {};
                runtime_pad.wrench.constraint_type = dyn_slot.type;
                runtime_pad.wrench.wrench_validity = AttachmentWrenchValidity::Invalid;
                runtime_pad.wrench.invalid_reason = AttachmentWrenchInvalidReason::InvalidBodyFrame;
                runtime_pad.wrench.measured_time_s = current_time_s;
                runtime_pad.overload.status = AttachmentPadLoadStatus::InvalidObservation;
            }
        } else if (!runtime_pad.has_measured_pad_frame &&
                   slot < state.dynamic_attachments.size()) {
            const DynamicAttachmentState& dyn_pub = state.dynamic_attachments[slot];
            Vector3d pad_origin_world = Vector3d::Zero();
            Eigen::Matrix3d pad_rot_world = Eigen::Matrix3d::Identity();
            if (ReadMuJoCoPadWorldFrame(model,
                                        data,
                                        binding.host_body_id,
                                        binding.pad_in_link_position,
                                        binding.pad_in_link_rotation,
                                        binding.pad_normal_local,
                                        &pad_origin_world,
                                        &pad_rot_world,
                                        nullptr)) {
                runtime_pad.has_measured_pad_frame = true;
                runtime_pad.last_pad_origin_world = pad_origin_world;
                runtime_pad.last_pad_rotation_world = pad_rot_world;
                const AttachmentWrenchValidity eff_validity =
                        runtime_pad.overload.observation_fault_active
                                ? AttachmentWrenchValidity::Invalid
                                : dyn_pub.wrench_validity;
                const AttachmentWrenchInvalidReason eff_reason =
                        runtime_pad.overload.observation_fault_active
                                ? runtime_pad.overload.observation_fault_reason
                                : dyn_pub.invalid_reason;
                runtime_pad.wrench = DecomposeAttachmentPadWrench(
                        dyn_slot.type,
                        eff_validity,
                        eff_reason,
                        dyn_pub.measured_time_s,
                        pad_origin_world,
                        pad_rot_world,
                        binding.pad_normal_local,
                        dyn_pub.anchor_a_world,
                        dyn_pub.force_world,
                        dyn_pub.torque_world);
                if (runtime_pad.last_direct_contact_valid) {
                    ApplyAttachmentPadDirectContactWrench(
                            runtime_pad.wrench,
                            pad_rot_world,
                            runtime_pad.last_direct_contact_count,
                            runtime_pad.last_direct_contact_force_world,
                            runtime_pad.last_direct_contact_torque_pad_origin_world,
                            true);
                }
                EvaluateAttachmentPadOverloadStep(
                        true,
                        runtime_pad.wrench,
                        binding.overload_limits,
                        0.0,
                        current_time_s,
                        runtime_pad.overload);
            } else {
                runtime_pad.wrench = {};
                runtime_pad.wrench.constraint_type = dyn_slot.type;
                runtime_pad.wrench.wrench_validity = AttachmentWrenchValidity::Invalid;
                runtime_pad.wrench.invalid_reason = AttachmentWrenchInvalidReason::InvalidBodyFrame;
                runtime_pad.wrench.measured_time_s = dyn_pub.measured_time_s;
                runtime_pad.overload.status = AttachmentPadLoadStatus::InvalidObservation;
            }
        }
        pub.wrench = runtime_pad.wrench;
        pub.overload = runtime_pad.overload;
    }
}

void MuJoCoPhysicsWorld::NotifyDynamicAttachmentReleasedOrCleared(
        std::size_t environment_index,
        DynamicAttachmentHandle released_handle) {
    if (environment_index >= env_attachment_pads_.size()) {
        return;
    }
    auto& pad_slots = env_attachment_pads_[environment_index];
    PhysicsSceneState& state = EnvironmentState(environment_index);
    for (std::size_t p = 0; p < pad_slots.size(); ++p) {
        auto& runtime_pad = pad_slots[p];
        if (!runtime_pad.attached) {
            continue;
        }
        if (!released_handle.IsValid() || runtime_pad.active_handle == released_handle) {
            const MuJoCoAttachmentPadBinding& binding = attachment_pad_bindings_[p];
            runtime_pad.attached = false;
            runtime_pad.active_handle = {};
            runtime_pad.attached_body.robot_name.clear();
            runtime_pad.attached_body.link_name.clear();
            runtime_pad.attached_at_time_s = 0.0;
            runtime_pad.has_measured_pad_frame = false;
            runtime_pad.last_direct_contact_valid = false;
            runtime_pad.last_direct_contact_count = 0;
            runtime_pad.last_direct_contact_force_world.setZero();
            runtime_pad.last_direct_contact_torque_pad_origin_world.setZero();
            runtime_pad.wrench = {};
            runtime_pad.wrench.constraint_type = binding.constraint_type;
            runtime_pad.wrench.wrench_validity =
                    runtime_pad.overload.observation_fault_active
                            ? AttachmentWrenchValidity::Invalid
                            : AttachmentWrenchValidity::Unattached;
            runtime_pad.wrench.invalid_reason =
                    runtime_pad.overload.observation_fault_active
                            ? runtime_pad.overload.observation_fault_reason
                            : AttachmentWrenchInvalidReason::None;
            runtime_pad.overload.status =
                    runtime_pad.overload.observation_fault_active
                            ? AttachmentPadLoadStatus::InvalidObservation
                            : AttachmentPadLoadStatus::Unattached;
            runtime_pad.overload.overload_elapsed_s = 0.0;
            ClearAttachmentPadOverloadFlags(runtime_pad.overload);
            if (p < state.attachment_pads.size()) {
                auto& pub = state.attachment_pads[p];
                pub.attached = false;
                pub.active_handle = {};
                pub.attached_body.robot_name.clear();
                pub.attached_body.link_name.clear();
                pub.attached_at_time_s = 0.0;
                pub.wrench = runtime_pad.wrench;
                pub.overload = runtime_pad.overload;
            }
        }
    }
}

void MuJoCoPhysicsWorld::NotifyDynamicAttachmentRebound(
        std::size_t environment_index,
        DynamicAttachmentHandle old_handle,
        DynamicAttachmentHandle new_handle,
        const DynamicAttachmentSpec& spec,
        double attached_at_time_s) {
    if (environment_index >= env_attachment_pads_.size()) {
        return;
    }
    auto& pad_slots = env_attachment_pads_[environment_index];
    PhysicsSceneState& state = EnvironmentState(environment_index);
    for (std::size_t p = 0; p < pad_slots.size(); ++p) {
        auto& runtime_pad = pad_slots[p];
        if (!runtime_pad.attached || runtime_pad.active_handle != old_handle) {
            continue;
        }
        const MuJoCoAttachmentPadBinding& binding = attachment_pad_bindings_[p];
        const bool same_host_link = !spec.body_a.IsWorld() &&
                                    spec.body_a.robot_name == binding.robot_name &&
                                    spec.body_a.link_name == binding.host_link_name;
        if (same_host_link) {
            runtime_pad.active_handle = new_handle;
            runtime_pad.attached_body = spec.body_b;
            runtime_pad.attached_at_time_s = attached_at_time_s;
            runtime_pad.has_measured_pad_frame = false;
            runtime_pad.last_direct_contact_valid = false;
            runtime_pad.last_direct_contact_count = 0;
            runtime_pad.last_direct_contact_force_world.setZero();
            runtime_pad.last_direct_contact_torque_pad_origin_world.setZero();
            runtime_pad.wrench = {};
            runtime_pad.wrench.constraint_type = spec.type;
            runtime_pad.wrench.wrench_validity =
                    runtime_pad.overload.observation_fault_active
                            ? AttachmentWrenchValidity::Invalid
                            : AttachmentWrenchValidity::PendingFirstStep;
            runtime_pad.wrench.invalid_reason =
                    runtime_pad.overload.observation_fault_active
                            ? runtime_pad.overload.observation_fault_reason
                            : AttachmentWrenchInvalidReason::None;
            runtime_pad.wrench.measured_time_s = attached_at_time_s;
            runtime_pad.overload.status =
                    runtime_pad.overload.observation_fault_active
                            ? AttachmentPadLoadStatus::InvalidObservation
                            : AttachmentPadLoadStatus::PendingFirstStep;
            runtime_pad.overload.overload_elapsed_s = 0.0;
            ClearAttachmentPadOverloadFlags(runtime_pad.overload);
        } else {
            runtime_pad.attached = false;
            runtime_pad.active_handle = {};
            runtime_pad.attached_body.robot_name.clear();
            runtime_pad.attached_body.link_name.clear();
            runtime_pad.attached_at_time_s = 0.0;
            runtime_pad.has_measured_pad_frame = false;
            runtime_pad.last_direct_contact_valid = false;
            runtime_pad.last_direct_contact_count = 0;
            runtime_pad.last_direct_contact_force_world.setZero();
            runtime_pad.last_direct_contact_torque_pad_origin_world.setZero();
            runtime_pad.wrench = {};
            runtime_pad.wrench.constraint_type = binding.constraint_type;
            runtime_pad.wrench.wrench_validity =
                    runtime_pad.overload.observation_fault_active
                            ? AttachmentWrenchValidity::Invalid
                            : AttachmentWrenchValidity::Unattached;
            runtime_pad.wrench.invalid_reason =
                    runtime_pad.overload.observation_fault_active
                            ? runtime_pad.overload.observation_fault_reason
                            : AttachmentWrenchInvalidReason::None;
            runtime_pad.overload.status =
                    runtime_pad.overload.observation_fault_active
                            ? AttachmentPadLoadStatus::InvalidObservation
                            : AttachmentPadLoadStatus::Unattached;
            runtime_pad.overload.overload_elapsed_s = 0.0;
            ClearAttachmentPadOverloadFlags(runtime_pad.overload);
        }
        if (p < state.attachment_pads.size()) {
            auto& pub = state.attachment_pads[p];
            pub.attached = runtime_pad.attached;
            pub.active_handle = runtime_pad.active_handle;
            pub.attached_body = runtime_pad.attached_body;
            pub.attached_at_time_s = runtime_pad.attached_at_time_s;
            pub.wrench = runtime_pad.wrench;
            pub.overload = runtime_pad.overload;
        }
    }
}

std::optional<std::size_t> MuJoCoPhysicsWorld::FindAttachmentPadBindingIndex(
        const AttachmentPadRef& pad) const {
    for (std::size_t i = 0; i < attachment_pad_bindings_.size(); ++i) {
        if (attachment_pad_bindings_[i].robot_name == pad.robot_name &&
            attachment_pad_bindings_[i].pad_name == pad.pad_name) {
            return i;
        }
    }
    return std::nullopt;
}

AttachmentPadEngagementResult MuJoCoPhysicsWorld::QueryAttachmentPadEngagement(
        const AttachmentPadRef& pad,
        const AttachmentPadContactOptions& options,
        std::size_t environment_index) const {
    AttachmentPadEngagementResult result;
    result.pad = pad;

    if (!available_ || model_ == nullptr || !batch_runtime_) {
        result.reject_reason = AttachmentPadRejectReason::UnsupportedBackend;
        result.message = "MuJoCo world has not been built.";
        return result;
    }
    if (!IsEnvironmentIndexValid(environment_index) ||
        environment_index >= env_attachment_pads_.size() ||
        environment_index >= env_dynamic_attachments_.size()) {
        result.reject_reason = AttachmentPadRejectReason::InvalidEnvironment;
        result.message = fmt::format("Environment index {} is out of range.", environment_index);
        return result;
    }

    const std::optional<std::size_t> pad_idx_opt = FindAttachmentPadBindingIndex(pad);
    if (!pad_idx_opt.has_value() || *pad_idx_opt >= attachment_pad_bindings_.size()) {
        result.reject_reason = AttachmentPadRejectReason::PadNotFound;
        result.message = fmt::format(
                "AttachmentPad3D '{}::{}' was not found in compiled physics scene.",
                pad.robot_name,
                pad.pad_name);
        return result;
    }
    const std::size_t pad_idx = *pad_idx_opt;
    const MuJoCoAttachmentPadBinding& binding = attachment_pad_bindings_[pad_idx];
    result.mechanism = binding.mechanism;
    result.constraint_type = binding.constraint_type;
    result.enabled = binding.enabled;
    result.min_engaged_points = binding.min_engaged_points;

    const MuJoCoAttachmentPadRuntimeSlot& runtime_pad = env_attachment_pads_[environment_index][pad_idx];
    const auto& dyn_slots = env_dynamic_attachments_[environment_index];
    const bool is_attached =
            runtime_pad.attached &&
            runtime_pad.active_handle.IsValid() &&
            runtime_pad.active_handle.slot < dyn_slots.size() &&
            dyn_slots[runtime_pad.active_handle.slot].active &&
            dyn_slots[runtime_pad.active_handle.slot].handle == runtime_pad.active_handle;
    result.already_attached = is_attached;
    if (is_attached) {
        result.active_handle = runtime_pad.active_handle;
    }

    mujoco_detail::MuJoCoBatch::Lease runtime_access(
            batch_runtime_.get(), static_cast<int>(environment_index));
    auto* model = static_cast<mjModel*>(ModelForEnvironment(environment_index));
    auto* data = static_cast<mjData*>(DataForEnvironment(environment_index));
    if (model == nullptr || data == nullptr) {
        result.reject_reason = AttachmentPadRejectReason::UnsupportedBackend;
        result.message = "MuJoCo environment model or data is unavailable.";
        return result;
    }

    if (binding.host_body_id <= 0 || binding.host_body_id >= model->nbody) {
        result.reject_reason = AttachmentPadRejectReason::InvalidPadFrame;
        result.message = fmt::format(
                "AttachmentPad3D '{}::{}' has invalid host MuJoCo body id {}.",
                binding.robot_name,
                binding.pad_name,
                binding.host_body_id);
        return result;
    }

    const mjtNum* host_xpos = data->xpos + 3 * binding.host_body_id;
    const mjtNum* host_xmat = data->xmat + 9 * binding.host_body_id;
    Eigen::Matrix3d rot_world_link;
    rot_world_link << host_xmat[0], host_xmat[1], host_xmat[2],
            host_xmat[3], host_xmat[4], host_xmat[5],
            host_xmat[6], host_xmat[7], host_xmat[8];
    const Vector3d pos_world_link(host_xpos[0], host_xpos[1], host_xpos[2]);
    if (!pos_world_link.allFinite() || !rot_world_link.allFinite()) {
        result.reject_reason = AttachmentPadRejectReason::InvalidPadFrame;
        result.message = fmt::format(
                "AttachmentPad3D '{}::{}' host link frame is non-finite.",
                binding.robot_name,
                binding.pad_name);
        return result;
    }

    const Eigen::Matrix3d rot_world_pad =
            rot_world_link * binding.pad_in_link_rotation.toRotationMatrix();
    const Vector3d pad_origin_world = pos_world_link + rot_world_link * binding.pad_in_link_position;
    Vector3d pad_normal_world = rot_world_pad * binding.pad_normal_local;
    if (!pad_origin_world.allFinite() || !pad_normal_world.allFinite() ||
        pad_normal_world.squaredNorm() <= 1.0e-18) {
        result.reject_reason = AttachmentPadRejectReason::InvalidPadFrame;
        result.message = fmt::format(
                "AttachmentPad3D '{}::{}' world pad pose or normal is degenerate.",
                binding.robot_name,
                binding.pad_name);
        return result;
    }
    pad_normal_world.normalize();
    result.pad_origin_world = pad_origin_world;
    result.pad_normal_world = pad_normal_world;

    if (!binding.enabled) {
        result.reject_reason = AttachmentPadRejectReason::PadDisabled;
        result.message = fmt::format(
                "AttachmentPad3D '{}::{}' is disabled.",
                binding.robot_name,
                binding.pad_name);
        return result;
    }
    if (binding.mechanism != AttachmentPadMechanism::Vacuum) {
        result.reject_reason = AttachmentPadRejectReason::UnsupportedMechanism;
        result.message = fmt::format(
                "AttachmentPad3D '{}::{}' uses mechanism 'Magnetic', which is not yet implemented "
                "(only 'Vacuum' is currently supported).",
                binding.robot_name,
                binding.pad_name);
        return result;
    }
    if (is_attached) {
        result.reject_reason = AttachmentPadRejectReason::AlreadyAttached;
        result.message = fmt::format(
                "AttachmentPad3D '{}::{}' is already attached (slot {}, generation {}).",
                binding.robot_name,
                binding.pad_name,
                runtime_pad.active_handle.slot,
                runtime_pad.active_handle.generation);
        return result;
    }
    if (runtime_pad.overload.observation_fault_active) {
        result.reject_reason = AttachmentPadRejectReason::InvalidObservation;
        result.message = fmt::format(
                "AttachmentPad3D '{}::{}' observation channel is faulted ({}); new attachment is blocked.",
                binding.robot_name,
                binding.pad_name,
                AttachmentWrenchInvalidReasonToString(runtime_pad.overload.observation_fault_reason));
        return result;
    }
    if (binding.contact_point_offsets.empty() ||
        binding.min_engaged_points == 0 ||
        !std::isfinite(binding.engagement_distance) ||
        binding.engagement_distance <= 0.0) {
        result.reject_reason = AttachmentPadRejectReason::NoContactPoints;
        result.message = fmt::format(
                "AttachmentPad3D '{}::{}' has no valid contact points or engagement distance.",
                binding.robot_name,
                binding.pad_name);
        return result;
    }

    constexpr double kRadToDeg = 180.0 / 3.14159265358979323846;
    const double engagement_dist = binding.engagement_distance;
    const double backoff = std::min(0.005, 0.5 * engagement_dist);
    const double max_ray_dist = backoff + engagement_dist;

    auto resolve_body_ref = [&](int body_id, DynamicAttachmentBodyRef* out_ref) -> bool {
        if (body_id == 0) {
            *out_ref = DynamicAttachmentBodyRef::World();
            return true;
        }
        if (body_id < 0 || static_cast<std::size_t>(body_id) >= body_id_to_link_binding_.size()) {
            return false;
        }
        const int link_bind_idx = body_id_to_link_binding_[static_cast<std::size_t>(body_id)];
        if (link_bind_idx < 0 || static_cast<std::size_t>(link_bind_idx) >= link_bindings_.size()) {
            return false;
        }
        const MuJoCoLinkBinding& lb = link_bindings_[static_cast<std::size_t>(link_bind_idx)];
        if (lb.robot_index >= scene_snapshot_.robots.size() ||
            lb.link_index >= scene_snapshot_.robots[lb.robot_index].links.size()) {
            return false;
        }
        out_ref->robot_name = scene_snapshot_.robots[lb.robot_index].name;
        out_ref->link_name = scene_snapshot_.robots[lb.robot_index].links[lb.link_index].name;
        return true;
    };

    auto is_same_robot_body = [&](int body_id) -> bool {
        if (body_id <= 0 || static_cast<std::size_t>(body_id) >= body_id_to_link_binding_.size()) {
            return false;
        }
        const int link_bind_idx = body_id_to_link_binding_[static_cast<std::size_t>(body_id)];
        if (link_bind_idx < 0 || static_cast<std::size_t>(link_bind_idx) >= link_bindings_.size()) {
            return false;
        }
        return link_bindings_[static_cast<std::size_t>(link_bind_idx)].robot_index ==
               binding.robot_index;
    };

    struct CandidateAcc {
        int body_id{-1};
        DynamicAttachmentBodyRef body_ref;
        std::uint32_t count{0};
        double sum_abs_dist{0.0};
        double sum_signed_dist{0.0};
        double max_angle_deg{0.0};
    };
    std::vector<CandidateAcc> candidates;
    bool saw_target_filter_mismatch = false;

    result.samples.reserve(binding.contact_point_offsets.size());
    const mjtNum ray_vec[3] = {pad_normal_world.x(), pad_normal_world.y(), pad_normal_world.z()};

    for (std::size_t i = 0; i < binding.contact_point_offsets.size(); ++i) {
        AttachmentPadContactSample sample;
        sample.point_index = static_cast<std::uint32_t>(i);
        sample.sample_origin_world =
                pad_origin_world + rot_world_pad * binding.contact_point_offsets[i];
        const Vector3d ray_origin = sample.sample_origin_world - backoff * pad_normal_world;
        const mjtNum ray_pnt[3] = {ray_origin.x(), ray_origin.y(), ray_origin.z()};

        double best_t = std::numeric_limits<double>::infinity();
        int best_geom = -1;
        Vector3d best_nrm = Vector3d::Zero();

        for (int g = 0; g < model->ngeom; ++g) {
            if (model->geom_contype[g] == 0 && model->geom_conaffinity[g] == 0) {
                continue;
            }
            const int body_id = model->geom_bodyid[g];
            if (body_id == binding.host_body_id) {
                continue;
            }

            const int geom_type = model->geom_type[g];
            if (geom_type != mjGEOM_PLANE && model->geom_rbound[g] > 0.0) {
                const mjtNum* gx = data->geom_xpos + 3 * g;
                const double r = static_cast<double>(model->geom_rbound[g]) + 1.0e-6;
                const Vector3d to_center(gx[0] - ray_origin.x(),
                                         gx[1] - ray_origin.y(),
                                         gx[2] - ray_origin.z());
                const double proj = to_center.dot(pad_normal_world);
                if (proj < -r || proj > max_ray_dist + r) {
                    continue;
                }
                const double perp2 = to_center.squaredNorm() - proj * proj;
                if (perp2 > r * r) {
                    continue;
                }
            }

            mjtNum nrm_raw[3] = {0.0, 0.0, 0.0};
            mjtNum dist = -1.0;
            if (geom_type == mjGEOM_MESH) {
                dist = mj_rayMesh(model, data, g, ray_pnt, ray_vec, nrm_raw);
            } else if (geom_type == mjGEOM_HFIELD) {
                dist = mj_rayHfield(model, data, g, ray_pnt, ray_vec, nrm_raw);
            } else if (geom_type == mjGEOM_PLANE || geom_type == mjGEOM_SPHERE ||
                       geom_type == mjGEOM_CAPSULE || geom_type == mjGEOM_ELLIPSOID ||
                       geom_type == mjGEOM_CYLINDER || geom_type == mjGEOM_BOX) {
                dist = mju_rayGeom(data->geom_xpos + 3 * g,
                                   data->geom_xmat + 9 * g,
                                   model->geom_size + 3 * g,
                                   ray_pnt,
                                   ray_vec,
                                   geom_type,
                                   nrm_raw);
            } else {
                continue;
            }

            if (!(dist >= 0.0 && std::isfinite(dist) && dist <= max_ray_dist)) {
                continue;
            }

            Vector3d hit_nrm(nrm_raw[0], nrm_raw[1], nrm_raw[2]);
            if (hit_nrm.allFinite() && hit_nrm.squaredNorm() > 1.0e-18) {
                hit_nrm.normalize();
            } else {
                hit_nrm.setZero();
            }

            // Skip backoff artifacts strictly behind the pad face:
            // (a) exit faces of bodies enclosing ray_origin (dot >= 0), and
            // (b) sibling mounting links of the same robot strictly behind the pad face.
            if (dist < backoff) {
                if (hit_nrm.dot(pad_normal_world) >= 0.0) {
                    continue;
                }
                if (is_same_robot_body(body_id)) {
                    continue;
                }
            }

            if (dist < best_t || (dist == best_t && (best_geom < 0 || g < best_geom))) {
                best_t = static_cast<double>(dist);
                best_geom = g;
                best_nrm = hit_nrm;
            }
        }

        if (best_geom < 0) {
            sample.hit = false;
            sample.engaged = false;
            sample.reject_reason = AttachmentPadPointRejectReason::NoHit;
            result.samples.push_back(std::move(sample));
            continue;
        }

        const int best_body_id = model->geom_bodyid[best_geom];
        sample.hit = true;
        sample.signed_distance_m = best_t - backoff;
        sample.hit_point_world = ray_origin + best_t * pad_normal_world;
        sample.hit_normal_world = best_nrm;
        if (best_nrm.squaredNorm() > 1.0e-18) {
            const double cos_align = std::clamp(-pad_normal_world.dot(best_nrm), -1.0, 1.0);
            sample.alignment_angle_deg = std::acos(cos_align) * kRadToDeg;
        } else {
            sample.alignment_angle_deg = 180.0;
        }
        if (static_cast<std::size_t>(best_geom) < geom_id_to_shape_binding_.size()) {
            const int shape_idx = geom_id_to_shape_binding_[static_cast<std::size_t>(best_geom)];
            if (shape_idx >= 0 && static_cast<std::size_t>(shape_idx) < shape_bindings_.size()) {
                sample.hit_shape_name = shape_bindings_[static_cast<std::size_t>(shape_idx)].name;
            }
        }
        if (sample.hit_shape_name.empty()) {
            const char* geom_name = mj_id2name(model, mjOBJ_GEOM, best_geom);
            if (geom_name != nullptr) {
                sample.hit_shape_name = geom_name;
            }
        }

        const bool mapped = resolve_body_ref(best_body_id, &sample.hit_body);
        const bool is_static =
                (best_body_id == 0) ||
                (best_body_id > 0 && best_body_id < model->nbody &&
                 model->body_weldid[best_body_id] == 0) ||
                (model->geom_group[best_geom] == kGobotTerrainGeomGroup);
        const bool same_robot = is_same_robot_body(best_body_id);

        if (!mapped) {
            sample.reject_reason = AttachmentPadPointRejectReason::UnmappedBody;
        } else if (is_static && !options.allow_static_targets) {
            sample.reject_reason = AttachmentPadPointRejectReason::IneligibleStaticBody;
        } else if (same_robot && !options.allow_self_robot_attachment) {
            sample.reject_reason = AttachmentPadPointRejectReason::IneligibleSelfRobot;
        } else if (best_nrm.squaredNorm() <= 1.0e-18 ||
                   pad_normal_world.dot(best_nrm) >= 0.0 ||
                   sample.alignment_angle_deg > binding.max_alignment_angle_deg + 1.0e-9) {
            sample.reject_reason = AttachmentPadPointRejectReason::MisalignedNormal;
        } else if (options.target_filter.has_value() && sample.hit_body != *options.target_filter) {
            sample.reject_reason = AttachmentPadPointRejectReason::TargetFilterMismatch;
            saw_target_filter_mismatch = true;
        } else {
            sample.engaged = true;
            sample.reject_reason = AttachmentPadPointRejectReason::None;
            ++result.total_engaged_points;

            auto it = std::find_if(candidates.begin(), candidates.end(), [best_body_id](const CandidateAcc& acc) {
                return acc.body_id == best_body_id;
            });
            if (it == candidates.end()) {
                CandidateAcc acc;
                acc.body_id = best_body_id;
                acc.body_ref = sample.hit_body;
                acc.count = 1;
                acc.sum_abs_dist = std::abs(sample.signed_distance_m);
                acc.sum_signed_dist = sample.signed_distance_m;
                acc.max_angle_deg = sample.alignment_angle_deg;
                candidates.push_back(std::move(acc));
            } else {
                ++it->count;
                it->sum_abs_dist += std::abs(sample.signed_distance_m);
                it->sum_signed_dist += sample.signed_distance_m;
                it->max_angle_deg = std::max(it->max_angle_deg, sample.alignment_angle_deg);
            }
        }
        result.samples.push_back(std::move(sample));
    }

    result.distinct_eligible_bodies = static_cast<std::uint32_t>(candidates.size());
    if (candidates.empty()) {
        result.eligible = false;
        result.reject_reason = saw_target_filter_mismatch
                                       ? AttachmentPadRejectReason::TargetFilterMismatch
                                       : AttachmentPadRejectReason::NoEligibleCandidate;
        result.message = saw_target_filter_mismatch
                                 ? fmt::format(
                                           "AttachmentPad3D '{}::{}' contacted surface(s), but none matched target_filter.",
                                           binding.robot_name,
                                           binding.pad_name)
                                 : fmt::format(
                                           "AttachmentPad3D '{}::{}' has no eligible target rigid-body contact within {:.4f} m and {:.1f} deg.",
                                           binding.robot_name,
                                           binding.pad_name,
                                           binding.engagement_distance,
                                           binding.max_alignment_angle_deg);
        return result;
    }

    const auto best_it = std::min_element(
            candidates.begin(),
            candidates.end(),
            [](const CandidateAcc& a, const CandidateAcc& b) {
                if (a.count != b.count) {
                    return a.count > b.count;
                }
                const double mean_abs_a = a.sum_abs_dist / static_cast<double>(a.count);
                const double mean_abs_b = b.sum_abs_dist / static_cast<double>(b.count);
                if (std::abs(mean_abs_a - mean_abs_b) > 1.0e-12) {
                    return mean_abs_a < mean_abs_b;
                }
                return a.body_id < b.body_id;
            });

    result.has_candidate = true;
    result.candidate_body = best_it->body_ref;
    result.candidate_engaged_points = best_it->count;
    result.mean_candidate_distance_m =
            best_it->sum_signed_dist / static_cast<double>(best_it->count);
    result.max_candidate_alignment_angle_deg = best_it->max_angle_deg;

    if (best_it->count < binding.min_engaged_points) {
        result.eligible = false;
        result.reject_reason = AttachmentPadRejectReason::InsufficientEngagedPoints;
        result.message = fmt::format(
                "AttachmentPad3D '{}::{}' engaged {} of {} required point(s) on best single candidate '{}::{}' ({} distinct eligible body/bodies hit).",
                binding.robot_name,
                binding.pad_name,
                best_it->count,
                binding.min_engaged_points,
                best_it->body_ref.robot_name,
                best_it->body_ref.link_name,
                result.distinct_eligible_bodies);
        return result;
    }

    result.eligible = true;
    result.reject_reason = AttachmentPadRejectReason::None;
    return result;
}

DynamicAttachmentHandle MuJoCoPhysicsWorld::AttachAttachmentPad(
        const AttachmentPadRef& pad,
        const AttachmentPadContactOptions& options,
        std::size_t environment_index,
        AttachmentPadEngagementResult* out_engagement,
        std::string* out_error) {
    AttachmentPadEngagementResult engagement =
            QueryAttachmentPadEngagement(pad, options, environment_index);
    if (!engagement.eligible) {
        SetLastError(engagement.message);
        if (out_error != nullptr) *out_error = engagement.message;
        if (out_engagement != nullptr) *out_engagement = std::move(engagement);
        return {};
    }

    const std::optional<std::size_t> pad_idx_opt = FindAttachmentPadBindingIndex(pad);
    if (!pad_idx_opt.has_value() || *pad_idx_opt >= attachment_pad_bindings_.size()) {
        const std::string error = fmt::format(
                "AttachmentPad3D '{}::{}' was not found in compiled physics scene.",
                pad.robot_name,
                pad.pad_name);
        SetLastError(error);
        if (out_error != nullptr) *out_error = error;
        if (out_engagement != nullptr) {
            engagement.eligible = false;
            engagement.reject_reason = AttachmentPadRejectReason::PadNotFound;
            engagement.message = error;
            *out_engagement = std::move(engagement);
        }
        return {};
    }
    const std::size_t pad_idx = *pad_idx_opt;
    const MuJoCoAttachmentPadBinding& binding = attachment_pad_bindings_[pad_idx];

    DynamicAttachmentSpec spec;
    spec.attachment_id = options.attachment_id.empty()
                                 ? fmt::format("pad:{}::{}", binding.robot_name, binding.pad_name)
                                 : options.attachment_id;
    spec.type = binding.constraint_type;
    spec.body_a = {binding.robot_name, binding.host_link_name};
    spec.body_b = engagement.candidate_body;
    spec.capture_current_relative_pose = true;
    spec.anchor_a_local = binding.pad_in_link_position;
    spec.compliance = binding.compliance;

    std::string create_error;
    const DynamicAttachmentHandle handle =
            CreateDynamicAttachment(spec, environment_index, &create_error);
    if (!handle.IsValid()) {
        const std::size_t begin = spec.type == DynamicAttachmentType::Weld
                                          ? 0
                                          : dynamic_attachment_capacity_.weld_slots;
        const std::size_t end = spec.type == DynamicAttachmentType::Weld
                                        ? dynamic_attachment_capacity_.weld_slots
                                        : dynamic_attachment_capacity_.TotalSlots();
        bool pool_full = true;
        if (environment_index < env_dynamic_attachments_.size()) {
            const auto& slots = env_dynamic_attachments_[environment_index];
            for (std::size_t s = begin; s < end && s < slots.size(); ++s) {
                if (!slots[s].active) {
                    pool_full = false;
                    break;
                }
            }
        }
        engagement.eligible = false;
        engagement.reject_reason = pool_full ? AttachmentPadRejectReason::SlotPoolExhausted
                                             : AttachmentPadRejectReason::AttachmentCreateFailed;
        engagement.message = create_error.empty() ? GetLastError() : create_error;
        SetLastError(engagement.message);
        if (out_error != nullptr) *out_error = engagement.message;
        if (out_engagement != nullptr) *out_engagement = std::move(engagement);
        return {};
    }

    double attached_at_time_s = 0.0;
    Vector3d initial_anchor_a_world = engagement.pad_origin_world;
    if (const DynamicAttachmentState* created_state =
                GetDynamicAttachmentState(handle, environment_index)) {
        attached_at_time_s = created_state->attached_at_time_s;
        initial_anchor_a_world = created_state->anchor_a_world;
    }

    MuJoCoAttachmentPadRuntimeSlot& runtime_pad = env_attachment_pads_[environment_index][pad_idx];
    runtime_pad.attached = true;
    runtime_pad.active_handle = handle;
    runtime_pad.attached_body = spec.body_b;
    runtime_pad.attached_at_time_s = attached_at_time_s;
    runtime_pad.has_measured_pad_frame = false;
    runtime_pad.last_direct_contact_valid = false;
    runtime_pad.last_direct_contact_count = 0;
    runtime_pad.last_direct_contact_force_world.setZero();
    runtime_pad.last_direct_contact_torque_pad_origin_world.setZero();
    {
        mujoco_detail::MuJoCoBatch::Lease runtime_access(
                batch_runtime_.get(), static_cast<int>(environment_index));
        auto* model = static_cast<mjModel*>(ModelForEnvironment(environment_index));
        auto* data = static_cast<mjData*>(DataForEnvironment(environment_index));
        Vector3d pad_origin_world = engagement.pad_origin_world;
        Eigen::Matrix3d pad_rot_world = Eigen::Matrix3d::Identity();
        if (ReadMuJoCoPadWorldFrame(model,
                                    data,
                                    binding.host_body_id,
                                    binding.pad_in_link_position,
                                    binding.pad_in_link_rotation,
                                    binding.pad_normal_local,
                                    &pad_origin_world,
                                    &pad_rot_world,
                                    nullptr)) {
            runtime_pad.wrench = DecomposeAttachmentPadWrench(
                    spec.type,
                    AttachmentWrenchValidity::PendingFirstStep,
                    AttachmentWrenchInvalidReason::None,
                    attached_at_time_s,
                    pad_origin_world,
                    pad_rot_world,
                    binding.pad_normal_local,
                    initial_anchor_a_world,
                    Vector3d::Zero(),
                    Vector3d::Zero());
        } else {
            runtime_pad.wrench = {};
            runtime_pad.wrench.constraint_type = spec.type;
            runtime_pad.wrench.wrench_validity = AttachmentWrenchValidity::PendingFirstStep;
            runtime_pad.wrench.measured_time_s = attached_at_time_s;
            runtime_pad.wrench.pad_origin_world = engagement.pad_origin_world;
            runtime_pad.wrench.pad_normal_world = engagement.pad_normal_world;
            runtime_pad.wrench.reference_point_world = engagement.pad_origin_world;
            runtime_pad.wrench.anchor_a_world = initial_anchor_a_world;
        }
    }

    runtime_pad.overload.status = AttachmentPadLoadStatus::PendingFirstStep;
    runtime_pad.overload.overload_elapsed_s = 0.0;
    runtime_pad.overload.overload_break_time_s = binding.overload_limits.overload_break_time_s;
    ClearAttachmentPadOverloadFlags(runtime_pad.overload);

    PhysicsSceneState& state = EnvironmentState(environment_index);
    if (pad_idx < state.attachment_pads.size()) {
        AttachmentPadState& pub = state.attachment_pads[pad_idx];
        pub.attached = true;
        pub.active_handle = handle;
        pub.attached_body = spec.body_b;
        pub.attached_at_time_s = attached_at_time_s;
        pub.wrench = runtime_pad.wrench;
        pub.overload = runtime_pad.overload;
    }

    engagement.active_handle = handle;
    if (out_engagement != nullptr) {
        *out_engagement = std::move(engagement);
    }
    last_error_.clear();
    if (out_error != nullptr) out_error->clear();
    return handle;
}

bool MuJoCoPhysicsWorld::ReleaseAttachmentPad(
        const AttachmentPadRef& pad,
        std::size_t environment_index,
        std::string* out_error) {
    if (!available_ || model_ == nullptr || !batch_runtime_) {
        const std::string error = "MuJoCo world has not been built.";
        SetLastError(error);
        if (out_error != nullptr) *out_error = error;
        return false;
    }
    if (!IsEnvironmentIndexValid(environment_index) ||
        environment_index >= env_attachment_pads_.size()) {
        const std::string error = fmt::format("Environment index {} is out of range.", environment_index);
        SetLastError(error);
        if (out_error != nullptr) *out_error = error;
        return false;
    }
    const std::optional<std::size_t> pad_idx_opt = FindAttachmentPadBindingIndex(pad);
    if (!pad_idx_opt.has_value() || *pad_idx_opt >= attachment_pad_bindings_.size()) {
        const std::string error = fmt::format(
                "AttachmentPad3D '{}::{}' was not found in compiled physics scene.",
                pad.robot_name,
                pad.pad_name);
        SetLastError(error);
        if (out_error != nullptr) *out_error = error;
        return false;
    }
    const std::size_t pad_idx = *pad_idx_opt;
    auto& runtime_pad = env_attachment_pads_[environment_index][pad_idx];
    const auto& dyn_slots = env_dynamic_attachments_[environment_index];
    const bool is_attached =
            runtime_pad.attached &&
            runtime_pad.active_handle.IsValid() &&
            runtime_pad.active_handle.slot < dyn_slots.size() &&
            dyn_slots[runtime_pad.active_handle.slot].active &&
            dyn_slots[runtime_pad.active_handle.slot].handle == runtime_pad.active_handle;
    if (!is_attached) {
        const MuJoCoAttachmentPadBinding& binding = attachment_pad_bindings_[pad_idx];
        const AttachmentPadOverloadState preserved_overload = runtime_pad.overload;
        runtime_pad = {};
        runtime_pad.overload = preserved_overload;
        runtime_pad.wrench.constraint_type = binding.constraint_type;
        runtime_pad.wrench.wrench_validity =
                runtime_pad.overload.observation_fault_active
                        ? AttachmentWrenchValidity::Invalid
                        : AttachmentWrenchValidity::Unattached;
        runtime_pad.wrench.invalid_reason =
                runtime_pad.overload.observation_fault_active
                        ? runtime_pad.overload.observation_fault_reason
                        : AttachmentWrenchInvalidReason::None;
        PhysicsSceneState& state = EnvironmentState(environment_index);
        if (pad_idx < state.attachment_pads.size()) {
            state.attachment_pads[pad_idx].attached = false;
            state.attachment_pads[pad_idx].active_handle = {};
            state.attachment_pads[pad_idx].attached_body = {};
            state.attachment_pads[pad_idx].attached_at_time_s = 0.0;
            state.attachment_pads[pad_idx].wrench = runtime_pad.wrench;
            state.attachment_pads[pad_idx].overload = runtime_pad.overload;
        }
        const std::string error = fmt::format(
                "AttachmentPad3D '{}::{}' is not currently attached in environment {}.",
                pad.robot_name,
                pad.pad_name,
                environment_index);
        SetLastError(error);
        if (out_error != nullptr) *out_error = error;
        return false;
    }
    return ReleaseDynamicAttachment(runtime_pad.active_handle, environment_index, out_error);
}

const AttachmentPadState* MuJoCoPhysicsWorld::GetAttachmentPadState(
        const AttachmentPadRef& pad,
        std::size_t environment_index) const {
    if (!IsEnvironmentIndexValid(environment_index)) {
        return nullptr;
    }
    const std::optional<std::size_t> pad_idx_opt = FindAttachmentPadBindingIndex(pad);
    if (!pad_idx_opt.has_value()) {
        return nullptr;
    }
    const PhysicsSceneState& state = EnvironmentState(environment_index);
    if (*pad_idx_opt >= state.attachment_pads.size()) {
        return nullptr;
    }
    return &state.attachment_pads[*pad_idx_opt];
}

AttachmentPadWrench MuJoCoPhysicsWorld::QueryAttachmentPadWrench(
        const AttachmentPadRef& pad,
        const std::optional<Vector3d>& reference_point_world,
        std::size_t environment_index) const {
    if (!available_ || model_ == nullptr || !batch_runtime_ ||
        !IsEnvironmentIndexValid(environment_index) ||
        environment_index >= env_attachment_pads_.size() ||
        environment_index >= env_dynamic_attachments_.size()) {
        AttachmentPadWrench invalid;
        invalid.wrench_validity = AttachmentWrenchValidity::Invalid;
        invalid.invalid_reason = AttachmentWrenchInvalidReason::InvalidBodyId;
        return invalid;
    }
    const std::optional<std::size_t> pad_idx_opt = FindAttachmentPadBindingIndex(pad);
    if (!pad_idx_opt.has_value() || *pad_idx_opt >= attachment_pad_bindings_.size()) {
        AttachmentPadWrench invalid;
        invalid.wrench_validity = AttachmentWrenchValidity::Invalid;
        invalid.invalid_reason = AttachmentWrenchInvalidReason::InvalidBodyId;
        return invalid;
    }
    const std::size_t pad_idx = *pad_idx_opt;
    const MuJoCoAttachmentPadBinding& binding = attachment_pad_bindings_[pad_idx];
    if (reference_point_world.has_value() && !reference_point_world->allFinite()) {
        AttachmentPadWrench invalid;
        invalid.constraint_type = binding.constraint_type;
        invalid.wrench_validity = AttachmentWrenchValidity::Invalid;
        invalid.invalid_reason = AttachmentWrenchInvalidReason::InvalidBodyFrame;
        return invalid;
    }

    const MuJoCoAttachmentPadRuntimeSlot& runtime_pad = env_attachment_pads_[environment_index][pad_idx];
    const auto& dyn_slots = env_dynamic_attachments_[environment_index];
    const bool is_attached =
            runtime_pad.attached &&
            runtime_pad.active_handle.IsValid() &&
            runtime_pad.active_handle.slot < dyn_slots.size() &&
            dyn_slots[runtime_pad.active_handle.slot].active &&
            dyn_slots[runtime_pad.active_handle.slot].handle == runtime_pad.active_handle;

    if (runtime_pad.overload.observation_fault_active) {
        const AttachmentWrenchInvalidReason fault_reason =
                runtime_pad.overload.observation_fault_reason !=
                                AttachmentWrenchInvalidReason::None
                        ? runtime_pad.overload.observation_fault_reason
                        : AttachmentWrenchInvalidReason::MissingEqualityRows;
        AttachmentPadWrench invalid;
        invalid.constraint_type =
                is_attached ? dyn_slots[runtime_pad.active_handle.slot].type
                            : binding.constraint_type;
        invalid.wrench_validity = AttachmentWrenchValidity::Invalid;
        invalid.invalid_reason = fault_reason;
        invalid.measured_time_s = runtime_pad.wrench.measured_time_s;
        invalid.pad_origin_world = runtime_pad.wrench.pad_origin_world;
        invalid.pad_normal_world = runtime_pad.wrench.pad_normal_world;
        invalid.reference_point_world =
                reference_point_world.value_or(runtime_pad.wrench.pad_origin_world);
        return invalid;
    }

    if (!is_attached) {
        mujoco_detail::MuJoCoBatch::Lease runtime_access(
                batch_runtime_.get(), static_cast<int>(environment_index));
        auto* model = static_cast<mjModel*>(ModelForEnvironment(environment_index));
        auto* data = static_cast<mjData*>(DataForEnvironment(environment_index));
        const double current_time_s = data != nullptr ? static_cast<double>(data->time) : 0.0;
        Vector3d pad_origin_world = Vector3d::Zero();
        Eigen::Matrix3d pad_rot_world = Eigen::Matrix3d::Identity();
        if (!ReadMuJoCoPadWorldFrame(model,
                                     data,
                                     binding.host_body_id,
                                     binding.pad_in_link_position,
                                     binding.pad_in_link_rotation,
                                     binding.pad_normal_local,
                                     &pad_origin_world,
                                     &pad_rot_world,
                                     nullptr)) {
            AttachmentPadWrench invalid;
            invalid.constraint_type = binding.constraint_type;
            invalid.wrench_validity = AttachmentWrenchValidity::Invalid;
            invalid.invalid_reason = AttachmentWrenchInvalidReason::InvalidBodyFrame;
            invalid.measured_time_s = current_time_s;
            return invalid;
        }
        return DecomposeAttachmentPadWrench(
                binding.constraint_type,
                AttachmentWrenchValidity::Unattached,
                AttachmentWrenchInvalidReason::None,
                current_time_s,
                pad_origin_world,
                pad_rot_world,
                binding.pad_normal_local,
                Vector3d::Zero(),
                Vector3d::Zero(),
                Vector3d::Zero(),
                reference_point_world);
    }

    const std::uint32_t slot = runtime_pad.active_handle.slot;
    const MuJoCoDynamicAttachmentSlot& dyn_slot = dyn_slots[slot];
    if (dyn_slot.pending_first_step) {
        mujoco_detail::MuJoCoBatch::Lease runtime_access(
                batch_runtime_.get(), static_cast<int>(environment_index));
        auto* model = static_cast<mjModel*>(ModelForEnvironment(environment_index));
        auto* data = static_cast<mjData*>(DataForEnvironment(environment_index));
        const double current_time_s = data != nullptr ? static_cast<double>(data->time) : 0.0;
        Vector3d pad_origin_world = Vector3d::Zero();
        Eigen::Matrix3d pad_rot_world = Eigen::Matrix3d::Identity();
        const PhysicsSceneState& state = EnvironmentState(environment_index);
        const Vector3d anchor_a_world =
                slot < state.dynamic_attachments.size()
                        ? state.dynamic_attachments[slot].anchor_a_world
                        : Vector3d::Zero();
        if (!ReadMuJoCoPadWorldFrame(model,
                                     data,
                                     binding.host_body_id,
                                     binding.pad_in_link_position,
                                     binding.pad_in_link_rotation,
                                     binding.pad_normal_local,
                                     &pad_origin_world,
                                     &pad_rot_world,
                                     nullptr)) {
            AttachmentPadWrench invalid;
            invalid.constraint_type = dyn_slot.type;
            invalid.wrench_validity = AttachmentWrenchValidity::Invalid;
            invalid.invalid_reason = AttachmentWrenchInvalidReason::InvalidBodyFrame;
            invalid.measured_time_s = current_time_s;
            return invalid;
        }
        return DecomposeAttachmentPadWrench(
                dyn_slot.type,
                AttachmentWrenchValidity::PendingFirstStep,
                AttachmentWrenchInvalidReason::None,
                current_time_s,
                pad_origin_world,
                pad_rot_world,
                binding.pad_normal_local,
                anchor_a_world,
                Vector3d::Zero(),
                Vector3d::Zero(),
                reference_point_world);
    }

    if (!reference_point_world.has_value() && runtime_pad.has_measured_pad_frame) {
        return runtime_pad.wrench;
    }
    if (runtime_pad.has_measured_pad_frame) {
        AttachmentPadWrench shifted = DecomposeAttachmentPadWrench(
                dyn_slot.type,
                runtime_pad.wrench.wrench_validity,
                runtime_pad.wrench.invalid_reason,
                runtime_pad.wrench.measured_time_s,
                runtime_pad.last_pad_origin_world,
                runtime_pad.last_pad_rotation_world,
                binding.pad_normal_local,
                runtime_pad.wrench.anchor_a_world,
                runtime_pad.wrench.force_world,
                runtime_pad.wrench.direct_constraint_torque_world,
                reference_point_world);
        if (runtime_pad.last_direct_contact_valid || runtime_pad.wrench.direct_contact_observable) {
            ApplyAttachmentPadDirectContactWrench(
                    shifted,
                    runtime_pad.last_pad_rotation_world,
                    runtime_pad.last_direct_contact_count,
                    runtime_pad.last_direct_contact_force_world,
                    runtime_pad.last_direct_contact_torque_pad_origin_world,
                    runtime_pad.last_direct_contact_valid);
        }
        return shifted;
    }

    mujoco_detail::MuJoCoBatch::Lease runtime_access(
            batch_runtime_.get(), static_cast<int>(environment_index));
    auto* model = static_cast<mjModel*>(ModelForEnvironment(environment_index));
    auto* data = static_cast<mjData*>(DataForEnvironment(environment_index));
    Vector3d pad_origin_world = Vector3d::Zero();
    Eigen::Matrix3d pad_rot_world = Eigen::Matrix3d::Identity();
    const auto& cached = batch_runtime_->DynamicEqualityWrenches(static_cast<int>(environment_index));
    if (slot >= cached.size()) {
        AttachmentPadWrench invalid;
        invalid.constraint_type = dyn_slot.type;
        invalid.wrench_validity = AttachmentWrenchValidity::Invalid;
        invalid.invalid_reason = AttachmentWrenchInvalidReason::MissingEqualityRows;
        return invalid;
    }
    const auto& w = cached[slot];
    if (!ReadMuJoCoPadWorldFrame(model,
                                 data,
                                 binding.host_body_id,
                                 binding.pad_in_link_position,
                                 binding.pad_in_link_rotation,
                                 binding.pad_normal_local,
                                 &pad_origin_world,
                                 &pad_rot_world,
                                 nullptr)) {
        AttachmentPadWrench invalid;
        invalid.constraint_type = dyn_slot.type;
        invalid.wrench_validity = AttachmentWrenchValidity::Invalid;
        invalid.invalid_reason = AttachmentWrenchInvalidReason::InvalidBodyFrame;
        invalid.measured_time_s = w.measured_time_s;
        return invalid;
    }
    return DecomposeAttachmentPadWrench(
            dyn_slot.type,
            w.valid ? AttachmentWrenchValidity::Valid : AttachmentWrenchValidity::Invalid,
            static_cast<AttachmentWrenchInvalidReason>(w.invalid_reason),
            w.measured_time_s,
            pad_origin_world,
            pad_rot_world,
            binding.pad_normal_local,
            Vector3d(w.anchor_a_world[0], w.anchor_a_world[1], w.anchor_a_world[2]),
            Vector3d(w.force_world[0], w.force_world[1], w.force_world[2]),
            Vector3d(w.torque_world[0], w.torque_world[1], w.torque_world[2]),
            reference_point_world);
}

bool MuJoCoPhysicsWorld::SetAttachmentPadObservationFault(
        const AttachmentPadRef& pad,
        bool faulted,
        AttachmentWrenchInvalidReason reason,
        std::size_t environment_index,
        std::string* out_error) {
    if (!available_ || model_ == nullptr || !batch_runtime_) {
        const std::string error = "MuJoCo world has not been built.";
        SetLastError(error);
        if (out_error != nullptr) *out_error = error;
        return false;
    }
    if (!IsEnvironmentIndexValid(environment_index) ||
        environment_index >= env_attachment_pads_.size()) {
        const std::string error = fmt::format("Environment index {} is out of range.", environment_index);
        SetLastError(error);
        if (out_error != nullptr) *out_error = error;
        return false;
    }
    const std::optional<std::size_t> pad_idx_opt = FindAttachmentPadBindingIndex(pad);
    if (!pad_idx_opt.has_value() || *pad_idx_opt >= attachment_pad_bindings_.size()) {
        const std::string error = fmt::format(
                "AttachmentPad3D '{}::{}' was not found in compiled physics scene.",
                pad.robot_name,
                pad.pad_name);
        SetLastError(error);
        if (out_error != nullptr) *out_error = error;
        return false;
    }
    const std::size_t pad_idx = *pad_idx_opt;
    MuJoCoAttachmentPadRuntimeSlot& runtime_pad = env_attachment_pads_[environment_index][pad_idx];
    if (faulted) {
        const AttachmentWrenchInvalidReason effective_reason =
                reason != AttachmentWrenchInvalidReason::None
                        ? reason
                        : AttachmentWrenchInvalidReason::MissingEqualityRows;
        runtime_pad.overload.observation_fault_active = true;
        runtime_pad.overload.observation_fault_reason = effective_reason;
        runtime_pad.overload.status = AttachmentPadLoadStatus::InvalidObservation;
        runtime_pad.overload.overload_elapsed_s = 0.0;
        ClearAttachmentPadOverloadFlags(runtime_pad.overload);

        AttachmentPadWrench invalid;
        invalid.constraint_type = runtime_pad.wrench.constraint_type;
        invalid.wrench_validity = AttachmentWrenchValidity::Invalid;
        invalid.invalid_reason = effective_reason;
        invalid.measured_time_s = runtime_pad.wrench.measured_time_s;
        invalid.pad_origin_world = runtime_pad.wrench.pad_origin_world;
        invalid.pad_normal_world = runtime_pad.wrench.pad_normal_world;
        invalid.reference_point_world = runtime_pad.wrench.pad_origin_world;
        runtime_pad.wrench = invalid;
    } else {
        runtime_pad.overload.observation_fault_active = false;
        runtime_pad.overload.observation_fault_reason = AttachmentWrenchInvalidReason::None;
        runtime_pad.has_measured_pad_frame = false;
        if (!runtime_pad.attached) {
            runtime_pad.overload.status = AttachmentPadLoadStatus::Unattached;
            runtime_pad.overload.overload_elapsed_s = 0.0;
            ClearAttachmentPadOverloadFlags(runtime_pad.overload);
        }
        mujoco_detail::MuJoCoBatch::Lease runtime_access(
                batch_runtime_.get(), static_cast<int>(environment_index));
        SyncAttachmentPadStatesFromMuJoCo(environment_index);
    }

    PhysicsSceneState& state = EnvironmentState(environment_index);
    if (pad_idx < state.attachment_pads.size()) {
        state.attachment_pads[pad_idx].wrench = runtime_pad.wrench;
        state.attachment_pads[pad_idx].overload = runtime_pad.overload;
    }
    last_error_.clear();
    if (out_error != nullptr) out_error->clear();
    return true;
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
AttachmentPadEngagementResult MuJoCoPhysicsWorld::QueryAttachmentPadEngagement(
        const AttachmentPadRef& pad,
        const AttachmentPadContactOptions& options,
        std::size_t environment_index) const {
    return PhysicsWorld::QueryAttachmentPadEngagement(pad, options, environment_index);
}
DynamicAttachmentHandle MuJoCoPhysicsWorld::AttachAttachmentPad(
        const AttachmentPadRef& pad,
        const AttachmentPadContactOptions& options,
        std::size_t environment_index,
        AttachmentPadEngagementResult* out_engagement,
        std::string* out_error) {
    return PhysicsWorld::AttachAttachmentPad(
            pad, options, environment_index, out_engagement, out_error);
}
bool MuJoCoPhysicsWorld::ReleaseAttachmentPad(
        const AttachmentPadRef& pad,
        std::size_t environment_index,
        std::string* out_error) {
    return PhysicsWorld::ReleaseAttachmentPad(pad, environment_index, out_error);
}
const AttachmentPadState* MuJoCoPhysicsWorld::GetAttachmentPadState(
        const AttachmentPadRef& pad,
        std::size_t environment_index) const {
    return PhysicsWorld::GetAttachmentPadState(pad, environment_index);
}
AttachmentPadWrench MuJoCoPhysicsWorld::QueryAttachmentPadWrench(
        const AttachmentPadRef& pad,
        const std::optional<Vector3d>& reference_point_world,
        std::size_t environment_index) const {
    return PhysicsWorld::QueryAttachmentPadWrench(pad, reference_point_world, environment_index);
}
bool MuJoCoPhysicsWorld::SetAttachmentPadObservationFault(
        const AttachmentPadRef& pad,
        bool faulted,
        AttachmentWrenchInvalidReason reason,
        std::size_t environment_index,
        std::string* out_error) {
    return PhysicsWorld::SetAttachmentPadObservationFault(
            pad, faulted, reason, environment_index, out_error);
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
