/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/physics/physics_world.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <utility>

#include "gobot/core/registration.hpp"
#include "gobot/core/robotics_types.hpp"
#include "gobot/physics/physics_commands.hpp"
#include "physics_world_internal.hpp"

namespace gobot {
namespace {

using physics_detail::FindLinkState;

PhysicsJointControlMode JointDriveModeToControlMode(int drive_mode) {
    switch (static_cast<JointDriveMode>(drive_mode)) {
        case JointDriveMode::Position:
            return PhysicsJointControlMode::Position;
        case JointDriveMode::Velocity:
            return PhysicsJointControlMode::Velocity;
        case JointDriveMode::Motor:
            return PhysicsJointControlMode::Effort;
        case JointDriveMode::Passive:
            return PhysicsJointControlMode::Passive;
    }

    return PhysicsJointControlMode::Passive;
}

const PhysicsRobotState* FindRobotState(const PhysicsSceneState& state, const std::string& robot_name) {
    for (const PhysicsRobotState& robot_state : state.robots) {
        if (robot_state.name == robot_name) {
            return &robot_state;
        }
    }

    return nullptr;
}

const PhysicsJointState* FindPreviousJointState(const PhysicsRobotState& robot_state, const std::string& joint_name) {
    for (const PhysicsJointState& joint_state : robot_state.joints) {
        if (joint_state.joint_name == joint_name) {
            return &joint_state;
        }
    }

    return nullptr;
}

const PhysicsSensorState* FindPreviousSensorState(const PhysicsRobotState& robot_state,
                                                  const std::string& sensor_name,
                                                  const std::string& link_name) {
    for (const PhysicsSensorState& sensor_state : robot_state.sensors) {
        if (sensor_state.sensor_name == sensor_name && sensor_state.link_name == link_name) {
            return &sensor_state;
        }
    }

    return nullptr;
}

PhysicsSensorState MakeSensorStateFromSnapshot(const PhysicsSensorSnapshot& sensor_snapshot,
                                               const std::string& robot_name = {}) {
    PhysicsSensorState sensor_state;
    sensor_state.robot_name = robot_name;
    sensor_state.link_name = sensor_snapshot.link_name;
    sensor_state.sensor_name = sensor_snapshot.name;
    sensor_state.type = sensor_snapshot.type;
    sensor_state.enabled = sensor_snapshot.enabled;
    sensor_state.visualize_debug = sensor_snapshot.visualize_debug;
    sensor_state.visible = sensor_snapshot.visible;
    sensor_state.debug_marker_radius = sensor_snapshot.debug_marker_radius;
    sensor_state.global_transform = sensor_snapshot.global_transform;
    sensor_state.channel_names = sensor_snapshot.channel_names;
    sensor_state.values.assign(sensor_state.channel_names.size(), 0.0);
    sensor_state.valid = false;
    if (sensor_snapshot.type == PhysicsSensorType::IMU) {
        sensor_state.timing_domain = PhysicsSensorTimingDomain::MixedStateAndStepDynamics;
    } else if (sensor_snapshot.type == PhysicsSensorType::Contact) {
        sensor_state.timing_domain = PhysicsSensorTimingDomain::CompletedStepInterval;
    } else {
        sensor_state.timing_domain = PhysicsSensorTimingDomain::CurrentState;
    }
    if (sensor_snapshot.type == PhysicsSensorType::IMU && sensor_state.values.size() >= 4) {
        const Quaternion orientation(sensor_snapshot.global_transform.linear());
        sensor_state.values[0] = orientation.w();
        sensor_state.values[1] = orientation.x();
        sensor_state.values[2] = orientation.y();
        sensor_state.values[3] = orientation.z();
    }
    return sensor_state;
}

} // namespace

const PhysicsWorldSettings& PhysicsWorld::GetSettings() const {
    return settings_;
}

PhysicsBackendCapabilities PhysicsWorld::GetCapabilities() const {
    PhysicsBackendCapabilities capabilities;
    capabilities.runtime_checkpoint = true;
    capabilities.sensor_batch = true;
    return capabilities;
}

PhysicsSolverDiagnostics PhysicsWorld::GetSolverDiagnostics() const {
    return {};
}

void PhysicsWorld::SetSettings(const PhysicsWorldSettings& settings) {
    settings_ = settings;
}

bool PhysicsWorld::Build(PhysicsSceneSnapshot scene_snapshot) {
    scene_snapshot_ = std::move(scene_snapshot);
    scene_topology_ = MakeSceneTopologyFromSnapshot();
    ResetSceneStateFromSnapshot();
    last_error_.clear();
    return true;
}

bool PhysicsWorld::BuildFromCompiledBundle(
        PhysicsSceneSnapshot scene_snapshot,
        const PhysicsBundleContract& contract,
        PhysicsBundleVerificationReport* out_report) {
    GOB_UNUSED(scene_snapshot);
    GOB_UNUSED(contract);
    SetLastError("Selected physics backend does not support loading compiled scene bundles.");
    if (out_report != nullptr) {
        *out_report = {};
        out_report->ok = false;
        out_report->error_code = "backend_unavailable";
        out_report->error = last_error_;
    }
    return false;
}

bool PhysicsWorld::RestoreCompatibleState(const PhysicsSceneState& previous_state) {
    for (PhysicsRobotState& robot_state : scene_state_.robots) {
        const PhysicsRobotState* previous_robot_state = FindRobotState(previous_state, robot_state.name);
        if (previous_robot_state == nullptr) {
            continue;
        }

        for (PhysicsLinkState& link_state : robot_state.links) {
            const PhysicsLinkState* previous_link_state = FindLinkState(*previous_robot_state, link_state.link_name);
            if (previous_link_state == nullptr || previous_link_state->role != link_state.role) {
                continue;
            }

            link_state.global_transform = previous_link_state->global_transform;
            link_state.linear_velocity = previous_link_state->linear_velocity;
            link_state.angular_velocity = previous_link_state->angular_velocity;
        }

        for (PhysicsJointState& joint_state : robot_state.joints) {
            const PhysicsJointState* previous_joint_state =
                    FindPreviousJointState(*previous_robot_state, joint_state.joint_name);
            if (previous_joint_state == nullptr || previous_joint_state->joint_type != joint_state.joint_type) {
                continue;
            }

            joint_state.position = previous_joint_state->position;
            joint_state.velocity = previous_joint_state->velocity;
            joint_state.effort = previous_joint_state->effort;
            joint_state.control_mode = previous_joint_state->control_mode;
            joint_state.target_position = previous_joint_state->target_position;
            joint_state.target_velocity = previous_joint_state->target_velocity;
            joint_state.target_effort = previous_joint_state->target_effort;
            joint_state.compensate_bias = previous_joint_state->compensate_bias;
            joint_state.joint_gains_override = previous_joint_state->joint_gains_override;
        }

        for (PhysicsSensorState& sensor_state : robot_state.sensors) {
            const PhysicsSensorState* previous_sensor_state =
                    FindPreviousSensorState(*previous_robot_state,
                                            sensor_state.sensor_name,
                                            sensor_state.link_name);
            if (previous_sensor_state == nullptr || previous_sensor_state->type != sensor_state.type) {
                continue;
            }

            sensor_state.values = previous_sensor_state->values;
            sensor_state.noise_bias = previous_sensor_state->noise_bias;
            sensor_state.noise_random_walk = previous_sensor_state->noise_random_walk;
            sensor_state.timestamp = previous_sensor_state->timestamp;
            sensor_state.sample_count = previous_sensor_state->sample_count;
            sensor_state.sample_tick = previous_sensor_state->sample_tick;
            sensor_state.sample_time_s = previous_sensor_state->sample_time_s;
            sensor_state.valid = previous_sensor_state->valid;
            sensor_state.timing_domain = previous_sensor_state->timing_domain;
            sensor_state.state_time_s = previous_sensor_state->state_time_s;
            sensor_state.dynamics_interval_start_time_s = previous_sensor_state->dynamics_interval_start_time_s;
            sensor_state.dynamics_interval_end_time_s = previous_sensor_state->dynamics_interval_end_time_s;
        }
    }

    for (PhysicsDeformableState& deformable_state : scene_state_.deformables) {
        const auto previous = std::find_if(
                previous_state.deformables.begin(),
                previous_state.deformables.end(),
                [&deformable_state](const PhysicsDeformableState& candidate) {
                    return candidate.stable_id == deformable_state.stable_id;
                });
        if (previous == previous_state.deformables.end() ||
            previous->local_vertices.size() != deformable_state.local_vertices.size()) {
            continue;
        }
        deformable_state = *previous;
    }

    scene_state_.physics_tick = previous_state.physics_tick;
    scene_state_.simulation_time_s = previous_state.simulation_time_s;
    scene_state_.has_step_interval = previous_state.has_step_interval;
    scene_state_.dynamics_interval_start_time_s = previous_state.dynamics_interval_start_time_s;
    scene_state_.dynamics_interval_end_time_s = previous_state.dynamics_interval_end_time_s;

    UpdateSensorGlobalTransformsAndRaycastSensors(scene_state_, scene_state_.simulation_time_s, 0, false);
    last_error_.clear();
    return true;
}

void PhysicsWorld::Reset() {
    ResetSceneStateFromSnapshot();
    ClearExternalForces();
}

PhysicsStepResult PhysicsWorld::Step(RealType delta_time) {
    if (!std::isfinite(delta_time) || delta_time < 0.0) {
        SetLastError("Physics step duration must be finite and nonnegative.");
        return {.error = last_error_};
    }
    const RealType prev_time = scene_state_.simulation_time_s;
    const RealType next_time = prev_time + delta_time;
    if (delta_time > 0.0) {
        ++scene_state_.physics_tick;
        scene_state_.simulation_time_s = next_time;
        scene_state_.has_step_interval = true;
        scene_state_.dynamics_interval_start_time_s = prev_time;
        scene_state_.dynamics_interval_end_time_s = next_time;
    }
    UpdateSensorGlobalTransformsAndRaycastSensors(scene_state_, scene_state_.simulation_time_s, 0, false);
    last_error_.clear();
    return {.completed = true, .advanced_time = delta_time};
}

bool PhysicsWorld::ConfigureEnvironmentBatch(std::size_t environment_count) {
    if (environment_count == 0) {
        SetLastError("Physics environment batch size must be greater than zero.");
        return false;
    }

    if (environment_count != 1) {
        SetLastError("This physics backend does not support batched environments.");
        return false;
    }

    last_error_.clear();
    return true;
}

std::size_t PhysicsWorld::GetEnvironmentCount() const {
    return 1;
}

const PhysicsSceneState* PhysicsWorld::GetEnvironmentState(std::size_t environment_index) const {
    if (environment_index != 0) {
        return nullptr;
    }

    return &scene_state_;
}

bool PhysicsWorld::ResetEnvironment(std::size_t environment_index) {
    if (environment_index != 0) {
        SetLastError(fmt::format("Environment index {} is out of range.", environment_index));
        return false;
    }

    Reset();
    last_error_.clear();
    return true;
}

bool PhysicsWorld::StepEnvironment(std::size_t environment_index, RealType delta_time) {
    if (environment_index != 0) {
        SetLastError(fmt::format("Environment index {} is out of range.", environment_index));
        return false;
    }

    const PhysicsStepResult result = Step(delta_time);
    if (!result.completed) {
        SetLastError(result.error);
    }
    return result.completed;
}

bool PhysicsWorld::StepEnvironmentBatch(RealType delta_time, std::uint64_t ticks, std::size_t worker_count) {
    GOB_UNUSED(worker_count);
    const std::size_t environment_count = GetEnvironmentCount();
    for (std::uint64_t tick = 0; tick < ticks; ++tick) {
        for (std::size_t environment_index = 0; environment_index < environment_count; ++environment_index) {
            if (!StepEnvironment(environment_index, delta_time)) {
                return false;
            }
        }
    }
    last_error_.clear();
    return true;
}

std::string PhysicsWorld::GetCheckpointCompatibilityKey() const {
    std::uint64_t digest = 14695981039346656037ULL;
    const auto append = [&digest](std::string_view value) {
        for (const unsigned char byte : value) {
            digest ^= byte;
            digest *= 1099511628211ULL;
        }
        digest ^= 0xffU;
        digest *= 1099511628211ULL;
    };
    const auto append_integer = [&append](auto value) {
        append(fmt::format("{}", value));
    };
    const auto append_real = [&append](RealType value) {
        append(fmt::format("{:.17g}", value));
    };
    const auto append_material = [&append_real](const PhysicsMaterialSnapshot& material) {
        append_real(material.sliding_friction);
        append_real(material.torsional_friction);
        append_real(material.rolling_friction);
        append_real(material.restitution);
        append_real(material.contact_compliance);
        append_real(material.contact_damping);
    };
    const auto append_shape = [&](const PhysicsShapeSnapshot& shape) {
        append(shape.scene_path);
        append_integer(shape.stable_id);
        append_integer(static_cast<int>(shape.type));
        append_material(shape.material);
        append_integer(shape.collision_layer);
        append_integer(shape.collision_mask);
        append_real(shape.contact_offset);
        append_real(shape.rest_offset);
        append_integer(shape.disabled);
    };
    const auto append_sensor = [&](const PhysicsSensorSnapshot& sensor) {
        append(sensor.scene_path);
        append_integer(sensor.stable_id);
        append_integer(static_cast<int>(sensor.type));
        append_real(sensor.sensor_period);
        append_real(sensor.noise_stddev);
        append_integer(sensor.has_noise_model);
        append_real(sensor.noise_bias_mean);
        append_real(sensor.noise_bias_stddev);
        append_real(sensor.noise_random_walk_stddev);
        append_real(sensor.noise_quantization_step);
        append_real(sensor.noise_clip_min);
        append_real(sensor.noise_clip_max);
        append_integer(sensor.noise_seed_offset);
    };

    append("gobot.physics-checkpoint-contract.v2");
    const PhysicsSceneArtifact* artifact = GetSceneArtifact();
    append(artifact != nullptr ? artifact->content_digest : std::string_view{});
    append_integer(scene_snapshot_.required_dynamic_weld_slots);
    append_integer(scene_snapshot_.required_dynamic_connect_slots);
    append_integer(static_cast<int>(settings_.dynamic_attachment_pool.mode));
    append_integer(settings_.dynamic_attachment_pool.weld_slot_capacity);
    append_integer(settings_.dynamic_attachment_pool.connect_slot_capacity);
    append_real(settings_.default_joint_gains.position_stiffness);
    append_real(settings_.default_joint_gains.velocity_damping);
    append_real(settings_.default_joint_gains.integral_gain);
    append_real(settings_.default_joint_gains.integral_limit);
    for (const PhysicsRobotSnapshot& robot : scene_snapshot_.robots) {
        append(robot.scene_path);
        append_integer(robot.stable_id);
        append_integer(robot.standalone_rigid_body);
        for (const PhysicsLinkSnapshot& link : robot.links) {
            append(link.scene_path);
            append_integer(link.stable_id);
            append_real(link.mass);
            append_real(link.center_of_mass.x());
            append_real(link.center_of_mass.y());
            append_real(link.center_of_mass.z());
            for (const PhysicsShapeSnapshot& shape : link.collision_shapes) {
                append_shape(shape);
            }
        }
        for (const PhysicsJointSnapshot& joint : robot.joints) {
            append(joint.scene_path);
            append_integer(joint.stable_id);
            append_integer(joint.actuator_model.command_delay_steps);
            append_real(joint.actuator_model.command_deadband);
            append_real(joint.actuator_model.command_slew_rate);
            append_real(joint.actuator_model.strength_scale);
            append_real(joint.actuator_model.motor_velocity_limit);
            append_real(joint.actuator_model.motor_stall_effort);
        }
        for (const PhysicsSensorSnapshot& sensor : robot.sensors) {
            append_sensor(sensor);
        }
    }
    for (const PhysicsShapeSnapshot& shape : scene_snapshot_.loose_collision_shapes) {
        append_shape(shape);
    }
    for (const PhysicsSensorSnapshot& sensor : scene_snapshot_.loose_sensors) {
        append_sensor(sensor);
    }
    for (const PhysicsTerrainSnapshot& terrain : scene_snapshot_.terrains) {
        append(terrain.scene_path);
        append_integer(terrain.stable_id);
        append_material(terrain.material);
        append_integer(terrain.collision_layer);
        append_integer(terrain.collision_mask);
        append_real(terrain.contact_offset);
        append_real(terrain.rest_offset);
    }
    for (const PhysicsDeformableSnapshot& deformable : scene_snapshot_.deformables) {
        append(deformable.scene_path);
        append_integer(deformable.stable_id);
        append_integer(deformable.model);
        append_real(deformable.density);
        append_real(deformable.young_modulus);
        append_real(deformable.poisson_ratio);
        append_real(deformable.damping);
        append_real(deformable.thickness);
        append_real(deformable.bending_stiffness);
        append_material(deformable.material);
        append_integer(deformable.kinematic);
        append_integer(deformable.collision_layer);
        append_integer(deformable.collision_mask);
        append_integer(deformable.self_collision_enabled);
    }
    for (const PhysicsCouplingSnapshot& coupling : scene_snapshot_.couplings) {
        append(coupling.scene_path);
        append_integer(coupling.stable_id);
        append_integer(coupling.enabled);
        append(coupling.rigid_link_path);
        append_integer(coupling.mode);
        append_real(coupling.force_scale);
        append_real(coupling.torque_scale);
    }
    return fmt::format("fnv1a64:{:016x}", digest);
}

bool PhysicsWorld::ValidateCheckpoint(
        const Ref<PhysicsRuntimeCheckpoint>& checkpoint,
        const std::vector<std::size_t>& environment_indices,
        std::vector<std::size_t>* resolved_indices,
        std::string* error) const {
    if (!checkpoint.IsValid()) {
        *error = "Runtime checkpoint is null.";
        return false;
    }
    if (checkpoint->schema_version_ != 2) {
        *error = fmt::format(
                "Runtime checkpoint schema {} is unsupported; expected 2.",
                checkpoint->schema_version_);
        return false;
    }
    if (checkpoint->backend_ != GetBackendType()) {
        *error = "Runtime checkpoint belongs to a different physics backend.";
        return false;
    }
    const std::size_t environment_count = GetEnvironmentCount();
    if (checkpoint->environment_count_ != environment_count ||
        checkpoint->scene_states_.size() != environment_count) {
        *error = fmt::format(
                "Runtime checkpoint has {} environment(s), but this world has {}.",
                checkpoint->environment_count_,
                environment_count);
        return false;
    }
    const RealType dt_tolerance = std::numeric_limits<RealType>::epsilon() *
                                  std::max<RealType>(1.0, std::abs(settings_.fixed_time_step));
    if (!std::isfinite(checkpoint->fixed_time_step_) ||
        std::abs(checkpoint->fixed_time_step_ - settings_.fixed_time_step) > dt_tolerance) {
        *error = "Runtime checkpoint fixed dt does not match this world.";
        return false;
    }
    if (checkpoint->artifact_digest_ != GetCheckpointCompatibilityKey()) {
        *error = "Runtime checkpoint artifact digest does not match this world.";
        return false;
    }

    resolved_indices->clear();
    if (environment_indices.empty()) {
        resolved_indices->resize(environment_count);
        std::iota(resolved_indices->begin(), resolved_indices->end(), std::size_t{0});
        return true;
    }
    std::unordered_set<std::size_t> unique_indices;
    for (const std::size_t environment_index : environment_indices) {
        if (environment_index >= environment_count) {
            *error = fmt::format(
                    "Runtime checkpoint environment index {} is out of range.",
                    environment_index);
            return false;
        }
        if (!unique_indices.insert(environment_index).second) {
            *error = fmt::format(
                    "Runtime checkpoint environment index {} is duplicated.",
                    environment_index);
            return false;
        }
        resolved_indices->push_back(environment_index);
    }
    return true;
}

Ref<PhysicsRuntimeCheckpoint> PhysicsWorld::CaptureCheckpoint() const {
    const std::size_t environment_count = GetEnvironmentCount();
    if (environment_count == 0) {
        return {};
    }
    Ref<PhysicsRuntimeCheckpoint> checkpoint = MakeRef<PhysicsRuntimeCheckpoint>();
    checkpoint->backend_ = GetBackendType();
    checkpoint->artifact_digest_ = GetCheckpointCompatibilityKey();
    checkpoint->environment_count_ = environment_count;
    checkpoint->fixed_time_step_ = settings_.fixed_time_step;
    checkpoint->external_forces_ = external_forces_;
    checkpoint->deformable_external_forces_ = deformable_external_forces_;
    checkpoint->scene_states_.reserve(environment_count);
    for (std::size_t environment_index = 0; environment_index < environment_count;
         ++environment_index) {
        const PhysicsSceneState* state = GetEnvironmentState(environment_index);
        if (state == nullptr) {
            return {};
        }
        checkpoint->scene_states_.push_back(*state);
    }
    return checkpoint;
}

bool PhysicsWorld::RestoreCheckpoint(
        const Ref<PhysicsRuntimeCheckpoint>& checkpoint,
        const std::vector<std::size_t>& environment_indices) {
    std::vector<std::size_t> resolved_indices;
    std::string error;
    if (!ValidateCheckpoint(checkpoint, environment_indices, &resolved_indices, &error)) {
        SetLastError(std::move(error));
        return false;
    }
    if (resolved_indices.size() != 1 || resolved_indices.front() != 0) {
        SetLastError("This physics backend only supports restoring environment 0.");
        return false;
    }
    scene_state_ = checkpoint->scene_states_.front();
    external_forces_ = checkpoint->external_forces_;
    deformable_external_forces_ = checkpoint->deformable_external_forces_;
    last_error_.clear();
    return true;
}

bool PhysicsWorld::StepRobotBatch(const PhysicsRobotBatchStepRequest& request,
                                  PhysicsRobotBatchStepResult& result) {
    GOB_UNUSED(request);
    GOB_UNUSED(result);
    SetLastError("The active physics backend does not provide typed batch robot state extraction.");
    return false;
}

std::size_t PhysicsWorld::ResolveEnvironmentBatchWorkerCount(std::size_t worker_count) const {
    const std::size_t environment_count = GetEnvironmentCount();
    if (environment_count == 0) {
        return 0;
    }
    if (worker_count == 0) {
        worker_count = static_cast<std::size_t>(std::thread::hardware_concurrency());
    }
    if (worker_count == 0) {
        worker_count = 1;
    }
    return std::min(environment_count, worker_count);
}

bool PhysicsWorld::ResetJointState(const std::string& robot_name,
                                   const std::string& joint_name,
                                   RealType position,
                                   RealType velocity) {
    return ResetJointStateIn(scene_state_, robot_name, joint_name, position, velocity);
}

bool PhysicsWorld::ResetEnvironmentJointState(std::size_t environment_index,
                                              const std::string& robot_name,
                                              const std::string& joint_name,
                                              RealType position,
                                              RealType velocity) {
    if (environment_index != 0) {
        SetLastError(fmt::format("Environment index {} is out of range.", environment_index));
        return false;
    }

    return ResetJointState(robot_name, joint_name, position, velocity);
}

bool PhysicsWorld::ResetLinkState(const std::string& robot_name,
                                  const std::string& link_name,
                                  const Vector3& position,
                                  const Quaternion& orientation,
                                  const Vector3& linear_velocity,
                                  const Vector3& angular_velocity) {
    const bool reset = ResetLinkStateIn(scene_state_,
                                        robot_name,
                                        link_name,
                                        position,
                                        orientation,
                                        linear_velocity,
                                        angular_velocity);
    if (reset) {
        scene_state_.has_step_interval = false;
        scene_state_.dynamics_interval_start_time_s = scene_state_.simulation_time_s;
        scene_state_.dynamics_interval_end_time_s = scene_state_.simulation_time_s;
        UpdateSensorGlobalTransformsAndRaycastSensors(
                scene_state_, scene_state_.simulation_time_s, 0, true);
    }
    return reset;
}

bool PhysicsWorld::ResetEnvironmentLinkState(std::size_t environment_index,
                                             const std::string& robot_name,
                                             const std::string& link_name,
                                             const Vector3& position,
                                             const Quaternion& orientation,
                                             const Vector3& linear_velocity,
                                             const Vector3& angular_velocity) {
    if (environment_index != 0) {
        SetLastError(fmt::format("Environment index {} is out of range.", environment_index));
        return false;
    }

    return ResetLinkState(robot_name, link_name, position, orientation, linear_velocity, angular_velocity);
}

bool PhysicsWorld::WriteEnvironmentLinkVelocity(std::size_t environment_index,
                                                const std::string& robot_name,
                                                const std::string& link_name,
                                                const Vector3& linear_velocity,
                                                const Vector3& angular_velocity) {
    const PhysicsSceneState* state = GetEnvironmentState(environment_index);
    if (state == nullptr) {
        SetLastError(fmt::format("Environment index {} is out of range.", environment_index));
        return false;
    }

    for (const PhysicsRobotState& robot : state->robots) {
        if (robot.name != robot_name) {
            continue;
        }
        for (const PhysicsLinkState& link : robot.links) {
            if (link.link_name != link_name) {
                continue;
            }
            return ResetEnvironmentLinkState(environment_index,
                                             robot_name,
                                             link_name,
                                             link.global_transform.translation(),
                                             link.global_transform.GetQuaternion(),
                                             linear_velocity,
                                             angular_velocity);
        }
    }

    SetLastError(fmt::format("Cannot set velocity for missing link '{}::{}'.", robot_name, link_name));
    return false;
}

bool PhysicsWorld::ResetEnvironmentRobotStates(const std::vector<PhysicsEnvironmentRobotResetState>& reset_states) {
    for (const PhysicsEnvironmentRobotResetState& reset_state : reset_states) {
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
        if (!ResetEnvironment(reset_state.environment_index)) {
            return false;
        }
        if (!ResetEnvironmentLinkState(reset_state.environment_index,
                                       reset_state.robot_name,
                                       reset_state.base_link_name,
                                       reset_state.base_position,
                                       reset_state.base_orientation,
                                       reset_state.base_linear_velocity,
                                       reset_state.base_angular_velocity)) {
            return false;
        }
        for (std::size_t joint_index = 0; joint_index < reset_state.joint_names.size(); ++joint_index) {
            if (!ResetEnvironmentJointState(reset_state.environment_index,
                                            reset_state.robot_name,
                                            reset_state.joint_names[joint_index],
                                            reset_state.joint_positions[joint_index],
                                            reset_state.joint_velocities[joint_index])) {
                return false;
            }
        }
        for (std::size_t joint_index = 0; joint_index < reset_state.joint_position_targets.size(); ++joint_index) {
            if (!SetEnvironmentJointControl(reset_state.environment_index,
                                            reset_state.robot_name,
                                            reset_state.joint_names[joint_index],
                                            PhysicsJointControlMode::Position,
                                            reset_state.joint_position_targets[joint_index])) {
                return false;
            }
        }
    }

    last_error_.clear();
    return true;
}

bool PhysicsWorld::SetJointControl(const std::string& robot_name,
                                   const std::string& joint_name,
                                   PhysicsJointControlMode control_mode,
                                   RealType target) {
    return SetJointControlIn(scene_state_, robot_name, joint_name, control_mode, target);
}

bool PhysicsWorld::SetEnvironmentJointControl(std::size_t environment_index,
                                              const std::string& robot_name,
                                              const std::string& joint_name,
                                              PhysicsJointControlMode control_mode,
                                              RealType target) {
    if (environment_index != 0) {
        SetLastError(fmt::format("Environment index {} is out of range.", environment_index));
        return false;
    }

    return SetJointControl(robot_name, joint_name, control_mode, target);
}

bool PhysicsWorld::SetJointCommand(const std::string& robot_name,
                                   const std::string& joint_name,
                                   const JointControllerCommand& command) {
    return SetJointCommandIn(scene_state_, robot_name, joint_name, command);
}

bool PhysicsWorld::SetEnvironmentJointCommand(std::size_t environment_index,
                                              const std::string& robot_name,
                                              const std::string& joint_name,
                                              const JointControllerCommand& command) {
    if (environment_index != 0) {
        SetLastError(fmt::format("Environment index {} is out of range.", environment_index));
        return false;
    }

    return SetJointCommand(robot_name, joint_name, command);
}

bool PhysicsWorld::SetJointGains(const std::string& robot_name,
                                 const std::string& joint_name,
                                 const JointControllerGains& gains) {
    return SetJointGainsIn(scene_state_, robot_name, joint_name, gains);
}

bool PhysicsWorld::SetEnvironmentJointGains(std::size_t environment_index,
                                            const std::string& robot_name,
                                            const std::string& joint_name,
                                            const JointControllerGains& gains) {
    if (environment_index != 0) {
        SetLastError(fmt::format("Environment index {} is out of range.", environment_index));
        return false;
    }

    return SetJointGains(robot_name, joint_name, gains);
}

bool PhysicsWorld::ClearJointGains(const std::string& robot_name,
                                   const std::string& joint_name) {
    return ClearJointGainsIn(scene_state_, robot_name, joint_name);
}

bool PhysicsWorld::ClearEnvironmentJointGains(std::size_t environment_index,
                                              const std::string& robot_name,
                                              const std::string& joint_name) {
    if (environment_index != 0) {
        SetLastError(fmt::format("Environment index {} is out of range.", environment_index));
        return false;
    }

    return ClearJointGains(robot_name, joint_name);
}

bool PhysicsWorld::SetEnvironmentJointControls(const std::string& robot_name,
                                               const std::vector<std::string>& joint_names,
                                               PhysicsJointControlMode control_mode,
                                               const std::vector<RealType>& targets,
                                               std::size_t environment_count) {
    if (environment_count != GetEnvironmentCount()) {
        SetLastError(fmt::format("Expected targets for {} environment(s), got {}.",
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
        const std::size_t row_offset = environment_index * joint_names.size();
        for (std::size_t joint_index = 0; joint_index < joint_names.size(); ++joint_index) {
            if (!SetEnvironmentJointControl(environment_index,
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
}

bool PhysicsWorld::SetLinkExternalForceIn(std::vector<PhysicsExternalForce>& target_forces,
                                          const PhysicsSceneState& scene_state,
                                          const std::string& robot_name,
                                          const std::string& link_name,
                                          const Vector3& point,
                                          const Vector3& force) {
    if (!ValidatePhysicsLinkForceTarget(scene_snapshot_, robot_name, link_name, &last_error_)) {
        return false;
    }
    const PhysicsRobotState* robot_state = FindRobotState(scene_state, robot_name);
    if (robot_state == nullptr || FindLinkState(*robot_state, link_name) == nullptr) {
        SetLastError(fmt::format("Cannot apply external force to missing link '{}::{}'.",
                                 robot_name,
                                 link_name));
        return false;
    }

    for (PhysicsExternalForce& external_force : target_forces) {
        if (external_force.robot_name == robot_name && external_force.link_name == link_name) {
            external_force.point = point;
            external_force.local_point = Vector3::Zero();
            external_force.target_point = point;
            external_force.force = force;
            external_force.use_spring = false;
            last_error_.clear();
            return true;
        }
    }

    PhysicsExternalForce external_force;
    external_force.robot_name = robot_name;
    external_force.link_name = link_name;
    external_force.point = point;
    external_force.local_point = Vector3::Zero();
    external_force.target_point = point;
    external_force.force = force;
    external_force.use_spring = false;
    target_forces.push_back(external_force);
    last_error_.clear();
    return true;
}

bool PhysicsWorld::SetLinkSpringForceIn(std::vector<PhysicsExternalForce>& target_forces,
                                        const PhysicsSceneState& scene_state,
                                        const std::string& robot_name,
                                        const std::string& link_name,
                                        const Vector3& local_point,
                                        const Vector3& target_point,
                                        const Vector3& force_hint) {
    if (!ValidatePhysicsLinkForceTarget(scene_snapshot_, robot_name, link_name, &last_error_)) {
        return false;
    }
    const PhysicsRobotState* robot_state = FindRobotState(scene_state, robot_name);
    const PhysicsLinkState* link_state =
            robot_state != nullptr ? FindLinkState(*robot_state, link_name) : nullptr;
    if (link_state == nullptr) {
        SetLastError(fmt::format("Cannot apply external force to missing link '{}::{}'.",
                                 robot_name,
                                 link_name));
        return false;
    }

    const Vector3 point = link_state->global_transform * local_point;
    for (PhysicsExternalForce& external_force : target_forces) {
        if (external_force.robot_name == robot_name && external_force.link_name == link_name) {
            external_force.point = point;
            external_force.local_point = local_point;
            external_force.target_point = target_point;
            external_force.force = force_hint;
            external_force.use_spring = true;
            last_error_.clear();
            return true;
        }
    }

    PhysicsExternalForce external_force;
    external_force.robot_name = robot_name;
    external_force.link_name = link_name;
    external_force.point = point;
    external_force.local_point = local_point;
    external_force.target_point = target_point;
    external_force.force = force_hint;
    external_force.use_spring = true;
    target_forces.push_back(external_force);
    last_error_.clear();
    return true;
}

bool PhysicsWorld::SetLinkExternalForce(const std::string& robot_name,
                                        const std::string& link_name,
                                        const Vector3& point,
                                        const Vector3& force) {
    return SetLinkExternalForceIn(external_forces_, scene_state_, robot_name, link_name, point, force);
}

bool PhysicsWorld::SetEnvironmentLinkExternalForce(std::size_t environment_index,
                                                   const std::string& robot_name,
                                                   const std::string& link_name,
                                                   const Vector3& point,
                                                   const Vector3& force) {
    if (environment_index != 0) {
        SetLastError(fmt::format("Environment index {} is out of range.", environment_index));
        return false;
    }
    return SetLinkExternalForce(robot_name, link_name, point, force);
}

bool PhysicsWorld::SetLinkSpringForce(const std::string& robot_name,
                                      const std::string& link_name,
                                      const Vector3& local_point,
                                      const Vector3& target_point,
                                      const Vector3& force_hint) {
    return SetLinkSpringForceIn(
            external_forces_, scene_state_, robot_name, link_name, local_point, target_point, force_hint);
}

bool PhysicsWorld::SetEnvironmentLinkSpringForce(std::size_t environment_index,
                                                 const std::string& robot_name,
                                                 const std::string& link_name,
                                                 const Vector3& local_point,
                                                 const Vector3& target_point,
                                                 const Vector3& force_hint) {
    if (environment_index != 0) {
        SetLastError(fmt::format("Environment index {} is out of range.", environment_index));
        return false;
    }
    return SetLinkSpringForce(robot_name, link_name, local_point, target_point, force_hint);
}

bool PhysicsWorld::SetDeformableExternalForces(
        std::uint64_t stable_id,
        const std::vector<Vector3>& forces) {
    const auto deformable = std::find_if(
            scene_snapshot_.deformables.begin(),
            scene_snapshot_.deformables.end(),
            [stable_id](const PhysicsDeformableSnapshot& candidate) {
                return candidate.stable_id == stable_id;
            });
    if (deformable == scene_snapshot_.deformables.end()) {
        SetLastError(fmt::format(
                "Cannot apply external forces to missing deformable stable ID {}.",
                stable_id));
        return false;
    }
    if (forces.size() != deformable->vertices.size()) {
        SetLastError(fmt::format(
                "Deformable stable ID {} expects {} nodal force(s), got {}.",
                stable_id,
                deformable->vertices.size(),
                forces.size()));
        return false;
    }
    if (!std::ranges::all_of(forces, [](const Vector3& force) { return force.allFinite(); })) {
        SetLastError("Deformable external forces must be finite.");
        return false;
    }

    const auto existing = std::find_if(
            deformable_external_forces_.begin(),
            deformable_external_forces_.end(),
            [stable_id](const PhysicsDeformableExternalForces& candidate) {
                return candidate.stable_id == stable_id;
            });
    if (existing != deformable_external_forces_.end()) {
        existing->forces = forces;
    } else {
        deformable_external_forces_.push_back({stable_id, forces});
    }
    last_error_.clear();
    return true;
}

void PhysicsWorld::ClearDeformableExternalForces() {
    deformable_external_forces_.clear();
}

void PhysicsWorld::ClearExternalForces() {
    external_forces_.clear();
    ClearDeformableExternalForces();
}

bool PhysicsWorld::ClearEnvironmentExternalForces(std::size_t environment_index) {
    if (environment_index != 0) {
        SetLastError(fmt::format("Environment index {} is out of range.", environment_index));
        return false;
    }
    ClearExternalForces();
    last_error_.clear();
    return true;
}

DynamicAttachmentPoolCapacity PhysicsWorld::GetDynamicAttachmentPoolCapacity() const {
    return {};
}

std::uint64_t PhysicsWorld::GetArenaMemoryBytes() const {
    return 0;
}

DynamicAttachmentHandle PhysicsWorld::CreateDynamicAttachment(
        const DynamicAttachmentSpec& spec,
        std::size_t environment_index,
        std::string* out_error) {
    GOB_UNUSED(spec);
    GOB_UNUSED(environment_index);
    SetLastError("Dynamic rigid attachments are not supported by this physics backend.");
    if (out_error != nullptr) {
        *out_error = last_error_;
    }
    return {};
}

bool PhysicsWorld::RebindDynamicAttachment(
        DynamicAttachmentHandle handle,
        const DynamicAttachmentSpec& spec,
        std::size_t environment_index,
        DynamicAttachmentHandle* out_new_handle,
        std::string* out_error) {
    GOB_UNUSED(handle);
    GOB_UNUSED(spec);
    GOB_UNUSED(environment_index);
    if (out_new_handle != nullptr) {
        *out_new_handle = {};
    }
    SetLastError("Dynamic rigid attachments are not supported by this physics backend.");
    if (out_error != nullptr) {
        *out_error = last_error_;
    }
    return false;
}

bool PhysicsWorld::ReleaseDynamicAttachment(
        DynamicAttachmentHandle handle,
        std::size_t environment_index,
        std::string* out_error) {
    GOB_UNUSED(handle);
    GOB_UNUSED(environment_index);
    SetLastError("Dynamic rigid attachments are not supported by this physics backend.");
    if (out_error != nullptr) {
        *out_error = last_error_;
    }
    return false;
}

bool PhysicsWorld::UpdateDynamicAttachmentCompliance(
        DynamicAttachmentHandle handle,
        const DynamicAttachmentCompliance& compliance,
        std::size_t environment_index,
        std::string* out_error) {
    GOB_UNUSED(handle);
    GOB_UNUSED(compliance);
    GOB_UNUSED(environment_index);
    SetLastError("Dynamic rigid attachments are not supported by this physics backend.");
    if (out_error != nullptr) {
        *out_error = last_error_;
    }
    return false;
}

void PhysicsWorld::ClearDynamicAttachments(std::size_t environment_index) {
    GOB_UNUSED(environment_index);
}

const DynamicAttachmentState* PhysicsWorld::GetDynamicAttachmentState(
        DynamicAttachmentHandle handle,
        std::size_t environment_index) const {
    if (!handle.IsValid()) {
        return nullptr;
    }
    const PhysicsSceneState* state = GetEnvironmentState(environment_index);
    if (state == nullptr || handle.slot >= state->dynamic_attachments.size()) {
        return nullptr;
    }
    const DynamicAttachmentState& candidate = state->dynamic_attachments[handle.slot];
    if (!candidate.active || candidate.handle != handle) {
        return nullptr;
    }
    return &candidate;
}

AttachmentPadEngagementResult PhysicsWorld::QueryAttachmentPadEngagement(
        const AttachmentPadRef& pad,
        const AttachmentPadContactOptions& options,
        std::size_t environment_index) const {
    GOB_UNUSED(options);
    GOB_UNUSED(environment_index);
    AttachmentPadEngagementResult result;
    result.pad = pad;
    result.eligible = false;
    result.reject_reason = AttachmentPadRejectReason::UnsupportedBackend;
    result.message = "Attachment pad engagement queries are not supported by this physics backend.";
    return result;
}

DynamicAttachmentHandle PhysicsWorld::AttachAttachmentPad(
        const AttachmentPadRef& pad,
        const AttachmentPadContactOptions& options,
        std::size_t environment_index,
        AttachmentPadEngagementResult* out_engagement,
        std::string* out_error) {
    AttachmentPadEngagementResult result =
            QueryAttachmentPadEngagement(pad, options, environment_index);
    SetLastError(result.message);
    if (out_error != nullptr) {
        *out_error = result.message;
    }
    if (out_engagement != nullptr) {
        *out_engagement = std::move(result);
    }
    return {};
}

bool PhysicsWorld::ReleaseAttachmentPad(
        const AttachmentPadRef& pad,
        std::size_t environment_index,
        std::string* out_error) {
    GOB_UNUSED(pad);
    GOB_UNUSED(environment_index);
    SetLastError("Attachment pad release is not supported by this physics backend.");
    if (out_error != nullptr) {
        *out_error = last_error_;
    }
    return false;
}

const AttachmentPadState* PhysicsWorld::GetAttachmentPadState(
        const AttachmentPadRef& pad,
        std::size_t environment_index) const {
    const PhysicsSceneState* state = GetEnvironmentState(environment_index);
    if (state == nullptr) {
        return nullptr;
    }
    for (const AttachmentPadState& candidate : state->attachment_pads) {
        if (candidate.pad == pad) {
            return &candidate;
        }
    }
    return nullptr;
}

AttachmentPadWrench PhysicsWorld::QueryAttachmentPadWrench(
        const AttachmentPadRef& pad,
        const std::optional<Vector3d>& reference_point_world,
        std::size_t environment_index) const {
    const AttachmentPadState* pad_state = GetAttachmentPadState(pad, environment_index);
    if (pad_state == nullptr) {
        AttachmentPadWrench invalid;
        invalid.wrench_validity = AttachmentWrenchValidity::Invalid;
        invalid.invalid_reason = AttachmentWrenchInvalidReason::InvalidBodyId;
        return invalid;
    }
    if (reference_point_world.has_value() && !reference_point_world->allFinite()) {
        AttachmentPadWrench invalid;
        invalid.constraint_type = pad_state->constraint_type;
        invalid.wrench_validity = AttachmentWrenchValidity::Invalid;
        invalid.invalid_reason = AttachmentWrenchInvalidReason::InvalidBodyFrame;
        return invalid;
    }
    AttachmentPadWrench result = pad_state->wrench;
    if (reference_point_world.has_value()) {
        result.reference_point_world = *reference_point_world;
        result.moment_arm_world = result.anchor_a_world - result.reference_point_world;
    }
    return result;
}

bool PhysicsWorld::SetAttachmentPadObservationFault(
        const AttachmentPadRef& pad,
        bool faulted,
        AttachmentWrenchInvalidReason reason,
        std::size_t environment_index,
        std::string* out_error) {
    GOB_UNUSED(pad);
    GOB_UNUSED(faulted);
    GOB_UNUSED(reason);
    GOB_UNUSED(environment_index);
    SetLastError("Attachment pad observation fault control is not supported by this physics backend.");
    if (out_error != nullptr) {
        *out_error = last_error_;
    }
    return false;
}

bool PhysicsWorld::ApplyDynamicAttachmentCreateWithHandle(
        DynamicAttachmentHandle handle,
        const DynamicAttachmentSpec& spec,
        std::size_t environment_index,
        std::string* out_error) {
    GOB_UNUSED(handle);
    GOB_UNUSED(spec);
    GOB_UNUSED(environment_index);
    SetLastError("Dynamic rigid attachments are not supported by this physics backend.");
    if (out_error != nullptr) {
        *out_error = last_error_;
    }
    return false;
}

bool PhysicsWorld::ApplyDynamicAttachmentRebindWithHandle(
        DynamicAttachmentHandle old_handle,
        DynamicAttachmentHandle new_handle,
        const DynamicAttachmentSpec& spec,
        std::size_t environment_index,
        std::string* out_error) {
    GOB_UNUSED(old_handle);
    GOB_UNUSED(new_handle);
    GOB_UNUSED(spec);
    GOB_UNUSED(environment_index);
    SetLastError("Dynamic rigid attachments are not supported by this physics backend.");
    if (out_error != nullptr) {
        *out_error = last_error_;
    }
    return false;
}

void PhysicsWorld::ApplyDynamicAttachmentClearWithBarrier(
        std::size_t environment_index,
        std::uint64_t generation_barrier) {
    GOB_UNUSED(generation_barrier);
    ClearDynamicAttachments(environment_index);
}

const PhysicsSceneSnapshot& PhysicsWorld::GetSceneSnapshot() const {
    return scene_snapshot_;
}

const PhysicsSceneTopology& PhysicsWorld::GetSceneTopology() const {
    return scene_topology_;
}

const PhysicsSceneArtifact* PhysicsWorld::GetSceneArtifact() const {
    return nullptr;
}

const PhysicsSceneState& PhysicsWorld::GetSceneState() const {
    return scene_state_;
}

bool PhysicsWorld::QueryGeneralizedState(PhysicsGeneralizedState* out_state,
                                         std::size_t environment_index) const {
    GOB_UNUSED(out_state);
    GOB_UNUSED(environment_index);
    return false;
}

PhysicsJointState* PhysicsWorld::FindJointState(const std::string& robot_name,
                                                const std::string& joint_name) {
    return FindJointStateIn(scene_state_, robot_name, joint_name);
}

PhysicsJointState* PhysicsWorld::FindJointStateIn(PhysicsSceneState& scene_state,
                                                  const std::string& robot_name,
                                                  const std::string& joint_name) {
    for (PhysicsRobotState& robot_state : scene_state.robots) {
        if (robot_state.name != robot_name) {
            continue;
        }

        for (PhysicsJointState& joint_state : robot_state.joints) {
            if (joint_state.joint_name == joint_name) {
                return &joint_state;
            }
        }
    }

    return nullptr;
}

PhysicsLinkState* PhysicsWorld::FindMutableLinkState(const std::string& robot_name,
                                                     const std::string& link_name) {
    return FindMutableLinkStateIn(scene_state_, robot_name, link_name);
}

PhysicsLinkState* PhysicsWorld::FindMutableLinkStateIn(PhysicsSceneState& scene_state,
                                                       const std::string& robot_name,
                                                       const std::string& link_name) {
    for (PhysicsRobotState& robot_state : scene_state.robots) {
        if (robot_state.name != robot_name) {
            continue;
        }

        for (PhysicsLinkState& link_state : robot_state.links) {
            if (link_state.link_name == link_name) {
                return &link_state;
            }
        }
    }

    return nullptr;
}

bool PhysicsWorld::ResetJointStateIn(PhysicsSceneState& scene_state,
                                     const std::string& robot_name,
                                     const std::string& joint_name,
                                     RealType position,
                                     RealType velocity) {
    PhysicsJointState* joint_state = FindJointStateIn(scene_state, robot_name, joint_name);
    if (!joint_state) {
        SetLastError(fmt::format("Cannot reset state for missing joint '{}::{}'.", robot_name, joint_name));
        return false;
    }

    joint_state->position = position;
    joint_state->velocity = velocity;
    joint_state->effort = 0.0;
    joint_state->control_mode = PhysicsJointControlMode::Passive;
    joint_state->target_position = position;
    joint_state->target_velocity = 0.0;
    joint_state->target_effort = 0.0;
    joint_state->compensate_bias = false;
    joint_state->commanded_target = 0.0;
    joint_state->applied_target = 0.0;
    joint_state->tracking_error = 0.0;
    joint_state->applied_effort = 0.0;
    joint_state->command_delayed = false;
    joint_state->command_deadband_applied = false;
    joint_state->command_rate_limited = false;
    joint_state->effort_saturated = false;
    last_error_.clear();
    return true;
}

bool PhysicsWorld::ResetLinkStateIn(PhysicsSceneState& scene_state,
                                    const std::string& robot_name,
                                    const std::string& link_name,
                                    const Vector3& position,
                                    const Quaternion& orientation,
                                    const Vector3& linear_velocity,
                                    const Vector3& angular_velocity) {
    PhysicsLinkState* link_state = FindMutableLinkStateIn(scene_state, robot_name, link_name);
    if (!link_state) {
        SetLastError(fmt::format("Cannot reset state for missing link '{}::{}'.", robot_name, link_name));
        return false;
    }

    Quaternion normalized_orientation = orientation;
    if (normalized_orientation.norm() <= CMP_EPSILON) {
        normalized_orientation = Quaternion::Identity();
    } else {
        normalized_orientation.normalize();
    }

    link_state->global_transform.translation() = position;
    link_state->global_transform.linear() = normalized_orientation.toRotationMatrix();
    link_state->linear_velocity = linear_velocity;
    link_state->angular_velocity = angular_velocity;
    last_error_.clear();
    return true;
}

bool PhysicsWorld::SetJointControlIn(PhysicsSceneState& scene_state,
                                     const std::string& robot_name,
                                     const std::string& joint_name,
                                     PhysicsJointControlMode control_mode,
                                     RealType target) {
    PhysicsJointState* joint_state = FindJointStateIn(scene_state, robot_name, joint_name);
    if (!joint_state) {
        SetLastError(fmt::format("Cannot set control for missing joint '{}::{}'.", robot_name, joint_name));
        return false;
    }
    if (!std::isfinite(target)) {
        SetLastError(fmt::format("Cannot set non-finite control target for joint '{}::{}'.",
                                 robot_name,
                                 joint_name));
        return false;
    }

    const bool valid_mode =
            control_mode == PhysicsJointControlMode::Passive ||
            control_mode == PhysicsJointControlMode::Position ||
            control_mode == PhysicsJointControlMode::Velocity ||
            control_mode == PhysicsJointControlMode::Effort;
    if (!valid_mode) {
        SetLastError(fmt::format("Cannot set invalid control mode for joint '{}::{}'.",
                                 robot_name,
                                 joint_name));
        return false;
    }

    joint_state->control_mode = control_mode;
    joint_state->compensate_bias = false;
    switch (control_mode) {
        case PhysicsJointControlMode::Passive:
            joint_state->target_position = joint_state->position;
            joint_state->target_velocity = 0.0;
            joint_state->target_effort = 0.0;
            break;
        case PhysicsJointControlMode::Position:
            joint_state->target_position = target;
            joint_state->target_velocity = 0.0;
            joint_state->target_effort = 0.0;
            break;
        case PhysicsJointControlMode::Velocity:
            joint_state->target_position = joint_state->position;
            joint_state->target_velocity = target;
            joint_state->target_effort = 0.0;
            break;
        case PhysicsJointControlMode::Effort:
            joint_state->target_position = joint_state->position;
            joint_state->target_velocity = 0.0;
            joint_state->target_effort = target;
            break;
    }

    last_error_.clear();
    return true;
}

bool PhysicsWorld::SetJointCommandIn(PhysicsSceneState& scene_state,
                                     const std::string& robot_name,
                                     const std::string& joint_name,
                                     const JointControllerCommand& command) {
    std::string error;
    if (!ValidateJointControllerCommand(command, &error)) {
        SetLastError(std::move(error));
        return false;
    }
    PhysicsJointState* joint_state = FindJointStateIn(scene_state, robot_name, joint_name);
    if (!joint_state) {
        SetLastError(fmt::format("Cannot set command for missing joint '{}::{}'.", robot_name, joint_name));
        return false;
    }

    joint_state->control_mode = command.mode;
    switch (command.mode) {
        case PhysicsJointControlMode::Passive:
            joint_state->target_position = joint_state->position;
            joint_state->target_velocity = 0.0;
            joint_state->target_effort = 0.0;
            joint_state->compensate_bias = false;
            break;
        case PhysicsJointControlMode::Position:
            joint_state->target_position = command.target_position;
            joint_state->target_velocity = command.target_velocity;
            joint_state->target_effort = command.target_effort;
            joint_state->compensate_bias = command.compensate_bias;
            break;
        case PhysicsJointControlMode::Velocity:
            joint_state->target_position = joint_state->position;
            joint_state->target_velocity = command.target_velocity;
            joint_state->target_effort = command.target_effort;
            joint_state->compensate_bias = command.compensate_bias;
            break;
        case PhysicsJointControlMode::Effort:
            joint_state->target_position = joint_state->position;
            joint_state->target_velocity = 0.0;
            joint_state->target_effort = command.target_effort;
            joint_state->compensate_bias = command.compensate_bias;
            break;
    }

    last_error_.clear();
    return true;
}

bool PhysicsWorld::SetJointGainsIn(PhysicsSceneState& scene_state,
                                   const std::string& robot_name,
                                   const std::string& joint_name,
                                   const JointControllerGains& gains) {
    std::string error;
    if (!ValidateJointControllerGains(gains, &error)) {
        SetLastError(std::move(error));
        return false;
    }
    PhysicsJointState* joint_state = FindJointStateIn(scene_state, robot_name, joint_name);
    if (!joint_state) {
        SetLastError(fmt::format("Cannot set gains for missing joint '{}::{}'.", robot_name, joint_name));
        return false;
    }

    joint_state->joint_gains_override = gains;
    last_error_.clear();
    return true;
}

bool PhysicsWorld::ClearJointGainsIn(PhysicsSceneState& scene_state,
                                     const std::string& robot_name,
                                     const std::string& joint_name) {
    PhysicsJointState* joint_state = FindJointStateIn(scene_state, robot_name, joint_name);
    if (!joint_state) {
        SetLastError(fmt::format("Cannot clear gains for missing joint '{}::{}'.", robot_name, joint_name));
        return false;
    }

    joint_state->joint_gains_override.reset();
    last_error_.clear();
    return true;
}

PhysicsSceneState PhysicsWorld::MakeSceneStateFromSnapshot() const {
    PhysicsSceneState scene_state;
    scene_state.robots.reserve(scene_snapshot_.robots.size());

    for (const PhysicsRobotSnapshot& robot_snapshot : scene_snapshot_.robots) {
        PhysicsRobotState robot_state;
        robot_state.name = robot_snapshot.name;
        robot_state.links.reserve(robot_snapshot.links.size());
        robot_state.joints.reserve(robot_snapshot.joints.size());

        for (const PhysicsLinkSnapshot& link_snapshot : robot_snapshot.links) {
            PhysicsLinkState link_state;
            link_state.robot_name = robot_snapshot.name;
            link_state.link_name = link_snapshot.name;
            link_state.role = link_snapshot.role;
            link_state.global_transform = link_snapshot.global_transform;
            link_state.linear_velocity = link_snapshot.initial_linear_velocity;
            link_state.angular_velocity = link_snapshot.initial_angular_velocity;
            robot_state.links.emplace_back(std::move(link_state));
            ++scene_state.total_link_count;
        }

        for (const PhysicsJointSnapshot& joint_snapshot : robot_snapshot.joints) {
            PhysicsJointState joint_state;
            joint_state.robot_name = robot_snapshot.name;
            joint_state.joint_name = joint_snapshot.name;
            joint_state.joint_type = joint_snapshot.joint_type;
            const RealType start_position = joint_snapshot.has_authored_initial_position
                                                    ? joint_snapshot.initial_position
                                                    : joint_snapshot.joint_position;
            joint_state.position = start_position;
            joint_state.velocity = joint_snapshot.initial_velocity;
            joint_state.control_mode = JointDriveModeToControlMode(joint_snapshot.drive_mode);
            joint_state.target_position = start_position;
            joint_state.target_velocity =
                    joint_state.control_mode == PhysicsJointControlMode::Velocity
                            ? joint_snapshot.initial_velocity
                            : RealType{0.0};
            robot_state.joints.emplace_back(std::move(joint_state));
            ++scene_state.total_joint_count;
        }

        for (const PhysicsSensorSnapshot& sensor_snapshot : robot_snapshot.sensors) {
            robot_state.sensors.emplace_back(MakeSensorStateFromSnapshot(sensor_snapshot, robot_snapshot.name));
            ++scene_state.total_sensor_count;
        }

        for (const PhysicsAttachmentPadSnapshot& pad_snapshot : robot_snapshot.attachment_pads) {
            AttachmentPadState pad_state;
            pad_state.pad = {pad_snapshot.robot_name, pad_snapshot.name};
            pad_state.host_link_name = pad_snapshot.link_name;
            pad_state.mechanism = pad_snapshot.mechanism;
            pad_state.constraint_type = pad_snapshot.constraint_type;
            pad_state.enabled = pad_snapshot.enabled;
            pad_state.wrench.constraint_type = pad_snapshot.constraint_type;
            pad_state.wrench.wrench_validity = AttachmentWrenchValidity::Unattached;
            pad_state.overload.status = AttachmentPadLoadStatus::Unattached;
            pad_state.overload.overload_break_time_s = pad_snapshot.overload_break_time_s;
            scene_state.attachment_pads.emplace_back(std::move(pad_state));
        }

        scene_state.robots.emplace_back(std::move(robot_state));
    }

    for (const PhysicsSensorSnapshot& sensor_snapshot : scene_snapshot_.loose_sensors) {
        scene_state.loose_sensors.emplace_back(MakeSensorStateFromSnapshot(sensor_snapshot));
        ++scene_state.total_sensor_count;
    }

    scene_state.deformables.reserve(scene_snapshot_.deformables.size());
    for (const PhysicsDeformableSnapshot& deformable_snapshot : scene_snapshot_.deformables) {
        PhysicsDeformableState deformable_state;
        deformable_state.stable_id = deformable_snapshot.stable_id;
        deformable_state.local_vertices = deformable_snapshot.vertices;
        deformable_state.local_velocities.assign(
                deformable_snapshot.vertices.size(), Vector3::Zero());
        scene_state.deformables.emplace_back(std::move(deformable_state));
        ++scene_state.total_deformable_count;
    }

    return scene_state;
}

PhysicsSceneTopology PhysicsWorld::MakeSceneTopologyFromSnapshot() const {
    PhysicsSceneTopology topology;
    topology.robots.reserve(scene_snapshot_.robots.size());

    for (std::size_t robot_index = 0; robot_index < scene_snapshot_.robots.size(); ++robot_index) {
        const PhysicsRobotSnapshot& robot_snapshot = scene_snapshot_.robots[robot_index];
        PhysicsRobotTopology robot_topology;
        robot_topology.index = robot_index;
        robot_topology.name = robot_snapshot.name;
        robot_topology.links.reserve(robot_snapshot.links.size());
        robot_topology.joints.reserve(robot_snapshot.joints.size());

        for (std::size_t link_index = 0; link_index < robot_snapshot.links.size(); ++link_index) {
            const PhysicsLinkSnapshot& link_snapshot = robot_snapshot.links[link_index];
            PhysicsLinkTopology link_topology;
            link_topology.index = link_index;
            link_topology.scene_index = topology.total_link_count++;
            link_topology.name = link_snapshot.name;
            link_topology.role = link_snapshot.role;
            robot_topology.links.emplace_back(std::move(link_topology));
        }

        const auto find_link_index = [&](const std::string& name) {
            if (name.empty()) {
                return kInvalidPhysicsTopologyIndex;
            }
            for (std::size_t link_index = 0; link_index < robot_topology.links.size(); ++link_index) {
                if (robot_topology.links[link_index].name == name) {
                    return link_index;
                }
            }
            return kInvalidPhysicsTopologyIndex;
        };

        for (std::size_t joint_index = 0; joint_index < robot_snapshot.joints.size(); ++joint_index) {
            const PhysicsJointSnapshot& joint_snapshot = robot_snapshot.joints[joint_index];
            PhysicsJointTopology joint_topology;
            joint_topology.index = joint_index;
            joint_topology.scene_index = topology.total_joint_count++;
            joint_topology.name = joint_snapshot.name;
            joint_topology.joint_type = joint_snapshot.joint_type;
            joint_topology.parent_link = joint_snapshot.parent_link;
            joint_topology.child_link = joint_snapshot.child_link;
            joint_topology.parent_link_index = find_link_index(joint_snapshot.parent_link);
            joint_topology.child_link_index = find_link_index(joint_snapshot.child_link);

            if (joint_topology.parent_link_index != kInvalidPhysicsTopologyIndex) {
                robot_topology.links[joint_topology.parent_link_index]
                        .outgoing_joint_indices.push_back(joint_index);
            }
            if (joint_topology.child_link_index != kInvalidPhysicsTopologyIndex) {
                robot_topology.links[joint_topology.child_link_index]
                        .incoming_joint_indices.push_back(joint_index);
            }
            robot_topology.joints.emplace_back(std::move(joint_topology));
        }

        topology.robots.emplace_back(std::move(robot_topology));
    }

    return topology;
}

void PhysicsWorld::ResetSceneStateFromSnapshot() {
    scene_state_ = MakeSceneStateFromSnapshot();
    UpdateSensorGlobalTransformsAndRaycastSensors(scene_state_, 0.0);
}

void PhysicsWorld::SetLastError(std::string error) {
    last_error_ = std::move(error);
}

} // namespace gobot

GOBOT_REGISTRATION {

    QuickEnumeration_<PhysicsBackendType>("PhysicsBackendType");
    QuickEnumeration_<PhysicsShapeType>("PhysicsShapeType");
    QuickEnumeration_<PhysicsSensorType>("PhysicsSensorType");
    QuickEnumeration_<PhysicsSensorTimingDomain>("PhysicsSensorTimingDomain");
    QuickEnumeration_<PhysicsJointControlMode>("PhysicsJointControlMode");
    QuickEnumeration_<PhysicsSolverType>("PhysicsSolverType");
    QuickEnumeration_<PhysicsIntegratorType>("PhysicsIntegratorType");
    QuickEnumeration_<PhysicsFrictionConeType>("PhysicsFrictionConeType");
    QuickEnumeration_<PhysicsJacobianType>("PhysicsJacobianType");
    QuickEnumeration_<PhysicsSolverConvergenceStatus>("PhysicsSolverConvergenceStatus");
    QuickEnumeration_<DynamicAttachmentType>("DynamicAttachmentType");
    QuickEnumeration_<DynamicAttachmentPoolMode>("DynamicAttachmentPoolMode");
    QuickEnumeration_<AttachmentWrenchValidity>("AttachmentWrenchValidity");
    QuickEnumeration_<AttachmentWrenchInvalidReason>("AttachmentWrenchInvalidReason");

    Class_<DynamicAttachmentPoolSettings>("DynamicAttachmentPoolSettings")
            .constructor()
            .property("mode", &DynamicAttachmentPoolSettings::mode)
            .property("weld_slot_capacity", &DynamicAttachmentPoolSettings::weld_slot_capacity)
            .property("connect_slot_capacity", &DynamicAttachmentPoolSettings::connect_slot_capacity);

    Class_<DynamicAttachmentCompliance>("DynamicAttachmentCompliance")
            .constructor()
            .property("solref", &DynamicAttachmentCompliance::solref)
            .property("solimp", &DynamicAttachmentCompliance::solimp)
            .property("torquescale", &DynamicAttachmentCompliance::torquescale);

    Class_<PhysicsBackendInfo>("PhysicsBackendInfo")
            .constructor()
            .property("type", &PhysicsBackendInfo::type)
            .property("name", &PhysicsBackendInfo::name)
            .property("available", &PhysicsBackendInfo::available)
            .property("cpu", &PhysicsBackendInfo::cpu)
            .property("gpu", &PhysicsBackendInfo::gpu)
            .property("robotics_focused", &PhysicsBackendInfo::robotics_focused)
            .property("status", &PhysicsBackendInfo::status);

    Class_<MuJoCoSolverSettings>("MuJoCoSolverSettings")
            .constructor()
            .property("solver", &MuJoCoSolverSettings::solver)
            .property("integrator", &MuJoCoSolverSettings::integrator)
            .property("cone", &MuJoCoSolverSettings::cone)
            .property("jacobian", &MuJoCoSolverSettings::jacobian)
            .property("iterations", &MuJoCoSolverSettings::iterations)
            .property("line_search_iterations", &MuJoCoSolverSettings::line_search_iterations)
            .property("no_slip_iterations", &MuJoCoSolverSettings::no_slip_iterations)
            .property("convex_collision_iterations", &MuJoCoSolverSettings::convex_collision_iterations)
            .property("tolerance", &MuJoCoSolverSettings::tolerance)
            .property("line_search_tolerance", &MuJoCoSolverSettings::line_search_tolerance)
            .property("no_slip_tolerance", &MuJoCoSolverSettings::no_slip_tolerance)
            .property("convex_collision_tolerance", &MuJoCoSolverSettings::convex_collision_tolerance)
            .property("impedance_ratio", &MuJoCoSolverSettings::impedance_ratio)
            .property("enable_multiccd", &MuJoCoSolverSettings::enable_multiccd)
            .property("disable_nativeccd", &MuJoCoSolverSettings::disable_nativeccd)
            .property("disable_gravity", &MuJoCoSolverSettings::disable_gravity)
            .property("enable_sleep", &MuJoCoSolverSettings::enable_sleep)
            .property("enable_contact_override", &MuJoCoSolverSettings::enable_contact_override)
            .property("override_margin", &MuJoCoSolverSettings::override_margin)
            .property("override_solref", &MuJoCoSolverSettings::override_solref)
            .property("override_solimp", &MuJoCoSolverSettings::override_solimp)
            .property("override_friction", &MuJoCoSolverSettings::override_friction)
            .property("memory_size_mb", &MuJoCoSolverSettings::memory_size_mb);

    Class_<PhysicsWorldSettings>("PhysicsWorldSettings")
            .constructor()
            .property("gravity", &PhysicsWorldSettings::gravity)
            .property("fixed_time_step", &PhysicsWorldSettings::fixed_time_step)
            .property("default_joint_gains", &PhysicsWorldSettings::default_joint_gains)
            .property("mujoco_solver", &PhysicsWorldSettings::mujoco_solver)
            .property("dynamic_attachment_pool", &PhysicsWorldSettings::dynamic_attachment_pool)
            .property("debug_draw_contacts", &PhysicsWorldSettings::debug_draw_contacts)
            .property("debug_draw_contact_forces", &PhysicsWorldSettings::debug_draw_contact_forces)
            .property("debug_contact_force_scale", &PhysicsWorldSettings::debug_contact_force_scale)
            .property("debug_contact_force_max_length", &PhysicsWorldSettings::debug_contact_force_max_length);

    Class_<PhysicsWorld>("PhysicsWorld")
            .method("is_available", &PhysicsWorld::IsAvailable)
            .method("get_last_error", &PhysicsWorld::GetLastError)
            .method("reset", &PhysicsWorld::Reset)
            .method("step", &PhysicsWorld::Step)
            .method("reset_link_state", &PhysicsWorld::ResetLinkState)
            .method("set_joint_control", &PhysicsWorld::SetJointControl)
            .method("set_joint_command", &PhysicsWorld::SetJointCommand)
            .method("set_joint_gains", &PhysicsWorld::SetJointGains)
            .method("clear_joint_gains", &PhysicsWorld::ClearJointGains);

    gobot::Type::register_wrapper_converter_for_base_classes<Ref<PhysicsWorld>, Ref<RefCounted>>();

};
