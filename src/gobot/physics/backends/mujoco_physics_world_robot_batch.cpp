/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/physics/backends/mujoco_physics_world.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <set>
#include <span>
#include <stdexcept>
#include <unordered_map>

#include "gobot/core/profile.hpp"
#include "gobot/physics/joint_controller.hpp"
#include "gobot/physics/physics_sensor_utils.hpp"
#include "mujoco_compiled_model.hpp"
#include "mujoco_physics_world_internal.hpp"

namespace gobot {
#ifdef GOBOT_HAS_MUJOCO
namespace {

using namespace mujoco_detail;

bool HasNonTrivialActuatorModel(const JointActuatorModel& actuator_model) {
    return actuator_model.command_delay_steps > 0 ||
           actuator_model.command_deadband > 0.0 ||
           actuator_model.command_slew_rate > 0.0 ||
           std::abs(actuator_model.strength_scale - 1.0) > CMP_EPSILON ||
           actuator_model.motor_velocity_limit > 0.0 ||
           actuator_model.motor_stall_effort > 0.0;
}

} // namespace
#endif

bool MuJoCoPhysicsWorld::StepRobotBatch(const PhysicsRobotBatchStepRequest& request,
                                       PhysicsRobotBatchStepResult& arrays) {
#ifdef GOBOT_HAS_MUJOCO
    if (!std::isfinite(settings_.fixed_time_step) || settings_.fixed_time_step <= 0) {
        SetLastError("MuJoCo timestep must be finite and positive.");
        return false;
    }
    const std::size_t environment_count = GetEnvironmentCount();
    if (environment_count == 0) {
        SetLastError("MuJoCo environment batch has not been configured.");
        return false;
    }
    const std::size_t joint_value_count = environment_count * request.joint_names.size();
    if (request.target_positions.size() != joint_value_count) {
        SetLastError(fmt::format("Expected {} batched joint target value(s), got {}.",
                                 joint_value_count,
                                 request.target_positions.size()));
        return false;
    }
    const auto require_optional_size = [this](std::size_t actual,
                                              std::size_t expected,
                                              const char* name) {
        if (actual == 0 || actual == expected) {
            return true;
        }
        SetLastError(fmt::format("Expected {} {} value(s), got {}.", expected, name, actual));
        return false;
    };
    const std::size_t override_link_count = request.override_link_names.size();
    const std::size_t override_shape_count = request.override_shape_names.size();
    if (!require_optional_size(request.joint_position_stiffness.size(),
                               joint_value_count,
                               "joint stiffness") ||
        !require_optional_size(request.joint_velocity_damping.size(),
                               joint_value_count,
                               "joint damping") ||
        !require_optional_size(request.link_mass_delta.size(),
                               environment_count * override_link_count,
                               "link mass delta") ||
        !require_optional_size(request.link_center_of_mass_offset.size(),
                               environment_count * override_link_count * 3,
                               "link center-of-mass offset") ||
        !require_optional_size(request.shape_friction.size(),
                               environment_count * override_shape_count * 3,
                               "shape friction") ||
        !require_optional_size(request.shape_friction_enabled.size(),
                               environment_count * override_shape_count,
                               "shape friction mask") ||
        !require_optional_size(request.external_force.size(),
                               environment_count * 3,
                               "external force") ||
        !require_optional_size(request.external_torque.size(),
                               environment_count * 3,
                               "external torque")) {
        return false;
    }
    const auto validate_nonnegative_finite = [this](const std::vector<RealType>& values,
                                                     const char* name) {
        const auto invalid = std::find_if(values.begin(), values.end(), [](RealType value) {
            return !std::isfinite(value) || value < 0.0;
        });
        if (invalid == values.end()) {
            return true;
        }
        SetLastError(fmt::format("{} values must be finite and non-negative.", name));
        return false;
    };
    if (!validate_nonnegative_finite(request.joint_position_stiffness, "Joint stiffness") ||
        !validate_nonnegative_finite(request.joint_velocity_damping, "Joint damping") ||
        !validate_nonnegative_finite(request.shape_friction, "Shape friction")) {
        return false;
    }
    if (request.shape_friction.empty() && !request.shape_friction_enabled.empty()) {
        SetLastError("A shape friction mask requires shape friction values.");
        return false;
    }
    std::set<std::string> contact_shape_group_names;
    for (const PhysicsContactShapeGroup& group : request.contact_shape_groups) {
        if (group.name.empty() || group.shape_names.empty()) {
            SetLastError("Contact shape groups require a non-empty name and at least one shape.");
            return false;
        }
        if (!contact_shape_group_names.insert(group.name).second) {
            SetLastError("Duplicate contact shape group name '" + group.name + "'.");
            return false;
        }
        if (!std::isfinite(group.force_threshold) || group.force_threshold < 0.0) {
            SetLastError("Contact shape group force thresholds must be finite and non-negative.");
            return false;
        }
    }
    if ((!request.external_force.empty() || !request.external_torque.empty()) &&
        request.external_wrench_link.empty()) {
        SetLastError("A batch external wrench requires external_wrench_link.");
        return false;
    }
    if (!SetEnvironmentJointControls(request.robot_name,
                                     request.joint_names,
                                     PhysicsJointControlMode::Position,
                                     request.target_positions,
                                     environment_count)) {
        return false;
    }

    auto* model = static_cast<mjModel*>(model_);
    if (model == nullptr) {
        SetLastError("MuJoCo model has not been built.");
        return false;
    }

    if (!robot_batch_layout_ || !robot_batch_layout_->Matches(request, model)) {
        auto layout = std::make_unique<RobotBatchLayout>();
        layout->model = model;
        layout->robot_name = request.robot_name;
        layout->base_link = request.base_link;
        layout->requested_link_names = request.link_names;
        layout->joint_names = request.joint_names;
        layout->sensor_names = request.sensor_names;
        layout->override_link_names = request.override_link_names;
        layout->override_shape_names = request.override_shape_names;
        layout->external_wrench_link = request.external_wrench_link;
        for (const PhysicsContactShapeGroup& group : request.contact_shape_groups) {
            layout->contact_group_names.push_back(group.name);
            layout->contact_group_shape_names.push_back(group.shape_names);
        }

        const PhysicsSceneSnapshot& snapshot = GetSceneSnapshot();
        for (; layout->robot_index < snapshot.robots.size(); ++layout->robot_index) {
            if (snapshot.robots[layout->robot_index].name == request.robot_name) {
                layout->robot_snapshot = &snapshot.robots[layout->robot_index];
                break;
            }
        }
        if (layout->robot_snapshot == nullptr) {
            SetLastError("Gobot runtime snapshot has no robot '" + request.robot_name + "'");
            return false;
        }

        const auto link_name_for_binding = [&](const MuJoCoLinkBinding& binding) -> std::string {
            if (binding.robot_index >= scene_state_.robots.size() ||
                binding.link_index >= scene_state_.robots[binding.robot_index].links.size()) {
                return {};
            }
            return scene_state_.robots[binding.robot_index].links[binding.link_index].link_name;
        };
        const auto find_link_binding = [&](const std::string& link_name) -> const MuJoCoLinkBinding* {
            for (const MuJoCoLinkBinding& binding : link_bindings_) {
                if (binding.robot_index == layout->robot_index &&
                    link_name_for_binding(binding) == link_name) {
                    return &binding;
                }
            }
            return nullptr;
        };

        layout->resolved_link_names = request.link_names;
        if (layout->resolved_link_names.empty()) {
            layout->resolved_link_names.reserve(layout->robot_snapshot->links.size());
            for (const PhysicsLinkSnapshot& link : layout->robot_snapshot->links) {
                layout->resolved_link_names.push_back(link.name);
            }
        }

        layout->base_binding = find_link_binding(request.base_link);
        if (layout->base_binding == nullptr) {
            SetLastError("Gobot runtime state robot '" + request.robot_name +
                         "' has no base link '" + request.base_link + "'");
            return false;
        }

        layout->joint_views.reserve(request.joint_names.size());
        for (const std::string& joint_name : request.joint_names) {
            MuJoCoJointBinding* selected_binding = nullptr;
            for (MuJoCoJointBinding& binding : joint_bindings_) {
                if (binding.robot_index != layout->robot_index ||
                    binding.joint_index >= layout->robot_snapshot->joints.size() ||
                    layout->robot_snapshot->joints[binding.joint_index].name != joint_name) {
                    continue;
                }
                selected_binding = &binding;
                break;
            }
            if (selected_binding == nullptr) {
                SetLastError("Gobot runtime snapshot robot '" + request.robot_name +
                             "' has no joint '" + joint_name + "'");
                return false;
            }
            if (selected_binding->joint_type != mjJNT_SLIDE && selected_binding->joint_type != mjJNT_HINGE) {
                SetLastError(fmt::format("Joint '{}' does not support scalar position control.", joint_name));
                return false;
            }
            const PhysicsJointSnapshot& joint_snapshot =
                    layout->robot_snapshot->joints[selected_binding->joint_index];
            layout->joint_views.push_back(
                    {selected_binding, &joint_snapshot, joint_snapshot.lower_limit, joint_snapshot.upper_limit});
        }

        layout->link_views.reserve(layout->resolved_link_names.size());
        for (const std::string& link_name : layout->resolved_link_names) {
            const MuJoCoLinkBinding* binding = find_link_binding(link_name);
            if (binding == nullptr) {
                SetLastError("Gobot runtime state robot '" + request.robot_name +
                             "' has no link '" + link_name + "'");
                return false;
            }
            layout->link_views.push_back({binding});
        }

        layout->sensor_views.reserve(request.sensor_names.size());
        for (const std::string& sensor_name : request.sensor_names) {
            const PhysicsSensorSnapshot* sensor_snapshot = nullptr;
            std::size_t sensor_snapshot_index = 0;
            for (; sensor_snapshot_index < layout->robot_snapshot->sensors.size();
                 ++sensor_snapshot_index) {
                if (layout->robot_snapshot->sensors[sensor_snapshot_index].name == sensor_name) {
                    sensor_snapshot = &layout->robot_snapshot->sensors[sensor_snapshot_index];
                    break;
                }
            }
            if (sensor_snapshot == nullptr) {
                SetLastError("Gobot runtime snapshot robot '" + request.robot_name +
                             "' has no sensor '" + sensor_name + "'");
                return false;
            }
            const MuJoCoSensorBinding* sensor_binding = nullptr;
            for (const MuJoCoSensorBinding& binding : sensor_bindings_) {
                if (binding.robot_index == layout->robot_index &&
                    binding.sensor_index == sensor_snapshot_index) {
                    sensor_binding = &binding;
                    break;
                }
            }
            const MuJoCoLinkBinding* link_binding = find_link_binding(sensor_snapshot->link_name);
            const bool reduce_values =
                    (sensor_snapshot->type == PhysicsSensorType::TerrainHeight ||
                     sensor_snapshot->type == PhysicsSensorType::HeightScanner) &&
                    sensor_snapshot->reduction_mode != RayReductionMode::None;
            const std::size_t value_count =
                    reduce_values ? 1 : sensor_snapshot->channel_names.size();
            const std::size_t hit_count = sensor_snapshot->sample_offsets.size();
            layout->max_sensor_values = std::max(layout->max_sensor_values, value_count);
            layout->max_sensor_hits = std::max(layout->max_sensor_hits, hit_count);
            layout->sensor_views.push_back(
                    {sensor_snapshot, sensor_binding, link_binding, value_count, hit_count});
        }

        for (std::size_t link_index = 0; link_index < layout->link_views.size(); ++link_index) {
            const MuJoCoLinkBinding* binding = layout->link_views[link_index].binding;
            if (binding != nullptr) {
                layout->link_index_by_body[binding->body_id] =
                        static_cast<std::int32_t>(link_index);
            }
        }

        layout->override_link_bindings.reserve(request.override_link_names.size());
        for (const std::string& link_name : request.override_link_names) {
            const MuJoCoLinkBinding* binding = find_link_binding(link_name);
            if (binding == nullptr) {
                SetLastError("Gobot runtime state robot '" + request.robot_name +
                             "' has no override link '" + link_name + "'");
                return false;
            }
            layout->override_link_bindings.push_back(binding);
        }

        if (!request.external_wrench_link.empty()) {
            layout->external_wrench_binding =
                    find_link_binding(request.external_wrench_link);
            if (layout->external_wrench_binding == nullptr) {
                SetLastError("Gobot runtime state robot '" + request.robot_name +
                             "' has no external-wrench link '" +
                             request.external_wrench_link + "'");
                return false;
            }
        }

        layout->body_is_robot.assign(static_cast<std::size_t>(model->nbody), 0);
        for (const MuJoCoLinkBinding& binding : link_bindings_) {
            if (binding.robot_index == layout->robot_index &&
                binding.body_id >= 0 &&
                binding.body_id < model->nbody) {
                layout->body_is_robot[static_cast<std::size_t>(binding.body_id)] = 1;
            }
        }

        std::unordered_map<std::string, int> geom_by_shape_name;
        const std::string robot_prefix = GetRobotPrefix(layout->robot_index);
        for (const PhysicsLinkSnapshot& link : layout->robot_snapshot->links) {
            for (std::size_t shape_index = 0;
                 shape_index < link.collision_shapes.size();
                 ++shape_index) {
                const PhysicsShapeSnapshot& shape = link.collision_shapes[shape_index];
                const std::string runtime_name =
                        mujoco_detail::ResolveRobotShapeMuJoCoName(robot_prefix, link, shape, shape_index);
                const int geom_id = mj_name2id(model, mjOBJ_GEOM, runtime_name.c_str());
                if (geom_id < 0) {
                    continue;
                }
                layout->shape_index_by_geom[geom_id] =
                        static_cast<std::int32_t>(layout->shape_names.size());
                layout->shape_names.push_back(shape.name.empty() ? runtime_name : shape.name);
                layout->shape_paths.push_back(shape.scene_path);
                layout->shape_stable_ids.push_back(shape.stable_id);
                if (!shape.name.empty()) {
                    geom_by_shape_name.emplace(shape.name, geom_id);
                }
            }
        }

        layout->override_shape_geom_ids.reserve(request.override_shape_names.size());
        for (const std::string& shape_name : request.override_shape_names) {
            const auto geom = geom_by_shape_name.find(shape_name);
            if (geom == geom_by_shape_name.end()) {
                SetLastError("Gobot runtime state robot '" + request.robot_name +
                             "' has no override collision shape '" + shape_name + "'");
                return false;
            }
            layout->override_shape_geom_ids.push_back(geom->second);
        }

        layout->contact_shape_groups_by_geom.resize(static_cast<std::size_t>(model->ngeom));
        for (std::size_t group_index = 0;
             group_index < request.contact_shape_groups.size();
             ++group_index) {
            for (const std::string& shape_name :
                 request.contact_shape_groups[group_index].shape_names) {
                const auto geom = geom_by_shape_name.find(shape_name);
                if (geom == geom_by_shape_name.end()) {
                    SetLastError("Gobot runtime state robot '" + request.robot_name +
                                 "' has no contact-group collision shape '" + shape_name + "'");
                    return false;
                }
                std::vector<std::size_t>& memberships =
                        layout->contact_shape_groups_by_geom[
                                static_cast<std::size_t>(geom->second)];
                if (std::find(memberships.begin(), memberships.end(), group_index) ==
                    memberships.end()) {
                    memberships.push_back(group_index);
                }
            }
        }
        robot_batch_layout_ = std::move(layout);
    }

    using SensorView = RobotBatchLayout::SensorView;
    const RobotBatchLayout& layout = *robot_batch_layout_;
    const MuJoCoLinkBinding* base_binding = layout.base_binding;
    const std::vector<std::string>& resolved_link_names = layout.resolved_link_names;
    const std::vector<RobotBatchLayout::JointView>& joint_views = layout.joint_views;
    const std::vector<RobotBatchLayout::LinkView>& link_views = layout.link_views;
    const std::vector<RobotBatchLayout::SensorView>& sensor_views = layout.sensor_views;
    const std::size_t max_sensor_values = layout.max_sensor_values;
    const std::size_t max_sensor_hits = layout.max_sensor_hits;
    const auto& link_index_by_body = layout.link_index_by_body;
    const auto& override_link_bindings = layout.override_link_bindings;
    const MuJoCoLinkBinding* external_wrench_binding = layout.external_wrench_binding;
    const auto& body_is_robot = layout.body_is_robot;
    const auto& shape_names = layout.shape_names;
    const auto& shape_index_by_geom = layout.shape_index_by_geom;
    const auto& override_shape_geom_ids = layout.override_shape_geom_ids;
    const auto& resolved_contact_shape_group_names = layout.contact_group_names;
    const auto& contact_shape_groups_by_geom = layout.contact_shape_groups_by_geom;
    std::vector<RealType> contact_shape_group_force_thresholds;
    contact_shape_group_force_thresholds.reserve(request.contact_shape_groups.size());
    for (const PhysicsContactShapeGroup& group : request.contact_shape_groups) {
        contact_shape_group_force_thresholds.push_back(group.force_threshold);
    }

    const std::size_t link_count = link_views.size();
    std::vector<std::int32_t> link_contact_tick_count =
            std::move(arrays.link_contact_tick_count);
    link_contact_tick_count.assign(environment_count * link_count, 0);
    std::vector<std::int32_t> shape_contact_tick_count =
            std::move(arrays.shape_contact_tick_count);
    shape_contact_tick_count.assign(environment_count * shape_names.size(), 0);
    std::vector<std::int32_t> contact_shape_group_tick_count =
            std::move(arrays.contact_shape_group_tick_count);
    contact_shape_group_tick_count.assign(
            environment_count * request.contact_shape_groups.size(),
            0);
    std::vector<std::uint8_t> contact_shape_group_history =
            std::move(arrays.contact_shape_group_history);
    contact_shape_group_history.assign(
            environment_count * request.contact_shape_groups.size() *
                    static_cast<std::size_t>(request.ticks),
            0);
    std::vector<std::int32_t> self_contact_tick_count =
            std::move(arrays.self_contact_tick_count);
    self_contact_tick_count.assign(environment_count, 0);

    const std::size_t active_link_count =
            request.collect_contact_history ? environment_count * link_count : 0;
    const std::size_t active_shape_count =
            request.collect_contact_history ? environment_count * shape_names.size() : 0;
    const std::size_t active_shape_group_count =
            request.collect_contact_history
                    ? environment_count * request.contact_shape_groups.size()
                    : 0;
    std::vector<std::uint8_t> active_link_scratch(active_link_count, 0);
    std::vector<std::uint8_t> active_shape_scratch(
            active_shape_count,
            0);
    std::vector<std::uint8_t> active_shape_group_scratch(
            active_shape_group_count,
            0);

    const auto uses_default_damping = [&](const MuJoCoJointBinding& binding) {
        return request.joint_velocity_damping.empty() && binding.velocity_actuator_id < 0 &&
               binding.position_damping <= 0.0 && binding.passive_damping <= 0.0 &&
               settings_.default_joint_gains.velocity_damping > 0.0;
    };
    bool requires_per_tick_control = false;
    for (const RobotBatchLayout::JointView& joint_view : joint_views) {
        MuJoCoJointBinding* binding = joint_view.binding;
        if (binding->controllers.size() < environment_count) {
            binding->controllers.resize(environment_count, JointController(settings_.default_joint_gains));
        }
        if (joint_view.snapshot != nullptr) {
            for (std::size_t env = 0; env < environment_count; ++env) {
                binding->controllers[env].SetActuatorModel(joint_view.snapshot->actuator_model);
            }
            if (HasNonTrivialActuatorModel(joint_view.snapshot->actuator_model)) {
                requires_per_tick_control = true;
            }
        }
        if (binding->position_actuator_id < 0 || uses_default_damping(*binding)) {
            requires_per_tick_control = true;
        }
    }

    auto apply_batch_joint_controls = [&](std::size_t environment_index, mjModel* env_model, mjData* data) {
        const std::size_t joint_row = environment_index * joint_views.size();
        for (std::size_t joint_index = 0; joint_index < joint_views.size(); ++joint_index) {
            MuJoCoJointBinding* binding = joint_views[joint_index].binding;
            const PhysicsJointSnapshot* joint_snapshot = joint_views[joint_index].snapshot;
            const RealType target_position = request.target_positions[joint_row + joint_index];
            const bool has_override_stiffness = !request.joint_position_stiffness.empty();
            const bool has_override_damping = !request.joint_velocity_damping.empty();

            if (binding->position_actuator_id >= 0) {
                const int actuator_id = binding->position_actuator_id;
                if (actuator_id >= env_model->nu) {
                    throw std::runtime_error(fmt::format(
                            "Joint '{}' has an out-of-range position actuator.",
                            request.joint_names[joint_index]));
                }
                RealType applied_target = target_position;
                RealType strength_scale = 1.0;
                if (joint_snapshot != nullptr && HasNonTrivialActuatorModel(joint_snapshot->actuator_model)) {
                    JointController& controller = binding->controllers[environment_index];
                    JointControllerState controller_state;
                    if (binding->qpos_address >= 0 && binding->qpos_address < env_model->nq) {
                        controller_state.position = static_cast<RealType>(data->qpos[binding->qpos_address]);
                    }
                    if (binding->dof_address >= 0 && binding->dof_address < env_model->nv) {
                        controller_state.velocity = static_cast<RealType>(data->qvel[binding->dof_address]);
                    }
                    JointControllerCommand raw_command;
                    raw_command.mode = PhysicsJointControlMode::Position;
                    raw_command.target_position = target_position;
                    const JointControllerCommand processed =
                            controller.ProcessCommand(controller_state, raw_command, settings_.fixed_time_step);
                    applied_target = processed.target_position;
                    strength_scale = controller.GetStrengthScaleAtVelocity(controller_state.velocity);
                }

                const RealType base_stiffness =
                        has_override_stiffness
                                ? request.joint_position_stiffness[joint_row + joint_index]
                                : (binding->position_stiffness > 0.0
                                           ? binding->position_stiffness
                                           : settings_.default_joint_gains.position_stiffness);
                const RealType base_damping =
                        has_override_damping
                                ? request.joint_velocity_damping[joint_row + joint_index]
                                : binding->position_damping;
                SetPositionActuator(env_model, data, actuator_id, applied_target,
                                    base_stiffness * strength_scale, binding->position_actuator_is_standard,
                                    base_damping * strength_scale);
                if (binding->velocity_actuator_id >= 0 && settings_.default_joint_gains.velocity_damping > 0.0) {
                    const RealType damping = binding->velocity_damping > 0.0
                                                     ? binding->velocity_damping
                                                     : settings_.default_joint_gains.velocity_damping;
                    SetVelocityActuator(env_model, data, binding->velocity_actuator_id, 0.0,
                                        damping * strength_scale, binding->velocity_actuator_is_standard);
                } else if (uses_default_damping(*binding) &&
                           binding->dof_address >= 0 &&
                           binding->dof_address < env_model->nv) {
                    data->qfrc_applied[binding->dof_address] =
                            -settings_.default_joint_gains.velocity_damping * data->qvel[binding->dof_address];
                }
                continue;
            }

            if (binding->dof_address < 0 || binding->dof_address >= env_model->nv) {
                throw std::runtime_error(fmt::format(
                        "Joint '{}' has no controllable DOF for position control.",
                        request.joint_names[joint_index]));
            }
            JointController& controller = binding->controllers[environment_index];
            JointControllerGains gains = settings_.default_joint_gains;
            if (has_override_stiffness) {
                gains.position_stiffness = request.joint_position_stiffness[joint_row + joint_index];
            }
            if (has_override_damping) {
                gains.velocity_damping = request.joint_velocity_damping[joint_row + joint_index];
            }
            controller.SetGains(gains);
            JointControllerState controller_state;
            if (binding->qpos_address >= 0 && binding->qpos_address < env_model->nq) {
                controller_state.position = static_cast<RealType>(data->qpos[binding->qpos_address]);
            }
            controller_state.velocity = static_cast<RealType>(data->qvel[binding->dof_address]);
            JointControllerCommand command;
            command.mode = PhysicsJointControlMode::Position;
            command.target_position = target_position;
            const JointControllerLimits limits =
                    joint_snapshot != nullptr ? MakeJointControllerLimits(*joint_snapshot)
                                              : JointControllerLimits{};
            const RealType effort =
                    controller.ComputeEffort(controller_state, command, limits, settings_.fixed_time_step);
            if (binding->motor_actuator_id >= 0) {
                SetMotorActuator(env_model, data, binding->motor_actuator_id, effort);
            } else {
                data->qfrc_applied[binding->dof_address] = effort;
            }
        }
    };

    std::vector<std::uint8_t> constants_changed_by_environment(environment_count, 0);
    const bool prepared = RunEnvironmentBatchTask(
            environment_count,
            request.worker_count,
            [&](std::size_t environment_index) {
                mujoco_detail::MuJoCoBatch::Lease runtime_access(batch_runtime_.get(), static_cast<int>(environment_index));
                auto* env_model = static_cast<mjModel*>(ModelForEnvironment(environment_index));
                auto* data = static_cast<mjData*>(DataForEnvironment(environment_index));
                if (env_model == nullptr || data == nullptr) {
                    throw std::runtime_error(fmt::format(
                            "MuJoCo runtime data for environment {} is unavailable.",
                            environment_index));
                }

                ApplyMuJoCoOptions(&env_model->opt, settings_);
                env_model->opt.timestep = settings_.fixed_time_step;
                if (request.ticks > 0 && env_model->nv > 0) {
                    mju_zero(data->qfrc_applied, env_model->nv);
                }
                if (env_model->nbody > 0) {
                    mju_zero(data->xfrc_applied, 6 * env_model->nbody);
                }

                if (request.ticks > 0 && !requires_per_tick_control) {
                    apply_batch_joint_controls(environment_index, env_model, data);
                }

                bool constants_changed = false;
                for (std::size_t link_index = 0; link_index < override_link_bindings.size(); ++link_index) {
                    const int body_id = override_link_bindings[link_index]->body_id;
                    if (body_id < 0 || body_id >= env_model->nbody) {
                        continue;
                    }
                    const std::size_t scalar_offset =
                            environment_index * override_link_bindings.size() + link_index;
                    if (!request.link_mass_delta.empty()) {
                        const mjtNum desired_mass = std::max<mjtNum>(
                                mjMINVAL,
                                model->body_mass[body_id] + request.link_mass_delta[scalar_offset]);
                        if (std::abs(env_model->body_mass[body_id] - desired_mass) > 1.0e-12) {
                            env_model->body_mass[body_id] = desired_mass;
                            constants_changed = true;
                        }
                    }
                    if (!request.link_center_of_mass_offset.empty()) {
                        const std::size_t vector_offset = scalar_offset * 3;
                        for (int axis = 0; axis < 3; ++axis) {
                            const mjtNum desired = model->body_ipos[3 * body_id + axis] +
                                                   request.link_center_of_mass_offset[vector_offset + axis];
                            if (std::abs(env_model->body_ipos[3 * body_id + axis] - desired) > 1.0e-12) {
                                env_model->body_ipos[3 * body_id + axis] = desired;
                                constants_changed = true;
                            }
                        }
                    }
                }
                if (!request.shape_friction.empty()) {
                    for (std::size_t shape_index = 0; shape_index < override_shape_geom_ids.size(); ++shape_index) {
                        const int geom_id = override_shape_geom_ids[shape_index];
                        if (geom_id < 0 || geom_id >= env_model->ngeom) {
                            continue;
                        }
                        const std::size_t scalar_offset =
                                environment_index * override_shape_geom_ids.size() + shape_index;
                        const bool enabled = request.shape_friction_enabled.empty() ||
                                             request.shape_friction_enabled[scalar_offset] != 0;
                        const std::size_t vector_offset = scalar_offset * 3;
                        for (int axis = 0; axis < 3; ++axis) {
                            env_model->geom_friction[3 * geom_id + axis] = enabled
                                                                                   ? request.shape_friction[vector_offset + axis]
                                                                                   : model->geom_friction[3 * geom_id + axis];
                        }
                    }
                }

                constants_changed_by_environment[environment_index] = constants_changed;

                if (external_wrench_binding != nullptr) {
                    const int body_id = external_wrench_binding->body_id;
                    const std::size_t vector_offset = environment_index * 3;
                    if (body_id >= 0 && body_id < env_model->nbody) {
                        for (int axis = 0; axis < 3; ++axis) {
                            if (!request.external_force.empty()) {
                                data->xfrc_applied[6 * body_id + axis] +=
                                        request.external_force[vector_offset + axis];
                            }
                            if (!request.external_torque.empty()) {
                                data->xfrc_applied[6 * body_id + 3 + axis] +=
                                        request.external_torque[vector_offset + axis];
                            }
                        }
                    }
                }

            });
    if (!prepared) {
        return false;
    }
    std::vector<int> changed_indices;
    for (std::size_t i = 0; i < environment_count; ++i) {
        if (constants_changed_by_environment[i]) changed_indices.push_back(static_cast<int>(i));
    }
    try {
        batch_runtime_->SetConst(changed_indices);
    } catch (const std::exception& error) {
        SetLastError(error.what());
        return false;
    }
    // Forward and step run inside the native error trap, outside engine
    // callbacks. Capture each tick's contacts before its workspace is reused.
    try {
        for (std::size_t i = 0; i < environment_count; ++i) {
            if (constants_changed_by_environment[i] || (request.ticks == 0 && !request.kinematic_readback)) {
                auto access = batch_runtime_->Access(static_cast<int>(i));
                mujoco_detail::MuJoCoBatch::Forward(batch_runtime_->Model(i), batch_runtime_->Data(i));
            }
        }
        std::vector<std::uint64_t> completed_ticks(environment_count, 0);
        std::function<void(int)> before_tick_callback;
        if (requires_per_tick_control && request.ticks > 0) {
            before_tick_callback = [&](int environment_index) {
                auto* env_model = static_cast<mjModel*>(ModelForEnvironment(environment_index));
                auto* data = static_cast<mjData*>(DataForEnvironment(environment_index));
                if (env_model != nullptr && data != nullptr) {
                    apply_batch_joint_controls(static_cast<std::size_t>(environment_index), env_model, data);
                }
            };
        }
        batch_runtime_->Advance(static_cast<int>(environment_count),
                static_cast<int>(ResolveBatchWorkerCount(request.worker_count, environment_count)),
                request.ticks, before_tick_callback, [&](int environment_index) {
                    if (!request.collect_contact_history || request.ticks == 0) return;
                    const std::uint64_t tick = completed_ticks[environment_index]++;
                    auto* env_model = static_cast<mjModel*>(ModelForEnvironment(environment_index));
                    std::span<std::uint8_t> active_links(
                            active_link_scratch);
                    active_links = active_links.subspan(environment_index * link_count, link_count);
                    std::span<std::uint8_t> active_shapes(
                            active_shape_scratch);
                    active_shapes = active_shapes.subspan(
                            environment_index * shape_names.size(),
                            shape_names.size());
                    std::span<std::uint8_t> active_shape_groups(
                            active_shape_group_scratch);
                    active_shape_groups = active_shape_groups.subspan(
                            environment_index * request.contact_shape_groups.size(),
                            request.contact_shape_groups.size());
                    std::fill(active_links.begin(), active_links.end(), 0);
                    std::fill(active_shapes.begin(), active_shapes.end(), 0);
                    std::fill(active_shape_groups.begin(), active_shape_groups.end(), 0);
                    bool self_contact = false;
                    for (int contact_index = 0; contact_index < static_cast<int>(batch_runtime_->Contacts(static_cast<int>(environment_index)).size()); ++contact_index) {
                        const mjContact& contact = batch_runtime_->Contacts(static_cast<int>(environment_index))[contact_index].value;
                        const int geom_a = contact.geom[0];
                        const int geom_b = contact.geom[1];
                        if (geom_a < 0 || geom_a >= env_model->ngeom ||
                            geom_b < 0 || geom_b >= env_model->ngeom) {
                            continue;
                        }
                        const int body_a = env_model->geom_bodyid[geom_a];
                        const int body_b = env_model->geom_bodyid[geom_b];
                        const bool robot_a = body_a >= 0 &&
                                             body_a < env_model->nbody &&
                                             body_is_robot[static_cast<std::size_t>(body_a)] != 0;
                        const bool robot_b = body_b >= 0 &&
                                             body_b < env_model->nbody &&
                                             body_is_robot[static_cast<std::size_t>(body_b)] != 0;
                        if (!robot_a && !robot_b) {
                            continue;
                        }
                        mjtNum force[6] = {};
                        std::copy_n(batch_runtime_->Contacts(static_cast<int>(environment_index))[contact_index].force.data(), 6, force);
                        const RealType magnitude = std::sqrt(
                                static_cast<RealType>(force[0] * force[0] +
                                                      force[1] * force[1] +
                                                      force[2] * force[2]));
                        if (robot_a && robot_b) {
                            self_contact = self_contact ||
                                           magnitude > request.self_contact_force_threshold;
                            continue;
                        }
                        const int robot_geom = robot_a ? geom_a : geom_b;
                        for (std::size_t group_index :
                             contact_shape_groups_by_geom[static_cast<std::size_t>(robot_geom)]) {
                            if (contact_shape_group_force_thresholds[group_index] <= 0.0 ||
                                magnitude > contact_shape_group_force_thresholds[group_index]) {
                                active_shape_groups[group_index] = 1;
                            }
                        }
                        if (magnitude <= request.ground_contact_force_threshold) {
                            continue;
                        }
                        const int robot_body = robot_a ? body_a : body_b;
                        const auto link = link_index_by_body.find(robot_body);
                        if (link != link_index_by_body.end()) {
                            active_links[static_cast<std::size_t>(link->second)] = 1;
                        }
                        const auto shape = shape_index_by_geom.find(robot_geom);
                        if (shape != shape_index_by_geom.end()) {
                            active_shapes[static_cast<std::size_t>(shape->second)] = 1;
                        }
                    }
                    for (std::size_t link_index = 0; link_index < link_count; ++link_index) {
                        link_contact_tick_count[environment_index * link_count + link_index] +=
                                active_links[link_index] != 0 ? 1 : 0;
                    }
                    for (std::size_t shape_index = 0; shape_index < shape_names.size(); ++shape_index) {
                        shape_contact_tick_count[environment_index * shape_names.size() + shape_index] +=
                                active_shapes[shape_index] != 0 ? 1 : 0;
                    }
                    for (std::size_t group_index = 0; group_index < active_shape_groups.size(); ++group_index) {
                        contact_shape_group_tick_count[
                                environment_index * active_shape_groups.size() + group_index] +=
                                active_shape_groups[group_index] != 0 ? 1 : 0;
                        const std::size_t history_offset =
                                (environment_index * active_shape_groups.size() + group_index) *
                                        static_cast<std::size_t>(request.ticks) +
                                static_cast<std::size_t>(tick);
                        contact_shape_group_history[history_offset] = active_shape_groups[group_index];
                    }
                    self_contact_tick_count[environment_index] += self_contact ? 1 : 0;
                });
    } catch (const std::exception& error) {
        SetLastError(error.what());
        return false;
    }

    if (request.kinematic_readback) {
        try {
            for (std::size_t i = 0; i < environment_count; ++i) {
                auto access = batch_runtime_->Access(static_cast<int>(i));
                mujoco_detail::MuJoCoBatch::RefreshKinematics(batch_runtime_->Model(i), batch_runtime_->Data(i));
            }
        } catch (const std::exception& error) {
            SetLastError(error.what());
            return false;
        }
    }
    std::vector<std::size_t> contact_counts(environment_count, 0);
    std::size_t max_contact_count = 0;
    for (std::size_t environment_index = 0; environment_index < environment_count; ++environment_index) {
        mujoco_detail::MuJoCoBatch::Lease runtime_access(batch_runtime_.get(), static_cast<int>(environment_index));
        auto* env_model = static_cast<mjModel*>(ModelForEnvironment(environment_index));
        auto* data = static_cast<mjData*>(DataForEnvironment(environment_index));
        if (env_model == nullptr || data == nullptr) {
            SetLastError(fmt::format("MuJoCo runtime data for environment {} is unavailable.", environment_index));
            return false;
        }
        for (int contact_index = 0; contact_index < static_cast<int>(batch_runtime_->Contacts(static_cast<int>(environment_index)).size()); ++contact_index) {
            const mjContact& contact = batch_runtime_->Contacts(static_cast<int>(environment_index))[contact_index].value;
            const int geom_id_a = contact.geom[0];
            const int geom_id_b = contact.geom[1];
            if (geom_id_a < 0 || geom_id_a >= env_model->ngeom || geom_id_b < 0 || geom_id_b >= env_model->ngeom) {
                continue;
            }
            const int body_id_a = env_model->geom_bodyid[geom_id_a];
            const int body_id_b = env_model->geom_bodyid[geom_id_b];
            if (link_index_by_body.contains(body_id_a) || link_index_by_body.contains(body_id_b)) {
                ++contact_counts[environment_index];
            }
        }
        max_contact_count = std::max(max_contact_count, contact_counts[environment_index]);
    }

    arrays.robot_name = request.robot_name;
    arrays.base_link = request.base_link;
    arrays.joint_names = request.joint_names;
    arrays.link_names = resolved_link_names;
    arrays.sensor_names = request.sensor_names;
    arrays.shape_names = shape_names;
    arrays.shape_paths = layout.shape_paths;
    arrays.shape_stable_ids = layout.shape_stable_ids;
    arrays.environment_count = environment_count;
    arrays.max_sensor_values = max_sensor_values;
    arrays.max_sensor_hits = max_sensor_hits;
    arrays.max_contact_count = max_contact_count;

    const std::size_t joint_count = joint_views.size();
    const std::size_t sensor_count = sensor_views.size();
    arrays.base_position.assign(environment_count * 3, 0.0);
    arrays.base_quaternion.assign(environment_count * 4, 0.0);
    arrays.base_linear_velocity.assign(environment_count * 3, 0.0);
    arrays.base_angular_velocity.assign(environment_count * 3, 0.0);
    arrays.joint_position.assign(environment_count * joint_count, 0.0);
    arrays.joint_velocity.assign(environment_count * joint_count, 0.0);
    arrays.joint_acceleration.assign(environment_count * joint_count, 0.0);
    arrays.joint_effort.assign(environment_count * joint_count, 0.0);
    arrays.joint_target_position = request.target_positions;
    arrays.joint_target_velocity.assign(environment_count * joint_count, 0.0);
    arrays.joint_target_effort.assign(environment_count * joint_count, 0.0);
    arrays.joint_lower_limit.assign(joint_count, 0.0);
    arrays.joint_upper_limit.assign(joint_count, 0.0);
    arrays.link_position.assign(environment_count * link_count * 3, 0.0);
    arrays.link_quaternion.assign(environment_count * link_count * 4, 0.0);
    arrays.link_linear_velocity.assign(environment_count * link_count * 3, 0.0);
    arrays.link_angular_velocity.assign(environment_count * link_count * 3, 0.0);
    arrays.sensor_value_count.assign(sensor_count, 0);
    arrays.sensor_hit_count.assign(sensor_count, 0);
    arrays.sensor_position.assign(environment_count * sensor_count * 3, 0.0);
    arrays.sensor_quaternion.assign(environment_count * sensor_count * 4, 0.0);
    arrays.sensor_linear_velocity.assign(environment_count * sensor_count * 3, 0.0);
    arrays.sensor_values.assign(environment_count * sensor_count * max_sensor_values, 0.0);
    arrays.sensor_hit.assign(environment_count * sensor_count * max_sensor_hits, 0);
    arrays.sensor_hit_origin.assign(environment_count * sensor_count * max_sensor_hits * 3, 0.0);
    arrays.sensor_hit_point.assign(environment_count * sensor_count * max_sensor_hits * 3, 0.0);
    arrays.sensor_hit_normal.assign(environment_count * sensor_count * max_sensor_hits * 3, 0.0);
    arrays.sensor_hit_distance.assign(environment_count * sensor_count * max_sensor_hits, 0.0);
    arrays.contact_count.assign(environment_count, 0);
    arrays.contact_link_index.assign(environment_count * max_contact_count * 2, -1);
    arrays.contact_shape_index.assign(environment_count * max_contact_count * 2, -1);
    arrays.contact_position.assign(environment_count * max_contact_count * 3, 0.0);
    arrays.contact_normal.assign(environment_count * max_contact_count * 3, 0.0);
    arrays.contact_force.assign(environment_count * max_contact_count * 3, 0.0);
    arrays.contact_tangent_force.assign(environment_count * max_contact_count * 3, 0.0);
    arrays.contact_torque.assign(environment_count * max_contact_count * 3, 0.0);
    arrays.contact_normal_force.assign(environment_count * max_contact_count, 0.0);
    arrays.contact_normal_impulse.assign(environment_count * max_contact_count, 0.0);
    arrays.contact_distance.assign(environment_count * max_contact_count, 0.0);
    arrays.link_contact_tick_count = std::move(link_contact_tick_count);
    arrays.shape_contact_tick_count = std::move(shape_contact_tick_count);
    arrays.contact_shape_group_names = resolved_contact_shape_group_names;
    arrays.contact_shape_group_tick_count = std::move(contact_shape_group_tick_count);
    arrays.contact_history_tick_count = static_cast<std::size_t>(request.ticks);
    arrays.contact_shape_group_history = std::move(contact_shape_group_history);
    arrays.self_contact_tick_count = std::move(self_contact_tick_count);

    for (std::size_t joint_index = 0; joint_index < joint_views.size(); ++joint_index) {
        arrays.joint_lower_limit[joint_index] = joint_views[joint_index].lower;
        arrays.joint_upper_limit[joint_index] = joint_views[joint_index].upper;
    }
    for (std::size_t sensor_index = 0; sensor_index < sensor_views.size(); ++sensor_index) {
        arrays.sensor_value_count[sensor_index] = static_cast<std::int32_t>(sensor_views[sensor_index].value_count);
        arrays.sensor_hit_count[sensor_index] = static_cast<std::int32_t>(sensor_views[sensor_index].hit_count);
    }

    auto fill_body_state = [&](const mjModel* model_for_env,
                               const mjData* data,
                               int body_id,
                               std::vector<RealType>& position,
                               std::size_t position_offset,
                               std::vector<RealType>& quaternion,
                               std::size_t quaternion_offset,
                               std::vector<RealType>& linear_velocity,
                               std::vector<RealType>& angular_velocity) {
        if (model_for_env == nullptr || body_id < 0 || body_id >= model_for_env->nbody) {
            return;
        }
        position[position_offset + 0] = static_cast<RealType>(data->xpos[3 * body_id + 0]);
        position[position_offset + 1] = static_cast<RealType>(data->xpos[3 * body_id + 1]);
        position[position_offset + 2] = static_cast<RealType>(data->xpos[3 * body_id + 2]);
        Matrix3 rotation_matrix;
        rotation_matrix << data->xmat[9 * body_id + 0],
                           data->xmat[9 * body_id + 1],
                           data->xmat[9 * body_id + 2],
                           data->xmat[9 * body_id + 3],
                           data->xmat[9 * body_id + 4],
                           data->xmat[9 * body_id + 5],
                           data->xmat[9 * body_id + 6],
                           data->xmat[9 * body_id + 7],
                           data->xmat[9 * body_id + 8];
        Quaternion rotation(rotation_matrix);
        quaternion[quaternion_offset + 0] = rotation.w();
        quaternion[quaternion_offset + 1] = rotation.x();
        quaternion[quaternion_offset + 2] = rotation.y();
        quaternion[quaternion_offset + 3] = rotation.z();
        angular_velocity[position_offset + 0] = static_cast<RealType>(data->cvel[6 * body_id + 0]);
        angular_velocity[position_offset + 1] = static_cast<RealType>(data->cvel[6 * body_id + 1]);
        angular_velocity[position_offset + 2] = static_cast<RealType>(data->cvel[6 * body_id + 2]);
        const Vector3 body_position(static_cast<RealType>(data->xpos[3 * body_id + 0]),
                                    static_cast<RealType>(data->xpos[3 * body_id + 1]),
                                    static_cast<RealType>(data->xpos[3 * body_id + 2]));
        const Vector3 body_velocity =
                ComputeMuJoCoWorldPointVelocity(model_for_env, data, body_id, body_position);
        linear_velocity[position_offset + 0] = body_velocity.x();
        linear_velocity[position_offset + 1] = body_velocity.y();
        linear_velocity[position_offset + 2] = body_velocity.z();
    };

    const auto extract_environment_state = [&](std::size_t environment_index) {
        mujoco_detail::MuJoCoBatch::Lease runtime_access(batch_runtime_.get(), static_cast<int>(environment_index));
        auto* env_model = static_cast<mjModel*>(ModelForEnvironment(environment_index));
        auto* data = static_cast<mjData*>(DataForEnvironment(environment_index));
        if (env_model == nullptr || data == nullptr) {
            throw std::runtime_error(fmt::format(
                    "MuJoCo runtime data for environment {} is unavailable.",
                    environment_index));
        }
        const std::size_t base3 = environment_index * 3;
        const std::size_t base4 = environment_index * 4;
        fill_body_state(env_model,
                        data,
                        base_binding->body_id,
                        arrays.base_position,
                        base3,
                        arrays.base_quaternion,
                        base4,
                        arrays.base_linear_velocity,
                        arrays.base_angular_velocity);

        for (std::size_t joint_index = 0; joint_index < joint_views.size(); ++joint_index) {
            const MuJoCoJointBinding* binding = joint_views[joint_index].binding;
            const std::size_t offset = environment_index * joint_count + joint_index;
            if (binding->qpos_address >= 0 && binding->qpos_address < env_model->nq) {
                arrays.joint_position[offset] = static_cast<RealType>(data->qpos[binding->qpos_address]);
            }
            if (binding->dof_address >= 0 && binding->dof_address < env_model->nv) {
                arrays.joint_velocity[offset] = static_cast<RealType>(data->qvel[binding->dof_address]);
                arrays.joint_acceleration[offset] = static_cast<RealType>(data->qacc[binding->dof_address]);
                arrays.joint_effort[offset] = static_cast<RealType>(
                        data->qfrc_actuator[binding->dof_address] + data->qfrc_applied[binding->dof_address]);
            }
        }

        for (std::size_t link_index = 0; link_index < link_views.size(); ++link_index) {
            const std::size_t offset3 = (environment_index * link_count + link_index) * 3;
            const std::size_t offset4 = (environment_index * link_count + link_index) * 4;
            fill_body_state(env_model,
                            data,
                            link_views[link_index].binding->body_id,
                            arrays.link_position,
                            offset3,
                            arrays.link_quaternion,
                            offset4,
                            arrays.link_linear_velocity,
                            arrays.link_angular_velocity);
        }

        for (std::size_t sensor_index = 0; sensor_index < sensor_views.size(); ++sensor_index) {
            const SensorView& sensor_view = sensor_views[sensor_index];
            const PhysicsSensorSnapshot* sensor_snapshot = sensor_view.snapshot;
            const MuJoCoLinkBinding* link_binding = sensor_view.link_binding;
            const std::size_t sensor_offset3 = (environment_index * sensor_count + sensor_index) * 3;
            const std::size_t sensor_offset4 = (environment_index * sensor_count + sensor_index) * 4;

            Affine3 sensor_transform = Affine3::Identity();
            if (link_binding != nullptr && link_binding->body_id >= 0 && link_binding->body_id < env_model->nbody) {
                Matrix3 body_rotation;
                body_rotation << data->xmat[9 * link_binding->body_id + 0],
                                 data->xmat[9 * link_binding->body_id + 1],
                                 data->xmat[9 * link_binding->body_id + 2],
                                 data->xmat[9 * link_binding->body_id + 3],
                                 data->xmat[9 * link_binding->body_id + 4],
                                 data->xmat[9 * link_binding->body_id + 5],
                                 data->xmat[9 * link_binding->body_id + 6],
                                 data->xmat[9 * link_binding->body_id + 7],
                                 data->xmat[9 * link_binding->body_id + 8];
                Affine3 link_transform = Affine3::Identity();
                link_transform.translation() = Vector3(data->xpos[3 * link_binding->body_id + 0],
                                                       data->xpos[3 * link_binding->body_id + 1],
                                                       data->xpos[3 * link_binding->body_id + 2]);
                link_transform.linear() = body_rotation;
                sensor_transform = link_transform * sensor_snapshot->local_transform;
            }
            const Vector3 sensor_position = sensor_transform.translation();
            const Quaternion sensor_quaternion(sensor_transform.linear());
            arrays.sensor_position[sensor_offset3 + 0] = sensor_position.x();
            arrays.sensor_position[sensor_offset3 + 1] = sensor_position.y();
            arrays.sensor_position[sensor_offset3 + 2] = sensor_position.z();
            arrays.sensor_quaternion[sensor_offset4 + 0] = sensor_quaternion.w();
            arrays.sensor_quaternion[sensor_offset4 + 1] = sensor_quaternion.x();
            arrays.sensor_quaternion[sensor_offset4 + 2] = sensor_quaternion.y();
            arrays.sensor_quaternion[sensor_offset4 + 3] = sensor_quaternion.z();
            if (link_binding != nullptr &&
                link_binding->body_id >= 0 &&
                link_binding->body_id < env_model->nbody) {
                const int body_id = link_binding->body_id;
                const Vector3 angular(data->cvel[6 * body_id + 0],
                                      data->cvel[6 * body_id + 1],
                                      data->cvel[6 * body_id + 2]);
                const Vector3 center_of_mass_velocity(data->cvel[6 * body_id + 3],
                                                      data->cvel[6 * body_id + 4],
                                                      data->cvel[6 * body_id + 5]);
                const int root_body_id = env_model->body_rootid[body_id];
                const Vector3 subtree_center_of_mass(data->subtree_com[3 * root_body_id + 0],
                                                     data->subtree_com[3 * root_body_id + 1],
                                                     data->subtree_com[3 * root_body_id + 2]);
                const Vector3 velocity = center_of_mass_velocity -
                                         angular.cross(subtree_center_of_mass - sensor_position);
                arrays.sensor_linear_velocity[sensor_offset3 + 0] = velocity.x();
                arrays.sensor_linear_velocity[sensor_offset3 + 1] = velocity.y();
                arrays.sensor_linear_velocity[sensor_offset3 + 2] = velocity.z();
            }

            if (sensor_view.binding != nullptr) {
                for (const MuJoCoSensorComponentBinding& component : sensor_view.binding->components) {
                    if (component.sensor_id < 0 || component.sensor_id >= env_model->nsensor) {
                        continue;
                    }
                    const int address = env_model->sensor_adr[component.sensor_id];
                    const int dimension = env_model->sensor_dim[component.sensor_id];
                    if (address < 0 || dimension < 0 || address + dimension > env_model->nsensordata) {
                        continue;
                    }
                    const std::size_t writable = max_sensor_values > component.value_offset
                                                         ? max_sensor_values - component.value_offset
                                                         : 0;
                    const std::size_t count = std::min<std::size_t>(static_cast<std::size_t>(dimension), writable);
                    for (std::size_t value_index = 0; value_index < count; ++value_index) {
                        RealType raw = static_cast<RealType>(
                                data->sensordata[address + static_cast<int>(value_index)]);
                        if (sensor_snapshot->type == PhysicsSensorType::Contact &&
                            sensor_snapshot->min_threshold > 0.0 &&
                            component.value_offset + value_index == 0 &&
                            raw < sensor_snapshot->min_threshold) {
                            raw = 0.0;
                        }
                        arrays.sensor_values[(environment_index * sensor_count + sensor_index) * max_sensor_values +
                                             component.value_offset + value_index] = raw;
                    }
                }
            }

            const bool ray_sensor = sensor_snapshot->type == PhysicsSensorType::RayCast ||
                                    sensor_snapshot->type == PhysicsSensorType::TerrainHeight ||
                                    sensor_snapshot->type == PhysicsSensorType::HeightScanner;
            if (ray_sensor && max_sensor_hits > 0) {
                const bool terrain_height_sensor =
                        sensor_snapshot->type == PhysicsSensorType::TerrainHeight;
                const bool reduce_values = (sensor_snapshot->type == PhysicsSensorType::TerrainHeight ||
                                            sensor_snapshot->type == PhysicsSensorType::HeightScanner) &&
                                           sensor_snapshot->reduction_mode != RayReductionMode::None;
                const Matrix3 alignment =
                        GetPhysicsRayAlignmentMatrix(sensor_transform, sensor_snapshot->ray_alignment);
                const Vector3 ray_direction =
                        ResolvePhysicsRayDirection(*sensor_snapshot, alignment, sensor_transform);
                std::vector<RealType> ray_values;
                if (reduce_values) {
                    ray_values.reserve(sensor_snapshot->sample_offsets.size());
                }
                bool any_hit = false;
                for (std::size_t sample_index = 0; sample_index < sensor_snapshot->sample_offsets.size(); ++sample_index) {
                    const Vector3 origin = sensor_position + alignment * sensor_snapshot->sample_offsets[sample_index];
                    const PhysicsRaycastHit hit = RaycastTerrainWithMuJoCo({origin,
                                                                            ray_direction,
                                                                            sensor_snapshot->max_distance},
                                                                           environment_index);
                    any_hit = any_hit || hit.hit;
                    RealType value = hit.distance;
                    if (terrain_height_sensor) {
                        value = hit.hit
                                        ? (hit.normal.z() < 0.0 ? 0.0 : origin.z() - hit.point.z())
                                        : sensor_snapshot->max_distance;
                    } else if (sensor_snapshot->type == PhysicsSensorType::HeightScanner) {
                        value = hit.hit ? origin.z() - hit.point.z() : sensor_snapshot->max_distance;
                    }
                    if (reduce_values) {
                        ray_values.push_back(value);
                    } else if (sample_index < max_sensor_values) {
                        arrays.sensor_values[(environment_index * sensor_count + sensor_index) * max_sensor_values +
                                             sample_index] = value;
                    }
                    const std::size_t hit_base = (environment_index * sensor_count + sensor_index) * max_sensor_hits +
                                                 sample_index;
                    arrays.sensor_hit[hit_base] = hit.hit ? 1 : 0;
                    arrays.sensor_hit_distance[hit_base] = hit.distance;
                    arrays.sensor_hit_origin[hit_base * 3 + 0] = hit.origin.x();
                    arrays.sensor_hit_origin[hit_base * 3 + 1] = hit.origin.y();
                    arrays.sensor_hit_origin[hit_base * 3 + 2] = hit.origin.z();
                    arrays.sensor_hit_point[hit_base * 3 + 0] = hit.point.x();
                    arrays.sensor_hit_point[hit_base * 3 + 1] = hit.point.y();
                    arrays.sensor_hit_point[hit_base * 3 + 2] = hit.point.z();
                    arrays.sensor_hit_normal[hit_base * 3 + 0] = hit.normal.x();
                    arrays.sensor_hit_normal[hit_base * 3 + 1] = hit.normal.y();
                    arrays.sensor_hit_normal[hit_base * 3 + 2] = hit.normal.z();
                }
                if (terrain_height_sensor && !any_hit) {
                    const RealType fallback = std::clamp(
                            sensor_position.z(),
                            static_cast<RealType>(0.0),
                            sensor_snapshot->max_distance);
                    if (reduce_values) {
                        std::fill(ray_values.begin(), ray_values.end(), fallback);
                    } else {
                        const std::size_t value_base =
                                (environment_index * sensor_count + sensor_index) * max_sensor_values;
                        const std::size_t value_count = std::min(
                                sensor_snapshot->sample_offsets.size(),
                                max_sensor_values);
                        std::fill_n(arrays.sensor_values.begin() + value_base,
                                    value_count,
                                    fallback);
                    }
                }
                if (reduce_values && max_sensor_values > 0) {
                    arrays.sensor_values[(environment_index * sensor_count + sensor_index) * max_sensor_values] =
                            ReducePhysicsRayValues(ray_values, sensor_snapshot->reduction_mode);
                }
            }
        }

        std::size_t written_contact_count = 0;
        for (int contact_index = 0; contact_index < static_cast<int>(batch_runtime_->Contacts(static_cast<int>(environment_index)).size()); ++contact_index) {
            if (written_contact_count >= max_contact_count) {
                break;
            }
            const mjContact& contact = batch_runtime_->Contacts(static_cast<int>(environment_index))[contact_index].value;
            const int geom_id_a = contact.geom[0];
            const int geom_id_b = contact.geom[1];
            if (geom_id_a < 0 || geom_id_a >= env_model->ngeom || geom_id_b < 0 || geom_id_b >= env_model->ngeom) {
                continue;
            }
            const int body_id_a = env_model->geom_bodyid[geom_id_a];
            const int body_id_b = env_model->geom_bodyid[geom_id_b];
            const auto link_a = link_index_by_body.find(body_id_a);
            const auto link_b = link_index_by_body.find(body_id_b);
            if (link_a == link_index_by_body.end() && link_b == link_index_by_body.end()) {
                continue;
            }

            mjtNum force6[6] = {};
            std::copy_n(batch_runtime_->Contacts(static_cast<int>(environment_index))[contact_index].force.data(), 6, force6);
            const Vector3 frame_x(contact.frame[0], contact.frame[1], contact.frame[2]);
            const Vector3 frame_y(contact.frame[3], contact.frame[4], contact.frame[5]);
            const Vector3 frame_z(contact.frame[6], contact.frame[7], contact.frame[8]);
            Vector3 world_force = frame_x * static_cast<RealType>(force6[0]) +
                                  frame_y * static_cast<RealType>(force6[1]) +
                                  frame_z * static_cast<RealType>(force6[2]);
            Vector3 world_torque = frame_x * static_cast<RealType>(force6[3]) +
                                   frame_y * static_cast<RealType>(force6[4]) +
                                   frame_z * static_cast<RealType>(force6[5]);
            Vector3 normal(contact.frame[0], contact.frame[1], contact.frame[2]);
            const std::size_t contact_base = environment_index * max_contact_count + written_contact_count;
            if (link_a != link_index_by_body.end()) {
                arrays.contact_link_index[contact_base * 2 + 0] = link_a->second;
            }
            if (link_b != link_index_by_body.end()) {
                arrays.contact_link_index[contact_base * 2 + 1] = link_b->second;
            }
            const auto shape_a = shape_index_by_geom.find(geom_id_a);
            if (shape_a != shape_index_by_geom.end()) {
                arrays.contact_shape_index[contact_base * 2 + 0] = shape_a->second;
            }
            const auto shape_b = shape_index_by_geom.find(geom_id_b);
            if (shape_b != shape_index_by_geom.end()) {
                arrays.contact_shape_index[contact_base * 2 + 1] = shape_b->second;
            }
            if (link_a == link_index_by_body.end() && link_b != link_index_by_body.end()) {
                world_force = -world_force;
                world_torque = -world_torque;
                normal = -normal;
            }
            const RealType normal_force = std::abs(static_cast<RealType>(force6[0]));
            const Vector3 tangent_force = world_force - normal * normal_force;
            arrays.contact_position[contact_base * 3 + 0] = static_cast<RealType>(contact.pos[0]);
            arrays.contact_position[contact_base * 3 + 1] = static_cast<RealType>(contact.pos[1]);
            arrays.contact_position[contact_base * 3 + 2] = static_cast<RealType>(contact.pos[2]);
            arrays.contact_normal[contact_base * 3 + 0] = normal.x();
            arrays.contact_normal[contact_base * 3 + 1] = normal.y();
            arrays.contact_normal[contact_base * 3 + 2] = normal.z();
            arrays.contact_force[contact_base * 3 + 0] = world_force.x();
            arrays.contact_force[contact_base * 3 + 1] = world_force.y();
            arrays.contact_force[contact_base * 3 + 2] = world_force.z();
            arrays.contact_tangent_force[contact_base * 3 + 0] = tangent_force.x();
            arrays.contact_tangent_force[contact_base * 3 + 1] = tangent_force.y();
            arrays.contact_tangent_force[contact_base * 3 + 2] = tangent_force.z();
            arrays.contact_torque[contact_base * 3 + 0] = world_torque.x();
            arrays.contact_torque[contact_base * 3 + 1] = world_torque.y();
            arrays.contact_torque[contact_base * 3 + 2] = world_torque.z();
            arrays.contact_normal_force[contact_base] = normal_force;
            arrays.contact_normal_impulse[contact_base] = normal_force * settings_.fixed_time_step;
            arrays.contact_distance[contact_base] = static_cast<RealType>(contact.dist);
            ++written_contact_count;
        }
        arrays.contact_count[environment_index] = static_cast<std::int32_t>(written_contact_count);
    };
    const bool state_extracted = RunEnvironmentBatchTask(
            environment_count,
            request.worker_count,
            extract_environment_state);
    if (!state_extracted) {
        return false;
    }

    last_error_.clear();
    return true;
#else
    GOB_UNUSED(request);
    GOB_UNUSED(arrays);
    return false;
#endif
}

} // namespace gobot
