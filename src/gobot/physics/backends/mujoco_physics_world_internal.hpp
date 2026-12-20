/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "gobot/physics/backends/mujoco_physics_world.hpp"

#ifdef GOBOT_HAS_MUJOCO
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include <mujoco/mujoco.h>

#include "mujoco_batch.hpp"
#include "mujoco_compiled_model.hpp"

namespace gobot::mujoco_detail {

inline void SetActuatorControl(mjModel* model, mjData* data, int actuator_id, RealType value) {
    if (!model || !data || actuator_id < 0 || actuator_id >= model->nu) {
        return;
    }
    data->ctrl[actuator_id] = value;
}

inline void SetMotorActuator(mjModel* model, mjData* data, int actuator_id, RealType effort) {
    SetActuatorControl(model, data, actuator_id, effort);
}

inline void SetPositionActuator(mjModel* model,
                         mjData* data,
                         int actuator_id,
                         RealType target,
                         RealType stiffness,
                         bool allow_gain_override,
                         RealType damping = -1.0) {
    SetActuatorControl(model, data, actuator_id, target);
    if (!allow_gain_override || !model || actuator_id < 0 || actuator_id >= model->nu) {
        return;
    }
    if (std::isfinite(stiffness) && stiffness >= 0.0) {
        model->actuator_gainprm[mjNGAIN * actuator_id + 0] = stiffness;
        model->actuator_biasprm[mjNBIAS * actuator_id + 1] = -stiffness;
    }
    if (std::isfinite(damping) && damping >= 0.0) {
        model->actuator_biasprm[mjNBIAS * actuator_id + 2] = -damping;
    }
}

inline void SetVelocityActuator(mjModel* model,
                         mjData* data,
                         int actuator_id,
                         RealType target,
                         RealType damping,
                         bool allow_gain_override) {
    SetActuatorControl(model, data, actuator_id, target);
    if (!allow_gain_override || !model || actuator_id < 0 || actuator_id >= model->nu) {
        return;
    }
    if (std::isfinite(damping) && damping >= 0.0) {
        model->actuator_gainprm[mjNGAIN * actuator_id + 0] = damping;
        model->actuator_biasprm[mjNBIAS * actuator_id + 2] = -damping;
    }
}

inline void RestoreBaselineActuatorGains(const mjModel* baseline, mjModel* env_model) {
    if (!baseline || !env_model || baseline->nu != env_model->nu || baseline->nu <= 0) {
        return;
    }
    std::copy_n(baseline->actuator_gainprm,
                static_cast<std::size_t>(baseline->nu) * mjNGAIN,
                env_model->actuator_gainprm);
    std::copy_n(baseline->actuator_biasprm,
                static_cast<std::size_t>(baseline->nu) * mjNBIAS,
                env_model->actuator_biasprm);
}

inline void MuteActuator(mjModel* model, mjData* data, int actuator_id) {
    if (!model || !data || actuator_id < 0 || actuator_id >= model->nu) {
        return;
    }
    data->ctrl[actuator_id] = 0.0;
    std::fill_n(model->actuator_gainprm + mjNGAIN * actuator_id, mjNGAIN, 0.0);
    std::fill_n(model->actuator_biasprm + mjNBIAS * actuator_id, mjNBIAS, 0.0);
}

inline void RestoreActuatorFromBaseline(const mjModel* baseline,
                                        mjModel* env_model,
                                        int actuator_id) {
    if (!baseline || !env_model || actuator_id < 0 ||
        actuator_id >= baseline->nu || actuator_id >= env_model->nu) {
        return;
    }
    std::copy_n(baseline->actuator_gainprm + mjNGAIN * actuator_id,
                mjNGAIN,
                env_model->actuator_gainprm + mjNGAIN * actuator_id);
    std::copy_n(baseline->actuator_biasprm + mjNBIAS * actuator_id,
                mjNBIAS,
                env_model->actuator_biasprm + mjNBIAS * actuator_id);
}

inline bool RequiresUnifiedTorqueControl(const JointControllerCommand& command) {
    if (command.mode == PhysicsJointControlMode::Passive) {
        return false;
    }
    if (command.compensate_bias) {
        return true;
    }
    if (command.mode == PhysicsJointControlMode::Position) {
        return command.target_velocity != RealType{0.0} ||
               command.target_effort != RealType{0.0};
    }
    if (command.mode == PhysicsJointControlMode::Velocity) {
        return command.target_effort != RealType{0.0};
    }
    return false;
}

inline bool RequiresUnifiedTorqueControl(const PhysicsJointState& joint_state) {
    if (joint_state.control_mode == PhysicsJointControlMode::Passive) {
        return false;
    }
    if (joint_state.joint_gains_override.has_value()) {
        return true;
    }
    return RequiresUnifiedTorqueControl(MakeJointControllerCommand(joint_state));
}

inline Vector3 ComputeMuJoCoSubtreeCom(const mjModel* model, const mjData* data, int body_id) {
    const int root_body_id = model->body_rootid[body_id];
    return Vector3(static_cast<RealType>(data->subtree_com[3 * root_body_id + 0]),
                   static_cast<RealType>(data->subtree_com[3 * root_body_id + 1]),
                   static_cast<RealType>(data->subtree_com[3 * root_body_id + 2]));
}

inline Vector3 ComputeMuJoCoWorldPointVelocity(const mjModel* model,
                                        const mjData* data,
                                        int body_id,
                                        const Vector3& world_point) {
    const Vector3 angular(static_cast<RealType>(data->cvel[6 * body_id + 0]),
                          static_cast<RealType>(data->cvel[6 * body_id + 1]),
                          static_cast<RealType>(data->cvel[6 * body_id + 2]));
    const Vector3 subtree_com_velocity(static_cast<RealType>(data->cvel[6 * body_id + 3]),
                                       static_cast<RealType>(data->cvel[6 * body_id + 4]),
                                       static_cast<RealType>(data->cvel[6 * body_id + 5]));
    const Vector3 subtree_com = ComputeMuJoCoSubtreeCom(model, data, body_id);
    return subtree_com_velocity + angular.cross(world_point - subtree_com);
}

inline const PhysicsLinkSnapshot* FindLinkSnapshot(const PhysicsRobotSnapshot& robot, const std::string& link_name) {
    for (const PhysicsLinkSnapshot& link : robot.links) {
        if (link.name == link_name) {
            return &link;
        }
    }

    return nullptr;
}

} // namespace gobot::mujoco_detail

namespace gobot {

struct MuJoCoPhysicsWorld::RobotBatchLayout {
    struct JointView {
        MuJoCoJointBinding* binding{nullptr};
        const PhysicsJointSnapshot* snapshot{nullptr};
        RealType lower{0.0};
        RealType upper{0.0};
    };

    struct LinkView {
        const MuJoCoLinkBinding* binding{nullptr};
    };

    struct SensorView {
        const PhysicsSensorSnapshot* snapshot{nullptr};
        const MuJoCoSensorBinding* binding{nullptr};
        const MuJoCoLinkBinding* link_binding{nullptr};
        std::size_t value_count{0};
        std::size_t hit_count{0};
    };

    bool Matches(const PhysicsRobotBatchStepRequest& request, const void* current_model) const {
        if (model != current_model ||
            robot_name != request.robot_name ||
            base_link != request.base_link ||
            requested_link_names != request.link_names ||
            joint_names != request.joint_names ||
            sensor_names != request.sensor_names ||
            override_link_names != request.override_link_names ||
            override_shape_names != request.override_shape_names ||
            external_wrench_link != request.external_wrench_link ||
            contact_group_names.size() != request.contact_shape_groups.size()) {
            return false;
        }
        for (std::size_t index = 0; index < contact_group_names.size(); ++index) {
            if (contact_group_names[index] != request.contact_shape_groups[index].name ||
                contact_group_shape_names[index] != request.contact_shape_groups[index].shape_names) {
                return false;
            }
        }
        return true;
    }

    const void* model{nullptr};
    std::string robot_name;
    std::string base_link;
    std::vector<std::string> requested_link_names;
    std::vector<std::string> joint_names;
    std::vector<std::string> sensor_names;
    std::vector<std::string> override_link_names;
    std::vector<std::string> override_shape_names;
    std::string external_wrench_link;
    std::vector<std::string> contact_group_names;
    std::vector<std::vector<std::string>> contact_group_shape_names;
    const PhysicsRobotSnapshot* robot_snapshot{nullptr};
    std::size_t robot_index{0};
    const MuJoCoLinkBinding* base_binding{nullptr};
    std::vector<std::string> resolved_link_names;
    std::vector<JointView> joint_views;
    std::vector<LinkView> link_views;
    std::vector<SensorView> sensor_views;
    std::size_t max_sensor_values{0};
    std::size_t max_sensor_hits{0};
    std::unordered_map<int, std::int32_t> link_index_by_body;
    std::vector<const MuJoCoLinkBinding*> override_link_bindings;
    const MuJoCoLinkBinding* external_wrench_binding{nullptr};
    std::vector<std::uint8_t> body_is_robot;
    std::vector<std::string> shape_names;
    std::vector<std::string> shape_paths;
    std::vector<std::uint64_t> shape_stable_ids;
    std::unordered_map<int, std::int32_t> shape_index_by_geom;
    std::vector<int> override_shape_geom_ids;
    std::vector<std::vector<std::size_t>> contact_shape_groups_by_geom;
};

} // namespace gobot
#endif
