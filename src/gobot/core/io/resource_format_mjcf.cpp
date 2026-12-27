/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/core/io/resource_format_mjcf.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <memory>
#include <limits>
#include <set>
#include <regex>
#include <sstream>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "gobot/core/config/project_setting.hpp"
#include "gobot/core/constraint_impedance.hpp"
#include "gobot/core/io/resource_import_files.hpp"
#include "robot_import_meshes.hpp"
#include "gobot/core/registration.hpp"
#include "gobot/core/string_utils.hpp"
#include "gobot/log.hpp"
#include "gobot/scene/camera_3d.hpp"
#include "gobot/scene/collision_shape_3d.hpp"
#include "gobot/scene/joint_3d.hpp"
#include "gobot/scene/link_3d.hpp"
#include "gobot/scene/mesh_instance_3d.hpp"
#include "gobot/scene/physics_settings.hpp"
#include "gobot/scene/resources/array_mesh.hpp"
#include "gobot/scene/resources/box_shape_3d.hpp"
#include "gobot/scene/resources/capsule_shape_3d.hpp"
#include "gobot/scene/resources/cylinder_shape_3d.hpp"
#include "gobot/scene/resources/convex_mesh_shape_3d.hpp"
#include "gobot/scene/resources/material.hpp"
#include "gobot/scene/resources/mesh.hpp"
#include "gobot/scene/resources/packed_scene.hpp"
#include "gobot/scene/resources/physics_material_3d.hpp"
#include "gobot/scene/resources/primitive_mesh.hpp"
#include "gobot/scene/resources/sphere_shape_3d.hpp"
#include "gobot/scene/resources/plane_shape_3d.hpp"
#include "gobot/scene/robot_3d.hpp"
#include "gobot/scene/sensor_3d.hpp"

#ifdef GOBOT_HAS_MUJOCO
#include <mujoco/mujoco.h>
#endif

namespace gobot {
namespace {

constexpr int kMuJoCoErrorBufferSize = 1024;

std::string ResolveInputPath(const std::string& path) {
    if (path.starts_with("res://")) {
        ProjectSettings* settings = ProjectSettings::s_singleton;
        return settings != nullptr ? settings->GlobalizePath(path) : path.substr(6);
    }
    return path;
}

std::string ReadTextFile(const std::string& path) {
    std::ifstream file(path);
    if (!file.is_open()) {
        LOG_ERROR("Cannot open MJCF file: {}.", path);
        return {};
    }

    std::ostringstream contents;
    contents << file.rdbuf();
    return contents.str();
}

std::string GetAttribute(const std::string& attributes, const std::string& name) {
    const std::regex attr_regex(name + R"(\s*=\s*["']([^"']*)["'])", std::regex::icase);
    std::smatch match;
    if (!std::regex_search(attributes, match, attr_regex)) {
        return {};
    }
    return match[1].str();
}

bool LooksLikeMJCF(const std::string& xml) {
    return std::regex_search(xml, std::regex(R"(<\s*mujoco\b)", std::regex::icase));
}

std::string ReadMJCFModelName(const std::string& xml) {
    std::smatch match;
    if (!std::regex_search(xml, match, std::regex(R"(<\s*mujoco\b([^>]*)>)", std::regex::icase))) {
        return {};
    }
    return GetAttribute(match[1].str(), "model");
}

template <typename T>
void AddProperty(SceneState::NodeData& node_data, std::string name, T value) {
    node_data.properties.push_back({std::move(name), Variant(std::move(value))});
}

template <typename T>
void SetProperty(SceneState::NodeData& node_data, const std::string& name, T value) {
    for (SceneState::PropertyData& property : node_data.properties) {
        if (property.name == name) {
            property.value = Variant(std::move(value));
            return;
        }
    }
    AddProperty(node_data, name, std::move(value));
}

void AddTransformProperties(SceneState::NodeData& node_data, const Vector3& position, const Matrix3& rotation) {
    Affine3 transform = Affine3::Identity();
    transform.translation() = position;
    transform.linear() = rotation;
    AddProperty(node_data, "position", position);
    // Node3D reconstructs serialized rotation_degrees with its default SXYZ
    // order. Decomposing with RXYZ here reorders non-commuting MJCF rotations
    // when the PackedScene is instantiated (notably articulated hand links).
    const Vector3 euler = transform.GetEulerAngle(EulerOrder::SXYZ);
    AddProperty(node_data, "rotation_degrees", Vector3{
            RAD_TO_DEG(euler.x()),
            RAD_TO_DEG(euler.y()),
            RAD_TO_DEG(euler.z())});
}

#ifdef GOBOT_HAS_MUJOCO
Affine3 MakeTransform(const Vector3& position, const Matrix3& rotation) {
    Affine3 transform = Affine3::Identity();
    transform.translation() = position;
    transform.linear() = rotation;
    return transform;
}

std::string GetMuJoCoName(const mjModel* model, int object_type, int object_id, const std::string& fallback) {
    const char* name = mj_id2name(model, object_type, object_id);
    if (name != nullptr && name[0] != '\0') {
        return name;
    }
    return fallback;
}

Vector3 ToVector3(const mjtNum* values) {
    return {
            static_cast<RealType>(values[0]),
            static_cast<RealType>(values[1]),
            static_cast<RealType>(values[2])};
}

Quaternion ToQuaternionWxyz(const mjtNum* values) {
    Quaternion quaternion(static_cast<RealType>(values[0]),
                          static_cast<RealType>(values[1]),
                          static_cast<RealType>(values[2]),
                          static_cast<RealType>(values[3]));
    if (quaternion.norm() <= CMP_EPSILON) {
        return Quaternion::Identity();
    }
    quaternion.normalize();
    return quaternion;
}

Matrix3 ToMatrix3FromMuJoCoQuat(const mjtNum* quat) {
    mjtNum matrix[9] = {};
    mju_quat2Mat(matrix, quat);

    Matrix3 rotation;
    rotation << matrix[0], matrix[1], matrix[2],
                matrix[3], matrix[4], matrix[5],
                matrix[6], matrix[7], matrix[8];
    return rotation;
}

Affine3 GetBodyWorldTransform(const mjData* data, int body_id) {
    return MakeTransform(ToVector3(data->xpos + 3 * body_id),
                         ToMatrix3FromMuJoCoQuat(data->xquat + 4 * body_id));
}

Affine3 GetJointWorldTransform(const mjModel* model, const mjData* data, int joint_id, int child_body_id) {
    if (model->jnt_type[joint_id] == mjJNT_FREE) {
        const int qpos_address = model->jnt_qposadr[joint_id];
        if (qpos_address >= 0 && qpos_address + 6 < model->nq) {
            return MakeTransform(ToVector3(data->qpos + qpos_address),
                                 ToMatrix3FromMuJoCoQuat(data->qpos + qpos_address + 3));
        }
    }

    const Affine3 body_world_transform = GetBodyWorldTransform(data, child_body_id);
    Affine3 joint_local_transform = Affine3::Identity();
    joint_local_transform.translation() = ToVector3(model->jnt_pos + 3 * joint_id);
    return body_world_transform * joint_local_transform;
}

void InvertFrameAccumulation(mjtNum pos[3], mjtNum quat[4], const mjtNum child_pos[3], const mjtNum child_quat[4]) {
    mjtNum child_quat_inv[4] = {};
    mjtNum corrected_quat[4] = {};
    mju_negQuat(child_quat_inv, child_quat);
    mju_mulQuat(corrected_quat, quat, child_quat_inv);
    mju_copy4(quat, corrected_quat);

    mjtNum rotation[9] = {};
    mjtNum rotated_child_pos[3] = {};
    mju_quat2Mat(rotation, quat);
    mju_mulMatVec3(rotated_child_pos, rotation, child_pos);
    mju_subFrom3(pos, rotated_child_pos);
}

Color ToColor(const float* rgba) {
    return {
            static_cast<float>(rgba[0]),
            static_cast<float>(rgba[1]),
            static_cast<float>(rgba[2]),
            static_cast<float>(rgba[3])};
}

Color GetGeomColor(const mjModel* model, int geom_id) {
    const int material_id = model->geom_matid[geom_id];
    if (material_id >= 0 && material_id < model->nmat) {
        return ToColor(model->mat_rgba + 4 * material_id);
    }
    return ToColor(model->geom_rgba + 4 * geom_id);
}

bool IsActuatorForJoint(const mjModel* model, int actuator_id, int joint_id) {
    const int transmission_type = model->actuator_trntype[actuator_id];
    const int transmission_id = model->actuator_trnid[2 * actuator_id];
    return (transmission_type == mjTRN_JOINT || transmission_type == mjTRN_JOINTINPARENT) &&
           transmission_id == joint_id;
}

bool LooksLikeMotorActuator(const mjModel* model, int actuator_id) {
    return model->actuator_gaintype[actuator_id] == mjGAIN_FIXED &&
           model->actuator_biastype[actuator_id] == mjBIAS_NONE;
}

bool LooksLikePositionActuator(const mjModel* model, int actuator_id) {
    const mjtNum* gain = model->actuator_gainprm + mjNGAIN * actuator_id;
    const mjtNum* bias = model->actuator_biasprm + mjNBIAS * actuator_id;
    return model->actuator_gaintype[actuator_id] == mjGAIN_FIXED &&
           model->actuator_biastype[actuator_id] == mjBIAS_AFFINE &&
           std::abs(bias[1]) > 1.0e-9 &&
           std::abs(gain[0] + bias[1]) <= std::max<mjtNum>(1.0, std::abs(gain[0])) * 1.0e-6;
}

bool LooksLikeVelocityActuator(const mjModel* model, int actuator_id) {
    const mjtNum* gain = model->actuator_gainprm + mjNGAIN * actuator_id;
    const mjtNum* bias = model->actuator_biasprm + mjNBIAS * actuator_id;
    return model->actuator_gaintype[actuator_id] == mjGAIN_FIXED &&
           model->actuator_biastype[actuator_id] == mjBIAS_AFFINE &&
           std::abs(bias[1]) <= 1.0e-9 &&
           std::abs(bias[2]) > 1.0e-9 &&
           std::abs(gain[0] + bias[2]) <= std::max<mjtNum>(1.0, std::abs(gain[0])) * 1.0e-6;
}

std::vector<RealType> ToRealVector(const mjtNum* values, int count) {
    std::vector<RealType> result;
    result.reserve(count);
    for (int index = 0; index < count; ++index) {
        result.push_back(static_cast<RealType>(values[index]));
    }
    return result;
}

int FindStandKeyframe(const mjModel* model) {
    for (int key_id = 0; key_id < model->nkey; ++key_id) {
        const char* name = mj_id2name(model, mjOBJ_KEY, key_id);
        if (name != nullptr && std::string_view(name) == "stand") {
            return key_id;
        }
    }
    return -1;
}

bool IsImportedIMUSensorType(int sensor_type) {
    return sensor_type == mjSENS_ACCELEROMETER ||
           sensor_type == mjSENS_GYRO ||
           sensor_type == mjSENS_VELOCIMETER ||
           sensor_type == mjSENS_FRAMEQUAT ||
           sensor_type == mjSENS_FRAMELINVEL ||
           sensor_type == mjSENS_FRAMEANGVEL ||
           sensor_type == mjSENS_FRAMELINACC;
}

bool IsImportedContactSensorType(int sensor_type) {
    return sensor_type == mjSENS_TOUCH;
}

bool IsImportedAngularMomentumSensorType(int sensor_type) {
    return sensor_type == mjSENS_SUBTREEANGMOM;
}

std::string TrimIMUSensorComponentSuffix(std::string sensor_name) {
    if (sensor_name.empty()) {
        return sensor_name;
    }

    const std::string lowered = ToLower(sensor_name);
    const std::array<std::string_view, 13> suffixes = {
            "_accelerometer",
            "_accel",
            "_linear_acceleration",
            "_lin_acc",
            "_gyro",
            "_angular_velocity",
            "_ang_vel",
            "_velocimeter",
            "_linear_velocity",
            "_lin_vel",
            "_framequat",
            "_orientation",
            "_quat"};

    for (std::string_view suffix : suffixes) {
        if (lowered.size() > suffix.size() &&
            lowered.ends_with(suffix)) {
            sensor_name.resize(sensor_name.size() - suffix.size());
            break;
        }
    }

    return sensor_name.empty() ? "imu" : sensor_name;
}

SceneState::NodeData MakeCommonSensorNode(const std::string& type,
                                          const std::string& name,
                                          int parent,
                                          const mjModel* model,
                                          int site_id,
                                          const std::vector<int>& sensor_ids) {
    SceneState::NodeData node_data;
    node_data.type = type;
    node_data.name = name;
    node_data.parent = parent;
    AddTransformProperties(node_data,
                           ToVector3(model->site_pos + 3 * site_id),
                           ToMatrix3FromMuJoCoQuat(model->site_quat + 4 * site_id));
    AddProperty(node_data, "enabled", true);

    RealType sensor_period = 0.0;
    RealType noise_stddev = 0.0;
    for (int sensor_id : sensor_ids) {
        if (sensor_id < 0 || sensor_id >= model->nsensor) {
            continue;
        }
        const auto period = static_cast<RealType>(model->sensor_interval[2 * sensor_id]);
        if (period > 0.0 && (sensor_period <= 0.0 || period < sensor_period)) {
            sensor_period = period;
        }
        noise_stddev = std::max(noise_stddev, static_cast<RealType>(model->sensor_noise[sensor_id]));
    }

    AddProperty(node_data, "sensor_period", sensor_period);
    AddProperty(node_data, "noise_stddev", noise_stddev);
    AddProperty(node_data, "visualize_debug", true);
    return node_data;
}

SceneState::NodeData MakeCommonSensorNode(const std::string& type,
                                          const std::string& name,
                                          int parent,
                                          const std::vector<int>& sensor_ids,
                                          const mjModel* model) {
    SceneState::NodeData node_data;
    node_data.type = type;
    node_data.name = name;
    node_data.parent = parent;
    AddTransformProperties(node_data, Vector3::Zero(), Matrix3::Identity());
    AddProperty(node_data, "enabled", true);

    RealType sensor_period = 0.0;
    RealType noise_stddev = 0.0;
    for (int sensor_id : sensor_ids) {
        if (sensor_id < 0 || sensor_id >= model->nsensor) {
            continue;
        }
        const auto period = static_cast<RealType>(model->sensor_interval[2 * sensor_id]);
        if (period > 0.0 && (sensor_period <= 0.0 || period < sensor_period)) {
            sensor_period = period;
        }
        noise_stddev = std::max(noise_stddev, static_cast<RealType>(model->sensor_noise[sensor_id]));
    }

    AddProperty(node_data, "sensor_period", sensor_period);
    AddProperty(node_data, "noise_stddev", noise_stddev);
    AddProperty(node_data, "visualize_debug", true);
    return node_data;
}

std::string MakeIMUSensorName(const mjModel* model, int site_id, const std::vector<int>& sensor_ids) {
    std::string common_component_name;
    bool has_component_name = false;
    bool component_names_match = true;
    for (int sensor_id : sensor_ids) {
        const std::string sensor_name = GetMuJoCoName(model, mjOBJ_SENSOR, sensor_id, "");
        if (sensor_name.empty()) {
            continue;
        }
        const std::string trimmed_name = TrimIMUSensorComponentSuffix(sensor_name);
        if (!has_component_name) {
            common_component_name = trimmed_name;
            has_component_name = true;
            continue;
        }
        if (trimmed_name != common_component_name) {
            component_names_match = false;
            break;
        }
    }
    if (has_component_name && component_names_match && !common_component_name.empty()) {
        return common_component_name;
    }

    const std::string site_name = GetMuJoCoName(model, mjOBJ_SITE, site_id, "");
    if (!site_name.empty()) {
        return site_name;
    }

    if (has_component_name && !common_component_name.empty()) {
        return common_component_name;
    }

    return fmt::format("site_{}_imu", site_id);
}

SceneState::NodeData MakeIMUSensorNode(const mjModel* model,
                                       int site_id,
                                       int parent,
                                       const std::vector<int>& sensor_ids) {
    return MakeCommonSensorNode("IMUSensor3D",
                                MakeIMUSensorName(model, site_id, sensor_ids),
                                parent,
                                model,
                                site_id,
                                sensor_ids);
}

SceneState::NodeData MakeContactSensorNode(const mjModel* model,
                                           int site_id,
                                           int parent,
                                           const std::vector<int>& sensor_ids) {
    std::string name;
    if (!sensor_ids.empty()) {
        name = GetMuJoCoName(model, mjOBJ_SENSOR, sensor_ids.front(), "");
    }
    if (name.empty()) {
        name = GetMuJoCoName(model, mjOBJ_SITE, site_id, fmt::format("site_{}", site_id)) + "_contact";
    }

    SceneState::NodeData node_data = MakeCommonSensorNode("ContactSensor3D", name, parent, model, site_id, sensor_ids);
    const RealType radius = static_cast<RealType>(std::max<mjtNum>(model->site_size[3 * site_id], 0.02));
    AddProperty(node_data, "radius", radius);
    AddProperty(node_data, "min_threshold", static_cast<RealType>(0.0));
    RealType max_threshold = 0.0;
    for (int sensor_id : sensor_ids) {
        if (sensor_id >= 0 && sensor_id < model->nsensor && model->sensor_cutoff[sensor_id] > 0.0) {
            max_threshold = std::max(max_threshold, static_cast<RealType>(model->sensor_cutoff[sensor_id]));
        }
    }
    AddProperty(node_data, "max_threshold", max_threshold);
    return node_data;
}

SceneState::NodeData MakeAngularMomentumSensorNode(const mjModel* model,
                                                   int body_id,
                                                   int parent,
                                                   const std::vector<int>& sensor_ids) {
    std::string name;
    if (!sensor_ids.empty()) {
        name = GetMuJoCoName(model, mjOBJ_SENSOR, sensor_ids.front(), "");
    }
    if (name.empty()) {
        name = GetMuJoCoName(model, mjOBJ_BODY, body_id, fmt::format("body_{}", body_id)) + "_angular_momentum";
    }

    return MakeCommonSensorNode("AngularMomentumSensor3D", name, parent, sensor_ids, model);
}

const char* MJCFCameraModeName(int mode) {
    switch (mode) {
        case mjCAMLIGHT_FIXED:
            return "fixed";
        case mjCAMLIGHT_TRACK:
            return "track";
        case mjCAMLIGHT_TRACKCOM:
            return "trackcom";
        case mjCAMLIGHT_TARGETBODY:
            return "targetbody";
        case mjCAMLIGHT_TARGETBODYCOM:
            return "targetbodycom";
        default:
            return "unknown";
    }
}

void AddSensorsAndSitesToSceneState(const Ref<SceneState>& state,
                                    const mjModel* model,
                                    const std::unordered_map<int, int>& body_to_link_node,
                                    int robot_index,
                                    std::vector<std::string>* out_warnings) {
    if (!state.IsValid() || model == nullptr) {
        return;
    }

    std::unordered_set<int> sensor_site_ids;
    if (model->nsensor > 0) {
        std::vector<std::vector<int>> imu_sensor_ids_by_site(static_cast<std::size_t>(model->nsite));
        std::vector<std::vector<int>> contact_sensor_ids_by_site(static_cast<std::size_t>(model->nsite));
        std::vector<std::vector<int>> angular_momentum_sensor_ids_by_body(static_cast<std::size_t>(model->nbody));
        std::unordered_set<int> warned_sensor_types;
        for (int sensor_id = 0; sensor_id < model->nsensor; ++sensor_id) {
            if (IsImportedAngularMomentumSensorType(model->sensor_type[sensor_id]) &&
                model->sensor_objtype[sensor_id] == mjOBJ_BODY &&
                model->sensor_objid[sensor_id] >= 0 &&
                model->sensor_objid[sensor_id] < model->nbody) {
                angular_momentum_sensor_ids_by_body[static_cast<std::size_t>(model->sensor_objid[sensor_id])].push_back(sensor_id);
                continue;
            }

            if (model->sensor_objtype[sensor_id] != mjOBJ_SITE ||
                model->sensor_objid[sensor_id] < 0 ||
                model->sensor_objid[sensor_id] >= model->nsite) {
                if (warned_sensor_types.insert(model->sensor_type[sensor_id]).second) {
                    LOG_WARN("MJCF sensor type {} is not imported because it is not attached to a site.",
                             model->sensor_type[sensor_id]);
                }
                continue;
            }

            const int site_id = model->sensor_objid[sensor_id];
            if (IsImportedIMUSensorType(model->sensor_type[sensor_id])) {
                imu_sensor_ids_by_site[static_cast<std::size_t>(site_id)].push_back(sensor_id);
                sensor_site_ids.insert(site_id);
            } else if (IsImportedContactSensorType(model->sensor_type[sensor_id])) {
                contact_sensor_ids_by_site[static_cast<std::size_t>(site_id)].push_back(sensor_id);
                sensor_site_ids.insert(site_id);
            } else if (warned_sensor_types.insert(model->sensor_type[sensor_id]).second) {
                LOG_WARN("MJCF sensor type {} is not imported as a Gobot sensor node.",
                         model->sensor_type[sensor_id]);
            }
        }

        for (int body_id = 1; body_id < model->nbody; ++body_id) {
            const std::vector<int>& sensor_ids =
                    angular_momentum_sensor_ids_by_body[static_cast<std::size_t>(body_id)];
            if (sensor_ids.empty()) {
                continue;
            }
            const auto parent_iter = body_to_link_node.find(body_id);
            if (parent_iter != body_to_link_node.end()) {
                state->AddNode(MakeAngularMomentumSensorNode(model, body_id, parent_iter->second, sensor_ids));
            }
        }

        for (int site_id = 0; site_id < model->nsite; ++site_id) {
            const std::vector<int>& sensor_ids = imu_sensor_ids_by_site[static_cast<std::size_t>(site_id)];
            if (sensor_ids.empty()) {
                continue;
            }
            const int body_id = model->site_bodyid[site_id];
            const auto parent_iter = body_to_link_node.find(body_id);
            if (parent_iter != body_to_link_node.end()) {
                state->AddNode(MakeIMUSensorNode(model, site_id, parent_iter->second, sensor_ids));
            }
        }

        for (int site_id = 0; site_id < model->nsite; ++site_id) {
            const std::vector<int>& sensor_ids = contact_sensor_ids_by_site[static_cast<std::size_t>(site_id)];
            if (sensor_ids.empty()) {
                continue;
            }
            const int body_id = model->site_bodyid[site_id];
            const auto parent_iter = body_to_link_node.find(body_id);
            if (parent_iter != body_to_link_node.end()) {
                state->AddNode(MakeContactSensorNode(model, site_id, parent_iter->second, sensor_ids));
            }
        }
    }

    // Preserve named non-sensor MJCF <site> frames as lightweight Node3D markers.
    std::unordered_map<int, std::unordered_set<std::string>> sibling_names_by_parent;
    for (std::size_t i = 0; i < state->GetNodeCount(); ++i) {
        if (const auto* nd = state->GetNodeData(i)) {
            sibling_names_by_parent[nd->parent].insert(nd->name);
        }
    }
    for (int site_id = 0; site_id < model->nsite; ++site_id) {
        if (sensor_site_ids.contains(site_id)) {
            continue;
        }
        const std::string raw_name = GetMuJoCoName(model, mjOBJ_SITE, site_id, "");
        if (raw_name.empty()) {
            continue;
        }
        const int body_id = model->site_bodyid[site_id];
        int parent_node_index = -1;
        if (body_id == 0) {
            parent_node_index = robot_index;
        } else if (const auto parent_iter = body_to_link_node.find(body_id);
                   parent_iter != body_to_link_node.end()) {
            parent_node_index = parent_iter->second;
        } else {
            continue;
        }
        auto& siblings = sibling_names_by_parent[parent_node_index];
        std::string node_name = raw_name;
        if (siblings.contains(node_name)) {
            node_name = raw_name + "_site";
            int suffix = 2;
            while (siblings.contains(node_name)) {
                node_name = fmt::format("{}_site_{}", raw_name, suffix++);
            }
        }
        siblings.insert(node_name);

        SceneState::NodeData site_node;
        site_node.type = "Node3D";
        site_node.name = std::move(node_name);
        site_node.parent = parent_node_index;
        AddTransformProperties(site_node,
                               ToVector3(model->site_pos + 3 * site_id),
                               ToMatrix3FromMuJoCoQuat(model->site_quat + 4 * site_id));
        AddProperty(site_node, "groups", std::vector<std::string>{"mjcf_site"});
        state->AddNode(std::move(site_node));
    }

    // Import compiled MJCF <camera> elements as Camera3D nodes attached to their parent body
    // (or to the robot root when attached to worldbody, body_id == 0).
    // Only fixed-mode cameras are imported in S3.3; tracking/targeting modes emit an explicit
    // diagnostic and are skipped rather than silently downgraded to fixed cameras.
    for (int cam_id = 0; cam_id < model->ncam; ++cam_id) {
        const std::string raw_name =
                GetMuJoCoName(model, mjOBJ_CAMERA, cam_id, fmt::format("camera_{}", cam_id));
        const int cam_mode = model->cam_mode[cam_id];
        const int target_body_id = model->cam_targetbodyid[cam_id];
        if (cam_mode != mjCAMLIGHT_FIXED || target_body_id >= 0) {
            std::string warning;
            if (target_body_id >= 0 && target_body_id < model->nbody) {
                const std::string target_name = GetMuJoCoName(
                        model, mjOBJ_BODY, target_body_id, fmt::format("body_{}", target_body_id));
                warning = fmt::format(
                        "MJCF camera '{}' uses unsupported mode '{}' (target='{}'); "
                        "only 'fixed' cameras are currently supported, so this camera was not imported.",
                        raw_name, MJCFCameraModeName(cam_mode), target_name);
            } else {
                warning = fmt::format(
                        "MJCF camera '{}' uses unsupported mode '{}'; "
                        "only 'fixed' cameras are currently supported, so this camera was not imported.",
                        raw_name, MJCFCameraModeName(cam_mode));
            }
            LOG_WARN("{}", warning);
            if (out_warnings != nullptr) {
                out_warnings->push_back(std::move(warning));
            }
            continue;
        }

        const int body_id = model->cam_bodyid[cam_id];
        int parent_node_index = -1;
        if (body_id == 0) {
            parent_node_index = robot_index;
        } else if (const auto parent_iter = body_to_link_node.find(body_id);
                   parent_iter != body_to_link_node.end()) {
            parent_node_index = parent_iter->second;
        } else {
            continue;
        }

        auto& siblings = sibling_names_by_parent[parent_node_index];
        std::string node_name = raw_name;
        if (siblings.contains(node_name)) {
            node_name = raw_name + "_camera";
            int suffix = 2;
            while (siblings.contains(node_name)) {
                node_name = fmt::format("{}_camera_{}", raw_name, suffix++);
            }
        }
        siblings.insert(node_name);

        SceneState::NodeData cam_node;
        cam_node.type = "Camera3D";
        cam_node.name = std::move(node_name);
        cam_node.parent = parent_node_index;

        AddTransformProperties(cam_node,
                               ToVector3(model->cam_pos + 3 * cam_id),
                               ToMatrix3FromMuJoCoQuat(model->cam_quat + 4 * cam_id));

        const bool is_ortho = model->cam_projection[cam_id] == mjPROJ_ORTHOGRAPHIC;
        if (is_ortho) {
            AddProperty(cam_node, "projection_type", Camera3D::ProjectionType::Orthogonal);
            const double ortho_size = static_cast<double>(model->cam_fovy[cam_id]);
            if (std::isfinite(ortho_size) && ortho_size > 1.0e-4) {
                AddProperty(cam_node, "ortho_size", static_cast<RealType>(ortho_size));
            }
        } else {
            const double fovy = static_cast<double>(model->cam_fovy[cam_id]);
            if (std::isfinite(fovy) && fovy >= 1.0 && fovy <= 179.0) {
                AddProperty(cam_node, "fov_y", static_cast<RealType>(fovy));
            }
        }

        const int res_w = model->cam_resolution[2 * cam_id];
        const int res_h = model->cam_resolution[2 * cam_id + 1];
        const bool has_explicit_res = res_w > 1 && res_h > 1;
        if (has_explicit_res) {
            AddProperty(cam_node, "image_width", res_w);
            AddProperty(cam_node, "image_height", res_h);
        }

        const double sensor_w = static_cast<double>(model->cam_sensorsize[2 * cam_id]);
        const double sensor_h = static_cast<double>(model->cam_sensorsize[2 * cam_id + 1]);
        const double intr_fx_len = static_cast<double>(model->cam_intrinsic[4 * cam_id + 0]);
        const double intr_fy_len = static_cast<double>(model->cam_intrinsic[4 * cam_id + 1]);
        const double intr_px_len = static_cast<double>(model->cam_intrinsic[4 * cam_id + 2]);
        const double intr_py_len = static_cast<double>(model->cam_intrinsic[4 * cam_id + 3]);
        if (!is_ortho && sensor_w > 0.0 && sensor_h > 0.0 &&
            intr_fx_len > 0.0 && intr_fy_len > 0.0 && res_w > 0 && res_h > 0) {
            // MuJoCo stores intrinsic focal/principal in sensor-length units with principal
            // offsets measured from sensor center (see engine_vis_visualize.c:getFrustum).
            const double px_per_len_x = static_cast<double>(res_w) / sensor_w;
            const double px_per_len_y = static_cast<double>(res_h) / sensor_h;
            const double fx_px = intr_fx_len * px_per_len_x;
            const double fy_px = intr_fy_len * px_per_len_y;
            const double cx_px = 0.5 * static_cast<double>(res_w) - intr_px_len * px_per_len_x;
            const double cy_px = 0.5 * static_cast<double>(res_h) - intr_py_len * px_per_len_y;
            if (std::isfinite(fx_px) && fx_px > 0.0 &&
                std::isfinite(fy_px) && fy_px > 0.0 &&
                std::isfinite(cx_px) && std::isfinite(cy_px)) {
                if (!has_explicit_res) {
                    AddProperty(cam_node, "image_width", res_w);
                    AddProperty(cam_node, "image_height", res_h);
                }
                AddProperty(cam_node, "intrinsics_mode", CameraIntrinsicsMode::Pinhole);
                AddProperty(cam_node, "fx", static_cast<RealType>(fx_px));
                AddProperty(cam_node, "fy", static_cast<RealType>(fy_px));
                AddProperty(cam_node, "cx", static_cast<RealType>(cx_px));
                AddProperty(cam_node, "cy", static_cast<RealType>(cy_px));
            }
        }

        // MuJoCo's mjs_defaultCamera initializes ipd to 0.068 for every monocular camera;
        // only import stereo_baseline when explicitly customized away from MuJoCo's default.
        constexpr double kMuJoCoDefaultIpd = 0.068;
        const double ipd = static_cast<double>(model->cam_ipd[cam_id]);
        if (std::isfinite(ipd) && ipd > 0.0 && std::abs(ipd - kMuJoCoDefaultIpd) > 1.0e-6) {
            AddProperty(cam_node, "stereo_baseline", static_cast<RealType>(ipd));
        }

        state->AddNode(std::move(cam_node));
    }
}

void ApplyStandKeyframeToData(const mjModel* model, mjData* data) {
    const int stand_key_id = FindStandKeyframe(model);
    if (stand_key_id < 0) {
        return;
    }

    std::copy_n(model->key_qpos + stand_key_id * model->nq, model->nq, data->qpos);
    if (model->key_qvel != nullptr && model->nv > 0) {
        std::copy_n(model->key_qvel + stand_key_id * model->nv, model->nv, data->qvel);
    }
    if (model->key_ctrl != nullptr && model->nu > 0) {
        std::copy_n(model->key_ctrl + stand_key_id * model->nu, model->nu, data->ctrl);
    }
    mj_forward(model, data);
}

// Copies only floating-base free-joint pose from the "stand" keyframe while keeping
// articulated 1-DoF joints at their authored MuJoCo reference pose (model->qpos0).
void ApplyStandFreeJointsToData(const mjModel* model, mjData* data) {
    const int stand_key_id = FindStandKeyframe(model);
    if (stand_key_id >= 0) {
        const mjtNum* key_qpos = model->key_qpos + stand_key_id * model->nq;
        for (int joint_id = 0; joint_id < model->njnt; ++joint_id) {
            if (model->jnt_type[joint_id] != mjJNT_FREE) {
                continue;
            }
            const int qpos_adr = model->jnt_qposadr[joint_id];
            if (qpos_adr >= 0 && qpos_adr + 6 < model->nq) {
                std::copy_n(key_qpos + qpos_adr, 7, data->qpos + qpos_adr);
            }
        }
    }
    mj_forward(model, data);
}

SceneState::NodeData MakePhysicsSettingsNode(const mjModel* model,
                                             const mjSpec* spec,
                                             int parent,
                                             std::vector<std::string>* out_warnings) {
    SceneState::NodeData node_data;
    node_data.type = "PhysicsSettings";
    node_data.name = "PhysicsSettings";
    node_data.parent = parent;

    const mjOption& opt = model->opt;
    AddProperty(node_data, "gravity", ToVector3(opt.gravity));
    if (std::isfinite(opt.timestep) && opt.timestep > 0.0) {
        AddProperty(node_data, "fixed_time_step", static_cast<RealType>(opt.timestep));
    }

    PhysicsSolverType solver = PhysicsSolverType::Newton;
    if (opt.solver == mjSOL_PGS) {
        solver = PhysicsSolverType::ProjectedGaussSeidel;
    } else if (opt.solver == mjSOL_CG) {
        solver = PhysicsSolverType::ConjugateGradient;
    }
    AddProperty(node_data, "solver", solver);

    PhysicsIntegratorType integrator = PhysicsIntegratorType::Euler;
    if (opt.integrator == mjINT_RK4) {
        integrator = PhysicsIntegratorType::RungeKutta4;
    } else if (opt.integrator == mjINT_IMPLICIT) {
        integrator = PhysicsIntegratorType::Implicit;
    } else if (opt.integrator == mjINT_IMPLICITFAST) {
        integrator = PhysicsIntegratorType::ImplicitFast;
    }
    AddProperty(node_data, "integrator", integrator);

    const PhysicsFrictionConeType cone =
            opt.cone == mjCONE_ELLIPTIC ? PhysicsFrictionConeType::Elliptic
                                        : PhysicsFrictionConeType::Pyramidal;
    AddProperty(node_data, "cone", cone);

    PhysicsJacobianType jacobian = PhysicsJacobianType::Auto;
    if (opt.jacobian == mjJAC_DENSE) {
        jacobian = PhysicsJacobianType::Dense;
    } else if (opt.jacobian == mjJAC_SPARSE) {
        jacobian = PhysicsJacobianType::Sparse;
    }
    AddProperty(node_data, "jacobian", jacobian);

    if (opt.iterations >= 0) {
        AddProperty(node_data, "iterations", opt.iterations);
    }
    if (opt.ls_iterations >= 0) {
        AddProperty(node_data, "line_search_iterations", opt.ls_iterations);
    }
    if (opt.noslip_iterations >= 0) {
        AddProperty(node_data, "no_slip_iterations", opt.noslip_iterations);
    }
    if (opt.ccd_iterations >= 0) {
        AddProperty(node_data, "convex_collision_iterations", opt.ccd_iterations);
    }
    if (std::isfinite(opt.tolerance) && opt.tolerance >= 0.0) {
        AddProperty(node_data, "tolerance", static_cast<RealType>(opt.tolerance));
    }
    if (std::isfinite(opt.ls_tolerance) && opt.ls_tolerance >= 0.0) {
        AddProperty(node_data, "line_search_tolerance", static_cast<RealType>(opt.ls_tolerance));
    }
    if (std::isfinite(opt.noslip_tolerance) && opt.noslip_tolerance >= 0.0) {
        AddProperty(node_data, "no_slip_tolerance", static_cast<RealType>(opt.noslip_tolerance));
    }
    if (std::isfinite(opt.ccd_tolerance) && opt.ccd_tolerance >= 0.0) {
        AddProperty(node_data, "convex_collision_tolerance", static_cast<RealType>(opt.ccd_tolerance));
    }
    if (std::isfinite(opt.impratio) && opt.impratio > 0.0) {
        AddProperty(node_data, "impedance_ratio", static_cast<RealType>(opt.impratio));
    }

    AddProperty(node_data, "enable_multiccd", (opt.disableflags & mjDSBL_MULTICCD) == 0);
    AddProperty(node_data, "disable_nativeccd", (opt.disableflags & mjDSBL_NATIVECCD) != 0);
    AddProperty(node_data, "disable_gravity", (opt.disableflags & mjDSBL_GRAVITY) != 0);
    AddProperty(node_data, "enable_sleep", (opt.enableflags & mjENBL_SLEEP) != 0);
    AddProperty(node_data, "enable_contact_override", (opt.enableflags & mjENBL_OVERRIDE) != 0);

    // Emit explicit diagnostics for any non-default dynamics-affecting MuJoCo option flags
    // not yet modeled by PhysicsSettings so nothing is silently dropped on import.
    constexpr std::pair<int, const char*> kUnsupportedDisableFlags[] = {
            {mjDSBL_CONSTRAINT, "constraint=\"disable\""},
            {mjDSBL_EQUALITY, "equality=\"disable\""},
            {mjDSBL_FRICTIONLOSS, "frictionloss=\"disable\""},
            {mjDSBL_LIMIT, "limit=\"disable\""},
            {mjDSBL_CONTACT, "contact=\"disable\""},
            {mjDSBL_SPRING, "spring=\"disable\""},
            {mjDSBL_DAMPER, "damper=\"disable\""},
            {mjDSBL_CLAMPCTRL, "clampctrl=\"disable\""},
            {mjDSBL_WARMSTART, "warmstart=\"disable\""},
            {mjDSBL_FILTERPARENT, "filterparent=\"disable\""},
            {mjDSBL_ACTUATION, "actuation=\"disable\""},
            {mjDSBL_REFSAFE, "refsafe=\"disable\""},
            {mjDSBL_SENSOR, "sensor=\"disable\""},
            {mjDSBL_MIDPHASE, "midphase=\"disable\""},
            {mjDSBL_EULERDAMP, "eulerdamp=\"disable\""},
            {mjDSBL_AUTORESET, "autoreset=\"disable\""},
            {mjDSBL_ISLAND, "island=\"disable\""},
    };
    constexpr std::pair<int, const char*> kUnsupportedEnableFlags[] = {
            {mjENBL_ENERGY, "energy=\"enable\""},
            {mjENBL_FWDINV, "fwdinv=\"enable\""},
            {mjENBL_INVDISCRETE, "invdiscrete=\"enable\""},
            {mjENBL_DIAGEXACT, "diagexact=\"enable\""},
            {mjENBL_IPC, "ipc=\"enable\""},
    };
    std::vector<std::string> unsupported_flags;
    for (const auto& [bit, label] : kUnsupportedDisableFlags) {
        if ((opt.disableflags & bit) != 0) {
            unsupported_flags.emplace_back(label);
        }
    }
    for (const auto& [bit, label] : kUnsupportedEnableFlags) {
        if ((opt.enableflags & bit) != 0) {
            unsupported_flags.emplace_back(label);
        }
    }
    if (!unsupported_flags.empty()) {
        std::ostringstream joined;
        for (std::size_t i = 0; i < unsupported_flags.size(); ++i) {
            if (i > 0) joined << ", ";
            joined << unsupported_flags[i];
        }
        const std::string warning = fmt::format(
                "MJCF <option><flag .../> contains unsupported flag(s) not preserved in PhysicsSettings: {}.",
                joined.str());
        LOG_WARN("{}", warning);
        if (out_warnings != nullptr) {
            out_warnings->push_back(warning);
        }
    }
    if (std::isfinite(opt.o_margin) && opt.o_margin >= 0.0) {
        AddProperty(node_data, "override_margin", static_cast<RealType>(opt.o_margin));
    }
    AddProperty(node_data, "override_solref",
                std::vector<RealType>{static_cast<RealType>(opt.o_solref[0]),
                                      static_cast<RealType>(opt.o_solref[1])});
    AddProperty(node_data, "override_solimp",
                std::vector<RealType>(opt.o_solimp, opt.o_solimp + 5));
    AddProperty(node_data, "override_friction",
                std::vector<RealType>(opt.o_friction, opt.o_friction + 5));
    if (spec != nullptr && spec->memory > 0) {
        const std::size_t bytes = static_cast<std::size_t>(spec->memory);
        const int memory_mb = static_cast<int>((bytes + (1024ULL * 1024ULL - 1ULL)) / (1024ULL * 1024ULL));
        AddProperty(node_data, "memory_size_mb", memory_mb);
    }
    return node_data;
}

std::string ReadMuJoCoString(const mjString* value) {
    const char* string_value = mjs_getString(value);
    return string_value != nullptr ? std::string(string_value) : std::string();
}

std::filesystem::path ResolveMJCFAssetPath(const std::filesystem::path& source_file,
                                           const std::string& mesh_dir,
                                           const std::string& asset_file) {
    const std::filesystem::path file(asset_file);
    if (file.is_absolute()) {
        const std::filesystem::path absolute_path = file.lexically_normal();
        if (std::filesystem::exists(absolute_path)) {
            return absolute_path;
        }
    }

    const std::filesystem::path relative_file = file.is_absolute() ? file.filename() : file;
    const std::filesystem::path source_dir = source_file.parent_path();
    const std::filesystem::path direct_path = (source_dir / relative_file).lexically_normal();
    if (std::filesystem::exists(direct_path)) {
        return direct_path;
    }

    if (source_dir.has_parent_path()) {
        const std::filesystem::path parent_direct_path = (source_dir.parent_path() / relative_file).lexically_normal();
        if (std::filesystem::exists(parent_direct_path)) {
            return parent_direct_path;
        }
    }

    if (!mesh_dir.empty()) {
        const std::filesystem::path mesh_root(mesh_dir);
        if (mesh_root.is_absolute()) {
            return (mesh_root / relative_file).lexically_normal();
        }

        const std::filesystem::path mesh_path = (source_dir / mesh_root / relative_file).lexically_normal();
        if (std::filesystem::exists(mesh_path)) {
            return mesh_path;
        }

        if (source_dir.has_parent_path()) {
            const std::filesystem::path parent_mesh_path =
                    (source_dir.parent_path() / mesh_root / relative_file).lexically_normal();
            if (std::filesystem::exists(parent_mesh_path)) {
                return parent_mesh_path;
            }
        }

        if (source_dir.has_parent_path() && source_dir.parent_path().has_parent_path()) {
            const std::filesystem::path grandparent_mesh_path =
                    (source_dir.parent_path().parent_path() / mesh_root / relative_file).lexically_normal();
            if (std::filesystem::exists(grandparent_mesh_path)) {
                return grandparent_mesh_path;
            }
        }

        return mesh_path;
    }

    return direct_path;
}

std::string LocalizePath(const std::filesystem::path& path) {
    ProjectSettings* settings = ProjectSettings::s_singleton;
    return settings != nullptr ? settings->LocalizePath(path.string()) : path.string();
}

std::string SanitizeMJCFResourcePart(std::string value) {
    for (char& c : value) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') || c == '_' || c == '-';
        if (!ok) {
            c = '_';
        }
    }
    return value.empty() ? "mjcf" : value;
}

bool IsInsideActiveProject(const std::filesystem::path& path, const ProjectSettings& settings) {
    if (settings.GetProjectPath().empty()) {
        return false;
    }
    return settings.LocalizePath(path.lexically_normal().string()).starts_with("res://");
}

std::string StageMJCFAssetIntoProject(const std::filesystem::path& resolved_path,
                                      const std::filesystem::path& primary_root,
                                      const std::filesystem::path& fallback_root,
                                      const std::string& namespace_hint,
                                      ResourceImportFiles* files) {
    const std::filesystem::path normalized = resolved_path.lexically_normal();
    ProjectSettings* settings = ProjectSettings::HasInstance() ? ProjectSettings::GetInstance() : nullptr;
    if (settings == nullptr || settings->GetProjectPath().empty()) {
        return normalized.string();
    }
    if (IsInsideActiveProject(normalized, *settings)) {
        return settings->LocalizePath(normalized.string());
    }
    if (files == nullptr) {
        return normalized.string();
    }
    if (!std::filesystem::exists(normalized)) {
        LOG_ERROR("MJCF referenced asset does not exist: {}.", normalized.string());
        return normalized.string();
    }

    auto try_relative = [&](const std::filesystem::path& root) -> std::filesystem::path {
        if (root.empty() || !std::filesystem::exists(root)) {
            return {};
        }
        std::error_code ec;
        const std::filesystem::path rel = std::filesystem::relative(normalized, root.lexically_normal(), ec);
        if (ec || rel.empty() || rel.native().starts_with("..")) {
            return {};
        }
        return rel;
    };

    std::filesystem::path relative_asset = try_relative(primary_root);
    if (relative_asset.empty()) {
        relative_asset = try_relative(fallback_root);
    }
    if (relative_asset.empty()) {
        relative_asset = normalized.filename();
    }

    const std::filesystem::path project_dest =
            std::filesystem::path(settings->GetProjectPath()) / "assets" /
            SanitizeMJCFResourcePart(namespace_hint) / relative_asset;
    const std::string localized = settings->LocalizePath(project_dest.string());
    files->Add(localized, normalized, project_dest);
    return localized;
}

std::string MakeUniqueVisualName(const mjModel* model, int geom_id) {
    const int mesh_id = model->geom_dataid[geom_id];
    const std::string geom_name = GetMuJoCoName(model, mjOBJ_GEOM, geom_id, "");
    if (!geom_name.empty()) {
        return geom_name;
    }

    return GetMuJoCoName(model, mjOBJ_MESH, mesh_id, fmt::format("mesh_{}", mesh_id)) + "_visual_" +
           std::to_string(geom_id);
}

void NormalizeMJCFFileString(mjString* file,
                             const std::filesystem::path& source_file,
                             const std::string& asset_dir) {
    const std::string existing_path = ReadMuJoCoString(file);
    if (existing_path.empty()) {
        return;
    }

    const std::filesystem::path resolved_path = ResolveMJCFAssetPath(source_file, asset_dir, existing_path);
    if (!resolved_path.empty()) {
        mjs_setString(file, resolved_path.string().c_str());
    }
}

void NormalizeMJCFAssetPaths(mjSpec* spec, const std::filesystem::path& source_file) {
    if (spec == nullptr) {
        return;
    }

    const std::string mesh_dir = ReadMuJoCoString(spec->compiler.meshdir);
    const std::string texture_dir = ReadMuJoCoString(spec->compiler.texturedir);

    for (mjsElement* element = mjs_firstElement(spec, mjOBJ_MESH);
         element != nullptr;
         element = mjs_nextElement(spec, element)) {
        mjsMesh* mesh = mjs_asMesh(element);
        if (mesh != nullptr) {
            NormalizeMJCFFileString(mesh->file, source_file, mesh_dir);
        }
    }

    for (mjsElement* element = mjs_firstElement(spec, mjOBJ_HFIELD);
         element != nullptr;
         element = mjs_nextElement(spec, element)) {
        mjsHField* hfield = mjs_asHField(element);
        if (hfield != nullptr) {
            NormalizeMJCFFileString(hfield->file, source_file, mesh_dir);
        }
    }

    for (mjsElement* element = mjs_firstElement(spec, mjOBJ_TEXTURE);
         element != nullptr;
         element = mjs_nextElement(spec, element)) {
        mjsTexture* texture = mjs_asTexture(element);
        if (texture != nullptr) {
            NormalizeMJCFFileString(texture->file, source_file, texture_dir);
            // mjStringVec is a std::vector<std::string> owned by the MuJoCo
            // library. Do not dereference it across the shared-library ABI:
            // pip SDKs may use a different libstdc++ string ABI than Gobot.
            // Separate cubemap files have no public per-entry C setter. Keep
            // their base directory below instead of crossing the mjStringVec
            // shared-library ABI.
        }
    }

    for (mjsElement* element = mjs_firstElement(spec, mjOBJ_SKIN);
         element != nullptr;
         element = mjs_nextElement(spec, element)) {
        mjsSkin* skin = mjs_asSkin(element);
        if (skin != nullptr) {
            NormalizeMJCFFileString(skin->file, source_file, mesh_dir);
        }
    }

    mjs_setString(spec->compiler.meshdir, "");
    const std::filesystem::path texture_root = texture_dir.empty()
                                                       ? source_file.parent_path()
                                                       : ResolveMJCFAssetPath(
                                                                 source_file,
                                                                 "",
                                                                 texture_dir + "/placeholder")
                                                                 .parent_path();
    mjs_setString(spec->compiler.texturedir, texture_root.string().c_str());
    mjs_setString(spec->modelfiledir, "");
}

struct MJCFMeshAssetTable {
    std::filesystem::path primary_root;
    std::filesystem::path fallback_root;
    std::string namespace_hint;
    std::unordered_map<int, std::filesystem::path> resolved_paths;
};

MJCFMeshAssetTable BuildMeshAssetTable(const std::string& input_path, const std::string& namespace_hint) {
    MJCFMeshAssetTable table;
    const std::filesystem::path source_file(input_path);
    table.fallback_root = source_file.parent_path();
    table.namespace_hint = namespace_hint.empty() ? source_file.stem().string() : namespace_hint;

    char error[kMuJoCoErrorBufferSize] = {};
    std::unique_ptr<mjSpec, decltype(&mj_deleteSpec)> spec(
            mj_parseXML(input_path.c_str(), nullptr, error, sizeof(error)),
            mj_deleteSpec);
    if (!spec) {
        LOG_ERROR("MuJoCo failed to parse MJCF '{}' while resolving mesh assets: {}.", input_path, error);
        return table;
    }

    const std::string original_mesh_dir = ReadMuJoCoString(spec->compiler.meshdir);
    if (!original_mesh_dir.empty()) {
        const std::filesystem::path raw_mesh_dir(original_mesh_dir);
        table.primary_root = raw_mesh_dir.is_absolute()
                                     ? raw_mesh_dir.lexically_normal()
                                     : (source_file.parent_path() / raw_mesh_dir).lexically_normal();
    } else {
        table.primary_root = table.fallback_root;
    }

    NormalizeMJCFAssetPaths(spec.get(), source_file);
    const std::string mesh_dir = ReadMuJoCoString(spec->compiler.meshdir);
    for (mjsElement* element = mjs_firstElement(spec.get(), mjOBJ_MESH);
         element != nullptr;
         element = mjs_nextElement(spec.get(), element)) {
        mjsMesh* mesh = mjs_asMesh(element);
        if (mesh == nullptr) {
            continue;
        }

        const int mesh_id = mjs_getId(element);
        const std::string file = ReadMuJoCoString(mesh->file);
        if (mesh_id < 0 || file.empty()) {
            continue;
        }

        table.resolved_paths[mesh_id] = ResolveMJCFAssetPath(source_file, mesh_dir, file);
    }

    return table;
}

SceneState::NodeData MakeRobotNode(const std::string& name, const std::string& source_path) {
    SceneState::NodeData node_data;
    node_data.type = "Robot3D";
    node_data.name = name.empty() ? "MuJoCoRobot" : name;
    AddProperty(node_data, "source_path", source_path);
    return node_data;
}

SceneState::NodeData MakeBodyLinkNode(const mjModel* model,
                                      int body_id,
                                      int parent,
                                      const Affine3& local_transform,
                                      const mjData* stand_data) {
    SceneState::NodeData node_data;
    node_data.type = "Link3D";
    node_data.name = GetMuJoCoName(model, mjOBJ_BODY, body_id, fmt::format("body_{}", body_id));
    node_data.parent = parent;
    AddTransformProperties(node_data, local_transform.translation(), local_transform.linear());
    AddProperty(node_data, "has_inertial", model->body_mass[body_id] > 0.0);
    AddProperty(node_data, "mass", static_cast<RealType>(model->body_mass[body_id]));
    AddProperty(node_data, "center_of_mass", ToVector3(model->body_ipos + 3 * body_id));
    AddProperty(node_data, "inertia_orientation", ToQuaternionWxyz(model->body_iquat + 4 * body_id));
    AddProperty(node_data, "inertia_diagonal", ToVector3(model->body_inertia + 3 * body_id));
    AddProperty(node_data, "inertia_off_diagonal", Vector3{0.0, 0.0, 0.0});
    if (model->body_gravcomp != nullptr && model->body_gravcomp[body_id] > 0.0) {
        AddProperty(node_data, "gravity_compensation", static_cast<RealType>(model->body_gravcomp[body_id]));
    }
    // Import floating-base stand keyframe velocity onto Link3D in Gobot's world frame.
    // MuJoCo mjJNT_FREE stores qvel[0..2] as world-frame linear velocity and qvel[3..5] as
    // body-local angular velocity; rotate angular velocity into world frame via free-joint quat.
    if (stand_data != nullptr && stand_data->qvel != nullptr) {
        for (int joint_offset = 0; joint_offset < model->body_jntnum[body_id]; ++joint_offset) {
            const int joint_id = model->body_jntadr[body_id] + joint_offset;
            if (model->jnt_type[joint_id] != mjJNT_FREE) {
                continue;
            }
            const int qpos_adr = model->jnt_qposadr[joint_id];
            const int dof_adr = model->jnt_dofadr[joint_id];
            if (qpos_adr >= 0 && qpos_adr + 6 < model->nq &&
                dof_adr >= 0 && dof_adr + 5 < model->nv) {
                const Vector3 linear_vel_world = ToVector3(stand_data->qvel + dof_adr);
                const Matrix3 body_world_rot = ToMatrix3FromMuJoCoQuat(stand_data->qpos + qpos_adr + 3);
                const Vector3 angular_vel_body = ToVector3(stand_data->qvel + dof_adr + 3);
                const Vector3 angular_vel_world = body_world_rot * angular_vel_body;
                if (linear_vel_world != Vector3::Zero()) {
                    AddProperty(node_data, "initial_linear_velocity", linear_vel_world);
                }
                if (angular_vel_world != Vector3::Zero()) {
                    AddProperty(node_data, "initial_angular_velocity", angular_vel_world);
                }
            }
            break;
        }
    }
    AddProperty(node_data, "role", LinkRole::Physical);
    return node_data;
}

struct JointMimicImport {
    int master_id{-1};
    std::string master_joint;
    RealType multiplier{1.0};
    RealType offset{0.0};
    RealType stiffness{0.0};
    RealType damping{0.0};
    RealType compliance{0.0};
    RealType damping_ratio{1.0};
    std::vector<RealType> impedance{0.9, 0.95, 0.001, 0.5, 2.0};
};

std::string ResolveMuJoCoJointName(const mjModel* model, int joint_id) {
    if (model == nullptr || joint_id < 0 || joint_id >= model->njnt) {
        return fmt::format("joint_{}", joint_id);
    }
    const int body_id = model->jnt_bodyid[joint_id];
    const std::string child_link = GetMuJoCoName(
            model, mjOBJ_BODY, body_id, fmt::format("body_{}", body_id));
    return GetMuJoCoName(model, mjOBJ_JOINT, joint_id, fmt::format("{}_joint", child_link));
}

bool ExtractJointMimicEqualities(const mjModel* model,
                                 std::unordered_map<int, JointMimicImport>* out_mimics,
                                 std::string* error) {
    if (out_mimics == nullptr) {
        return false;
    }
    out_mimics->clear();
    if (model == nullptr) {
        return true;
    }
    for (int eq_id = 0; eq_id < model->neq; ++eq_id) {
        if (model->eq_type[eq_id] != mjEQ_JOINT) {
            continue;
        }
        if (model->eq_active0 != nullptr && model->eq_active0[eq_id] == 0) {
            continue;
        }
        const std::string eq_name = GetMuJoCoName(
                model, mjOBJ_EQUALITY, eq_id, fmt::format("equality_{}", eq_id));
        const int follower_id = model->eq_obj1id[eq_id];
        const int master_id = model->eq_obj2id[eq_id];
        if (follower_id < 0 || follower_id >= model->njnt) {
            if (error != nullptr) {
                *error = fmt::format(
                        "Unsupported MJCF joint equality '{}': invalid follower joint id {}.",
                        eq_name, follower_id);
            }
            return false;
        }
        const std::string follower_name = ResolveMuJoCoJointName(model, follower_id);
        if (master_id < 0) {
            if (error != nullptr) {
                *error = fmt::format(
                        "Unsupported MJCF joint equality '{}' on joint '{}': single-joint lock equalities without joint2 cannot be converted to linear mimic_joint.",
                        eq_name, follower_name);
            }
            return false;
        }
        if (master_id >= model->njnt || follower_id == master_id) {
            if (error != nullptr) {
                *error = fmt::format(
                        "Unsupported MJCF joint equality '{}': invalid master joint id {} for follower '{}'.",
                        eq_name, master_id, follower_name);
            }
            return false;
        }
        const std::string master_name = ResolveMuJoCoJointName(model, master_id);
        const int t1 = model->jnt_type[follower_id];
        const int t2 = model->jnt_type[master_id];
        if ((t1 != mjJNT_HINGE && t1 != mjJNT_SLIDE) ||
            (t2 != mjJNT_HINGE && t2 != mjJNT_SLIDE)) {
            if (error != nullptr) {
                *error = fmt::format(
                        "Unsupported MJCF joint equality '{}' ({} -> {}): only 1-DoF hinge/slide joints are supported.",
                        eq_name, follower_name, master_name);
            }
            return false;
        }
        if (out_mimics->contains(follower_id)) {
            if (error != nullptr) {
                *error = fmt::format(
                        "Unsupported MJCF joint equality '{}': multiple active joint equalities target follower joint '{}'.",
                        eq_name, follower_name);
            }
            return false;
        }
        const mjtNum* poly = model->eq_data + mjNEQDATA * eq_id;
        for (int idx = 0; idx < 5; ++idx) {
            if (!std::isfinite(poly[idx])) {
                if (error != nullptr) {
                    *error = fmt::format(
                            "Unsupported MJCF joint equality '{}' ({} -> {}): non-finite polycoef term at index {}.",
                            eq_name, follower_name, master_name, idx);
                }
                return false;
            }
        }
        if (std::abs(poly[2]) > 1e-12 || std::abs(poly[3]) > 1e-12 || std::abs(poly[4]) > 1e-12) {
            if (error != nullptr) {
                *error = fmt::format(
                        "Unsupported nonlinear MJCF joint equality '{}' ({} -> {}): polycoef=[{}, {}, {}, {}, {}] has non-zero quadratic/cubic/quartic terms; linear mimic_joint cannot preserve nonlinear couplings.",
                        eq_name, follower_name, master_name,
                        poly[0], poly[1], poly[2], poly[3], poly[4]);
            }
            return false;
        }
        const mjtNum* solref = model->eq_solref + mjNREF * eq_id;
        if (!std::isfinite(solref[0]) || !std::isfinite(solref[1])) {
            if (error != nullptr) {
                *error = fmt::format(
                        "Unsupported MJCF joint equality '{}' ({} -> {}): non-finite solref.",
                        eq_name, follower_name, master_name);
            }
            return false;
        }
        JointMimicImport mimic;
        if (solref[0] > 0.0 && solref[1] > 0.0) {
            mimic.stiffness = static_cast<RealType>(0.0);
            mimic.damping = static_cast<RealType>(0.0);
            mimic.compliance = static_cast<RealType>(solref[0] * solref[0]);
            mimic.damping_ratio = static_cast<RealType>(solref[1]);
        } else if (solref[0] <= 0.0 && solref[1] <= 0.0 && (solref[0] < 0.0 || solref[1] < 0.0)) {
            mimic.stiffness = static_cast<RealType>(-solref[0]);
            mimic.damping = static_cast<RealType>(-solref[1]);
            mimic.compliance = static_cast<RealType>(0.0);
            mimic.damping_ratio = static_cast<RealType>(1.0);
        } else {
            if (error != nullptr) {
                *error = fmt::format(
                        "Unsupported MJCF joint equality '{}' ({} -> {}): solref=[{}, {}] must be either positive (timeconst, dampratio) or direct non-positive (-stiffness, -damping) with at least one negative term.",
                        eq_name, follower_name, master_name, solref[0], solref[1]);
            }
            return false;
        }
        const mjtNum* solimp = model->eq_solimp + mjNIMP * eq_id;
        mimic.impedance.assign(mjNIMP, static_cast<RealType>(0.0));
        for (int idx = 0; idx < mjNIMP; ++idx) {
            mimic.impedance[static_cast<std::size_t>(idx)] = static_cast<RealType>(solimp[idx]);
        }
        if (!IsValidConstraintImpedance(mimic.impedance)) {
            if (error != nullptr) {
                *error = fmt::format(
                        "Unsupported MJCF joint equality '{}' ({} -> {}): solimp=[{}, {}, {}, {}, {}] violates constraint impedance bounds.",
                        eq_name, follower_name, master_name,
                        solimp[0], solimp[1], solimp[2], solimp[3], solimp[4]);
            }
            return false;
        }
        const int qadr1 = model->jnt_qposadr[follower_id];
        const int qadr2 = model->jnt_qposadr[master_id];
        const double ref1 = (qadr1 >= 0 && qadr1 < model->nq) ? model->qpos0[qadr1] : 0.0;
        const double ref2 = (qadr2 >= 0 && qadr2 < model->nq) ? model->qpos0[qadr2] : 0.0;
        const double abs_offset = poly[0] + ref1 - poly[1] * ref2;
        if (!std::isfinite(abs_offset)) {
            if (error != nullptr) {
                *error = fmt::format(
                        "Unsupported MJCF joint equality '{}' ({} -> {}): non-finite reference-compensated offset.",
                        eq_name, follower_name, master_name);
            }
            return false;
        }
        mimic.master_id = master_id;
        mimic.master_joint = master_name;
        mimic.multiplier = static_cast<RealType>(poly[1]);
        mimic.offset = static_cast<RealType>(abs_offset);
        out_mimics->emplace(follower_id, std::move(mimic));
    }

    // Reject cyclic active joint equality chains (e.g. j1 -> j2 -> j1).
    for (const auto& [follower_id, mimic] : *out_mimics) {
        std::unordered_set<int> visited{follower_id};
        int cursor = mimic.master_id;
        while (true) {
            if (!visited.insert(cursor).second) {
                if (error != nullptr) {
                    *error = fmt::format(
                            "Unsupported cyclic MJCF joint equality chain involving '{}'.",
                            ResolveMuJoCoJointName(model, follower_id));
                }
                return false;
            }
            const auto next_it = out_mimics->find(cursor);
            if (next_it == out_mimics->end()) {
                break;
            }
            cursor = next_it->second.master_id;
        }
    }
    return true;
}

JointType ToGobotJointType(int mujoco_joint_type) {
    switch (mujoco_joint_type) {
        case mjJNT_FREE:
            return JointType::Floating;
        case mjJNT_BALL:
            return JointType::Ball;
        case mjJNT_SLIDE:
            return JointType::Prismatic;
        case mjJNT_HINGE:
            return JointType::Revolute;
        default:
            return JointType::Fixed;
    }
}

SceneState::NodeData MakeBodyJointNode(const mjModel* model,
                                       int joint_id,
                                       int parent,
                                       const std::string& parent_link,
                                       const std::string& child_link,
                                       const Affine3& local_transform,
                                       const mjData* data,
                                       std::vector<std::string>* out_warnings) {
    SceneState::NodeData node_data;
    node_data.type = "Joint3D";
    node_data.name = GetMuJoCoName(model, mjOBJ_JOINT, joint_id, fmt::format("{}_joint", child_link));
    node_data.parent = parent;
    AddTransformProperties(node_data, local_transform.translation(), local_transform.linear());
    AddProperty(node_data, "joint_type", ToGobotJointType(model->jnt_type[joint_id]));
    AddProperty(node_data, "parent_link", parent_link);
    AddProperty(node_data, "child_link", child_link);
    AddProperty(node_data, "axis", ToVector3(model->jnt_axis + 3 * joint_id));

    RealType lower_limit = 0.0;
    RealType upper_limit = 0.0;
    if (model->jnt_limited[joint_id]) {
        lower_limit = model->jnt_range[2 * joint_id];
        upper_limit = model->jnt_range[2 * joint_id + 1];
    }
    AddProperty(node_data, "lower_limit", lower_limit);
    AddProperty(node_data, "upper_limit", upper_limit);

    RealType effort_limit = 0.0;
    if (model->jnt_actfrclimited[joint_id]) {
        effort_limit = std::max(std::abs(model->jnt_actfrcrange[2 * joint_id]),
                                std::abs(model->jnt_actfrcrange[2 * joint_id + 1]));
    }
    AddProperty(node_data, "effort_limit", effort_limit);

    const int dof_address = model->jnt_dofadr[joint_id];
    AddProperty(node_data, "velocity_limit", static_cast<RealType>(0.0));
    AddProperty(node_data, "damping",
                dof_address >= 0 && dof_address < model->nv
                        ? static_cast<RealType>(model->dof_damping[dof_address])
                        : static_cast<RealType>(0.0));
    AddProperty(node_data, "armature",
                dof_address >= 0 && dof_address < model->nv
                        ? static_cast<RealType>(model->dof_armature[dof_address])
                        : static_cast<RealType>(0.0));
    AddProperty(node_data, "friction_loss",
                dof_address >= 0 && dof_address < model->nv
                        ? static_cast<RealType>(model->dof_frictionloss[dof_address])
                        : static_cast<RealType>(0.0));
    const mjtNum* limit_response = model->jnt_solref + 2 * joint_id;
    const bool spring_response = limit_response[0] <= 0 && limit_response[1] <= 0;
    AddProperty(node_data, "limit_stiffness", RealType(spring_response ? -limit_response[0] : 0));
    AddProperty(node_data, "limit_damping", RealType(spring_response ? -limit_response[1] : 0));
    AddProperty(node_data, "limit_compliance", RealType(spring_response ? 0 : limit_response[0] * limit_response[0]));
    AddProperty(node_data, "limit_damping_ratio", RealType(spring_response ? 1 : limit_response[1]));
    const mjtNum* limit_impedance = model->jnt_solimp + 5 * joint_id;
    AddProperty(node_data, "limit_impedance", std::vector<RealType>(limit_impedance, limit_impedance + 5));
    RealType initial_joint_position = 0.0;
    RealType reference_joint_position = 0.0;
    RealType initial_joint_velocity = 0.0;
    if (model->jnt_type[joint_id] == mjJNT_HINGE || model->jnt_type[joint_id] == mjJNT_SLIDE) {
        const int qpos_address = model->jnt_qposadr[joint_id];
        if (qpos_address >= 0 && qpos_address < model->nq) {
            initial_joint_position = static_cast<RealType>(data->qpos[qpos_address]);
            reference_joint_position = static_cast<RealType>(model->qpos0[qpos_address]);
        }
        if (dof_address >= 0 && dof_address < model->nv && data->qvel != nullptr) {
            initial_joint_velocity = static_cast<RealType>(data->qvel[dof_address]);
        }
    } else if (model->jnt_type[joint_id] == mjJNT_BALL &&
               dof_address >= 0 && dof_address + 2 < model->nv &&
               data->qvel != nullptr) {
        if (data->qvel[dof_address + 0] != 0.0 ||
            data->qvel[dof_address + 1] != 0.0 ||
            data->qvel[dof_address + 2] != 0.0) {
            const std::string warning = fmt::format(
                    "MJCF stand keyframe initial velocity on ball joint '{}' is not yet supported and was not imported.",
                    node_data.name);
            LOG_WARN("{}", warning);
            if (out_warnings != nullptr) {
                out_warnings->push_back(warning);
            }
        }
    }
    AddProperty(node_data, "joint_position", initial_joint_position);
    AddProperty(node_data, "initial_position", initial_joint_position);
    if (initial_joint_velocity != static_cast<RealType>(0.0)) {
        AddProperty(node_data, "initial_velocity", initial_joint_velocity);
    }
    if (reference_joint_position != static_cast<RealType>(0.0)) {
        AddProperty(node_data, "joint_reference_position", reference_joint_position);
    }
    if (reference_joint_position != static_cast<RealType>(0.0) ||
        initial_joint_position != static_cast<RealType>(0.0)) {
        AddProperty(node_data, "motion_reference_position", reference_joint_position);
    }
    return node_data;
}

Ref<Shape3D> MakeGeomShape(const mjModel* model, int geom_id) {
    const mjtNum* size = model->geom_size + 3 * geom_id;
    switch (model->geom_type[geom_id]) {
        case mjGEOM_PLANE:
            return dynamic_pointer_cast<Shape3D>(MakeRef<PlaneShape3D>());
        case mjGEOM_MESH: {
            const int mesh_id = model->geom_dataid[geom_id];
            if (mesh_id < 0 || mesh_id >= model->nmesh) {
                return {};
            }
            // MuJoCo's compiled vertices already include asset scale and are
            // centered in the mesh inertia frame. geom_pos/quat use that same
            // frame; importing the source file here would apply it twice.
            std::vector<Vector3> vertices;
            std::vector<std::uint32_t> indices;
            vertices.reserve(model->mesh_vertnum[mesh_id]);
            indices.reserve(3 * model->mesh_facenum[mesh_id]);
            for (int index = 0; index < model->mesh_vertnum[mesh_id]; ++index) {
                const float* vertex = model->mesh_vert + 3 * (model->mesh_vertadr[mesh_id] + index);
                vertices.emplace_back(vertex[0], vertex[1], vertex[2]);
            }
            std::set<std::array<std::uint32_t, 3>> unique_faces;
            for (int index = 0; index < model->mesh_facenum[mesh_id]; ++index) {
                const int* face = model->mesh_face + 3 * (model->mesh_faceadr[mesh_id] + index);
                std::array<std::uint32_t, 3> triangle{
                        static_cast<std::uint32_t>(face[0]), static_cast<std::uint32_t>(face[1]),
                        static_cast<std::uint32_t>(face[2])};
                const Vector3 a = vertices[triangle[1]] - vertices[triangle[0]];
                const Vector3 b = vertices[triangle[2]] - vertices[triangle[0]];
                const RealType scale = std::max({a.norm(), b.norm(), (a - b).norm()});
                const RealType tolerance = std::numeric_limits<RealType>::epsilon() * 128.0 * scale * scale;
                auto sorted = triangle;
                std::sort(sorted.begin(), sorted.end());
                // STL inputs can contain duplicate or numerically flat faces.
                // Retain ALL vertices: the convex collision hull is unchanged.
                if (a.cross(b).norm() > tolerance && unique_faces.insert(sorted).second) {
                    indices.insert(indices.end(), triangle.begin(), triangle.end());
                }
            }
            if (indices.empty()) {
                return {};
            }
            Ref<ArrayMesh> mesh = MakeRef<ArrayMesh>();
            mesh->SetSurface(std::move(vertices), std::move(indices));
            Ref<ConvexMeshShape3D> shape = MakeRef<ConvexMeshShape3D>();
            shape->SetMesh(mesh);
            return dynamic_pointer_cast<Shape3D>(shape);
        }
        case mjGEOM_BOX: {
            Ref<BoxShape3D> shape = MakeRef<BoxShape3D>();
            shape->SetSize(Vector3{
                    static_cast<RealType>(size[0] * 2.0),
                    static_cast<RealType>(size[1] * 2.0),
                    static_cast<RealType>(size[2] * 2.0)});
            return dynamic_pointer_cast<Shape3D>(shape);
        }
        case mjGEOM_SPHERE: {
            Ref<SphereShape3D> shape = MakeRef<SphereShape3D>();
            shape->SetRadius(static_cast<RealType>(size[0]));
            return dynamic_pointer_cast<Shape3D>(shape);
        }
        case mjGEOM_CYLINDER: {
            Ref<CylinderShape3D> shape = MakeRef<CylinderShape3D>();
            shape->SetRadius(static_cast<RealType>(size[0]));
            shape->SetHeight(static_cast<RealType>(size[1] * 2.0));
            return dynamic_pointer_cast<Shape3D>(shape);
        }
        case mjGEOM_CAPSULE: {
            Ref<CapsuleShape3D> shape = MakeRef<CapsuleShape3D>();
            shape->SetRadius(static_cast<RealType>(size[0]));
            shape->SetHeight(static_cast<RealType>(size[1] * 2.0));
            return dynamic_pointer_cast<Shape3D>(shape);
        }
        default:
            return {};
    }
}

SceneState::NodeData MakeGeomCollisionNode(const mjModel* model, int geom_id, int parent) {
    SceneState::NodeData node_data;
    node_data.type = "CollisionShape3D";
    node_data.name = GetMuJoCoName(model, mjOBJ_GEOM, geom_id, fmt::format("geom_{}", geom_id));
    node_data.parent = parent;
    AddTransformProperties(node_data,
                           ToVector3(model->geom_pos + 3 * geom_id),
                           ToMatrix3FromMuJoCoQuat(model->geom_quat + 4 * geom_id));
    AddProperty(node_data, "shape", MakeGeomShape(model, geom_id));
    const Vector3 friction = ToVector3(model->geom_friction + 3 * geom_id);
    Ref<PhysicsMaterial3D> material = MakeRef<PhysicsMaterial3D>();
    material->SetSlidingFriction(friction.x());
    material->SetTorsionalFriction(friction.y());
    material->SetRollingFriction(friction.z());
    material->SetContactPriority(model->geom_priority[geom_id]);
    const mjtNum* impedance = model->geom_solimp + 5 * geom_id;
    material->SetContactImpedance(std::vector<RealType>(impedance, impedance + 5));
    switch (model->geom_condim[geom_id]) {
        case 1: material->SetContactFrictionMode("frictionless"); break;
        case 3: material->SetContactFrictionMode("sliding"); break;
        case 4: material->SetContactFrictionMode("sliding_torsional"); break;
        case 6: material->SetContactFrictionMode("sliding_torsional_rolling"); break;
        default: break;
    }
    const RealType time_constant = static_cast<RealType>(model->geom_solref[2 * geom_id]);
    material->SetContactCompliance(time_constant > 0.0 ? time_constant * time_constant : 0.0);
    material->SetContactDamping(
            std::max<RealType>(0.0, static_cast<RealType>(model->geom_solref[2 * geom_id + 1])));
    AddProperty(node_data, "physics_material", material);
    AddProperty(node_data, "collision_layer",
                static_cast<std::uint32_t>(model->geom_contype[geom_id]));
    AddProperty(node_data, "collision_mask",
                static_cast<std::uint32_t>(model->geom_conaffinity[geom_id]));
    const RealType contact_offset = static_cast<RealType>(model->geom_margin[geom_id]);
    const RealType gap = static_cast<RealType>(model->geom_gap[geom_id]);
    AddProperty(node_data, "contact_offset", contact_offset);
    AddProperty(node_data, "rest_offset", contact_offset - gap);
    AddProperty(node_data, "visible", false);
    return node_data;
}

Ref<PBRMaterial3D> MakeGeomVisualMaterial(const mjModel* model, int geom_id, const Color& color) {
    Ref<PBRMaterial3D> material = MakeRef<PBRMaterial3D>();
    material->SetAlbedo(color);
    if (const int material_id = model->geom_matid[geom_id]; material_id >= 0 && material_id < model->nmat) {
        material->SetMetallic(static_cast<RealType>(model->mat_metallic[material_id]));
        material->SetRoughness(static_cast<RealType>(model->mat_roughness[material_id]));
        material->SetSpecular(static_cast<RealType>(model->mat_specular[material_id]));
    }
    return material;
}

Ref<ArrayMesh> MakeZAlignedCapsuleVisualMesh(RealType radius, RealType half_length) {
    constexpr int kRadialSegments = 20;
    constexpr int kHemisphereRings = 6;
    const RealType safe_radius = std::max<RealType>(radius, static_cast<RealType>(1e-5));
    const RealType safe_half = std::max<RealType>(half_length, static_cast<RealType>(0.0));

    std::vector<Vector3> vertices;
    std::vector<Vector3> normals;
    std::vector<Vector2> uv0;
    std::vector<std::uint32_t> indices;

    const int total_rings = 2 * kHemisphereRings + 2;
    const int stride = kRadialSegments + 1;
    vertices.reserve(static_cast<std::size_t>(total_rings * stride));
    normals.reserve(vertices.capacity());
    uv0.reserve(vertices.capacity());

    auto push_ring = [&](RealType z_center, RealType theta, RealType v) {
        const RealType sin_t = std::sin(theta);
        const RealType cos_t = std::cos(theta);
        for (int seg = 0; seg <= kRadialSegments; ++seg) {
            const RealType u = static_cast<RealType>(seg) / static_cast<RealType>(kRadialSegments);
            const RealType phi = static_cast<RealType>(2.0 * Math_PI) * u;
            const Vector3 normal{std::cos(phi) * sin_t, std::sin(phi) * sin_t, cos_t};
            vertices.emplace_back(normal.x() * safe_radius,
                                  normal.y() * safe_radius,
                                  z_center + normal.z() * safe_radius);
            normals.push_back(normal);
            uv0.emplace_back(u, v);
        }
    };

    // Top hemisphere: theta from 0 (+Z pole) to pi/2 (top equator)
    for (int r = 0; r <= kHemisphereRings; ++r) {
        const RealType frac = static_cast<RealType>(r) / static_cast<RealType>(kHemisphereRings);
        push_ring(safe_half, static_cast<RealType>(0.5 * Math_PI) * frac, frac * static_cast<RealType>(0.35));
    }
    // Bottom hemisphere: theta from pi/2 (bottom equator) to pi (-Z pole)
    for (int r = 0; r <= kHemisphereRings; ++r) {
        const RealType frac = static_cast<RealType>(r) / static_cast<RealType>(kHemisphereRings);
        push_ring(-safe_half,
                  static_cast<RealType>(0.5 * Math_PI) * (static_cast<RealType>(1.0) + frac),
                  static_cast<RealType>(0.65) + frac * static_cast<RealType>(0.35));
    }

    for (int r = 0; r < total_rings - 1; ++r) {
        for (int seg = 0; seg < kRadialSegments; ++seg) {
            const auto a = static_cast<std::uint32_t>(r * stride + seg);
            const auto b = static_cast<std::uint32_t>((r + 1) * stride + seg);
            const std::uint32_t c = a + 1;
            const std::uint32_t d = b + 1;
            indices.insert(indices.end(), {a, b, c, c, b, d});
        }
    }

    Ref<ArrayMesh> mesh = MakeRef<ArrayMesh>();
    mesh->SetSurface(vertices, indices, normals, {}, {}, uv0);
    return mesh;
}

Ref<Mesh> MakePrimitiveVisualMesh(const mjModel* model, int geom_id, Matrix3* out_local_rot) {
    if (out_local_rot != nullptr) {
        *out_local_rot = Matrix3::Identity();
    }
    const mjtNum* size = model->geom_size + 3 * geom_id;
    switch (model->geom_type[geom_id]) {
        case mjGEOM_BOX: {
            Ref<BoxMesh> mesh = MakeRef<BoxMesh>();
            mesh->SetSize(Vector3{
                    static_cast<RealType>(size[0] * 2.0),
                    static_cast<RealType>(size[1] * 2.0),
                    static_cast<RealType>(size[2] * 2.0)});
            return dynamic_pointer_cast<Mesh>(mesh);
        }
        case mjGEOM_SPHERE: {
            Ref<SphereMesh> mesh = MakeRef<SphereMesh>();
            mesh->SetRadius(static_cast<RealType>(size[0]));
            return dynamic_pointer_cast<Mesh>(mesh);
        }
        case mjGEOM_CYLINDER: {
            Ref<CylinderMesh> mesh = MakeRef<CylinderMesh>();
            mesh->SetRadius(static_cast<RealType>(size[0]));
            mesh->SetHeight(static_cast<RealType>(size[1] * 2.0));
            if (out_local_rot != nullptr) {
                // CylinderMesh is Y-aligned; rotate +90 deg about X so local +Y maps to MuJoCo +Z.
                *out_local_rot = Eigen::AngleAxis<RealType>(
                        static_cast<RealType>(0.5 * Math_PI), Vector3::UnitX()).toRotationMatrix();
            }
            return dynamic_pointer_cast<Mesh>(mesh);
        }
        case mjGEOM_PLANE: {
            Ref<PlaneMesh> mesh = MakeRef<PlaneMesh>();
            const RealType width = size[0] > 0.0 ? static_cast<RealType>(size[0] * 2.0) : static_cast<RealType>(20.0);
            const RealType depth = size[1] > 0.0 ? static_cast<RealType>(size[1] * 2.0) : static_cast<RealType>(20.0);
            mesh->SetSize(Vector2{width, depth});
            return dynamic_pointer_cast<Mesh>(mesh);
        }
        case mjGEOM_CAPSULE:
            return dynamic_pointer_cast<Mesh>(MakeZAlignedCapsuleVisualMesh(
                    static_cast<RealType>(size[0]), static_cast<RealType>(size[1])));
        default:
            return {};
    }
}

bool ShouldEmitPrimitiveVisual(const mjModel* model, int geom_id, bool collides) {
    const int group = model->geom_group[geom_id];
    if (!collides) {
        return group < 3;
    }
    return group == 1 || group == 2;
}

SceneState::NodeData MakeGeomPrimitiveVisualNode(const mjModel* model,
                                                 int geom_id,
                                                 int parent,
                                                 bool collides) {
    SceneState::NodeData node_data;
    node_data.type = "MeshInstance3D";
    const std::string base_name = GetMuJoCoName(model, mjOBJ_GEOM, geom_id, fmt::format("geom_{}", geom_id));
    node_data.name = collides ? base_name + "__visual" : base_name;
    node_data.parent = parent;

    Matrix3 mesh_local_rot = Matrix3::Identity();
    Ref<Mesh> mesh = MakePrimitiveVisualMesh(model, geom_id, &mesh_local_rot);
    const Matrix3 geom_rot = ToMatrix3FromMuJoCoQuat(model->geom_quat + 4 * geom_id);
    AddTransformProperties(node_data, ToVector3(model->geom_pos + 3 * geom_id), geom_rot * mesh_local_rot);

    const Color color = GetGeomColor(model, geom_id);
    Ref<PBRMaterial3D> material = MakeGeomVisualMaterial(model, geom_id, color);
    if (mesh.IsValid()) {
        if (auto prim = dynamic_pointer_cast<PrimitiveMesh>(mesh); prim.IsValid()) {
            prim->SetMaterial(dynamic_pointer_cast<Material>(material));
        } else if (auto arr = dynamic_pointer_cast<ArrayMesh>(mesh); arr.IsValid()) {
            arr->SetMaterial(dynamic_pointer_cast<Material>(material));
        }
        AddProperty(node_data, "mesh", mesh);
    }
    AddProperty(node_data, "surface_color", color);
    AddProperty(node_data, "material", dynamic_pointer_cast<Material>(material));
    return node_data;
}

SceneState::NodeData MakeGeomVisualNode(const mjModel* model,
                                        int geom_id,
                                        int parent,
                                        const MJCFMeshAssetTable& mesh_assets,
                                        RobotImportMeshes& meshes,
                                        ResourceImportFiles* import_files) {
    SceneState::NodeData node_data;
    node_data.type = "MeshInstance3D";
    node_data.name = MakeUniqueVisualName(model, geom_id);
    node_data.parent = parent;

    const int mesh_id = model->geom_dataid[geom_id];
    mjtNum position[3] = {};
    mjtNum quaternion[4] = {};
    mju_copy3(position, model->geom_pos + 3 * geom_id);
    mju_copy4(quaternion, model->geom_quat + 4 * geom_id);
    InvertFrameAccumulation(position, quaternion, model->mesh_pos + 3 * mesh_id, model->mesh_quat + 4 * mesh_id);
    AddTransformProperties(node_data, ToVector3(position), ToMatrix3FromMuJoCoQuat(quaternion));

    auto mesh_path_iter = mesh_assets.resolved_paths.find(mesh_id);
    if (mesh_path_iter != mesh_assets.resolved_paths.end()) {
        const std::string resource_path = StageMJCFAssetIntoProject(
                mesh_path_iter->second,
                mesh_assets.primary_root,
                mesh_assets.fallback_root,
                mesh_assets.namespace_hint,
                import_files);
        auto mesh = meshes.Get(resource_path);
        AddProperty(node_data, "mesh", mesh);
    }

    const mjtNum* scale = model->mesh_scale + 3 * mesh_id;
    AddProperty(node_data, "scale", Vector3{
            static_cast<RealType>(scale[0]),
            static_cast<RealType>(scale[1]),
            static_cast<RealType>(scale[2])});
    const Color color = GetGeomColor(model, geom_id);
    AddProperty(node_data, "surface_color", color);
    AddProperty(node_data, "material", dynamic_pointer_cast<Material>(MakeGeomVisualMaterial(model, geom_id, color)));
    return node_data;
}

void ApplyActuatorsToJoints(const mjModel* model, std::unordered_map<int, SceneState::NodeData>* joint_nodes) {
    if (model == nullptr || joint_nodes == nullptr) {
        return;
    }

    for (int actuator_id = 0; actuator_id < model->nu; ++actuator_id) {
        if (model->actuator_trntype[actuator_id] != mjTRN_JOINT &&
            model->actuator_trntype[actuator_id] != mjTRN_JOINTINPARENT) {
            continue;
        }

        const int joint_id = model->actuator_trnid[2 * actuator_id];
        if (joint_id < 0 || joint_id >= model->njnt) {
            continue;
        }

        auto joint_iter = joint_nodes->find(joint_id);
        if (joint_iter == joint_nodes->end()) {
            continue;
        }

        SceneState::NodeData& joint_node = joint_iter->second;
        if (model->actuator_forcelimited[actuator_id]) {
            const RealType effort_limit = std::max(
                    std::abs(model->actuator_forcerange[2 * actuator_id]),
                    std::abs(model->actuator_forcerange[2 * actuator_id + 1]));
            SetProperty(joint_node, "effort_limit", effort_limit);
            SetProperty(joint_node, "force_lower_limit",
                        static_cast<RealType>(model->actuator_forcerange[2 * actuator_id]));
            SetProperty(joint_node, "force_upper_limit",
                        static_cast<RealType>(model->actuator_forcerange[2 * actuator_id + 1]));
        }

        if (model->actuator_ctrllimited[actuator_id]) {
            SetProperty(joint_node, "control_lower_limit",
                        static_cast<RealType>(model->actuator_ctrlrange[2 * actuator_id]));
            SetProperty(joint_node, "control_upper_limit",
                        static_cast<RealType>(model->actuator_ctrlrange[2 * actuator_id + 1]));
        }

        SetProperty(joint_node, "gear", ToRealVector(model->actuator_gear + 6 * actuator_id, 6));

        const mjtNum* gain = model->actuator_gainprm + mjNGAIN * actuator_id;
        if (LooksLikePositionActuator(model, actuator_id)) {
            SetProperty(joint_node, "drive_mode", JointDriveMode::Position);
            SetProperty(joint_node, "drive_stiffness", static_cast<RealType>(std::abs(gain[0])));
            SetProperty(joint_node, "drive_damping", static_cast<RealType>(
                    std::max<mjtNum>(0.0, -model->actuator_biasprm[mjNBIAS * actuator_id + 2])));
        } else if (LooksLikeVelocityActuator(model, actuator_id)) {
            SetProperty(joint_node, "drive_mode", JointDriveMode::Velocity);
            SetProperty(joint_node, "drive_damping", static_cast<RealType>(std::abs(gain[0])));
        } else if (LooksLikeMotorActuator(model, actuator_id) || IsActuatorForJoint(model, actuator_id, joint_id)) {
            SetProperty(joint_node, "drive_mode", JointDriveMode::Motor);
        }
    }
}
#endif

Ref<Resource> ReadMJCFPackedScene(const std::string& path,
                                  const std::string& original_path,
                                  RobotImportMeshes& meshes,
                                  ResourceImportFiles* import_files,
                                  bool import_physics_settings,
                                  std::string* out_error,
                                  std::vector<std::string>* out_warnings) {
    if (out_error != nullptr) {
        out_error->clear();
    }
    if (out_warnings != nullptr) {
        out_warnings->clear();
    }
    auto set_error = [&](std::string message) -> Ref<Resource> {
        if (out_error != nullptr) {
            *out_error = std::move(message);
        }
        return {};
    };
    const std::string input_path = ResolveInputPath(path);
    const std::string xml = ReadTextFile(input_path);
    if (xml.empty() || !LooksLikeMJCF(xml)) {
        return set_error(fmt::format("File '{}' is empty or is not a valid MJCF document.", path));
    }

#ifndef GOBOT_HAS_MUJOCO
    const std::string err = fmt::format(
            "MuJoCo support is disabled. Reconfigure with -DGOB_BUILD_MUJOCO=ON to load MJCF file {}.",
            path);
    LOG_ERROR("{}", err);
    return set_error(err);
#else
    char error[kMuJoCoErrorBufferSize] = {};
    std::unique_ptr<mjSpec, decltype(&mj_deleteSpec)> spec(
            mj_parseXML(input_path.c_str(), nullptr, error, sizeof(error)),
            mj_deleteSpec);
    if (!spec) {
        const std::string err = fmt::format("MuJoCo failed to parse MJCF '{}': {}.", path, error);
        LOG_ERROR("{}", err);
        return set_error(err);
    }

    NormalizeMJCFAssetPaths(spec.get(), std::filesystem::path(input_path));

    std::unique_ptr<mjModel, decltype(&mj_deleteModel)> model(mj_compile(spec.get(), nullptr), mj_deleteModel);
    if (!model) {
        const char* compile_error = mjs_getError(spec.get());
        const std::string err = fmt::format("MuJoCo failed to compile MJCF '{}': {}.",
                                            path, compile_error != nullptr ? compile_error : "unknown error");
        LOG_ERROR("{}", err);
        return set_error(err);
    }

    std::unordered_map<int, JointMimicImport> joint_mimics;
    std::string mimic_error;
    if (!ExtractJointMimicEqualities(model.get(), &joint_mimics, &mimic_error)) {
        const std::string err = fmt::format("MJCF '{}': {}", path, mimic_error);
        LOG_ERROR("{}", err);
        return set_error(err);
    }

    std::unique_ptr<mjData, decltype(&mj_deleteData)> ref_data(mj_makeData(model.get()), mj_deleteData);
    std::unique_ptr<mjData, decltype(&mj_deleteData)> stand_data(mj_makeData(model.get()), mj_deleteData);
    if (!ref_data || !stand_data) {
        const std::string err = fmt::format("MuJoCo failed to allocate data while importing MJCF '{}'.", path);
        LOG_ERROR("{}", err);
        return set_error(err);
    }
    // Keep articulated body/joint assembly geometry in the model's authored qpos0 reference frame
    // while extracting initial joint positions separately from the "stand" keyframe if present.
    ApplyStandFreeJointsToData(model.get(), ref_data.get());
    mj_forward(model.get(), stand_data.get());
    ApplyStandKeyframeToData(model.get(), stand_data.get());

    Ref<PackedScene> packed_scene = MakeRef<PackedScene>();
    Ref<SceneState> state = packed_scene->GetState();

    const std::string model_name = ReadMJCFModelName(xml);
    const MJCFMeshAssetTable mesh_assets = BuildMeshAssetTable(input_path, model_name);
    auto robot_node = MakeRobotNode(model_name, original_path.empty() ? path : original_path);
    std::vector<std::array<std::string, 2>> exclusions;
    for (int i = 0; i < model->nexclude; ++i) {
        const int signature = model->exclude_signature[i];
        const int first = signature >> 16;
        const int second = signature & 0xffff;
        exclusions.push_back({GetMuJoCoName(model.get(), mjOBJ_BODY, first, fmt::format("body_{}", first)),
                              GetMuJoCoName(model.get(), mjOBJ_BODY, second, fmt::format("body_{}", second))});
    }
    AddProperty(robot_node, "collision_exclusions", exclusions);
    const int robot_index = state->AddNode(robot_node);
    if (import_physics_settings) {
        state->AddNode(MakePhysicsSettingsNode(model.get(), spec.get(), robot_index, out_warnings));
    } else if ((model->opt.disableflags & mjDSBL_GRAVITY) != 0) {
        const std::string warning =
                "MJCF sets <flag gravity=\"disable\"/>, which is skipped because import_physics_settings is false.";
        LOG_WARN("{}", warning);
        if (out_warnings != nullptr) {
            out_warnings->push_back(warning);
        }
    }

    // World-attached geometry stays static, outside all Link3D nodes.
    for (int offset = 0; offset < model->body_geomnum[0]; ++offset) {
        const int geom_id = model->body_geomadr[0] + offset;
        const bool collides = model->geom_contype[geom_id] != 0 || model->geom_conaffinity[geom_id] != 0;
        const int group = model->geom_group[geom_id];
        if (model->geom_type[geom_id] == mjGEOM_MESH && model->geom_dataid[geom_id] >= 0) {
            if (collides && MakeGeomShape(model.get(), geom_id).IsValid()) {
                state->AddNode(MakeGeomCollisionNode(model.get(), geom_id, robot_index));
            }
            if (group < 3) {
                auto visual = MakeGeomVisualNode(model.get(), geom_id, robot_index, mesh_assets, meshes, import_files);
                if (collides) {
                    visual.name += "__visual";
                }
                state->AddNode(std::move(visual));
            }
            continue;
        }
        if (collides && MakeGeomShape(model.get(), geom_id).IsValid()) {
            state->AddNode(MakeGeomCollisionNode(model.get(), geom_id, robot_index));
        }
        if (ShouldEmitPrimitiveVisual(model.get(), geom_id, collides)) {
            state->AddNode(MakeGeomPrimitiveVisualNode(model.get(), geom_id, robot_index, collides));
        }
    }

    std::unordered_map<int, int> body_to_link_node;
    for (int body_id = 1; body_id < model->nbody; ++body_id) {
        const int parent_body_id = model->body_parentid[body_id];
        const int parent_link_index = parent_body_id > 0 && body_to_link_node.contains(parent_body_id)
                                              ? body_to_link_node[parent_body_id]
                                              : robot_index;
        const Affine3 parent_world_transform = parent_body_id > 0
                                                       ? GetBodyWorldTransform(ref_data.get(), parent_body_id)
                                                       : Affine3::Identity();
        const Affine3 body_world_transform = GetBodyWorldTransform(ref_data.get(), body_id);
        const std::string parent_link = parent_body_id > 0
                                                ? GetMuJoCoName(model.get(),
                                                                mjOBJ_BODY,
                                                                parent_body_id,
                                                                fmt::format("body_{}", parent_body_id))
                                                : "";
        const std::string child_link = GetMuJoCoName(model.get(),
                                                     mjOBJ_BODY,
                                                     body_id,
                                                     fmt::format("body_{}", body_id));
        int link_parent_index = parent_link_index;
        Affine3 link_parent_world_transform = parent_world_transform;
        Affine3 joint_parent_world_transform = parent_world_transform;
        if (model->body_jntnum[body_id] == 0 && parent_body_id > 0) {
            // A nested body without a MuJoCo joint is welded to its parent.
            // Preserve that relationship explicitly in the authored physics
            // topology; a scene-tree parent alone is not a physics constraint.
            SceneState::NodeData fixed;
            fixed.type = "Joint3D";
            fixed.name = child_link + "_fixed_joint";
            fixed.parent = parent_link_index;
            const Affine3 local = parent_world_transform.inverse() * body_world_transform;
            AddTransformProperties(fixed, local.translation(), local.linear());
            AddProperty(fixed, "joint_type", JointType::Fixed);
            AddProperty(fixed, "parent_link", parent_link);
            AddProperty(fixed, "child_link", child_link);
            link_parent_index = state->AddNode(fixed);
            link_parent_world_transform = body_world_transform;
        }
        std::unordered_map<int, SceneState::NodeData> body_joint_nodes;
        for (int joint_offset = 0; joint_offset < model->body_jntnum[body_id]; ++joint_offset) {
            const int joint_id = model->body_jntadr[body_id] + joint_offset;
            const Affine3 joint_world_transform = GetJointWorldTransform(model.get(), ref_data.get(), joint_id, body_id);
            const Affine3 joint_local_transform = joint_parent_world_transform.inverse() * joint_world_transform;
            auto [it, inserted] = body_joint_nodes.emplace(
                    joint_id,
                    MakeBodyJointNode(model.get(), joint_id, parent_link_index, parent_link, child_link,
                                      joint_local_transform,
                                      stand_data.get(),
                                      out_warnings));
            if (inserted) {
                if (const auto mimic_it = joint_mimics.find(joint_id); mimic_it != joint_mimics.end()) {
                    AddProperty(it->second, "mimic_joint", mimic_it->second.master_joint);
                    AddProperty(it->second, "mimic_multiplier", mimic_it->second.multiplier);
                    AddProperty(it->second, "mimic_offset", mimic_it->second.offset);
                    AddProperty(it->second, "mimic_stiffness", mimic_it->second.stiffness);
                    AddProperty(it->second, "mimic_damping", mimic_it->second.damping);
                    AddProperty(it->second, "mimic_compliance", mimic_it->second.compliance);
                    AddProperty(it->second, "mimic_damping_ratio", mimic_it->second.damping_ratio);
                    AddProperty(it->second, "mimic_impedance", mimic_it->second.impedance);
                }
            }
            joint_parent_world_transform = joint_world_transform;
        }

        if (!body_joint_nodes.empty()) {
            ApplyActuatorsToJoints(model.get(), &body_joint_nodes);
            for (int joint_offset = 0; joint_offset < model->body_jntnum[body_id]; ++joint_offset) {
                const int joint_id = model->body_jntadr[body_id] + joint_offset;
                auto joint_iter = body_joint_nodes.find(joint_id);
                if (joint_iter != body_joint_nodes.end()) {
                    joint_iter->second.parent = link_parent_index;
                    link_parent_index = state->AddNode(joint_iter->second);
                    link_parent_world_transform =
                            GetJointWorldTransform(model.get(), ref_data.get(), joint_id, body_id);
                }
            }
        }

        const Affine3 link_local_transform = link_parent_world_transform.inverse() * body_world_transform;
        const int link_index = state->AddNode(MakeBodyLinkNode(
                model.get(), body_id, link_parent_index, link_local_transform, stand_data.get()));
        body_to_link_node[body_id] = link_index;

        for (int geom_offset = 0; geom_offset < model->body_geomnum[body_id]; ++geom_offset) {
            const int geom_id = model->body_geomadr[body_id] + geom_offset;
            const bool collides = model->geom_contype[geom_id] != 0 || model->geom_conaffinity[geom_id] != 0;
            const int group = model->geom_group[geom_id];
            if (model->geom_type[geom_id] == mjGEOM_MESH && model->geom_dataid[geom_id] >= 0) {
                if (collides) {
                    state->AddNode(MakeGeomCollisionNode(model.get(), geom_id, link_index));
                }
                if (group < 3) {
                    auto visual = MakeGeomVisualNode(model.get(), geom_id, link_index, mesh_assets, meshes, import_files);
                    if (collides) {
                        visual.name += "__visual";
                    }
                    state->AddNode(std::move(visual));
                }
                continue;
            }
            if (collides && MakeGeomShape(model.get(), geom_id).IsValid()) {
                state->AddNode(MakeGeomCollisionNode(model.get(), geom_id, link_index));
            }
            if (ShouldEmitPrimitiveVisual(model.get(), geom_id, collides)) {
                state->AddNode(MakeGeomPrimitiveVisualNode(model.get(), geom_id, link_index, collides));
            }
        }
    }
    AddSensorsAndSitesToSceneState(state, model.get(), body_to_link_node, robot_index, out_warnings);

    LOG_INFO("MJCF '{}' generated PackedScene with {} nodes.", path, state->GetNodeCount());
    return packed_scene;
#endif
}

} // namespace

bool ResourceFormatLoaderMJCF::IsMuJoCoAvailable() {
#ifdef GOBOT_HAS_MUJOCO
    return true;
#else
    return false;
#endif
}

Ref<Resource> ResourceFormatLoaderMJCF::Load(const std::string& path,
                                             const std::string& original_path,
                                             CacheMode cache_mode) {
    ResourceImportFiles files;
    auto* pending = cache_mode == CacheMode::Ignore ? nullptr : &files;
    RobotImportMeshes meshes(cache_mode, pending);
    Ref<Resource> resource = ReadMJCFPackedScene(
            path, original_path, meshes, pending, import_physics_settings_, &last_error_, &last_warnings_);
    if (!resource.IsValid() || !files.Commit()) {
        return {};
    }
    meshes.Publish();
    return resource;
}

Ref<Resource> ResourceFormatLoaderMJCF::LoadForImport(const std::string& path, ResourceImportFiles& files) {
    RobotImportMeshes meshes(CacheMode::Ignore, &files);
    return ReadMJCFPackedScene(
            path, path, meshes, &files, import_physics_settings_, &last_error_, &last_warnings_);
}

bool ResourceFormatLoaderMJCF::RecognizePath(const std::string& path, const std::string& type_hint) const {
    if (!type_hint.empty() && type_hint != "PackedScene") {
        return false;
    }

    const std::string extension = ToLower(GetFileExtension(path));
    if (extension != "xml" && extension != "mjcf") {
        return false;
    }

    const std::string input_path = ResolveInputPath(path);
    return LooksLikeMJCF(ReadTextFile(input_path));
}

void ResourceFormatLoaderMJCF::GetRecognizedExtensionsForType(const std::string& type,
                                                              std::vector<std::string>* extensions) const {
    if (type.empty() || HandlesType(type)) {
        GetRecognizedExtensions(extensions);
    }
}

void ResourceFormatLoaderMJCF::GetRecognizedExtensions(std::vector<std::string>* extensions) const {
    extensions->push_back("mjcf");
    extensions->push_back("xml");
}

bool ResourceFormatLoaderMJCF::HandlesType(const std::string& type) const {
    return type.empty() || type == "PackedScene";
}

} // namespace gobot

GOBOT_REGISTRATION {

    Class_<ResourceFormatLoaderMJCF>("ResourceFormatLoaderMJCF")
            .constructor()(CtorAsRawPtr)
            .property("import_physics_settings",
                      &ResourceFormatLoaderMJCF::GetImportPhysicsSettings,
                      &ResourceFormatLoaderMJCF::SetImportPhysicsSettings)
            .method("get_last_error", &ResourceFormatLoaderMJCF::GetLastError)
            .method("get_last_warnings", &ResourceFormatLoaderMJCF::GetLastWarnings)
            .method("is_mujoco_available", &ResourceFormatLoaderMJCF::IsMuJoCoAvailable);

};
