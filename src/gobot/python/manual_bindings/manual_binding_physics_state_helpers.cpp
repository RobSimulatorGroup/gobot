#include "manual_bindings_internal.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace gobot::python {

namespace {

template <typename T>
py::array_t<T> MakeArray(std::vector<T> data, std::vector<py::ssize_t> shape) {
    auto* storage = new std::vector<T>(std::move(data));
    T* pointer = storage->data();
    py::capsule owner(storage, [](void* value) {
        delete static_cast<std::vector<T>*>(value);
    });
    return py::array_t<T>(std::move(shape), pointer, owner);
}

py::array_t<RealType> MakeRealArray(std::vector<RealType> data, std::vector<py::ssize_t> shape) {
    return MakeArray<RealType>(std::move(data), std::move(shape));
}

py::array_t<std::uint8_t> MakeBoolArray(std::vector<std::uint8_t> data, std::vector<py::ssize_t> shape) {
    return MakeArray<std::uint8_t>(std::move(data), std::move(shape));
}

void FillVector3(std::vector<RealType>& values, std::size_t offset, const Vector3& vector) {
    values[offset + 0] = vector.x();
    values[offset + 1] = vector.y();
    values[offset + 2] = vector.z();
}

void FillQuaternionWxyz(std::vector<RealType>& values, std::size_t offset, const Quaternion& quaternion) {
    values[offset + 0] = quaternion.w();
    values[offset + 1] = quaternion.x();
    values[offset + 2] = quaternion.y();
    values[offset + 3] = quaternion.z();
}

} // namespace

std::string PhysicsJointControlModeName(PhysicsJointControlMode mode) {
    switch (mode) {
        case PhysicsJointControlMode::Passive:
            return "passive";
        case PhysicsJointControlMode::Position:
            return "position";
        case PhysicsJointControlMode::Velocity:
            return "velocity";
        case PhysicsJointControlMode::Effort:
            return "effort";
    }

    return "unknown";
}

std::string PhysicsSensorTypeName(PhysicsSensorType type) {
    switch (type) {
        case PhysicsSensorType::IMU:
            return "imu";
        case PhysicsSensorType::AngularMomentum:
            return "angular_momentum";
        case PhysicsSensorType::Contact:
            return "contact";
        case PhysicsSensorType::RayCast:
            return "raycast";
        case PhysicsSensorType::TerrainHeight:
            return "terrain_height";
        case PhysicsSensorType::HeightScanner:
            return "height_scanner";
        case PhysicsSensorType::Unknown:
            break;
    }

    return "unknown";
}

std::string RayReductionModeName(RayReductionMode reduction_mode) {
    switch (reduction_mode) {
        case RayReductionMode::None:
            return "none";
        case RayReductionMode::Min:
            return "min";
        case RayReductionMode::Max:
            return "max";
        case RayReductionMode::Mean:
            return "mean";
    }

    return "none";
}

std::string RayPatternModeName(RayPatternMode pattern_mode) {
    switch (pattern_mode) {
        case RayPatternMode::Custom:
            return "custom";
        case RayPatternMode::Grid:
            return "grid";
    }
    return "custom";
}

std::string RayAlignmentModeName(RayAlignmentMode ray_alignment) {
    switch (ray_alignment) {
        case RayAlignmentMode::World:
            return "world";
        case RayAlignmentMode::Base:
            return "base";
        case RayAlignmentMode::Yaw:
            return "yaw";
    }
    return "world";
}

py::dict JointSnapshotToPythonDict(const PhysicsJointSnapshot& joint) {
    py::dict result;
    result["name"] = joint.name;
    result["parent_link"] = joint.parent_link;
    result["child_link"] = joint.child_link;
    result["type"] = static_cast<JointType>(joint.joint_type);
    result["axis"] = Vector3ToPython(joint.axis);
    result["lower_limit"] = joint.lower_limit;
    result["upper_limit"] = joint.upper_limit;
    result["effort_limit"] = joint.effort_limit;
    result["velocity_limit"] = joint.velocity_limit;
    result["damping"] = joint.damping;
    result["armature"] = joint.armature;
    result["friction_loss"] = joint.friction_loss;
    result["limit_stiffness"] = joint.limit_stiffness;
    result["limit_damping"] = joint.limit_damping;
    result["limit_compliance"] = joint.limit_compliance;
    result["limit_damping_ratio"] = joint.limit_damping_ratio;
    result["limit_impedance"] = joint.limit_impedance;
    result["joint_position"] = joint.joint_position;
    if (joint.joint_reference_position != static_cast<RealType>(0.0)) {
        result["joint_reference_position"] = joint.joint_reference_position;
    }
    result["initial_position"] = joint.initial_position;
    if (joint.initial_velocity != static_cast<RealType>(0.0)) {
        result["initial_velocity"] = joint.initial_velocity;
    }
    result["drive_mode"] = joint.drive_mode;
    result["drive_stiffness"] = joint.drive_stiffness;
    result["drive_damping"] = joint.drive_damping;
    result["control_lower_limit"] = joint.control_lower_limit;
    result["control_upper_limit"] = joint.control_upper_limit;
    result["force_lower_limit"] = joint.force_lower_limit;
    result["force_upper_limit"] = joint.force_upper_limit;
    result["gear"] = joint.gear;
    result["affine_actuator_enabled"] = joint.affine_actuator_enabled;
    result["affine_actuator_control_gain"] = joint.affine_actuator_control_gain;
    result["affine_actuator_force_offset"] = joint.affine_actuator_force_offset;
    result["affine_actuator_position_gain"] = joint.affine_actuator_position_gain;
    result["affine_actuator_velocity_gain"] = joint.affine_actuator_velocity_gain;
    result["affine_actuator_inherit_range"] = joint.affine_actuator_inherit_range;
    result["global_transform"] = TransformToPythonDict(joint.global_transform);
    return result;
}

py::dict LinkSnapshotToPythonDict(const PhysicsLinkSnapshot& link) {
    py::dict result;
    result["name"] = link.name;
    result["role"] = link.role == PhysicsLinkRole::VirtualRoot ? "virtual_root" : "physical";
    result["mass"] = link.mass;
    result["center_of_mass"] = Vector3ToPython(link.center_of_mass);
    result["inertia_orientation"] = QuaternionWxyzToPython(link.inertia_orientation);
    result["inertia_diagonal"] = Vector3ToPython(link.inertia_diagonal);
    result["inertia_off_diagonal"] = Vector3ToPython(link.inertia_off_diagonal);
    if (link.initial_linear_velocity != Vector3::Zero()) {
        result["initial_linear_velocity"] = Vector3ToPython(link.initial_linear_velocity);
    }
    if (link.initial_angular_velocity != Vector3::Zero()) {
        result["initial_angular_velocity"] = Vector3ToPython(link.initial_angular_velocity);
    }
    result["global_transform"] = TransformToPythonDict(link.global_transform);
    result["collision_shape_count"] = link.collision_shapes.size();
    return result;
}

py::dict SensorSnapshotToPythonDict(const PhysicsSensorSnapshot& sensor) {
    py::dict result;
    result["name"] = sensor.name;
    result["sensor_name"] = sensor.name;
    result["link_name"] = sensor.link_name;
    result["type"] = PhysicsSensorTypeName(sensor.type);
    result["enabled"] = sensor.enabled;
    result["sensor_period"] = sensor.sensor_period;
    result["noise_stddev"] = sensor.noise_stddev;
    py::dict noise_model;
    noise_model["white_noise_stddev"] = sensor.noise_stddev;
    noise_model["bias_mean"] = sensor.noise_bias_mean;
    noise_model["bias_stddev"] = sensor.noise_bias_stddev;
    noise_model["random_walk_stddev"] = sensor.noise_random_walk_stddev;
    noise_model["quantization_step"] = sensor.noise_quantization_step;
    noise_model["clip_min"] = sensor.noise_clip_min;
    noise_model["clip_max"] = sensor.noise_clip_max;
    noise_model["seed_offset"] = sensor.noise_seed_offset;
    result["noise_model"] = std::move(noise_model);
    result["visualize_debug"] = sensor.visualize_debug;
    result["debug_marker_radius"] = sensor.debug_marker_radius;
    result["radius"] = sensor.radius;
    result["min_threshold"] = sensor.min_threshold;
    result["max_threshold"] = sensor.max_threshold;
    result["sample_offsets"] = Vector3ListToPython(sensor.sample_offsets);
    result["ray_direction"] = Vector3ToPython(sensor.ray_direction);
    result["ray_direction_world_space"] = sensor.ray_direction_world_space;
    result["max_distance"] = sensor.max_distance;
    result["reduction_mode"] = RayReductionModeName(sensor.reduction_mode);
    result["pattern_mode"] = RayPatternModeName(sensor.pattern_mode);
    result["grid_size"] = Vector2ToPython(sensor.grid_size);
    result["grid_resolution"] = sensor.grid_resolution;
    result["ray_alignment"] = RayAlignmentModeName(sensor.ray_alignment);
    result["channel_names"] = sensor.channel_names;
    result["global_transform"] = TransformToPythonDict(sensor.global_transform);
    result["local_transform"] = TransformToPythonDict(sensor.local_transform);
    return result;
}

py::dict JointStateToPythonDict(const PhysicsJointState& joint) {
    py::dict result;
    result["robot_name"] = joint.robot_name;
    result["name"] = joint.joint_name;
    result["joint_name"] = joint.joint_name;
    result["type"] = static_cast<JointType>(joint.joint_type);
    result["position"] = joint.position;
    result["velocity"] = joint.velocity;
    result["effort"] = joint.effort;
    result["control_mode"] = PhysicsJointControlModeName(joint.control_mode);
    result["target_position"] = joint.target_position;
    result["target_velocity"] = joint.target_velocity;
    result["target_effort"] = joint.target_effort;
    result["compensate_bias"] = joint.compensate_bias;
    if (joint.joint_gains_override.has_value()) {
        result["joint_gains_override"] = ReflectedToPythonDict(*joint.joint_gains_override);
    } else {
        result["joint_gains_override"] = py::none();
    }
    result["commanded_target"] = joint.commanded_target;
    result["applied_target"] = joint.applied_target;
    result["tracking_error"] = joint.tracking_error;
    result["applied_effort"] = joint.applied_effort;
    result["command_delayed"] = joint.command_delayed;
    result["command_deadband_applied"] = joint.command_deadband_applied;
    result["command_rate_limited"] = joint.command_rate_limited;
    result["effort_saturated"] = joint.effort_saturated;
    return result;
}

py::dict LinkStateToPythonDict(const PhysicsLinkState& link) {
    py::dict result;
    result["robot_name"] = link.robot_name;
    result["name"] = link.link_name;
    result["link_name"] = link.link_name;
    result["role"] = link.role == PhysicsLinkRole::VirtualRoot ? "virtual_root" : "physical";
    result["global_transform"] = TransformToPythonDict(link.global_transform);
    result["linear_velocity"] = Vector3ToPython(link.linear_velocity);
    result["angular_velocity"] = Vector3ToPython(link.angular_velocity);
    return result;
}

py::dict ContactStateToPythonDict(const PhysicsContactState& contact) {
    py::dict result;
    result["robot_name"] = contact.robot_name;
    result["link_name"] = contact.link_name;
    result["other_robot_name"] = contact.other_robot_name;
    result["other_link_name"] = contact.other_link_name;
    result["shape_name"] = contact.shape_name;
    result["shape_path"] = contact.shape_path;
    result["shape_stable_id"] = contact.shape_stable_id;
    result["other_shape_name"] = contact.other_shape_name;
    result["other_shape_path"] = contact.other_shape_path;
    result["other_shape_stable_id"] = contact.other_shape_stable_id;
    result["position"] = Vector3ToPython(contact.position);
    result["normal"] = Vector3ToPython(contact.normal);
    result["force"] = Vector3ToPython(contact.force);
    result["tangent_force"] = Vector3ToPython(contact.tangent_force);
    result["torque"] = Vector3ToPython(contact.torque);
    result["normal_force"] = contact.normal_force;
    result["normal_impulse"] = contact.normal_impulse;
    result["distance"] = contact.distance;
    return result;
}

py::dict SensorRaycastHitToPythonDict(const PhysicsSensorRaycastHit& hit) {
    py::dict result;
    result["hit"] = hit.hit;
    result["origin"] = Vector3ToPython(hit.origin);
    result["point"] = Vector3ToPython(hit.point);
    result["normal"] = Vector3ToPython(hit.normal);
    result["distance"] = hit.distance;
    result["terrain_name"] = hit.terrain_name;
    return result;
}

py::dict SensorStateToPythonDict(const PhysicsSensorState& sensor) {
    py::dict result;
    result["robot_name"] = sensor.robot_name;
    result["link_name"] = sensor.link_name;
    result["name"] = sensor.sensor_name;
    result["sensor_name"] = sensor.sensor_name;
    result["type"] = PhysicsSensorTypeName(sensor.type);
    result["enabled"] = sensor.enabled;
    result["visualize_debug"] = sensor.visualize_debug;
    result["debug_marker_radius"] = sensor.debug_marker_radius;
    result["global_transform"] = TransformToPythonDict(sensor.global_transform);
    result["values"] = sensor.values;
    result["noise_bias"] = sensor.noise_bias;
    result["noise_random_walk"] = sensor.noise_random_walk;
    py::list hits;
    for (const PhysicsSensorRaycastHit& hit : sensor.hits) {
        hits.append(SensorRaycastHitToPythonDict(hit));
    }
    result["hits"] = hits;
    result["channel_names"] = sensor.channel_names;
    result["timestamp"] = sensor.timestamp;
    result["sample_count"] = sensor.sample_count;
    return result;
}

py::dict RuntimeStateToPythonDict(const PhysicsSceneState& state,
                                  const PhysicsSceneSnapshot* snapshot,
                                  const py::object& array_owner) {
    const bool use_arrays = !array_owner.is_none();
    const auto vectors = [&](const std::vector<Vector3>& values) -> py::object {
        if (!use_arrays) {
            return Vector3ListToPython(values);
        }
        static const RealType empty = 0;
        py::array result(py::dtype::of<RealType>(),
                         {static_cast<py::ssize_t>(values.size()), py::ssize_t(3)},
                         {static_cast<py::ssize_t>(sizeof(Vector3)), static_cast<py::ssize_t>(sizeof(RealType))},
                         values.empty() ? &empty : values.front().data(), array_owner);
        result.attr("setflags")(py::arg("write") = false);
        return result;
    };
    py::dict result;
    py::list robots;
    for (const PhysicsRobotState& robot : state.robots) {
        py::dict robot_dict;
        robot_dict["name"] = robot.name;

        py::list links;
        for (const PhysicsLinkState& link : robot.links) {
            links.append(LinkStateToPythonDict(link));
        }
        robot_dict["links"] = links;

        py::list joints;
        for (const PhysicsJointState& joint : robot.joints) {
            joints.append(JointStateToPythonDict(joint));
        }
        robot_dict["joints"] = joints;
        if (use_arrays) {
            const auto joint_values = [&](RealType PhysicsJointState::*member) {
                static const RealType empty = 0;
                py::array values(py::dtype::of<RealType>(),
                                 {static_cast<py::ssize_t>(robot.joints.size())},
                                 {static_cast<py::ssize_t>(sizeof(PhysicsJointState))},
                                 robot.joints.empty() ? &empty : &(robot.joints.front().*member), array_owner);
                values.attr("setflags")(py::arg("write") = false);
                return values;
            };
            robot_dict["joint_position"] = joint_values(&PhysicsJointState::position);
            robot_dict["joint_velocity"] = joint_values(&PhysicsJointState::velocity);
            robot_dict["joint_effort"] = joint_values(&PhysicsJointState::effort);
        }

        py::list sensors;
        for (const PhysicsSensorState& sensor : robot.sensors) {
            sensors.append(SensorStateToPythonDict(sensor));
        }
        robot_dict["sensors"] = sensors;
        robots.append(robot_dict);
    }

    py::list contacts;
    for (const PhysicsContactState& contact : state.contacts) {
        contacts.append(ContactStateToPythonDict(contact));
    }

    py::list sensors;
    for (const PhysicsSensorState& sensor : state.loose_sensors) {
        sensors.append(SensorStateToPythonDict(sensor));
    }

    py::list dynamic_attachments;
    for (const DynamicAttachmentState& attachment : state.dynamic_attachments) {
        dynamic_attachments.append(DynamicAttachmentStateToPythonDict(attachment));
    }

    py::list attachment_pads;
    for (const AttachmentPadState& pad : state.attachment_pads) {
        attachment_pads.append(AttachmentPadStateToPythonDict(pad));
    }

    py::list deformables;
    for (const PhysicsDeformableState& deformable : state.deformables) {
        py::dict value;
        value["stable_id"] = deformable.stable_id;
        value["local_vertices"] = vectors(deformable.local_vertices);
        value["local_velocities"] = vectors(deformable.local_velocities);
        value["contact_forces_world"] =
                vectors(deformable.contact_forces_world);
        if (snapshot != nullptr) {
            const auto authored = std::find_if(
                    snapshot->deformables.begin(),
                    snapshot->deformables.end(),
                    [&deformable](const PhysicsDeformableSnapshot& candidate) {
                        return candidate.stable_id == deformable.stable_id;
                    });
            if (authored != snapshot->deformables.end()) {
                value["name"] = authored->name;
                value["scene_path"] = authored->scene_path;
                value["global_transform"] =
                        TransformToPythonDict(authored->global_transform);
                std::vector<Vector3> world_vertices;
                world_vertices.reserve(deformable.local_vertices.size());
                for (const Vector3& local_vertex : deformable.local_vertices) {
                    world_vertices.push_back(
                            authored->global_transform * local_vertex);
                }
                if (use_arrays) {
                    py::array_t<RealType> array({static_cast<py::ssize_t>(world_vertices.size()), py::ssize_t(3)});
                    auto output = array.mutable_unchecked<2>();
                    for (std::size_t i = 0; i < world_vertices.size(); ++i) {
                        for (int axis = 0; axis < 3; ++axis) {
                            output(i, axis) = world_vertices[i][axis];
                        }
                    }
                    array.attr("setflags")(py::arg("write") = false);
                    value["world_vertices"] = std::move(array);
                } else {
                    value["world_vertices"] = Vector3ListToPython(world_vertices);
                }
            }
        }
        deformables.append(std::move(value));
    }

    result["robots"] = robots;
    result["deformables"] = deformables;
    result["contacts"] = contacts;
    result["sensors"] = sensors;
    result["dynamic_attachments"] = dynamic_attachments;
    result["attachment_pads"] = attachment_pads;
    result["total_link_count"] = state.total_link_count;
    result["total_joint_count"] = state.total_joint_count;
    result["total_sensor_count"] = state.total_sensor_count;
    result["total_deformable_count"] = state.total_deformable_count;
    return result;
}

py::dict DynamicAttachmentHandleToPythonDict(DynamicAttachmentHandle handle) {
    py::dict out;
    out["slot"] = handle.slot;
    out["generation"] = handle.generation;
    out["valid"] = handle.IsValid();
    return out;
}

DynamicAttachmentHandle DynamicAttachmentHandleFromPython(const py::handle& value) {
    if (!py::isinstance<py::dict>(value)) {
        throw std::invalid_argument("dynamic attachment handle must be a dict with 'slot' and 'generation'");
    }
    const py::dict dict = py::reinterpret_borrow<py::dict>(value);
    if (!dict.contains("slot") || !dict.contains("generation")) {
        throw std::invalid_argument("dynamic attachment handle dict must contain 'slot' and 'generation'");
    }
    DynamicAttachmentHandle handle;
    handle.slot = dict["slot"].cast<std::uint32_t>();
    handle.generation = dict["generation"].cast<std::uint64_t>();
    return handle;
}

namespace {

Vector3d PythonToVector3d(const py::handle& object) {
    const py::sequence seq = py::reinterpret_borrow<py::sequence>(object);
    if (py::len(seq) != 3) {
        throw std::invalid_argument("expected 3-element sequence for f64 vector");
    }
    return Vector3d(seq[0].cast<double>(), seq[1].cast<double>(), seq[2].cast<double>());
}

Quaterniond PythonToQuaterniondWxyz(const py::handle& object) {
    const py::sequence seq = py::reinterpret_borrow<py::sequence>(object);
    if (py::len(seq) != 4) {
        throw std::invalid_argument("expected 4-element (w, x, y, z) sequence for f64 quaternion");
    }
    return Quaterniond(seq[0].cast<double>(),
                       seq[1].cast<double>(),
                       seq[2].cast<double>(),
                       seq[3].cast<double>());
}

py::list Vector3dToPythonList(const Vector3d& value) {
    py::list out;
    out.append(value.x());
    out.append(value.y());
    out.append(value.z());
    return out;
}

DynamicAttachmentBodyRef DynamicAttachmentBodyRefFromPython(const py::handle& value) {
    if (value.is_none()) {
        return DynamicAttachmentBodyRef::World();
    }
    if (py::isinstance<py::str>(value)) {
        const std::string text = value.cast<std::string>();
        if (text.empty() || text == "world") {
            return DynamicAttachmentBodyRef::World();
        }
        throw std::invalid_argument("body ref string must be 'world' or a dict with 'robot_name' and 'link_name'");
    }
    if (!py::isinstance<py::dict>(value)) {
        throw std::invalid_argument("body ref must be 'world', None, or a dict");
    }
    const py::dict dict = py::reinterpret_borrow<py::dict>(value);
    if (dict.contains("is_world") && dict["is_world"].cast<bool>()) {
        return DynamicAttachmentBodyRef::World();
    }
    DynamicAttachmentBodyRef ref;
    if (dict.contains("robot_name")) {
        ref.robot_name = dict["robot_name"].cast<std::string>();
    }
    if (dict.contains("link_name")) {
        ref.link_name = dict["link_name"].cast<std::string>();
    }
    return ref;
}

} // namespace

DynamicAttachmentCompliance DynamicAttachmentComplianceFromPython(const py::handle& value) {
    if (!py::isinstance<py::dict>(value)) {
        throw std::invalid_argument("dynamic attachment compliance must be a dict");
    }
    const py::dict dict = py::reinterpret_borrow<py::dict>(value);
    DynamicAttachmentCompliance compliance;
    if (dict.contains("solref")) {
        const py::sequence seq = py::reinterpret_borrow<py::sequence>(dict["solref"]);
        if (py::len(seq) != 2) {
            throw std::invalid_argument("solref must have 2 elements");
        }
        compliance.solref = {seq[0].cast<double>(), seq[1].cast<double>()};
    }
    if (dict.contains("solimp")) {
        const py::sequence seq = py::reinterpret_borrow<py::sequence>(dict["solimp"]);
        if (py::len(seq) != 5) {
            throw std::invalid_argument("solimp must have 5 elements");
        }
        for (int i = 0; i < 5; ++i) {
            compliance.solimp[static_cast<std::size_t>(i)] = seq[i].cast<double>();
        }
    }
    if (dict.contains("torquescale")) {
        compliance.torquescale = dict["torquescale"].cast<double>();
    }
    return compliance;
}

DynamicAttachmentSpec DynamicAttachmentSpecFromPython(const py::handle& value) {
    if (!py::isinstance<py::dict>(value)) {
        throw std::invalid_argument("dynamic attachment spec must be a dict");
    }
    const py::dict dict = py::reinterpret_borrow<py::dict>(value);
    DynamicAttachmentSpec spec;
    if (dict.contains("attachment_id")) {
        spec.attachment_id = dict["attachment_id"].cast<std::string>();
    }
    if (dict.contains("type")) {
        const std::string t = dict["type"].cast<std::string>();
        if (t == "weld" || t == "Weld") {
            spec.type = DynamicAttachmentType::Weld;
        } else if (t == "connect" || t == "Connect") {
            spec.type = DynamicAttachmentType::Connect;
        } else {
            throw std::invalid_argument("dynamic attachment type must be 'weld' or 'connect'");
        }
    }
    if (!dict.contains("body_a") || !dict.contains("body_b")) {
        throw std::invalid_argument("dynamic attachment spec must specify 'body_a' and 'body_b'");
    }
    spec.body_a = DynamicAttachmentBodyRefFromPython(dict["body_a"]);
    spec.body_b = DynamicAttachmentBodyRefFromPython(dict["body_b"]);
    if (dict.contains("capture_current_relative_pose")) {
        spec.capture_current_relative_pose = dict["capture_current_relative_pose"].cast<bool>();
    }
    if (dict.contains("anchor_a_local")) {
        spec.anchor_a_local = PythonToVector3d(dict["anchor_a_local"]);
    }
    if (dict.contains("anchor_b_local")) {
        spec.anchor_b_local = PythonToVector3d(dict["anchor_b_local"]);
    }
    if (dict.contains("rel_quat_a_to_b")) {
        spec.rel_quat_a_to_b = PythonToQuaterniondWxyz(dict["rel_quat_a_to_b"]);
    }
    if (dict.contains("compliance")) {
        spec.compliance = DynamicAttachmentComplianceFromPython(dict["compliance"]);
    }
    return spec;
}

py::dict DynamicAttachmentStateToPythonDict(const DynamicAttachmentState& attachment) {
    py::dict out;
    out["handle"] = DynamicAttachmentHandleToPythonDict(attachment.handle);
    out["attachment_id"] = attachment.attachment_id;
    out["type"] = attachment.type == DynamicAttachmentType::Weld ? "weld" : "connect";
    out["active"] = attachment.active;

    py::dict body_a;
    body_a["robot_name"] = attachment.body_a.robot_name;
    body_a["link_name"] = attachment.body_a.link_name;
    body_a["is_world"] = attachment.body_a.IsWorld();
    out["body_a"] = std::move(body_a);

    py::dict body_b;
    body_b["robot_name"] = attachment.body_b.robot_name;
    body_b["link_name"] = attachment.body_b.link_name;
    body_b["is_world"] = attachment.body_b.IsWorld();
    out["body_b"] = std::move(body_b);

    out["attached_at_time_s"] = attachment.attached_at_time_s;
    out["measured_time_s"] = attachment.measured_time_s;
    switch (attachment.wrench_validity) {
        case AttachmentWrenchValidity::Unattached:
            out["wrench_validity"] = "unattached";
            break;
        case AttachmentWrenchValidity::PendingFirstStep:
            out["wrench_validity"] = "pending_first_step";
            break;
        case AttachmentWrenchValidity::Valid:
            out["wrench_validity"] = "valid";
            break;
        case AttachmentWrenchValidity::Invalid:
            out["wrench_validity"] = "invalid";
            break;
    }
    out["invalid_reason"] = AttachmentWrenchInvalidReasonToString(attachment.invalid_reason);
    out["anchor_a_world"] = Vector3dToPythonList(attachment.anchor_a_world);
    out["anchor_b_world"] = Vector3dToPythonList(attachment.anchor_b_world);
    out["force_world"] = Vector3dToPythonList(attachment.force_world);
    out["torque_world"] = Vector3dToPythonList(attachment.torque_world);

    py::dict compliance;
    py::list solref;
    solref.append(attachment.compliance.solref[0]);
    solref.append(attachment.compliance.solref[1]);
    compliance["solref"] = std::move(solref);
    py::list solimp;
    for (double v : attachment.compliance.solimp) {
        solimp.append(v);
    }
    compliance["solimp"] = std::move(solimp);
    compliance["torquescale"] = attachment.compliance.torquescale;
    out["compliance"] = std::move(compliance);
    return out;
}

AttachmentPadContactOptions AttachmentPadContactOptionsFromPython(const py::handle& value) {
    AttachmentPadContactOptions options;
    if (value.is_none()) {
        return options;
    }
    if (!py::isinstance<py::dict>(value)) {
        throw std::invalid_argument("attachment pad contact options must be None or a dict");
    }
    const py::dict dict = py::reinterpret_borrow<py::dict>(value);
    if (dict.contains("target_filter") && !dict["target_filter"].is_none()) {
        options.target_filter = DynamicAttachmentBodyRefFromPython(dict["target_filter"]);
    }
    if (dict.contains("allow_static_targets")) {
        options.allow_static_targets = dict["allow_static_targets"].cast<bool>();
    }
    if (dict.contains("allow_self_robot_attachment")) {
        options.allow_self_robot_attachment = dict["allow_self_robot_attachment"].cast<bool>();
    }
    if (dict.contains("attachment_id")) {
        options.attachment_id = dict["attachment_id"].cast<std::string>();
    }
    return options;
}

py::dict AttachmentPadEngagementResultToPythonDict(const AttachmentPadEngagementResult& result) {
    auto body_ref_to_dict = [](const DynamicAttachmentBodyRef& ref) {
        py::dict body;
        body["robot_name"] = ref.robot_name;
        body["link_name"] = ref.link_name;
        body["is_world"] = ref.IsWorld();
        return body;
    };

    py::dict out;
    out["robot_name"] = result.pad.robot_name;
    out["pad_name"] = result.pad.pad_name;
    out["mechanism"] = result.mechanism == AttachmentPadMechanism::Magnetic ? "magnetic" : "vacuum";
    out["constraint_type"] =
            result.constraint_type == DynamicAttachmentType::Connect ? "connect" : "weld";
    out["enabled"] = result.enabled;
    out["already_attached"] = result.already_attached;
    out["eligible"] = result.eligible;
    out["reject_reason"] = AttachmentPadRejectReasonToString(result.reject_reason);
    out["pad_origin_world"] = Vector3dToPythonList(result.pad_origin_world);
    out["pad_normal_world"] = Vector3dToPythonList(result.pad_normal_world);
    out["min_engaged_points"] = result.min_engaged_points;
    out["total_engaged_points"] = result.total_engaged_points;
    out["candidate_engaged_points"] = result.candidate_engaged_points;
    out["distinct_eligible_bodies"] = result.distinct_eligible_bodies;
    out["mean_candidate_distance_m"] = result.mean_candidate_distance_m;
    out["max_candidate_alignment_angle_deg"] = result.max_candidate_alignment_angle_deg;
    out["has_candidate"] = result.has_candidate;
    if (result.has_candidate) {
        out["candidate_body"] = body_ref_to_dict(result.candidate_body);
    } else {
        out["candidate_body"] = py::none();
    }
    out["active_handle"] = DynamicAttachmentHandleToPythonDict(result.active_handle);
    out["message"] = result.message;

    py::list samples;
    for (const AttachmentPadContactSample& sample : result.samples) {
        py::dict s;
        s["point_index"] = sample.point_index;
        s["sample_origin_world"] = Vector3dToPythonList(sample.sample_origin_world);
        s["hit"] = sample.hit;
        s["engaged"] = sample.engaged;
        s["reject_reason"] = AttachmentPadPointRejectReasonToString(sample.reject_reason);
        s["signed_distance_m"] = sample.signed_distance_m;
        s["alignment_angle_deg"] = sample.alignment_angle_deg;
        s["hit_point_world"] = Vector3dToPythonList(sample.hit_point_world);
        s["hit_normal_world"] = Vector3dToPythonList(sample.hit_normal_world);
        s["hit_body"] = body_ref_to_dict(sample.hit_body);
        s["hit_shape_name"] = sample.hit_shape_name;
        samples.append(std::move(s));
    }
    out["samples"] = std::move(samples);
    return out;
}

py::dict AttachmentPadWrenchToPythonDict(const AttachmentPadWrench& wrench) {
    py::dict out;
    switch (wrench.wrench_validity) {
        case AttachmentWrenchValidity::Unattached:
            out["wrench_validity"] = "unattached";
            break;
        case AttachmentWrenchValidity::PendingFirstStep:
            out["wrench_validity"] = "pending_first_step";
            break;
        case AttachmentWrenchValidity::Valid:
            out["wrench_validity"] = "valid";
            break;
        case AttachmentWrenchValidity::Invalid:
            out["wrench_validity"] = "invalid";
            break;
    }
    out["invalid_reason"] = AttachmentWrenchInvalidReasonToString(wrench.invalid_reason);
    out["constraint_type"] =
            wrench.constraint_type == DynamicAttachmentType::Connect ? "connect" : "weld";
    out["measured_time_s"] = wrench.measured_time_s;
    out["linear_forces_observable"] = wrench.linear_forces_observable;
    out["rotational_moments_observable"] = wrench.rotational_moments_observable;
    out["pad_origin_world"] = Vector3dToPythonList(wrench.pad_origin_world);
    out["pad_normal_world"] = Vector3dToPythonList(wrench.pad_normal_world);
    out["anchor_a_world"] = Vector3dToPythonList(wrench.anchor_a_world);
    out["reference_point_world"] = Vector3dToPythonList(wrench.reference_point_world);
    out["moment_arm_world"] = Vector3dToPythonList(wrench.moment_arm_world);
    out["force_world"] = Vector3dToPythonList(wrench.force_world);
    out["force_pad"] = Vector3dToPythonList(wrench.force_pad);
    out["lever_arm_torque_world"] = Vector3dToPythonList(wrench.lever_arm_torque_world);
    out["direct_constraint_torque_world"] =
            Vector3dToPythonList(wrench.direct_constraint_torque_world);
    out["total_torque_at_ref_world"] = Vector3dToPythonList(wrench.total_torque_at_ref_world);
    out["torque_pad"] = Vector3dToPythonList(wrench.torque_pad);
    out["normal_force_signed_n"] = wrench.normal_force_signed_n;
    out["normal_tension_n"] = wrench.normal_tension_n;
    out["tangential_shear_n"] = wrench.tangential_shear_n;
    out["total_force_n"] = wrench.total_force_n;
    out["twist_moment_signed_nm"] = wrench.twist_moment_signed_nm;
    out["twist_moment_nm"] = wrench.twist_moment_nm;
    out["peel_moment_nm"] = wrench.peel_moment_nm;
    out["total_torque_nm"] = wrench.total_torque_nm;
    out["direct_contact_observable"] = wrench.direct_contact_observable;
    out["direct_contact_count"] = wrench.direct_contact_count;
    out["direct_contact_force_world"] = Vector3dToPythonList(wrench.direct_contact_force_world);
    out["direct_contact_force_pad"] = Vector3dToPythonList(wrench.direct_contact_force_pad);
    out["direct_contact_torque_at_ref_world"] =
            Vector3dToPythonList(wrench.direct_contact_torque_at_ref_world);
    out["direct_contact_torque_pad"] = Vector3dToPythonList(wrench.direct_contact_torque_pad);
    out["combined_force_observable"] = wrench.combined_force_observable;
    out["combined_torque_observable"] = wrench.combined_torque_observable;
    out["combined_force_world"] = Vector3dToPythonList(wrench.combined_force_world);
    out["combined_force_pad"] = Vector3dToPythonList(wrench.combined_force_pad);
    out["combined_torque_at_ref_world"] =
            Vector3dToPythonList(wrench.combined_torque_at_ref_world);
    out["combined_torque_pad"] = Vector3dToPythonList(wrench.combined_torque_pad);
    return out;
}

py::dict AttachmentPadOverloadStateToPythonDict(const AttachmentPadOverloadState& overload) {
    py::dict out;
    out["status"] = AttachmentPadLoadStatusToString(overload.status);
    out["overload_elapsed_s"] = overload.overload_elapsed_s;
    out["overload_break_time_s"] = overload.overload_break_time_s;
    out["normal_tension_exceeded"] = overload.normal_tension_exceeded;
    out["tangential_shear_exceeded"] = overload.tangential_shear_exceeded;
    out["total_force_exceeded"] = overload.total_force_exceeded;
    out["peel_moment_exceeded"] = overload.peel_moment_exceeded;
    out["twist_moment_exceeded"] = overload.twist_moment_exceeded;
    out["total_torque_exceeded"] = overload.total_torque_exceeded;
    out["overload_break_count"] = overload.overload_break_count;
    out["last_overload_break_time_s"] = overload.last_overload_break_time_s;
    out["observation_fault_active"] = overload.observation_fault_active;
    out["observation_fault_reason"] =
            AttachmentWrenchInvalidReasonToString(overload.observation_fault_reason);
    return out;
}

py::dict AttachmentPadStateToPythonDict(const AttachmentPadState& state) {
    py::dict out;
    out["robot_name"] = state.pad.robot_name;
    out["pad_name"] = state.pad.pad_name;
    out["host_link_name"] = state.host_link_name;
    out["mechanism"] = state.mechanism == AttachmentPadMechanism::Magnetic ? "magnetic" : "vacuum";
    out["constraint_type"] =
            state.constraint_type == DynamicAttachmentType::Connect ? "connect" : "weld";
    out["enabled"] = state.enabled;
    out["attached"] = state.attached;
    out["active_handle"] = DynamicAttachmentHandleToPythonDict(state.active_handle);
    py::dict attached_body;
    attached_body["robot_name"] = state.attached_body.robot_name;
    attached_body["link_name"] = state.attached_body.link_name;
    attached_body["is_world"] = state.attached_body.IsWorld();
    out["attached_body"] = state.attached ? py::object(std::move(attached_body)) : py::none();
    out["attached_at_time_s"] = state.attached_at_time_s;
    out["wrench"] = AttachmentPadWrenchToPythonDict(state.wrench);
    out["overload"] = AttachmentPadOverloadStateToPythonDict(state.overload);
    return out;
}

const PhysicsRobotSnapshot* FindRobotSnapshot(const PhysicsSceneSnapshot& snapshot,
                                              const std::string& robot_name) {
    for (const PhysicsRobotSnapshot& robot : snapshot.robots) {
        if (robot.name == robot_name) {
            return &robot;
        }
    }
    return nullptr;
}

const PhysicsRobotState* FindRobotState(const PhysicsSceneState& state,
                                        const std::string& robot_name) {
    for (const PhysicsRobotState& robot : state.robots) {
        if (robot.name == robot_name) {
            return &robot;
        }
    }
    return nullptr;
}

const PhysicsLinkState* FindLinkState(const PhysicsRobotState& robot,
                                      const std::string& link_name) {
    for (const PhysicsLinkState& link : robot.links) {
        if (link.link_name == link_name) {
            return &link;
        }
    }
    return nullptr;
}

const PhysicsJointState* FindJointState(const PhysicsRobotState& robot,
                                        const std::string& joint_name) {
    for (const PhysicsJointState& joint : robot.joints) {
        if (joint.joint_name == joint_name) {
            return &joint;
        }
    }
    return nullptr;
}

const PhysicsJointSnapshot* FindJointSnapshot(const PhysicsRobotSnapshot& robot,
                                              const std::string& joint_name) {
    for (const PhysicsJointSnapshot& joint : robot.joints) {
        if (joint.name == joint_name) {
            return &joint;
        }
    }
    return nullptr;
}

const PhysicsSensorState* FindSensorState(const PhysicsRobotState& robot,
                                          const std::string& sensor_name) {
    for (const PhysicsSensorState& sensor : robot.sensors) {
        if (sensor.sensor_name == sensor_name) {
            return &sensor;
        }
    }
    return nullptr;
}

const PhysicsSensorSnapshot* FindSensorSnapshot(const PhysicsRobotSnapshot& robot,
                                                const std::string& sensor_name) {
    for (const PhysicsSensorSnapshot& sensor : robot.sensors) {
        if (sensor.name == sensor_name) {
            return &sensor;
        }
    }
    return nullptr;
}

SimulationServer* SimulationServerForNodeHandle(const PyNodeHandle& handle) {
    EngineContext* context = ResolveHandleContext(handle.state ? handle.state->context : nullptr);
    if (context == nullptr) {
        throw std::runtime_error("Gobot robot node is not associated with an app context");
    }

    SimulationServer* simulation = context->GetSimulationServer();
    if (simulation == nullptr) {
        throw std::runtime_error("Gobot robot node app context has no SimulationServer");
    }

    return simulation;
}

SimulationServer* SimulationServerForRobotHandle(const PyRobot3DHandle& handle) {
    return SimulationServerForNodeHandle(handle);
}

SimulationScene* RuntimeSceneForRobotHandle(const PyRobot3DHandle& handle) {
    Robot3D* robot = handle.ResolveAs<Robot3D>();
    SimulationServer* simulation = SimulationServerForRobotHandle(handle);
    SimulationScene* runtime_scene = simulation->GetRuntimeScene();
    if (runtime_scene == nullptr || !runtime_scene->IsValid()) {
        throw std::runtime_error("simulation runtime scene has not been built");
    }

    const Node* runtime_root = runtime_scene->GetSceneRoot();
    if (runtime_root == nullptr) {
        throw std::runtime_error("simulation runtime scene has no scene root");
    }
    if (robot != runtime_root && !runtime_root->IsAncestorOf(robot)) {
        throw std::runtime_error("Gobot robot node '" + robot->GetName() +
                                 "' is not part of the active runtime scene");
    }

    return runtime_scene;
}

Node* RuntimeRigidSystemForNodeHandle(const PyNodeHandle& handle) {
    Node* node = handle.Resolve();
    for (Node* current = node; current != nullptr; current = current->GetParent()) {
        if (Object::PointerCastTo<RigidBody3D>(current) != nullptr) {
            return current;
        }
        if (auto* robot = Object::PointerCastTo<Robot3D>(current)) {
            return robot;
        }
    }
    throw std::runtime_error(
            "Gobot runtime node '" + node->GetName() +
            "' is not under a Robot3D or RigidBody3D node");
}

SimulationScene* RuntimeSceneForNodeHandle(const PyNodeHandle& handle) {
    Node* node = handle.Resolve();
    SimulationServer* simulation = SimulationServerForNodeHandle(handle);
    SimulationScene* runtime_scene = simulation->GetRuntimeScene();
    if (runtime_scene == nullptr || !runtime_scene->IsValid()) {
        throw std::runtime_error("simulation runtime scene has not been built");
    }
    const Node* runtime_root = runtime_scene->GetSceneRoot();
    if (runtime_root == nullptr) {
        throw std::runtime_error("simulation runtime scene has no scene root");
    }
    if (node != runtime_root && !runtime_root->IsAncestorOf(node)) {
        throw std::runtime_error(
                "Gobot node '" + node->GetName() +
                "' is not part of the active runtime scene");
    }
    return runtime_scene;
}

Ref<PhysicsWorld> RuntimeWorldForNodeHandle(const PyNodeHandle& handle) {
    SimulationServer* simulation = SimulationServerForNodeHandle(handle);
    RuntimeSceneForNodeHandle(handle);
    Ref<PhysicsWorld> world = simulation->GetWorld();
    if (!world.IsValid()) {
        throw std::runtime_error("simulation world has not been built from a scene");
    }
    return world;
}

Ref<PhysicsWorld> RuntimeWorldForRobotHandle(const PyRobot3DHandle& handle) {
    SimulationServer* simulation = SimulationServerForRobotHandle(handle);
    Ref<PhysicsWorld> world = simulation->GetWorld();
    if (!world.IsValid()) {
        throw std::runtime_error("simulation world has not been built from a scene");
    }
    return world;
}

py::dict RobotSnapshotToPythonDict(const PhysicsRobotSnapshot& robot) {
    py::dict result;
    result["name"] = robot.name;

    py::list links;
    py::list link_names;
    for (const PhysicsLinkSnapshot& link : robot.links) {
        links.append(LinkSnapshotToPythonDict(link));
        link_names.append(link.name);
    }
    result["links"] = links;
    result["link_names"] = link_names;

    py::list joints;
    py::list joint_names;
    py::list controllable_joint_names;
    for (const PhysicsJointSnapshot& joint : robot.joints) {
        joints.append(JointSnapshotToPythonDict(joint));
        joint_names.append(joint.name);

        const auto joint_type = static_cast<JointType>(joint.joint_type);
        if (joint_type == JointType::Revolute ||
            joint_type == JointType::Continuous ||
            joint_type == JointType::Prismatic) {
            controllable_joint_names.append(joint.name);
        }
    }
    result["joints"] = joints;
    result["joint_names"] = joint_names;
    result["controllable_joint_names"] = controllable_joint_names;

    py::list sensors;
    py::list sensor_names;
    for (const PhysicsSensorSnapshot& sensor : robot.sensors) {
        sensors.append(SensorSnapshotToPythonDict(sensor));
        sensor_names.append(sensor.name);
    }
    result["sensors"] = sensors;
    result["sensor_names"] = sensor_names;
    return result;
}

py::dict RobotStateToPythonDict(const PhysicsRobotState& robot,
                                const PhysicsSceneState* scene_state) {
    py::dict result;
    result["name"] = robot.name;

    py::list links;
    for (const PhysicsLinkState& link : robot.links) {
        links.append(LinkStateToPythonDict(link));
    }
    result["links"] = links;

    py::list joints;
    for (const PhysicsJointState& joint : robot.joints) {
        joints.append(JointStateToPythonDict(joint));
    }
    result["joints"] = joints;

    py::list sensors;
    for (const PhysicsSensorState& sensor : robot.sensors) {
        sensors.append(SensorStateToPythonDict(sensor));
    }
    result["sensors"] = sensors;

    py::list contacts;
    if (scene_state != nullptr) {
        for (const PhysicsContactState& contact : scene_state->contacts) {
            if (contact.robot_name == robot.name || contact.other_robot_name == robot.name) {
                contacts.append(ContactStateToPythonDict(contact));
            }
        }
    }
    result["contacts"] = contacts;
    return result;
}

const PhysicsRobotSnapshot& RequiredRobotSnapshotForHandle(const PyRobot3DHandle& handle) {
    Robot3D* robot = handle.ResolveAs<Robot3D>();
    const PhysicsSceneSnapshot& snapshot = RuntimeWorldForRobotHandle(handle)->GetSceneSnapshot();
    const PhysicsRobotSnapshot* robot_snapshot = FindRobotSnapshot(snapshot, robot->GetName());
    if (robot_snapshot == nullptr) {
        throw std::runtime_error("Gobot runtime snapshot has no robot '" + robot->GetName() + "'");
    }
    return *robot_snapshot;
}

const PhysicsRobotState& RequiredRobotStateForHandle(const PyRobot3DHandle& handle) {
    Robot3D* robot = handle.ResolveAs<Robot3D>();
    const PhysicsSceneState& state = RuntimeWorldForRobotHandle(handle)->GetSceneState();
    const PhysicsRobotState* robot_state = FindRobotState(state, robot->GetName());
    if (robot_state == nullptr) {
        throw std::runtime_error("Gobot runtime state has no robot '" + robot->GetName() + "'");
    }
    return *robot_state;
}

const PhysicsRobotState& RequiredRobotStateForNodeHandle(const PyNodeHandle& handle) {
    Node* rigid_system = RuntimeRigidSystemForNodeHandle(handle);
    RuntimeSceneForNodeHandle(handle);
    Ref<PhysicsWorld> world = SimulationServerForNodeHandle(handle)->GetWorld();
    if (!world.IsValid()) {
        throw std::runtime_error("simulation world has not been built from a scene");
    }
    const PhysicsRobotState* state =
            FindRobotState(world->GetSceneState(), rigid_system->GetName());
    if (state == nullptr) {
        throw std::runtime_error(
                "Gobot runtime state has no rigid system '" +
                rigid_system->GetName() + "'");
    }
    return *state;
}

const PhysicsSceneState& RequiredSceneStateForHandle(const PyRobot3DHandle& handle) {
    return RuntimeWorldForRobotHandle(handle)->GetSceneState();
}

py::dict BatchRobotStateToPythonDict(SimulationServer& simulation,
                                     const std::string& robot_name,
                                     const std::string& base_link,
                                     const std::vector<std::string>& joint_names,
                                     const std::vector<std::string>& link_names,
                                     const std::vector<std::string>& sensor_names) {
    Ref<PhysicsWorld> world = simulation.GetWorld();
    if (!world.IsValid()) {
        throw std::runtime_error("simulation world has not been built from a scene");
    }

    const std::size_t environment_count = simulation.GetEnvironmentCount();
    if (environment_count == 0) {
        throw std::runtime_error("simulation environment batch has not been configured");
    }

    const PhysicsSceneSnapshot& snapshot = world->GetSceneSnapshot();
    const PhysicsRobotSnapshot* robot_snapshot = FindRobotSnapshot(snapshot, robot_name);
    if (robot_snapshot == nullptr) {
        throw std::runtime_error("Gobot runtime snapshot has no robot '" + robot_name + "'");
    }

    std::vector<std::string> resolved_link_names = link_names;
    if (resolved_link_names.empty()) {
        resolved_link_names.reserve(robot_snapshot->links.size());
        for (const PhysicsLinkSnapshot& link : robot_snapshot->links) {
            resolved_link_names.push_back(link.name);
        }
    }

    std::unordered_map<std::string, std::int32_t> link_index_by_name;
    for (std::size_t index = 0; index < resolved_link_names.size(); ++index) {
        link_index_by_name[resolved_link_names[index]] = static_cast<std::int32_t>(index);
    }

    const std::size_t joint_count = joint_names.size();
    const std::size_t link_count = resolved_link_names.size();
    const std::size_t sensor_count = sensor_names.size();

    std::vector<RealType> base_position(environment_count * 3, 0.0);
    std::vector<RealType> base_quaternion(environment_count * 4, 0.0);
    std::vector<RealType> base_linear_velocity(environment_count * 3, 0.0);
    std::vector<RealType> base_angular_velocity(environment_count * 3, 0.0);
    std::vector<RealType> joint_position(environment_count * joint_count, 0.0);
    std::vector<RealType> joint_velocity(environment_count * joint_count, 0.0);
    std::vector<RealType> joint_effort(environment_count * joint_count, 0.0);
    std::vector<RealType> joint_target_position(environment_count * joint_count, 0.0);
    std::vector<RealType> joint_target_velocity(environment_count * joint_count, 0.0);
    std::vector<RealType> joint_target_effort(environment_count * joint_count, 0.0);
    std::vector<RealType> joint_lower_limit(joint_count, 0.0);
    std::vector<RealType> joint_upper_limit(joint_count, 0.0);
    std::vector<RealType> link_position(environment_count * link_count * 3, 0.0);
    std::vector<RealType> link_quaternion(environment_count * link_count * 4, 0.0);
    std::vector<RealType> link_linear_velocity(environment_count * link_count * 3, 0.0);
    std::vector<RealType> link_angular_velocity(environment_count * link_count * 3, 0.0);

    std::vector<std::int32_t> sensor_value_count(sensor_count, 0);
    std::vector<std::int32_t> sensor_hit_count(sensor_count, 0);
    std::size_t max_sensor_values = 0;
    std::size_t max_sensor_hits = 0;
    for (std::size_t sensor_index = 0; sensor_index < sensor_count; ++sensor_index) {
        const PhysicsSensorSnapshot* sensor_snapshot = FindSensorSnapshot(*robot_snapshot, sensor_names[sensor_index]);
        if (sensor_snapshot == nullptr) {
            throw std::runtime_error("Gobot runtime snapshot robot '" + robot_name +
                                     "' has no sensor '" + sensor_names[sensor_index] + "'");
        }
        sensor_value_count[sensor_index] = static_cast<std::int32_t>(sensor_snapshot->channel_names.size());
        sensor_hit_count[sensor_index] = static_cast<std::int32_t>(sensor_snapshot->sample_offsets.size());
        max_sensor_values = std::max(max_sensor_values, sensor_snapshot->channel_names.size());
        max_sensor_hits = std::max(max_sensor_hits, sensor_snapshot->sample_offsets.size());
    }

    for (std::size_t joint_index = 0; joint_index < joint_count; ++joint_index) {
        const PhysicsJointSnapshot* joint_snapshot = FindJointSnapshot(*robot_snapshot, joint_names[joint_index]);
        if (joint_snapshot == nullptr) {
            throw std::runtime_error("Gobot runtime snapshot robot '" + robot_name +
                                     "' has no joint '" + joint_names[joint_index] + "'");
        }
        joint_lower_limit[joint_index] = joint_snapshot->lower_limit;
        joint_upper_limit[joint_index] = joint_snapshot->upper_limit;
    }

    std::vector<RealType> sensor_position(environment_count * sensor_count * 3, 0.0);
    std::vector<RealType> sensor_quaternion(environment_count * sensor_count * 4, 0.0);
    std::vector<RealType> sensor_values(environment_count * sensor_count * max_sensor_values, 0.0);
    std::vector<std::uint8_t> sensor_hit(environment_count * sensor_count * max_sensor_hits, 0);
    std::vector<RealType> sensor_hit_origin(environment_count * sensor_count * max_sensor_hits * 3, 0.0);
    std::vector<RealType> sensor_hit_point(environment_count * sensor_count * max_sensor_hits * 3, 0.0);
    std::vector<RealType> sensor_hit_normal(environment_count * sensor_count * max_sensor_hits * 3, 0.0);
    std::vector<RealType> sensor_hit_distance(environment_count * sensor_count * max_sensor_hits, 0.0);

    std::vector<std::size_t> robot_contact_counts(environment_count, 0);
    std::size_t max_contact_count = 0;
    for (std::size_t environment_index = 0; environment_index < environment_count; ++environment_index) {
        const PhysicsSceneState* state = simulation.GetEnvironmentState(environment_index);
        if (state == nullptr) {
            throw std::runtime_error(fmt::format("simulation environment state {} is not available", environment_index));
        }
        for (const PhysicsContactState& contact : state->contacts) {
            if (contact.robot_name == robot_name || contact.other_robot_name == robot_name) {
                ++robot_contact_counts[environment_index];
            }
        }
        max_contact_count = std::max(max_contact_count, robot_contact_counts[environment_index]);
    }

    std::vector<std::int32_t> contact_count(environment_count, 0);
    std::vector<std::int32_t> contact_link_index(environment_count * max_contact_count * 2, -1);
    std::vector<RealType> contact_position(environment_count * max_contact_count * 3, 0.0);
    std::vector<RealType> contact_normal(environment_count * max_contact_count * 3, 0.0);
    std::vector<RealType> contact_force(environment_count * max_contact_count * 3, 0.0);
    std::vector<RealType> contact_tangent_force(environment_count * max_contact_count * 3, 0.0);
    std::vector<RealType> contact_torque(environment_count * max_contact_count * 3, 0.0);
    std::vector<RealType> contact_normal_force(environment_count * max_contact_count, 0.0);
    std::vector<RealType> contact_normal_impulse(environment_count * max_contact_count, 0.0);
    std::vector<RealType> contact_distance(environment_count * max_contact_count, 0.0);

    for (std::size_t environment_index = 0; environment_index < environment_count; ++environment_index) {
        const PhysicsSceneState* state = simulation.GetEnvironmentState(environment_index);
        const PhysicsRobotState* robot_state = state != nullptr ? FindRobotState(*state, robot_name) : nullptr;
        if (robot_state == nullptr) {
            throw std::runtime_error("Gobot runtime state has no robot '" + robot_name + "'");
        }

        const PhysicsLinkState* base_state = FindLinkState(*robot_state, base_link);
        if (base_state == nullptr) {
            throw std::runtime_error("Gobot runtime state robot '" + robot_name +
                                     "' has no base link '" + base_link + "'");
        }
        const std::size_t base3 = environment_index * 3;
        const std::size_t base4 = environment_index * 4;
        FillVector3(base_position, base3, base_state->global_transform.translation());
        FillQuaternionWxyz(base_quaternion, base4, Quaternion(base_state->global_transform.linear()));
        FillVector3(base_linear_velocity, base3, base_state->linear_velocity);
        FillVector3(base_angular_velocity, base3, base_state->angular_velocity);

        for (std::size_t joint_index = 0; joint_index < joint_count; ++joint_index) {
            const PhysicsJointState* joint_state = FindJointState(*robot_state, joint_names[joint_index]);
            if (joint_state == nullptr) {
                throw std::runtime_error("Gobot runtime state robot '" + robot_name +
                                         "' has no joint '" + joint_names[joint_index] + "'");
            }
            const std::size_t offset = environment_index * joint_count + joint_index;
            joint_position[offset] = joint_state->position;
            joint_velocity[offset] = joint_state->velocity;
            joint_effort[offset] = joint_state->effort;
            joint_target_position[offset] = joint_state->target_position;
            joint_target_velocity[offset] = joint_state->target_velocity;
            joint_target_effort[offset] = joint_state->target_effort;
        }

        for (std::size_t link_index = 0; link_index < link_count; ++link_index) {
            const PhysicsLinkState* link_state = FindLinkState(*robot_state, resolved_link_names[link_index]);
            if (link_state == nullptr) {
                throw std::runtime_error("Gobot runtime state robot '" + robot_name +
                                         "' has no link '" + resolved_link_names[link_index] + "'");
            }
            const std::size_t offset3 = (environment_index * link_count + link_index) * 3;
            const std::size_t offset4 = (environment_index * link_count + link_index) * 4;
            FillVector3(link_position, offset3, link_state->global_transform.translation());
            FillQuaternionWxyz(link_quaternion, offset4, Quaternion(link_state->global_transform.linear()));
            FillVector3(link_linear_velocity, offset3, link_state->linear_velocity);
            FillVector3(link_angular_velocity, offset3, link_state->angular_velocity);
        }

        for (std::size_t sensor_index = 0; sensor_index < sensor_count; ++sensor_index) {
            const PhysicsSensorState* sensor_state = FindSensorState(*robot_state, sensor_names[sensor_index]);
            if (sensor_state == nullptr) {
                throw std::runtime_error("Gobot runtime state robot '" + robot_name +
                                         "' has no sensor '" + sensor_names[sensor_index] + "'");
            }
            const std::size_t offset3 = (environment_index * sensor_count + sensor_index) * 3;
            const std::size_t offset4 = (environment_index * sensor_count + sensor_index) * 4;
            FillVector3(sensor_position, offset3, sensor_state->global_transform.translation());
            FillQuaternionWxyz(sensor_quaternion, offset4, Quaternion(sensor_state->global_transform.linear()));
            for (std::size_t value_index = 0; value_index < sensor_state->values.size() &&
                                              value_index < max_sensor_values; ++value_index) {
                sensor_values[(environment_index * sensor_count + sensor_index) * max_sensor_values + value_index] =
                        sensor_state->values[value_index];
            }
            for (std::size_t hit_index = 0; hit_index < sensor_state->hits.size() &&
                                            hit_index < max_sensor_hits; ++hit_index) {
                const PhysicsSensorRaycastHit& hit = sensor_state->hits[hit_index];
                const std::size_t hit_base = (environment_index * sensor_count + sensor_index) * max_sensor_hits +
                                             hit_index;
                sensor_hit[hit_base] = hit.hit ? 1 : 0;
                sensor_hit_distance[hit_base] = hit.distance;
                FillVector3(sensor_hit_origin, hit_base * 3, hit.origin);
                FillVector3(sensor_hit_point, hit_base * 3, hit.point);
                FillVector3(sensor_hit_normal, hit_base * 3, hit.normal);
            }
        }

        std::size_t contact_index = 0;
        for (const PhysicsContactState& contact : state->contacts) {
            if (contact.robot_name != robot_name && contact.other_robot_name != robot_name) {
                continue;
            }
            if (contact_index >= max_contact_count) {
                break;
            }
            const std::size_t contact_base = environment_index * max_contact_count + contact_index;
            if (contact.robot_name == robot_name) {
                const auto iter = link_index_by_name.find(contact.link_name);
                if (iter != link_index_by_name.end()) {
                    contact_link_index[contact_base * 2 + 0] = iter->second;
                }
            }
            if (contact.other_robot_name == robot_name) {
                const auto iter = link_index_by_name.find(contact.other_link_name);
                if (iter != link_index_by_name.end()) {
                    contact_link_index[contact_base * 2 + 1] = iter->second;
                }
            }
            FillVector3(contact_position, contact_base * 3, contact.position);
            FillVector3(contact_normal, contact_base * 3, contact.normal);
            FillVector3(contact_force, contact_base * 3, contact.force);
            FillVector3(contact_tangent_force, contact_base * 3, contact.tangent_force);
            FillVector3(contact_torque, contact_base * 3, contact.torque);
            contact_normal_force[contact_base] = contact.normal_force;
            contact_normal_impulse[contact_base] = contact.normal_impulse;
            contact_distance[contact_base] = contact.distance;
            ++contact_index;
        }
        contact_count[environment_index] = static_cast<std::int32_t>(contact_index);
    }

    py::dict result;
    result["robot_name"] = robot_name;
    result["base_link"] = base_link;
    result["joint_names"] = joint_names;
    result["link_names"] = resolved_link_names;
    result["sensor_names"] = sensor_names;
    result["env_count"] = environment_count;
    result["base_position"] = MakeRealArray(std::move(base_position), {static_cast<py::ssize_t>(environment_count), 3});
    result["base_quaternion"] = MakeRealArray(std::move(base_quaternion), {static_cast<py::ssize_t>(environment_count), 4});
    result["base_linear_velocity"] = MakeRealArray(std::move(base_linear_velocity), {static_cast<py::ssize_t>(environment_count), 3});
    result["base_angular_velocity"] = MakeRealArray(std::move(base_angular_velocity), {static_cast<py::ssize_t>(environment_count), 3});
    result["joint_position"] = MakeRealArray(std::move(joint_position), {static_cast<py::ssize_t>(environment_count), static_cast<py::ssize_t>(joint_count)});
    result["joint_velocity"] = MakeRealArray(std::move(joint_velocity), {static_cast<py::ssize_t>(environment_count), static_cast<py::ssize_t>(joint_count)});
    result["joint_effort"] = MakeRealArray(std::move(joint_effort), {static_cast<py::ssize_t>(environment_count), static_cast<py::ssize_t>(joint_count)});
    result["joint_target_position"] = MakeRealArray(std::move(joint_target_position), {static_cast<py::ssize_t>(environment_count), static_cast<py::ssize_t>(joint_count)});
    result["joint_target_velocity"] = MakeRealArray(std::move(joint_target_velocity), {static_cast<py::ssize_t>(environment_count), static_cast<py::ssize_t>(joint_count)});
    result["joint_target_effort"] = MakeRealArray(std::move(joint_target_effort), {static_cast<py::ssize_t>(environment_count), static_cast<py::ssize_t>(joint_count)});
    result["joint_lower_limit"] = MakeRealArray(std::move(joint_lower_limit), {static_cast<py::ssize_t>(joint_count)});
    result["joint_upper_limit"] = MakeRealArray(std::move(joint_upper_limit), {static_cast<py::ssize_t>(joint_count)});
    result["link_position"] = MakeRealArray(std::move(link_position), {static_cast<py::ssize_t>(environment_count), static_cast<py::ssize_t>(link_count), 3});
    result["link_quaternion"] = MakeRealArray(std::move(link_quaternion), {static_cast<py::ssize_t>(environment_count), static_cast<py::ssize_t>(link_count), 4});
    result["link_linear_velocity"] = MakeRealArray(std::move(link_linear_velocity), {static_cast<py::ssize_t>(environment_count), static_cast<py::ssize_t>(link_count), 3});
    result["link_angular_velocity"] = MakeRealArray(std::move(link_angular_velocity), {static_cast<py::ssize_t>(environment_count), static_cast<py::ssize_t>(link_count), 3});
    result["sensor_value_count"] = MakeArray<std::int32_t>(std::move(sensor_value_count), {static_cast<py::ssize_t>(sensor_count)});
    result["sensor_hit_count"] = MakeArray<std::int32_t>(std::move(sensor_hit_count), {static_cast<py::ssize_t>(sensor_count)});
    result["sensor_position"] = MakeRealArray(std::move(sensor_position), {static_cast<py::ssize_t>(environment_count), static_cast<py::ssize_t>(sensor_count), 3});
    result["sensor_quaternion"] = MakeRealArray(std::move(sensor_quaternion), {static_cast<py::ssize_t>(environment_count), static_cast<py::ssize_t>(sensor_count), 4});
    result["sensor_values"] = MakeRealArray(std::move(sensor_values), {static_cast<py::ssize_t>(environment_count), static_cast<py::ssize_t>(sensor_count), static_cast<py::ssize_t>(max_sensor_values)});
    result["sensor_hit"] = MakeBoolArray(std::move(sensor_hit), {static_cast<py::ssize_t>(environment_count), static_cast<py::ssize_t>(sensor_count), static_cast<py::ssize_t>(max_sensor_hits)});
    result["sensor_hit_origin"] = MakeRealArray(std::move(sensor_hit_origin), {static_cast<py::ssize_t>(environment_count), static_cast<py::ssize_t>(sensor_count), static_cast<py::ssize_t>(max_sensor_hits), 3});
    result["sensor_hit_point"] = MakeRealArray(std::move(sensor_hit_point), {static_cast<py::ssize_t>(environment_count), static_cast<py::ssize_t>(sensor_count), static_cast<py::ssize_t>(max_sensor_hits), 3});
    result["sensor_hit_normal"] = MakeRealArray(std::move(sensor_hit_normal), {static_cast<py::ssize_t>(environment_count), static_cast<py::ssize_t>(sensor_count), static_cast<py::ssize_t>(max_sensor_hits), 3});
    result["sensor_hit_distance"] = MakeRealArray(std::move(sensor_hit_distance), {static_cast<py::ssize_t>(environment_count), static_cast<py::ssize_t>(sensor_count), static_cast<py::ssize_t>(max_sensor_hits)});
    result["contact_count"] = MakeArray<std::int32_t>(std::move(contact_count), {static_cast<py::ssize_t>(environment_count)});
    result["contact_link_index"] = MakeArray<std::int32_t>(std::move(contact_link_index), {static_cast<py::ssize_t>(environment_count), static_cast<py::ssize_t>(max_contact_count), 2});
    result["contact_position"] = MakeRealArray(std::move(contact_position), {static_cast<py::ssize_t>(environment_count), static_cast<py::ssize_t>(max_contact_count), 3});
    result["contact_normal"] = MakeRealArray(std::move(contact_normal), {static_cast<py::ssize_t>(environment_count), static_cast<py::ssize_t>(max_contact_count), 3});
    result["contact_force"] = MakeRealArray(std::move(contact_force), {static_cast<py::ssize_t>(environment_count), static_cast<py::ssize_t>(max_contact_count), 3});
    result["contact_tangent_force"] = MakeRealArray(std::move(contact_tangent_force), {static_cast<py::ssize_t>(environment_count), static_cast<py::ssize_t>(max_contact_count), 3});
    result["contact_torque"] = MakeRealArray(std::move(contact_torque), {static_cast<py::ssize_t>(environment_count), static_cast<py::ssize_t>(max_contact_count), 3});
    result["contact_normal_force"] = MakeRealArray(std::move(contact_normal_force), {static_cast<py::ssize_t>(environment_count), static_cast<py::ssize_t>(max_contact_count)});
    result["contact_normal_impulse"] = MakeRealArray(std::move(contact_normal_impulse), {static_cast<py::ssize_t>(environment_count), static_cast<py::ssize_t>(max_contact_count)});
    result["contact_distance"] = MakeRealArray(std::move(contact_distance), {static_cast<py::ssize_t>(environment_count), static_cast<py::ssize_t>(max_contact_count)});
    return result;
}

py::dict RobotBatchStepResultToPythonDict(PhysicsRobotBatchStepResult arrays) {
    const auto environment_count = static_cast<py::ssize_t>(arrays.environment_count);
    const auto joint_count = static_cast<py::ssize_t>(arrays.joint_names.size());
    const auto link_count = static_cast<py::ssize_t>(arrays.link_names.size());
    const auto sensor_count = static_cast<py::ssize_t>(arrays.sensor_names.size());
    const auto max_sensor_values = static_cast<py::ssize_t>(arrays.max_sensor_values);
    const auto max_sensor_hits = static_cast<py::ssize_t>(arrays.max_sensor_hits);
    const auto max_contact_count = static_cast<py::ssize_t>(arrays.max_contact_count);

    py::dict result;
    result["robot_name"] = arrays.robot_name;
    result["base_link"] = arrays.base_link;
    result["joint_names"] = arrays.joint_names;
    result["link_names"] = arrays.link_names;
    result["sensor_names"] = arrays.sensor_names;
    result["shape_names"] = arrays.shape_names;
    result["shape_paths"] = arrays.shape_paths;
    result["shape_stable_ids"] = arrays.shape_stable_ids;
    result["contact_shape_group_names"] = arrays.contact_shape_group_names;
    result["env_count"] = arrays.environment_count;
    result["base_position"] = MakeRealArray(std::move(arrays.base_position), {environment_count, 3});
    result["base_quaternion"] = MakeRealArray(std::move(arrays.base_quaternion), {environment_count, 4});
    result["base_linear_velocity"] = MakeRealArray(std::move(arrays.base_linear_velocity), {environment_count, 3});
    result["base_angular_velocity"] = MakeRealArray(std::move(arrays.base_angular_velocity), {environment_count, 3});
    result["joint_position"] = MakeRealArray(std::move(arrays.joint_position), {environment_count, joint_count});
    result["joint_velocity"] = MakeRealArray(std::move(arrays.joint_velocity), {environment_count, joint_count});
    result["joint_acceleration"] = MakeRealArray(std::move(arrays.joint_acceleration), {environment_count, joint_count});
    result["joint_effort"] = MakeRealArray(std::move(arrays.joint_effort), {environment_count, joint_count});
    result["joint_target_position"] = MakeRealArray(std::move(arrays.joint_target_position), {environment_count, joint_count});
    result["joint_target_velocity"] = MakeRealArray(std::move(arrays.joint_target_velocity), {environment_count, joint_count});
    result["joint_target_effort"] = MakeRealArray(std::move(arrays.joint_target_effort), {environment_count, joint_count});
    result["joint_lower_limit"] = MakeRealArray(std::move(arrays.joint_lower_limit), {joint_count});
    result["joint_upper_limit"] = MakeRealArray(std::move(arrays.joint_upper_limit), {joint_count});
    result["link_position"] = MakeRealArray(std::move(arrays.link_position), {environment_count, link_count, 3});
    result["link_quaternion"] = MakeRealArray(std::move(arrays.link_quaternion), {environment_count, link_count, 4});
    result["link_linear_velocity"] = MakeRealArray(std::move(arrays.link_linear_velocity), {environment_count, link_count, 3});
    result["link_angular_velocity"] = MakeRealArray(std::move(arrays.link_angular_velocity), {environment_count, link_count, 3});
    result["sensor_value_count"] = MakeArray<std::int32_t>(std::move(arrays.sensor_value_count), {sensor_count});
    result["sensor_hit_count"] = MakeArray<std::int32_t>(std::move(arrays.sensor_hit_count), {sensor_count});
    result["sensor_position"] = MakeRealArray(std::move(arrays.sensor_position), {environment_count, sensor_count, 3});
    result["sensor_quaternion"] = MakeRealArray(std::move(arrays.sensor_quaternion), {environment_count, sensor_count, 4});
    result["sensor_linear_velocity"] = MakeRealArray(std::move(arrays.sensor_linear_velocity), {environment_count, sensor_count, 3});
    result["sensor_values"] = MakeRealArray(std::move(arrays.sensor_values), {environment_count, sensor_count, max_sensor_values});
    result["sensor_hit"] = MakeBoolArray(std::move(arrays.sensor_hit), {environment_count, sensor_count, max_sensor_hits});
    result["sensor_hit_origin"] = MakeRealArray(std::move(arrays.sensor_hit_origin), {environment_count, sensor_count, max_sensor_hits, 3});
    result["sensor_hit_point"] = MakeRealArray(std::move(arrays.sensor_hit_point), {environment_count, sensor_count, max_sensor_hits, 3});
    result["sensor_hit_normal"] = MakeRealArray(std::move(arrays.sensor_hit_normal), {environment_count, sensor_count, max_sensor_hits, 3});
    result["sensor_hit_distance"] = MakeRealArray(std::move(arrays.sensor_hit_distance), {environment_count, sensor_count, max_sensor_hits});
    result["contact_count"] = MakeArray<std::int32_t>(std::move(arrays.contact_count), {environment_count});
    result["contact_link_index"] = MakeArray<std::int32_t>(std::move(arrays.contact_link_index), {environment_count, max_contact_count, 2});
    result["contact_shape_index"] = MakeArray<std::int32_t>(std::move(arrays.contact_shape_index), {environment_count, max_contact_count, 2});
    result["contact_position"] = MakeRealArray(std::move(arrays.contact_position), {environment_count, max_contact_count, 3});
    result["contact_normal"] = MakeRealArray(std::move(arrays.contact_normal), {environment_count, max_contact_count, 3});
    result["contact_force"] = MakeRealArray(std::move(arrays.contact_force), {environment_count, max_contact_count, 3});
    result["contact_tangent_force"] = MakeRealArray(std::move(arrays.contact_tangent_force), {environment_count, max_contact_count, 3});
    result["contact_torque"] = MakeRealArray(std::move(arrays.contact_torque), {environment_count, max_contact_count, 3});
    result["contact_normal_force"] = MakeRealArray(std::move(arrays.contact_normal_force), {environment_count, max_contact_count});
    result["contact_normal_impulse"] = MakeRealArray(std::move(arrays.contact_normal_impulse), {environment_count, max_contact_count});
    result["contact_distance"] = MakeRealArray(std::move(arrays.contact_distance), {environment_count, max_contact_count});
    result["link_contact_tick_count"] = MakeArray<std::int32_t>(std::move(arrays.link_contact_tick_count), {environment_count, link_count});
    result["shape_contact_tick_count"] = MakeArray<std::int32_t>(std::move(arrays.shape_contact_tick_count), {environment_count, static_cast<py::ssize_t>(arrays.shape_names.size())});
    result["contact_shape_group_tick_count"] = MakeArray<std::int32_t>(
            std::move(arrays.contact_shape_group_tick_count),
            {environment_count, static_cast<py::ssize_t>(arrays.contact_shape_group_names.size())});
    result["contact_shape_group_history"] = MakeBoolArray(
            std::move(arrays.contact_shape_group_history),
            {environment_count,
             static_cast<py::ssize_t>(arrays.contact_shape_group_names.size()),
             static_cast<py::ssize_t>(arrays.contact_history_tick_count)});
    result["self_contact_tick_count"] = MakeArray<std::int32_t>(std::move(arrays.self_contact_tick_count), {environment_count});
    return result;
}

} // namespace gobot::python
