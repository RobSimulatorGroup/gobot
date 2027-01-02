/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "manual_bindings_internal.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "gobot/simulation/scene_bundle_runtime.hpp"

namespace gobot::python {

namespace {

const char* BundleJointControlModeName(PhysicsJointControlMode mode) noexcept {
    switch (mode) {
        case PhysicsJointControlMode::Passive: return "passive";
        case PhysicsJointControlMode::Position: return "position";
        case PhysicsJointControlMode::Velocity: return "velocity";
        case PhysicsJointControlMode::Effort: return "effort";
    }
    return "unknown";
}

double PythonToDoubleNoBool(const py::handle& value, const char* field_name) {
    if (py::isinstance<py::bool_>(value)) {
        throw py::type_error(std::string(field_name) + " must be a float, not bool");
    }
    return py::cast<double>(value);
}

std::uint64_t PythonToUint64NoBool(const py::handle& value, const char* field_name) {
    if (py::isinstance<py::bool_>(value) || !py::isinstance<py::int_>(value)) {
        throw py::type_error(std::string(field_name) + " must be a non-negative int");
    }
    const std::int64_t signed_val = py::cast<std::int64_t>(value);
    if (signed_val < 0) {
        throw py::value_error(std::string(field_name) + " must be non-negative");
    }
    return static_cast<std::uint64_t>(signed_val);
}

std::string PathLikeToString(const py::handle& value) {
    if (py::isinstance<py::str>(value)) {
        return py::cast<std::string>(value);
    }
    return py::module_::import("os").attr("fspath")(value).cast<std::string>();
}

std::array<double, 3> PythonToArray3d(const py::handle& value, const char* field_name) {
    if (py::isinstance<py::str>(value) || py::isinstance<py::bytes>(value)) {
        throw py::type_error(std::string(field_name) + " must be a 3-element numeric sequence");
    }
    py::sequence seq;
    try {
        seq = py::reinterpret_borrow<py::sequence>(value);
        if (py::len(seq) != 3) {
            throw py::value_error(std::string(field_name) + " must have exactly 3 elements");
        }
    } catch (const py::error_already_set&) {
        throw py::type_error(std::string(field_name) + " must be a 3-element numeric sequence");
    }
    return {
            PythonToDoubleNoBool(seq[0], field_name),
            PythonToDoubleNoBool(seq[1], field_name),
            PythonToDoubleNoBool(seq[2], field_name),
    };
}

PhysicsJointControlMode ParseJointControlModeArg(const py::handle& value) {
    if (py::isinstance<PhysicsJointControlMode>(value)) {
        return py::cast<PhysicsJointControlMode>(value);
    }
    if (py::isinstance<py::str>(value)) {
        std::string mode = py::cast<std::string>(value);
        std::transform(mode.begin(), mode.end(), mode.begin(), [](unsigned char ch) {
            return static_cast<char>(std::tolower(ch));
        });
        if (mode == "passive") return PhysicsJointControlMode::Passive;
        if (mode == "position") return PhysicsJointControlMode::Position;
        if (mode == "velocity") return PhysicsJointControlMode::Velocity;
        if (mode == "effort") return PhysicsJointControlMode::Effort;
        throw py::value_error("unknown joint control mode '" + py::cast<std::string>(value) + "'");
    }
    throw py::type_error("control_mode must be a PhysicsJointControlMode or str");
}

AttachmentWrenchInvalidReason ParseObservationFaultReasonArg(const std::string& reason) {
    if (reason == "none" || reason.empty()) {
        return AttachmentWrenchInvalidReason::None;
    }
    if (reason == "missing_equality_rows") {
        return AttachmentWrenchInvalidReason::MissingEqualityRows;
    }
    if (reason == "unexpected_row_count") {
        return AttachmentWrenchInvalidReason::UnexpectedRowCount;
    }
    if (reason == "non_finite_force") {
        return AttachmentWrenchInvalidReason::NonFiniteForce;
    }
    if (reason == "invalid_body_frame") {
        return AttachmentWrenchInvalidReason::InvalidBodyFrame;
    }
    if (reason == "invalid_body_id") {
        return AttachmentWrenchInvalidReason::InvalidBodyId;
    }
    throw py::value_error("unknown observation fault reason: '" + reason + "'");
}

py::object DoubleArrayToPython(const double* data, std::size_t count, bool as_numpy) {
    if (!as_numpy) {
        py::list out;
        for (std::size_t i = 0; i < count; ++i) {
            out.append(data[i]);
        }
        return out;
    }
    py::array_t<double> arr(static_cast<py::ssize_t>(count));
    if (count > 0) {
        std::memcpy(arr.mutable_data(), data, count * sizeof(double));
    }
    return arr;
}

py::object Uint8ArrayToPython(const std::uint8_t* data, std::size_t count, bool as_numpy) {
    if (!as_numpy) {
        py::list out;
        for (std::size_t i = 0; i < count; ++i) {
            out.append(static_cast<int>(data[i]));
        }
        return out;
    }
    py::array_t<std::uint8_t> arr(static_cast<py::ssize_t>(count));
    if (count > 0) {
        std::memcpy(arr.mutable_data(), data, count * sizeof(std::uint8_t));
    }
    return arr;
}

py::dict BodyRefToPythonDict(const DynamicAttachmentBodyRef& ref) {
    py::dict body;
    body["robot_name"] = ref.robot_name;
    body["link_name"] = ref.link_name;
    body["is_world"] = ref.IsWorld();
    return body;
}

py::dict BundleRuntimeObservationToPythonDict(const BundleRuntimeObservation& obs, bool as_numpy) {
    py::dict out;
    out["loaded"] = obs.loaded;
    out["episode"] = obs.episode;
    out["tick"] = obs.tick;
    out["sim_time_s"] = obs.sim_time_s;
    out["fixed_time_step_s"] = obs.fixed_time_step_s;
    out["paused"] = obs.paused;
    out["faulted"] = obs.faulted;
    out["state_valid"] = obs.state_valid;
    out["preview_f32"] = obs.preview_f32;
    out["bundle_digest"] = obs.bundle_digest;
    out["descriptor_sha256"] = obs.descriptor_sha256;
    out["compiled_xml_sha256"] = obs.compiled_xml_sha256;

    py::list robots;
    for (const BundleRuntimeRobotObservation& r : obs.robots) {
        py::dict rd;
        rd["name"] = r.name;
        rd["stable_id"] = r.stable_id;
        rd["stable_key"] = r.stable_key;
        rd["scene_path"] = r.scene_path;
        rd["standalone_rigid_body"] = r.standalone_rigid_body;

        py::list links;
        for (const BundleRuntimeLinkObservation& l : r.links) {
            py::dict ld;
            ld["name"] = l.name;
            ld["stable_id"] = l.stable_id;
            ld["stable_key"] = l.stable_key;
            ld["scene_path"] = l.scene_path;
            ld["role"] = l.role;
            ld["position_m"] = DoubleArrayToPython(l.position_m.data(), 3, as_numpy);
            ld["quaternion_wxyz"] = DoubleArrayToPython(l.quaternion_wxyz.data(), 4, as_numpy);
            ld["linear_velocity_world_mps"] =
                    DoubleArrayToPython(l.linear_velocity_world_mps.data(), 3, as_numpy);
            ld["angular_velocity_world_radps"] =
                    DoubleArrayToPython(l.angular_velocity_world_radps.data(), 3, as_numpy);
            links.append(std::move(ld));
        }
        rd["links"] = std::move(links);

        py::list joints;
        for (const BundleRuntimeJointObservation& j : r.joints) {
            py::dict jd;
            jd["name"] = j.name;
            jd["stable_id"] = j.stable_id;
            jd["stable_key"] = j.stable_key;
            jd["scene_path"] = j.scene_path;
            jd["joint_type"] = j.joint_type;
            jd["position"] = j.position;
            jd["velocity"] = j.velocity;
            jd["effort"] = j.effort;
            jd["applied_effort"] = j.applied_effort;
            jd["control_mode"] = BundleJointControlModeName(j.control_mode);
            jd["target_position"] = j.target_position;
            jd["target_velocity"] = j.target_velocity;
            jd["target_effort"] = j.target_effort;
            jd["compensate_bias"] = j.compensate_bias;
            jd["commanded_target"] = j.commanded_target;
            jd["applied_target"] = j.applied_target;
            jd["tracking_error"] = j.tracking_error;
            jd["command_delayed"] = j.command_delayed;
            jd["command_deadband_applied"] = j.command_deadband_applied;
            jd["command_rate_limited"] = j.command_rate_limited;
            jd["effort_saturated"] = j.effort_saturated;
            joints.append(std::move(jd));
        }
        rd["joints"] = std::move(joints);

        auto sensor_obs_to_py = [&](const BundleRuntimeSensorObservation& s) -> py::dict {
            py::dict sd;
            sd["name"] = s.name;
            sd["link_name"] = s.link_name;
            sd["stable_id"] = s.stable_id;
            sd["stable_key"] = s.stable_key;
            sd["scene_path"] = s.scene_path;
            sd["type"] = s.type;
            sd["enabled"] = s.enabled;
            sd["valid"] = s.valid;
            sd["descriptor_incomplete"] = s.descriptor_incomplete;
            sd["diagnostic"] = s.diagnostic;
            sd["channel_names"] = s.channel_names;
            sd["timestamp_s"] = s.timestamp_s;
            sd["sample_tick"] = s.sample_tick;
            sd["sample_count"] = s.sample_count;
            sd["timing_domain"] =
                    s.timing_domain == PhysicsSensorTimingDomain::MixedStateAndStepDynamics
                            ? "mixed_state_and_step_dynamics"
                            : (s.timing_domain == PhysicsSensorTimingDomain::CompletedStepInterval
                                       ? "completed_step_interval"
                                       : "current_state");
            sd["state_time_s"] = s.state_time_s;
            sd["dynamics_interval_start_time_s"] = s.dynamics_interval_start_time_s;
            sd["dynamics_interval_end_time_s"] = s.dynamics_interval_end_time_s;
            sd["values"] = DoubleArrayToPython(s.values.data(), s.values.size(), as_numpy);
            py::list hits;
            for (const BundleRuntimeRaycastHitObservation& h : s.hits) {
                py::dict hd;
                hd["hit"] = h.hit;
                hd["origin_m"] = DoubleArrayToPython(h.origin_m.data(), 3, as_numpy);
                hd["point_m"] = DoubleArrayToPython(h.point_m.data(), 3, as_numpy);
                hd["normal"] = DoubleArrayToPython(h.normal.data(), 3, as_numpy);
                hd["distance_m"] = h.distance_m;
                hd["terrain_name"] = h.terrain_name;
                hits.append(std::move(hd));
            }
            sd["hits"] = std::move(hits);
            return sd;
        };

        py::list sensors;
        for (const BundleRuntimeSensorObservation& s : r.sensors) {
            sensors.append(sensor_obs_to_py(s));
        }
        rd["sensors"] = std::move(sensors);

        robots.append(std::move(rd));
    }
    out["robots"] = std::move(robots);

    py::list loose_sensors;
    for (const BundleRuntimeSensorObservation& s : obs.loose_sensors) {
        py::dict sd;
        sd["name"] = s.name;
        sd["link_name"] = s.link_name;
        sd["stable_id"] = s.stable_id;
        sd["stable_key"] = s.stable_key;
        sd["scene_path"] = s.scene_path;
        sd["type"] = s.type;
        sd["enabled"] = s.enabled;
        sd["valid"] = s.valid;
        sd["descriptor_incomplete"] = s.descriptor_incomplete;
        sd["diagnostic"] = s.diagnostic;
        sd["channel_names"] = s.channel_names;
        sd["timestamp_s"] = s.timestamp_s;
        sd["sample_tick"] = s.sample_tick;
        sd["sample_count"] = s.sample_count;
        sd["timing_domain"] =
                s.timing_domain == PhysicsSensorTimingDomain::MixedStateAndStepDynamics
                        ? "mixed_state_and_step_dynamics"
                        : (s.timing_domain == PhysicsSensorTimingDomain::CompletedStepInterval
                                   ? "completed_step_interval"
                                   : "current_state");
        sd["state_time_s"] = s.state_time_s;
        sd["dynamics_interval_start_time_s"] = s.dynamics_interval_start_time_s;
        sd["dynamics_interval_end_time_s"] = s.dynamics_interval_end_time_s;
        sd["values"] = DoubleArrayToPython(s.values.data(), s.values.size(), as_numpy);
        py::list hits;
        for (const BundleRuntimeRaycastHitObservation& h : s.hits) {
            py::dict hd;
            hd["hit"] = h.hit;
            hd["origin_m"] = DoubleArrayToPython(h.origin_m.data(), 3, as_numpy);
            hd["point_m"] = DoubleArrayToPython(h.point_m.data(), 3, as_numpy);
            hd["normal"] = DoubleArrayToPython(h.normal.data(), 3, as_numpy);
            hd["distance_m"] = h.distance_m;
            hd["terrain_name"] = h.terrain_name;
            hits.append(std::move(hd));
        }
        sd["hits"] = std::move(hits);
        loose_sensors.append(std::move(sd));
    }
    out["loose_sensors"] = std::move(loose_sensors);
    out["sensor_diagnostics"] = obs.sensor_diagnostics;

    py::list contacts;
    for (const BundleRuntimeContactObservation& c : obs.contacts) {
        py::dict cd;
        cd["robot_name"] = c.robot_name;
        cd["link_name"] = c.link_name;
        cd["other_robot_name"] = c.other_robot_name;
        cd["other_link_name"] = c.other_link_name;
        cd["shape_name"] = c.shape_name;
        cd["shape_path"] = c.shape_path;
        cd["shape_stable_id"] = c.shape_stable_id;
        cd["other_shape_name"] = c.other_shape_name;
        cd["other_shape_path"] = c.other_shape_path;
        cd["other_shape_stable_id"] = c.other_shape_stable_id;
        cd["position_m"] = DoubleArrayToPython(c.position_m.data(), 3, as_numpy);
        cd["normal"] = DoubleArrayToPython(c.normal.data(), 3, as_numpy);
        cd["force_n"] = DoubleArrayToPython(c.force_n.data(), 3, as_numpy);
        cd["tangent_force_n"] = DoubleArrayToPython(c.tangent_force_n.data(), 3, as_numpy);
        cd["torque_nm"] = DoubleArrayToPython(c.torque_nm.data(), 3, as_numpy);
        cd["normal_force_n"] = c.normal_force_n;
        cd["normal_impulse_ns"] = c.normal_impulse_ns;
        cd["distance_m"] = c.distance_m;
        contacts.append(std::move(cd));
    }
    out["contacts"] = std::move(contacts);

    py::list dynamic_attachments;
    for (const DynamicAttachmentState& att : obs.dynamic_attachments) {
        dynamic_attachments.append(DynamicAttachmentStateToPythonDict(att));
    }
    out["dynamic_attachments"] = std::move(dynamic_attachments);

    py::list attachment_pads;
    for (const BundleRuntimeAttachmentPadObservation& pad : obs.attachment_pads) {
        py::dict pd;
        pd["robot_name"] = pad.robot_name;
        pd["pad_name"] = pad.pad_name;
        pd["host_link_name"] = pad.host_link_name;
        pd["stable_id"] = pad.stable_id;
        pd["stable_key"] = pad.stable_key;
        pd["scene_path"] = pad.scene_path;
        pd["mechanism"] = pad.mechanism == AttachmentPadMechanism::Magnetic ? "magnetic" : "vacuum";
        pd["constraint_type"] =
                pad.constraint_type == DynamicAttachmentType::Connect ? "connect" : "weld";
        pd["enabled"] = pad.enabled;
        pd["attached"] = pad.attached;
        pd["active_handle"] = DynamicAttachmentHandleToPythonDict(pad.active_handle);
        pd["attached_body"] =
                pad.attached ? py::object(BodyRefToPythonDict(pad.attached_body)) : py::none();
        pd["attached_at_time_s"] = pad.attached_at_time_s;
        pd["wrench"] = AttachmentPadWrenchToPythonDict(pad.wrench);
        pd["overload"] = AttachmentPadOverloadStateToPythonDict(pad.overload);
        attachment_pads.append(std::move(pd));
    }
    out["attachment_pads"] = std::move(attachment_pads);
    return out;
}

py::dict GeneralizedStateToPythonDict(const PhysicsGeneralizedState& state, bool as_numpy) {
    py::dict out;
    out["sim_time_s"] = state.sim_time_s;
    out["qpos0"] = DoubleArrayToPython(state.qpos0.data(), state.qpos0.size(), as_numpy);
    out["qpos"] = DoubleArrayToPython(state.qpos.data(), state.qpos.size(), as_numpy);
    out["qvel"] = DoubleArrayToPython(state.qvel.data(), state.qvel.size(), as_numpy);
    out["ctrl"] = DoubleArrayToPython(state.ctrl.data(), state.ctrl.size(), as_numpy);
    out["act"] = DoubleArrayToPython(state.act.data(), state.act.size(), as_numpy);
    out["qacc"] = DoubleArrayToPython(state.qacc.data(), state.qacc.size(), as_numpy);
    out["qacc_warmstart"] =
            DoubleArrayToPython(state.qacc_warmstart.data(), state.qacc_warmstart.size(), as_numpy);
    out["qfrc_applied"] =
            DoubleArrayToPython(state.qfrc_applied.data(), state.qfrc_applied.size(), as_numpy);
    out["xfrc_applied"] =
            DoubleArrayToPython(state.xfrc_applied.data(), state.xfrc_applied.size(), as_numpy);
    out["mocap_pos"] =
            DoubleArrayToPython(state.mocap_pos.data(), state.mocap_pos.size(), as_numpy);
    out["mocap_quat"] =
            DoubleArrayToPython(state.mocap_quat.data(), state.mocap_quat.size(), as_numpy);
    out["dynamic_eq_active"] = Uint8ArrayToPython(
            state.dynamic_eq_active.data(), state.dynamic_eq_active.size(), as_numpy);

    py::list poses;
    for (const PhysicsGeneralizedLinkPose& lp : state.link_world_poses) {
        py::dict pd;
        pd["robot_index"] = lp.robot_index;
        pd["link_index"] = lp.link_index;
        pd["position_m"] = DoubleArrayToPython(lp.position_m.data(), 3, as_numpy);
        pd["quaternion_wxyz"] = DoubleArrayToPython(lp.quaternion_wxyz.data(), 4, as_numpy);
        poses.append(std::move(pd));
    }
    out["link_world_poses"] = std::move(poses);
    return out;
}

} // namespace

void RegisterSceneBundleRuntimeBindings(py::module_& module) {
    py::enum_<SceneBundleLoadErrorCode>(module, "SceneBundleLoadErrorCode")
            .value("Ok", SceneBundleLoadErrorCode::Ok)
            .value("InvalidArgument", SceneBundleLoadErrorCode::InvalidArgument)
            .value("MissingDirectoryOrFile", SceneBundleLoadErrorCode::MissingDirectoryOrFile)
            .value("IntegrityMismatch", SceneBundleLoadErrorCode::IntegrityMismatch)
            .value("UnsupportedSchemaVersion", SceneBundleLoadErrorCode::UnsupportedSchemaVersion)
            .value("JsonParseError", SceneBundleLoadErrorCode::JsonParseError)
            .value("ValidationError", SceneBundleLoadErrorCode::ValidationError)
            .value("PrecisionMismatch", SceneBundleLoadErrorCode::PrecisionMismatch)
            .value("MissingCompiledPhysicsArtifact",
                   SceneBundleLoadErrorCode::MissingCompiledPhysicsArtifact)
            .value("BackendUnavailable", SceneBundleLoadErrorCode::BackendUnavailable)
            .value("PhysicsModelLoadFailed", SceneBundleLoadErrorCode::PhysicsModelLoadFailed)
            .value("ModelDescriptorMismatch", SceneBundleLoadErrorCode::ModelDescriptorMismatch)
            .value("InitialStateMismatch", SceneBundleLoadErrorCode::InitialStateMismatch)
            .value("Cancelled", SceneBundleLoadErrorCode::Cancelled);

    py::class_<SceneBundleRuntimeLoadResult>(module, "SceneBundleRuntimeLoadResult")
            .def_readonly("ok", &SceneBundleRuntimeLoadResult::ok)
            .def_readonly("error_code", &SceneBundleRuntimeLoadResult::error_code)
            .def_property_readonly("error_code_name",
                                   [](const SceneBundleRuntimeLoadResult& r) {
                                       return std::string(ToString(r.error_code));
                                   })
            .def_readonly("error", &SceneBundleRuntimeLoadResult::error)
            .def("__bool__", [](const SceneBundleRuntimeLoadResult& r) { return r.ok; })
            .def("to_dict",
                 [](const SceneBundleRuntimeLoadResult& r) {
                     py::dict d;
                     d["ok"] = r.ok;
                     d["error_code"] = std::string(ToString(r.error_code));
                     d["error"] = r.error;
                     return d;
                 })
            .def("__repr__", [](const SceneBundleRuntimeLoadResult& r) {
                return "<SceneBundleRuntimeLoadResult ok=" + std::string(r.ok ? "True" : "False") +
                       " error_code=" + std::string(ToString(r.error_code)) + ">";
            });

    py::class_<BundleRuntimeStepResult>(module, "BundleRuntimeStepResult")
            .def_readonly("ok", &BundleRuntimeStepResult::ok)
            .def_readonly("ticks_executed", &BundleRuntimeStepResult::ticks_executed)
            .def_readonly("advanced_time_s", &BundleRuntimeStepResult::advanced_time_s)
            .def_readonly("paused", &BundleRuntimeStepResult::paused)
            .def_readonly("faulted", &BundleRuntimeStepResult::faulted)
            .def_readonly("state_valid", &BundleRuntimeStepResult::state_valid)
            .def_readonly("error", &BundleRuntimeStepResult::error)
            .def("__bool__", [](const BundleRuntimeStepResult& r) { return r.ok; })
            .def("to_dict",
                 [](const BundleRuntimeStepResult& r) {
                     py::dict d;
                     d["ok"] = r.ok;
                     d["ticks_executed"] = r.ticks_executed;
                     d["advanced_time_s"] = r.advanced_time_s;
                     d["paused"] = r.paused;
                     d["faulted"] = r.faulted;
                     d["state_valid"] = r.state_valid;
                     d["error"] = r.error;
                     return d;
                 })
            .def("__repr__", [](const BundleRuntimeStepResult& r) {
                return "<BundleRuntimeStepResult ok=" + std::string(r.ok ? "True" : "False") +
                       " ticks=" + std::to_string(r.ticks_executed) + ">";
            });

    py::class_<BundleRuntimeCheckpoint>(module, "BundleRuntimeCheckpoint")
            .def(py::init<>())
            .def_property_readonly("valid", &BundleRuntimeCheckpoint::IsValid)
            .def_readonly("bundle_digest", &BundleRuntimeCheckpoint::bundle_digest)
            .def_readonly("paused", &BundleRuntimeCheckpoint::paused)
            .def_readonly("accumulator_s", &BundleRuntimeCheckpoint::accumulator_s)
            .def_readonly("clock", &BundleRuntimeCheckpoint::clock)
            .def("__bool__", &BundleRuntimeCheckpoint::IsValid);

    py::class_<SceneBundleRuntime>(module, "SceneBundleRuntime")
            .def(py::init<>())
            .def("__enter__",
                 [](SceneBundleRuntime& self) -> SceneBundleRuntime& { return self; },
                 py::return_value_policy::reference_internal)
            .def("__exit__",
                 [](SceneBundleRuntime& self,
                    const py::object&,
                    const py::object&,
                    const py::object&) {
                     self.Unload();
                     return false;
                 })
            .def("load",
                 [](SceneBundleRuntime& self,
                    const py::handle& bundle_dir,
                    bool allow_f32_preview,
                    double keyframe_tolerance,
                    bool start_paused,
                    int default_max_sub_steps,
                    bool require_complete_sensor_descriptors) {
                     const std::string dir = PathLikeToString(bundle_dir);
                     SceneBundleRuntimeLoadOptions options;
                     options.allow_f32_preview = allow_f32_preview;
                     options.keyframe_tolerance = keyframe_tolerance;
                     options.start_paused = start_paused;
                     options.default_max_sub_steps = default_max_sub_steps;
                     options.require_complete_sensor_descriptors = require_complete_sensor_descriptors;
                     py::gil_scoped_release release;
                     return self.Load(dir, options);
                 },
                 py::arg("bundle_dir"),
                 py::arg("allow_f32_preview") = false,
                 py::arg("keyframe_tolerance") = 0.0,
                 py::arg("start_paused") = true,
                 py::arg("default_max_sub_steps") = 8,
                 py::arg("require_complete_sensor_descriptors") = false)
            .def("unload", &SceneBundleRuntime::Unload, py::call_guard<py::gil_scoped_release>())
            .def_property_readonly("is_loaded", &SceneBundleRuntime::IsLoaded)
            .def_property_readonly("last_error", &SceneBundleRuntime::GetLastError)
            .def_property_readonly("has_incomplete_sensors", &SceneBundleRuntime::HasIncompleteSensors)
            .def_property_readonly("sensor_diagnostics", &SceneBundleRuntime::GetSensorDiagnostics)
            .def("validate_required_sensors_for_closed_loop",
                 [](const SceneBundleRuntime& self, const std::vector<std::string>& sensor_refs) {
                     std::string error;
                     const bool ok = self.ValidateRequiredSensorsForClosedLoop(sensor_refs, &error);
                     py::dict out;
                     out["ok"] = ok;
                     out["error"] = error;
                     return out;
                 },
                 py::arg("sensor_refs"))
            .def("get_bundle_info",
                 [](const SceneBundleRuntime& self) -> py::object {
                     const VerifiedSceneBundle* bundle = self.GetBundle();
                     if (bundle == nullptr) {
                         return py::none();
                     }
                     py::dict info;
                     info["bundle_dir"] = bundle->bundle_dir;
                     info["schema_version"] = bundle->schema_version;
                     info["build_real_precision"] = bundle->build_real_precision;
                     info["manifest_allow_f32_preview"] = bundle->manifest_allow_f32_preview;
                     info["preview_f32"] = bundle->preview_f32;
                     info["gobot_version"] = bundle->gobot_version;
                     info["gobot_commit"] = bundle->gobot_commit;
                     info["source_scene_path"] = bundle->source_scene_path;
                     info["checked_file_count"] = bundle->checked_file_count;
                     info["manifest_sha256"] = bundle->manifest_sha256;
                     info["descriptor_sha256"] = bundle->descriptor_sha256;
                     info["compiled_mujoco_xml_relpath"] = bundle->compiled_mujoco_xml_relpath;
                     info["compiled_mujoco_xml_sha256"] = bundle->compiled_mujoco_xml_sha256;
                     info["has_compiled_physics_artifact"] = bundle->HasCompiledPhysicsArtifact();
                     info["required_features"] = bundle->required_features;
                     return info;
                 })
            .def("get_descriptor",
                 [](const SceneBundleRuntime& self) -> py::object {
                     const VerifiedSceneBundle* bundle = self.GetBundle();
                     if (bundle == nullptr || bundle->descriptor_json_bytes.empty()) {
                         return py::none();
                     }
                     return py::module_::import("json").attr("loads")(bundle->descriptor_json_bytes);
                 })
            .def("set_paused", &SceneBundleRuntime::SetPaused, py::arg("paused"))
            .def("play", &SceneBundleRuntime::Play)
            .def("pause", &SceneBundleRuntime::Pause)
            .def_property_readonly("is_paused", &SceneBundleRuntime::IsPaused)
            .def("step",
                 [](SceneBundleRuntime& self, const py::handle& ticks_obj) {
                     const std::uint64_t ticks = PythonToUint64NoBool(ticks_obj, "ticks");
                     py::gil_scoped_release release;
                     return self.Step(ticks);
                 },
                 py::arg("ticks") = 1)
            .def("advance",
                 [](SceneBundleRuntime& self, const py::handle& dt_obj, int max_sub_steps) {
                     const double dt_s = PythonToDoubleNoBool(dt_obj, "dt_s");
                     py::gil_scoped_release release;
                     return self.Advance(dt_s, max_sub_steps);
                 },
                 py::arg("dt_s"),
                 py::arg("max_sub_steps") = 0)
            .def("reset", &SceneBundleRuntime::Reset, py::call_guard<py::gil_scoped_release>())
            .def_property_readonly("episode", &SceneBundleRuntime::GetEpisode)
            .def_property_readonly("tick", &SceneBundleRuntime::GetTick)
            .def_property_readonly("sim_time_s", &SceneBundleRuntime::GetSimTime)
            .def_property_readonly("fixed_time_step_s", &SceneBundleRuntime::GetFixedTimeStep)
            .def_property_readonly("accumulator_s", &SceneBundleRuntime::GetAccumulator)
            .def_property_readonly("is_faulted", &SceneBundleRuntime::IsFaulted)
            .def_property_readonly("is_state_valid", &SceneBundleRuntime::IsStateValid)
            .def("set_joint_control",
                 [](SceneBundleRuntime& self,
                    const std::string& robot_name,
                    const std::string& joint_name,
                    const py::handle& control_mode,
                    const py::handle& target) {
                     return self.SetJointControl(
                             robot_name,
                             joint_name,
                             ParseJointControlModeArg(control_mode),
                             PythonToDoubleNoBool(target, "target"));
                 },
                 py::arg("robot_name"),
                 py::arg("joint_name"),
                 py::arg("control_mode"),
                 py::arg("target"))
            .def("set_joint_command",
                 [](SceneBundleRuntime& self,
                    const std::string& robot_name,
                    const std::string& joint_name,
                    const py::handle& command) {
                     return self.SetJointCommand(
                             robot_name, joint_name, JointControllerCommandFromPython(command));
                 },
                 py::arg("robot_name"),
                 py::arg("joint_name"),
                 py::arg("command"))
            .def("set_joint_gains",
                 [](SceneBundleRuntime& self,
                    const std::string& robot_name,
                    const std::string& joint_name,
                    const py::handle& gains) {
                     return self.SetJointGains(
                             robot_name, joint_name, JointControllerGainsFromPython(gains));
                 },
                 py::arg("robot_name"),
                 py::arg("joint_name"),
                 py::arg("gains"))
            .def("clear_joint_gains",
                 &SceneBundleRuntime::ClearJointGains,
                 py::arg("robot_name"),
                 py::arg("joint_name"))
            .def("set_link_external_force",
                 [](SceneBundleRuntime& self,
                    const std::string& robot_name,
                    const std::string& link_name,
                    const py::handle& point_world_m,
                    const py::handle& force_world_n) {
                     return self.SetLinkExternalForce(
                             robot_name,
                             link_name,
                             PythonToArray3d(point_world_m, "point_world_m"),
                             PythonToArray3d(force_world_n, "force_world_n"));
                 },
                 py::arg("robot_name"),
                 py::arg("link_name"),
                 py::arg("point_world_m"),
                 py::arg("force_world_n"))
            .def("set_link_spring_force",
                 [](SceneBundleRuntime& self,
                    const std::string& robot_name,
                    const std::string& link_name,
                    const py::handle& local_point_m,
                    const py::handle& target_point_world_m,
                    const py::handle& force_hint_n) {
                     return self.SetLinkSpringForce(
                             robot_name,
                             link_name,
                             PythonToArray3d(local_point_m, "local_point_m"),
                             PythonToArray3d(target_point_world_m, "target_point_world_m"),
                             PythonToArray3d(force_hint_n, "force_hint_n"));
                 },
                 py::arg("robot_name"),
                 py::arg("link_name"),
                 py::arg("local_point_m"),
                 py::arg("target_point_world_m"),
                 py::arg("force_hint_n"))
            .def("clear_external_forces", &SceneBundleRuntime::ClearExternalForces)
            .def("get_dynamic_attachment_pool_capacity",
                 [](const SceneBundleRuntime& self) {
                     const DynamicAttachmentPoolCapacity cap =
                             self.GetDynamicAttachmentPoolCapacity();
                     py::dict out;
                     out["weld_slots"] = cap.weld_slots;
                     out["connect_slots"] = cap.connect_slots;
                     out["total_slots"] = cap.TotalSlots();
                     return out;
                 })
            .def("create_dynamic_attachment",
                 [](SceneBundleRuntime& self, const py::handle& spec) {
                     std::string error;
                     const DynamicAttachmentHandle handle =
                             self.CreateDynamicAttachment(DynamicAttachmentSpecFromPython(spec), &error);
                     return DynamicAttachmentHandleToPythonDict(handle);
                 },
                 py::arg("spec"))
            .def("release_dynamic_attachment",
                 [](SceneBundleRuntime& self, const py::handle& handle) {
                     std::string error;
                     return self.ReleaseDynamicAttachment(
                             DynamicAttachmentHandleFromPython(handle), &error);
                 },
                 py::arg("handle"))
            .def("clear_dynamic_attachments", &SceneBundleRuntime::ClearDynamicAttachments)
            .def("query_attachment_pad_engagement",
                 [](const SceneBundleRuntime& self,
                    const std::string& robot_name,
                    const std::string& pad_name,
                    const py::object& options) {
                     const AttachmentPadEngagementResult result =
                             self.QueryAttachmentPadEngagement(
                                     {robot_name, pad_name},
                                     AttachmentPadContactOptionsFromPython(options));
                     return AttachmentPadEngagementResultToPythonDict(result);
                 },
                 py::arg("robot_name"),
                 py::arg("pad_name"),
                 py::arg("options") = py::none())
            .def("attach_attachment_pad",
                 [](SceneBundleRuntime& self,
                    const std::string& robot_name,
                    const std::string& pad_name,
                    const py::object& options) {
                     AttachmentPadEngagementResult engagement;
                     std::string error;
                     const DynamicAttachmentHandle handle = self.AttachAttachmentPad(
                             {robot_name, pad_name},
                             AttachmentPadContactOptionsFromPython(options),
                             &engagement,
                             &error);
                     py::dict out;
                     out["ok"] = handle.IsValid();
                     out["handle"] = DynamicAttachmentHandleToPythonDict(handle);
                     out["engagement"] = AttachmentPadEngagementResultToPythonDict(engagement);
                     out["error"] = error;
                     return out;
                 },
                 py::arg("robot_name"),
                 py::arg("pad_name"),
                 py::arg("options") = py::none())
            .def("release_attachment_pad",
                 [](SceneBundleRuntime& self,
                    const std::string& robot_name,
                    const std::string& pad_name) {
                     std::string error;
                     return self.ReleaseAttachmentPad({robot_name, pad_name}, &error);
                 },
                 py::arg("robot_name"),
                 py::arg("pad_name"))
            .def("query_attachment_pad_wrench",
                 [](const SceneBundleRuntime& self,
                    const std::string& robot_name,
                    const std::string& pad_name,
                    const py::object& reference_point_world) {
                     std::optional<Vector3d> ref_point;
                     if (!reference_point_world.is_none()) {
                         const std::array<double, 3> p =
                                 PythonToArray3d(reference_point_world, "reference_point_world");
                         ref_point = Vector3d(p[0], p[1], p[2]);
                     }
                     const AttachmentPadWrench wrench =
                             self.QueryAttachmentPadWrench({robot_name, pad_name}, ref_point);
                     return AttachmentPadWrenchToPythonDict(wrench);
                 },
                 py::arg("robot_name"),
                 py::arg("pad_name"),
                 py::arg("reference_point_world") = py::none())
            .def("set_attachment_pad_observation_fault",
                 [](SceneBundleRuntime& self,
                    const std::string& robot_name,
                    const std::string& pad_name,
                    bool faulted,
                    const std::string& reason) {
                     std::string error;
                     return self.SetAttachmentPadObservationFault(
                             {robot_name, pad_name},
                             faulted,
                             ParseObservationFaultReasonArg(reason),
                             &error);
                 },
                 py::arg("robot_name"),
                 py::arg("pad_name"),
                 py::arg("faulted"),
                 py::arg("reason") = "missing_equality_rows")
            .def("get_observation",
                 [](const SceneBundleRuntime& self, bool as_numpy) {
                     return BundleRuntimeObservationToPythonDict(self.GetObservation(), as_numpy);
                 },
                 py::arg("as_numpy") = false)
            .def("get_generalized_state",
                 [](const SceneBundleRuntime& self, bool as_numpy) -> py::object {
                     PhysicsGeneralizedState state;
                     if (!self.QueryGeneralizedState(&state)) {
                         return py::none();
                     }
                     return GeneralizedStateToPythonDict(state, as_numpy);
                 },
                 py::arg("as_numpy") = true)
            .def("capture_checkpoint",
                 [](const SceneBundleRuntime& self) -> py::object {
                     BundleRuntimeCheckpoint checkpoint;
                     if (!self.CaptureCheckpoint(&checkpoint)) {
                         return py::none();
                     }
                     return py::cast(std::move(checkpoint));
                 })
            .def("restore_checkpoint",
                 [](SceneBundleRuntime& self, const BundleRuntimeCheckpoint& checkpoint) {
                     py::gil_scoped_release release;
                     return self.RestoreCheckpoint(checkpoint);
                 },
                 py::arg("checkpoint"));
}

} // namespace gobot::python
