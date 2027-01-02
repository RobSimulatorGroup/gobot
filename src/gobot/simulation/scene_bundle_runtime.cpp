/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/simulation/scene_bundle_runtime.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_map>
#include <utility>

#include <Eigen/Geometry>

#include "gobot/physics/physics_sensor_utils.hpp"
#include "gobot/physics/physics_server.hpp"

namespace gobot {
namespace {

bool AllFinite3(const std::array<double, 3>& v) noexcept {
    return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]);
}

bool AllFinite4(const std::array<double, 4>& v) noexcept {
    return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]) && std::isfinite(v[3]);
}

Affine3 PoseDescriptorToAffine3(const PoseDescriptor& pose) {
    Affine3 tf = Affine3::Identity();
    tf.translation() = Vector3(
            static_cast<RealType>(pose.position_m[0]),
            static_cast<RealType>(pose.position_m[1]),
            static_cast<RealType>(pose.position_m[2]));
    Eigen::Quaterniond q(
            pose.quaternion_wxyz[0],
            pose.quaternion_wxyz[1],
            pose.quaternion_wxyz[2],
            pose.quaternion_wxyz[3]);
    if (q.coeffs().allFinite() && q.norm() > 1.0e-12) {
        q.normalize();
        tf.linear() = q.toRotationMatrix().cast<RealType>();
    }
    return tf;
}

SceneBundleLoadErrorCode MapPhysicsErrorCode(const std::string& code) noexcept {
    if (code == "backend_unavailable") return SceneBundleLoadErrorCode::BackendUnavailable;
    if (code == "model_load_failed") return SceneBundleLoadErrorCode::PhysicsModelLoadFailed;
    if (code == "model_descriptor_mismatch") return SceneBundleLoadErrorCode::ModelDescriptorMismatch;
    if (code == "initial_state_mismatch") return SceneBundleLoadErrorCode::InitialStateMismatch;
    return SceneBundleLoadErrorCode::PhysicsModelLoadFailed;
}

bool ParseSolver(const std::string& value, PhysicsSolverType* out) noexcept {
    if (value == "pgs") { *out = PhysicsSolverType::ProjectedGaussSeidel; return true; }
    if (value == "cg") { *out = PhysicsSolverType::ConjugateGradient; return true; }
    if (value == "newton") { *out = PhysicsSolverType::Newton; return true; }
    return false;
}

bool ParseIntegrator(const std::string& value, PhysicsIntegratorType* out) noexcept {
    if (value == "euler") { *out = PhysicsIntegratorType::Euler; return true; }
    if (value == "rk4") { *out = PhysicsIntegratorType::RungeKutta4; return true; }
    if (value == "implicit") { *out = PhysicsIntegratorType::Implicit; return true; }
    if (value == "implicitfast") { *out = PhysicsIntegratorType::ImplicitFast; return true; }
    return false;
}

bool ParseCone(const std::string& value, PhysicsFrictionConeType* out) noexcept {
    if (value == "pyramidal") { *out = PhysicsFrictionConeType::Pyramidal; return true; }
    if (value == "elliptic") { *out = PhysicsFrictionConeType::Elliptic; return true; }
    return false;
}

bool ParseJacobian(const std::string& value, PhysicsJacobianType* out) noexcept {
    if (value == "dense") { *out = PhysicsJacobianType::Dense; return true; }
    if (value == "sparse") { *out = PhysicsJacobianType::Sparse; return true; }
    if (value == "auto") { *out = PhysicsJacobianType::Auto; return true; }
    return false;
}

bool ParsePoolMode(const std::string& value, DynamicAttachmentPoolMode* out) noexcept {
    if (value == "auto") { *out = DynamicAttachmentPoolMode::Auto; return true; }
    if (value == "disabled") { *out = DynamicAttachmentPoolMode::Disabled; return true; }
    if (value == "explicit") { *out = DynamicAttachmentPoolMode::Explicit; return true; }
    return false;
}

bool ParseShapeType(const std::string& value, PhysicsShapeType* out) noexcept {
    if (value == "box") { *out = PhysicsShapeType::Box; return true; }
    if (value == "sphere") { *out = PhysicsShapeType::Sphere; return true; }
    if (value == "cylinder") { *out = PhysicsShapeType::Cylinder; return true; }
    if (value == "capsule") { *out = PhysicsShapeType::Capsule; return true; }
    if (value == "mesh") { *out = PhysicsShapeType::Mesh; return true; }
    if (value == "plane") { *out = PhysicsShapeType::Plane; return true; }
    return false;
}

bool ParseJointType(const std::string& value, int* out) noexcept {
    if (value == "fixed") { *out = static_cast<int>(JointType::Fixed); return true; }
    if (value == "revolute") { *out = static_cast<int>(JointType::Revolute); return true; }
    if (value == "continuous") { *out = static_cast<int>(JointType::Continuous); return true; }
    if (value == "prismatic") { *out = static_cast<int>(JointType::Prismatic); return true; }
    if (value == "floating") { *out = static_cast<int>(JointType::Floating); return true; }
    return false;
}

bool ParseDriveMode(const std::string& value, int* out) noexcept {
    if (value == "passive") { *out = static_cast<int>(JointDriveMode::Passive); return true; }
    if (value == "effort" || value == "motor") { *out = static_cast<int>(JointDriveMode::Motor); return true; }
    if (value == "position") { *out = static_cast<int>(JointDriveMode::Position); return true; }
    if (value == "velocity") { *out = static_cast<int>(JointDriveMode::Velocity); return true; }
    return false;
}

PhysicsSensorType ParseSensorType(const std::string& value) noexcept {
    if (value == "imu") return PhysicsSensorType::IMU;
    if (value == "angular_momentum") return PhysicsSensorType::AngularMomentum;
    if (value == "contact") return PhysicsSensorType::Contact;
    if (value == "raycast") return PhysicsSensorType::RayCast;
    if (value == "terrain_height") return PhysicsSensorType::TerrainHeight;
    if (value == "height_scanner") return PhysicsSensorType::HeightScanner;
    return PhysicsSensorType::Unknown;
}

RayReductionMode ParseRayReductionMode(const std::string& value) noexcept {
    if (value == "min") return RayReductionMode::Min;
    if (value == "max") return RayReductionMode::Max;
    if (value == "mean") return RayReductionMode::Mean;
    return RayReductionMode::None;
}

RayPatternMode ParseRayPatternMode(const std::string& value) noexcept {
    if (value == "grid") return RayPatternMode::Grid;
    return RayPatternMode::Custom;
}

RayAlignmentMode ParseRayAlignmentMode(const std::string& value) noexcept {
    if (value == "base") return RayAlignmentMode::Base;
    if (value == "yaw") return RayAlignmentMode::Yaw;
    return RayAlignmentMode::World;
}

const char* SensorTimingDomainToString(PhysicsSensorTimingDomain domain) noexcept {
    switch (domain) {
        case PhysicsSensorTimingDomain::CurrentState: return "current_state";
        case PhysicsSensorTimingDomain::CompletedStepInterval: return "completed_step_interval";
        case PhysicsSensorTimingDomain::MixedStateAndStepDynamics: return "mixed_state_and_step_dynamics";
    }
    return "current_state";
}

struct BuiltSensorCompletenessRecord {
    bool is_loose{false};
    std::size_t robot_index{0};
    std::size_t sensor_index{0};
    bool incomplete{false};
    std::string diagnostic;
};

PhysicsMaterialSnapshot BuildMaterialSnapshot(const PhysicsMaterialDescriptor& src) {
    PhysicsMaterialSnapshot dst;
    dst.sliding_friction = static_cast<RealType>(src.sliding_friction);
    dst.torsional_friction = static_cast<RealType>(src.torsional_friction);
    dst.rolling_friction = static_cast<RealType>(src.rolling_friction);
    dst.restitution = static_cast<RealType>(src.restitution);
    dst.contact_compliance = static_cast<RealType>(src.contact_compliance);
    dst.contact_damping = static_cast<RealType>(src.contact_damping);
    dst.contact_friction_mode = src.contact_friction_mode;
    dst.contact_priority = src.contact_priority;
    dst.contact_impedance = {
            static_cast<RealType>(src.contact_impedance[0]),
            static_cast<RealType>(src.contact_impedance[1]),
            static_cast<RealType>(src.contact_impedance[2]),
            static_cast<RealType>(src.contact_impedance[3]),
            static_cast<RealType>(src.contact_impedance[4])};
    return dst;
}

bool BuildShapeSnapshot(const CollisionShapeDescriptor& src,
                        PhysicsShapeSnapshot* out,
                        std::string* out_error) {
    PhysicsShapeType shape_type = PhysicsShapeType::Unknown;
    if (!ParseShapeType(src.type, &shape_type)) {
        if (out_error) {
            *out_error = "Unsupported collision shape type '" + src.type + "' on '" + src.identity.scene_path + "'.";
        }
        return false;
    }
    PhysicsShapeSnapshot dst;
    dst.name = src.identity.name;
    dst.scene_path = src.identity.scene_path;
    dst.stable_id = src.identity.stable_id;
    dst.type = shape_type;
    dst.convex = src.convex;
    dst.global_transform = PoseDescriptorToAffine3(src.world_pose);
    dst.box_size = Vector3(
            static_cast<RealType>(src.box_size_m[0]),
            static_cast<RealType>(src.box_size_m[1]),
            static_cast<RealType>(src.box_size_m[2]));
    dst.radius = static_cast<RealType>(src.radius_m);
    dst.height = static_cast<RealType>(src.height_m);
    dst.material = BuildMaterialSnapshot(src.material);
    dst.collision_layer = src.collision_layer;
    dst.collision_mask = src.collision_mask;
    dst.contact_offset = static_cast<RealType>(src.contact_offset_m);
    dst.rest_offset = static_cast<RealType>(src.rest_offset_m);
    dst.disabled = src.disabled;
    *out = std::move(dst);
    return true;
}

bool BuildPhysicsSettingsFromDescriptor(const PhysicsSettingsDescriptor& ps,
                                        PhysicsWorldSettings* out,
                                        std::string* out_error) {
    if (out == nullptr) {
        if (out_error) *out_error = "Output PhysicsWorldSettings pointer must not be null.";
        return false;
    }
    if (!AllFinite3(ps.gravity_mps2) || !std::isfinite(ps.fixed_time_step_s) || ps.fixed_time_step_s <= 0.0) {
        if (out_error) *out_error = "Descriptor physics_settings contains invalid gravity or fixed_time_step_s.";
        return false;
    }

    PhysicsWorldSettings settings;
    settings.gravity = Vector3(
            static_cast<RealType>(ps.gravity_mps2[0]),
            static_cast<RealType>(ps.gravity_mps2[1]),
            static_cast<RealType>(ps.gravity_mps2[2]));
    settings.fixed_time_step = static_cast<RealType>(ps.fixed_time_step_s);

    // Historical v1 note: default_joint_effort_limit / default_joint_velocity_limit are
    // preserved verbatim in the descriptor for round-trip compatibility and must NEVER be
    // interpreted as joint effort/velocity clamps.
    settings.default_joint_gains.position_stiffness = static_cast<RealType>(ps.default_joint_stiffness);
    settings.default_joint_gains.velocity_damping = static_cast<RealType>(ps.default_joint_damping);
    settings.default_joint_gains.integral_gain = RealType{0.0};
    settings.default_joint_gains.integral_limit = RealType{0.0};

    if (!ParseSolver(ps.solver, &settings.mujoco_solver.solver)) {
        if (out_error) *out_error = "Unsupported descriptor physics solver '" + ps.solver + "'.";
        return false;
    }
    if (!ParseIntegrator(ps.integrator, &settings.mujoco_solver.integrator)) {
        if (out_error) *out_error = "Unsupported descriptor physics integrator '" + ps.integrator + "'.";
        return false;
    }
    if (!ParseCone(ps.cone, &settings.mujoco_solver.cone)) {
        if (out_error) *out_error = "Unsupported descriptor friction cone '" + ps.cone + "'.";
        return false;
    }
    if (!ParseJacobian(ps.jacobian, &settings.mujoco_solver.jacobian)) {
        if (out_error) *out_error = "Unsupported descriptor jacobian mode '" + ps.jacobian + "'.";
        return false;
    }
    settings.mujoco_solver.iterations = ps.iterations;
    settings.mujoco_solver.line_search_iterations = ps.line_search_iterations;
    settings.mujoco_solver.no_slip_iterations = ps.no_slip_iterations;
    settings.mujoco_solver.convex_collision_iterations = ps.convex_collision_iterations;
    settings.mujoco_solver.tolerance = static_cast<RealType>(ps.tolerance);
    settings.mujoco_solver.line_search_tolerance = static_cast<RealType>(ps.line_search_tolerance);
    settings.mujoco_solver.no_slip_tolerance = static_cast<RealType>(ps.no_slip_tolerance);
    settings.mujoco_solver.convex_collision_tolerance = static_cast<RealType>(ps.convex_collision_tolerance);
    settings.mujoco_solver.impedance_ratio = static_cast<RealType>(ps.impedance_ratio);
    settings.mujoco_solver.enable_multiccd = ps.enable_multiccd;
    settings.mujoco_solver.disable_nativeccd = ps.disable_nativeccd;
    settings.mujoco_solver.disable_gravity = ps.disable_gravity;
    settings.mujoco_solver.enable_sleep = ps.enable_sleep;
    settings.mujoco_solver.enable_contact_override = ps.enable_contact_override;
    settings.mujoco_solver.override_margin = static_cast<RealType>(ps.override_margin);
    settings.mujoco_solver.override_solref = {
            static_cast<RealType>(ps.override_solref[0]),
            static_cast<RealType>(ps.override_solref[1])};
    settings.mujoco_solver.override_solimp = {
            static_cast<RealType>(ps.override_solimp[0]),
            static_cast<RealType>(ps.override_solimp[1]),
            static_cast<RealType>(ps.override_solimp[2]),
            static_cast<RealType>(ps.override_solimp[3]),
            static_cast<RealType>(ps.override_solimp[4])};
    settings.mujoco_solver.override_friction = {
            static_cast<RealType>(ps.override_friction[0]),
            static_cast<RealType>(ps.override_friction[1]),
            static_cast<RealType>(ps.override_friction[2]),
            static_cast<RealType>(ps.override_friction[3]),
            static_cast<RealType>(ps.override_friction[4])};
    settings.mujoco_solver.memory_size_mb = ps.memory_size_mb;

    if (!ParsePoolMode(ps.dynamic_attachment_pool_mode, &settings.dynamic_attachment_pool.mode)) {
        if (out_error) {
            *out_error = "Unsupported descriptor dynamic attachment pool mode '" +
                         ps.dynamic_attachment_pool_mode + "'.";
        }
        return false;
    }
    settings.dynamic_attachment_pool.weld_slot_capacity =
            static_cast<std::size_t>(ps.dynamic_attachment_weld_slot_capacity);
    settings.dynamic_attachment_pool.connect_slot_capacity =
            static_cast<std::size_t>(ps.dynamic_attachment_connect_slot_capacity);

    if (!ValidatePhysicsWorldSettings(settings, out_error)) {
        return false;
    }
    *out = std::move(settings);
    return true;
}

bool BuildPhysicsSnapshotFromDescriptor(const ReadOnlySceneDescriptor& desc,
                                        PhysicsSceneSnapshot* out,
                                        std::vector<BuiltSensorCompletenessRecord>* out_sensor_completeness,
                                        std::vector<std::string>* out_sensor_diagnostics,
                                        std::string* out_error) {
    if (out == nullptr) {
        if (out_error) *out_error = "Output PhysicsSceneSnapshot pointer must not be null.";
        return false;
    }
    if (out_sensor_completeness != nullptr) {
        out_sensor_completeness->clear();
    }
    if (out_sensor_diagnostics != nullptr) {
        out_sensor_diagnostics->clear();
    }
    PhysicsSceneSnapshot snap;
    snap.scene_name = "verified_scene_bundle";
    if (desc.compiled_physics_artifact.has_value()) {
        snap.required_dynamic_weld_slots =
                static_cast<std::size_t>(desc.compiled_physics_artifact->dynamic_weld_slot_count);
        snap.required_dynamic_connect_slots =
                static_cast<std::size_t>(desc.compiled_physics_artifact->dynamic_connect_slot_count);
    } else {
        snap.required_dynamic_weld_slots =
                static_cast<std::size_t>(desc.physics_settings.resolved_dynamic_weld_slots);
        snap.required_dynamic_connect_slots =
                static_cast<std::size_t>(desc.physics_settings.resolved_dynamic_connect_slots);
    }

    snap.robots.reserve(desc.robots.size());
    std::size_t sensor_scene_order = 0;
    for (const RobotDescriptor& src_r : desc.robots) {
        PhysicsRobotSnapshot r;
        r.name = src_r.identity.name;
        r.scene_path = src_r.identity.scene_path;
        r.stable_id = src_r.identity.stable_id;
        r.standalone_rigid_body = src_r.standalone_rigid_body;
        r.global_transform = PoseDescriptorToAffine3(src_r.world_pose);
        r.collision_exclusions = src_r.collision_exclusions;

        r.links.reserve(src_r.links.size());
        for (const LinkDescriptor& src_l : src_r.links) {
            PhysicsLinkSnapshot l;
            l.name = src_l.identity.name;
            l.scene_path = src_l.identity.scene_path;
            l.stable_id = src_l.identity.stable_id;
            l.role = (src_l.role == "virtual_root") ? PhysicsLinkRole::VirtualRoot : PhysicsLinkRole::Physical;
            l.authored_role = l.role;
            l.has_inertial = src_l.inertial.has_inertial;
            l.local_transform = PoseDescriptorToAffine3(src_l.local_pose);
            l.global_transform = PoseDescriptorToAffine3(src_l.world_pose);
            l.mass = static_cast<RealType>(src_l.inertial.mass_kg);
            l.center_of_mass = Vector3(
                    static_cast<RealType>(src_l.inertial.com_m[0]),
                    static_cast<RealType>(src_l.inertial.com_m[1]),
                    static_cast<RealType>(src_l.inertial.com_m[2]));
            {
                Eigen::Quaterniond iq(
                        src_l.inertial.inertia_quat_wxyz[0],
                        src_l.inertial.inertia_quat_wxyz[1],
                        src_l.inertial.inertia_quat_wxyz[2],
                        src_l.inertial.inertia_quat_wxyz[3]);
                if (iq.coeffs().allFinite() && iq.norm() > 1.0e-12) {
                    iq.normalize();
                    l.inertia_orientation = Quaternion(
                            static_cast<RealType>(iq.w()),
                            static_cast<RealType>(iq.x()),
                            static_cast<RealType>(iq.y()),
                            static_cast<RealType>(iq.z()));
                }
            }
            l.inertia_diagonal = Vector3(
                    static_cast<RealType>(src_l.inertial.diagonal[0]),
                    static_cast<RealType>(src_l.inertial.diagonal[1]),
                    static_cast<RealType>(src_l.inertial.diagonal[2]));
            l.inertia_off_diagonal = Vector3(
                    static_cast<RealType>(src_l.inertial.off_diagonal[0]),
                    static_cast<RealType>(src_l.inertial.off_diagonal[1]),
                    static_cast<RealType>(src_l.inertial.off_diagonal[2]));
            l.gravity_compensation = static_cast<RealType>(src_l.inertial.gravity_compensation);
            l.initial_linear_velocity = Vector3(
                    static_cast<RealType>(src_l.initial_linear_velocity_world_mps[0]),
                    static_cast<RealType>(src_l.initial_linear_velocity_world_mps[1]),
                    static_cast<RealType>(src_l.initial_linear_velocity_world_mps[2]));
            l.initial_angular_velocity = Vector3(
                    static_cast<RealType>(src_l.initial_angular_velocity_world_radps[0]),
                    static_cast<RealType>(src_l.initial_angular_velocity_world_radps[1]),
                    static_cast<RealType>(src_l.initial_angular_velocity_world_radps[2]));

            l.collision_shapes.reserve(src_l.collision_shapes.size());
            for (const CollisionShapeDescriptor& src_sh : src_l.collision_shapes) {
                PhysicsShapeSnapshot sh;
                if (!BuildShapeSnapshot(src_sh, &sh, out_error)) {
                    return false;
                }
                l.collision_shapes.push_back(std::move(sh));
                ++snap.total_collision_shape_count;
            }
            r.links.push_back(std::move(l));
            ++snap.total_link_count;
        }

        r.joints.reserve(src_r.joints.size());
        for (const JointDescriptor& src_j : src_r.joints) {
            int jtype = 0;
            if (!ParseJointType(src_j.joint_type, &jtype)) {
                if (out_error) {
                    *out_error = "Unsupported joint type '" + src_j.joint_type + "' on '" +
                                 src_r.identity.name + "::" + src_j.identity.name + "'.";
                }
                return false;
            }
            int dmode = 0;
            if (!ParseDriveMode(src_j.actuator.drive_mode, &dmode)) {
                if (out_error) {
                    *out_error = "Unsupported drive mode '" + src_j.actuator.drive_mode + "' on '" +
                                 src_r.identity.name + "::" + src_j.identity.name + "'.";
                }
                return false;
            }

            PhysicsJointSnapshot j;
            j.name = src_j.identity.name;
            j.scene_path = src_j.identity.scene_path;
            j.stable_id = src_j.identity.stable_id;
            j.parent_link = src_j.parent_link;
            j.child_link = src_j.child_link;
            j.local_transform = PoseDescriptorToAffine3(src_j.local_pose);
            j.global_transform = PoseDescriptorToAffine3(src_j.world_pose);
            j.axis = Vector3(
                    static_cast<RealType>(src_j.axis[0]),
                    static_cast<RealType>(src_j.axis[1]),
                    static_cast<RealType>(src_j.axis[2]));
            j.lower_limit = static_cast<RealType>(src_j.limits.lower);
            j.upper_limit = static_cast<RealType>(src_j.limits.upper);
            j.effort_limit = static_cast<RealType>(src_j.limits.effort);
            j.velocity_limit = static_cast<RealType>(src_j.limits.velocity);
            j.limit_stiffness = static_cast<RealType>(src_j.limits.stiffness);
            j.limit_damping = static_cast<RealType>(src_j.limits.damping);
            j.limit_compliance = static_cast<RealType>(src_j.limits.compliance);
            j.limit_damping_ratio = static_cast<RealType>(src_j.limits.damping_ratio);
            j.limit_impedance = {
                    static_cast<RealType>(src_j.limits.impedance[0]),
                    static_cast<RealType>(src_j.limits.impedance[1]),
                    static_cast<RealType>(src_j.limits.impedance[2]),
                    static_cast<RealType>(src_j.limits.impedance[3]),
                    static_cast<RealType>(src_j.limits.impedance[4])};

            j.damping = static_cast<RealType>(src_j.dynamics.damping);
            j.armature = static_cast<RealType>(src_j.dynamics.armature);
            j.friction_loss = static_cast<RealType>(src_j.dynamics.friction_loss);

            j.joint_reference_position = static_cast<RealType>(src_j.state_separation.reference_position);
            j.joint_position = static_cast<RealType>(src_j.state_separation.initial_position);
            j.has_authored_initial_position = src_j.state_separation.has_authored_initial_position;
            j.initial_position = static_cast<RealType>(
                    src_j.state_separation.has_authored_initial_position
                            ? src_j.state_separation.authored_initial_position
                            : src_j.state_separation.initial_position);
            j.initial_velocity = static_cast<RealType>(src_j.state_separation.initial_velocity);

            j.joint_type = jtype;
            j.drive_mode = dmode;
            j.drive_stiffness = static_cast<RealType>(src_j.actuator.stiffness);
            j.drive_damping = static_cast<RealType>(src_j.actuator.damping);
            j.control_lower_limit = static_cast<RealType>(src_j.actuator.control_lower_limit);
            j.control_upper_limit = static_cast<RealType>(src_j.actuator.control_upper_limit);
            j.force_lower_limit = static_cast<RealType>(src_j.actuator.force_lower_limit);
            j.force_upper_limit = static_cast<RealType>(src_j.actuator.force_upper_limit);
            j.gear = {
                    static_cast<RealType>(src_j.actuator.gear[0]),
                    static_cast<RealType>(src_j.actuator.gear[1]),
                    static_cast<RealType>(src_j.actuator.gear[2]),
                    static_cast<RealType>(src_j.actuator.gear[3]),
                    static_cast<RealType>(src_j.actuator.gear[4]),
                    static_cast<RealType>(src_j.actuator.gear[5])};
            j.affine_actuator_enabled = src_j.actuator.affine_enabled;
            j.affine_actuator_control_gain = static_cast<RealType>(src_j.actuator.affine_control_gain);
            j.affine_actuator_force_offset = static_cast<RealType>(src_j.actuator.affine_force_offset);
            j.affine_actuator_position_gain = static_cast<RealType>(src_j.actuator.affine_position_gain);
            j.affine_actuator_velocity_gain = static_cast<RealType>(src_j.actuator.affine_velocity_gain);
            j.affine_actuator_inherit_range = static_cast<RealType>(src_j.actuator.affine_inherit_range);
            j.actuator_model.command_delay_steps =
                    src_j.actuator.command_delay_steps > 0
                            ? static_cast<std::uint32_t>(src_j.actuator.command_delay_steps)
                            : 0U;
            j.actuator_model.command_deadband = static_cast<RealType>(src_j.actuator.command_deadband);
            j.actuator_model.command_slew_rate = static_cast<RealType>(src_j.actuator.command_slew_rate);
            j.actuator_model.strength_scale = static_cast<RealType>(src_j.actuator.strength_scale);
            j.actuator_model.motor_velocity_limit = static_cast<RealType>(src_j.actuator.motor_velocity_limit);
            j.actuator_model.motor_stall_effort = static_cast<RealType>(src_j.actuator.motor_stall_effort);

            if (src_j.mimic.has_value()) {
                j.mimic_joint = src_j.mimic->mimic_joint;
                j.mimic_multiplier = static_cast<RealType>(src_j.mimic->multiplier);
                j.mimic_offset = static_cast<RealType>(src_j.mimic->offset);
                j.mimic_stiffness = static_cast<RealType>(src_j.mimic->stiffness);
                j.mimic_damping = static_cast<RealType>(src_j.mimic->damping);
                j.mimic_compliance = static_cast<RealType>(src_j.mimic->compliance);
                j.mimic_damping_ratio = static_cast<RealType>(src_j.mimic->damping_ratio);
                j.mimic_impedance = {
                        static_cast<RealType>(src_j.mimic->impedance[0]),
                        static_cast<RealType>(src_j.mimic->impedance[1]),
                        static_cast<RealType>(src_j.mimic->impedance[2]),
                        static_cast<RealType>(src_j.mimic->impedance[3]),
                        static_cast<RealType>(src_j.mimic->impedance[4])};
            }
            r.joints.push_back(std::move(j));
            ++snap.total_joint_count;
        }

        r.attachment_pads.reserve(src_r.attachment_pads.size());
        for (const AttachmentPadDescriptor& src_p : src_r.attachment_pads) {
            PhysicsAttachmentPadSnapshot p;
            p.name = src_p.identity.name;
            p.scene_path = src_p.identity.scene_path;
            p.stable_id = src_p.identity.stable_id;
            p.robot_name = src_r.identity.name;
            p.link_name = src_p.host_link_name;
            p.local_transform = PoseDescriptorToAffine3(src_p.local_pose);
            p.global_transform = PoseDescriptorToAffine3(src_p.world_pose);
            p.enabled = src_p.enabled;
            if (src_p.mechanism == "vacuum") {
                p.mechanism = AttachmentPadMechanism::Vacuum;
            } else if (src_p.mechanism == "magnetic") {
                p.mechanism = AttachmentPadMechanism::Magnetic;
            } else {
                if (out_error) {
                    *out_error = "Unsupported attachment pad mechanism '" + src_p.mechanism + "' on '" +
                                 src_p.identity.scene_path + "'.";
                }
                return false;
            }
            if (src_p.constraint_type == "weld") {
                p.constraint_type = DynamicAttachmentType::Weld;
            } else if (src_p.constraint_type == "connect") {
                p.constraint_type = DynamicAttachmentType::Connect;
            } else {
                if (out_error) {
                    *out_error = "Unsupported attachment pad constraint_type '" + src_p.constraint_type + "' on '" +
                                 src_p.identity.scene_path + "'.";
                }
                return false;
            }
            p.pad_normal = Vector3d(
                    src_p.pad_normal_local[0],
                    src_p.pad_normal_local[1],
                    src_p.pad_normal_local[2]);
            p.pad_radius = src_p.pad_radius_m;
            p.contact_point_offsets.clear();
            p.contact_point_offsets.reserve(src_p.contact_point_offsets_m.size());
            for (const auto& pt : src_p.contact_point_offsets_m) {
                p.contact_point_offsets.emplace_back(pt[0], pt[1], pt[2]);
            }
            p.engagement_distance = src_p.engagement_distance_m;
            p.max_alignment_angle_deg = src_p.max_alignment_angle_deg;
            p.min_engaged_points = src_p.min_engaged_points;
            p.max_normal_tension_n = src_p.overload_limits.max_normal_tension_n;
            p.max_tangential_shear_n = src_p.overload_limits.max_tangential_shear_n;
            p.max_total_force_n = src_p.overload_limits.max_total_force_n;
            p.max_peel_moment_nm = src_p.overload_limits.max_peel_moment_nm;
            p.max_twist_moment_nm = src_p.overload_limits.max_twist_moment_nm;
            p.max_total_torque_nm = src_p.overload_limits.max_total_torque_nm;
            p.overload_break_time_s = src_p.overload_limits.overload_break_time_s;
            p.compliance.solref = src_p.compliance.solref;
            p.compliance.solimp = src_p.compliance.solimp;
            p.compliance.torquescale = src_p.compliance.torquescale;
            p.visualize_debug = false;
            r.attachment_pads.push_back(std::move(p));
            ++snap.total_attachment_pad_count;
        }

        auto build_sensor_snapshot = [&](const SensorDescriptor& src_s,
                                         bool is_loose,
                                         std::size_t robot_idx,
                                         std::size_t sensor_idx) -> PhysicsSensorSnapshot {
            PhysicsSensorSnapshot s;
            s.scene_order = sensor_scene_order++;
            s.type = ParseSensorType(src_s.type);
            s.name = src_s.identity.name;
            s.scene_path = src_s.identity.scene_path;
            s.stable_id = src_s.identity.stable_id;
            s.link_name = is_loose ? std::string{} : src_s.link_name;
            s.local_transform = PoseDescriptorToAffine3(src_s.local_pose);
            s.global_transform = PoseDescriptorToAffine3(src_s.world_pose);
            s.enabled = src_s.enabled;
            s.sensor_period = static_cast<RealType>(src_s.sensor_period_s);
            s.noise_stddev = static_cast<RealType>(src_s.noise_stddev);
            s.has_noise_model = src_s.has_noise_model;
            s.visualize_debug = false;

            const std::string sensor_label =
                    !src_s.identity.scene_path.empty() ? src_s.identity.scene_path : src_s.identity.name;
            std::string incomplete_diag;
            if (src_s.enabled) {
                if (src_s.has_noise_model && !src_s.noise_model.has_value()) {
                    incomplete_diag = "Legacy v1 bundle sensor '" + sensor_label +
                                      "' declares has_noise_model=true but omits noise_model parameters.";
                } else if (IsRaycastPhysicsSensorType(s.type) && !src_s.raycast.has_value()) {
                    incomplete_diag = "Legacy v1 bundle raycast sensor '" + sensor_label + "' (type='" +
                                      src_s.type + "') omits raycast parameters (sample_offsets/direction/max_distance).";
                } else if (s.type == PhysicsSensorType::Contact && !src_s.contact.has_value()) {
                    incomplete_diag = "Legacy v1 bundle contact sensor '" + sensor_label +
                                      "' omits contact parameters (radius_m/min_threshold_n/max_threshold_n).";
                } else if (s.type == PhysicsSensorType::Unknown) {
                    incomplete_diag = "Bundle sensor '" + sensor_label +
                                      "' has unsupported headless sensor type '" + src_s.type + "'.";
                }
            }

            if (src_s.noise_model.has_value()) {
                const SensorNoiseModelDescriptor& nm = *src_s.noise_model;
                s.noise_stddev = static_cast<RealType>(nm.white_noise_stddev);
                s.noise_bias_mean = static_cast<RealType>(nm.bias_mean);
                s.noise_bias_stddev = static_cast<RealType>(nm.bias_stddev);
                s.noise_random_walk_stddev = static_cast<RealType>(nm.random_walk_stddev);
                s.noise_quantization_step = static_cast<RealType>(nm.quantization_step);
                s.noise_clip_min = nm.clip_min.has_value()
                                           ? static_cast<RealType>(*nm.clip_min)
                                           : -std::numeric_limits<RealType>::infinity();
                s.noise_clip_max = nm.clip_max.has_value()
                                           ? static_cast<RealType>(*nm.clip_max)
                                           : std::numeric_limits<RealType>::infinity();
                s.noise_seed_offset = nm.seed_offset;
            }
            if (src_s.contact.has_value()) {
                s.radius = static_cast<RealType>(src_s.contact->radius_m);
                s.min_threshold = static_cast<RealType>(src_s.contact->min_threshold_n);
                s.max_threshold = static_cast<RealType>(src_s.contact->max_threshold_n);
            }
            if (src_s.raycast.has_value()) {
                const RaycastSensorDescriptor& rc = *src_s.raycast;
                s.sample_offsets.reserve(rc.sample_offsets_m.size());
                for (const auto& pt : rc.sample_offsets_m) {
                    s.sample_offsets.emplace_back(
                            static_cast<RealType>(pt[0]),
                            static_cast<RealType>(pt[1]),
                            static_cast<RealType>(pt[2]));
                }
                s.ray_direction = Vector3(
                        static_cast<RealType>(rc.ray_direction[0]),
                        static_cast<RealType>(rc.ray_direction[1]),
                        static_cast<RealType>(rc.ray_direction[2]));
                s.ray_direction_world_space = rc.ray_direction_world_space;
                s.max_distance = static_cast<RealType>(rc.max_distance_m);
                s.reduction_mode = ParseRayReductionMode(rc.reduction_mode);
                s.pattern_mode = ParseRayPatternMode(rc.pattern_mode);
                s.grid_size = Vector2(
                        static_cast<RealType>(rc.grid_size_m[0]),
                        static_cast<RealType>(rc.grid_size_m[1]));
                s.grid_resolution = static_cast<RealType>(rc.grid_resolution_m);
                s.ray_alignment = ParseRayAlignmentMode(rc.ray_alignment);
            }

            if (!incomplete_diag.empty()) {
                // Fail closed on unrecoverable legacy v1 sensors: keep metadata but clear channels
                // and sample offsets so MuJoCoPhysicsWorld never binds or samples fabricated readings.
                s.channel_names.clear();
                s.sample_offsets.clear();
                if (out_sensor_completeness != nullptr) {
                    out_sensor_completeness->push_back({is_loose, robot_idx, sensor_idx, true, incomplete_diag});
                }
                if (out_sensor_diagnostics != nullptr) {
                    out_sensor_diagnostics->push_back(incomplete_diag);
                }
            } else {
                s.channel_names = !src_s.channel_names.empty()
                                          ? src_s.channel_names
                                          : ResolvePhysicsSensorChannelNames(s);
                if (out_sensor_completeness != nullptr) {
                    out_sensor_completeness->push_back({is_loose, robot_idx, sensor_idx, false, {}});
                }
            }
            return s;
        };

        const std::size_t current_robot_index = snap.robots.size();
        r.sensors.reserve(src_r.sensors.size());
        for (std::size_t si = 0; si < src_r.sensors.size(); ++si) {
            r.sensors.push_back(build_sensor_snapshot(src_r.sensors[si], false, current_robot_index, si));
            ++snap.total_sensor_count;
        }

        snap.robots.push_back(std::move(r));
    }

    // Loose (world-attached) sensors
    snap.loose_sensors.reserve(desc.loose_sensors.size());
    for (std::size_t si = 0; si < desc.loose_sensors.size(); ++si) {
        const SensorDescriptor& src_s = desc.loose_sensors[si];
        PhysicsSensorSnapshot s;
        s.scene_order = sensor_scene_order++;
        s.type = ParseSensorType(src_s.type);
        s.name = src_s.identity.name;
        s.scene_path = src_s.identity.scene_path;
        s.stable_id = src_s.identity.stable_id;
        s.link_name.clear();
        s.local_transform = PoseDescriptorToAffine3(src_s.local_pose);
        s.global_transform = PoseDescriptorToAffine3(src_s.world_pose);
        s.enabled = src_s.enabled;
        s.sensor_period = static_cast<RealType>(src_s.sensor_period_s);
        s.noise_stddev = static_cast<RealType>(src_s.noise_stddev);
        s.has_noise_model = src_s.has_noise_model;
        s.visualize_debug = false;

        const std::string sensor_label =
                !src_s.identity.scene_path.empty() ? src_s.identity.scene_path : src_s.identity.name;
        std::string incomplete_diag;
        if (src_s.enabled) {
            if (src_s.has_noise_model && !src_s.noise_model.has_value()) {
                incomplete_diag = "Legacy v1 bundle loose sensor '" + sensor_label +
                                  "' declares has_noise_model=true but omits noise_model parameters.";
            } else if (IsRaycastPhysicsSensorType(s.type) && !src_s.raycast.has_value()) {
                incomplete_diag = "Legacy v1 bundle loose raycast sensor '" + sensor_label + "' (type='" +
                                  src_s.type + "') omits raycast parameters.";
            } else if (!IsRaycastPhysicsSensorType(s.type)) {
                incomplete_diag = "Loose sensor '" + sensor_label + "' (type='" + src_s.type +
                                  "') is not supported as a world-attached MuJoCo sensor.";
            }
        }
        if (src_s.noise_model.has_value()) {
            const SensorNoiseModelDescriptor& nm = *src_s.noise_model;
            s.noise_stddev = static_cast<RealType>(nm.white_noise_stddev);
            s.noise_bias_mean = static_cast<RealType>(nm.bias_mean);
            s.noise_bias_stddev = static_cast<RealType>(nm.bias_stddev);
            s.noise_random_walk_stddev = static_cast<RealType>(nm.random_walk_stddev);
            s.noise_quantization_step = static_cast<RealType>(nm.quantization_step);
            s.noise_clip_min = nm.clip_min.has_value()
                                       ? static_cast<RealType>(*nm.clip_min)
                                       : -std::numeric_limits<RealType>::infinity();
            s.noise_clip_max = nm.clip_max.has_value()
                                       ? static_cast<RealType>(*nm.clip_max)
                                       : std::numeric_limits<RealType>::infinity();
            s.noise_seed_offset = nm.seed_offset;
        }
        if (src_s.raycast.has_value()) {
            const RaycastSensorDescriptor& rc = *src_s.raycast;
            s.sample_offsets.reserve(rc.sample_offsets_m.size());
            for (const auto& pt : rc.sample_offsets_m) {
                s.sample_offsets.emplace_back(
                        static_cast<RealType>(pt[0]),
                        static_cast<RealType>(pt[1]),
                        static_cast<RealType>(pt[2]));
            }
            s.ray_direction = Vector3(
                    static_cast<RealType>(rc.ray_direction[0]),
                    static_cast<RealType>(rc.ray_direction[1]),
                    static_cast<RealType>(rc.ray_direction[2]));
            s.ray_direction_world_space = rc.ray_direction_world_space;
            s.max_distance = static_cast<RealType>(rc.max_distance_m);
            s.reduction_mode = ParseRayReductionMode(rc.reduction_mode);
            s.pattern_mode = ParseRayPatternMode(rc.pattern_mode);
            s.grid_size = Vector2(
                    static_cast<RealType>(rc.grid_size_m[0]),
                    static_cast<RealType>(rc.grid_size_m[1]));
            s.grid_resolution = static_cast<RealType>(rc.grid_resolution_m);
            s.ray_alignment = ParseRayAlignmentMode(rc.ray_alignment);
        }
        if (!incomplete_diag.empty()) {
            s.channel_names.clear();
            s.sample_offsets.clear();
            if (out_sensor_completeness != nullptr) {
                out_sensor_completeness->push_back({true, 0, si, true, incomplete_diag});
            }
            if (out_sensor_diagnostics != nullptr) {
                out_sensor_diagnostics->push_back(incomplete_diag);
            }
        } else {
            s.channel_names = !src_s.channel_names.empty()
                                      ? src_s.channel_names
                                      : ResolvePhysicsSensorChannelNames(s);
            if (out_sensor_completeness != nullptr) {
                out_sensor_completeness->push_back({true, 0, si, false, {}});
            }
        }
        snap.loose_sensors.push_back(std::move(s));
        ++snap.total_sensor_count;
    }

    snap.loose_collision_shapes.reserve(desc.loose_collision_shapes.size());
    for (const CollisionShapeDescriptor& src_sh : desc.loose_collision_shapes) {
        PhysicsShapeSnapshot sh;
        if (!BuildShapeSnapshot(src_sh, &sh, out_error)) {
            return false;
        }
        snap.loose_collision_shapes.push_back(std::move(sh));
        ++snap.total_collision_shape_count;
    }

    snap.terrains.reserve(desc.terrains.size());
    for (const TerrainDescriptor& src_t : desc.terrains) {
        PhysicsTerrainSnapshot t;
        t.name = src_t.identity.name;
        t.scene_path = src_t.identity.scene_path;
        t.stable_id = src_t.identity.stable_id;
        t.material = BuildMaterialSnapshot(src_t.material);
        t.collision_layer = src_t.collision_layer;
        t.collision_mask = src_t.collision_mask;
        t.contact_offset = static_cast<RealType>(src_t.contact_offset_m);
        t.rest_offset = static_cast<RealType>(src_t.rest_offset_m);
        t.boxes.reserve(src_t.boxes.size());
        for (const TerrainBoxDescriptor& src_b : src_t.boxes) {
            PhysicsTerrainBoxSnapshot b;
            b.global_transform = PoseDescriptorToAffine3(src_b.world_pose);
            b.size = Vector3(
                    static_cast<RealType>(src_b.size_m[0]),
                    static_cast<RealType>(src_b.size_m[1]),
                    static_cast<RealType>(src_b.size_m[2]));
            t.boxes.push_back(std::move(b));
        }
        // Preserve terrain heightfield & mesh-patch counts so shape bindings match
        // the already-compiled geoms in compiled_model.xml for contact reporting.
        t.heightfields.resize(static_cast<std::size_t>(src_t.heightfield_count));
        t.mesh_patches.resize(static_cast<std::size_t>(src_t.mesh_patch_count));
        snap.terrains.push_back(std::move(t));
        ++snap.total_terrain_count;
    }

    *out = std::move(snap);
    return true;
}

std::array<double, 3> ToDouble3(const Vector3& v) noexcept {
    return {
            static_cast<double>(v.x()),
            static_cast<double>(v.y()),
            static_cast<double>(v.z())};
}

} // namespace

SceneBundleRuntime::~SceneBundleRuntime() {
    Unload();
}

SceneBundleRuntimeLoadResult SceneBundleRuntime::Load(
        const std::string& bundle_dir,
        const SceneBundleRuntimeLoadOptions& options) {
    SceneBundleRuntimeLoadResult result;
    auto fail = [&](SceneBundleLoadErrorCode code, std::string message) {
        last_error_ = message;
        result.ok = false;
        result.error_code = code;
        result.error = std::move(message);
        return result;
    };

    if (options.default_max_sub_steps <= 0) {
        return fail(SceneBundleLoadErrorCode::InvalidArgument,
                    "default_max_sub_steps must be positive.");
    }

    // 1. Single-pass cryptographic & schema verification of bundle on disk into memory.
    //    Physics VFS verification happens once below when constructing the live world so we
    //    never invoke mj_loadXML twice and never re-read any file from disk.
    SceneBundleLoadOptions reader_opts;
    reader_opts.allow_f32_preview = options.allow_f32_preview;
    reader_opts.require_compiled_physics_artifact = true;
    reader_opts.verify_physics_model_and_initial_state = false;
    reader_opts.keyframe_tolerance = options.keyframe_tolerance;
    reader_opts.progress_callback = options.progress_callback;
    reader_opts.is_cancelled = options.is_cancelled;

    SceneBundleLoadResult loaded = SceneBundleReader::LoadVerified(bundle_dir, reader_opts);
    if (!loaded.ok) {
        return fail(loaded.error_code, std::move(loaded.error));
    }

    // 2. Fail closed when MuJoCo backend is unavailable in this build.
    if (!PhysicsServer::IsBackendAvailable(PhysicsBackendType::MuJoCoCpu)) {
        const PhysicsBackendInfo info = PhysicsServer::GetBackendInfo(PhysicsBackendType::MuJoCoCpu);
        return fail(SceneBundleLoadErrorCode::BackendUnavailable,
                    !info.status.empty()
                            ? info.status
                            : "MuJoCo CPU backend is not compiled into this build.");
    }

    // 3. Build backend-neutral bundle contract, physics settings, and scene snapshot purely from
    //    the already verified in-memory descriptor & XML bytes.
    PhysicsBundleContract contract;
    std::string build_err;
    if (!SceneBundleReader::BuildPhysicsBundleContract(
                loaded.bundle, options.keyframe_tolerance, &contract, &build_err)) {
        return fail(SceneBundleLoadErrorCode::ModelDescriptorMismatch, std::move(build_err));
    }

    PhysicsWorldSettings world_settings;
    if (!BuildPhysicsSettingsFromDescriptor(
                loaded.bundle.descriptor.physics_settings, &world_settings, &build_err)) {
        return fail(SceneBundleLoadErrorCode::ValidationError, std::move(build_err));
    }

    PhysicsSceneSnapshot snapshot;
    std::vector<BuiltSensorCompletenessRecord> built_completeness;
    std::vector<std::string> sensor_diagnostics;
    if (!BuildPhysicsSnapshotFromDescriptor(
                loaded.bundle.descriptor, &snapshot, &built_completeness, &sensor_diagnostics, &build_err)) {
        return fail(SceneBundleLoadErrorCode::ValidationError, std::move(build_err));
    }

    if (options.require_complete_sensor_descriptors && !sensor_diagnostics.empty()) {
        std::string combined = "Strict sensor contract rejected incomplete legacy v1 bundle sensor(s): ";
        for (std::size_t i = 0; i < sensor_diagnostics.size(); ++i) {
            if (i > 0) combined += " | ";
            combined += sensor_diagnostics[i];
        }
        return fail(SceneBundleLoadErrorCode::ValidationError, std::move(combined));
    }

    const double fixed_dt_s = loaded.bundle.descriptor.physics_settings.fixed_time_step_s;
    if (!std::isfinite(fixed_dt_s) || fixed_dt_s <= 0.0) {
        return fail(SceneBundleLoadErrorCode::ValidationError,
                    "Descriptor fixed_time_step_s must be finite and positive.");
    }

    // 4. Create MuJoCoPhysicsWorld and build directly from verified in-memory XML (zero mj_compile()).
    Ref<PhysicsWorld> world = PhysicsServer::CreateWorld(PhysicsBackendType::MuJoCoCpu, world_settings);
    if (!world.IsValid()) {
        return fail(SceneBundleLoadErrorCode::BackendUnavailable,
                    "Failed to create MuJoCo CPU PhysicsWorld instance.");
    }

    PhysicsBundleVerificationReport phys_report;
    if (!world->BuildFromCompiledBundle(std::move(snapshot), contract, &phys_report)) {
        const SceneBundleLoadErrorCode mapped = MapPhysicsErrorCode(phys_report.error_code);
        std::string err = !phys_report.error.empty()
                                  ? phys_report.error
                                  : (!world->GetLastError().empty()
                                             ? world->GetLastError()
                                             : "Failed to build physics world from verified scene bundle.");
        return fail(mapped, std::move(err));
    }

    loaded.bundle.physics_verification = std::move(phys_report);

    // 5. Construct pure-STL SimulationSession wrapping PhysicsWorldExecutor.
    auto executor = std::make_shared<PhysicsWorldExecutor>(world);
    std::unique_ptr<SimulationSession> session;
    try {
        session = std::make_unique<SimulationSession>(executor, 1, fixed_dt_s, 1);
    } catch (const std::exception& error) {
        return fail(SceneBundleLoadErrorCode::ValidationError, error.what());
    }

    // Pre-index attachment pad identities in deterministic snapshot order.
    std::vector<PadIdentityMeta> pad_identities;
    for (const RobotDescriptor& r : loaded.bundle.descriptor.robots) {
        for (const AttachmentPadDescriptor& p : r.attachment_pads) {
            pad_identities.push_back({
                    r.identity.name,
                    p.identity.name,
                    p.identity.stable_id,
                    p.identity.stable_key,
                    p.identity.scene_path});
        }
    }

    std::vector<SensorCompletenessMeta> sensor_completeness;
    sensor_completeness.reserve(built_completeness.size());
    for (BuiltSensorCompletenessRecord& rec : built_completeness) {
        sensor_completeness.push_back({
                rec.is_loose, rec.robot_index, rec.sensor_index, rec.incomplete, std::move(rec.diagnostic)});
    }

    // 6. Commit atomically.
    Unload();
    bundle_ = std::move(loaded.bundle);
    world_ = std::move(world);
    executor_ = std::move(executor);
    session_ = std::move(session);
    pad_identities_ = std::move(pad_identities);
    sensor_completeness_ = std::move(sensor_completeness);
    sensor_diagnostics_ = std::move(sensor_diagnostics);
    fixed_time_step_s_ = fixed_dt_s;
    accumulator_s_ = 0.0;
    default_max_sub_steps_ = options.default_max_sub_steps;
    paused_ = options.start_paused;
    last_error_.clear();

    result.ok = true;
    result.error_code = SceneBundleLoadErrorCode::Ok;
    result.error.clear();
    return result;
}

void SceneBundleRuntime::Unload() {
    if (session_) {
        try {
            session_->Close();
        } catch (...) {
        }
        session_.reset();
    }
    executor_.reset();
    world_.Reset();
    bundle_.reset();
    pad_identities_.clear();
    sensor_completeness_.clear();
    sensor_diagnostics_.clear();
    fixed_time_step_s_ = 0.0;
    accumulator_s_ = 0.0;
    paused_ = true;
    last_error_.clear();
}

bool SceneBundleRuntime::IsLoaded() const noexcept {
    return bundle_.has_value() && world_.IsValid() && session_ != nullptr && !session_->IsClosed();
}

const VerifiedSceneBundle* SceneBundleRuntime::GetBundle() const noexcept {
    return bundle_.has_value() ? &(*bundle_) : nullptr;
}

const ReadOnlySceneDescriptor* SceneBundleRuntime::GetDescriptor() const noexcept {
    return bundle_.has_value() ? &bundle_->descriptor : nullptr;
}

const std::string& SceneBundleRuntime::GetLastError() const noexcept {
    return last_error_;
}

bool SceneBundleRuntime::SetPaused(bool paused) {
    if (!IsLoaded()) {
        last_error_ = "SceneBundleRuntime is not loaded.";
        return false;
    }
    paused_ = paused;
    if (paused_) {
        accumulator_s_ = 0.0;
    }
    return true;
}

bool SceneBundleRuntime::Play() {
    return SetPaused(false);
}

bool SceneBundleRuntime::Pause() {
    return SetPaused(true);
}

bool SceneBundleRuntime::IsPaused() const noexcept {
    return paused_;
}

BundleRuntimeStepResult SceneBundleRuntime::Step(std::uint64_t ticks) {
    BundleRuntimeStepResult out;
    out.paused = paused_;
    if (!IsLoaded()) {
        last_error_ = "SceneBundleRuntime is not loaded.";
        out.state_valid = false;
        out.error = last_error_;
        return out;
    }
    if (ticks == 0) {
        last_error_ = "Step tick count must be positive.";
        out.faulted = IsFaulted();
        out.state_valid = IsStateValid();
        out.error = last_error_;
        return out;
    }
    if (IsFaulted()) {
        accumulator_s_ = 0.0;
        last_error_ = last_error_.empty()
                              ? "Simulation runtime is faulted; call Reset() before stepping."
                              : last_error_;
        out.faulted = true;
        out.state_valid = IsStateValid();
        out.error = last_error_;
        return out;
    }

    accumulator_s_ = 0.0;
    try {
        const SimulationStepResult step_res = session_->Step({ticks});
        const SimulationEnvironmentProgress& progress = step_res.environments.front();
        out.ticks_executed = progress.completed_ticks;
        out.advanced_time_s = progress.advanced_time;
        out.faulted = IsFaulted();
        out.state_valid = progress.state_valid && IsStateValid();
        if (!step_res.Completed()) {
            last_error_ = progress.error.empty()
                                  ? "Simulation step failed; call Reset() before stepping."
                                  : progress.error;
            out.ok = false;
            out.error = last_error_;
            return out;
        }
        last_error_.clear();
        out.ok = true;
        return out;
    } catch (const std::exception& error) {
        last_error_ = error.what();
        out.ok = false;
        out.faulted = IsFaulted();
        out.state_valid = IsStateValid();
        out.error = last_error_;
        return out;
    }
}

BundleRuntimeStepResult SceneBundleRuntime::Advance(double dt_s, int max_sub_steps) {
    BundleRuntimeStepResult out;
    out.paused = paused_;
    if (!IsLoaded()) {
        last_error_ = "SceneBundleRuntime is not loaded.";
        out.state_valid = false;
        out.error = last_error_;
        return out;
    }
    if (!std::isfinite(dt_s) || dt_s < 0.0) {
        last_error_ = "Advance delta time must be finite and non-negative.";
        out.faulted = IsFaulted();
        out.state_valid = IsStateValid();
        out.error = last_error_;
        return out;
    }
    if (max_sub_steps < 0) {
        last_error_ = "Advance max_sub_steps must be non-negative.";
        out.faulted = IsFaulted();
        out.state_valid = IsStateValid();
        out.error = last_error_;
        return out;
    }
    if (IsFaulted()) {
        accumulator_s_ = 0.0;
        last_error_ = last_error_.empty()
                              ? "Simulation runtime is faulted; call Reset() before advancing."
                              : last_error_;
        out.faulted = true;
        out.state_valid = IsStateValid();
        out.error = last_error_;
        return out;
    }
    if (paused_ || dt_s == 0.0) {
        if (paused_) {
            accumulator_s_ = 0.0;
        }
        out.ok = true;
        out.faulted = false;
        out.state_valid = IsStateValid();
        return out;
    }

    const int sub_step_cap = max_sub_steps > 0 ? max_sub_steps : default_max_sub_steps_;
    const double dt_eps = std::max(1.0e-12, fixed_time_step_s_ * 1.0e-9);
    const double next_acc = accumulator_s_ + dt_s;
    if (!std::isfinite(next_acc)) {
        last_error_ = "Advance delta time overflowed sub-step accumulator.";
        out.faulted = IsFaulted();
        out.state_valid = IsStateValid();
        out.error = last_error_;
        return out;
    }
    accumulator_s_ = next_acc;

    int executed = 0;
    while (!paused_ && !IsFaulted() &&
           accumulator_s_ + dt_eps >= fixed_time_step_s_ &&
           executed < sub_step_cap) {
        try {
            const SimulationStepResult step_res = session_->Step({1});
            const SimulationEnvironmentProgress& progress = step_res.environments.front();
            out.ticks_executed += progress.completed_ticks;
            out.advanced_time_s += progress.advanced_time;
            if (!step_res.Completed()) {
                accumulator_s_ = 0.0;
                last_error_ = progress.error.empty()
                                      ? "Simulation advance failed; call Reset() before continuing."
                                      : progress.error;
                out.ok = false;
                out.faulted = IsFaulted();
                out.state_valid = progress.state_valid && IsStateValid();
                out.error = last_error_;
                return out;
            }
            accumulator_s_ = std::max(0.0, accumulator_s_ - fixed_time_step_s_);
            if (accumulator_s_ < dt_eps) {
                accumulator_s_ = 0.0;
            }
            ++executed;
        } catch (const std::exception& error) {
            accumulator_s_ = 0.0;
            last_error_ = error.what();
            out.ok = false;
            out.faulted = IsFaulted();
            out.state_valid = IsStateValid();
            out.error = last_error_;
            return out;
        }
    }

    if (paused_ || IsFaulted()) {
        accumulator_s_ = 0.0;
    } else if (executed == sub_step_cap && accumulator_s_ + dt_eps >= fixed_time_step_s_) {
        accumulator_s_ = 0.0;
    }

    last_error_.clear();
    out.ok = true;
    out.paused = paused_;
    out.faulted = IsFaulted();
    out.state_valid = IsStateValid();
    return out;
}

bool SceneBundleRuntime::Reset() {
    if (!IsLoaded()) {
        last_error_ = "SceneBundleRuntime is not loaded.";
        return false;
    }
    try {
        session_->Reset();
        accumulator_s_ = 0.0;
        last_error_.clear();
        return true;
    } catch (const std::exception& error) {
        accumulator_s_ = 0.0;
        last_error_ = error.what();
        return false;
    }
}

SimulationEnvironmentClock SceneBundleRuntime::CurrentClock() const noexcept {
    if (!IsLoaded()) {
        return {};
    }
    const auto& clocks = session_->GetClocks();
    return clocks.empty() ? SimulationEnvironmentClock{} : clocks.front();
}

std::uint64_t SceneBundleRuntime::GetEpisode() const noexcept {
    return CurrentClock().episode;
}

std::uint64_t SceneBundleRuntime::GetTick() const noexcept {
    return CurrentClock().tick;
}

double SceneBundleRuntime::GetSimTime() const noexcept {
    return CurrentClock().time;
}

double SceneBundleRuntime::GetFixedTimeStep() const noexcept {
    return fixed_time_step_s_;
}

double SceneBundleRuntime::GetAccumulator() const noexcept {
    return accumulator_s_;
}

bool SceneBundleRuntime::IsFaulted() const noexcept {
    return IsLoaded() && session_->HasFaultedEnvironment();
}

bool SceneBundleRuntime::IsStateValid() const noexcept {
    return IsLoaded() && session_->IsEnvironmentStateValid(0);
}

bool SceneBundleRuntime::EnsureReadyForMutation(const char* operation_name) {
    if (!IsLoaded()) {
        last_error_ = std::string(operation_name) + " failed: SceneBundleRuntime is not loaded.";
        return false;
    }
    if (IsFaulted()) {
        last_error_ = std::string(operation_name) +
                      " failed: simulation runtime is faulted; call Reset() first.";
        return false;
    }
    return true;
}

bool SceneBundleRuntime::SetJointControl(const std::string& robot_name,
                                         const std::string& joint_name,
                                         PhysicsJointControlMode control_mode,
                                         double target) {
    if (!EnsureReadyForMutation("SetJointControl")) {
        return false;
    }
    if (!std::isfinite(target)) {
        last_error_ = "Joint control target must be finite.";
        return false;
    }
    if (!world_->SetJointControl(robot_name, joint_name, control_mode, static_cast<RealType>(target))) {
        last_error_ = world_->GetLastError();
        return false;
    }
    last_error_.clear();
    return true;
}

bool SceneBundleRuntime::SetJointCommand(const std::string& robot_name,
                                         const std::string& joint_name,
                                         const JointControllerCommand& command) {
    if (!EnsureReadyForMutation("SetJointCommand")) {
        return false;
    }
    if (!world_->SetJointCommand(robot_name, joint_name, command)) {
        last_error_ = world_->GetLastError();
        return false;
    }
    last_error_.clear();
    return true;
}

bool SceneBundleRuntime::SetJointGains(const std::string& robot_name,
                                       const std::string& joint_name,
                                       const JointControllerGains& gains) {
    if (!EnsureReadyForMutation("SetJointGains")) {
        return false;
    }
    if (!world_->SetJointGains(robot_name, joint_name, gains)) {
        last_error_ = world_->GetLastError();
        return false;
    }
    last_error_.clear();
    return true;
}

bool SceneBundleRuntime::ClearJointGains(const std::string& robot_name,
                                         const std::string& joint_name) {
    if (!EnsureReadyForMutation("ClearJointGains")) {
        return false;
    }
    if (!world_->ClearJointGains(robot_name, joint_name)) {
        last_error_ = world_->GetLastError();
        return false;
    }
    last_error_.clear();
    return true;
}

bool SceneBundleRuntime::SetLinkExternalForce(const std::string& robot_name,
                                              const std::string& link_name,
                                              const std::array<double, 3>& point_world_m,
                                              const std::array<double, 3>& force_world_n) {
    if (!EnsureReadyForMutation("SetLinkExternalForce")) {
        return false;
    }
    if (!AllFinite3(point_world_m) || !AllFinite3(force_world_n)) {
        last_error_ = "External force application point and force vector must be finite.";
        return false;
    }
    const Vector3 pt(
            static_cast<RealType>(point_world_m[0]),
            static_cast<RealType>(point_world_m[1]),
            static_cast<RealType>(point_world_m[2]));
    const Vector3 f(
            static_cast<RealType>(force_world_n[0]),
            static_cast<RealType>(force_world_n[1]),
            static_cast<RealType>(force_world_n[2]));
    if (!world_->SetLinkExternalForce(robot_name, link_name, pt, f)) {
        last_error_ = world_->GetLastError();
        return false;
    }
    last_error_.clear();
    return true;
}

bool SceneBundleRuntime::SetLinkSpringForce(const std::string& robot_name,
                                            const std::string& link_name,
                                            const std::array<double, 3>& local_point_m,
                                            const std::array<double, 3>& target_point_world_m,
                                            const std::array<double, 3>& force_hint_n) {
    if (!EnsureReadyForMutation("SetLinkSpringForce")) {
        return false;
    }
    if (!AllFinite3(local_point_m) || !AllFinite3(target_point_world_m) || !AllFinite3(force_hint_n)) {
        last_error_ = "Spring force vectors must be finite.";
        return false;
    }
    const Vector3 lp(
            static_cast<RealType>(local_point_m[0]),
            static_cast<RealType>(local_point_m[1]),
            static_cast<RealType>(local_point_m[2]));
    const Vector3 tp(
            static_cast<RealType>(target_point_world_m[0]),
            static_cast<RealType>(target_point_world_m[1]),
            static_cast<RealType>(target_point_world_m[2]));
    const Vector3 fh(
            static_cast<RealType>(force_hint_n[0]),
            static_cast<RealType>(force_hint_n[1]),
            static_cast<RealType>(force_hint_n[2]));
    if (!world_->SetLinkSpringForce(robot_name, link_name, lp, tp, fh)) {
        last_error_ = world_->GetLastError();
        return false;
    }
    last_error_.clear();
    return true;
}

void SceneBundleRuntime::ClearExternalForces() {
    if (IsLoaded()) {
        world_->ClearExternalForces();
    }
}

DynamicAttachmentPoolCapacity SceneBundleRuntime::GetDynamicAttachmentPoolCapacity() const {
    return IsLoaded() ? world_->GetDynamicAttachmentPoolCapacity() : DynamicAttachmentPoolCapacity{};
}

DynamicAttachmentHandle SceneBundleRuntime::CreateDynamicAttachment(
        const DynamicAttachmentSpec& spec,
        std::string* out_error) {
    if (!EnsureReadyForMutation("CreateDynamicAttachment")) {
        if (out_error) *out_error = last_error_;
        return {};
    }
    std::string err;
    const DynamicAttachmentHandle handle = world_->CreateDynamicAttachment(spec, 0, &err);
    if (!handle.IsValid()) {
        last_error_ = err.empty() ? world_->GetLastError() : err;
        if (out_error) *out_error = last_error_;
        return {};
    }
    last_error_.clear();
    if (out_error) out_error->clear();
    return handle;
}

bool SceneBundleRuntime::ReleaseDynamicAttachment(
        DynamicAttachmentHandle handle,
        std::string* out_error) {
    if (!EnsureReadyForMutation("ReleaseDynamicAttachment")) {
        if (out_error) *out_error = last_error_;
        return false;
    }
    std::string err;
    if (!world_->ReleaseDynamicAttachment(handle, 0, &err)) {
        last_error_ = err.empty() ? world_->GetLastError() : err;
        if (out_error) *out_error = last_error_;
        return false;
    }
    last_error_.clear();
    if (out_error) out_error->clear();
    return true;
}

void SceneBundleRuntime::ClearDynamicAttachments() {
    if (IsLoaded()) {
        world_->ClearDynamicAttachments(0);
    }
}

AttachmentPadEngagementResult SceneBundleRuntime::QueryAttachmentPadEngagement(
        const AttachmentPadRef& pad,
        const AttachmentPadContactOptions& options) const {
    if (!IsLoaded()) {
        AttachmentPadEngagementResult res;
        res.pad = pad;
        res.reject_reason = AttachmentPadRejectReason::UnsupportedBackend;
        res.message = "SceneBundleRuntime is not loaded.";
        return res;
    }
    return world_->QueryAttachmentPadEngagement(pad, options, 0);
}

DynamicAttachmentHandle SceneBundleRuntime::AttachAttachmentPad(
        const AttachmentPadRef& pad,
        const AttachmentPadContactOptions& options,
        AttachmentPadEngagementResult* out_engagement,
        std::string* out_error) {
    if (!EnsureReadyForMutation("AttachAttachmentPad")) {
        if (out_error) *out_error = last_error_;
        return {};
    }
    std::string err;
    const DynamicAttachmentHandle handle =
            world_->AttachAttachmentPad(pad, options, 0, out_engagement, &err);
    if (!handle.IsValid()) {
        last_error_ = err.empty() ? world_->GetLastError() : err;
        if (out_error) *out_error = last_error_;
        return {};
    }
    last_error_.clear();
    if (out_error) out_error->clear();
    return handle;
}

bool SceneBundleRuntime::ReleaseAttachmentPad(
        const AttachmentPadRef& pad,
        std::string* out_error) {
    if (!EnsureReadyForMutation("ReleaseAttachmentPad")) {
        if (out_error) *out_error = last_error_;
        return false;
    }
    std::string err;
    if (!world_->ReleaseAttachmentPad(pad, 0, &err)) {
        last_error_ = err.empty() ? world_->GetLastError() : err;
        if (out_error) *out_error = last_error_;
        return false;
    }
    last_error_.clear();
    if (out_error) out_error->clear();
    return true;
}

AttachmentPadWrench SceneBundleRuntime::QueryAttachmentPadWrench(
        const AttachmentPadRef& pad,
        const std::optional<Vector3d>& reference_point_world) const {
    if (!IsLoaded()) {
        AttachmentPadWrench w;
        w.wrench_validity = AttachmentWrenchValidity::Invalid;
        w.invalid_reason = AttachmentWrenchInvalidReason::MissingEqualityRows;
        return w;
    }
    return world_->QueryAttachmentPadWrench(pad, reference_point_world, 0);
}

bool SceneBundleRuntime::SetAttachmentPadObservationFault(
        const AttachmentPadRef& pad,
        bool faulted,
        AttachmentWrenchInvalidReason reason,
        std::string* out_error) {
    if (!EnsureReadyForMutation("SetAttachmentPadObservationFault")) {
        if (out_error) *out_error = last_error_;
        return false;
    }
    std::string err;
    if (!world_->SetAttachmentPadObservationFault(pad, faulted, reason, 0, &err)) {
        last_error_ = err.empty() ? world_->GetLastError() : err;
        if (out_error) *out_error = last_error_;
        return false;
    }
    last_error_.clear();
    if (out_error) out_error->clear();
    return true;
}

BundleRuntimeObservation SceneBundleRuntime::GetObservation() const {
    BundleRuntimeObservation obs;
    if (!IsLoaded()) {
        return obs;
    }

    const SimulationEnvironmentClock clock = CurrentClock();
    obs.loaded = true;
    obs.episode = clock.episode;
    obs.tick = clock.tick;
    obs.sim_time_s = clock.time;
    obs.fixed_time_step_s = fixed_time_step_s_;
    obs.paused = paused_;
    obs.faulted = clock.faulted;
    obs.state_valid = session_->IsEnvironmentStateValid(0);
    obs.preview_f32 = bundle_->preview_f32;
    obs.bundle_digest = bundle_->manifest_sha256;
    obs.descriptor_sha256 = bundle_->descriptor_sha256;
    obs.compiled_xml_sha256 = bundle_->compiled_mujoco_xml_sha256;

    const PhysicsSceneState& phys_state = world_->GetSceneState();
    const ReadOnlySceneDescriptor& desc = bundle_->descriptor;

    // Query exact double-precision body poses directly from MuJoCo so link poses avoid
    // any Affine3 Matrix3 -> Quaternion round-trip drift even on f32 builds.
    PhysicsGeneralizedState gen_state;
    const bool has_gen = world_->QueryGeneralizedState(&gen_state, 0);
    std::unordered_map<std::uint64_t, const PhysicsGeneralizedLinkPose*> exact_link_poses;
    if (has_gen) {
        exact_link_poses.reserve(gen_state.link_world_poses.size());
        for (const PhysicsGeneralizedLinkPose& lp : gen_state.link_world_poses) {
            const std::uint64_t key =
                    (static_cast<std::uint64_t>(lp.robot_index) << 32U) |
                    static_cast<std::uint64_t>(lp.link_index & 0xffffffffULL);
            exact_link_poses.emplace(key, &lp);
        }
    }

    obs.robots.reserve(phys_state.robots.size());
    for (std::size_t ri = 0; ri < phys_state.robots.size(); ++ri) {
        const PhysicsRobotState& rs = phys_state.robots[ri];
        const RobotDescriptor* rd = ri < desc.robots.size() ? &desc.robots[ri] : nullptr;

        BundleRuntimeRobotObservation ro;
        ro.name = rs.name;
        if (rd != nullptr) {
            ro.stable_id = rd->identity.stable_id;
            ro.stable_key = rd->identity.stable_key;
            ro.scene_path = rd->identity.scene_path;
            ro.standalone_rigid_body = rd->standalone_rigid_body;
        }

        ro.links.reserve(rs.links.size());
        for (std::size_t li = 0; li < rs.links.size(); ++li) {
            const PhysicsLinkState& ls = rs.links[li];
            const LinkDescriptor* ld =
                    (rd != nullptr && li < rd->links.size()) ? &rd->links[li] : nullptr;

            BundleRuntimeLinkObservation lo;
            lo.name = ls.link_name;
            lo.role = (ls.role == PhysicsLinkRole::VirtualRoot) ? "virtual_root" : "physical";
            if (ld != nullptr) {
                lo.stable_id = ld->identity.stable_id;
                lo.stable_key = ld->identity.stable_key;
                lo.scene_path = ld->identity.scene_path;
            }

            const std::uint64_t key =
                    (static_cast<std::uint64_t>(ri) << 32U) |
                    static_cast<std::uint64_t>(li & 0xffffffffULL);
            if (const auto it = exact_link_poses.find(key); it != exact_link_poses.end()) {
                lo.position_m = it->second->position_m;
                lo.quaternion_wxyz = it->second->quaternion_wxyz;
            } else if (ls.role == PhysicsLinkRole::VirtualRoot && ld != nullptr) {
                lo.position_m = ld->world_pose.position_m;
                lo.quaternion_wxyz = ld->world_pose.quaternion_wxyz;
            } else {
                lo.position_m = ToDouble3(ls.global_transform.translation());
                Eigen::Quaterniond q(ls.global_transform.linear().cast<double>());
                if (q.coeffs().allFinite() && q.norm() > 1.0e-12) {
                    q.normalize();
                    lo.quaternion_wxyz = {q.w(), q.x(), q.y(), q.z()};
                }
            }
            lo.linear_velocity_world_mps = ToDouble3(ls.linear_velocity);
            lo.angular_velocity_world_radps = ToDouble3(ls.angular_velocity);
            ro.links.push_back(std::move(lo));
        }

        ro.joints.reserve(rs.joints.size());
        for (std::size_t ji = 0; ji < rs.joints.size(); ++ji) {
            const PhysicsJointState& js = rs.joints[ji];
            const JointDescriptor* jd =
                    (rd != nullptr && ji < rd->joints.size()) ? &rd->joints[ji] : nullptr;

            BundleRuntimeJointObservation jo;
            jo.name = js.joint_name;
            if (jd != nullptr) {
                jo.stable_id = jd->identity.stable_id;
                jo.stable_key = jd->identity.stable_key;
                jo.scene_path = jd->identity.scene_path;
                jo.joint_type = jd->joint_type;
            }
            jo.position = static_cast<double>(js.position);
            jo.velocity = static_cast<double>(js.velocity);
            jo.effort = static_cast<double>(js.effort);
            jo.applied_effort = static_cast<double>(js.applied_effort);
            jo.control_mode = js.control_mode;
            jo.target_position = static_cast<double>(js.target_position);
            jo.target_velocity = static_cast<double>(js.target_velocity);
            jo.target_effort = static_cast<double>(js.target_effort);
            jo.compensate_bias = js.compensate_bias;
            jo.commanded_target = static_cast<double>(js.commanded_target);
            jo.applied_target = static_cast<double>(js.applied_target);
            jo.tracking_error = static_cast<double>(js.tracking_error);
            jo.command_delayed = js.command_delayed;
            jo.command_deadband_applied = js.command_deadband_applied;
            jo.command_rate_limited = js.command_rate_limited;
            jo.effort_saturated = js.effort_saturated;
            ro.joints.push_back(std::move(jo));
        }

        auto build_sensor_obs = [&](const PhysicsSensorState& ss,
                                    const SensorDescriptor* sd,
                                    bool is_loose,
                                    std::size_t robot_index,
                                    std::size_t sensor_index) -> BundleRuntimeSensorObservation {
            BundleRuntimeSensorObservation so;
            so.name = ss.sensor_name;
            so.link_name = ss.link_name;
            if (sd != nullptr) {
                so.stable_id = sd->identity.stable_id;
                so.stable_key = sd->identity.stable_key;
                so.scene_path = sd->identity.scene_path;
                so.type = sd->type;
            }
            so.enabled = ss.enabled;
            so.timestamp_s = static_cast<double>(ss.timestamp);
            so.sample_count = ss.sample_count;
            const SensorCompletenessMeta* comp = FindSensorCompleteness(is_loose, robot_index, sensor_index);
            so.descriptor_incomplete = (comp != nullptr && comp->incomplete);
            if (comp != nullptr) {
                so.diagnostic = comp->diagnostic;
            }
            so.valid = ss.valid && !so.descriptor_incomplete;
            so.channel_names = ss.channel_names;
            so.sample_tick = ss.sample_tick;
            so.timing_domain = ss.timing_domain;
            so.state_time_s = static_cast<double>(ss.state_time_s);
            so.dynamics_interval_start_time_s = static_cast<double>(ss.dynamics_interval_start_time_s);
            so.dynamics_interval_end_time_s = static_cast<double>(ss.dynamics_interval_end_time_s);
            so.values.reserve(ss.values.size());
            for (const RealType v : ss.values) {
                so.values.push_back(static_cast<double>(v));
            }
            so.hits.reserve(ss.hits.size());
            for (const PhysicsSensorRaycastHit& h : ss.hits) {
                BundleRuntimeRaycastHitObservation ho;
                ho.hit = h.hit;
                ho.origin_m = ToDouble3(h.origin);
                ho.point_m = ToDouble3(h.point);
                ho.normal = ToDouble3(h.normal);
                ho.distance_m = static_cast<double>(h.distance);
                ho.terrain_name = h.terrain_name;
                so.hits.push_back(std::move(ho));
            }
            return so;
        };

        ro.sensors.reserve(rs.sensors.size());
        for (std::size_t si = 0; si < rs.sensors.size(); ++si) {
            const PhysicsSensorState& ss = rs.sensors[si];
            const SensorDescriptor* sd =
                    (rd != nullptr && si < rd->sensors.size()) ? &rd->sensors[si] : nullptr;
            ro.sensors.push_back(build_sensor_obs(ss, sd, false, ri, si));
        }

        obs.robots.push_back(std::move(ro));
    }

    obs.loose_sensors.reserve(phys_state.loose_sensors.size());
    for (std::size_t si = 0; si < phys_state.loose_sensors.size(); ++si) {
        const PhysicsSensorState& ss = phys_state.loose_sensors[si];
        const SensorDescriptor* sd =
                si < bundle_->descriptor.loose_sensors.size() ? &bundle_->descriptor.loose_sensors[si] : nullptr;
        BundleRuntimeSensorObservation so;
        so.name = ss.sensor_name;
        so.link_name = ss.link_name;
        if (sd != nullptr) {
            so.stable_id = sd->identity.stable_id;
            so.stable_key = sd->identity.stable_key;
            so.scene_path = sd->identity.scene_path;
            so.type = sd->type;
        }
        so.enabled = ss.enabled;
        so.timestamp_s = static_cast<double>(ss.timestamp);
        so.sample_count = ss.sample_count;
        const SensorCompletenessMeta* comp = FindSensorCompleteness(true, 0, si);
        so.descriptor_incomplete = (comp != nullptr && comp->incomplete);
        if (comp != nullptr) {
            so.diagnostic = comp->diagnostic;
        }
        so.valid = ss.valid && !so.descriptor_incomplete;
        so.channel_names = ss.channel_names;
        so.sample_tick = ss.sample_tick;
        so.timing_domain = ss.timing_domain;
        so.state_time_s = static_cast<double>(ss.state_time_s);
        so.dynamics_interval_start_time_s = static_cast<double>(ss.dynamics_interval_start_time_s);
        so.dynamics_interval_end_time_s = static_cast<double>(ss.dynamics_interval_end_time_s);
        so.values.reserve(ss.values.size());
        for (const RealType v : ss.values) {
            so.values.push_back(static_cast<double>(v));
        }
        so.hits.reserve(ss.hits.size());
        for (const PhysicsSensorRaycastHit& h : ss.hits) {
            BundleRuntimeRaycastHitObservation ho;
            ho.hit = h.hit;
            ho.origin_m = ToDouble3(h.origin);
            ho.point_m = ToDouble3(h.point);
            ho.normal = ToDouble3(h.normal);
            ho.distance_m = static_cast<double>(h.distance);
            ho.terrain_name = h.terrain_name;
            so.hits.push_back(std::move(ho));
        }
        obs.loose_sensors.push_back(std::move(so));
    }
    obs.sensor_diagnostics = sensor_diagnostics_;

    obs.contacts.reserve(phys_state.contacts.size());
    for (const PhysicsContactState& c : phys_state.contacts) {
        BundleRuntimeContactObservation co;
        co.robot_name = c.robot_name;
        co.link_name = c.link_name;
        co.other_robot_name = c.other_robot_name;
        co.other_link_name = c.other_link_name;
        co.shape_name = c.shape_name;
        co.shape_path = c.shape_path;
        co.shape_stable_id = c.shape_stable_id;
        co.other_shape_name = c.other_shape_name;
        co.other_shape_path = c.other_shape_path;
        co.other_shape_stable_id = c.other_shape_stable_id;
        co.position_m = ToDouble3(c.position);
        co.normal = ToDouble3(c.normal);
        co.force_n = ToDouble3(c.force);
        co.tangent_force_n = ToDouble3(c.tangent_force);
        co.torque_nm = ToDouble3(c.torque);
        co.normal_force_n = static_cast<double>(c.normal_force);
        co.normal_impulse_ns = static_cast<double>(c.normal_impulse);
        co.distance_m = static_cast<double>(c.distance);
        obs.contacts.push_back(std::move(co));
    }

    obs.dynamic_attachments = phys_state.dynamic_attachments;

    obs.attachment_pads.reserve(phys_state.attachment_pads.size());
    for (std::size_t pi = 0; pi < phys_state.attachment_pads.size(); ++pi) {
        const AttachmentPadState& ps_pad = phys_state.attachment_pads[pi];
        BundleRuntimeAttachmentPadObservation po;
        po.robot_name = ps_pad.pad.robot_name;
        po.pad_name = ps_pad.pad.pad_name;
        po.host_link_name = ps_pad.host_link_name;
        if (pi < pad_identities_.size() &&
            pad_identities_[pi].robot_name == po.robot_name &&
            pad_identities_[pi].pad_name == po.pad_name) {
            po.stable_id = pad_identities_[pi].stable_id;
            po.stable_key = pad_identities_[pi].stable_key;
            po.scene_path = pad_identities_[pi].scene_path;
        }
        po.mechanism = ps_pad.mechanism;
        po.constraint_type = ps_pad.constraint_type;
        po.enabled = ps_pad.enabled;
        po.attached = ps_pad.attached;
        po.active_handle = ps_pad.active_handle;
        po.attached_body = ps_pad.attached_body;
        po.attached_at_time_s = ps_pad.attached_at_time_s;
        po.wrench = ps_pad.wrench;
        po.overload = ps_pad.overload;
        obs.attachment_pads.push_back(std::move(po));
    }

    return obs;
}

const SceneBundleRuntime::SensorCompletenessMeta* SceneBundleRuntime::FindSensorCompleteness(
        bool is_loose, std::size_t robot_index, std::size_t sensor_index) const noexcept {
    for (const SensorCompletenessMeta& meta : sensor_completeness_) {
        if (meta.is_loose == is_loose &&
            meta.robot_index == robot_index &&
            meta.sensor_index == sensor_index) {
            return &meta;
        }
    }
    return nullptr;
}

bool SceneBundleRuntime::HasIncompleteSensors() const noexcept {
    return !sensor_diagnostics_.empty();
}

const std::vector<std::string>& SceneBundleRuntime::GetSensorDiagnostics() const noexcept {
    return sensor_diagnostics_;
}

bool SceneBundleRuntime::ValidateRequiredSensorsForClosedLoop(
        const std::vector<std::string>& sensor_refs,
        std::string* out_error) const {
    auto fail = [&](std::string msg) -> bool {
        if (out_error != nullptr) {
            *out_error = std::move(msg);
        }
        return false;
    };
    if (out_error != nullptr) {
        out_error->clear();
    }
    if (!IsLoaded()) {
        return fail("SceneBundleRuntime is not loaded.");
    }
    if (IsFaulted() || !IsStateValid()) {
        return fail("SceneBundleRuntime is faulted or state_valid is false.");
    }

    const BundleRuntimeObservation obs = GetObservation();
    for (const std::string& ref : sensor_refs) {
        if (ref.empty()) {
            return fail("Closed-loop required sensor reference must not be empty.");
        }
        const BundleRuntimeSensorObservation* matched = nullptr;
        std::size_t match_count = 0;
        for (const BundleRuntimeRobotObservation& r : obs.robots) {
            for (const BundleRuntimeSensorObservation& s : r.sensors) {
                if (ref == (r.name + "::" + s.name) ||
                    (!s.link_name.empty() && ref == (r.name + "::" + s.link_name + "::" + s.name)) ||
                    (!s.stable_key.empty() && ref == s.stable_key) ||
                    (!s.scene_path.empty() && ref == s.scene_path)) {
                    matched = &s;
                    ++match_count;
                }
            }
        }
        for (const BundleRuntimeSensorObservation& s : obs.loose_sensors) {
            if (ref == s.name ||
                (!s.stable_key.empty() && ref == s.stable_key) ||
                (!s.scene_path.empty() && ref == s.scene_path)) {
                matched = &s;
                ++match_count;
            }
        }
        if (match_count == 0 || matched == nullptr) {
            return fail("Closed-loop required sensor '" + ref + "' does not exist in loaded bundle.");
        }
        if (match_count > 1) {
            return fail("Closed-loop required sensor reference '" + ref + "' is ambiguous.");
        }
        if (!matched->enabled) {
            return fail("Closed-loop required sensor '" + ref + "' is disabled.");
        }
        if (matched->descriptor_incomplete) {
            return fail("Closed-loop required sensor '" + ref + "' is truncated in legacy v1 bundle: " +
                        matched->diagnostic);
        }
        if (!matched->valid || matched->values.empty()) {
            return fail("Closed-loop required sensor '" + ref + "' has no valid runtime observation.");
        }
    }
    return true;
}

bool SceneBundleRuntime::QueryGeneralizedState(PhysicsGeneralizedState* out_state) const {
    if (!IsLoaded() || out_state == nullptr) {
        return false;
    }
    return world_->QueryGeneralizedState(out_state, 0);
}

bool SceneBundleRuntime::CaptureCheckpoint(BundleRuntimeCheckpoint* out_checkpoint) const {
    if (out_checkpoint == nullptr || !IsLoaded() || IsFaulted() || !IsStateValid()) {
        return false;
    }
    Ref<PhysicsRuntimeCheckpoint> phys_cp = world_->CaptureCheckpoint();
    if (!phys_cp.IsValid()) {
        return false;
    }
    out_checkpoint->physics_checkpoint = std::move(phys_cp);
    out_checkpoint->clock = CurrentClock();
    out_checkpoint->accumulator_s = accumulator_s_;
    out_checkpoint->paused = paused_;
    out_checkpoint->bundle_digest = bundle_->manifest_sha256;
    return true;
}

bool SceneBundleRuntime::RestoreCheckpoint(const BundleRuntimeCheckpoint& checkpoint) {
    if (!IsLoaded()) {
        last_error_ = "SceneBundleRuntime is not loaded.";
        return false;
    }
    if (!checkpoint.IsValid()) {
        last_error_ = "BundleRuntimeCheckpoint is invalid.";
        return false;
    }
    if (checkpoint.bundle_digest != bundle_->manifest_sha256) {
        last_error_ = "BundleRuntimeCheckpoint belongs to a different scene bundle.";
        return false;
    }
    if (!std::isfinite(checkpoint.accumulator_s) || checkpoint.accumulator_s < 0.0) {
        last_error_ = "BundleRuntimeCheckpoint accumulator_s must be finite and non-negative.";
        return false;
    }
    if (checkpoint.clock.faulted) {
        last_error_ = "BundleRuntimeCheckpoint clock cannot be faulted.";
        return false;
    }
    if (!std::isfinite(checkpoint.clock.time) || checkpoint.clock.time < 0.0) {
        last_error_ = "BundleRuntimeCheckpoint clock.time must be finite and non-negative.";
        return false;
    }
    if (checkpoint.clock.microstep != checkpoint.clock.tick) {
        last_error_ = "BundleRuntimeCheckpoint clock.microstep must equal clock.tick.";
        return false;
    }
    constexpr std::uint64_t kMaxExactDoubleTick = std::uint64_t{1} << 53;
    if (checkpoint.clock.tick > kMaxExactDoubleTick) {
        last_error_ = "BundleRuntimeCheckpoint clock.tick exceeds exact representable tick range.";
        return false;
    }
    const double effective_dt_s =
            static_cast<double>(static_cast<RealType>(fixed_time_step_s_));
    if (!std::isfinite(effective_dt_s) || effective_dt_s <= 0.0) {
        last_error_ = "SceneBundleRuntime effective fixed_time_step_s is invalid.";
        return false;
    }
    const double expected_time_s =
            static_cast<double>(checkpoint.clock.tick) * effective_dt_s;
    if (!std::isfinite(expected_time_s)) {
        last_error_ = "BundleRuntimeCheckpoint clock.tick overflows representable simulation time.";
        return false;
    }
    // Both MuJoCo (mjtNum = double) and SimulationSession (double) accumulate effective_dt_s
    // in double precision. Bound every clock/physics consistency tolerance strictly below a
    // fraction of one fixed step (0.1 * effective_dt_s) so long runs can never admit an
    // off-by-one-tick or half-step bridged checkpoint.
    constexpr double kTimeRelTol = 1.0e-9;
    const double max_step_tol = 0.1 * effective_dt_s;
    const double min_abs_tol = std::min(1.0e-9, max_step_tol);
    const double expected_tol =
            (checkpoint.clock.tick == 0)
                    ? 0.0
                    : std::min(max_step_tol,
                               std::max(min_abs_tol, expected_time_s * kTimeRelTol));
    if (std::abs(checkpoint.clock.time - expected_time_s) > expected_tol) {
        last_error_ =
                "BundleRuntimeCheckpoint clock.time is inconsistent with clock.tick and fixed_time_step_s.";
        return false;
    }
    if (!checkpoint.physics_checkpoint->HasEnvironmentSimTime(0)) {
        last_error_ = "BundleRuntimeCheckpoint is missing captured physics simulation time.";
        return false;
    }
    const double phys_time_s = checkpoint.physics_checkpoint->GetEnvironmentSimTime(0);
    if (!std::isfinite(phys_time_s) || phys_time_s < 0.0) {
        last_error_ = "BundleRuntimeCheckpoint physics simulation time is invalid.";
        return false;
    }
    if (std::abs(phys_time_s - expected_time_s) > expected_tol) {
        last_error_ =
                "BundleRuntimeCheckpoint physics simulation time is inconsistent with clock.tick and fixed_time_step_s.";
        return false;
    }
    if (std::abs(checkpoint.clock.time - phys_time_s) > expected_tol) {
        last_error_ =
                "BundleRuntimeCheckpoint clock.time does not match captured physics simulation time.";
        return false;
    }

    std::vector<SimulationEnvironmentClock> restored_clocks{checkpoint.clock};
    try {
        session_->ValidateRestoredClocks(restored_clocks);
    } catch (const std::exception& error) {
        last_error_ = error.what();
        return false;
    }

    if (!world_->RestoreCheckpoint(checkpoint.physics_checkpoint, {0})) {
        last_error_ = world_->GetLastError();
        return false;
    }

    session_->SetRestoredClocks(std::move(restored_clocks));
    accumulator_s_ = checkpoint.accumulator_s;
    paused_ = checkpoint.paused;
    last_error_.clear();
    return true;
}

namespace {

const char* JointControlModeToString(PhysicsJointControlMode mode) noexcept {
    switch (mode) {
        case PhysicsJointControlMode::Passive: return "passive";
        case PhysicsJointControlMode::Position: return "position";
        case PhysicsJointControlMode::Velocity: return "velocity";
        case PhysicsJointControlMode::Effort: return "effort";
    }
    return "unknown";
}

const char* WrenchValidityToString(AttachmentWrenchValidity validity) noexcept {
    switch (validity) {
        case AttachmentWrenchValidity::Unattached: return "unattached";
        case AttachmentWrenchValidity::PendingFirstStep: return "pending_first_step";
        case AttachmentWrenchValidity::Valid: return "valid";
        case AttachmentWrenchValidity::Invalid: return "invalid";
    }
    return "invalid";
}

Json Array3ToJson(const std::array<double, 3>& v) {
    return Json::array({v[0], v[1], v[2]});
}

Json Array4ToJson(const std::array<double, 4>& v) {
    return Json::array({v[0], v[1], v[2], v[3]});
}

Json Vector3dToJson(const Vector3d& v) {
    return Json::array({v.x(), v.y(), v.z()});
}

Json BodyRefToJson(const DynamicAttachmentBodyRef& ref) {
    return Json{
            {"robot_name", ref.robot_name},
            {"link_name", ref.link_name},
            {"is_world", ref.IsWorld()},
    };
}

Json DynamicAttachmentHandleToJson(const DynamicAttachmentHandle& handle) {
    return Json{
            {"slot", handle.slot},
            {"generation", handle.generation},
            {"valid", handle.IsValid()},
    };
}

Json DynamicAttachmentStateToJson(const DynamicAttachmentState& attachment) {
    Json solimp = Json::array();
    for (double v : attachment.compliance.solimp) {
        solimp.push_back(v);
    }
    return Json{
            {"handle", DynamicAttachmentHandleToJson(attachment.handle)},
            {"attachment_id", attachment.attachment_id},
            {"type", attachment.type == DynamicAttachmentType::Connect ? "connect" : "weld"},
            {"active", attachment.active},
            {"body_a", BodyRefToJson(attachment.body_a)},
            {"body_b", BodyRefToJson(attachment.body_b)},
            {"attached_at_time_s", attachment.attached_at_time_s},
            {"measured_time_s", attachment.measured_time_s},
            {"wrench_validity", WrenchValidityToString(attachment.wrench_validity)},
            {"invalid_reason", AttachmentWrenchInvalidReasonToString(attachment.invalid_reason)},
            {"anchor_a_world", Vector3dToJson(attachment.anchor_a_world)},
            {"anchor_b_world", Vector3dToJson(attachment.anchor_b_world)},
            {"force_world", Vector3dToJson(attachment.force_world)},
            {"torque_world", Vector3dToJson(attachment.torque_world)},
            {"compliance",
             Json{
                     {"solref", Json::array({attachment.compliance.solref[0], attachment.compliance.solref[1]})},
                     {"solimp", std::move(solimp)},
                     {"torquescale", attachment.compliance.torquescale},
             }},
    };
}

Json AttachmentPadWrenchToJson(const AttachmentPadWrench& wrench) {
    return Json{
            {"wrench_validity", WrenchValidityToString(wrench.wrench_validity)},
            {"invalid_reason", AttachmentWrenchInvalidReasonToString(wrench.invalid_reason)},
            {"constraint_type", wrench.constraint_type == DynamicAttachmentType::Connect ? "connect" : "weld"},
            {"measured_time_s", wrench.measured_time_s},
            {"linear_forces_observable", wrench.linear_forces_observable},
            {"rotational_moments_observable", wrench.rotational_moments_observable},
            {"pad_origin_world", Vector3dToJson(wrench.pad_origin_world)},
            {"pad_normal_world", Vector3dToJson(wrench.pad_normal_world)},
            {"anchor_a_world", Vector3dToJson(wrench.anchor_a_world)},
            {"reference_point_world", Vector3dToJson(wrench.reference_point_world)},
            {"moment_arm_world", Vector3dToJson(wrench.moment_arm_world)},
            {"force_world", Vector3dToJson(wrench.force_world)},
            {"force_pad", Vector3dToJson(wrench.force_pad)},
            {"lever_arm_torque_world", Vector3dToJson(wrench.lever_arm_torque_world)},
            {"direct_constraint_torque_world", Vector3dToJson(wrench.direct_constraint_torque_world)},
            {"total_torque_at_ref_world", Vector3dToJson(wrench.total_torque_at_ref_world)},
            {"torque_pad", Vector3dToJson(wrench.torque_pad)},
            {"normal_force_signed_n", wrench.normal_force_signed_n},
            {"normal_tension_n", wrench.normal_tension_n},
            {"tangential_shear_n", wrench.tangential_shear_n},
            {"total_force_n", wrench.total_force_n},
            {"twist_moment_signed_nm", wrench.twist_moment_signed_nm},
            {"twist_moment_nm", wrench.twist_moment_nm},
            {"peel_moment_nm", wrench.peel_moment_nm},
            {"total_torque_nm", wrench.total_torque_nm},
            {"direct_contact_observable", wrench.direct_contact_observable},
            {"direct_contact_count", wrench.direct_contact_count},
            {"direct_contact_force_world", Vector3dToJson(wrench.direct_contact_force_world)},
            {"direct_contact_force_pad", Vector3dToJson(wrench.direct_contact_force_pad)},
            {"direct_contact_torque_at_ref_world", Vector3dToJson(wrench.direct_contact_torque_at_ref_world)},
            {"direct_contact_torque_pad", Vector3dToJson(wrench.direct_contact_torque_pad)},
            {"combined_force_observable", wrench.combined_force_observable},
            {"combined_torque_observable", wrench.combined_torque_observable},
            {"combined_force_world", Vector3dToJson(wrench.combined_force_world)},
            {"combined_force_pad", Vector3dToJson(wrench.combined_force_pad)},
            {"combined_torque_at_ref_world", Vector3dToJson(wrench.combined_torque_at_ref_world)},
            {"combined_torque_pad", Vector3dToJson(wrench.combined_torque_pad)},
    };
}

Json AttachmentPadOverloadStateToJson(const AttachmentPadOverloadState& overload) {
    return Json{
            {"status", AttachmentPadLoadStatusToString(overload.status)},
            {"overload_elapsed_s", overload.overload_elapsed_s},
            {"overload_break_time_s", overload.overload_break_time_s},
            {"normal_tension_exceeded", overload.normal_tension_exceeded},
            {"tangential_shear_exceeded", overload.tangential_shear_exceeded},
            {"total_force_exceeded", overload.total_force_exceeded},
            {"peel_moment_exceeded", overload.peel_moment_exceeded},
            {"twist_moment_exceeded", overload.twist_moment_exceeded},
            {"total_torque_exceeded", overload.total_torque_exceeded},
            {"overload_break_count", overload.overload_break_count},
            {"last_overload_break_time_s", overload.last_overload_break_time_s},
            {"observation_fault_active", overload.observation_fault_active},
            {"observation_fault_reason",
             AttachmentWrenchInvalidReasonToString(overload.observation_fault_reason)},
    };
}

} // namespace

Json SceneBundleRuntime::ToJson(const SceneBundleRuntimeLoadResult& result) {
    return Json{
            {"ok", result.ok},
            {"error_code", ToString(result.error_code)},
            {"error", result.error},
    };
}

Json SceneBundleRuntime::ToJson(const BundleRuntimeStepResult& result) {
    return Json{
            {"ok", result.ok},
            {"ticks_executed", result.ticks_executed},
            {"advanced_time_s", result.advanced_time_s},
            {"paused", result.paused},
            {"faulted", result.faulted},
            {"state_valid", result.state_valid},
            {"error", result.error},
    };
}

Json SceneBundleRuntime::ToJson(const BundleRuntimeObservation& obs) {
    Json robots = Json::array();
    for (const BundleRuntimeRobotObservation& r : obs.robots) {
        Json links = Json::array();
        for (const BundleRuntimeLinkObservation& l : r.links) {
            links.push_back(Json{
                    {"name", l.name},
                    {"stable_id", l.stable_id},
                    {"stable_key", l.stable_key},
                    {"scene_path", l.scene_path},
                    {"role", l.role},
                    {"position_m", Array3ToJson(l.position_m)},
                    {"quaternion_wxyz", Array4ToJson(l.quaternion_wxyz)},
                    {"linear_velocity_world_mps", Array3ToJson(l.linear_velocity_world_mps)},
                    {"angular_velocity_world_radps", Array3ToJson(l.angular_velocity_world_radps)},
            });
        }

        Json joints = Json::array();
        for (const BundleRuntimeJointObservation& j : r.joints) {
            joints.push_back(Json{
                    {"name", j.name},
                    {"stable_id", j.stable_id},
                    {"stable_key", j.stable_key},
                    {"scene_path", j.scene_path},
                    {"joint_type", j.joint_type},
                    {"position", j.position},
                    {"velocity", j.velocity},
                    {"effort", j.effort},
                    {"applied_effort", j.applied_effort},
                    {"control_mode", JointControlModeToString(j.control_mode)},
                    {"target_position", j.target_position},
                    {"target_velocity", j.target_velocity},
                    {"target_effort", j.target_effort},
                    {"compensate_bias", j.compensate_bias},
                    {"commanded_target", j.commanded_target},
                    {"applied_target", j.applied_target},
                    {"tracking_error", j.tracking_error},
                    {"command_delayed", j.command_delayed},
                    {"command_deadband_applied", j.command_deadband_applied},
                    {"command_rate_limited", j.command_rate_limited},
                    {"effort_saturated", j.effort_saturated},
            });
        }

        auto sensor_obs_to_json = [](const BundleRuntimeSensorObservation& s) -> Json {
            Json hits = Json::array();
            for (const BundleRuntimeRaycastHitObservation& h : s.hits) {
                hits.push_back(Json{
                        {"hit", h.hit},
                        {"origin_m", Array3ToJson(h.origin_m)},
                        {"point_m", Array3ToJson(h.point_m)},
                        {"normal", Array3ToJson(h.normal)},
                        {"distance_m", h.distance_m},
                        {"terrain_name", h.terrain_name},
                });
            }
            return Json{
                    {"name", s.name},
                    {"link_name", s.link_name},
                    {"stable_id", s.stable_id},
                    {"stable_key", s.stable_key},
                    {"scene_path", s.scene_path},
                    {"type", s.type},
                    {"enabled", s.enabled},
                    {"valid", s.valid},
                    {"descriptor_incomplete", s.descriptor_incomplete},
                    {"diagnostic", s.diagnostic},
                    {"channel_names", s.channel_names},
                    {"timestamp_s", s.timestamp_s},
                    {"sample_tick", s.sample_tick},
                    {"sample_count", s.sample_count},
                    {"timing_domain", SensorTimingDomainToString(s.timing_domain)},
                    {"state_time_s", s.state_time_s},
                    {"dynamics_interval_start_time_s", s.dynamics_interval_start_time_s},
                    {"dynamics_interval_end_time_s", s.dynamics_interval_end_time_s},
                    {"values", s.values},
                    {"hits", std::move(hits)},
            };
        };

        Json sensors = Json::array();
        for (const BundleRuntimeSensorObservation& s : r.sensors) {
            sensors.push_back(sensor_obs_to_json(s));
        }

        robots.push_back(Json{
                {"name", r.name},
                {"stable_id", r.stable_id},
                {"stable_key", r.stable_key},
                {"scene_path", r.scene_path},
                {"standalone_rigid_body", r.standalone_rigid_body},
                {"links", std::move(links)},
                {"joints", std::move(joints)},
                {"sensors", std::move(sensors)},
        });
    }

    Json contacts = Json::array();
    for (const BundleRuntimeContactObservation& c : obs.contacts) {
        contacts.push_back(Json{
                {"robot_name", c.robot_name},
                {"link_name", c.link_name},
                {"other_robot_name", c.other_robot_name},
                {"other_link_name", c.other_link_name},
                {"shape_name", c.shape_name},
                {"shape_path", c.shape_path},
                {"shape_stable_id", c.shape_stable_id},
                {"other_shape_name", c.other_shape_name},
                {"other_shape_path", c.other_shape_path},
                {"other_shape_stable_id", c.other_shape_stable_id},
                {"position_m", Array3ToJson(c.position_m)},
                {"normal", Array3ToJson(c.normal)},
                {"force_n", Array3ToJson(c.force_n)},
                {"tangent_force_n", Array3ToJson(c.tangent_force_n)},
                {"torque_nm", Array3ToJson(c.torque_nm)},
                {"normal_force_n", c.normal_force_n},
                {"normal_impulse_ns", c.normal_impulse_ns},
                {"distance_m", c.distance_m},
        });
    }

    Json dynamic_attachments = Json::array();
    for (const DynamicAttachmentState& att : obs.dynamic_attachments) {
        dynamic_attachments.push_back(DynamicAttachmentStateToJson(att));
    }

    Json attachment_pads = Json::array();
    for (const BundleRuntimeAttachmentPadObservation& pad : obs.attachment_pads) {
        attachment_pads.push_back(Json{
                {"robot_name", pad.robot_name},
                {"pad_name", pad.pad_name},
                {"host_link_name", pad.host_link_name},
                {"stable_id", pad.stable_id},
                {"stable_key", pad.stable_key},
                {"scene_path", pad.scene_path},
                {"mechanism", pad.mechanism == AttachmentPadMechanism::Magnetic ? "magnetic" : "vacuum"},
                {"constraint_type", pad.constraint_type == DynamicAttachmentType::Connect ? "connect" : "weld"},
                {"enabled", pad.enabled},
                {"attached", pad.attached},
                {"active_handle", DynamicAttachmentHandleToJson(pad.active_handle)},
                {"attached_body", pad.attached ? BodyRefToJson(pad.attached_body) : Json(nullptr)},
                {"attached_at_time_s", pad.attached_at_time_s},
                {"wrench", AttachmentPadWrenchToJson(pad.wrench)},
                {"overload", AttachmentPadOverloadStateToJson(pad.overload)},
        });
    }

    Json loose_sensors = Json::array();
    for (const BundleRuntimeSensorObservation& s : obs.loose_sensors) {
        Json hits = Json::array();
        for (const BundleRuntimeRaycastHitObservation& h : s.hits) {
            hits.push_back(Json{
                    {"hit", h.hit},
                    {"origin_m", Array3ToJson(h.origin_m)},
                    {"point_m", Array3ToJson(h.point_m)},
                    {"normal", Array3ToJson(h.normal)},
                    {"distance_m", h.distance_m},
                    {"terrain_name", h.terrain_name},
            });
        }
        loose_sensors.push_back(Json{
                {"name", s.name},
                {"link_name", s.link_name},
                {"stable_id", s.stable_id},
                {"stable_key", s.stable_key},
                {"scene_path", s.scene_path},
                {"type", s.type},
                {"enabled", s.enabled},
                {"valid", s.valid},
                {"descriptor_incomplete", s.descriptor_incomplete},
                {"diagnostic", s.diagnostic},
                {"channel_names", s.channel_names},
                {"timestamp_s", s.timestamp_s},
                {"sample_tick", s.sample_tick},
                {"sample_count", s.sample_count},
                {"timing_domain", SensorTimingDomainToString(s.timing_domain)},
                {"state_time_s", s.state_time_s},
                {"dynamics_interval_start_time_s", s.dynamics_interval_start_time_s},
                {"dynamics_interval_end_time_s", s.dynamics_interval_end_time_s},
                {"values", s.values},
                {"hits", std::move(hits)},
        });
    }

    return Json{
            {"loaded", obs.loaded},
            {"episode", obs.episode},
            {"tick", obs.tick},
            {"sim_time_s", obs.sim_time_s},
            {"fixed_time_step_s", obs.fixed_time_step_s},
            {"paused", obs.paused},
            {"faulted", obs.faulted},
            {"state_valid", obs.state_valid},
            {"preview_f32", obs.preview_f32},
            {"bundle_digest", obs.bundle_digest},
            {"descriptor_sha256", obs.descriptor_sha256},
            {"compiled_xml_sha256", obs.compiled_xml_sha256},
            {"robots", std::move(robots)},
            {"loose_sensors", std::move(loose_sensors)},
            {"sensor_diagnostics", obs.sensor_diagnostics},
            {"contacts", std::move(contacts)},
            {"dynamic_attachments", std::move(dynamic_attachments)},
            {"attachment_pads", std::move(attachment_pads)},
    };
}

Json SceneBundleRuntime::ToJson(const PhysicsGeneralizedState& state) {
    Json dynamic_eq = Json::array();
    for (std::uint8_t active : state.dynamic_eq_active) {
        dynamic_eq.push_back(static_cast<int>(active));
    }
    Json link_poses = Json::array();
    for (const PhysicsGeneralizedLinkPose& lp : state.link_world_poses) {
        link_poses.push_back(Json{
                {"robot_index", lp.robot_index},
                {"link_index", lp.link_index},
                {"position_m", Array3ToJson(lp.position_m)},
                {"quaternion_wxyz", Array4ToJson(lp.quaternion_wxyz)},
        });
    }
    return Json{
            {"sim_time_s", state.sim_time_s},
            {"qpos0", state.qpos0},
            {"qpos", state.qpos},
            {"qvel", state.qvel},
            {"ctrl", state.ctrl},
            {"act", state.act},
            {"qacc", state.qacc},
            {"qacc_warmstart", state.qacc_warmstart},
            {"qfrc_applied", state.qfrc_applied},
            {"xfrc_applied", state.xfrc_applied},
            {"mocap_pos", state.mocap_pos},
            {"mocap_quat", state.mocap_quat},
            {"dynamic_eq_active", std::move(dynamic_eq)},
            {"link_world_poses", std::move(link_poses)},
    };
}

} // namespace gobot
