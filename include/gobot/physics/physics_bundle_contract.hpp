/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace gobot {

struct PhysicsBundlePhysicalLinkContract {
    std::string link_name;
    std::string runtime_body_name;
    // Empty means expected MuJoCo parent body is world (body_id == 0), including root
    // physical links, standalone RigidBody3D bodies, and links whose parent is a virtual_root.
    std::string expected_parent_link_name;
    std::string expected_parent_runtime_body_name;
    std::array<double, 3> expected_local_pos_m{0.0, 0.0, 0.0};
    std::array<double, 4> expected_local_quat_wxyz{1.0, 0.0, 0.0, 0.0};
};

struct PhysicsBundleRobotContract {
    std::string name;
    std::string runtime_prefix;
    bool standalone_rigid_body{false};
    std::vector<std::string> physical_link_names;
    std::vector<std::string> attachment_pad_host_links;
    std::vector<PhysicsBundlePhysicalLinkContract> physical_links;
};

struct PhysicsBundleFloatingBaseContract {
    std::string robot_name;
    std::string link_name;
    std::string joint_name;
    std::string runtime_joint_name;
    bool standalone_rigid_body{false};
    std::array<double, 3> position_m{0.0, 0.0, 0.0};
    std::array<double, 4> quaternion_wxyz{1.0, 0.0, 0.0, 0.0};
    std::array<double, 3> linear_velocity_world_mps{0.0, 0.0, 0.0};
    std::array<double, 3> angular_velocity_world_radps{0.0, 0.0, 0.0};
    std::string expected_body_name;
};

struct PhysicsBundleJointContract {
    std::string robot_name;
    std::string joint_name;
    std::string runtime_joint_name;
    std::string joint_type; // "revolute" | "continuous" | "prismatic"
    std::string drive_mode; // "passive" | "position" | "velocity" | "effort"
    std::array<double, 3> expected_axis_in_child_frame{1.0, 0.0, 0.0};
    std::array<double, 3> expected_pos_in_child_frame{0.0, 0.0, 0.0};
    double reference_position{0.0};
    double initial_position{0.0};
    double initial_velocity{0.0};
    bool has_range_limits{false};
    double lower_limit{0.0};
    double upper_limit{0.0};
    bool has_force_range{false};
    double force_lower_limit{0.0};
    double force_upper_limit{0.0};
    double effort_limit{0.0};
    double damping{0.0};
    double armature{0.0};
    double friction_loss{0.0};
    std::string child_link_name;
    std::string expected_child_body_name;
};

enum class PhysicsBundleActuatorKind : std::uint8_t {
    Motor = 0,
    Position = 1,
    Velocity = 2,
    Affine = 3,
};

struct PhysicsBundleActuatorContract {
    std::int32_t control_index{-1};
    std::string actuator_name;
    std::string robot_name;
    std::string joint_name;
    std::string runtime_joint_name;
    std::string mode; // "position" | "velocity" | "direct" | "affine" | "effort"
    PhysicsBundleActuatorKind kind{PhysicsBundleActuatorKind::Motor};
    double initial_ctrl{0.0};
    double expected_gain0{1.0};
    std::array<double, 3> expected_biasprm{0.0, 0.0, 0.0};
    std::array<double, 6> gear{1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    bool has_control_range{false};
    double control_lower_limit{0.0};
    double control_upper_limit{0.0};
    bool has_force_range{false};
    double force_lower_limit{0.0};
    double force_upper_limit{0.0};
    double effort_limit{0.0};
    double affine_inherit_range{0.0};
};

enum class PhysicsBundleSensorKind : std::uint8_t {
    ImuOrientation = 0,
    ImuAngularVelocity = 1,
    ImuLinearVelocity = 2,
    ImuLinearAcceleration = 3,
    AngularMomentum = 4,
    ContactTouch = 5,
};

enum class PhysicsBundleSensorBindingTarget : std::uint8_t {
    Site = 0,
    Body = 1,
};

struct PhysicsBundleSensorContract {
    std::string robot_name;
    std::string link_name;
    std::string sensor_name;
    std::string runtime_sensor_name;
    PhysicsBundleSensorKind kind{PhysicsBundleSensorKind::ContactTouch};
    PhysicsBundleSensorBindingTarget binding_target{PhysicsBundleSensorBindingTarget::Site};
    std::size_t expected_dim{0};
    std::string expected_host_body_name;
    std::string expected_site_name;
    std::array<double, 3> expected_site_pos_m{0.0, 0.0, 0.0};
    std::array<double, 4> expected_site_quat_wxyz{1.0, 0.0, 0.0, 0.0};
    bool has_expected_site_radius{false};
    double expected_site_radius_m{0.01};
    double expected_interval_period_s{0.0};
    bool has_expected_cutoff{false};
    double expected_cutoff{0.0};
};

struct PhysicsBundleContract {
    // Already SHA-256-verified in-memory compiled physics XML payload (loaded exclusively via VFS).
    std::string compiled_xml_bytes;
    std::string virtual_xml_name{"compiled_model.xml"};

    // Expected compiled model topology dimensions from scene_descriptor.v1.json.
    std::size_t nq{0};
    std::size_t nv{0};
    std::size_t nu{0};
    std::size_t nbody{0};
    std::size_t njoint{0};
    std::size_t ngeom{0};
    std::size_t nsensor{0};
    std::size_t nhfield{0};
    std::size_t dynamic_weld_slot_count{0};
    std::size_t dynamic_connect_slot_count{0};

    // Expected core physics options.
    double fixed_time_step_s{0.002};
    std::array<double, 3> gravity_mps2{0.0, 0.0, -9.81};
    bool disable_gravity{false};

    // Structural & authoritative initial-state contract.
    std::vector<PhysicsBundleRobotContract> robots;
    std::vector<PhysicsBundleFloatingBaseContract> floating_bases;
    std::vector<PhysicsBundleJointContract> joints;
    std::vector<PhysicsBundleActuatorContract> actuators;

    // Cross-check tolerances (default strict f64: 1e-12).
    double numeric_tolerance{1e-12};
    double keyframe_tolerance{1e-12};

    // Expected solver / integrator options (appended to preserve aggregate order).
    std::string solver{"newton"};       // "pgs" | "cg" | "newton"
    std::string integrator{"euler"};    // "euler" | "rk4" | "implicit" | "implicitfast"
    std::string cone{"pyramidal"};      // "pyramidal" | "elliptic"
    std::string jacobian{"auto"};       // "dense" | "sparse" | "auto"
    int solver_iterations{100};
    int line_search_iterations{50};
    int no_slip_iterations{0};
    int convex_collision_iterations{35};
    double solver_tolerance{1.0e-8};
    double line_search_tolerance{0.01};
    double no_slip_tolerance{1.0e-6};
    double convex_collision_tolerance{1.0e-6};
    double impedance_ratio{1.0};
    bool enable_multiccd{true};
    bool disable_nativeccd{false};
    bool enable_sleep{false};
    bool enable_contact_override{false};
    std::string content_digest;
    std::vector<PhysicsBundleSensorContract> sensors;
};

struct PhysicsBundleVerifiedLinkPose {
    std::string robot_name;
    std::string link_name;
    std::string runtime_body_name;
    std::array<double, 3> position_m{0.0, 0.0, 0.0};
    std::array<double, 4> quaternion_wxyz{1.0, 0.0, 0.0, 0.0};
};

struct PhysicsBundleVerificationReport {
    bool ok{false};
    // "ok" | "backend_unavailable" | "model_load_failed" | "model_descriptor_mismatch" | "initial_state_mismatch"
    std::string error_code{"ok"};
    std::string error;

    std::size_t nq{0};
    std::size_t nv{0};
    std::size_t nu{0};
    std::size_t nbody{0};
    std::size_t njoint{0};
    std::size_t ngeom{0};
    std::size_t nsensor{0};
    std::size_t nhfield{0};

    bool has_initial_state_keyframe{false};
    double max_keyframe_qpos_diff{0.0};
    double max_keyframe_qvel_diff{0.0};
    double max_keyframe_ctrl_diff{0.0};

    // Model rest pose qpos0 (never mutated to initial_position) and authoritative t=0 state.
    std::vector<double> qpos0;
    std::vector<double> initial_qpos;
    std::vector<double> initial_qvel;
    std::vector<double> initial_ctrl;

    // Forward-kinematics link poses and contact count at t=0 after mj_forward() (without stepping time).
    std::vector<PhysicsBundleVerifiedLinkPose> link_world_poses;
    std::uint64_t contact_count{0};
};

} // namespace gobot
