#pragma once

#include "planning_retime.hpp"
#include "planning_world.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace gobot::planning {

enum class CartesianMotionType : int {
    Linear = 0,
    Circular = 1,
};

struct CartesianWaypointNative {
    CartesianMotionType motion_type = CartesianMotionType::Linear;
    Vec3 position = Vec3::Zero();
    bool has_rotation = false;
    Mat3 rotation = Mat3::Identity();
    bool has_via_position = false;
    Vec3 via_position = Vec3::Zero();
    double blend_radius = 0.0;
};

struct CartesianPlanConfigNative {
    double max_step = 0.01;
    double max_rot_step = 0.05;
    double max_pos_error = 1e-3;
    double max_rot_error = 1e-2;
    double jump_threshold_revolute = 0.5;
    double jump_threshold_prismatic = 0.2;
    int max_subdivision_depth = 4;
    int ik_iterations = 30;
    double ik_damping = 1e-3;
    bool avoid_collisions = true;
    double margin = 0.002;
    bool has_world_margin = false;
    double world_margin = 0.002;
    bool strict_ccd = false;
    int collision_substeps = 4;
    int spline_order = 3;
    double velocity_scale = 1.0;
    double acceleration_scale = 1.0;
    double jerk_scale = 1.0;
    bool stop_at_endpoints = true;
    bool hold_orientation = false;
    bool verify_original = true;

    double effective_world_margin() const {
        return has_world_margin ? world_margin : margin;
    }
};

struct CartesianPlanRequestNative {
    Eigen::VectorXd start_q;
    int link_id = -1;
    Vec3 tcp_offset_position = Vec3::Zero();
    Mat3 tcp_offset_rotation = Mat3::Identity();
    std::vector<CartesianWaypointNative> waypoints;
    std::vector<uint8_t> active_mask;  // empty => all joints active
    CartesianPlanConfigNative config;
};

struct CartesianPlanResultNative {
    bool success = false;
    bool has_trajectory = false;
    TrajectoryNative trajectory;
    double fraction = 0.0;
    int completed_waypoints = 0;
    double max_pos_error = 0.0;
    double max_rot_error = 0.0;
    uint64_t world_version = 0;
    std::string reason;
    // Timing breakdown matching PlanDiagnosticsNative
    double total_ms = 0.0;
    double ik_ms = 0.0;
    double retime_ms = 0.0;
    double validate_ms = 0.0;
};

namespace cartesian_detail {

struct CartesianPrimitive {
    enum class Kind { Linear = 0, CircularArc = 1, BlendBezier = 2 };
    Kind kind = Kind::Linear;

    // Linear endpoints
    Vec3 p0 = Vec3::Zero();
    Vec3 p1 = Vec3::Zero();

    // Circular arc: p(tau) = arc_center + arc_radius * (cos(ang)*arc_u + sin(ang)*arc_v)
    // where ang = arc_angle0 + tau * arc_angle_span, arc_angle_span > 0.
    Vec3 arc_center = Vec3::Zero();
    Vec3 arc_u = Vec3::UnitX();
    Vec3 arc_v = Vec3::UnitY();
    double arc_radius = 0.0;
    double arc_angle0 = 0.0;
    double arc_angle_span = 0.0;
    bool has_via_tau = false;
    double arc_via_tau = 0.5;

    // Cubic Bezier blend
    Vec3 bez[4] = {Vec3::Zero(), Vec3::Zero(), Vec3::Zero(), Vec3::Zero()};

    double arc_length = 0.0;

    // Orientation interpolation: R(tau) = r0 * exp(tau * rot_phi)
    bool has_rot = false;
    bool dynamic_r0 = false;
    double dynamic_r1_frac = 1.0;
    Mat3 r0 = Mat3::Identity();
    Mat3 r1 = Mat3::Identity();
    Vec3 rot_phi = Vec3::Zero();
    double rot_angle = 0.0;

    // Progress & corner metadata
    double progress_start = 0.0;
    double progress_end = 0.0;
    bool stop_at_end = false;
    int orig_waypoint_idx = 0;
    bool is_blend = false;

    void set_rotations(const Mat3& R_start, const Mat3& R_end);
    Vec3 eval_pos(double tau) const;
    Vec3 eval_tangent(double tau) const;
    Mat3 eval_rot(double tau) const;
    double compute_bezier_length() const;
    double closest_pos_tau(const Vec3& p, double tau0, double tau1) const;
    double closest_rot_tau(const Mat3& R, double tau0, double tau1) const;
    double eval_coupled_error(const Vec3& p, const Mat3& R, double tau0, double tau1,
                              double eps_p, double eps_r,
                              double& out_pos_err, double& out_rot_err) const;
};

void unwrap_revolute_near(Eigen::VectorXd& q,
                          const Eigen::VectorXd& q_prev,
                          const Eigen::VectorXd& lo,
                          const Eigen::VectorXd& hi,
                          const std::vector<uint8_t>& is_pris,
                          const std::vector<uint8_t>& active_mask);

struct TCPDeviationCheckResult {
    bool ok = true;
    double max_pos_err = 0.0;
    double max_rot_err = 0.0;
    std::vector<int> bad_segments;
    std::string reason;
};

TCPDeviationCheckResult verify_spline_tcp_deviation(
    const WorldSnapshot& snap,
    int link_id,
    const Vec3& tcp_pos_local,
    const Mat3& tcp_rot_local,
    const TrajectoryNative& traj,
    const std::vector<CartesianPrimitive>& prims,
    const std::vector<int>& seg_prim_idx,
    const std::vector<double>& seg_tau0,
    const std::vector<double>& seg_tau1,
    double max_pos_error,
    double max_rot_error);

struct CartesianKnot {
    Eigen::VectorXd q;
    int prim_idx = 0;
    double tau = 0.0;
    double progress = 0.0;
    bool is_stop = false;
    int depth = 0;
    int completed_waypoints = 0;
};

struct PrefixVerifyResult {
    bool ok = false;
    TrajectoryNative trajectory;
    double max_pos_err = 0.0;
    double max_rot_err = 0.0;
    double retime_ms = 0.0;
    double validate_ms = 0.0;
    int earliest_bad_seg = -1;
    std::string reason;
};

PrefixVerifyResult finalize_and_verify_cartesian_prefix(
    const WorldSnapshot& snap,
    int link_id,
    const Vec3& tcp_pos_local,
    const Mat3& tcp_rot_local,
    const std::vector<uint8_t>& active_mask,
    const CartesianPlanConfigNative& cfg,
    const Eigen::VectorXd& margins,
    const std::vector<CartesianPrimitive>& prims,
    std::vector<CartesianKnot> knots);

}  // namespace cartesian_detail

CartesianPlanResultNative plan_cartesian_path_on_snapshot(
    const WorldSnapshot& snap,
    const CartesianPlanRequestNative& req);

enum class PreviewIKStatus {
    Ok = 0,            // Pose reached within tolerance and collision/margin free (green)
    Collision = 1,     // Pose reached within tolerance but violates collision/margin/ESDF (orange)
    PoseNotSolved = 2, // Local IK did not converge within pose tolerance (red)
};

struct PreviewIKConfigNative {
    double pos_tol = 1e-3;
    double rot_tol = 1e-2;
    double margin = 0.0;
    double world_margin = -1.0;  // < 0 => same as margin
    int ik_iterations = 40;
    double ik_damping = 1e-3;
    bool avoid_collisions = true;
    bool verify_original = true;
    bool check_rotation = true;
};

struct PreviewIKResultNative {
    PreviewIKStatus status = PreviewIKStatus::PoseNotSolved;
    Eigen::VectorXd q;
    double pos_err = 0.0;
    double rot_err = 0.0;
    double min_distance = std::numeric_limits<double>::infinity();
    std::string collision_pair;
    // World-space witnesses for the reported distance, valid only when has_witness is true.
    Vec3 witness_a = Vec3::Zero();
    Vec3 witness_b = Vec3::Zero();
    bool has_witness = false;
    std::string reason;
};

PreviewIKResultNative solve_ik_preview_on_snapshot(
    const WorldSnapshot& snap,
    int link_id,
    const Vec3& tcp_pos_local,
    const Mat3& tcp_rot_local,
    const Vec3& target_pos,
    const Mat3& target_rot,
    const Eigen::VectorXd& q_seed,
    const std::vector<uint8_t>& active_mask,
    const PreviewIKConfigNative& preview_cfg,
    const std::vector<Eigen::VectorXd>& fallback_seeds = {});

std::size_t gobot_planning_cartesian_plan_request_size() noexcept;
std::size_t gobot_planning_cartesian_plan_request_align() noexcept;
std::size_t gobot_planning_preview_ik_result_size() noexcept;
std::size_t gobot_planning_preview_ik_result_align() noexcept;

}  // namespace gobot::planning
