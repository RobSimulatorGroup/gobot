#pragma once

#include "planning_retime.hpp"
#include "planning_world.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace gobot::planning {

struct ManifoldPointEval {
    bool ok = true;
    bool antipodal = false;
    double phi = 0.0;        // normalized violation: <= 1.0 iff satisfied
    double pos_err = 0.0;
    double rot_err = 0.0;
    double pos_inv_tol = 0.0;
    double rot_inv_tol = 0.0;
    double rot_angle = 0.0;  // true SO(3) geodesic error angle (for Jacobian scaling near pi)
    bool needs_jinv_scale = false;
};

struct ManifoldSplineCheckResult {
    bool ok = true;
    double max_pos_err = 0.0;
    double max_rot_err = 0.0;
    std::vector<int> bad_segments;
    std::string reason;
};

namespace manifold_detail {

void validate_manifold_specs(const WorldSnapshot& snap,
                             const std::vector<PoseConstraintSpec>& constraints);

ManifoldPointEval eval_constraint_norm(const PoseConstraintSpec& c,
                                       const Vec3* body_pos,
                                       const Mat3* body_rot,
                                       double tol_scale = 1.0);

bool is_on_manifold(const WorldSnapshot& snap,
                    const double* q,
                    const std::vector<PoseConstraintSpec>& constraints,
                    double tol_scale = 1.0,
                    bool* out_antipodal = nullptr);

bool project_onto_manifold(const WorldSnapshot& snap,
                           const std::vector<PoseConstraintSpec>& constraints,
                           const std::vector<uint8_t>& active_mask,
                           const Eigen::VectorXd& q_in,
                           Eigen::VectorXd& q_out,
                           double max_disp = std::numeric_limits<double>::infinity(),
                           double target_tol_scale = 0.35,
                           int max_iters = 25,
                           const std::atomic<bool>* cancel_flag = nullptr);

}  // namespace manifold_detail

ManifoldSplineCheckResult verify_spline_manifold_constraints(
    const WorldSnapshot& snap,
    const TrajectoryNative& traj,
    const std::vector<PoseConstraintSpec>& constraints,
    bool is_polyline = false);

RRTResultNative plan_constrained_birrt(
    const WorldSnapshot& snap,
    const Eigen::VectorXd& start,
    const Eigen::VectorXd& goal,
    const std::vector<PoseConstraintSpec>& constraints,
    const std::vector<uint8_t>& active_mask,
    double margin,
    double world_margin,
    double step_size,
    int max_iterations,
    double timeout_s,
    uint64_t rng_seed,
    bool verify_original,
    int shortcut_iters,
    int output_waypoints,
    const std::atomic<bool>* cancel_flag = nullptr);

std::size_t gobot_planning_manifold_spline_check_result_size() noexcept;
std::size_t gobot_planning_manifold_spline_check_result_align() noexcept;

}  // namespace gobot::planning
