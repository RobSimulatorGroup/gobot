#pragma once

#include <Eigen/Core>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace gobot::planning {

using RowMatrixXd = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

struct TrajectoryNative {
    Eigen::VectorXd times;        // (T,)
    RowMatrixXd positions;        // (T, J)
    RowMatrixXd velocities;       // (T, J)
    RowMatrixXd accelerations;    // (T, J)
    bool has_dt = false;
    double dt = 0.0;
    int spline_order = 3;         // 3 = cubic Hermite (C^1), 5 = quintic Hermite (C^2)

    int num_waypoints() const { return static_cast<int>(positions.rows()); }
    int num_joints() const { return static_cast<int>(positions.cols()); }
    double duration() const {
        return times.size() > 0 ? (times(times.size() - 1) - times(0)) : 0.0;
    }

    // Shared single-time evaluator supporting both cubic (order 3) and C^2 quintic (order 5) splines.
    void sample_single(double t, Eigen::VectorXd& pos,
                       Eigen::VectorXd* vel = nullptr,
                       Eigen::VectorXd* acc = nullptr,
                       Eigen::VectorXd* jerk = nullptr) const;

    // Shared batch evaluator for arrays of query times ts[0..S-1].
    void sample_batch(const double* ts, int64_t S,
                      double* out_pos,
                      double* out_vel = nullptr,
                      double* out_acc = nullptr,
                      double* out_jerk = nullptr) const;

    // Build flat sample array [((T-1)*substeps + 1), J] uniformly spaced in time per segment.
    void sample_segments(int substeps, std::vector<double>& out_samples) const;
};

struct BoundsCheckResult {
    bool ok = true;
    std::string reason;
    std::vector<int> bad_segments;
};

// Unified trajectory execution certification tolerances shared across:
// - OnlineTrajectoryExecutor::certify_candidate_plan()
// - Editor EvaluateTrajectoryExecutionEligibility()
// - Python PlanningWorld.certify_trajectory_as_plan_result()
struct TrajectoryCertificationTolerances {
    static constexpr double kTimeOriginTol = 1e-12;
    static constexpr double kLockedPosTol = 1e-9;
    static constexpr double kLockedVelTol = 1e-9;
    static constexpr double kLockedAccTol = 1e-9;
    static constexpr double kEndpointVelTol = 1e-6;
    static constexpr double kEndpointAccTol = 1e-5;
};

struct LockedJointCheckResult {
    bool ok = true;
    int bad_joint = -1;
    int bad_segment = -1;
    double max_pos_err = 0.0;
    double max_vel_err = 0.0;
    double max_acc_err = 0.0;
    std::string reason;
};

// Certifies that every locked joint (active_mask[j] == 0) remains continuously invariant across
// every cubic/quintic spline segment (not just at discrete waypoints), verifying continuous
// position deviation relative to expected_locked_q (or positions(0, j) when null), continuous
// velocity peak, and (for order-5 quintic trajectories) continuous acceleration peak.
LockedJointCheckResult check_locked_joints_continuous(
    const TrajectoryNative& traj,
    const std::vector<uint8_t>& active_mask,
    const Eigen::VectorXd* expected_locked_q = nullptr,
    const std::vector<std::string>* joint_names = nullptr,
    double pos_tol = TrajectoryCertificationTolerances::kLockedPosTol,
    double vel_tol = TrajectoryCertificationTolerances::kLockedVelTol,
    double acc_tol = TrajectoryCertificationTolerances::kLockedAccTol);

namespace retime_detail {

void hermite_segment_peaks(const double* d, const double* v0, const double* v1,
                           int J, double h, double* max_v, double* max_a);

// Certified feasible cubic Hermite segment duration search (returns nullopt if infeasible).
std::optional<double> find_feasible_hermite_dt(
    const double* d, const double* v0, const double* v1,
    int J, const Eigen::VectorXd& vmax, const Eigen::VectorXd& amax,
    const double* p0 = nullptr, const double* p1 = nullptr,
    const Eigen::VectorXd* lower_limits = nullptr, const Eigen::VectorXd* upper_limits = nullptr);

// Certified feasible quintic Hermite segment duration search (handles non-zero fixed v0, a0).
std::optional<double> find_feasible_quintic_dt(
    const double* p0, const double* v0, const double* a0,
    const double* p1, const double* v1, const double* a1,
    int J, const Eigen::VectorXd& vmax, const Eigen::VectorXd& amax, const Eigen::VectorXd& jmax,
    double h_hint,
    const Eigen::VectorXd* lower_limits = nullptr, const Eigen::VectorXd* upper_limits = nullptr);

TrajectoryNative retime_candidate(const RowMatrixXd& positions,
                                  const Eigen::VectorXd& velocity_limits,
                                  const Eigen::VectorXd& acceleration_limits,
                                  bool stop_at_endpoints = true,
                                  bool has_dt = false,
                                  double dt = 0.0,
                                  const Eigen::VectorXd* knot_velocity_scales = nullptr,
                                  const Eigen::VectorXd* jerk_limits = nullptr,
                                  int spline_order = 3,
                                  const Eigen::VectorXd* start_velocity = nullptr,
                                  const Eigen::VectorXd* start_acceleration = nullptr,
                                  const Eigen::VectorXd* lower_limits = nullptr,
                                  const Eigen::VectorXd* upper_limits = nullptr);

}  // namespace retime_detail

BoundsCheckResult check_trajectory_bounds(const TrajectoryNative& traj,
                                          const Eigen::VectorXd& velocity_limits,
                                          const Eigen::VectorXd& acceleration_limits,
                                          bool check_velocity = true,
                                          bool check_acceleration = true,
                                          double tol = 1e-5,
                                          const Eigen::VectorXd* lower_limits = nullptr,
                                          const Eigen::VectorXd* upper_limits = nullptr,
                                          const Eigen::VectorXd* jerk_limits = nullptr,
                                          bool check_jerk = true);

enum class RetimerType { Builtin, Toppra };

inline RetimerType parse_retimer_type(const std::string& name) {
    if (name == "builtin") return RetimerType::Builtin;
    if (name == "toppra") return RetimerType::Toppra;
    throw std::invalid_argument("retimer must be 'builtin' or 'toppra'");
}

inline std::string retimer_type_name(RetimerType retimer) {
    return (retimer == RetimerType::Toppra) ? "toppra" : "builtin";
}

bool gobot_planning_has_toppra() noexcept;

enum class ToppraSolvePath {
    StandardOrder3,
    StandardOrder5,
    CollinearSCurveOrder5,
    CurvedJerkOrder5,
    Step1FallbackOrder5,
};

inline std::string toppra_solve_path_name(ToppraSolvePath path) {
    switch (path) {
        case ToppraSolvePath::StandardOrder3: return "standard_order3";
        case ToppraSolvePath::StandardOrder5: return "standard_order5";
        case ToppraSolvePath::CollinearSCurveOrder5: return "collinear_scurve_order5";
        case ToppraSolvePath::CurvedJerkOrder5: return "curved_jerk_order5";
        case ToppraSolvePath::Step1FallbackOrder5: return "step1_fallback_order5";
    }
    return "unknown";
}

// Contract invariant:
//   (solve_path == ToppraSolvePath::Step1FallbackOrder5) == used_fallback == !fallback_reason.empty()
struct ToppraRetimeDiagnostics {
    ToppraSolvePath solve_path = ToppraSolvePath::StandardOrder3;
    int local_refine_iters = 0;
    double final_alpha = 1.0;
    bool used_fallback = false;
    std::string fallback_reason;
};

struct ToppraRetimeOutput {
    TrajectoryNative trajectory;
    std::vector<int> waypoint_indices;      // size = input T: maps input waypoint k -> row in trajectory.positions
    std::vector<int> segment_to_input_seg;  // size = trajectory.num_waypoints() - 1: maps output seg -> input seg
    ToppraRetimeDiagnostics diagnostics;
    // If false, trajectory is an uncertified candidate for internal analysis only.
    bool head_feasible = true;
    bool cancelled = false;
    bool timed_out = false;
};

ToppraRetimeOutput retime_candidate_toppra(
    const RowMatrixXd& positions,
    const Eigen::VectorXd& velocity_limits,
    const Eigen::VectorXd& acceleration_limits,
    bool stop_at_endpoints,
    const Eigen::VectorXd* knot_velocity_scales = nullptr,
    const Eigen::VectorXd* jerk_limits = nullptr,
    int spline_order = 3,
    const Eigen::VectorXd* lower_limits = nullptr,
    const Eigen::VectorXd* upper_limits = nullptr,
    const Eigen::VectorXd* start_velocity = nullptr,
    const Eigen::VectorXd* start_acceleration = nullptr,
    const std::chrono::steady_clock::time_point* deadline = nullptr,
    const std::atomic<bool>* cancel_flag = nullptr);

// Certifies a TOPP-RA candidate against Head feasibility, exact start-boundary preservation,
// and continuous full-trajectory bounds (Head, Tail, and junction splice: pos/vel/acc/jerk).
// Throws std::invalid_argument on any violation; keeps internal retime_candidate_toppra()
// non-throwing so MotionPlannerNative::finalize_trajectory can damp/recover candidates.
void certify_toppra_output(
    const ToppraRetimeOutput& out,
    const Eigen::VectorXd& velocity_limits,
    const Eigen::VectorXd& acceleration_limits,
    int spline_order,
    const Eigen::VectorXd* jerk_limits = nullptr,
    const Eigen::VectorXd* start_velocity = nullptr,
    const Eigen::VectorXd* start_acceleration = nullptr,
    const Eigen::VectorXd* lower_limits = nullptr,
    const Eigen::VectorXd* upper_limits = nullptr);

TrajectoryNative retime_trajectory(const RowMatrixXd& positions,
                                   const Eigen::VectorXd& velocity_limits,
                                   const Eigen::VectorXd& acceleration_limits,
                                   bool stop_at_endpoints = true,
                                   bool has_dt = false,
                                   double dt = 0.0,
                                   const Eigen::VectorXd* knot_velocity_scales = nullptr,
                                   const Eigen::VectorXd* jerk_limits = nullptr,
                                   int spline_order = 3,
                                   const Eigen::VectorXd* start_velocity = nullptr,
                                   const Eigen::VectorXd* start_acceleration = nullptr,
                                   const Eigen::VectorXd* lower_limits = nullptr,
                                   const Eigen::VectorXd* upper_limits = nullptr,
                                   RetimerType retimer = RetimerType::Builtin);

void validate_slice_input(const TrajectoryNative& traj);

// Exact Hermite suffix slicing at `t_anchor` in [times[0], times[T-1]].
// Restricting a cubic (order 3) or quintic (order 5) Hermite segment to [t_anchor, times[k+1]]
// is mathematically identical to the Hermite segment with endpoints sampled at t_anchor and times[k+1].
// Returned trajectory always starts at times[0] == 0.0 and has >= 2 knots.
TrajectoryNative slice_trajectory_suffix(const TrajectoryNative& traj, double t_anchor);

// Exact Hermite interval slicing on [t_start, t_end] within [times[0], times[T-1]].
// Retains exact endpoint (p, v, a) at t_start and t_end plus all interior knots strictly inside
// (t_start, t_end), shifted so out.times[0] == 0.0. Returns a 2-knot zero-duration slice when
// t_end <= t_start + 1e-12. Used to validate execution prefixes before scheduled handoff.
TrajectoryNative slice_trajectory_interval(const TrajectoryNative& traj, double t_start, double t_end);

struct TrajectoryAnchorMatch {
    double t_anchor = 0.0;
    double pos_err = 0.0;
    double vel_err = 0.0;
    bool ambiguous = false;  // true when multiple separated timestamps match (e.g. reversal/pause)
};

TrajectoryAnchorMatch find_anchor_on_trajectory(
    const TrajectoryNative& traj, const Eigen::VectorXd& q_now, const Eigen::VectorXd& dq_now);

std::size_t gobot_planning_trajectory_native_size() noexcept;
std::size_t gobot_planning_trajectory_native_align() noexcept;

}  // namespace gobot::planning
