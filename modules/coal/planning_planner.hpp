#pragma once

#include "planning_cartesian.hpp"
#include "planning_manifold.hpp"
#include "planning_retime.hpp"
#include "planning_sqp.hpp"
#include "planning_world.hpp"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace gobot::planning {

struct SolverConfigNative {
    int waypoints = 16;
    double margin = 0.002;
    bool has_world_margin = false;
    double world_margin = 0.002;
    int collision_substeps = 8;
    double max_segment_length = 0.0;  // <= 0 means disabled
    int iterations = 40;
    bool stop_at_endpoints = false;
    bool first_feasible = true;
    bool use_global_seeding = true;
    int num_seeds = 1;
    double rrt_timeout_s = 0.35;
    double rrt_step_size = 0.25;
    int rrt_max_iterations = 4000;
    int rrt_shortcut_iters = 64;
    double velocity_scale = 1.0;
    double acceleration_scale = 1.0;
    double jerk_scale = 1.0;
    int spline_order = 3;
    bool strict_ccd = false;
    bool has_dt = false;
    double dt = 0.0;
    bool retime = true;
    RetimerType retimer = RetimerType::Builtin;

    double effective_world_margin() const {
        return has_world_margin ? world_margin : margin;
    }
};

void validate_toppra_config(const SolverConfigNative& cfg, bool has_start_bc);

struct MotionPlanRequestNative {
    // Start: either joint config or pose constraint targets.
    bool start_is_pose = false;
    Eigen::VectorXd start_q;
    std::vector<PoseConstraintSpec> start_poses;
    bool has_start_seed = false;
    Eigen::VectorXd start_seed;

    // Goal: one or more joint configs, or one or more pose constraint target sets (GoalSet).
    bool goal_is_pose = false;
    std::vector<Eigen::VectorXd> goal_qs;
    std::vector<std::vector<PoseConstraintSpec>> goal_pose_sets;
    bool has_goal_seed = false;
    Eigen::VectorXd goal_seed;

    // Optional waypoint constraints, global manifold constraints, initial trajectory seed, and active joint mask.
    std::vector<std::pair<int, std::vector<PoseConstraintSpec>>> pose_constraints;
    std::vector<PoseConstraintSpec> manifold_constraints;
    std::vector<std::pair<int, Eigen::VectorXd>> joint_targets;
    bool has_seed = false;
    RowMatrixXd seed;
    std::string seed_strategy_label;  // optional label override for user seed (e.g. "warm_start")
    std::vector<uint8_t> active_mask;  // empty => all joints active

    // Optional initial velocity / quintic acceleration boundary constraints at t = 0.
    bool has_start_velocity = false;
    Eigen::VectorXd start_velocity;
    bool has_start_acceleration = false;
    Eigen::VectorXd start_acceleration;
    double dt_start_smooth = 0.0;  // optional virtual-predecessor dt hint for SQP smoothness

    SolverConfigNative config;
};

struct ReplanRequestNative {
    Eigen::VectorXd q_now;
    Eigen::VectorXd dq_now;
    bool has_ddq_now = false;
    Eigen::VectorXd ddq_now;

    bool has_prev_traj = false;
    TrajectoryNative prev_traj;
    bool has_t_on_prev = false;
    double t_on_prev = 0.0;
    bool reuse_if_valid = true;

    // Optional new goal. When omitted (!has_goal) and has_prev_traj is true, keeps prev_traj's final joint config.
    bool has_goal = false;
    bool goal_is_pose = false;
    std::vector<Eigen::VectorXd> goal_qs;
    std::vector<std::vector<PoseConstraintSpec>> goal_pose_sets;
    bool has_goal_seed = false;
    Eigen::VectorXd goal_seed;

    std::vector<std::pair<int, std::vector<PoseConstraintSpec>>> pose_constraints;
    std::vector<PoseConstraintSpec> manifold_constraints;
    std::vector<std::pair<int, Eigen::VectorXd>> joint_targets;
    std::vector<uint8_t> active_mask;  // empty => all joints active

    SolverConfigNative config;
    double time_budget_s = 0.0;  // <= 0 disables total deadline
};

struct BrakingRequestNative {
    Eigen::VectorXd q_now;
    Eigen::VectorXd dq_now;
    bool has_ddq_now = false;
    Eigen::VectorXd ddq_now;
    std::vector<uint8_t> active_mask;  // empty => all joints active
    std::vector<PoseConstraintSpec> manifold_constraints;
    SolverConfigNative config;
    double time_budget_s = 0.0;  // <= 0 disables total deadline
};

enum class StrictCCDResult { NotRun, Passed, Failed };

struct TrajectoryValidationNative {
    StrictCCDResult strict_ccd = StrictCCDResult::NotRun;
    bool ok = false;
    bool cancelled = false;
    std::string reason;
    std::vector<int> bad_segments;
    std::vector<int> manifold_bad_segments;
};

struct PlanDiagnosticsNative {
    StrictCCDResult strict_ccd = StrictCCDResult::NotRun;
    double total_ms = 0.0;
    double ik_ms = 0.0;
    double seed_ms = 0.0;
    double sqp_ms = 0.0;
    double validate_ms = 0.0;
    double retime_ms = 0.0;
    int qp_calls = 0;
    int sqp_iterations = 0;
    bool timed_out = false;
    bool cancelled = false;
    std::string seed_strategy = "straight";
    std::string retimer_solve_path;
    bool retimer_used_fallback = false;
    std::string retimer_fallback_reason;
    std::vector<double> witnesses;  // flat [K * 6]
};

struct PlanResultNative {
    bool success = false;
    TrajectoryNative trajectory;
    bool has_initial_positions = false;
    RowMatrixXd initial_positions;
    std::vector<int> waypoint_indices;  // maps original waypoint index k -> row index in trajectory.positions
    int goal_index = 0;
    uint64_t world_version = 0;
    std::string reason;
    PlanDiagnosticsNative diagnostics;
};

struct CandidatePathNative {
    RowMatrixXd positions;
    int goal_index = 0;
    std::string seed_strategy = "gpu_lbfgs";
    bool has_initial_positions = false;
    RowMatrixXd initial_positions;
};

struct CandidateBatchItemNative {
    MotionPlanRequestNative request;
    std::vector<CandidatePathNative> candidates;
};

struct CandidateBatchResultNative {
    PlanResultNative plan;
    int accepted_candidate_index = -1;  // 0..M-1 if a GPU candidate passed, -1 if none passed
    bool used_cpu_fallback = false;
    double verify_ms = 0.0;
    double fallback_ms = 0.0;
};

struct FinalizeResultNative {
    StrictCCDResult strict_ccd = StrictCCDResult::NotRun;
    bool success = false;
    bool cancelled = false;
    TrajectoryNative trajectory;
    std::vector<int> waypoint_indices;  // maps original positions_in row k -> row index in trajectory.positions
    double retime_ms = 0.0;
    std::string reason;
    std::string retimer_solve_path;
    bool retimer_used_fallback = false;
    std::string retimer_fallback_reason;
};

struct ConfigurationClearanceNative {
    bool valid = false;
    bool mesh_intersection = false;
    bool is_self = false;
    bool margin_violation = false;
    double min_distance = std::numeric_limits<double>::infinity();
    double required_margin = 0.0;
    std::string shape_pair;
    // World-space witnesses for the reported minimum clearance, valid only when has_witness is true.
    bool has_witness = false;
    Vec3 witness_a = Vec3::Zero();
    Vec3 witness_b = Vec3::Zero();
};

struct TrajectorySampledClearanceNative {
    bool valid = false;
    bool mesh_intersection = false;
    bool is_self = false;
    bool margin_violation = false;
    double min_distance = std::numeric_limits<double>::infinity();
    double required_margin = 0.0;
    double worst_time = 0.0;
    std::string shape_pair;
    // World-space witnesses for the reported sampled minimum clearance, valid only when has_witness is true.
    bool has_witness = false;
    Vec3 witness_a = Vec3::Zero();
    Vec3 witness_b = Vec3::Zero();
    int samples_checked = 0;
    // Per-sample clearance profile recorded during the trajectory sweep (length == samples_checked when valid).
    std::vector<double> sample_times;
    std::vector<double> sample_min_distances;
    std::vector<double> sample_required_margins;
    std::vector<uint8_t> sample_is_self;
    std::vector<uint8_t> sample_mesh_intersection;
    std::vector<uint8_t> sample_margin_violation;
};

FinalizeResultNative finalize_trajectory(
    const WorldSnapshot& snap,
    const RowMatrixXd& positions_in,
    const SolverConfigNative& cfg,
    const std::vector<PoseConstraintSpec>* manifold_constraints = nullptr,
    const std::vector<uint8_t>* active_mask = nullptr,
    const Eigen::VectorXd* start_velocity = nullptr,
    const Eigen::VectorXd* start_acceleration = nullptr,
    const std::chrono::steady_clock::time_point* deadline = nullptr,
    const std::atomic<bool>* cancel_flag = nullptr);

ConfigurationClearanceNative evaluate_configuration_clearance(
    const WorldSnapshot& snap,
    const Eigen::VectorXd& q,
    double margin,
    double world_margin,
    bool verify_original = true);

TrajectorySampledClearanceNative evaluate_trajectory_sampled_clearance(
    const WorldSnapshot& snap,
    const TrajectoryNative& traj,
    double margin,
    double world_margin,
    int substeps_per_segment = 8,
    bool verify_original = true,
    const std::atomic<bool>* cancel_flag = nullptr);

struct TrajectoryCertificationOptions {
    bool allow_zero_duration_segments = false;
    bool require_matching_spline_order = true;
    bool require_stationary_start = false;
    bool require_stationary_goal = false;
    bool fail_fast = false;
};

struct TrajectoryCertificationNative {
    bool ok = false;
    bool structurally_valid = false;
    bool cancelled = false;
    bool timing_valid = false;
    bool inactive_joints_locked = false;
    bool stationary_start = false;
    bool stationary_goal = false;
    bool dynamics_and_collision_ok = false;
    StrictCCDResult strict_ccd = StrictCCDResult::NotRun;
    std::string reason;
    std::vector<int> bad_segments;
    std::vector<int> manifold_bad_segments;
};

// Full continuous certification of an arbitrary cubic/quintic trajectory on a pinned WorldSnapshot:
// checks continuous position/velocity/acceleration/(quintic jerk) bounds, dense joint limits,
// convex + original triangle mesh + ESDF clearance, continuous strict_ccd, and manifold constraints.
TrajectoryValidationNative validate_trajectory_on_snapshot(
    const WorldSnapshot& snap,
    const TrajectoryNative& traj,
    const SolverConfigNative& cfg,
    const std::vector<PoseConstraintSpec>* manifold_constraints = nullptr,
    const std::atomic<bool>* cancel_flag = nullptr,
    bool check_bounds = true);

// Unified execution-grade certification shared by OnlineTrajectoryExecutor, Editor eligibility
// checks, and Python PlanningWorld.certify_trajectory_as_plan_result(). Enforces strict time origin
// (|t0| <= 1e-12), continuous locked-joint invariance (<= 1e-9 across all spline segments),
// stationary start/goal tolerances (|v| <= 1e-6, quintic |a| <= 1e-5), and full continuous
// dynamics/limits/collision/CCD/manifold verification via validate_trajectory_on_snapshot().
TrajectoryCertificationNative certify_trajectory_on_snapshot(
    const WorldSnapshot& snap,
    const TrajectoryNative& traj,
    const SolverConfigNative& cfg,
    const std::vector<uint8_t>* active_mask = nullptr,
    const Eigen::VectorXd* expected_locked_q = nullptr,
    const std::vector<PoseConstraintSpec>* manifold_constraints = nullptr,
    const TrajectoryCertificationOptions& opts = {},
    const std::atomic<bool>* cancel_flag = nullptr);

// Standalone C++ MotionPlanner operating on thread-safe immutable PlanningWorld snapshots.
// Can be called directly from C++ (e.g. gobot_editor, C++ tests) or via Python bindings.
class MotionPlannerNative {
public:
    explicit MotionPlannerNative(std::shared_ptr<PlanningWorld> world);

    std::shared_ptr<PlanningWorld> world() const { return world_; }

    IKResultNative solve_ik(const std::vector<PoseConstraintSpec>& targets,
                            const Eigen::VectorXd* seed = nullptr,
                            const std::vector<uint8_t>* active_mask = nullptr,
                            double margin = 0.002,
                            std::optional<double> world_margin = std::nullopt,
                            int iterations = 40,
                            int num_seeds = 1,
                            bool verify_original = true,
                            uint64_t rng_seed = 0) const;

    PlanResultNative plan(const MotionPlanRequestNative& req,
                          const std::atomic<bool>* cancel_flag = nullptr) const;

    PlanResultNative plan_with_snapshot(const WorldSnapshot& snap,
                                        const MotionPlanRequestNative& req,
                                        const std::chrono::steady_clock::time_point* deadline = nullptr,
                                        const std::atomic<bool>* cancel_flag = nullptr) const;

    PlanResultNative replan(const ReplanRequestNative& req,
                            const std::atomic<bool>* cancel_flag = nullptr) const;

    PlanResultNative replan_with_snapshot(const WorldSnapshot& snap,
                                          const ReplanRequestNative& req,
                                          const std::atomic<bool>* cancel_flag = nullptr) const;

    // Generate a dynamics- and continuous-collision-certified safe braking trajectory from
    // (q_now, dq_now[, ddq_now]) to a complete stationary rest (v_end = 0[, a_end = 0]) on a
    // pinned WorldSnapshot. Returns success=false with an explicit reason if no certified
    // braking trajectory exists (never returns an uncertified trajectory).
    PlanResultNative plan_braking_trajectory(const BrakingRequestNative& req,
                                             const std::atomic<bool>* cancel_flag = nullptr) const;

    PlanResultNative plan_braking_trajectory_with_snapshot(const WorldSnapshot& snap,
                                                           const BrakingRequestNative& req,
                                                           const std::atomic<bool>* cancel_flag = nullptr) const;

    CartesianPlanResultNative plan_cartesian_path(const CartesianPlanRequestNative& req) const;

    std::vector<PlanResultNative> plan_batch(const std::vector<MotionPlanRequestNative>& requests,
                                             int chunk_size = 64) const;

    std::vector<PlanResultNative> plan_batch_with_snapshot(const WorldSnapshot& snap,
                                                           const std::vector<MotionPlanRequestNative>& requests,
                                                           int chunk_size = 64) const;

    std::vector<CandidateBatchResultNative> finalize_candidates_batch(
        const WorldSnapshot& snap,
        const std::vector<CandidateBatchItemNative>& items,
        bool cpu_fallback_on_fail = true) const;

private:
    static std::vector<uint8_t> resolve_mask(const WorldSnapshot& snap, const std::vector<uint8_t>* mask_in);

    static IKResultNative solve_ik_on_snapshot(const WorldSnapshot& snap,
                                               const std::vector<PoseConstraintSpec>& targets,
                                               const Eigen::VectorXd* seed,
                                               const std::vector<uint8_t>* active_mask,
                                               double margin, double world_margin,
                                               int iterations, int num_seeds,
                                               bool verify_original, uint64_t rng_seed,
                                               const std::atomic<bool>* cancel_flag = nullptr);

    static std::string validate_start_boundary(const WorldSnapshot& snap,
                                               const SolverConfigNative& cfg,
                                               const std::vector<uint8_t>& mask,
                                               const Eigen::VectorXd* start_velocity,
                                               const Eigen::VectorXd* start_acceleration);

    static std::string validate_endpoints(const WorldSnapshot& snap,
                                          const Eigen::VectorXd& start_q,
                                          const Eigen::VectorXd& goal_q,
                                          const SolverConfigNative& cfg, int fixed_start, int fixed_end,
                                          const std::vector<PoseConstraintSpec>& manifold_constraints);

    static std::vector<SQPJobSpecNative> build_seed_jobs(
        const WorldSnapshot& snap,
        const Eigen::VectorXd& start_q,
        const std::vector<std::pair<int, Eigen::VectorXd>>& goal_candidates,
        const MotionPlanRequestNative& req,
        const std::vector<uint8_t>& mask,
        int fixed_start,
        int fixed_end,
        bool force_rrt,
        double& out_seed_ms,
        std::vector<std::pair<int, RowMatrixXd>>* out_dense_rrt = nullptr,
        const std::chrono::steady_clock::time_point* deadline = nullptr,
        const std::atomic<bool>* cancel_flag = nullptr);

    static PlanResultNative plan_on_snapshot(
        const WorldSnapshot& snap,
        const MotionPlanRequestNative& req,
        const std::chrono::steady_clock::time_point* deadline = nullptr,
        const std::atomic<bool>* cancel_flag = nullptr);

    static PlanResultNative replan_on_snapshot(const WorldSnapshot& snap,
                                               const ReplanRequestNative& req,
                                               const std::atomic<bool>* cancel_flag = nullptr);

    static PlanResultNative replan_impl(const WorldSnapshot& snap, const ReplanRequestNative& req,
                                        std::chrono::steady_clock::time_point t_start,
                                        const std::chrono::steady_clock::time_point* deadline_ptr,
                                        const std::atomic<bool>* cancel_flag = nullptr);

    static PlanResultNative plan_braking_on_snapshot(const WorldSnapshot& snap,
                                                     const BrakingRequestNative& req,
                                                     const std::atomic<bool>* cancel_flag = nullptr);

    static CandidateBatchResultNative verify_and_finalize_item(
        const WorldSnapshot& snap,
        const CandidateBatchItemNative& item,
        bool cpu_fallback_on_fail);

    std::shared_ptr<PlanningWorld> world_;
};

std::size_t gobot_planning_plan_result_size() noexcept;
std::size_t gobot_planning_plan_result_align() noexcept;

}  // namespace gobot::planning
