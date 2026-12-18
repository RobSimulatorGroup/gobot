#pragma once

#include "planning_planner.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace gobot::planning {

enum class ExecutionState {
    Idle,           // No active trajectory (initial or goal reached cleanly at rest)
    Executing,      // Tracking a certified trajectory toward the goal
    Braking,        // Executing a dynamics- and collision-certified braking trajectory to rest
    Stopped,        // Safely stopped at rest after braking (or reset from E-stop); ready to replan & recover
    EmergencyStop,  // Independent latching safety stop: certified braking failed; requires explicit safe reset
};

enum class HandoffOutcome {
    Committed,               // Candidate plan passed all checks and was spliced at t_handoff
    ContinuedActive,         // Candidate discarded, but remaining active trajectory is still certified safe
    EnteredBraking,          // Unsafe prefix or unsafe remaining suffix triggered certified safe braking
    ContinuedBraking,        // Active braking slice verified safe and advanced
    ReachedStopped,          // Braking completed cleanly at rest (or E-stop safely reset) -> Stopped
    TriggeredEmergencyStop,  // Certified braking failed -> entered latching EmergencyStop
    RejectedInEmergencyStop, // Latched in EmergencyStop; call reset_from_emergency_stop() once physically safe
};

enum class PlanDiscardReason {
    None,
    Cancelled,
    TimedOut,
    PlanFailed,
    StaleWorldVersion,
    UnsafeExecutionPrefix,
    HandoffDiscontinuity,
    EmergencyStopLatched,
    InvalidExecutorState,
    InvalidExecutionTime,
    CandidateUncertified,
};

const char* execution_state_name(ExecutionState state) noexcept;
const char* handoff_outcome_name(HandoffOutcome outcome) noexcept;
const char* plan_discard_reason_name(PlanDiscardReason reason) noexcept;

struct ExecutorStepResult {
    ExecutionState state = ExecutionState::Idle;
    HandoffOutcome outcome = HandoffOutcome::ContinuedActive;
    PlanDiscardReason discard_reason = PlanDiscardReason::None;
    uint64_t world_version = 0;
    // True only when no active prefix check was required (Idle/Stopped/admitted) or when the active
    // execution prefix [t_now, t_handoff] actually passed certification on the current snapshot.
    // False when prefix validation failed OR when a request was rejected early without certifying
    // the prefix (e.g. EmergencyStopLatched, InvalidExecutorState, InvalidExecutionTime).
    bool prefix_safe = true;
    bool braking_certified = false;
    double max_pos_jump = 0.0;
    double max_vel_jump = 0.0;
    double max_acc_jump = 0.0;
    double prefix_validate_ms = 0.0;
    double candidate_certify_ms = 0.0;
    double suffix_validate_ms = 0.0;
    double braking_certify_ms = 0.0;
    double total_ms = 0.0;
    std::string reason;
};

// Pure-C++ safety-guarded online trajectory execution and handoff state machine.
//
// Capability boundary (fixed-snapshot reactive planning):
// - Plans and safety checks operate on immutable WorldSnapshots pinned at query time.
// - Provides reactive re-validation when the environment snapshot changes (including rejecting
//   stale world_version results and certifying the [t_now, t_handoff] execution prefix before
//   allowing any handoff), NOT predictive trajectory forecasting of continuously moving obstacles.
class OnlineTrajectoryExecutor {
public:
    OnlineTrajectoryExecutor(std::shared_ptr<PlanningWorld> world, SolverConfigNative config);

    std::shared_ptr<PlanningWorld> world() const { return world_; }
    const SolverConfigNative& config() const { return config_; }
    void set_config(const SolverConfigNative& cfg) { config_ = cfg; }
    void set_active_mask(std::vector<uint8_t> mask) { active_mask_ = std::move(mask); }
    void set_manifold_constraints(std::vector<PoseConstraintSpec> constraints) {
        manifold_constraints_ = std::move(constraints);
    }
    void set_continuity_tolerances(double pos_tol, double vel_tol, double acc_tol, bool check_acc = true);

    ExecutionState state() const { return state_; }
    bool has_active_trajectory() const { return has_active_traj_; }
    const TrajectoryNative& active_trajectory() const { return active_traj_; }
    double t_on_active() const { return t_on_active_; }
    uint64_t active_world_version() const { return active_world_version_; }
    const Eigen::VectorXd& stopped_position() const { return q_stopped_; }
    const std::string& last_reason() const { return last_reason_; }

    // Begin executing an initial plan from Idle (or recover from Stopped with boundary continuity).
    // Rejects calls while Executing, Braking, or EmergencyStop, and re-certifies the candidate
    // trajectory on the current pinned WorldSnapshot before accepting it.
    ExecutorStepResult start_trajectory(const PlanResultNative& initial_plan,
                                        const std::atomic<bool>* cancel_flag = nullptr);

    // Validate the upcoming execution prefix [t_now, t_handoff] of the active trajectory against
    // the current WorldSnapshot BEFORE committing to follow it.
    //
    // Time-parameter contract:
    // - t_now: actual live execution time along active_trajectory right now (NOT a past
    //   planning-start timestamp). Must satisfy t_now >= t_on_active() - 1e-9; regressed calls are
    //   rejected with PlanDiscardReason::InvalidExecutionTime and prefix_safe = false.
    // - t_handoff: scheduled future handoff time along active_trajectory (t_handoff >= t_now).
    // If [t_now, t_handoff] is unsafe, immediately triggers certified braking starting from the
    // live state at t_now (or enters latching EmergencyStop if braking cannot be certified).
    ExecutorStepResult validate_prefix_or_brake(double t_now, double t_handoff,
                                                const std::atomic<bool>* cancel_flag = nullptr);

    // Safety-gated handoff of a replan candidate onto active_trajectory:
    //
    // Time-parameter contract (do NOT conflate planning-start time with live execution time):
    // - t_now: actual live execution time along active_trajectory right now (>= t_on_active() - 1e-9).
    //   Any immediate fallback braking (unsafe prefix, or unsafe suffix with brake_at_t_now=true)
    //   starts strictly from active_trajectory(t_now).
    // - t_handoff: scheduled or immediate handoff time along active_trajectory (t_handoff >= t_now):
    //   * On-time lookahead handoff: pass current live t_now and future scheduled t_handoff > t_now.
    //   * Late wall-clock arrival (robot already progressed to t_actual > t_scheduled): pass
    //     t_now = t_actual (e.g. commit_replan(cand, t_actual, t_actual), or (t_actual, t_next)
    //     to also certify an upcoming window [t_actual, t_next]). Never pass a past planning-start
    //     timestamp as t_now, or fallback braking would start from a stale past state.
    //
    // State transitions:
    // 1. Rejects if latched in EmergencyStop.
    // 2. While Executing/Braking: rejects regressed t_now < t_on_active() - 1e-9 with
    //    InvalidExecutionTime (prefix_safe = false), leaving state/trajectory/t_on_active unchanged.
    // 3. While Executing: validates execution prefix [t_now, t_handoff] FIRST (if unsafe, rejects
    //    candidate and immediately brakes from live state t_now or enters EmergencyStop).
    // 4. Re-certifies candidate (cancel/timeout/fail/stale world_version/bounds/CCD/continuity at t_handoff).
    // 5. If candidate is rejected while Executing and remaining suffix is unsafe on current snapshot,
    //    triggers certified braking from t_now (or t_handoff if brake_at_t_now=false), or EmergencyStop.
    // 6. While Stopped/Idle: accepts a valid fresh plan from rest to recover normal execution.
    ExecutorStepResult commit_replan(const PlanResultNative& candidate,
                                     double t_now,
                                     double t_handoff,
                                     bool brake_at_t_now = true,
                                     const std::atomic<bool>* cancel_flag = nullptr);

    // Advance an active certified braking trajectory by dt_step while re-validating each slice
    // against the current WorldSnapshot. Transitions Braking -> Stopped upon reaching rest, or
    // Braking -> EmergencyStop if an obstacle intrudes and fresh braking cannot be certified.
    ExecutorStepResult advance_braking(double dt_step,
                                       const std::atomic<bool>* cancel_flag = nullptr);

    // Directly trigger certified braking from an explicit live state (q_now, dq_now[, ddq_now]).
    ExecutorStepResult trigger_braking(const Eigen::VectorXd& q_now,
                                       const Eigen::VectorXd& dq_now,
                                       const Eigen::VectorXd* ddq_now = nullptr,
                                       const std::atomic<bool>* cancel_flag = nullptr);

    // Explicitly recover from latching EmergencyStop once the robot is physically at rest at
    // q_settled and q_settled is verified collision-free and within joint limits on the current snapshot.
    ExecutorStepResult reset_from_emergency_stop(const Eigen::VectorXd& q_settled);

private:
    bool certify_candidate_plan(const WorldSnapshot& snap,
                                const PlanResultNative& candidate,
                                const Eigen::VectorXd* expected_q,
                                const Eigen::VectorXd* expected_dq,
                                const Eigen::VectorXd* expected_ddq,
                                ExecutorStepResult& out,
                                PlanDiscardReason& dr,
                                std::string& msg,
                                const std::atomic<bool>* cancel_flag) const;

    ExecutorStepResult enter_braking_or_estop(const WorldSnapshot& snap,
                                              const Eigen::VectorXd& q_now,
                                              const Eigen::VectorXd& dq_now,
                                              const Eigen::VectorXd* ddq_now,
                                              PlanDiscardReason discard_reason,
                                              bool prefix_safe,
                                              const std::string& trigger_reason,
                                              const std::atomic<bool>* cancel_flag);

    std::shared_ptr<PlanningWorld> world_;
    MotionPlannerNative planner_;
    SolverConfigNative config_;
    std::vector<uint8_t> active_mask_;
    std::vector<PoseConstraintSpec> manifold_constraints_;

    ExecutionState state_ = ExecutionState::Idle;
    bool has_active_traj_ = false;
    TrajectoryNative active_traj_;
    double t_on_active_ = 0.0;
    uint64_t active_world_version_ = 0;
    Eigen::VectorXd q_stopped_;
    std::string last_reason_;

    double pos_tol_ = 1e-5;
    double vel_tol_ = 1e-4;
    double acc_tol_ = 1e-3;
    bool check_acc_continuity_ = true;
};

}  // namespace gobot::planning
