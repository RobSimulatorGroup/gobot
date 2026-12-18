#include "planning_online.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace gobot::planning {

const char* execution_state_name(ExecutionState state) noexcept {
    switch (state) {
        case ExecutionState::Idle: return "idle";
        case ExecutionState::Executing: return "executing";
        case ExecutionState::Braking: return "braking";
        case ExecutionState::Stopped: return "stopped";
        case ExecutionState::EmergencyStop: return "emergency_stop";
    }
    return "unknown";
}

const char* handoff_outcome_name(HandoffOutcome outcome) noexcept {
    switch (outcome) {
        case HandoffOutcome::Committed: return "committed";
        case HandoffOutcome::ContinuedActive: return "continued_active";
        case HandoffOutcome::EnteredBraking: return "entered_braking";
        case HandoffOutcome::ContinuedBraking: return "continued_braking";
        case HandoffOutcome::ReachedStopped: return "reached_stopped";
        case HandoffOutcome::TriggeredEmergencyStop: return "triggered_emergency_stop";
        case HandoffOutcome::RejectedInEmergencyStop: return "rejected_in_emergency_stop";
    }
    return "unknown";
}

const char* plan_discard_reason_name(PlanDiscardReason reason) noexcept {
    switch (reason) {
        case PlanDiscardReason::None: return "none";
        case PlanDiscardReason::Cancelled: return "cancelled";
        case PlanDiscardReason::TimedOut: return "timed_out";
        case PlanDiscardReason::PlanFailed: return "plan_failed";
        case PlanDiscardReason::StaleWorldVersion: return "stale_world_version";
        case PlanDiscardReason::UnsafeExecutionPrefix: return "unsafe_execution_prefix";
        case PlanDiscardReason::HandoffDiscontinuity: return "handoff_discontinuity";
        case PlanDiscardReason::EmergencyStopLatched: return "emergency_stop_latched";
    }
    return "unknown";
}

OnlineTrajectoryExecutor::OnlineTrajectoryExecutor(std::shared_ptr<PlanningWorld> world,
                                                   SolverConfigNative config)
    : world_(std::move(world)),
      planner_(world_),
      config_(std::move(config)) {
    if (!world_) {
        throw std::invalid_argument("OnlineTrajectoryExecutor requires a non-null PlanningWorld");
    }
}

void OnlineTrajectoryExecutor::set_continuity_tolerances(double pos_tol, double vel_tol, double acc_tol,
                                                         bool check_acc) {
    if (!std::isfinite(pos_tol) || pos_tol < 0.0 ||
        !std::isfinite(vel_tol) || vel_tol < 0.0 ||
        !std::isfinite(acc_tol) || acc_tol < 0.0) {
        throw std::invalid_argument("continuity tolerances must be finite and >= 0");
    }
    pos_tol_ = pos_tol;
    vel_tol_ = vel_tol;
    acc_tol_ = acc_tol;
    check_acc_continuity_ = check_acc;
}

ExecutorStepResult OnlineTrajectoryExecutor::enter_braking_or_estop(
    const WorldSnapshot& snap,
    const Eigen::VectorXd& q_now,
    const Eigen::VectorXd& dq_now,
    const Eigen::VectorXd* ddq_now,
    PlanDiscardReason discard_reason,
    bool prefix_safe,
    const std::string& trigger_reason,
    const std::atomic<bool>* cancel_flag) {
    BrakingRequestNative breq;
    breq.q_now = q_now;
    breq.dq_now = dq_now;
    if (ddq_now != nullptr && config_.spline_order == 5) {
        breq.has_ddq_now = true;
        breq.ddq_now = *ddq_now;
    }
    breq.active_mask = active_mask_;
    breq.manifold_constraints = manifold_constraints_;
    breq.config = config_;

    const auto bres = planner_.plan_braking_trajectory_with_snapshot(snap, breq, cancel_flag);
    ExecutorStepResult out;
    out.world_version = snap.version;
    out.discard_reason = discard_reason;
    out.prefix_safe = prefix_safe;

    if (bres.success) {
        state_ = ExecutionState::Braking;
        has_active_traj_ = true;
        active_traj_ = bres.trajectory;
        t_on_active_ = 0.0;
        active_world_version_ = snap.version;
        last_reason_ = trigger_reason;

        out.state = state_;
        out.outcome = HandoffOutcome::EnteredBraking;
        out.braking_certified = true;
        out.reason = trigger_reason;

        // If the robot was already at rest (0-duration certified brake), immediately settle to Stopped.
        if (active_traj_.duration() <= 1e-12) {
            q_stopped_ = active_traj_.positions.bottomRows<1>().transpose();
            state_ = ExecutionState::Stopped;
            out.state = state_;
            out.outcome = HandoffOutcome::ReachedStopped;
        }
        return out;
    }

    state_ = ExecutionState::EmergencyStop;
    has_active_traj_ = false;
    active_traj_ = {};
    t_on_active_ = 0.0;
    active_world_version_ = snap.version;
    last_reason_ = bres.reason.empty() ? "independent safety stop: braking certification failed" : bres.reason;

    out.state = state_;
    out.outcome = HandoffOutcome::TriggeredEmergencyStop;
    out.braking_certified = false;
    out.reason = last_reason_;
    return out;
}

ExecutorStepResult OnlineTrajectoryExecutor::start_trajectory(const PlanResultNative& initial_plan) {
    auto snap = world_->snapshot();
    ExecutorStepResult out;
    out.world_version = snap->version;

    if (state_ == ExecutionState::EmergencyStop) {
        out.state = state_;
        out.outcome = HandoffOutcome::RejectedInEmergencyStop;
        out.discard_reason = PlanDiscardReason::EmergencyStopLatched;
        out.reason = "executor is latched in emergency_stop; call reset_from_emergency_stop() once safe";
        return out;
    }

    auto reject = [&](PlanDiscardReason dr, const std::string& msg) {
        out.state = state_;
        out.outcome = HandoffOutcome::ContinuedActive;
        out.discard_reason = dr;
        out.reason = msg;
        last_reason_ = msg;
        return out;
    };

    if (initial_plan.diagnostics.cancelled) {
        return reject(PlanDiscardReason::Cancelled, "initial plan was cancelled");
    }
    if (initial_plan.diagnostics.timed_out) {
        return reject(PlanDiscardReason::TimedOut, "initial plan timed out");
    }
    if (!initial_plan.success || initial_plan.trajectory.num_waypoints() < 2) {
        return reject(PlanDiscardReason::PlanFailed,
                      initial_plan.reason.empty() ? "initial plan failed" : initial_plan.reason);
    }
    if (initial_plan.world_version != snap->version) {
        return reject(PlanDiscardReason::StaleWorldVersion,
                      "initial plan world_version does not match current WorldSnapshot");
    }
    if (initial_plan.trajectory.num_joints() != snap->kin.num_joints()) {
        return reject(PlanDiscardReason::PlanFailed, "initial plan joint count mismatch");
    }

    state_ = ExecutionState::Executing;
    has_active_traj_ = true;
    active_traj_ = initial_plan.trajectory;
    t_on_active_ = 0.0;
    active_world_version_ = initial_plan.world_version;
    last_reason_.clear();

    out.state = state_;
    out.outcome = HandoffOutcome::Committed;
    out.discard_reason = PlanDiscardReason::None;
    return out;
}

ExecutorStepResult OnlineTrajectoryExecutor::validate_prefix_or_brake(
    double t_now, double t_handoff, const std::atomic<bool>* cancel_flag) {
    if (!std::isfinite(t_now) || !std::isfinite(t_handoff)) {
        throw std::invalid_argument("validate_prefix_or_brake timestamps must be finite");
    }
    if (t_handoff < t_now - 1e-12) {
        throw std::invalid_argument("validate_prefix_or_brake requires t_handoff >= t_now");
    }
    auto snap = world_->snapshot();
    ExecutorStepResult out;
    out.world_version = snap->version;

    if (state_ == ExecutionState::EmergencyStop) {
        out.state = state_;
        out.outcome = HandoffOutcome::RejectedInEmergencyStop;
        out.discard_reason = PlanDiscardReason::EmergencyStopLatched;
        out.prefix_safe = false;
        out.reason = last_reason_;
        return out;
    }
    if ((state_ != ExecutionState::Executing && state_ != ExecutionState::Braking) || !has_active_traj_) {
        out.state = state_;
        out.outcome = (state_ == ExecutionState::Stopped) ? HandoffOutcome::ReachedStopped
                                                          : HandoffOutcome::ContinuedActive;
        out.prefix_safe = true;
        return out;
    }

    const auto* mc_ptr = manifold_constraints_.empty() ? nullptr : &manifold_constraints_;
    const double t_end = active_traj_.duration();
    const double ta = std::clamp(t_now, 0.0, t_end);
    const double tb = std::clamp(std::max(t_now, t_handoff), 0.0, t_end);
    const TrajectoryNative prefix = slice_trajectory_interval(active_traj_, ta, tb);
    const auto pchk = validate_trajectory_on_snapshot(*snap, prefix, config_, mc_ptr, cancel_flag);
    if (pchk.ok) {
        out.state = state_;
        out.outcome = (state_ == ExecutionState::Braking) ? HandoffOutcome::ContinuedBraking
                                                          : HandoffOutcome::ContinuedActive;
        out.prefix_safe = true;
        return out;
    }

    const int J = snap->kin.num_joints();
    Eigen::VectorXd q_now(J), dq_now(J), ddq_now(J);
    active_traj_.sample_single(ta, q_now, &dq_now, &ddq_now);
    const Eigen::VectorXd* ddq_ptr = (config_.spline_order == 5) ? &ddq_now : nullptr;
    const std::string trig = "execution prefix unsafe: " + pchk.reason;
    return enter_braking_or_estop(*snap, q_now, dq_now, ddq_ptr,
                                  PlanDiscardReason::UnsafeExecutionPrefix, false, trig, cancel_flag);
}

ExecutorStepResult OnlineTrajectoryExecutor::commit_replan(
    const PlanResultNative& candidate,
    double t_now,
    double t_handoff,
    bool brake_at_t_now,
    const std::atomic<bool>* cancel_flag) {
    if (!std::isfinite(t_now) || !std::isfinite(t_handoff)) {
        throw std::invalid_argument("commit_replan timestamps must be finite");
    }
    if (t_handoff < t_now - 1e-12) {
        throw std::invalid_argument("commit_replan requires t_handoff >= t_now");
    }
    auto snap = world_->snapshot();
    ExecutorStepResult out;
    out.world_version = snap->version;

    if (state_ == ExecutionState::EmergencyStop) {
        out.state = state_;
        out.outcome = HandoffOutcome::RejectedInEmergencyStop;
        out.discard_reason = PlanDiscardReason::EmergencyStopLatched;
        out.prefix_safe = false;
        out.reason = "executor is latched in emergency_stop; call reset_from_emergency_stop() once safe";
        return out;
    }

    const int J = snap->kin.num_joints();
    const auto* mc_ptr = manifold_constraints_.empty() ? nullptr : &manifold_constraints_;

    // While Braking: validate and advance the certified braking trajectory until safely Stopped.
    if (state_ == ExecutionState::Braking) {
        if (!has_active_traj_) {
            state_ = ExecutionState::Stopped;
            out.state = state_;
            out.outcome = HandoffOutcome::ReachedStopped;
            return out;
        }
        const double dur = active_traj_.duration();
        const double ta = std::clamp(t_now, 0.0, dur);
        const double tb = std::clamp(std::max(t_now, t_handoff), 0.0, dur);
        const TrajectoryNative slice = slice_trajectory_interval(active_traj_, ta, tb);
        const auto vchk = validate_trajectory_on_snapshot(*snap, slice, config_, mc_ptr, cancel_flag);
        if (!vchk.ok) {
            Eigen::VectorXd q_b(J), dq_b(J), ddq_b(J);
            active_traj_.sample_single(ta, q_b, &dq_b, &ddq_b);
            const Eigen::VectorXd* ddq_ptr = (config_.spline_order == 5) ? &ddq_b : nullptr;
            return enter_braking_or_estop(*snap, q_b, dq_b, ddq_ptr,
                                          PlanDiscardReason::UnsafeExecutionPrefix, false,
                                          "braking slice unsafe: " + vchk.reason, cancel_flag);
        }
        t_on_active_ = tb;
        if (tb >= dur - 1e-9) {
            q_stopped_ = active_traj_.positions.bottomRows<1>().transpose();
            state_ = ExecutionState::Stopped;
            out.state = state_;
            out.outcome = HandoffOutcome::ReachedStopped;
            out.braking_certified = true;
            return out;
        }
        out.state = state_;
        out.outcome = HandoffOutcome::ContinuedBraking;
        out.braking_certified = true;
        return out;
    }

    // Helper to classify candidate rejection reasons (without mutating executor state).
    auto classify_candidate = [&](const Eigen::VectorXd* expected_q,
                                  const Eigen::VectorXd* expected_dq,
                                  const Eigen::VectorXd* expected_ddq,
                                  PlanDiscardReason& dr,
                                  std::string& msg) -> bool {
        if (candidate.diagnostics.cancelled) {
            dr = PlanDiscardReason::Cancelled;
            msg = "candidate plan was cancelled";
            return false;
        }
        if (candidate.diagnostics.timed_out) {
            dr = PlanDiscardReason::TimedOut;
            msg = "candidate plan timed out";
            return false;
        }
        if (!candidate.success || candidate.trajectory.num_waypoints() < 2 ||
            candidate.trajectory.num_joints() != J) {
            dr = PlanDiscardReason::PlanFailed;
            msg = candidate.reason.empty() ? "candidate plan failed" : candidate.reason;
            return false;
        }
        if (candidate.world_version != snap->version) {
            dr = PlanDiscardReason::StaleWorldVersion;
            msg = "candidate plan world_version (" + std::to_string(candidate.world_version) +
                  ") is stale relative to current WorldSnapshot (" + std::to_string(snap->version) + ")";
            return false;
        }
        if (expected_q != nullptr && expected_dq != nullptr) {
            Eigen::VectorXd p0(J), v0(J), a0(J);
            candidate.trajectory.sample_single(0.0, p0, &v0, &a0);
            out.max_pos_jump = (p0 - *expected_q).lpNorm<Eigen::Infinity>();
            out.max_vel_jump = (v0 - *expected_dq).lpNorm<Eigen::Infinity>();
            if (expected_ddq != nullptr && candidate.trajectory.spline_order == 5) {
                out.max_acc_jump = (a0 - *expected_ddq).lpNorm<Eigen::Infinity>();
            }
            const bool acc_bad =
                (expected_ddq != nullptr && check_acc_continuity_ &&
                 candidate.trajectory.spline_order == 5 && out.max_acc_jump > acc_tol_);
            if (out.max_pos_jump > pos_tol_ || out.max_vel_jump > vel_tol_ || acc_bad) {
                dr = PlanDiscardReason::HandoffDiscontinuity;
                msg = "candidate plan handoff discontinuity exceeds continuity tolerances";
                return false;
            }
        }
        dr = PlanDiscardReason::None;
        msg.clear();
        return true;
    };

    // While Idle or Stopped: recover to Executing when a fresh valid plan from rest arrives.
    if (state_ == ExecutionState::Idle || state_ == ExecutionState::Stopped) {
        const Eigen::VectorXd zero_vec = Eigen::VectorXd::Zero(J);
        const bool have_stop_q = (state_ == ExecutionState::Stopped && q_stopped_.size() == J);
        PlanDiscardReason dr = PlanDiscardReason::None;
        std::string msg;
        if (!classify_candidate(have_stop_q ? &q_stopped_ : nullptr,
                                have_stop_q ? &zero_vec : nullptr,
                                (have_stop_q && config_.spline_order == 5) ? &zero_vec : nullptr,
                                dr, msg)) {
            out.state = state_;
            out.outcome = (state_ == ExecutionState::Stopped) ? HandoffOutcome::ReachedStopped
                                                              : HandoffOutcome::ContinuedActive;
            out.discard_reason = dr;
            out.reason = msg;
            last_reason_ = msg;
            return out;
        }
        state_ = ExecutionState::Executing;
        has_active_traj_ = true;
        active_traj_ = candidate.trajectory;
        t_on_active_ = 0.0;
        active_world_version_ = candidate.world_version;
        last_reason_.clear();
        out.state = state_;
        out.outcome = HandoffOutcome::Committed;
        return out;
    }

    // state_ == ExecutionState::Executing:
    // Step 1 (P1): Certify execution prefix [t_now, t_handoff] on the CURRENT snapshot BEFORE handoff.
    const double dur = active_traj_.duration();
    const double ta = std::clamp(t_now, 0.0, dur);
    const double tb = std::clamp(std::max(t_now, t_handoff), 0.0, dur);
    const TrajectoryNative prefix = slice_trajectory_interval(active_traj_, ta, tb);
    const auto pchk = validate_trajectory_on_snapshot(*snap, prefix, config_, mc_ptr, cancel_flag);
    if (!pchk.ok) {
        Eigen::VectorXd q_now(J), dq_now(J), ddq_now(J);
        active_traj_.sample_single(ta, q_now, &dq_now, &ddq_now);
        const Eigen::VectorXd* ddq_ptr = (config_.spline_order == 5) ? &ddq_now : nullptr;
        return enter_braking_or_estop(*snap, q_now, dq_now, ddq_ptr,
                                      PlanDiscardReason::UnsafeExecutionPrefix, false,
                                      "execution prefix unsafe before handoff: " + pchk.reason,
                                      cancel_flag);
    }

    // Step 2: Validate candidate plan (cancel / timeout / fail / stale world_version / continuity).
    Eigen::VectorXd q_sw(J), dq_sw(J), ddq_sw(J);
    active_traj_.sample_single(tb, q_sw, &dq_sw, &ddq_sw);
    PlanDiscardReason dr = PlanDiscardReason::None;
    std::string msg;
    const Eigen::VectorXd* exp_ddq =
        (active_traj_.spline_order == 5 && config_.spline_order == 5) ? &ddq_sw : nullptr;
    if (classify_candidate(&q_sw, &dq_sw, exp_ddq, dr, msg)) {
        active_traj_ = candidate.trajectory;
        active_world_version_ = candidate.world_version;
        t_on_active_ = 0.0;
        last_reason_.clear();
        out.state = ExecutionState::Executing;
        out.outcome = HandoffOutcome::Committed;
        out.discard_reason = PlanDiscardReason::None;
        return out;
    }

    // Step 3: Candidate was discarded; verify whether remaining suffix of active_traj_ is still safe.
    const TrajectoryNative suffix = slice_trajectory_suffix(active_traj_, ta);
    const auto schk = validate_trajectory_on_snapshot(*snap, suffix, config_, mc_ptr, cancel_flag);
    if (schk.ok) {
        t_on_active_ = tb;
        last_reason_ = msg;
        out.state = ExecutionState::Executing;
        out.outcome = HandoffOutcome::ContinuedActive;
        out.discard_reason = dr;
        out.reason = msg;
        return out;
    }

    // Remaining suffix is unsafe and no valid replacement plan is available -> certified braking!
    const double t_brake_start = brake_at_t_now ? ta : tb;
    Eigen::VectorXd q_b(J), dq_b(J), ddq_b(J);
    active_traj_.sample_single(t_brake_start, q_b, &dq_b, &ddq_b);
    const Eigen::VectorXd* ddq_ptr = (config_.spline_order == 5) ? &ddq_b : nullptr;
    const std::string trig = msg + "; remaining active trajectory unsafe: " + schk.reason;
    return enter_braking_or_estop(*snap, q_b, dq_b, ddq_ptr, dr, true, trig, cancel_flag);
}

ExecutorStepResult OnlineTrajectoryExecutor::advance_braking(double dt_step,
                                                             const std::atomic<bool>* cancel_flag) {
    if (!std::isfinite(dt_step) || dt_step < 0.0) {
        throw std::invalid_argument("dt_step must be finite and >= 0");
    }
    auto snap = world_->snapshot();
    ExecutorStepResult out;
    out.world_version = snap->version;

    if (state_ == ExecutionState::EmergencyStop) {
        out.state = state_;
        out.outcome = HandoffOutcome::RejectedInEmergencyStop;
        out.discard_reason = PlanDiscardReason::EmergencyStopLatched;
        out.prefix_safe = false;
        out.reason = last_reason_;
        return out;
    }
    if (state_ == ExecutionState::Stopped) {
        out.state = state_;
        out.outcome = HandoffOutcome::ReachedStopped;
        return out;
    }
    if (state_ != ExecutionState::Braking || !has_active_traj_) {
        out.state = state_;
        out.outcome = HandoffOutcome::ContinuedActive;
        return out;
    }

    const double dur = active_traj_.duration();
    const double ta = std::clamp(t_on_active_, 0.0, dur);
    const double tb = std::clamp(ta + dt_step, 0.0, dur);
    const auto* mc_ptr = manifold_constraints_.empty() ? nullptr : &manifold_constraints_;
    const TrajectoryNative slice = slice_trajectory_interval(active_traj_, ta, tb);
    const auto vchk = validate_trajectory_on_snapshot(*snap, slice, config_, mc_ptr, cancel_flag);
    if (!vchk.ok) {
        const int J = snap->kin.num_joints();
        Eigen::VectorXd q_b(J), dq_b(J), ddq_b(J);
        active_traj_.sample_single(ta, q_b, &dq_b, &ddq_b);
        const Eigen::VectorXd* ddq_ptr = (config_.spline_order == 5) ? &ddq_b : nullptr;
        return enter_braking_or_estop(*snap, q_b, dq_b, ddq_ptr,
                                      PlanDiscardReason::UnsafeExecutionPrefix, false,
                                      "braking trajectory invalidated by environment change: " + vchk.reason,
                                      cancel_flag);
    }

    t_on_active_ = tb;
    if (tb >= dur - 1e-9) {
        q_stopped_ = active_traj_.positions.bottomRows<1>().transpose();
        state_ = ExecutionState::Stopped;
        out.state = state_;
        out.outcome = HandoffOutcome::ReachedStopped;
        out.braking_certified = true;
        return out;
    }
    out.state = ExecutionState::Braking;
    out.outcome = HandoffOutcome::ContinuedBraking;
    out.braking_certified = true;
    return out;
}

ExecutorStepResult OnlineTrajectoryExecutor::trigger_braking(
    const Eigen::VectorXd& q_now,
    const Eigen::VectorXd& dq_now,
    const Eigen::VectorXd* ddq_now,
    const std::atomic<bool>* cancel_flag) {
    if (ddq_now != nullptr && config_.spline_order != 5) {
        throw std::invalid_argument("ddq_now (start_acceleration) is only supported for spline_order == 5 (quintic)");
    }
    auto snap = world_->snapshot();
    if (state_ == ExecutionState::EmergencyStop) {
        ExecutorStepResult out;
        out.world_version = snap->version;
        out.state = state_;
        out.outcome = HandoffOutcome::RejectedInEmergencyStop;
        out.discard_reason = PlanDiscardReason::EmergencyStopLatched;
        out.prefix_safe = false;
        out.reason = last_reason_;
        return out;
    }
    return enter_braking_or_estop(*snap, q_now, dq_now, ddq_now,
                                  PlanDiscardReason::None, true, "explicit braking triggered", cancel_flag);
}

ExecutorStepResult OnlineTrajectoryExecutor::reset_from_emergency_stop(const Eigen::VectorXd& q_settled) {
    auto snap = world_->snapshot();
    const int J = snap->kin.num_joints();
    if (static_cast<int>(q_settled.size()) != J || !q_settled.allFinite()) {
        throw std::invalid_argument("q_settled must be finite and match num_joints");
    }

    ExecutorStepResult out;
    out.world_version = snap->version;

    // Certify q_settled is within joint limits, collision-free, and manifold-valid at rest.
    TrajectoryNative hold;
    hold.spline_order = config_.spline_order;
    hold.times = Eigen::VectorXd::Zero(2);
    hold.positions.resize(2, J);
    hold.velocities = RowMatrixXd::Zero(2, J);
    hold.accelerations = RowMatrixXd::Zero(2, J);
    hold.positions.row(0) = q_settled.transpose();
    hold.positions.row(1) = q_settled.transpose();

    const auto* mc_ptr = manifold_constraints_.empty() ? nullptr : &manifold_constraints_;
    const auto vchk = validate_trajectory_on_snapshot(*snap, hold, config_, mc_ptr, nullptr);
    if (!vchk.ok) {
        out.state = state_;
        out.outcome = HandoffOutcome::RejectedInEmergencyStop;
        out.discard_reason = PlanDiscardReason::EmergencyStopLatched;
        out.prefix_safe = false;
        out.reason = "cannot reset emergency_stop: settled state is unsafe (" + vchk.reason + ")";
        last_reason_ = out.reason;
        return out;
    }

    state_ = ExecutionState::Stopped;
    q_stopped_ = q_settled;
    has_active_traj_ = false;
    active_traj_ = {};
    t_on_active_ = 0.0;
    active_world_version_ = snap->version;
    last_reason_.clear();

    out.state = state_;
    out.outcome = HandoffOutcome::ReachedStopped;
    out.discard_reason = PlanDiscardReason::None;
    out.prefix_safe = true;
    return out;
}

}  // namespace gobot::planning
