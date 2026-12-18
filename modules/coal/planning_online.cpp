#include "planning_online.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace gobot::planning {

namespace {

using SteadyClock = std::chrono::steady_clock;

inline double elapsed_ms(SteadyClock::time_point t0) noexcept {
    return std::chrono::duration<double, std::milli>(SteadyClock::now() - t0).count();
}

struct ScopedElapsedMs {
    SteadyClock::time_point start = SteadyClock::now();
    double* target = nullptr;
    ~ScopedElapsedMs() {
        if (target != nullptr) {
            *target = elapsed_ms(start);
        }
    }
};

// Validates sub-interval [ta, tb] of an already-admitted active trajectory on a new WorldSnapshot:
// 1. Certifies continuous pos/vel/acc/jerk bounds on the original UN-SLICED segments of `traj`
//    overlapping [ta, tb]. Because [ta, tb] is a subset of those segments, passing bounds on the
//    un-sliced span strictly implies bounds hold everywhere on [ta, tb] while avoiding 60*ulp/h^3
//    quintic floating-point cancellation when ta or tb lands microseconds from an interior knot.
// 2. Certifies collision / strict CCD / ESDF / manifold / sampled joint limits on the exact slice
//    [ta, tb] against the current snapshot.
TrajectoryValidationNative validate_active_interval_on_snapshot(
    const WorldSnapshot& snap,
    const TrajectoryNative& traj,
    double ta,
    double tb,
    const SolverConfigNative& cfg,
    const std::vector<PoseConstraintSpec>* manifold_constraints,
    const std::atomic<bool>* cancel_flag) {
    const int T = traj.num_waypoints();
    if (T >= 2) {
        int k_lo = 0;
        while (k_lo + 1 < T - 1 && traj.times(k_lo + 1) <= ta) ++k_lo;
        int k_hi = k_lo + 1;
        while (k_hi < T - 1 && traj.times(k_hi) < tb) ++k_hi;
        const int span_len = k_hi - k_lo + 1;
        TrajectoryNative orig_span;
        orig_span.spline_order = traj.spline_order;
        orig_span.has_dt = false;
        orig_span.dt = 0.0;
        orig_span.times = traj.times.segment(k_lo, span_len) - Eigen::VectorXd::Constant(span_len, traj.times(k_lo));
        orig_span.positions = traj.positions.middleRows(k_lo, span_len);
        orig_span.velocities = traj.velocities.middleRows(k_lo, span_len);
        orig_span.accelerations = traj.accelerations.middleRows(k_lo, span_len);

        const Eigen::VectorXd vmax = snap.kin.velocity_limit() * cfg.velocity_scale;
        const Eigen::VectorXd amax = snap.kin.acceleration_limit() * cfg.acceleration_scale;
        const Eigen::VectorXd jmax = snap.kin.jerk_limit() * cfg.jerk_scale;
        const auto bchk = check_trajectory_bounds(
            orig_span, vmax, amax, true, true, 1e-5, &snap.kin.lower(), &snap.kin.upper(),
            &jmax, orig_span.spline_order == 5);
        if (!bchk.ok) {
            TrajectoryValidationNative out;
            out.ok = false;
            out.reason = bchk.reason;
            out.bad_segments = bchk.bad_segments;
            return out;
        }
    }
    const TrajectoryNative slice = slice_trajectory_interval(traj, ta, tb);
    return validate_trajectory_on_snapshot(
        snap, slice, cfg, manifold_constraints, cancel_flag, /*check_bounds=*/false);
}

}  // namespace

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
        case PlanDiscardReason::InvalidExecutorState: return "invalid_executor_state";
        case PlanDiscardReason::InvalidExecutionTime: return "invalid_execution_time";
        case PlanDiscardReason::CandidateUncertified: return "candidate_uncertified";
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

    const auto t_b0 = SteadyClock::now();
    const auto bres = planner_.plan_braking_trajectory_with_snapshot(snap, breq, cancel_flag);
    const double brake_ms = elapsed_ms(t_b0);
    ExecutorStepResult out;
    out.world_version = snap.version;
    out.discard_reason = discard_reason;
    out.prefix_safe = prefix_safe;
    out.braking_certify_ms = brake_ms;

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

bool OnlineTrajectoryExecutor::certify_candidate_plan(
    const WorldSnapshot& snap,
    const PlanResultNative& candidate,
    const Eigen::VectorXd* expected_q,
    const Eigen::VectorXd* expected_dq,
    const Eigen::VectorXd* expected_ddq,
    ExecutorStepResult& out,
    PlanDiscardReason& dr,
    std::string& msg,
    const std::atomic<bool>* cancel_flag) const {
    ScopedElapsedMs certify_timer{SteadyClock::now(), &out.candidate_certify_ms};
    const int J = snap.kin.num_joints();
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
    if (!candidate.success) {
        dr = PlanDiscardReason::PlanFailed;
        msg = candidate.reason.empty() ? "candidate plan failed" : candidate.reason;
        return false;
    }
    if (candidate.world_version != snap.version) {
        dr = PlanDiscardReason::StaleWorldVersion;
        msg = "candidate plan world_version (" + std::to_string(candidate.world_version) +
              ") is stale relative to current WorldSnapshot (" + std::to_string(snap.version) + ")";
        return false;
    }

    const auto& traj = candidate.trajectory;
    const int T = traj.num_waypoints();
    if (T < 2 || traj.num_joints() != J || traj.times.size() != T ||
        traj.velocities.rows() != T || traj.velocities.cols() != J ||
        traj.accelerations.rows() != T || traj.accelerations.cols() != J) {
        dr = PlanDiscardReason::CandidateUncertified;
        msg = "candidate trajectory has invalid shape or joint count";
        return false;
    }
    if (traj.spline_order != config_.spline_order) {
        dr = PlanDiscardReason::CandidateUncertified;
        msg = "candidate trajectory spline_order (" + std::to_string(traj.spline_order) +
              ") does not match executor config (" + std::to_string(config_.spline_order) + ")";
        return false;
    }
    if (!traj.times.allFinite() || !traj.positions.allFinite() ||
        !traj.velocities.allFinite() || !traj.accelerations.allFinite()) {
        dr = PlanDiscardReason::CandidateUncertified;
        msg = "candidate trajectory contains non-finite values";
        return false;
    }
    if (std::abs(traj.times(0)) > 1e-12) {
        dr = PlanDiscardReason::CandidateUncertified;
        msg = "candidate trajectory must start at t = 0";
        return false;
    }
    for (int k = 0; k + 1 < T; ++k) {
        const double h = traj.times(k + 1) - traj.times(k);
        if (h < 0.0) {
            dr = PlanDiscardReason::CandidateUncertified;
            msg = "candidate trajectory timestamps are non-monotonic on segment " + std::to_string(k);
            return false;
        }
        if (h == 0.0) {
            const bool pos_eq = (traj.positions.row(k + 1) - traj.positions.row(k)).lpNorm<Eigen::Infinity>() == 0.0;
            const bool vel_eq = (traj.velocities.row(k + 1) - traj.velocities.row(k)).lpNorm<Eigen::Infinity>() <= 1e-9;
            const bool acc_eq = (traj.spline_order != 5) ||
                ((traj.accelerations.row(k + 1) - traj.accelerations.row(k)).lpNorm<Eigen::Infinity>() <= 1e-9);
            if (!pos_eq || !vel_eq || !acc_eq) {
                dr = PlanDiscardReason::CandidateUncertified;
                msg = "candidate trajectory has discontinuous zero-duration segment " + std::to_string(k);
                return false;
            }
        }
    }

    if (static_cast<int>(active_mask_.size()) == J) {
        for (int j = 0; j < J; ++j) {
            if (active_mask_[static_cast<size_t>(j)]) continue;
            const double ref_q = (expected_q != nullptr) ? (*expected_q)(j) : traj.positions(0, j);
            if ((traj.positions.col(j).array() - ref_q).abs().maxCoeff() > 1e-9 ||
                traj.velocities.col(j).lpNorm<Eigen::Infinity>() > 1e-9 ||
                (traj.spline_order == 5 && traj.accelerations.col(j).lpNorm<Eigen::Infinity>() > 1e-9)) {
                dr = PlanDiscardReason::CandidateUncertified;
                msg = "candidate trajectory moved a locked joint";
                return false;
            }
        }
    }

    if (config_.stop_at_endpoints) {
        if (traj.velocities.bottomRows<1>().lpNorm<Eigen::Infinity>() > 1e-6 ||
            (traj.spline_order == 5 &&
             traj.accelerations.bottomRows<1>().lpNorm<Eigen::Infinity>() > 1e-5)) {
            dr = PlanDiscardReason::CandidateUncertified;
            msg = "candidate trajectory failed stop_at_endpoints terminal rest check";
            return false;
        }
    }

    // Re-certify continuous dynamics bounds, joint limits, collision/strict_ccd, and manifold on current snapshot.
    const auto* mc_ptr = manifold_constraints_.empty() ? nullptr : &manifold_constraints_;
    const auto vchk = validate_trajectory_on_snapshot(snap, traj, config_, mc_ptr, cancel_flag);
    if (vchk.cancelled) {
        dr = PlanDiscardReason::Cancelled;
        msg = "candidate trajectory certification was cancelled";
        return false;
    }
    if (!vchk.ok) {
        dr = PlanDiscardReason::CandidateUncertified;
        msg = "candidate trajectory failed certification: " + vchk.reason;
        return false;
    }

    if (expected_q != nullptr && expected_dq != nullptr) {
        Eigen::VectorXd p0(J), v0(J), a0(J);
        traj.sample_single(0.0, p0, &v0, &a0);
        out.max_pos_jump = (p0 - *expected_q).lpNorm<Eigen::Infinity>();
        out.max_vel_jump = (v0 - *expected_dq).lpNorm<Eigen::Infinity>();
        if (expected_ddq != nullptr && traj.spline_order == 5) {
            out.max_acc_jump = (a0 - *expected_ddq).lpNorm<Eigen::Infinity>();
        }
        const bool acc_bad =
            (expected_ddq != nullptr && check_acc_continuity_ &&
             traj.spline_order == 5 && out.max_acc_jump > acc_tol_);
        if (out.max_pos_jump > pos_tol_ || out.max_vel_jump > vel_tol_ || acc_bad) {
            dr = PlanDiscardReason::HandoffDiscontinuity;
            msg = "candidate plan handoff discontinuity exceeds continuity tolerances";
            return false;
        }
    }

    dr = PlanDiscardReason::None;
    msg.clear();
    return true;
}

ExecutorStepResult OnlineTrajectoryExecutor::start_trajectory(const PlanResultNative& initial_plan,
                                                              const std::atomic<bool>* cancel_flag) {
    const auto t0 = SteadyClock::now();
    auto finalize = [&](ExecutorStepResult res) {
        res.total_ms = elapsed_ms(t0);
        return res;
    };
    auto snap = world_->snapshot();
    ExecutorStepResult out;
    out.world_version = snap->version;

    if (state_ == ExecutionState::EmergencyStop) {
        out.state = state_;
        out.outcome = HandoffOutcome::RejectedInEmergencyStop;
        out.discard_reason = PlanDiscardReason::EmergencyStopLatched;
        out.prefix_safe = false;
        out.reason = "executor is latched in emergency_stop; call reset_from_emergency_stop() once safe";
        return finalize(std::move(out));
    }

    if (state_ == ExecutionState::Executing || state_ == ExecutionState::Braking) {
        const std::string msg = (state_ == ExecutionState::Executing)
            ? "cannot call start_trajectory while executing; use commit_replan() for continuous online handoff"
            : "cannot call start_trajectory while braking; wait until stopped before restarting";
        out.state = state_;
        out.outcome = (state_ == ExecutionState::Braking) ? HandoffOutcome::ContinuedBraking
                                                          : HandoffOutcome::ContinuedActive;
        out.discard_reason = PlanDiscardReason::InvalidExecutorState;
        out.prefix_safe = false;
        out.reason = msg;
        last_reason_ = msg;
        return finalize(std::move(out));
    }

    const int J = snap->kin.num_joints();
    const Eigen::VectorXd zero_vec = Eigen::VectorXd::Zero(J);
    const bool have_stop_q = (state_ == ExecutionState::Stopped && q_stopped_.size() == J);
    PlanDiscardReason dr = PlanDiscardReason::None;
    std::string msg;
    if (!certify_candidate_plan(*snap, initial_plan,
                                have_stop_q ? &q_stopped_ : nullptr,
                                have_stop_q ? &zero_vec : nullptr,
                                (have_stop_q && config_.spline_order == 5) ? &zero_vec : nullptr,
                                out, dr, msg, cancel_flag)) {
        out.state = state_;
        out.outcome = (state_ == ExecutionState::Stopped) ? HandoffOutcome::ReachedStopped
                                                          : HandoffOutcome::ContinuedActive;
        out.discard_reason = dr;
        out.reason = msg;
        last_reason_ = msg;
        return finalize(std::move(out));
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
    return finalize(std::move(out));
}

ExecutorStepResult OnlineTrajectoryExecutor::validate_prefix_or_brake(
    double t_now, double t_handoff, const std::atomic<bool>* cancel_flag) {
    if (!std::isfinite(t_now) || !std::isfinite(t_handoff)) {
        throw std::invalid_argument("validate_prefix_or_brake timestamps must be finite");
    }
    if (t_handoff < t_now - 1e-12) {
        throw std::invalid_argument("validate_prefix_or_brake requires t_handoff >= t_now");
    }
    const auto t0 = SteadyClock::now();
    auto finalize = [&](ExecutorStepResult res) {
        res.total_ms = elapsed_ms(t0);
        return res;
    };
    auto snap = world_->snapshot();
    ExecutorStepResult out;
    out.world_version = snap->version;

    if (state_ == ExecutionState::EmergencyStop) {
        out.state = state_;
        out.outcome = HandoffOutcome::RejectedInEmergencyStop;
        out.discard_reason = PlanDiscardReason::EmergencyStopLatched;
        out.prefix_safe = false;
        out.reason = last_reason_;
        return finalize(std::move(out));
    }
    if ((state_ != ExecutionState::Executing && state_ != ExecutionState::Braking) || !has_active_traj_) {
        out.state = state_;
        out.outcome = (state_ == ExecutionState::Stopped) ? HandoffOutcome::ReachedStopped
                                                          : HandoffOutcome::ContinuedActive;
        out.prefix_safe = true;
        return finalize(std::move(out));
    }

    constexpr double kExecTimeTol = 1e-9;
    if (t_now < t_on_active_ - kExecTimeTol) {
        const std::string msg =
            "execution time regression in validate_prefix_or_brake: t_now (" + std::to_string(t_now) +
            ") precedes active execution time t_on_active (" + std::to_string(t_on_active_) + ")";
        out.state = state_;
        out.outcome = (state_ == ExecutionState::Braking) ? HandoffOutcome::ContinuedBraking
                                                          : HandoffOutcome::ContinuedActive;
        out.discard_reason = PlanDiscardReason::InvalidExecutionTime;
        out.prefix_safe = false;
        out.braking_certified = (state_ == ExecutionState::Braking);
        out.reason = msg;
        last_reason_ = msg;
        return finalize(std::move(out));
    }

    const auto* mc_ptr = manifold_constraints_.empty() ? nullptr : &manifold_constraints_;
    const double t_end = active_traj_.duration();
    const double ta = std::clamp(std::max(t_now, t_on_active_), 0.0, t_end);
    const double tb = std::clamp(std::max(ta, t_handoff), 0.0, t_end);
    const auto t_p0 = SteadyClock::now();
    const auto pchk = validate_active_interval_on_snapshot(
        *snap, active_traj_, ta, tb, config_, mc_ptr, cancel_flag);
    out.prefix_validate_ms = elapsed_ms(t_p0);
    if (pchk.ok) {
        out.state = state_;
        out.outcome = (state_ == ExecutionState::Braking) ? HandoffOutcome::ContinuedBraking
                                                          : HandoffOutcome::ContinuedActive;
        out.prefix_safe = true;
        return finalize(std::move(out));
    }

    const int J = snap->kin.num_joints();
    Eigen::VectorXd q_now(J), dq_now(J), ddq_now(J);
    active_traj_.sample_single(ta, q_now, &dq_now, &ddq_now);
    const Eigen::VectorXd* ddq_ptr = (config_.spline_order == 5) ? &ddq_now : nullptr;
    const std::string trig = "execution prefix unsafe: " + pchk.reason;
    auto res = enter_braking_or_estop(*snap, q_now, dq_now, ddq_ptr,
                                      PlanDiscardReason::UnsafeExecutionPrefix, false, trig, cancel_flag);
    res.prefix_validate_ms = out.prefix_validate_ms;
    return finalize(std::move(res));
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
    const auto t0 = SteadyClock::now();
    auto finalize = [&](ExecutorStepResult res) {
        res.total_ms = elapsed_ms(t0);
        return res;
    };
    auto snap = world_->snapshot();
    ExecutorStepResult out;
    out.world_version = snap->version;

    if (state_ == ExecutionState::EmergencyStop) {
        out.state = state_;
        out.outcome = HandoffOutcome::RejectedInEmergencyStop;
        out.discard_reason = PlanDiscardReason::EmergencyStopLatched;
        out.prefix_safe = false;
        out.reason = "executor is latched in emergency_stop; call reset_from_emergency_stop() once safe";
        return finalize(std::move(out));
    }

    const int J = snap->kin.num_joints();
    const auto* mc_ptr = manifold_constraints_.empty() ? nullptr : &manifold_constraints_;

    // While Braking: validate and advance the certified braking trajectory until safely Stopped.
    constexpr double kExecTimeTol = 1e-9;
    if (state_ == ExecutionState::Braking) {
        if (!has_active_traj_) {
            state_ = ExecutionState::Stopped;
            out.state = state_;
            out.outcome = HandoffOutcome::ReachedStopped;
            return finalize(std::move(out));
        }
        if (t_now < t_on_active_ - kExecTimeTol) {
            const std::string msg =
                "execution time regression while braking: t_now (" + std::to_string(t_now) +
                ") precedes active braking time t_on_active (" + std::to_string(t_on_active_) + ")";
            out.state = state_;
            out.outcome = HandoffOutcome::ContinuedBraking;
            out.discard_reason = PlanDiscardReason::InvalidExecutionTime;
            out.prefix_safe = false;
            out.braking_certified = true;
            out.reason = msg;
            last_reason_ = msg;
            return finalize(std::move(out));
        }
        const double dur = active_traj_.duration();
        const double ta = std::clamp(std::max(t_now, t_on_active_), 0.0, dur);
        const double tb = std::clamp(std::max(ta, t_handoff), 0.0, dur);
        const auto t_p0 = SteadyClock::now();
        const auto vchk = validate_active_interval_on_snapshot(
            *snap, active_traj_, ta, tb, config_, mc_ptr, cancel_flag);
        out.prefix_validate_ms = elapsed_ms(t_p0);
        if (!vchk.ok) {
            Eigen::VectorXd q_b(J), dq_b(J), ddq_b(J);
            active_traj_.sample_single(ta, q_b, &dq_b, &ddq_b);
            const Eigen::VectorXd* ddq_ptr = (config_.spline_order == 5) ? &ddq_b : nullptr;
            auto res = enter_braking_or_estop(*snap, q_b, dq_b, ddq_ptr,
                                              PlanDiscardReason::UnsafeExecutionPrefix, false,
                                              "braking slice unsafe: " + vchk.reason, cancel_flag);
            res.prefix_validate_ms = out.prefix_validate_ms;
            return finalize(std::move(res));
        }
        t_on_active_ = tb;
        if (tb >= dur - 1e-9) {
            q_stopped_ = active_traj_.positions.bottomRows<1>().transpose();
            state_ = ExecutionState::Stopped;
            out.state = state_;
            out.outcome = HandoffOutcome::ReachedStopped;
            out.braking_certified = true;
            return finalize(std::move(out));
        }
        out.state = state_;
        out.outcome = HandoffOutcome::ContinuedBraking;
        out.braking_certified = true;
        return finalize(std::move(out));
    }

    // While Idle or Stopped: recover to Executing when a certified fresh plan from rest arrives.
    if (state_ == ExecutionState::Idle || state_ == ExecutionState::Stopped) {
        const Eigen::VectorXd zero_vec = Eigen::VectorXd::Zero(J);
        const bool have_stop_q = (state_ == ExecutionState::Stopped && q_stopped_.size() == J);
        PlanDiscardReason dr = PlanDiscardReason::None;
        std::string msg;
        if (!certify_candidate_plan(*snap, candidate,
                                    have_stop_q ? &q_stopped_ : nullptr,
                                    have_stop_q ? &zero_vec : nullptr,
                                    (have_stop_q && config_.spline_order == 5) ? &zero_vec : nullptr,
                                    out, dr, msg, cancel_flag)) {
            out.state = state_;
            out.outcome = (state_ == ExecutionState::Stopped) ? HandoffOutcome::ReachedStopped
                                                              : HandoffOutcome::ContinuedActive;
            out.discard_reason = dr;
            out.reason = msg;
            last_reason_ = msg;
            return finalize(std::move(out));
        }
        state_ = ExecutionState::Executing;
        has_active_traj_ = true;
        active_traj_ = candidate.trajectory;
        t_on_active_ = 0.0;
        active_world_version_ = candidate.world_version;
        last_reason_.clear();
        out.state = state_;
        out.outcome = HandoffOutcome::Committed;
        return finalize(std::move(out));
    }

    // state_ == ExecutionState::Executing:
    // Step 0 (P1): Enforce monotonic execution clock (prevent stale/regressed t_now from re-anchoring
    //              or bypassing start_trajectory state guards via commit_replan).
    if (!has_active_traj_) {
        out.state = state_;
        out.outcome = HandoffOutcome::ContinuedActive;
        out.discard_reason = PlanDiscardReason::InvalidExecutorState;
        out.prefix_safe = false;
        out.reason = "executor is in executing state without an active trajectory";
        last_reason_ = out.reason;
        return finalize(std::move(out));
    }
    if (t_now < t_on_active_ - kExecTimeTol) {
        const std::string msg =
            "execution time regression: t_now (" + std::to_string(t_now) +
            ") precedes active execution time t_on_active (" + std::to_string(t_on_active_) + ")";
        out.state = state_;
        out.outcome = HandoffOutcome::ContinuedActive;
        out.discard_reason = PlanDiscardReason::InvalidExecutionTime;
        out.prefix_safe = false;
        out.reason = msg;
        last_reason_ = msg;
        return finalize(std::move(out));
    }

    // Step 1 (P1): Certify execution prefix [t_now, t_handoff] on the CURRENT snapshot BEFORE handoff.
    const double dur = active_traj_.duration();
    const double ta = std::clamp(std::max(t_now, t_on_active_), 0.0, dur);
    const double tb = std::clamp(std::max(ta, t_handoff), 0.0, dur);
    const auto t_p0 = SteadyClock::now();
    const auto pchk = validate_active_interval_on_snapshot(
        *snap, active_traj_, ta, tb, config_, mc_ptr, cancel_flag);
    out.prefix_validate_ms = elapsed_ms(t_p0);
    if (!pchk.ok) {
        Eigen::VectorXd q_now(J), dq_now(J), ddq_now(J);
        active_traj_.sample_single(ta, q_now, &dq_now, &ddq_now);
        const Eigen::VectorXd* ddq_ptr = (config_.spline_order == 5) ? &ddq_now : nullptr;
        auto res = enter_braking_or_estop(*snap, q_now, dq_now, ddq_ptr,
                                          PlanDiscardReason::UnsafeExecutionPrefix, false,
                                          "execution prefix unsafe before handoff: " + pchk.reason,
                                          cancel_flag);
        res.prefix_validate_ms = out.prefix_validate_ms;
        return finalize(std::move(res));
    }

    // Step 2: Re-certify candidate plan (cancel / timeout / fail / stale world_version / full snapshot certification / continuity).
    Eigen::VectorXd q_sw(J), dq_sw(J), ddq_sw(J);
    active_traj_.sample_single(tb, q_sw, &dq_sw, &ddq_sw);
    PlanDiscardReason dr = PlanDiscardReason::None;
    std::string msg;
    const Eigen::VectorXd* exp_ddq =
        (active_traj_.spline_order == 5 && config_.spline_order == 5) ? &ddq_sw : nullptr;
    if (certify_candidate_plan(*snap, candidate, &q_sw, &dq_sw, exp_ddq, out, dr, msg, cancel_flag)) {
        active_traj_ = candidate.trajectory;
        active_world_version_ = candidate.world_version;
        t_on_active_ = 0.0;
        last_reason_.clear();
        out.state = ExecutionState::Executing;
        out.outcome = HandoffOutcome::Committed;
        out.discard_reason = PlanDiscardReason::None;
        return finalize(std::move(out));
    }

    // Step 3: Candidate was discarded; verify whether remaining suffix of active_traj_ is still safe.
    const auto t_s0 = SteadyClock::now();
    const auto schk = validate_active_interval_on_snapshot(
        *snap, active_traj_, ta, dur, config_, mc_ptr, cancel_flag);
    out.suffix_validate_ms = elapsed_ms(t_s0);
    if (schk.ok) {
        t_on_active_ = tb;
        last_reason_ = msg;
        out.state = ExecutionState::Executing;
        out.outcome = HandoffOutcome::ContinuedActive;
        out.discard_reason = dr;
        out.reason = msg;
        return finalize(std::move(out));
    }

    // Remaining suffix is unsafe and no valid replacement plan is available -> certified braking!
    const double t_brake_start = brake_at_t_now ? ta : tb;
    Eigen::VectorXd q_b(J), dq_b(J), ddq_b(J);
    active_traj_.sample_single(t_brake_start, q_b, &dq_b, &ddq_b);
    const Eigen::VectorXd* ddq_ptr = (config_.spline_order == 5) ? &ddq_b : nullptr;
    const std::string trig = msg + "; remaining active trajectory unsafe: " + schk.reason;
    auto res = enter_braking_or_estop(*snap, q_b, dq_b, ddq_ptr, dr, true, trig, cancel_flag);
    res.prefix_validate_ms = out.prefix_validate_ms;
    res.candidate_certify_ms = out.candidate_certify_ms;
    res.suffix_validate_ms = out.suffix_validate_ms;
    return finalize(std::move(res));
}

ExecutorStepResult OnlineTrajectoryExecutor::advance_braking(double dt_step,
                                                             const std::atomic<bool>* cancel_flag) {
    if (!std::isfinite(dt_step) || dt_step < 0.0) {
        throw std::invalid_argument("dt_step must be finite and >= 0");
    }
    const auto t0 = SteadyClock::now();
    auto finalize = [&](ExecutorStepResult res) {
        res.total_ms = elapsed_ms(t0);
        return res;
    };
    auto snap = world_->snapshot();
    ExecutorStepResult out;
    out.world_version = snap->version;

    if (state_ == ExecutionState::EmergencyStop) {
        out.state = state_;
        out.outcome = HandoffOutcome::RejectedInEmergencyStop;
        out.discard_reason = PlanDiscardReason::EmergencyStopLatched;
        out.prefix_safe = false;
        out.reason = last_reason_;
        return finalize(std::move(out));
    }
    if (state_ == ExecutionState::Stopped) {
        out.state = state_;
        out.outcome = HandoffOutcome::ReachedStopped;
        return finalize(std::move(out));
    }
    if (state_ != ExecutionState::Braking || !has_active_traj_) {
        out.state = state_;
        out.outcome = HandoffOutcome::ContinuedActive;
        return finalize(std::move(out));
    }

    const double dur = active_traj_.duration();
    const double ta = std::clamp(t_on_active_, 0.0, dur);
    const double tb = std::clamp(ta + dt_step, 0.0, dur);
    const auto* mc_ptr = manifold_constraints_.empty() ? nullptr : &manifold_constraints_;
    const auto t_p0 = SteadyClock::now();
    const auto vchk = validate_active_interval_on_snapshot(
        *snap, active_traj_, ta, tb, config_, mc_ptr, cancel_flag);
    out.prefix_validate_ms = elapsed_ms(t_p0);
    if (!vchk.ok) {
        const int J = snap->kin.num_joints();
        Eigen::VectorXd q_b(J), dq_b(J), ddq_b(J);
        active_traj_.sample_single(ta, q_b, &dq_b, &ddq_b);
        const Eigen::VectorXd* ddq_ptr = (config_.spline_order == 5) ? &ddq_b : nullptr;
        auto res = enter_braking_or_estop(*snap, q_b, dq_b, ddq_ptr,
                                          PlanDiscardReason::UnsafeExecutionPrefix, false,
                                          "braking trajectory invalidated by environment change: " + vchk.reason,
                                          cancel_flag);
        res.prefix_validate_ms = out.prefix_validate_ms;
        return finalize(std::move(res));
    }

    t_on_active_ = tb;
    if (tb >= dur - 1e-9) {
        q_stopped_ = active_traj_.positions.bottomRows<1>().transpose();
        state_ = ExecutionState::Stopped;
        out.state = state_;
        out.outcome = HandoffOutcome::ReachedStopped;
        out.braking_certified = true;
        return finalize(std::move(out));
    }
    out.state = ExecutionState::Braking;
    out.outcome = HandoffOutcome::ContinuedBraking;
    out.braking_certified = true;
    return finalize(std::move(out));
}

ExecutorStepResult OnlineTrajectoryExecutor::trigger_braking(
    const Eigen::VectorXd& q_now,
    const Eigen::VectorXd& dq_now,
    const Eigen::VectorXd* ddq_now,
    const std::atomic<bool>* cancel_flag) {
    if (ddq_now != nullptr && config_.spline_order != 5) {
        throw std::invalid_argument("ddq_now (start_acceleration) is only supported for spline_order == 5 (quintic)");
    }
    const auto t0 = SteadyClock::now();
    auto finalize = [&](ExecutorStepResult res) {
        res.total_ms = elapsed_ms(t0);
        return res;
    };
    auto snap = world_->snapshot();
    if (state_ == ExecutionState::EmergencyStop) {
        ExecutorStepResult out;
        out.world_version = snap->version;
        out.state = state_;
        out.outcome = HandoffOutcome::RejectedInEmergencyStop;
        out.discard_reason = PlanDiscardReason::EmergencyStopLatched;
        out.prefix_safe = false;
        out.reason = last_reason_;
        return finalize(std::move(out));
    }
    return finalize(enter_braking_or_estop(*snap, q_now, dq_now, ddq_now,
                                           PlanDiscardReason::None, true, "explicit braking triggered",
                                           cancel_flag));
}

ExecutorStepResult OnlineTrajectoryExecutor::reset_from_emergency_stop(const Eigen::VectorXd& q_settled) {
    const auto t0 = SteadyClock::now();
    auto finalize = [&](ExecutorStepResult res) {
        res.total_ms = elapsed_ms(t0);
        return res;
    };
    auto snap = world_->snapshot();
    const int J = snap->kin.num_joints();
    if (static_cast<int>(q_settled.size()) != J || !q_settled.allFinite()) {
        throw std::invalid_argument("q_settled must be finite and match num_joints");
    }

    ExecutorStepResult out;
    out.world_version = snap->version;

    // Certify q_settled is within joint limits, collision-free, and manifold-valid at rest.
    const auto t_c0 = SteadyClock::now();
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
    out.candidate_certify_ms = elapsed_ms(t_c0);
    if (!vchk.ok) {
        out.state = state_;
        out.outcome = HandoffOutcome::RejectedInEmergencyStop;
        out.discard_reason = PlanDiscardReason::EmergencyStopLatched;
        out.prefix_safe = false;
        out.reason = "cannot reset emergency_stop: settled state is unsafe (" + vchk.reason + ")";
        last_reason_ = out.reason;
        return finalize(std::move(out));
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
    return finalize(std::move(out));
}

}  // namespace gobot::planning
