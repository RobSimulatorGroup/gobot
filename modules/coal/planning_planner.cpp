#include "planning_planner.hpp"
#include "planning_scurve.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <set>
#include <stdexcept>
#include <tuple>

namespace gobot::planning {

void validate_toppra_config(const SolverConfigNative& cfg, bool /*has_start_bc*/) {
    if (cfg.retimer != RetimerType::Toppra) return;
    if (!gobot_planning_has_toppra()) {
        throw std::runtime_error("TOPP-RA retimer is unavailable (built with GOB_BUILD_TOPPRA=OFF)");
    }
    if (cfg.has_dt || !cfg.retime) {
        throw std::invalid_argument("retimer='toppra' requires free timing (dt=None, retime=True)");
    }
    if (!cfg.stop_at_endpoints) {
        throw std::invalid_argument(
            "retimer='toppra' requires stop_at_endpoints=True (stationary goal; explicit moving start is supported)");
    }
}

namespace planner_detail {

namespace {

std::vector<int> dense_waypoint_indices(const RowMatrixXd& path, int count, int fixed_start, int fixed_end,
                                               const std::vector<int>& retimed_indices) {
    const int last = static_cast<int>(path.rows()) - 1;
    std::vector<double> length(last + 1, 0.0);
    for (int i = 1; i <= last; ++i) {
        length[i] = length[i - 1] + (path.row(i) - path.row(i - 1)).norm();
    }
    std::vector<int> result(count, retimed_indices.front());
    std::fill(result.end() - fixed_end, result.end(), retimed_indices.back());
    const int free_count = count - fixed_start - fixed_end;
    for (int k = fixed_start; k < count - fixed_end; ++k) {
        const double target = length.back() * (k - fixed_start + 1) / (free_count + 1);
        int i = static_cast<int>(std::lower_bound(length.begin(), length.end(), target) - length.begin());
        if (i > 0 && target - length[i - 1] < length[i] - target) --i;
        result[k] = retimed_indices[i];
    }
    return result;
}

RowMatrixXd linear_seed(const Eigen::VectorXd& start, const Eigen::VectorXd& goal,
                               int waypoints, int fixed_start, int fixed_end,
                               const std::vector<std::pair<int, Eigen::VectorXd>>& joint_targets) {
    const int J = static_cast<int>(start.size());
    std::vector<std::pair<int, Eigen::VectorXd>> anchors;
    anchors.emplace_back(fixed_start - 1, start);
    for (const auto& [idx, jt] : joint_targets) {
        if (idx >= fixed_start && idx < waypoints - fixed_end) anchors.emplace_back(idx, jt);
    }
    std::sort(anchors.begin(), anchors.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    anchors.emplace_back(waypoints - fixed_end, goal);

    RowMatrixXd out(waypoints, J);
    for (int t = 0; t < fixed_start; ++t) out.row(t) = start.transpose();
    for (int t = waypoints - fixed_end; t < waypoints; ++t) out.row(t) = goal.transpose();
    for (size_t k = 0; k + 1 < anchors.size(); ++k) {
        const int i0 = anchors[k].first;
        const int i1 = anchors[k + 1].first;
        const Eigen::VectorXd& a = anchors[k].second;
        const Eigen::VectorXd& b = anchors[k + 1].second;
        const int span = std::max(1, i1 - i0);
        for (int t = i0; t <= i1; ++t) {
            if (t >= fixed_start && t < waypoints - fixed_end) {
                const double frac = static_cast<double>(t - i0) / static_cast<double>(span);
                out.row(t) = ((1.0 - frac) * a + frac * b).transpose();
            }
        }
    }
    return out;
}

struct TrajectoryValidationResult {
    StrictCCDResult strict_ccd = StrictCCDResult::NotRun;
    bool ok = false;
    bool cancelled = false;
    std::string reason;
    std::set<int> bad_segments;
    std::set<int> manifold_bad_segments;
};

TrajectoryValidationResult validate_trajectory_atomic(
    const WorldSnapshot& snap,
    const TrajectoryNative& traj,
    const SolverConfigNative& cfg,
    const Eigen::VectorXd& vmax,
    const Eigen::VectorXd& amax,
    const Eigen::VectorXd& jmax,
    const Eigen::VectorXd& lo,
    const Eigen::VectorXd& hi,
    const std::vector<PoseConstraintSpec>* manifold_constraints,
    std::vector<double>& samples,
    std::vector<double>& frames,
    std::vector<int64_t>& screen_rows,
    std::vector<int64_t>& screen_pairs,
    std::vector<int64_t>& viol_rows,
    std::vector<int64_t>& viol_pairs,
    const std::atomic<bool>* cancel_flag = nullptr,
    bool check_bounds = true) {
    TrajectoryValidationResult res;
    auto is_cancelled = [&]() -> bool {
        return cancel_flag != nullptr && cancel_flag->load(std::memory_order_relaxed);
    };
    if (is_cancelled()) {
        res.cancelled = true;
        res.reason = "planning cancelled";
        return res;
    }
    const int T = traj.num_waypoints();
    const int J = traj.num_joints();
    if (T < 2 || J != snap.kin.num_joints()) {
        res.reason = "invalid trajectory dimensions";
        return res;
    }

    // 1. Exact/certified continuous position, velocity, acceleration & quintic jerk verification.
    if (check_bounds) {
        auto bchk = check_trajectory_bounds(
            traj, vmax, amax, true, true, 1e-5, &lo, &hi, &jmax, traj.spline_order == 5);
        if (!bchk.ok) {
            res.reason = bchk.reason;
            res.bad_segments.insert(bchk.bad_segments.begin(), bchk.bad_segments.end());
        }
    }

    // 2. Sample actual spline curve and check discrete & continuous CCD.
    int substeps = std::max(2 * cfg.collision_substeps, 4);
    if (cfg.max_segment_length > 0.0 && T >= 2) {
        double longest = 0.0;
        for (int i = 0; i + 1 < T; ++i) {
            longest = std::max(longest, (traj.positions.row(i + 1) - traj.positions.row(i)).norm());
        }
        substeps = std::max(substeps, static_cast<int>(std::ceil(longest / cfg.max_segment_length)));
    }

    traj.sample_segments(substeps, samples);
    const int64_t S = static_cast<int64_t>((T - 1) * substeps + 1);
    for (int64_t s = 0; s < S; ++s) {
        const double* qs = samples.data() + s * J;
        for (int j = 0; j < J; ++j) {
            if (!std::isfinite(qs[j]) || qs[j] < lo(j) - 1e-6 || qs[j] > hi(j) + 1e-6) {
                res.bad_segments.insert(std::min(static_cast<int>(s / substeps), T - 2));
                if (res.reason.empty()) res.reason = "retimed spline curve violates joint limits";
                break;
            }
        }
    }

    const int P = static_cast<int>(snap.pairs.size());
    const bool use_esdf = snap.has_esdf();
    const bool has_col = (P > 0) || use_esdf;
    const double eff_wm = cfg.effective_world_margin();
    const int N_shapes = static_cast<int>(snap.shapes.size());
    const Eigen::VectorXd margins = (P > 0) ? snap.pair_margins(cfg.margin, eff_wm) : Eigen::VectorXd();

    if (res.bad_segments.empty() && has_col) {
        frames.resize(static_cast<size_t>(S * N_shapes * 12));
        snap.compute_frames(samples.data(), S, frames.data());

        const int n_passes = (P > 0 && snap.has_mesh) ? 2 : 1;
        for (int pass = 0; pass < n_passes; ++pass) {
            if (is_cancelled()) {
                res.cancelled = true;
                res.reason = "planning cancelled";
                return res;
            }
            const bool verify_orig = (pass == 1);
            const char* kind = verify_orig ? "mesh" : "convex";
            if (P > 0) {
                snap.screen_aabbs(frames.data(), S, margins.data(), verify_orig, substeps, screen_rows, screen_pairs);
                if (!screen_rows.empty()) {
                    snap.violating_pairs_indexed(frames.data(), S, screen_rows.data(), screen_pairs.data(),
                                                 static_cast<int64_t>(screen_rows.size()), margins.data(), verify_orig,
                                                 viol_rows, viol_pairs);
                    if (!viol_rows.empty()) {
                        const int seg0 = std::min(static_cast<int>(viol_rows[0] / substeps), T - 2);
                        res.reason = std::string("retimed Hermite ") + kind + " clearance failed on segment " +
                                     std::to_string(seg0) + ", pair " + snap.pair_display_name(viol_pairs[0]);
                        for (const int64_t r : viol_rows) {
                            res.bad_segments.insert(std::min(static_cast<int>(r / substeps), T - 2));
                        }
                        break;
                    }
                }
            }
            if (!verify_orig && use_esdf) {
                snap.violating_esdf_samples(samples.data(), frames.data(), S, eff_wm, viol_rows, viol_pairs);
                if (!viol_rows.empty()) {
                    const int seg0 = std::min(static_cast<int>(viol_rows[0] / substeps), T - 2);
                    res.reason = std::string("retimed Hermite ESDF clearance failed on segment ") +
                                 std::to_string(seg0) + ", pair " + snap.pair_display_name(viol_pairs[0]);
                    for (const int64_t r : viol_rows) {
                        res.bad_segments.insert(std::min(static_cast<int>(r / substeps), T - 2));
                    }
                    break;
                }
            }
            if (!verify_orig) {
                bool ccd_cancelled = false;
                auto ccd_hit = snap.first_violation_continuous(
                    traj.positions.data(), T, substeps, frames.data(), margins.data(),
                    false, 1e-3, traj.times.data(), traj.velocities.data(),
                    cfg.strict_ccd, traj.accelerations.data(), traj.spline_order, eff_wm,
                    cancel_flag, &ccd_cancelled);
                if (ccd_cancelled || is_cancelled()) {
                    res.cancelled = true;
                    res.reason = "planning cancelled";
                    return res;
                }
                if (cfg.strict_ccd) {
                    res.strict_ccd = ccd_hit ? StrictCCDResult::Failed : StrictCCDResult::Passed;
                }
                if (ccd_hit.has_value()) {
                    const char* ckind = (ccd_hit->pair_id < 0) ? "ESDF" : kind;
                    res.reason = std::string("retimed Hermite continuous ") + ckind + " clearance failed on segment " +
                                 std::to_string(ccd_hit->seg) + ", pair " + snap.pair_display_name(ccd_hit->pair_id);
                    res.bad_segments.insert(ccd_hit->seg);
                    break;
                }
            }
        }
    }

    // 3. Certified continuous manifold verification along the actual played cubic/quintic spline.
    const bool has_manifold = (manifold_constraints != nullptr && !manifold_constraints->empty());
    if (res.bad_segments.empty() && has_manifold) {
        const auto mchk = verify_spline_manifold_constraints(snap, traj, *manifold_constraints, false);
        if (!mchk.ok) {
            res.reason = mchk.reason;
            for (const int s : mchk.bad_segments) {
                res.bad_segments.insert(s);
                res.manifold_bad_segments.insert(s);
            }
        }
    }

    res.ok = res.reason.empty() && res.bad_segments.empty();
    return res;
}

}  // namespace

}  // namespace planner_detail

TrajectoryValidationNative validate_trajectory_on_snapshot(
    const WorldSnapshot& snap,
    const TrajectoryNative& traj,
    const SolverConfigNative& cfg,
    const std::vector<PoseConstraintSpec>* manifold_constraints,
    const std::atomic<bool>* cancel_flag,
    bool check_bounds) {
    if (!std::isfinite(cfg.velocity_scale) || cfg.velocity_scale <= 0.0) {
        throw std::invalid_argument("velocity_scale must be finite and positive");
    }
    if (!std::isfinite(cfg.acceleration_scale) || cfg.acceleration_scale <= 0.0) {
        throw std::invalid_argument("acceleration_scale must be finite and positive");
    }
    if (!std::isfinite(cfg.jerk_scale) || cfg.jerk_scale <= 0.0) {
        throw std::invalid_argument("jerk_scale must be finite and positive");
    }
    if (manifold_constraints != nullptr && !manifold_constraints->empty()) {
        manifold_detail::validate_manifold_specs(snap, *manifold_constraints);
    }
    const Eigen::VectorXd vmax = snap.kin.velocity_limit() * cfg.velocity_scale;
    const Eigen::VectorXd amax = snap.kin.acceleration_limit() * cfg.acceleration_scale;
    const Eigen::VectorXd jmax = snap.kin.jerk_limit() * cfg.jerk_scale;
    std::vector<double> samples, frames;
    std::vector<int64_t> screen_rows, screen_pairs, viol_rows, viol_pairs;
    auto vres = planner_detail::validate_trajectory_atomic(
        snap, traj, cfg, vmax, amax, jmax, snap.kin.lower(), snap.kin.upper(),
        manifold_constraints, samples, frames, screen_rows, screen_pairs, viol_rows, viol_pairs,
        cancel_flag, check_bounds);
    TrajectoryValidationNative out;
    out.strict_ccd = vres.strict_ccd;
    out.ok = vres.ok;
    out.cancelled = vres.cancelled;
    out.reason = std::move(vres.reason);
    out.bad_segments.assign(vres.bad_segments.begin(), vres.bad_segments.end());
    out.manifold_bad_segments.assign(vres.manifold_bad_segments.begin(), vres.manifold_bad_segments.end());
    return out;
}

TrajectoryCertificationNative certify_trajectory_on_snapshot(
    const WorldSnapshot& snap,
    const TrajectoryNative& traj,
    const SolverConfigNative& cfg,
    const std::vector<uint8_t>* active_mask,
    const Eigen::VectorXd* expected_locked_q,
    const std::vector<PoseConstraintSpec>* manifold_constraints,
    const TrajectoryCertificationOptions& opts,
    const std::atomic<bool>* cancel_flag) {
    TrajectoryCertificationNative out;
    out.strict_ccd = cfg.strict_ccd ? StrictCCDResult::NotRun : StrictCCDResult::NotRun;
    auto set_first_reason = [&](const std::string& r) {
        if (out.reason.empty()) {
            out.reason = r;
        }
    };

    const int T = traj.num_waypoints();
    const int J = snap.kin.num_joints();
    if (T < 2 || J <= 0 || traj.num_joints() != J || traj.times.size() != T ||
        traj.velocities.rows() != T || traj.velocities.cols() != J ||
        traj.accelerations.rows() != T || traj.accelerations.cols() != J) {
        out.reason = "trajectory has invalid shape or joint count";
        return out;
    }
    if (traj.spline_order != 3 && traj.spline_order != 5) {
        out.reason = "trajectory spline_order must be 3 or 5";
        return out;
    }
    if (opts.require_matching_spline_order && traj.spline_order != cfg.spline_order) {
        out.reason = "trajectory spline_order (" + std::to_string(traj.spline_order) +
                     ") does not match config (" + std::to_string(cfg.spline_order) + ")";
        return out;
    }
    if (!traj.times.allFinite() || !traj.positions.allFinite() ||
        !traj.velocities.allFinite() || !traj.accelerations.allFinite()) {
        out.reason = "trajectory contains non-finite values";
        return out;
    }

    for (int k = 0; k + 1 < T; ++k) {
        const double h = traj.times(k + 1) - traj.times(k);
        if (h < 0.0) {
            out.reason = "trajectory timestamps are non-monotonic on segment " + std::to_string(k);
            return out;
        }
        if (h == 0.0) {
            if (!opts.allow_zero_duration_segments) {
                out.reason = "trajectory timestamps must be strictly increasing (segment " +
                             std::to_string(k) + ")";
                return out;
            }
            const bool pos_eq = (traj.positions.row(k + 1) - traj.positions.row(k)).lpNorm<Eigen::Infinity>() == 0.0;
            const bool vel_eq = (traj.velocities.row(k + 1) - traj.velocities.row(k)).lpNorm<Eigen::Infinity>() <= 1e-9;
            const bool acc_eq = (traj.spline_order != 5) ||
                ((traj.accelerations.row(k + 1) - traj.accelerations.row(k)).lpNorm<Eigen::Infinity>() <= 1e-9);
            if (!pos_eq || !vel_eq || !acc_eq) {
                out.reason = "trajectory has discontinuous zero-duration segment " + std::to_string(k);
                return out;
            }
        }
    }

    out.structurally_valid = true;

    // Gate 2: Strict time origin |times[0]| <= 1e-12.
    if (std::abs(traj.times(0)) <= TrajectoryCertificationTolerances::kTimeOriginTol) {
        out.timing_valid = true;
    } else {
        out.timing_valid = false;
        char buf[160];
        std::snprintf(buf, sizeof(buf),
                      "trajectory must start at t = 0 (found times[0] = %.6g s)",
                      traj.times(0));
        set_first_reason(buf);
    }

    // Gate 4: Continuous locked/inactive joint invariance across every spline segment.
    if (active_mask != nullptr && !active_mask->empty()) {
        const LockedJointCheckResult lchk = check_locked_joints_continuous(
            traj, *active_mask, expected_locked_q, &snap.kin.joint_names());
        out.inactive_joints_locked = lchk.ok;
        if (!lchk.ok) {
            set_first_reason(lchk.reason);
        }
    } else {
        out.inactive_joints_locked = true;
    }

    // Gate 5: Stationary start (|v(0)| <= 1e-6, quintic |a(0)| <= 1e-5).
    {
        const double v0 = traj.velocities.row(0).lpNorm<Eigen::Infinity>();
        const double a0 = (traj.spline_order == 5)
            ? traj.accelerations.row(0).lpNorm<Eigen::Infinity>()
            : 0.0;
        out.stationary_start =
            (v0 <= TrajectoryCertificationTolerances::kEndpointVelTol) &&
            (a0 <= TrajectoryCertificationTolerances::kEndpointAccTol);
        if (opts.require_stationary_start && !out.stationary_start) {
            char buf[220];
            std::snprintf(
                buf, sizeof(buf),
                "moving-start trajectory (max |v(0)|=%.2e, |a(0)|=%.2e) failed stationary start check",
                v0, a0);
            set_first_reason(buf);
        }
    }

    // Gate 6: Stationary goal (|v(T)| <= 1e-6, quintic |a(T)| <= 1e-5).
    const bool check_goal_rest = opts.require_stationary_goal || cfg.stop_at_endpoints;
    {
        const double vT = traj.velocities.row(T - 1).lpNorm<Eigen::Infinity>();
        const double aT = (traj.spline_order == 5)
            ? traj.accelerations.row(T - 1).lpNorm<Eigen::Infinity>()
            : 0.0;
        out.stationary_goal =
            (vT <= TrajectoryCertificationTolerances::kEndpointVelTol) &&
            (aT <= TrajectoryCertificationTolerances::kEndpointAccTol);
        if (check_goal_rest && !out.stationary_goal) {
            char buf[220];
            std::snprintf(
                buf, sizeof(buf),
                "non-stationary goal (max |v(T)|=%.2e, |a(T)|=%.2e) failed terminal rest check",
                vT, aT);
            set_first_reason(buf);
        }
    }

    const bool cheap_gates_ok =
        out.timing_valid &&
        out.inactive_joints_locked &&
        (!opts.require_stationary_start || out.stationary_start) &&
        (!check_goal_rest || out.stationary_goal);
    if (opts.fail_fast && !cheap_gates_ok) {
        out.ok = false;
        return out;
    }

    // Gate 1: Full continuous dynamics bounds, joint limits, collision, strict CCD, and manifold.
    SolverConfigNative eff_cfg = cfg;
    eff_cfg.spline_order = traj.spline_order;
    const TrajectoryValidationNative vchk = validate_trajectory_on_snapshot(
        snap, traj, eff_cfg, manifold_constraints, cancel_flag, /*check_bounds=*/true);
    out.strict_ccd = vchk.strict_ccd;
    out.cancelled = vchk.cancelled;
    out.dynamics_and_collision_ok = vchk.ok;
    out.bad_segments = vchk.bad_segments;
    out.manifold_bad_segments = vchk.manifold_bad_segments;
    if (vchk.cancelled) {
        out.reason = "trajectory certification was cancelled";
        out.ok = false;
        return out;
    }
    if (!vchk.ok) {
        set_first_reason(vchk.reason.empty()
                             ? "trajectory failed dynamics or collision certification"
                             : vchk.reason);
    }

    out.ok = cheap_gates_ok && out.dynamics_and_collision_ok;
    if (out.ok) {
        out.reason.clear();
    }
    return out;
}

FinalizeResultNative finalize_trajectory(
    const WorldSnapshot& snap,
    const RowMatrixXd& positions_in,
    const SolverConfigNative& cfg,
    const std::vector<PoseConstraintSpec>* manifold_constraints,
    const std::vector<uint8_t>* active_mask,
    const Eigen::VectorXd* start_velocity,
    const Eigen::VectorXd* start_acceleration,
    const std::chrono::steady_clock::time_point* deadline,
    const std::atomic<bool>* cancel_flag) {
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    FinalizeResultNative out;
    auto is_cancelled = [&]() -> bool {
        return cancel_flag != nullptr && cancel_flag->load(std::memory_order_relaxed);
    };
    if (is_cancelled()) {
        out.cancelled = true;
        out.reason = "planning cancelled";
        return out;
    }

    const int J = static_cast<int>(positions_in.cols());
    if (!std::isfinite(cfg.velocity_scale) || cfg.velocity_scale <= 0.0) {
        throw std::invalid_argument("velocity_scale must be finite and positive");
    }
    if (!std::isfinite(cfg.acceleration_scale) || cfg.acceleration_scale <= 0.0) {
        throw std::invalid_argument("acceleration_scale must be finite and positive");
    }
    if (!std::isfinite(cfg.jerk_scale) || cfg.jerk_scale <= 0.0) {
        throw std::invalid_argument("jerk_scale must be finite and positive");
    }
    const bool has_manifold = (manifold_constraints != nullptr && !manifold_constraints->empty());
    if (has_manifold) {
        manifold_detail::validate_manifold_specs(snap, *manifold_constraints);
    }
    if (cfg.spline_order != 3 && cfg.spline_order != 5) {
        throw std::invalid_argument("spline_order must be 3 (cubic) or 5 (quintic)");
    }
    if (start_acceleration != nullptr && cfg.spline_order != 5) {
        throw std::invalid_argument("start_acceleration is only supported for spline_order == 5 (quintic)");
    }
    const bool lock_knot0 = (start_velocity != nullptr) || (start_acceleration != nullptr);
    validate_toppra_config(cfg, lock_knot0);
    const Eigen::VectorXd vmax = snap.kin.velocity_limit() * cfg.velocity_scale;
    const Eigen::VectorXd amax = snap.kin.acceleration_limit() * cfg.acceleration_scale;
    const Eigen::VectorXd jmax = snap.kin.jerk_limit() * cfg.jerk_scale;
    const Eigen::VectorXd& lo = snap.kin.lower();
    const Eigen::VectorXd& hi = snap.kin.upper();
    const bool has_dt = cfg.has_dt || !cfg.retime;
    const double dt_val = cfg.has_dt ? cfg.dt : 0.1;
    const int spline_order = cfg.spline_order;
    std::vector<uint8_t> mask(static_cast<size_t>(J), 1);
    if (active_mask != nullptr && static_cast<int>(active_mask->size()) == J) {
        mask = *active_mask;
    }

    const int P = static_cast<int>(snap.pairs.size());
    const bool use_esdf = snap.has_esdf();
    const bool has_col = (P > 0) || use_esdf;
    const double eff_wm = cfg.effective_world_margin();
    const Eigen::VectorXd margins = (P > 0) ? snap.pair_margins(cfg.margin, eff_wm) : Eigen::VectorXd();

    RowMatrixXd positions = positions_in;
    std::vector<int> wp_indices(static_cast<size_t>(positions_in.rows()));
    for (int k = 0; k < static_cast<int>(positions_in.rows()); ++k) {
        wp_indices[static_cast<size_t>(k)] = k;
    }
    std::string last_error;
    std::vector<double> samples, frames;
    std::vector<int64_t> screen_rows, screen_pairs, viol_rows, viol_pairs;

    const int max_refine_rounds = (!has_dt && (has_manifold || lock_knot0)) ? 4 : 0;
    bool tried_seg0_brake = false;
    for (int refine = 0; refine <= max_refine_rounds; ++refine) {
        const int T = static_cast<int>(positions.rows());
        Eigen::VectorXd knot_scales = Eigen::VectorXd::Ones(T);
        std::set<int> manifold_bad_segs;
        std::set<int> last_bad_segs;

        for (int attempt = 0; attempt < 8; ++attempt) {
            if (is_cancelled()) {
                out.cancelled = true;
                out.retime_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                out.reason = "planning cancelled";
                return out;
            }
            if (deadline != nullptr && Clock::now() >= *deadline) {
                out.retime_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                out.reason = "replan time budget exceeded";
                return out;
            }
            TrajectoryNative traj;
            std::vector<int> toppra_wp_map;
            std::vector<int> toppra_seg_map;
            ToppraRetimeDiagnostics toppra_diag;
            if (cfg.retimer == RetimerType::Toppra) {
                try {
                    auto toppra_out = retime_candidate_toppra(
                        positions, vmax, amax, cfg.stop_at_endpoints, &knot_scales, &jmax, spline_order, &lo, &hi,
                        start_velocity, start_acceleration, deadline, cancel_flag);
                    if (toppra_out.cancelled || is_cancelled()) {
                        out.cancelled = true;
                        out.retime_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                        out.reason = "planning cancelled";
                        return out;
                    }
                    if (toppra_out.timed_out || (deadline != nullptr && Clock::now() >= *deadline)) {
                        out.retime_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                        out.reason = "replan time budget exceeded";
                        return out;
                    }
                    if (!toppra_out.head_feasible) {
                        last_error = "TOPP-RA moving head infeasible on segment 0";
                        last_bad_segs = {0};
                        manifold_bad_segs.clear();
                        break;  // Retry with a braking knot before validating any trajectory.
                    }
                    traj = std::move(toppra_out.trajectory);
                    toppra_wp_map = std::move(toppra_out.waypoint_indices);
                    toppra_seg_map = std::move(toppra_out.segment_to_input_seg);
                    toppra_diag = std::move(toppra_out.diagnostics);
                } catch (const std::invalid_argument&) {
                    throw;
                } catch (const std::runtime_error& err) {
                    last_error = err.what();
                    bool changed = false;
                    for (int k = 1; k < T - 1; ++k) {
                        if (knot_scales(k) > 0.0) {
                            knot_scales(k) = (attempt >= 2 || knot_scales(k) <= 0.25) ? 0.0 : (knot_scales(k) * 0.5);
                            changed = true;
                        }
                    }
                    if (!changed) break;
                    continue;
                }
            } else {
                traj = retime_detail::retime_candidate(
                    positions, vmax, amax, cfg.stop_at_endpoints, has_dt, dt_val, &knot_scales, &jmax, spline_order,
                    start_velocity, start_acceleration, &lo, &hi);
            }

            auto vres = planner_detail::validate_trajectory_atomic(
                snap, traj, cfg, vmax, amax, jmax, lo, hi, manifold_constraints,
                samples, frames, screen_rows, screen_pairs, viol_rows, viol_pairs, cancel_flag);
            out.strict_ccd = vres.strict_ccd;
            if (vres.cancelled || is_cancelled()) {
                out.cancelled = true;
                out.retime_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                out.reason = "planning cancelled";
                return out;
            }

            // Verify fixed start boundary preservation (never accept a dropped boundary).
            if (vres.ok && start_velocity != nullptr &&
                (traj.velocities.row(0).transpose() - *start_velocity).lpNorm<Eigen::Infinity>() > 1e-8) {
                vres.ok = false;
                vres.reason = "retimed trajectory failed to preserve start_velocity";
                vres.bad_segments.insert(0);
            }
            if (vres.ok && start_acceleration != nullptr &&
                (traj.accelerations.row(0).transpose() - *start_acceleration).lpNorm<Eigen::Infinity>() > 1e-8) {
                vres.ok = false;
                vres.reason = "retimed trajectory failed to preserve start_acceleration";
                vres.bad_segments.insert(0);
            }

            if (vres.ok) {
                out.success = true;
                out.trajectory = std::move(traj);
                if (!toppra_wp_map.empty()) {
                    for (int& idx : wp_indices) {
                        idx = toppra_wp_map[static_cast<size_t>(idx)];
                    }
                }
                out.waypoint_indices = std::move(wp_indices);
                if (cfg.retimer == RetimerType::Toppra) {
                    out.retimer_solve_path = toppra_solve_path_name(toppra_diag.solve_path);
                    out.retimer_used_fallback = toppra_diag.used_fallback;
                    out.retimer_fallback_reason = toppra_diag.fallback_reason;
                } else {
                    out.retimer_solve_path = "builtin";
                    out.retimer_used_fallback = false;
                    out.retimer_fallback_reason.clear();
                }
                out.retime_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                return out;
            }
            last_error = vres.reason;
            if (!toppra_seg_map.empty()) {
                std::set<int> mapped_bad;
                for (const int seg : vres.bad_segments) {
                    if (seg >= 0 && seg < static_cast<int>(toppra_seg_map.size())) {
                        mapped_bad.insert(toppra_seg_map[static_cast<size_t>(seg)]);
                    }
                }
                std::set<int> mapped_manifold;
                for (const int seg : vres.manifold_bad_segments) {
                    if (seg >= 0 && seg < static_cast<int>(toppra_seg_map.size())) {
                        mapped_manifold.insert(toppra_seg_map[static_cast<size_t>(seg)]);
                    }
                }
                vres.bad_segments = std::move(mapped_bad);
                vres.manifold_bad_segments = std::move(mapped_manifold);
            }
            manifold_bad_segs = std::move(vres.manifold_bad_segments);
            last_bad_segs = vres.bad_segments;
            if (has_dt) {
                if (vres.bad_segments.empty()) {
                    out.retime_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                    out.reason = last_error;
                    return out;
                }
            }

            // Damp knot velocities around offending segments (never damp knot 0 when start boundary is fixed).
            bool changed = false;
            for (const int seg : vres.bad_segments) {
                int knots_pair[2] = {seg, seg + 1};
                int count = 2;
                if (has_dt && !cfg.stop_at_endpoints) {
                    int filtered[2];
                    int fc = 0;
                    for (int k = 0; k < 2; ++k) {
                        if (knots_pair[k] > 0 && knots_pair[k] < T - 1) filtered[fc++] = knots_pair[k];
                    }
                    if (fc > 0) {
                        count = fc;
                        for (int k = 0; k < fc; ++k) knots_pair[k] = filtered[k];
                    }
                }
                for (int k = 0; k < count; ++k) {
                    const int knot = knots_pair[k];
                    if (lock_knot0 && knot == 0) continue;
                    const double old = knot_scales(knot);
                    if (old > 0.0) {
                        knot_scales(knot) = (attempt >= 2 || old <= 0.25) ? 0.0 : (old * 0.5);
                        changed = true;
                    }
                }
            }
            if (!changed) {
                const int start_i = lock_knot0 ? 1 : 0;
                if (!has_dt && start_i < T && (knot_scales.tail(T - start_i).array() > 0.0).any()) {
                    knot_scales.tail(T - start_i).setZero();
                } else {
                    break;
                }
            }
        }

        // If segment 0 failed under a fixed non-zero start_velocity/start_acceleration due to Hermite overshoot,
        // try inserting a minimum-distance braking knot right after q0 (optionally blended laterally toward q1)
        // so segment 0 stops cleanly and segment 1 turns from v=0. Uses 3rd-order S-curve braking distance for
        // spline_order == 5 when finite jerk limits are active.
        const bool has_moving_start_bc =
            (start_velocity != nullptr && start_velocity->squaredNorm() > 1e-12) ||
            (start_acceleration != nullptr && start_acceleration->squaredNorm() > 1e-12);
        if (lock_knot0 && !tried_seg0_brake && !has_dt && !has_manifold &&
            has_moving_start_bc &&
            last_bad_segs.count(0) > 0 && T < 512 && refine < max_refine_rounds) {
            tried_seg0_brake = true;
            double t_brake = 0.0;
            Eigen::VectorXd d_brake = Eigen::VectorXd::Zero(J);
            if (spline_order == 5) {
                for (int j = 0; j < J; ++j) {
                    const double vj = (start_velocity != nullptr) ? (*start_velocity)(j) : 0.0;
                    const double aj = (start_acceleration != nullptr) ? (*start_acceleration)(j) : 0.0;
                    if (std::abs(vj) <= 1e-12 && std::abs(aj) <= 1e-12) continue;
                    const double sgn = (std::abs(vj) > 1e-12) ? ((vj > 0.0) ? 1.0 : -1.0)
                                                              : ((aj > 0.0) ? 1.0 : -1.0);
                    if (std::isfinite(amax(j)) && amax(j) > 1e-9 &&
                        std::isfinite(jmax(j)) && jmax(j) > 1e-9) {
                        const auto br = compute_braking_distance_scurve(
                            std::abs(vj), sgn * aj, 0.0, amax(j), jmax(j));
                        d_brake(j) = sgn * br.distance;
                        t_brake = std::max(t_brake, br.duration);
                    } else if (std::isfinite(amax(j)) && amax(j) > 1e-9) {
                        const double tj = std::abs(vj) / amax(j);
                        d_brake(j) = 0.5 * tj * vj;
                        t_brake = std::max(t_brake, tj);
                    }
                }
            } else if (start_velocity != nullptr) {
                for (int j = 0; j < J; ++j) {
                    if (std::isfinite(amax(j)) && amax(j) > 1e-9) {
                        t_brake = std::max(t_brake, std::abs((*start_velocity)(j)) / amax(j));
                    }
                }
                d_brake = 0.5 * t_brake * (*start_velocity);
            }
            if (t_brake > 1e-4) {
                const Eigen::VectorXd q0 = positions.row(0).transpose();
                const Eigen::VectorXd q1 = positions.row(1).transpose();
                const double betas[4] = {0.25, 0.5, 0.0, 0.75};
                for (double beta : betas) {
                    Eigen::VectorXd q_mid = q0 + d_brake + beta * (q1 - q0);
                    for (int j = 0; j < J; ++j) {
                        if (!mask[static_cast<size_t>(j)]) q_mid(j) = q0(j);
                        q_mid(j) = std::clamp(q_mid(j), lo(j), hi(j));
                    }
                    if (!has_col || snap.is_config_valid(q_mid.data(), margins, true, eff_wm)) {
                        RowMatrixXd next_pos(T + 1, J);
                        next_pos.row(0) = positions.row(0);
                        next_pos.row(1) = q_mid.transpose();
                        next_pos.bottomRows(T - 1) = positions.bottomRows(T - 1);
                        for (int& idx : wp_indices) {
                            if (idx >= 1) idx += 1;
                        }
                        positions = std::move(next_pos);
                        goto continue_refine_loop;
                    }
                }
            }
        }

        // If continuous manifold verification still failed at zero knot velocity (nonlinear FK chord bow-out),
        // insert projected midpoint knots on offending segments in free-timing mode and re-retime!
        if (!manifold_bad_segs.empty() && !has_dt && refine < max_refine_rounds && T < 512) {
            std::vector<Eigen::VectorXd> next_rows;
            next_rows.reserve(static_cast<size_t>(T) + manifold_bad_segs.size());
            std::vector<int> old_to_new(static_cast<size_t>(T), 0);
            bool inserted = false;
            for (int k = 0; k < T - 1; ++k) {
                old_to_new[static_cast<size_t>(k)] = static_cast<int>(next_rows.size());
                next_rows.push_back(positions.row(k).transpose());
                if (manifold_bad_segs.count(k) > 0) {
                    const Eigen::VectorXd qa = positions.row(k).transpose();
                    const Eigen::VectorXd qb = positions.row(k + 1).transpose();
                    const Eigen::VectorXd q_seed = 0.5 * (qa + qb);
                    Eigen::VectorXd q_mid;
                    const double max_d = std::max(0.25, (qb - qa).norm());
                    if (manifold_detail::project_onto_manifold(
                            snap, *manifold_constraints, mask, q_seed, q_mid, max_d, 0.25, 25) &&
                        (!has_col || snap.is_config_valid(q_mid.data(), margins, true, eff_wm))) {
                        next_rows.push_back(std::move(q_mid));
                        inserted = true;
                    }
                }
            }
            old_to_new[static_cast<size_t>(T - 1)] = static_cast<int>(next_rows.size());
            next_rows.push_back(positions.row(T - 1).transpose());
            if (inserted) {
                RowMatrixXd next_pos(static_cast<Eigen::Index>(next_rows.size()), J);
                for (size_t i = 0; i < next_rows.size(); ++i) {
                    next_pos.row(static_cast<Eigen::Index>(i)) = next_rows[i].transpose();
                }
                for (int& idx : wp_indices) {
                    idx = old_to_new[static_cast<size_t>(idx)];
                }
                positions = std::move(next_pos);
                continue;
            }
        }
        break;
        continue_refine_loop:;
    }

    out.retime_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    out.reason = last_error.empty() ? "retimed Hermite validation failed" : last_error;
    return out;
}


namespace clearance_detail {

constexpr double kMarginTol = 1e-6;

using ClearanceRank = std::tuple<bool, bool, double, double>;

struct ClearanceEvalResult {
    bool violation = false;
    ClearanceRank rank{true, true, std::numeric_limits<double>::infinity(),
                       std::numeric_limits<double>::infinity()};
};

inline double sanitize_self_margin(double margin) noexcept {
    return (std::isfinite(margin) && margin > 0.0) ? margin : 0.0;
}

inline double sanitize_world_margin(double world_margin, double eff_self_m) noexcept {
    return (std::isfinite(world_margin) && world_margin >= 0.0) ? world_margin : eff_self_m;
}

inline ClearanceEvalResult evaluate_rank(double distance,
                                         double req_margin,
                                         bool mesh_intersection,
                                         double ranking_distance) noexcept {
    const double threshold = (req_margin > 0.0) ? std::max(0.0, req_margin - kMarginTol) : 0.0;
    const bool violation = mesh_intersection || (distance < threshold);
    const double headroom = ranking_distance - req_margin;
    return ClearanceEvalResult{
        violation,
        ClearanceRank{!mesh_intersection, !violation, headroom, ranking_distance},
    };
}

}  // namespace clearance_detail

ConfigurationClearanceNative evaluate_configuration_clearance(
    const WorldSnapshot& snap,
    const Eigen::VectorXd& q,
    double margin,
    double world_margin,
    bool verify_original) {
    ConfigurationClearanceNative out;
    const int J = snap.kin.num_joints();
    if (J <= 0 || q.size() != J || !q.allFinite()) {
        return out;
    }
    const int P = static_cast<int>(snap.pairs.size());
    const bool use_esdf = snap.has_esdf();
    if (P == 0 && !use_esdf) {
        return out;
    }

    const double eff_self_m = clearance_detail::sanitize_self_margin(margin);
    const double eff_world_m = clearance_detail::sanitize_world_margin(world_margin, eff_self_m);

    clearance_detail::ClearanceRank best_rank{true, true, std::numeric_limits<double>::infinity(),
                                              std::numeric_limits<double>::infinity()};
    auto consider = [&](int64_t pair_id, double distance, bool is_self, double req_margin,
                        bool mesh_intersection, double ranking_distance) -> bool {
        const auto eval = clearance_detail::evaluate_rank(distance, req_margin, mesh_intersection, ranking_distance);
        if (eval.rank >= best_rank) return false;
        best_rank = eval.rank;
        out.valid = true;
        out.mesh_intersection = mesh_intersection;
        out.is_self = is_self;
        out.margin_violation = eval.violation;
        out.min_distance = distance;
        out.required_margin = req_margin;
        out.shape_pair = snap.pair_display_name(pair_id);
        out.has_witness = false;
        out.witness_a.setZero();
        out.witness_b.setZero();
        return true;
    };

    const double unlimited = std::numeric_limits<double>::infinity();
    if (P > 0) {
        const int N_shapes = static_cast<int>(snap.shapes.size());
        std::vector<double> frames(static_cast<size_t>(N_shapes * 12));
        snap.compute_frames(q.data(), 1, frames.data());
        for (int64_t p = 0; p < P; ++p) {
            const auto& pair = snap.pairs[static_cast<size_t>(p)];
            const auto& a = *snap.shapes[static_cast<size_t>(pair.shape_a)].shape;
            const auto& b = *snap.shapes[static_cast<size_t>(pair.shape_b)].shape;
            const double* fa = frames.data() + pair.shape_a * 12;
            const double* fb = frames.data() + pair.shape_b * 12;
            double convex[10];
            eval_coal_distance(a, b, fa, fb, false, unlimited, convex);
            double original = unlimited;
            if (verify_original && (a.original != a.convex || b.original != b.convex)) {
                eval_coal_distance(a, b, fa, fb, true, unlimited, &original);
            }
            const double distance = std::min(original, convex[0]);
            const bool intersection = (original == -unlimited);
            const double rank_dist = intersection ? convex[0] : distance;
            const double req_margin = pair.is_self ? eff_self_m : eff_world_m;
            if (consider(p, distance, pair.is_self, req_margin, intersection, rank_dist) &&
                !intersection && distance == convex[0]) {
                out.witness_a = transform_from(fa).transform(Eigen::Map<const Vec3>(convex + 1));
                out.witness_b = transform_from(fb).transform(Eigen::Map<const Vec3>(convex + 4));
                out.has_witness = true;
            }
        }
    }
    if (use_esdf) {
        std::vector<Vec3> bpos(static_cast<size_t>(snap.kin.num_bodies()));
        std::vector<Mat3> brot(static_cast<size_t>(snap.kin.num_bodies()));
        snap.kin.fk_single(q.data(), bpos.data(), brot.data());
        for (size_t si = 0; si < snap.esdf_spheres.size(); ++si) {
            const auto& sphere = snap.esdf_spheres[si];
            const Vec3 center = brot[static_cast<size_t>(sphere.body_id)] * sphere.local_center +
                                bpos[static_cast<size_t>(sphere.body_id)];
            const double distance = snap.esdf->collision_distance(center) - sphere.radius;
            if (std::isfinite(distance)) {
                consider(-static_cast<int64_t>(si + 1), distance, /*is_self=*/false,
                         eff_world_m, /*mesh_intersection=*/false, distance);
            }
        }
    }
    return out;
}

TrajectorySampledClearanceNative evaluate_trajectory_sampled_clearance(
    const WorldSnapshot& snap,
    const TrajectoryNative& traj,
    double margin,
    double world_margin,
    int substeps_per_segment,
    bool verify_original,
    const std::atomic<bool>* cancel_flag) {
    TrajectorySampledClearanceNative out;
    const int T = traj.num_waypoints();
    const int J = traj.num_joints();
    if (T < 2 || J != snap.kin.num_joints()) {
        return out;
    }
    const int substeps = std::max(1, substeps_per_segment);
    std::vector<double> samples;
    traj.sample_segments(substeps, samples);
    const int64_t S = static_cast<int64_t>((T - 1) * substeps + 1);
    out.samples_checked = static_cast<int>(S);

    const int P = static_cast<int>(snap.pairs.size());
    const bool use_esdf = snap.has_esdf();
    if (P == 0 && !use_esdf) {
        return out;
    }
    const double eff_self_m = clearance_detail::sanitize_self_margin(margin);
    const double eff_world_m = clearance_detail::sanitize_world_margin(world_margin, eff_self_m);

    const int N_shapes = static_cast<int>(snap.shapes.size());
    std::vector<double> frames(static_cast<size_t>(S * N_shapes * 12));
    snap.compute_frames(samples.data(), S, frames.data());

    auto sample_time_at = [&](int64_t s) -> double {
        if (traj.times.size() != T) return 0.0;
        if (s >= S - 1) return traj.times(T - 1);
        const int seg = static_cast<int>(s / substeps);
        const int sub_k = static_cast<int>(s % substeps);
        const double u = static_cast<double>(sub_k) / static_cast<double>(substeps);
        return traj.times(seg) + u * (traj.times(seg + 1) - traj.times(seg));
    };

    const clearance_detail::ClearanceRank kWorstInit{true, true, std::numeric_limits<double>::infinity(),
                                                     std::numeric_limits<double>::infinity()};

    out.sample_times.resize(static_cast<size_t>(S));
    out.sample_min_distances.assign(static_cast<size_t>(S), std::numeric_limits<double>::infinity());
    out.sample_required_margins.assign(static_cast<size_t>(S), 0.0);
    out.sample_is_self.assign(static_cast<size_t>(S), 0);
    out.sample_mesh_intersection.assign(static_cast<size_t>(S), 0);
    out.sample_margin_violation.assign(static_cast<size_t>(S), 0);
    std::vector<clearance_detail::ClearanceRank> sample_best_rank(static_cast<size_t>(S), kWorstInit);
    for (int64_t s = 0; s < S; ++s) {
        out.sample_times[static_cast<size_t>(s)] = sample_time_at(s);
    }

    // Rank confirmed mesh intersections first, then margin violations, then smallest margin headroom.
    clearance_detail::ClearanceRank best_rank = kWorstInit;
    auto consider = [&](int64_t sample_idx, int64_t pair_id, double distance, bool is_self, double req_margin,
                        bool mesh_intersection, double ranking_distance) -> bool {
        const auto eval = clearance_detail::evaluate_rank(distance, req_margin, mesh_intersection, ranking_distance);
        const size_t su = static_cast<size_t>(sample_idx);
        if (eval.rank < sample_best_rank[su]) {
            sample_best_rank[su] = eval.rank;
            out.sample_min_distances[su] = mesh_intersection ? ranking_distance : distance;
            out.sample_required_margins[su] = req_margin;
            out.sample_is_self[su] = is_self ? 1 : 0;
            out.sample_mesh_intersection[su] = mesh_intersection ? 1 : 0;
            out.sample_margin_violation[su] = eval.violation ? 1 : 0;
        }
        if (eval.rank >= best_rank) return false;
        best_rank = eval.rank;
        out.valid = true;
        out.mesh_intersection = mesh_intersection;
        out.is_self = is_self;
        out.margin_violation = eval.violation;
        out.min_distance = distance;
        out.required_margin = req_margin;
        out.worst_time = out.sample_times[su];
        out.shape_pair = snap.pair_display_name(pair_id);
        out.has_witness = false;
        out.witness_a.setZero();
        out.witness_b.setZero();
        return true;
    };

    const double unlimited = std::numeric_limits<double>::infinity();
    if (P > 0) {
        for (int64_t s = 0; s < S; ++s) {
            if (cancel_flag != nullptr && cancel_flag->load(std::memory_order_relaxed)) {
                return TrajectorySampledClearanceNative{};
            }
            const double* sf = frames.data() + s * N_shapes * 12;
            for (int64_t p = 0; p < P; ++p) {
                if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) return {};
                const auto& pair = snap.pairs[static_cast<size_t>(p)];
                const auto& a = *snap.shapes[static_cast<size_t>(pair.shape_a)].shape;
                const auto& b = *snap.shapes[static_cast<size_t>(pair.shape_b)].shape;
                const double* fa = sf + pair.shape_a * 12;
                const double* fb = sf + pair.shape_b * 12;
                double convex[10];
                eval_coal_distance(a, b, fa, fb, false, unlimited, convex);
                double original = unlimited;
                if (verify_original && (a.original != a.convex || b.original != b.convex)) {
                    eval_coal_distance(a, b, fa, fb, true, unlimited, &original);
                }
                const double distance = std::min(original, convex[0]);
                const bool intersection = (original == -unlimited);
                const double rank_dist = intersection ? convex[0] : distance;
                const double req_margin = pair.is_self ? eff_self_m : eff_world_m;
                if (consider(s, p, distance, pair.is_self, req_margin, intersection, rank_dist) &&
                    !intersection && distance == convex[0]) {
                    out.witness_a = transform_from(fa).transform(Eigen::Map<const Vec3>(convex + 1));
                    out.witness_b = transform_from(fb).transform(Eigen::Map<const Vec3>(convex + 4));
                    out.has_witness = true;
                }
            }
        }
    }
    if (use_esdf) {
        std::vector<Vec3> bpos(static_cast<size_t>(snap.kin.num_bodies()));
        std::vector<Mat3> brot(static_cast<size_t>(snap.kin.num_bodies()));
        for (int64_t s = 0; s < S; ++s) {
            if (cancel_flag != nullptr && cancel_flag->load(std::memory_order_relaxed)) {
                return TrajectorySampledClearanceNative{};
            }
            snap.kin.fk_single(samples.data() + s * J, bpos.data(), brot.data());
            for (size_t si = 0; si < snap.esdf_spheres.size(); ++si) {
                const auto& sphere = snap.esdf_spheres[si];
                const Vec3 center = brot[static_cast<size_t>(sphere.body_id)] * sphere.local_center +
                                    bpos[static_cast<size_t>(sphere.body_id)];
                const double distance = snap.esdf->collision_distance(center) - sphere.radius;
                if (std::isfinite(distance)) {
                    consider(s, -static_cast<int64_t>(si + 1), distance, /*is_self=*/false,
                             eff_world_m, /*mesh_intersection=*/false, distance);
                }
            }
        }
    }
    if (!out.valid) {
        out.sample_times.clear();
        out.sample_min_distances.clear();
        out.sample_required_margins.clear();
        out.sample_is_self.clear();
        out.sample_mesh_intersection.clear();
        out.sample_margin_violation.clear();
    }
    return out;
}

MotionPlannerNative::MotionPlannerNative(std::shared_ptr<PlanningWorld> world) : world_(std::move(world)) {
    if (!world_) throw std::invalid_argument("MotionPlannerNative requires a non-null PlanningWorld");
}

IKResultNative MotionPlannerNative::solve_ik(const std::vector<PoseConstraintSpec>& targets,
                        const Eigen::VectorXd* seed,
                        const std::vector<uint8_t>* active_mask,
                        double margin,
                        std::optional<double> world_margin,
                        int iterations,
                        int num_seeds,
                        bool verify_original,
                        uint64_t rng_seed) const {
    auto snap = world_->snapshot();
    return solve_ik_on_snapshot(*snap, targets, seed, active_mask, margin,
                                world_margin.value_or(margin), iterations, num_seeds, verify_original, rng_seed);
}

PlanResultNative MotionPlannerNative::plan(const MotionPlanRequestNative& req,
                      const std::atomic<bool>* cancel_flag) const {
    auto snap = world_->snapshot();
    return plan_on_snapshot(*snap, req, nullptr, cancel_flag);
}

PlanResultNative MotionPlannerNative::plan_with_snapshot(const WorldSnapshot& snap,
                                    const MotionPlanRequestNative& req,
                                    const std::chrono::steady_clock::time_point* deadline,
                                    const std::atomic<bool>* cancel_flag) const {
    return plan_on_snapshot(snap, req, deadline, cancel_flag);
}

PlanResultNative MotionPlannerNative::replan(const ReplanRequestNative& req,
                        const std::atomic<bool>* cancel_flag) const {
    auto snap = world_->snapshot();
    return replan_on_snapshot(*snap, req, cancel_flag);
}

PlanResultNative MotionPlannerNative::replan_with_snapshot(const WorldSnapshot& snap,
                                      const ReplanRequestNative& req,
                                      const std::atomic<bool>* cancel_flag) const {
    return replan_on_snapshot(snap, req, cancel_flag);
}

PlanResultNative MotionPlannerNative::plan_braking_trajectory(const BrakingRequestNative& req,
                                                              const std::atomic<bool>* cancel_flag) const {
    auto snap = world_->snapshot();
    return plan_braking_on_snapshot(*snap, req, cancel_flag);
}

PlanResultNative MotionPlannerNative::plan_braking_trajectory_with_snapshot(
    const WorldSnapshot& snap,
    const BrakingRequestNative& req,
    const std::atomic<bool>* cancel_flag) const {
    return plan_braking_on_snapshot(snap, req, cancel_flag);
}

CartesianPlanResultNative MotionPlannerNative::plan_cartesian_path(const CartesianPlanRequestNative& req) const {
    auto snap = world_->snapshot();
    return plan_cartesian_path_on_snapshot(*snap, req);
}

std::vector<PlanResultNative> MotionPlannerNative::plan_batch(const std::vector<MotionPlanRequestNative>& requests,
                                         int chunk_size) const {
    auto snap = world_->snapshot();
    return plan_batch_with_snapshot(*snap, requests, chunk_size);
}

std::vector<PlanResultNative> MotionPlannerNative::plan_batch_with_snapshot(const WorldSnapshot& snap,
                                                       const std::vector<MotionPlanRequestNative>& requests,
                                                       int chunk_size) const {
    if (requests.empty()) throw std::invalid_argument("provide at least one MotionPlanRequest");
    if (chunk_size < 1) throw std::invalid_argument("chunk_size must be >= 1");
    const int B = static_cast<int>(requests.size());
    std::vector<PlanResultNative> results(static_cast<size_t>(B));

    for (int offset = 0; offset < B; offset += chunk_size) {
        const int end = std::min(offset + chunk_size, B);
        const int count = end - offset;
        // Solve all items in this chunk concurrently with dynamic work-stealing across TBB/threads.
        std::atomic<int> next_idx{0};
        const int workers = std::min<int>(count, static_cast<int>(ThreadPool::instance().max_threads()));
        ThreadPool::instance().parallel_for(workers, 1, [&](int64_t, int64_t) {
            while (true) {
                const int loc = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (loc >= count) break;
                results[static_cast<size_t>(offset + loc)] = plan_on_snapshot(snap, requests[static_cast<size_t>(offset + loc)]);
            }
        });
    }
    return results;
}

std::vector<CandidateBatchResultNative> MotionPlannerNative::finalize_candidates_batch(
    const WorldSnapshot& snap,
    const std::vector<CandidateBatchItemNative>& items,
    bool cpu_fallback_on_fail) const {
    const int B = static_cast<int>(items.size());
    std::vector<CandidateBatchResultNative> out(static_cast<size_t>(B));
    if (B == 0) return out;

    std::atomic<int> next_idx{0};
    const int workers = std::min<int>(B, static_cast<int>(ThreadPool::instance().max_threads()));
    ThreadPool::instance().parallel_for(workers, 1, [&](int64_t, int64_t) {
        while (true) {
            const int idx = next_idx.fetch_add(1, std::memory_order_relaxed);
            if (idx >= B) break;
            out[static_cast<size_t>(idx)] =
                verify_and_finalize_item(snap, items[static_cast<size_t>(idx)], cpu_fallback_on_fail);
        }
    });
    return out;
}

std::vector<uint8_t> MotionPlannerNative::resolve_mask(const WorldSnapshot& snap, const std::vector<uint8_t>* mask_in) {
    const int J = snap.kin.num_joints();
    if (mask_in != nullptr && static_cast<int>(mask_in->size()) == J) return *mask_in;
    return std::vector<uint8_t>(static_cast<size_t>(J), 1);
}

IKResultNative MotionPlannerNative::solve_ik_on_snapshot(const WorldSnapshot& snap,
                                           const std::vector<PoseConstraintSpec>& targets,
                                           const Eigen::VectorXd* seed,
                                           const std::vector<uint8_t>* active_mask,
                                           double margin, double world_margin,
                                           int iterations, int num_seeds,
                                           bool verify_original, uint64_t rng_seed,
                                           const std::atomic<bool>* cancel_flag) {
    if (cancel_flag != nullptr && cancel_flag->load(std::memory_order_relaxed)) {
        return IKResultNative{{}, false, "planning cancelled"};
    }
    if (targets.empty()) return IKResultNative{{}, false, "provide at least one pose constraint"};
    const int J = snap.kin.num_joints();
    const auto mask = resolve_mask(snap, active_mask);
    const Eigen::VectorXd base_seed = (seed != nullptr && seed->size() == J) ? *seed : snap.kin.initial_q();
    std::vector<IKProblem> problems;
    problems.reserve(static_cast<size_t>(std::max(1, num_seeds)));
    problems.push_back({targets, base_seed});
    if (num_seeds > 1) {
        std::mt19937_64 rng(rng_seed);
        const auto& lo = snap.kin.lower();
        const auto& hi = snap.kin.upper();
        for (int k = 1; k < num_seeds; ++k) {
            Eigen::VectorXd s = base_seed;
            for (int j = 0; j < J; ++j) {
                if (!mask[static_cast<size_t>(j)]) continue;
                const double lj = std::isfinite(lo(j)) ? lo(j) : (base_seed(j) - M_PI);
                const double hj = std::isfinite(hi(j)) ? hi(j) : (base_seed(j) + M_PI);
                std::uniform_real_distribution<double> dist(lj, hj);
                s(j) = dist(rng);
            }
            problems.push_back({targets, std::move(s)});
        }
    }
    auto batch = snap.solve_ik_batch(problems, mask, margin, world_margin, iterations, verify_original, cancel_flag);
    if (cancel_flag != nullptr && cancel_flag->load(std::memory_order_relaxed)) {
        return IKResultNative{{}, false, "planning cancelled"};
    }
    int best = -1;
    double best_d2 = std::numeric_limits<double>::infinity();
    for (int i = 0; i < static_cast<int>(batch.size()); ++i) {
        if (!batch[static_cast<size_t>(i)].success) continue;
        const double d2 = (batch[static_cast<size_t>(i)].q - base_seed).squaredNorm();
        if (d2 < best_d2) { best_d2 = d2; best = i; }
    }
    if (best < 0) return IKResultNative{{}, false, batch.empty() ? "IK failed" : batch[0].reason};
    return batch[static_cast<size_t>(best)];
}

std::string MotionPlannerNative::validate_start_boundary(const WorldSnapshot& snap,
                                           const SolverConfigNative& cfg,
                                           const std::vector<uint8_t>& mask,
                                           const Eigen::VectorXd* start_velocity,
                                           const Eigen::VectorXd* start_acceleration) {
    const int J = snap.kin.num_joints();
    if (start_acceleration != nullptr && cfg.spline_order != 5) {
        throw std::invalid_argument("start_acceleration (ddq_now) is only supported for spline_order == 5 (quintic)");
    }
    const Eigen::VectorXd vmax = snap.kin.velocity_limit() * cfg.velocity_scale;
    const Eigen::VectorXd amax = snap.kin.acceleration_limit() * cfg.acceleration_scale;
    if (start_velocity != nullptr) {
        if (static_cast<int>(start_velocity->size()) != J) {
            throw std::invalid_argument("start_velocity size must match num_joints");
        }
        for (int j = 0; j < J; ++j) {
            const double vj = (*start_velocity)(j);
            if (!std::isfinite(vj)) {
                return "start_velocity contains non-finite value on joint " + std::to_string(j);
            }
            if (!mask[static_cast<size_t>(j)] && std::abs(vj) > 1e-9) {
                return "boundary conflict: non-zero start_velocity on locked joint " + std::to_string(j);
            }
            if (std::isfinite(vmax(j)) && std::abs(vj) > vmax(j) * (1.0 + 1e-6)) {
                return "start_velocity exceeds joint velocity limit on joint " + std::to_string(j);
            }
        }
    }
    if (start_acceleration != nullptr) {
        if (static_cast<int>(start_acceleration->size()) != J) {
            throw std::invalid_argument("start_acceleration size must match num_joints");
        }
        for (int j = 0; j < J; ++j) {
            const double aj = (*start_acceleration)(j);
            if (!std::isfinite(aj)) {
                return "start_acceleration contains non-finite value on joint " + std::to_string(j);
            }
            if (!mask[static_cast<size_t>(j)] && std::abs(aj) > 1e-9) {
                return "boundary conflict: non-zero start_acceleration on locked joint " + std::to_string(j);
            }
            if (std::isfinite(amax(j)) && std::abs(aj) > amax(j) * (1.0 + 1e-6)) {
                return "start_acceleration exceeds joint acceleration limit on joint " + std::to_string(j);
            }
            if (start_velocity != nullptr && std::isfinite(vmax(j))) {
                const double vj = (*start_velocity)(j);
                if (std::abs(vj) >= vmax(j) * (1.0 - 1e-9) && vj * aj > 1e-9) {
                    return "infeasible start boundary: start_acceleration exceeds velocity limit at t=0 on joint " +
                           std::to_string(j);
                }
            }
        }
    }
    return {};
}

std::string MotionPlannerNative::validate_endpoints(const WorldSnapshot& snap,
                                      const Eigen::VectorXd& start_q,
                                      const Eigen::VectorXd& goal_q,
                                      const SolverConfigNative& cfg, int fixed_start, int fixed_end,
                                      const std::vector<PoseConstraintSpec>& manifold_constraints) {
    const int J = snap.kin.num_joints();
    const auto& lo = snap.kin.lower();
    const auto& hi = snap.kin.upper();
    for (int j = 0; j < J; ++j) {
        if (!std::isfinite(start_q(j)) || start_q(j) < lo(j) || start_q(j) > hi(j) ||
            !std::isfinite(goal_q(j)) || goal_q(j) < lo(j) || goal_q(j) > hi(j)) {
            return "start or goal violates joint limits";
        }
    }
    if (!manifold_constraints.empty()) {
        if (!manifold_detail::is_on_manifold(snap, start_q.data(), manifold_constraints, 1.0)) {
            return "start configuration violates manifold constraint";
        }
        if (!manifold_detail::is_on_manifold(snap, goal_q.data(), manifold_constraints, 1.0)) {
            return "goal configuration violates manifold constraint";
        }
    }
    if (cfg.has_dt) {
        const int moving = std::max(1, cfg.waypoints - fixed_start - fixed_end + 1);
        const Eigen::VectorXd vmax = snap.kin.velocity_limit() * cfg.velocity_scale;
        for (int j = 0; j < J; ++j) {
            if (std::isfinite(vmax(j)) &&
                std::abs(goal_q(j) - start_q(j)) / (static_cast<double>(moving) * cfg.dt) > vmax(j) * (1.0 + 1e-6)) {
                return "joint velocity limits require a longer duration";
            }
        }
    }
    if (snap.has_collision_checks()) {
        const double eff_wm = cfg.effective_world_margin();
        const Eigen::VectorXd margins = snap.pair_margins(cfg.margin, eff_wm);
        std::vector<double> ends(static_cast<size_t>(2 * J));
        std::copy(start_q.data(), start_q.data() + J, ends.data());
        std::copy(goal_q.data(), goal_q.data() + J, ends.data() + J);
        std::vector<double> frames(static_cast<size_t>(2 * snap.shapes.size() * 12));
        snap.compute_frames(ends.data(), 2, frames.data());
        if (!snap.pairs.empty()) {
            std::vector<int64_t> rows, pids;
            const int n_passes = snap.has_mesh ? 2 : 1;
            for (int pass = 0; pass < n_passes; ++pass) {
                const bool verify = (pass == 1);
                snap.screen_aabbs(frames.data(), 2, margins.data(), verify, 1, rows, pids);
                if (!rows.empty()) {
                    auto hit = snap.first_violation_indexed(frames.data(), 2, rows.data(), pids.data(),
                                                            static_cast<int64_t>(rows.size()), margins.data(), verify);
                    if (hit.has_value()) {
                        const int seg = (hit->first == 0) ? 0 : (cfg.waypoints - 2);
                        return "endpoint collision on segment " + std::to_string(seg) + ", pair " + snap.pair_display_name(hit->second);
                    }
                }
            }
        }
        if (snap.has_esdf()) {
            auto ehit = snap.first_esdf_violation_samples(ends.data(), frames.data(), 2, eff_wm);
            if (ehit.has_value()) {
                const int seg = (ehit->first == 0) ? 0 : (cfg.waypoints - 2);
                return "endpoint ESDF collision on segment " + std::to_string(seg) + ", pair " + snap.pair_display_name(ehit->second);
            }
        }
    }
    return {};
}

std::vector<SQPJobSpecNative> MotionPlannerNative::build_seed_jobs(
    const WorldSnapshot& snap,
    const Eigen::VectorXd& start_q,
    const std::vector<std::pair<int, Eigen::VectorXd>>& goal_candidates,
    const MotionPlanRequestNative& req,
    const std::vector<uint8_t>& mask,
    int fixed_start,
    int fixed_end,
    bool force_rrt,
    double& out_seed_ms,
    std::vector<std::pair<int, RowMatrixXd>>* out_dense_rrt,
    const std::chrono::steady_clock::time_point* deadline,
    const std::atomic<bool>* cancel_flag) {
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    auto is_cancelled = [&]() -> bool {
        return cancel_flag != nullptr && cancel_flag->load(std::memory_order_relaxed);
    };
    if (is_cancelled()) {
        out_seed_ms = 0.0;
        return {};
    }
    const auto& cfg = req.config;
    const int J = snap.kin.num_joints();
    const double dt_smooth = cfg.has_dt ? cfg.dt : 0.25;
    bool has_interior_anchors = false;
    for (const auto& [idx, _] : req.joint_targets) {
        if (idx >= fixed_start && idx < cfg.waypoints - fixed_end) { has_interior_anchors = true; break; }
    }

    auto make_spec = [&](RowMatrixXd init_q, const std::string& strategy, int goal_idx) {
        SQPJobSpecNative sp;
        sp.initial = std::move(init_q);
        sp.fixed = fixed_end;
        sp.fixed_start = fixed_start;
        sp.fixed_end = fixed_end;
        sp.has_dt_vel = cfg.has_dt;
        sp.dt_vel = cfg.dt;
        sp.dt_smooth = dt_smooth;
        sp.dt_start_smooth = req.dt_start_smooth;
        sp.has_start_velocity = req.has_start_velocity;
        if (req.has_start_velocity) sp.start_velocity = req.start_velocity;
        sp.active_mask = mask;
        sp.pose_constraints = req.pose_constraints;
        if (!req.manifold_constraints.empty()) {
            for (int t = fixed_start; t < cfg.waypoints - fixed_end; ++t) {
                bool found = false;
                for (auto& [wt, vec] : sp.pose_constraints) {
                    if (wt == t) {
                        vec.insert(vec.end(), req.manifold_constraints.begin(), req.manifold_constraints.end());
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    sp.pose_constraints.emplace_back(t, req.manifold_constraints);
                }
            }
        }
        sp.joint_targets = req.joint_targets;
        sp.margin = cfg.margin;
        sp.world_margin = cfg.effective_world_margin();
        sp.collision_substeps = cfg.collision_substeps;
        sp.max_segment_length = cfg.max_segment_length;
        sp.iterations = cfg.iterations;
        sp.first_feasible = cfg.first_feasible;
        sp.strict_ccd = cfg.strict_ccd;
        sp.velocity_scale = cfg.velocity_scale;
        sp.acceleration_scale = cfg.acceleration_scale;
        if (deadline != nullptr) {
            sp.has_deadline = true;
            sp.deadline = *deadline;
        }
        sp.seed_strategy = strategy;
        sp.goal_index = goal_idx;
        return sp;
    };

    std::vector<SQPJobSpecNative> specs;
    if (req.has_seed && !force_rrt) {
        RowMatrixXd q0 = req.seed;
        const auto& lo = snap.kin.lower();
        const auto& hi = snap.kin.upper();
        for (int t = 0; t < fixed_start; ++t) q0.row(t) = start_q.transpose();
        for (int t = cfg.waypoints - fixed_end; t < cfg.waypoints; ++t) q0.row(t) = goal_candidates[0].second.transpose();
        for (int t = fixed_start; t < cfg.waypoints - fixed_end; ++t) {
            for (int j = 0; j < J; ++j) q0(t, j) = std::clamp(q0(t, j), lo(j), hi(j));
        }
        for (int j = 0; j < J; ++j) {
            if (!mask[static_cast<size_t>(j)]) q0.col(j).setConstant(start_q(j));
        }
        const std::string label = req.seed_strategy_label.empty() ? "user_seed" : req.seed_strategy_label;
        specs.push_back(make_spec(std::move(q0), label, goal_candidates[0].first));
        out_seed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        return specs;
    }

    if (!force_rrt) {
        const int n_lin = std::min(static_cast<int>(goal_candidates.size()), std::max(1, cfg.num_seeds));
        for (int i = 0; i < n_lin; ++i) {
            auto q0 = planner_detail::linear_seed(start_q, goal_candidates[static_cast<size_t>(i)].second,
                                                  cfg.waypoints, fixed_start, fixed_end, req.joint_targets);
            specs.push_back(make_spec(std::move(q0), "straight", goal_candidates[static_cast<size_t>(i)].first));
        }
    }

    const bool need_rrt = force_rrt || (cfg.use_global_seeding && cfg.num_seeds > 1);
    if (need_rrt && !has_interior_anchors && !is_cancelled()) {
        double rrt_budget_s = cfg.rrt_timeout_s;
        if (deadline != nullptr) {
            const double rem_s = std::chrono::duration<double>(*deadline - Clock::now()).count();
            if (rem_s <= 0.0) {
                out_seed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                return specs;
            }
            // Reserve ~35% of remaining budget for SQP polishing & Hermite verification.
            rrt_budget_s = std::min(rrt_budget_s, std::max(0.001, rem_s * 0.65));
        }
        const int n_rrt = force_rrt ? std::max(1, cfg.num_seeds) : std::max(1, cfg.num_seeds - static_cast<int>(specs.size()));
        const int start_pad = fixed_start - 1;
        const int end_pad = fixed_end - 1;
        const int inner_wp = cfg.waypoints - start_pad - end_pad;
        std::vector<RRTResultNative> rrt_out(static_cast<size_t>(n_rrt));
        const bool has_manifold = !req.manifold_constraints.empty();
        ThreadPool::instance().parallel_for(n_rrt, 1, [&](int64_t b, int64_t e) {
            for (int64_t i = b; i < e; ++i) {
                if (is_cancelled()) break;
                const auto& [gid, gq] = goal_candidates[static_cast<size_t>(i) % goal_candidates.size()];
                const uint64_t sd = 1001ULL + static_cast<uint64_t>(i) * 7919ULL;
                rrt_out[static_cast<size_t>(i)] = has_manifold
                    ? plan_constrained_birrt(
                          snap, start_q, gq, req.manifold_constraints, mask,
                          cfg.margin, cfg.effective_world_margin(),
                          cfg.rrt_step_size, cfg.rrt_max_iterations, rrt_budget_s,
                          sd, snap.has_mesh, cfg.rrt_shortcut_iters, inner_wp, cancel_flag)
                    : snap.plan_birrt(
                          start_q, gq, mask, cfg.margin, cfg.effective_world_margin(),
                          cfg.rrt_step_size, cfg.rrt_max_iterations, rrt_budget_s,
                          sd, snap.has_mesh, cfg.rrt_shortcut_iters, inner_wp, cancel_flag);
            }
        });
        if (is_cancelled()) {
            out_seed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            return {};
        }
        for (int i = 0; i < n_rrt; ++i) {
            const bool have_dense = !rrt_out[static_cast<size_t>(i)].dense_waypoints.empty();
            if (!rrt_out[static_cast<size_t>(i)].success && !have_dense) continue;
            const auto& [gid, gq] = goal_candidates[static_cast<size_t>(i) % goal_candidates.size()];
            if (out_dense_rrt != nullptr && rrt_out[static_cast<size_t>(i)].dense_waypoints.size() >= 2) {
                const auto& dw = rrt_out[static_cast<size_t>(i)].dense_waypoints;
                RowMatrixXd dense_mat(static_cast<Eigen::Index>(dw.size()), J);
                for (size_t k = 0; k < dw.size(); ++k) {
                    dense_mat.row(static_cast<Eigen::Index>(k)) = dw[k].transpose();
                }
                out_dense_rrt->emplace_back(gid, std::move(dense_mat));
            }
            if (static_cast<int>(rrt_out[static_cast<size_t>(i)].waypoints.size()) != inner_wp) continue;
            RowMatrixXd path(cfg.waypoints, J);
            for (int t = 0; t < start_pad; ++t) path.row(t) = start_q.transpose();
            for (int t = 0; t < inner_wp; ++t) {
                path.row(start_pad + t) = rrt_out[static_cast<size_t>(i)].waypoints[static_cast<size_t>(t)].transpose();
            }
            for (int t = cfg.waypoints - end_pad; t < cfg.waypoints; ++t) path.row(t) = gq.transpose();
            specs.push_back(make_spec(std::move(path), has_manifold ? "constrained_birrt" : "birrt", gid));
        }
    }

    if (!force_rrt && static_cast<int>(specs.size()) < cfg.num_seeds && !has_interior_anchors) {
        std::mt19937_64 rng(42);
        std::normal_distribution<double> norm(0.0, 0.35);
        const auto& lo = snap.kin.lower();
        const auto& hi = snap.kin.upper();
        const int mid_idx = cfg.waypoints / 2;
        while (static_cast<int>(specs.size()) < cfg.num_seeds) {
            const auto& [gid, gq] = goal_candidates[specs.size() % goal_candidates.size()];
            Eigen::VectorXd mid = 0.5 * (start_q + gq);
            for (int j = 0; j < J; ++j) {
                if (!mask[static_cast<size_t>(j)]) continue;
                const double lj = std::isfinite(lo(j)) ? lo(j) : (start_q(j) - 1.5);
                const double hj = std::isfinite(hi(j)) ? hi(j) : (start_q(j) + 1.5);
                mid(j) = std::clamp(mid(j) + norm(rng), lj, hj);
            }
            std::vector<std::pair<int, Eigen::VectorXd>> mid_anchor{{mid_idx, mid}};
            auto q0 = planner_detail::linear_seed(start_q, gq, cfg.waypoints, fixed_start, fixed_end, mid_anchor);
            specs.push_back(make_spec(std::move(q0), "perturbed", gid));
        }
    }

    out_seed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    return specs;
}

PlanResultNative MotionPlannerNative::plan_on_snapshot(
    const WorldSnapshot& snap,
    const MotionPlanRequestNative& req,
    const std::chrono::steady_clock::time_point* deadline,
    const std::atomic<bool>* cancel_flag) {
    using Clock = std::chrono::steady_clock;
    const auto t_start = Clock::now();
    PlanResultNative res;
    res.world_version = snap.version;
    auto is_cancelled = [&]() -> bool {
        return cancel_flag != nullptr && cancel_flag->load(std::memory_order_relaxed);
    };
    auto finish_cancelled = [&](double ik_ms_v = 0.0, double seed_ms_v = 0.0) -> PlanResultNative {
        res.success = false;
        res.trajectory = {};
        res.waypoint_indices.clear();
        res.diagnostics.cancelled = true;
        res.diagnostics.timed_out = false;
        res.diagnostics.ik_ms = ik_ms_v;
        res.diagnostics.seed_ms = seed_ms_v;
        res.diagnostics.total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
        res.reason = "planning cancelled";
        return res;
    };
    if (is_cancelled()) {
        return finish_cancelled();
    }
    const auto& cfg = req.config;
    if (cfg.spline_order != 3 && cfg.spline_order != 5) {
        throw std::invalid_argument("spline_order must be 3 (cubic) or 5 (quintic)");
    }
    if (!std::isfinite(cfg.velocity_scale) || cfg.velocity_scale <= 0.0) {
        throw std::invalid_argument("velocity_scale must be finite and positive");
    }
    if (!std::isfinite(cfg.acceleration_scale) || cfg.acceleration_scale <= 0.0) {
        throw std::invalid_argument("acceleration_scale must be finite and positive");
    }
    if (!std::isfinite(cfg.jerk_scale) || cfg.jerk_scale <= 0.0) {
        throw std::invalid_argument("jerk_scale must be finite and positive");
    }
    const bool has_start_bc = req.has_start_velocity || req.has_start_acceleration;
    validate_toppra_config(cfg, has_start_bc);
    const int fixed_start = has_start_bc ? 1 : (cfg.stop_at_endpoints ? 2 : 1);
    const int fixed_end = cfg.stop_at_endpoints ? 2 : 1;
    if (cfg.waypoints < fixed_start + fixed_end) {
        throw std::invalid_argument("waypoints must be >= fixed_start + fixed_end");
    }

    const int J = snap.kin.num_joints();
    const auto mask = resolve_mask(snap, req.active_mask.empty() ? nullptr : &req.active_mask);
    const double wm = cfg.effective_world_margin();
    const Eigen::VectorXd* v0_ptr = req.has_start_velocity ? &req.start_velocity : nullptr;
    const Eigen::VectorXd* a0_ptr = req.has_start_acceleration ? &req.start_acceleration : nullptr;

    {
        const std::string bc_err = validate_start_boundary(snap, cfg, mask, v0_ptr, a0_ptr);
        if (!bc_err.empty()) {
            res.reason = bc_err;
            res.diagnostics.total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
            return res;
        }
    }

    if (!req.manifold_constraints.empty()) {
        manifold_detail::validate_manifold_specs(snap, req.manifold_constraints);
    }

    auto deadline_exceeded = [&]() -> bool {
        return deadline != nullptr && Clock::now() >= *deadline;
    };

    // 1. Resolve start & goal endpoints (with C++ IK / parallel GoalSet IK, including manifold constraints).
    const auto t_ik0 = Clock::now();
    if (is_cancelled()) {
        return finish_cancelled();
    }
    Eigen::VectorXd start_q;
    if (req.start_is_pose) {
        auto start_targets = req.start_poses;
        start_targets.insert(start_targets.end(), req.manifold_constraints.begin(), req.manifold_constraints.end());
        auto s_ik = solve_ik_on_snapshot(snap, start_targets, req.has_start_seed ? &req.start_seed : nullptr,
                                         &mask, cfg.margin, wm, 40, std::max(1, cfg.num_seeds), true, 0, cancel_flag);
        if (is_cancelled()) {
            return finish_cancelled(std::chrono::duration<double, std::milli>(Clock::now() - t_ik0).count());
        }
        if (!s_ik.success) {
            res.reason = "start IK failed: " + s_ik.reason;
            res.diagnostics.ik_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_ik0).count();
            res.diagnostics.total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
            return res;
        }
        start_q = std::move(s_ik.q);
    } else {
        start_q = req.start_q;
    }

    std::vector<std::pair<int, Eigen::VectorXd>> goal_candidates;
    if (req.goal_is_pose) {
        const Eigen::VectorXd& g_seed = req.has_goal_seed ? req.goal_seed : start_q;
        if (req.goal_pose_sets.size() == 1) {
            auto goal_targets = req.goal_pose_sets[0];
            goal_targets.insert(goal_targets.end(), req.manifold_constraints.begin(), req.manifold_constraints.end());
            auto g_ik = solve_ik_on_snapshot(snap, goal_targets, &g_seed, &mask,
                                             cfg.margin, wm, 40, std::max(1, cfg.num_seeds), true, 0, cancel_flag);
            if (is_cancelled()) {
                return finish_cancelled(std::chrono::duration<double, std::milli>(Clock::now() - t_ik0).count());
            }
            if (!g_ik.success) {
                res.reason = "goal IK failed: " + g_ik.reason;
                res.diagnostics.ik_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_ik0).count();
                res.diagnostics.total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
                return res;
            }
            goal_candidates.emplace_back(0, std::move(g_ik.q));
        } else {
            std::vector<IKProblem> probs;
            probs.reserve(req.goal_pose_sets.size());
            for (const auto& ts : req.goal_pose_sets) {
                auto merged = ts;
                merged.insert(merged.end(), req.manifold_constraints.begin(), req.manifold_constraints.end());
                probs.push_back({std::move(merged), g_seed});
            }
            auto ik_batch = snap.solve_ik_batch(probs, mask, cfg.margin, wm, 40, true, cancel_flag);
            if (is_cancelled()) {
                return finish_cancelled(std::chrono::duration<double, std::milli>(Clock::now() - t_ik0).count());
            }
            for (int i = 0; i < static_cast<int>(ik_batch.size()); ++i) {
                if (ik_batch[static_cast<size_t>(i)].success) {
                    goal_candidates.emplace_back(i, std::move(ik_batch[static_cast<size_t>(i)].q));
                }
            }
            if (goal_candidates.empty()) {
                res.reason = "all " + std::to_string(req.goal_pose_sets.size()) + " GoalSet candidates failed IK";
                res.diagnostics.ik_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_ik0).count();
                res.diagnostics.total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
                return res;
            }
            std::sort(goal_candidates.begin(), goal_candidates.end(), [&](const auto& a, const auto& b) {
                return (a.second - start_q).squaredNorm() < (b.second - start_q).squaredNorm();
            });
        }
    } else {
        for (int i = 0; i < static_cast<int>(req.goal_qs.size()); ++i) {
            goal_candidates.emplace_back(i, req.goal_qs[static_cast<size_t>(i)]);
        }
        if (goal_candidates.size() > 1) {
            std::sort(goal_candidates.begin(), goal_candidates.end(), [&](const auto& a, const auto& b) {
                return (a.second - start_q).squaredNorm() < (b.second - start_q).squaredNorm();
            });
        }
    }
    for (auto& [gid, gq] : goal_candidates) {
        for (int j = 0; j < J; ++j) if (!mask[static_cast<size_t>(j)]) gq(j) = start_q(j);
    }
    const double ik_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_ik0).count();
    if (is_cancelled()) {
        return finish_cancelled(ik_ms);
    }

    // 2. Filter valid endpoints.
    std::vector<std::pair<int, Eigen::VectorXd>> valid_goals;
    std::string last_ep_err;
    for (const auto& [gid, gq] : goal_candidates) {
        if (is_cancelled()) {
            return finish_cancelled(ik_ms);
        }
        std::string err = validate_endpoints(snap, start_q, gq, cfg, fixed_start, fixed_end, req.manifold_constraints);
        if (err.empty()) valid_goals.emplace_back(gid, gq);
        else last_ep_err = std::move(err);
    }
    if (valid_goals.empty()) {
        res.reason = last_ep_err.empty() ? "no valid goal endpoints" : last_ep_err;
        res.diagnostics.ik_ms = ik_ms;
        res.diagnostics.total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
        return res;
    }

    if (is_cancelled()) {
        return finish_cancelled(ik_ms);
    }
    if (deadline_exceeded()) {
        res.diagnostics.timed_out = true;
        res.diagnostics.ik_ms = ik_ms;
        res.diagnostics.total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
        res.reason = "replan time budget exceeded";
        return res;
    }

    // 3. Build seed jobs and run SQP (with optional multi-seed racing).
    double seed_ms = 0.0;
    std::vector<std::pair<int, RowMatrixXd>> initial_dense_rrt;
    auto specs = build_seed_jobs(snap, start_q, valid_goals, req, mask, fixed_start, fixed_end,
                                 false, seed_ms, &initial_dense_rrt, deadline, cancel_flag);
    if (is_cancelled()) {
        return finish_cancelled(ik_ms, seed_ms);
    }
    auto sqp_results = solve_sqp_batch(snap, specs, specs.size() > 1 && cfg.first_feasible, cancel_flag);
    if (is_cancelled()) {
        return finish_cancelled(ik_ms, seed_ms);
    }

    int winner_idx = -1;
    double winner_cost = std::numeric_limits<double>::infinity();
    bool any_timed_out = false;
    for (int i = 0; i < static_cast<int>(sqp_results.size()); ++i) {
        if (sqp_results[static_cast<size_t>(i)].timed_out) any_timed_out = true;
        if (sqp_results[static_cast<size_t>(i)].success && sqp_results[static_cast<size_t>(i)].cost < winner_cost) {
            winner_cost = sqp_results[static_cast<size_t>(i)].cost;
            winner_idx = i;
        }
    }

    const bool can_raw_rrt_fallback =
        (!req.manifold_constraints.empty() || has_start_bc) &&
        req.pose_constraints.empty() && req.joint_targets.empty();
    const bool fixed_timing = cfg.has_dt || !cfg.retime;
    const auto* mc_ptr = req.manifold_constraints.empty() ? nullptr : &req.manifold_constraints;

    auto try_raw_rrt_fallback = [&](const std::vector<std::pair<int, RowMatrixXd>>& dense_list,
                                    const std::vector<SQPJobSpecNative>& spec_list) -> bool {
        if (!can_raw_rrt_fallback || is_cancelled() || deadline_exceeded()) return false;
        const std::string fb_strat = req.manifold_constraints.empty() ? "birrt" : "constrained_birrt";
        // In fixed-timing mode, never change waypoint count/duration via variable-length dense_rrt.
        if (!fixed_timing) {
            for (const auto& [dgid, dmat] : dense_list) {
                if (is_cancelled() || deadline_exceeded()) return false;
                auto fin_rrt = finalize_trajectory(snap, dmat, cfg, mc_ptr, &mask, v0_ptr, a0_ptr, deadline, cancel_flag);
                if (fin_rrt.cancelled || is_cancelled()) return false;
                if (fin_rrt.success) {
                    res.has_initial_positions = true;
                    res.initial_positions = dmat;
                    res.waypoint_indices = planner_detail::dense_waypoint_indices(
                        dmat, cfg.waypoints, fixed_start, fixed_end, fin_rrt.waypoint_indices);
                    res.goal_index = dgid;
                    res.diagnostics.total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
                    res.diagnostics.ik_ms = ik_ms;
                    res.diagnostics.seed_ms = seed_ms;
                    res.diagnostics.strict_ccd = fin_rrt.strict_ccd;
                    res.diagnostics.retime_ms = fin_rrt.retime_ms;
                    res.diagnostics.retimer_solve_path = fin_rrt.retimer_solve_path;
                    res.diagnostics.retimer_used_fallback = fin_rrt.retimer_used_fallback;
                    res.diagnostics.retimer_fallback_reason = fin_rrt.retimer_fallback_reason;
                    res.diagnostics.seed_strategy = fb_strat;
                    res.success = true;
                    res.trajectory = std::move(fin_rrt.trajectory);
                    return true;
                }
            }
        }
        for (const auto& sp : spec_list) {
            if (is_cancelled() || deadline_exceeded()) return false;
            if (sp.seed_strategy != "constrained_birrt" && sp.seed_strategy != "birrt") continue;
            auto fin_rrt = finalize_trajectory(snap, sp.initial, cfg, mc_ptr, &mask, v0_ptr, a0_ptr, deadline, cancel_flag);
            if (fin_rrt.cancelled || is_cancelled()) return false;
            if (fin_rrt.success) {
                res.has_initial_positions = true;
                res.initial_positions = sp.initial;
                res.waypoint_indices = std::move(fin_rrt.waypoint_indices);
                res.goal_index = sp.goal_index;
                res.diagnostics.total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
                res.diagnostics.ik_ms = ik_ms;
                res.diagnostics.seed_ms = seed_ms;
                res.diagnostics.strict_ccd = fin_rrt.strict_ccd;
                res.diagnostics.retime_ms = fin_rrt.retime_ms;
                res.diagnostics.retimer_solve_path = fin_rrt.retimer_solve_path;
                res.diagnostics.retimer_used_fallback = fin_rrt.retimer_used_fallback;
                res.diagnostics.retimer_fallback_reason = fin_rrt.retimer_fallback_reason;
                res.diagnostics.seed_strategy = sp.seed_strategy;
                res.success = true;
                res.trajectory = std::move(fin_rrt.trajectory);
                return true;
            }
        }
        return false;
    };

    // 4. Global BiRRT (or Manifold-Projected CBiRRT) fallback when local SQP gets stuck.
    if (winner_idx < 0 && cfg.use_global_seeding && !req.has_seed && !is_cancelled() && !deadline_exceeded()) {
        if (cfg.num_seeds == 1) {
            double rrt_ms = 0.0;
            std::vector<std::pair<int, RowMatrixXd>> dense_rrt;
            auto rrt_specs = build_seed_jobs(snap, start_q, valid_goals, req, mask, fixed_start, fixed_end,
                                             true, rrt_ms, &dense_rrt, deadline, cancel_flag);
            seed_ms += rrt_ms;
            if (is_cancelled()) {
                return finish_cancelled(ik_ms, seed_ms);
            }
            if (!rrt_specs.empty() && !deadline_exceeded()) {
                auto rrt_res = solve_sqp_batch(snap, rrt_specs, cfg.first_feasible, cancel_flag);
                if (is_cancelled()) {
                    return finish_cancelled(ik_ms, seed_ms);
                }
                for (int i = 0; i < static_cast<int>(rrt_res.size()); ++i) {
                    if (rrt_res[static_cast<size_t>(i)].timed_out) any_timed_out = true;
                    if (rrt_res[static_cast<size_t>(i)].success && rrt_res[static_cast<size_t>(i)].cost < winner_cost) {
                        winner_cost = rrt_res[static_cast<size_t>(i)].cost;
                        winner_idx = i;
                    }
                }
                if (winner_idx >= 0) {
                    specs = std::move(rrt_specs);
                    sqp_results = std::move(rrt_res);
                    initial_dense_rrt = std::move(dense_rrt);
                }
            }
            if (winner_idx < 0 && try_raw_rrt_fallback(dense_rrt, rrt_specs)) {
                return res;
            }
            if (is_cancelled()) {
                return finish_cancelled(ik_ms, seed_ms);
            }
        } else if (try_raw_rrt_fallback(initial_dense_rrt, specs)) {
            return res;
        }
        if (is_cancelled()) {
            return finish_cancelled(ik_ms, seed_ms);
        }
    }

    if (is_cancelled()) {
        return finish_cancelled(ik_ms, seed_ms);
    }

    if (winner_idx < 0) {
        const bool has_first = !sqp_results.empty();
        res.diagnostics.total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
        res.diagnostics.ik_ms = ik_ms;
        res.diagnostics.seed_ms = seed_ms;
        res.diagnostics.timed_out = any_timed_out || deadline_exceeded();
        if (has_first) {
            res.diagnostics.sqp_ms = sqp_results[0].sqp_ms;
            res.diagnostics.validate_ms = sqp_results[0].validate_ms;
            res.diagnostics.qp_calls = sqp_results[0].qp_calls;
            res.diagnostics.sqp_iterations = sqp_results[0].sqp_iterations;
            res.diagnostics.seed_strategy = sqp_results[0].seed_strategy;
            res.diagnostics.witnesses = sqp_results[0].witnesses;
            res.initial_positions = specs[0].initial;
            res.has_initial_positions = true;
            res.reason = res.diagnostics.timed_out
                ? "replan time budget exceeded"
                : (sqp_results[0].reason.empty() ? "trajectory optimization failed" : sqp_results[0].reason);
        } else {
            res.diagnostics.seed_strategy = "none";
            res.reason = res.diagnostics.timed_out ? "replan time budget exceeded" : "trajectory optimization failed";
        }
        return res;
    }

    // 5. Unified Hermite retiming, continuous CCD & continuous manifold verification.
    const auto& win = sqp_results[static_cast<size_t>(winner_idx)];
    auto fin = finalize_trajectory(snap, win.positions, cfg, mc_ptr, &mask, v0_ptr, a0_ptr, deadline, cancel_flag);
    if (fin.cancelled || is_cancelled()) {
        return finish_cancelled(ik_ms, seed_ms);
    }

    // If SQP winner failed finalization (e.g. manifold or start-boundary Hermite overshoot) on a global plan,
    // try existing dense RRT fallback first, then global BiRRT/CBiRRT + finalize before giving up.
    if (!fin.success && (!req.manifold_constraints.empty() || has_start_bc) &&
        cfg.use_global_seeding && !req.has_seed && !is_cancelled() && !deadline_exceeded()) {
        if (!initial_dense_rrt.empty() && try_raw_rrt_fallback(initial_dense_rrt, specs)) {
            return res;
        }
        if (is_cancelled()) {
            return finish_cancelled(ik_ms, seed_ms);
        }
        if (win.seed_strategy != "constrained_birrt" && win.seed_strategy != "birrt") {
            double rrt_ms = 0.0;
            std::vector<std::pair<int, RowMatrixXd>> dense_rrt;
            auto rrt_specs = build_seed_jobs(snap, start_q, valid_goals, req, mask, fixed_start, fixed_end,
                                             true, rrt_ms, &dense_rrt, deadline, cancel_flag);
            seed_ms += rrt_ms;
            if (is_cancelled()) {
                return finish_cancelled(ik_ms, seed_ms);
            }
            if (!rrt_specs.empty() && !deadline_exceeded()) {
                auto rrt_res = solve_sqp_batch(snap, rrt_specs, cfg.first_feasible, cancel_flag);
                if (is_cancelled()) {
                    return finish_cancelled(ik_ms, seed_ms);
                }
                for (size_t i = 0; i < rrt_res.size(); ++i) {
                    if (is_cancelled()) {
                        return finish_cancelled(ik_ms, seed_ms);
                    }
                    if (rrt_res[i].success && !deadline_exceeded()) {
                        auto fin2 = finalize_trajectory(
                            snap, rrt_res[i].positions, cfg, mc_ptr, &mask, v0_ptr, a0_ptr, deadline, cancel_flag);
                        if (fin2.cancelled || is_cancelled()) {
                            return finish_cancelled(ik_ms, seed_ms);
                        }
                        if (fin2.success) {
                            res.has_initial_positions = true;
                            res.initial_positions = rrt_specs[i].initial;
                            res.waypoint_indices = std::move(fin2.waypoint_indices);
                            res.goal_index = rrt_res[i].goal_index;
                            res.diagnostics.total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
                            res.diagnostics.ik_ms = ik_ms;
                            res.diagnostics.seed_ms = seed_ms;
                            res.diagnostics.sqp_ms = rrt_res[i].sqp_ms;
                            res.diagnostics.validate_ms = rrt_res[i].validate_ms;
                            res.diagnostics.strict_ccd = fin2.strict_ccd;
                            res.diagnostics.retime_ms = fin2.retime_ms;
                            res.diagnostics.retimer_solve_path = fin2.retimer_solve_path;
                            res.diagnostics.retimer_used_fallback = fin2.retimer_used_fallback;
                            res.diagnostics.retimer_fallback_reason = fin2.retimer_fallback_reason;
                            res.diagnostics.qp_calls = rrt_res[i].qp_calls;
                            res.diagnostics.sqp_iterations = rrt_res[i].sqp_iterations;
                            res.diagnostics.seed_strategy = rrt_res[i].seed_strategy;
                            res.diagnostics.witnesses = rrt_res[i].witnesses;
                            res.success = true;
                            res.trajectory = std::move(fin2.trajectory);
                            return res;
                        }
                    }
                }
            }
            if (try_raw_rrt_fallback(dense_rrt, rrt_specs)) {
                return res;
            }
            if (is_cancelled()) {
                return finish_cancelled(ik_ms, seed_ms);
            }
        }
    }

    if (is_cancelled()) {
        return finish_cancelled(ik_ms, seed_ms);
    }

    res.has_initial_positions = true;
    res.initial_positions = specs[static_cast<size_t>(winner_idx)].initial;
    res.goal_index = win.goal_index;
    res.diagnostics.total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
    res.diagnostics.ik_ms = ik_ms;
    res.diagnostics.seed_ms = seed_ms;
    res.diagnostics.sqp_ms = win.sqp_ms;
    res.diagnostics.validate_ms = win.validate_ms;
    res.diagnostics.strict_ccd = fin.strict_ccd;
    res.diagnostics.retime_ms = fin.retime_ms;
    res.diagnostics.retimer_solve_path = fin.retimer_solve_path;
    res.diagnostics.retimer_used_fallback = fin.retimer_used_fallback;
    res.diagnostics.retimer_fallback_reason = fin.retimer_fallback_reason;
    res.diagnostics.qp_calls = win.qp_calls;
    res.diagnostics.sqp_iterations = win.sqp_iterations;
    res.diagnostics.seed_strategy = win.seed_strategy;
    res.diagnostics.witnesses = win.witnesses;
    if (!fin.success) {
        res.diagnostics.timed_out = deadline_exceeded() || (fin.reason == "replan time budget exceeded");
        res.reason = res.diagnostics.timed_out ? "replan time budget exceeded" : fin.reason;
        return res;
    }
    res.success = true;
    res.waypoint_indices = std::move(fin.waypoint_indices);
    res.trajectory = std::move(fin.trajectory);
    return res;
}

PlanResultNative MotionPlannerNative::replan_on_snapshot(const WorldSnapshot& snap,
                                           const ReplanRequestNative& req,
                                           const std::atomic<bool>* cancel_flag) {
    using Clock = std::chrono::steady_clock;
    const auto t_start = Clock::now();
    if (!std::isfinite(req.time_budget_s) || req.time_budget_s < 0.0)
        throw std::invalid_argument("time_budget_s must be finite and >= 0");
    validate_toppra_config(req.config, true);
    const auto max_budget = std::chrono::duration<double>(Clock::time_point::max() - t_start).count();
    const bool limited = req.time_budget_s > 0.0 && req.time_budget_s < max_budget;
    const auto deadline = limited
        ? t_start + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(req.time_budget_s))
        : Clock::time_point::max();
    auto res = replan_impl(snap, req, t_start, limited ? &deadline : nullptr, cancel_flag);
    const auto finished = Clock::now();
    res.diagnostics.total_ms = std::chrono::duration<double, std::milli>(finished - t_start).count();
    if (cancel_flag != nullptr && cancel_flag->load(std::memory_order_relaxed)) {
        res.success = false;
        res.trajectory = {};
        res.waypoint_indices.clear();
        res.reason = "planning cancelled";
        res.diagnostics.cancelled = true;
        res.diagnostics.timed_out = false;
    } else if (limited && finished >= deadline) {
        res.success = false;
        res.trajectory = {};
        res.waypoint_indices.clear();
        res.reason = "replan time budget exceeded";
        res.diagnostics.timed_out = true;
    }
    return res;
}

PlanResultNative MotionPlannerNative::replan_impl(const WorldSnapshot& snap, const ReplanRequestNative& req,
                                    std::chrono::steady_clock::time_point t_start,
                                    const std::chrono::steady_clock::time_point* deadline_ptr,
                                    const std::atomic<bool>* cancel_flag) {
    using Clock = std::chrono::steady_clock;
    PlanResultNative res;
    res.world_version = snap.version;
    const auto& cfg = req.config;
    const int J = snap.kin.num_joints();
    if (cfg.waypoints < (cfg.stop_at_endpoints ? 3 : 2))
        throw std::invalid_argument("too few waypoints for replan");
    if (req.has_prev_traj) validate_slice_input(req.prev_traj);
    if (!req.q_now.allFinite()) throw std::invalid_argument("q_now must be finite");
    for (const auto& goal : req.goal_qs) {
        if (goal.size() != J || !goal.allFinite()) throw std::invalid_argument("invalid joint goal");
    }
    if (cfg.spline_order != 3 && cfg.spline_order != 5) {
        throw std::invalid_argument("spline_order must be 3 (cubic) or 5 (quintic)");
    }
    if (!std::isfinite(cfg.velocity_scale) || cfg.velocity_scale <= 0.0) {
        throw std::invalid_argument("velocity_scale must be finite and positive");
    }
    if (!std::isfinite(cfg.acceleration_scale) || cfg.acceleration_scale <= 0.0) {
        throw std::invalid_argument("acceleration_scale must be finite and positive");
    }
    if (!std::isfinite(cfg.jerk_scale) || cfg.jerk_scale <= 0.0) {
        throw std::invalid_argument("jerk_scale must be finite and positive");
    }
    if (static_cast<int>(req.q_now.size()) != J) {
        throw std::invalid_argument("q_now size must match num_joints");
    }
    if (static_cast<int>(req.dq_now.size()) != J) {
        throw std::invalid_argument("dq_now size must match num_joints");
    }
    if (req.has_ddq_now && cfg.spline_order != 5) {
        throw std::invalid_argument("ddq_now (start_acceleration) is only supported for spline_order == 5 (quintic)");
    }
    const bool has_valid_prev =
        req.has_prev_traj && req.prev_traj.num_waypoints() >= 2 && req.prev_traj.num_joints() == J;
    if (!req.has_goal && !has_valid_prev) {
        throw std::invalid_argument("replan requires either goal or a valid prev_traj");
    }

    auto deadline_exceeded = [&]() -> bool {
        return deadline_ptr && Clock::now() >= *deadline_ptr;
    };

    const auto mask = resolve_mask(snap, req.active_mask.empty() ? nullptr : &req.active_mask);
    const Eigen::VectorXd* v0_ptr = &req.dq_now;
    const Eigen::VectorXd* a0_ptr = req.has_ddq_now ? &req.ddq_now : nullptr;

    {
        const std::string bc_err = validate_start_boundary(snap, cfg, mask, v0_ptr, a0_ptr);
        if (!bc_err.empty()) {
            res.reason = bc_err;
            res.diagnostics.total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
            return res;
        }
    }
    if (!req.manifold_constraints.empty()) {
        manifold_detail::validate_manifold_specs(snap, req.manifold_constraints);
    }

    // Stage 1: Locate anchor on prev_traj and attempt exact Hermite suffix reuse if strictly provable.
    double t_anchor = 0.0;
    bool anchor_ambiguous = false;
    bool t_out_of_range = false;
    if (has_valid_prev && !deadline_exceeded()) {
        const double t0 = req.prev_traj.times(0);
        const double t_end = req.prev_traj.times(req.prev_traj.num_waypoints() - 1);
        if (req.has_t_on_prev) {
            if (!std::isfinite(req.t_on_prev)) {
                throw std::invalid_argument("t_on_prev must be finite");
            }
            t_out_of_range = req.t_on_prev < t0 || req.t_on_prev > t_end;
            t_anchor = std::clamp(req.t_on_prev, t0, t_end);
            anchor_ambiguous = false;
        } else {
            const auto match = find_anchor_on_trajectory(req.prev_traj, req.q_now, req.dq_now);
            t_anchor = match.t_anchor;
            anchor_ambiguous = match.ambiguous;
        }

        if (req.reuse_if_valid && !anchor_ambiguous && !t_out_of_range &&
            req.prev_traj.spline_order == cfg.spline_order &&
            req.pose_constraints.empty() && req.joint_targets.empty()) {
            constexpr double roundoff = 64 * std::numeric_limits<double>::epsilon();
            auto matches = [&](const Eigen::VectorXd& a, const Eigen::VectorXd& b) {
                return ((a - b).array().abs() <= roundoff * b.array().abs().max(1.0)).all();
            };
            const Eigen::VectorXd prev_end = req.prev_traj.positions.bottomRows<1>().transpose();
            const bool goal_matches = !req.has_goal ||
                (!req.goal_is_pose && req.goal_qs.size() == 1 &&
                 matches(req.goal_qs[0], prev_end));

            if (goal_matches) {
                Eigen::VectorXd p_anc(J), v_anc(J), a_anc(J);
                req.prev_traj.sample_single(t_anchor, p_anc, &v_anc, &a_anc);
                // Tight numerical rounding tolerances: any real measured state drift goes to warm-start SQP.
                const bool state_matches =
                    matches(p_anc, req.q_now) &&
                    matches(v_anc, req.dq_now) &&
                    (!req.has_ddq_now || matches(a_anc, req.ddq_now));

                if (state_matches) {
                    TrajectoryNative suffix = slice_trajectory_suffix(req.prev_traj, t_anchor);
                    bool compat = true;
                    if (cfg.has_dt || !cfg.retime) {
                        const double dt = cfg.has_dt ? cfg.dt : 0.1;
                        compat = suffix.has_dt &&
                                 (std::abs(suffix.dt - dt) <= roundoff * dt) &&
                                 (suffix.num_waypoints() == cfg.waypoints);
                    }
                    if (compat && cfg.stop_at_endpoints) {
                        if (suffix.velocities.bottomRows<1>().lpNorm<Eigen::Infinity>() > 1e-6) compat = false;
                        if (cfg.spline_order == 5 &&
                            suffix.accelerations.bottomRows<1>().lpNorm<Eigen::Infinity>() > 1e-5) {
                            compat = false;
                        }
                    }
                    if (compat) {
                        for (int j = 0; j < J && compat; ++j) {
                            if (!mask[static_cast<size_t>(j)]) {
                                if ((suffix.positions.col(j).array() - req.q_now(j)).abs().maxCoeff() > roundoff ||
                                    !suffix.velocities.col(j).isZero(0.0) ||
                                    (suffix.spline_order == 5 && !suffix.accelerations.col(j).isZero(0.0))) {
                                    compat = false;
                                }
                            }
                        }
                    }

                    if (compat && !deadline_exceeded()) {
                        const auto tv0 = Clock::now();
                        const Eigen::VectorXd vmax = snap.kin.velocity_limit() * cfg.velocity_scale;
                        const Eigen::VectorXd amax = snap.kin.acceleration_limit() * cfg.acceleration_scale;
                        const Eigen::VectorXd jmax = snap.kin.jerk_limit() * cfg.jerk_scale;
                        const auto* mc_ptr = req.manifold_constraints.empty() ? nullptr : &req.manifold_constraints;
                        std::vector<double> samples, frames;
                        std::vector<int64_t> screen_rows, screen_pairs, viol_rows, viol_pairs;
                        auto vres = planner_detail::validate_trajectory_atomic(
                            snap, suffix, cfg, vmax, amax, jmax, snap.kin.lower(), snap.kin.upper(),
                            mc_ptr, samples, frames, screen_rows, screen_pairs, viol_rows, viol_pairs,
                            cancel_flag);
                        const double val_ms = std::chrono::duration<double, std::milli>(Clock::now() - tv0).count();
                        if (vres.cancelled) {
                            res.diagnostics.cancelled = true;
                            res.diagnostics.validate_ms = val_ms;
                            res.diagnostics.total_ms =
                                std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
                            res.reason = "planning cancelled";
                            return res;
                        }
                        if (vres.ok) {
                            res.success = true;
                            res.world_version = snap.version;
                            const int M = suffix.num_waypoints();
                            res.waypoint_indices.resize(static_cast<size_t>(M));
                            for (int k = 0; k < M; ++k) res.waypoint_indices[static_cast<size_t>(k)] = k;
                            if (M != cfg.waypoints) {
                                res.waypoint_indices = planner_detail::dense_waypoint_indices(
                                    suffix.positions, cfg.waypoints, 1, cfg.stop_at_endpoints ? 2 : 1,
                                    res.waypoint_indices);
                            }
                            res.trajectory = std::move(suffix);
                            res.diagnostics.strict_ccd = vres.strict_ccd;
                            res.diagnostics.seed_strategy = "reused_prev";
                            res.diagnostics.retimer_solve_path = "reused_prev";
                            res.diagnostics.retimer_used_fallback = false;
                            res.diagnostics.retimer_fallback_reason.clear();
                            res.diagnostics.validate_ms = val_ms;
                            res.diagnostics.total_ms =
                                std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
                            return res;
                        }
                    }
                }
            }
        }
    }

    if (deadline_exceeded()) {
        res.diagnostics.timed_out = true;
        res.diagnostics.total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
        res.reason = "replan time budget exceeded";
        return res;
    }

    // Build base MotionPlanRequestNative for warm-start SQP and optional global fallback.
    MotionPlanRequestNative base_req;
    base_req.start_is_pose = false;
    base_req.start_q = req.q_now;
    base_req.has_start_velocity = true;
    base_req.start_velocity = req.dq_now;
    base_req.has_start_acceleration = req.has_ddq_now;
    if (req.has_ddq_now) base_req.start_acceleration = req.ddq_now;

    if (req.has_goal) {
        base_req.goal_is_pose = req.goal_is_pose;
        base_req.goal_qs = req.goal_qs;
        base_req.goal_pose_sets = req.goal_pose_sets;
        base_req.has_goal_seed = req.has_goal_seed;
        base_req.goal_seed = req.goal_seed;
    } else {
        base_req.goal_is_pose = false;
        base_req.goal_qs = {req.prev_traj.positions.bottomRows<1>().transpose()};
    }
    base_req.pose_constraints = req.pose_constraints;
    base_req.manifold_constraints = req.manifold_constraints;
    base_req.joint_targets = req.joint_targets;
    base_req.active_mask = req.active_mask;
    base_req.config = cfg;

    // Stage 2: Shifted warm-start SQP seeded from the remaining prev_traj suffix.
    PlanDiagnosticsNative accum_diag;
    PlanResultNative last_res;
    bool tried_warm = false;
    if (has_valid_prev) {
        tried_warm = true;
        MotionPlanRequestNative warm_req = base_req;
        const int W = cfg.waypoints;
        const int fixed_end = cfg.stop_at_endpoints ? 2 : 1;
        const int sample_n = W - (fixed_end - 1);
        const double t_end = req.prev_traj.times(req.prev_traj.num_waypoints() - 1);
        const double rem_dur = std::max(0.0, t_end - t_anchor);

        RowMatrixXd seed(W, J);
        Eigen::VectorXd p_tmp(J);
        const Eigen::VectorXd prev_end = req.prev_traj.positions.bottomRows<1>().transpose();
        const bool have_single_joint_goal = (!base_req.goal_is_pose && base_req.goal_qs.size() == 1);
        const Eigen::VectorXd goal_shift = have_single_joint_goal
            ? Eigen::VectorXd(base_req.goal_qs[0] - prev_end)
            : Eigen::VectorXd::Zero(J);

        for (int k = 0; k < sample_n; ++k) {
            const double alpha = (sample_n > 1) ? (static_cast<double>(k) / static_cast<double>(sample_n - 1)) : 1.0;
            const double ts = t_anchor + alpha * rem_dur;
            req.prev_traj.sample_single(ts, p_tmp, nullptr, nullptr);
            if (have_single_joint_goal) {
                p_tmp += alpha * goal_shift;
            }
            seed.row(k) = p_tmp.transpose();
        }
        seed.row(0) = req.q_now.transpose();
        if (fixed_end == 2 && sample_n < W) {
            seed.row(W - 1) = seed.row(sample_n - 1);
        }
        // Prefer the resampled suffix's first-segment duration over a large fixed dt_smooth.
        if (cfg.has_dt) {
            warm_req.dt_start_smooth = cfg.dt;
        } else {
            const int n_segs = std::max(1, sample_n - 1);
            const double dt_est = (rem_dur > 1e-4) ? (rem_dur / static_cast<double>(n_segs)) : 0.05;
            warm_req.dt_start_smooth = std::clamp(dt_est, 0.02, 0.25);
        }
        warm_req.has_seed = true;
        warm_req.seed = std::move(seed);
        warm_req.seed_strategy_label = "warm_start";

        last_res = plan_on_snapshot(snap, warm_req, deadline_ptr, cancel_flag);
        if (last_res.diagnostics.cancelled) {
            return last_res;
        }
        if (last_res.success) {
            last_res.diagnostics.total_ms =
                std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
            return last_res;
        }
        accum_diag = last_res.diagnostics;
        if (last_res.diagnostics.timed_out || deadline_exceeded()) {
            last_res.diagnostics.timed_out = true;
            last_res.reason = "replan time budget exceeded";
            last_res.diagnostics.total_ms =
                std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
            return last_res;
        }
    }

    // Stage 3: Time-budgeted global fallback (straight + BiRRT/CBiRRT) preserving exact start boundary.
    if (!tried_warm || cfg.use_global_seeding) {
        if (cancel_flag != nullptr && cancel_flag->load(std::memory_order_relaxed)) {
            res.diagnostics = accum_diag;
            res.diagnostics.cancelled = true;
            res.diagnostics.timed_out = false;
            res.diagnostics.total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
            res.reason = "planning cancelled";
            return res;
        }
        if (deadline_exceeded()) {
            res.diagnostics = accum_diag;
            res.diagnostics.timed_out = true;
            res.diagnostics.total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
            res.reason = "replan time budget exceeded";
            return res;
        }
        if (!cfg.has_dt && has_valid_prev) {
            const double t_end = req.prev_traj.times(req.prev_traj.num_waypoints() - 1);
            const double rem_dur = std::max(0.0, t_end - t_anchor);
            const int n_segs = std::max(1, cfg.waypoints - (cfg.stop_at_endpoints ? 2 : 1));
            const double dt_est = (rem_dur > 1e-4) ? (rem_dur / static_cast<double>(n_segs)) : 0.05;
            base_req.dt_start_smooth = std::clamp(dt_est, 0.02, 0.25);
        }
        PlanResultNative fb = plan_on_snapshot(snap, base_req, deadline_ptr, cancel_flag);
        fb.diagnostics.ik_ms += accum_diag.ik_ms;
        fb.diagnostics.seed_ms += accum_diag.seed_ms;
        fb.diagnostics.sqp_ms += accum_diag.sqp_ms;
        fb.diagnostics.validate_ms += accum_diag.validate_ms;
        fb.diagnostics.retime_ms += accum_diag.retime_ms;
        fb.diagnostics.qp_calls += accum_diag.qp_calls;
        fb.diagnostics.sqp_iterations += accum_diag.sqp_iterations;
        fb.diagnostics.total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
        if (!fb.success && (fb.diagnostics.timed_out || deadline_exceeded())) {
            fb.diagnostics.timed_out = true;
            fb.reason = "replan time budget exceeded";
        }
        return fb;
    }

    last_res.diagnostics.total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
    return last_res;
}

PlanResultNative MotionPlannerNative::plan_braking_on_snapshot(const WorldSnapshot& snap,
                                                               const BrakingRequestNative& req,
                                                               const std::atomic<bool>* cancel_flag) {
    using Clock = std::chrono::steady_clock;
    const auto t_start = Clock::now();
    PlanResultNative res;
    res.world_version = snap.version;
    res.diagnostics.seed_strategy = "safe_brake";

    if (!std::isfinite(req.time_budget_s) || req.time_budget_s < 0.0) {
        throw std::invalid_argument("time_budget_s must be finite and >= 0");
    }
    const auto& cfg = req.config;
    const int J = snap.kin.num_joints();
    if (cfg.spline_order != 3 && cfg.spline_order != 5) {
        throw std::invalid_argument("spline_order must be 3 (cubic) or 5 (quintic)");
    }
    if (!std::isfinite(cfg.velocity_scale) || cfg.velocity_scale <= 0.0) {
        throw std::invalid_argument("velocity_scale must be finite and positive");
    }
    if (!std::isfinite(cfg.acceleration_scale) || cfg.acceleration_scale <= 0.0) {
        throw std::invalid_argument("acceleration_scale must be finite and positive");
    }
    if (!std::isfinite(cfg.jerk_scale) || cfg.jerk_scale <= 0.0) {
        throw std::invalid_argument("jerk_scale must be finite and positive");
    }
    if (static_cast<int>(req.q_now.size()) != J || !req.q_now.allFinite()) {
        throw std::invalid_argument("q_now must be finite and match num_joints");
    }
    if (static_cast<int>(req.dq_now.size()) != J || !req.dq_now.allFinite()) {
        throw std::invalid_argument("dq_now must be finite and match num_joints");
    }
    if (req.has_ddq_now) {
        if (cfg.spline_order != 5) {
            throw std::invalid_argument("ddq_now (start_acceleration) is only supported for spline_order == 5 (quintic)");
        }
        if (static_cast<int>(req.ddq_now.size()) != J || !req.ddq_now.allFinite()) {
            throw std::invalid_argument("ddq_now must be finite and match num_joints");
        }
    }
    if (!req.manifold_constraints.empty()) {
        manifold_detail::validate_manifold_specs(snap, req.manifold_constraints);
    }

    auto is_cancelled = [&]() -> bool {
        return cancel_flag != nullptr && cancel_flag->load(std::memory_order_relaxed);
    };
    const auto max_budget = std::chrono::duration<double>(Clock::time_point::max() - t_start).count();
    const bool limited = req.time_budget_s > 0.0 && req.time_budget_s < max_budget;
    const auto deadline = limited
        ? t_start + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(req.time_budget_s))
        : Clock::time_point::max();
    auto deadline_exceeded = [&]() -> bool {
        return limited && Clock::now() >= deadline;
    };

    auto finish_cancelled = [&]() -> PlanResultNative {
        res.success = false;
        res.trajectory = {};
        res.waypoint_indices.clear();
        res.diagnostics.cancelled = true;
        res.diagnostics.timed_out = false;
        res.diagnostics.total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
        res.reason = "planning cancelled";
        return res;
    };
    auto finish_timeout = [&]() -> PlanResultNative {
        res.success = false;
        res.trajectory = {};
        res.waypoint_indices.clear();
        res.diagnostics.timed_out = true;
        res.diagnostics.total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
        res.reason = "braking time budget exceeded";
        return res;
    };

    if (is_cancelled()) return finish_cancelled();
    if (deadline_exceeded()) return finish_timeout();

    const auto mask = resolve_mask(snap, req.active_mask.empty() ? nullptr : &req.active_mask);
    const Eigen::VectorXd* v0_ptr = &req.dq_now;
    const Eigen::VectorXd* a0_ptr = req.has_ddq_now ? &req.ddq_now : nullptr;
    const std::string bc_err = validate_start_boundary(snap, cfg, mask, v0_ptr, a0_ptr);
    if (!bc_err.empty()) {
        res.reason = "safe braking start boundary invalid: " + bc_err;
        res.diagnostics.total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
        return res;
    }

    const Eigen::VectorXd vmax = snap.kin.velocity_limit() * cfg.velocity_scale;
    const Eigen::VectorXd amax = snap.kin.acceleration_limit() * cfg.acceleration_scale;
    const Eigen::VectorXd jmax = snap.kin.jerk_limit() * cfg.jerk_scale;
    const Eigen::VectorXd& lo = snap.kin.lower();
    const Eigen::VectorXd& hi = snap.kin.upper();
    const std::vector<PoseConstraintSpec>* mc_ptr =
        req.manifold_constraints.empty() ? nullptr : &req.manifold_constraints;

    const Eigen::VectorXd a0_vec = req.has_ddq_now ? req.ddq_now : Eigen::VectorXd::Zero(J);
    const bool already_stationary =
        req.dq_now.lpNorm<Eigen::Infinity>() <= 1e-12 &&
        (cfg.spline_order != 5 || a0_vec.lpNorm<Eigen::Infinity>() <= 1e-12);

    std::vector<std::pair<std::string, TrajectoryNative>> candidates;
    const auto t_gen0 = Clock::now();

    auto dedup_times = [](std::vector<double>& raw, double t_max, double eps_override = -1.0) -> std::vector<double> {
        std::sort(raw.begin(), raw.end());
        const double base_eps = (eps_override > 0.0) ? eps_override : 5e-4;
        const double eps_t = std::min(base_eps, 0.1 * std::max(t_max, 1e-6));
        std::vector<double> out;
        out.push_back(0.0);
        for (double t : raw) {
            if (t <= eps_t || t >= t_max - eps_t) continue;
            if (t - out.back() >= eps_t) {
                out.push_back(t);
            }
        }
        if (t_max > 0.0) {
            out.push_back(t_max);
        } else {
            out.push_back(0.0);
        }
        return out;
    };

    if (already_stationary) {
        TrajectoryNative traj;
        traj.spline_order = cfg.spline_order;
        traj.times = Eigen::VectorXd::Zero(2);
        traj.positions.resize(2, J);
        traj.velocities = RowMatrixXd::Zero(2, J);
        traj.accelerations = RowMatrixXd::Zero(2, J);
        traj.positions.row(0) = req.q_now.transpose();
        traj.positions.row(1) = req.q_now.transpose();
        candidates.emplace_back("certified_brake_stationary", std::move(traj));
    } else if (cfg.spline_order == 3) {
        Eigen::VectorXd a_eff(J);
        Eigen::VectorXd t_stop(J);
        double t_max = 0.0;
        std::vector<double> knot_times;
        for (int j = 0; j < J; ++j) {
            const double vj = std::abs(req.dq_now(j));
            a_eff(j) = std::isfinite(amax(j)) ? amax(j) : std::max(100.0 * std::max(1.0, vj), 100.0);
            t_stop(j) = (mask[static_cast<size_t>(j)] && vj > 1e-12) ? (vj / a_eff(j)) : 0.0;
            t_max = std::max(t_max, t_stop(j));
            if (t_stop(j) > 0.0) knot_times.push_back(t_stop(j));
        }

        // Candidate 1: per-joint minimum-excursion piecewise quadratic (exact cubic Hermite).
        {
            const auto ts = dedup_times(knot_times, t_max);
            const int M = static_cast<int>(ts.size());
            TrajectoryNative traj;
            traj.spline_order = 3;
            traj.times.resize(M);
            traj.positions.resize(M, J);
            traj.velocities = RowMatrixXd::Zero(M, J);
            traj.accelerations = RowMatrixXd::Zero(M, J);
            for (int k = 0; k < M; ++k) {
                const double tk = ts[static_cast<size_t>(k)];
                traj.times(k) = tk;
                for (int j = 0; j < J; ++j) {
                    const double tj = t_stop(j);
                    const double vj = req.dq_now(j);
                    if (tj <= 0.0) {
                        traj.positions(k, j) = req.q_now(j);
                        traj.velocities(k, j) = 0.0;
                    } else if (tk >= tj) {
                        traj.positions(k, j) = req.q_now(j) + 0.5 * vj * tj;
                        traj.velocities(k, j) = 0.0;
                    } else {
                        const double aj = -vj / tj;
                        traj.positions(k, j) = req.q_now(j) + vj * tk + 0.5 * aj * tk * tk;
                        traj.velocities(k, j) = vj + aj * tk;
                        traj.accelerations(k, j) = aj;
                    }
                }
            }
            traj.positions.row(0) = req.q_now.transpose();
            traj.velocities.row(0) = req.dq_now.transpose();
            traj.velocities.row(M - 1).setZero();
            candidates.emplace_back("certified_brake_order3", std::move(traj));
        }

        // Candidate 2: synchronized straight-line braking along dq_now.
        if (t_max > 0.0) {
            TrajectoryNative traj;
            traj.spline_order = 3;
            traj.times.resize(2);
            traj.times << 0.0, t_max;
            traj.positions.resize(2, J);
            traj.velocities = RowMatrixXd::Zero(2, J);
            traj.accelerations = RowMatrixXd::Zero(2, J);
            traj.positions.row(0) = req.q_now.transpose();
            traj.positions.row(1) = (req.q_now + 0.5 * t_max * req.dq_now).transpose();
            traj.velocities.row(0) = req.dq_now.transpose();
            traj.velocities.row(1).setZero();
            traj.accelerations.row(0) = (-req.dq_now / t_max).transpose();
            traj.accelerations.row(1) = (-req.dq_now / t_max).transpose();
            candidates.emplace_back("certified_brake_order3", std::move(traj));
        }
    } else {
        // spline_order == 5: exact 3rd-order jerk-limited S-curve braking.
        // Note on multi-joint quintic knot conditioning:
        //   Each joint's scalar S-curve is exact piecewise-cubic between its own phase-switch times.
        //   When multiple joints' phase knots are merged onto a shared trajectory timeline, two
        //   hazards exist:
        //     (1) Dropping a joint's jerk-reversal knot inside a segment causes quintic Hermite
        //         Gibbs overshoot (up to ~1.7x j_lim) across the step discontinuity.
        //     (2) Keeping two distinct knots closer than h_min causes ~60*ulp(|q|)/h^3 floating-
        //         point cancellation in QuinticPoly::jerk_bernstein.
        //   To prevent both without distorting the trajectory, we compute an adaptive safe spacing
        //   h_min and proactively separate near-colliding knots (and sub-h_min internal phases) by
        //   conservatively reducing the colliding joint's jerk/accel limit while preserving exact
        //   start/end boundaries and joint position/velocity/acceleration limits.
        auto build_per_joint_order5 = [&](double limit_scale) -> TrajectoryNative {
            double h_min = 6e-5;
            for (int j = 0; j < J; ++j) {
                if (!mask[static_cast<size_t>(j)]) continue;
                const double j_b = std::isfinite(jmax(j)) ? jmax(j) : 1000.0;
                const double q_scale = std::max(1.0, std::abs(req.q_now(j)) + 1.0);
                const double hj = std::cbrt(2.0e-11 * q_scale / std::max(1e-3, j_b * limit_scale));
                h_min = std::max(h_min, hj);
            }
            h_min = std::clamp(h_min, 6e-5, 3e-4);

            auto within_joint_limits = [&](int j, const SCurveBrakeProfile& p, double a_cap) -> bool {
                if (!std::isfinite(p.total_duration) || p.total_duration < 0.0) return false;
                if (std::isfinite(vmax(j)) && p.peak_abs_velocity > vmax(j) * (1.0 + 1e-6)) return false;
                if (std::isfinite(a_cap) && p.peak_abs_acceleration > a_cap * (1.0 + 1e-6)) return false;
                const double q0 = req.q_now(j);
                const double lo_j = lo(j) - 1e-9;
                const double hi_j = hi(j) + 1e-9;
                auto pos_ok = [&](double s_val) -> bool {
                    const double q_val = q0 + s_val;
                    return q_val >= lo_j && q_val <= hi_j;
                };
                for (int pi = 0; pi < p.num_phases; ++pi) {
                    const auto& ph = p.phases[static_cast<size_t>(pi)];
                    if (!pos_ok(ph.s0) || !pos_ok(ph.s1)) return false;
                    // Check interior velocity roots v0 + a0*tau + 0.5*j*tau^2 = 0 for position extrema.
                    if (std::abs(ph.j) <= 1e-15) {
                        if (std::abs(ph.a0) > 1e-15) {
                            const double tau = -ph.v0 / ph.a0;
                            if (tau > 0.0 && tau < ph.dt) {
                                const double s_ex = ph.s0 + ph.v0 * tau + 0.5 * ph.a0 * tau * tau;
                                if (!pos_ok(s_ex)) return false;
                            }
                        }
                    } else {
                        const double disc = ph.a0 * ph.a0 - 2.0 * ph.j * ph.v0;
                        if (disc >= 0.0) {
                            const double r = std::sqrt(disc);
                            for (const double sgn_r : {-1.0, 1.0}) {
                                const double tau = (-ph.a0 + sgn_r * r) / ph.j;
                                if (tau > 0.0 && tau < ph.dt) {
                                    const double s_ex = ph.s0 + tau * (ph.v0 + tau * (0.5 * ph.a0 + (ph.j / 6.0) * tau));
                                    if (!pos_ok(s_ex)) return false;
                                }
                            }
                        }
                    }
                }
                return true;
            };

            auto min_knot_gap = [](const SCurveBrakeProfile& p,
                                   const std::vector<double>& existing) -> double {
                double gap = std::numeric_limits<double>::infinity();
                for (int pi = 0; pi < p.num_phases; ++pi) {
                    const auto& ph = p.phases[static_cast<size_t>(pi)];
                    gap = std::min(gap, ph.dt);
                    const double te = ph.t0 + ph.dt;
                    for (double ex : existing) {
                        const double d = std::abs(te - ex);
                        // Exact ties (<= 1e-12, e.g. identical symmetric joints) share one knot cleanly.
                        if (d > 1e-12) {
                            gap = std::min(gap, d);
                        }
                    }
                }
                return gap;
            };

            // Prioritize joints with tight velocity headroom while accelerating (v*a > 0) so
            // joints with abundant headroom absorb any slight jerk reduction needed for knot separation.
            std::vector<int> active_joints;
            active_joints.reserve(static_cast<size_t>(J));
            for (int j = 0; j < J; ++j) {
                if (!mask[static_cast<size_t>(j)]) continue;
                if (std::abs(req.dq_now(j)) <= 1e-12 && std::abs(a0_vec(j)) <= 1e-12) continue;
                active_joints.push_back(j);
            }
            std::sort(active_joints.begin(), active_joints.end(), [&](int a, int b) {
                auto headroom = [&](int idx) -> double {
                    const double vj = req.dq_now(idx);
                    const double aj = a0_vec(idx);
                    const double vm = std::isfinite(vmax(idx)) ? std::max(1e-6, vmax(idx)) : 1e6;
                    const double frac = std::max(0.0, (vm - std::abs(vj)) / vm);
                    return (vj * aj > 0.0) ? frac : (2.0 + frac);
                };
                return headroom(a) < headroom(b);
            });

            std::vector<SCurveBrakeProfile> profs(static_cast<size_t>(J));
            std::vector<double> accepted_knots;
            accepted_knots.reserve(static_cast<size_t>(4 * J + 1));
            accepted_knots.push_back(0.0);
            std::vector<double> knot_times;
            double t_max = 0.0;

            static constexpr double kScaleFactors[] = {
                0.985, 0.97, 0.955, 0.94, 0.92, 0.90, 0.875, 0.85,
                0.82, 0.78, 0.74, 0.70, 0.65, 0.60, 0.55, 0.50,
                0.44, 0.38, 0.32, 0.25, 0.18, 0.12
            };

            for (const int j : active_joints) {
                const double vj = req.dq_now(j);
                const double aj = a0_vec(j);
                const double a_base = std::isfinite(amax(j)) ? amax(j) : std::max(100.0 * std::max(1.0, std::abs(vj)), 100.0);
                const double j_base = std::isfinite(jmax(j)) ? jmax(j) : std::max(100.0 * a_base, 1000.0);
                double a_lim = std::max(std::abs(aj), a_base * limit_scale);
                double j_lim = j_base * limit_scale;

                SCurveBrakeProfile p_best = solve_scalar_scurve_brake_to_rest(vj, aj, a_lim, j_lim);
                bool best_ok = within_joint_limits(j, p_best, a_base);
                if (!best_ok && limit_scale < 1.0) {
                    const double a_full = std::max(std::abs(aj), a_base);
                    const auto p_full = solve_scalar_scurve_brake_to_rest(vj, aj, a_full, j_base);
                    if (within_joint_limits(j, p_full, a_base)) {
                        a_lim = a_full;
                        j_lim = j_base;
                        p_best = p_full;
                        best_ok = true;
                    }
                }
                double best_gap = min_knot_gap(p_best, accepted_knots);

                auto consider = [&](double a_try, double j_try) -> bool {
                    if (!std::isfinite(a_try) || !std::isfinite(j_try) ||
                        a_try <= 0.0 || j_try <= 0.0 || j_try > j_base * (1.0 + 1e-12)) {
                        return false;
                    }
                    const double a_eff_try = std::max(std::abs(aj), std::min(a_try, a_base));
                    const auto p_try = solve_scalar_scurve_brake_to_rest(vj, aj, a_eff_try, j_try);
                    if (!within_joint_limits(j, p_try, a_base)) return false;
                    const double g = min_knot_gap(p_try, accepted_knots);
                    if (!best_ok || g > best_gap) {
                        p_best = p_try;
                        best_gap = g;
                        best_ok = true;
                    }
                    return g >= h_min;
                };

                // Soften jerk for sub-millisecond near-rest residuals so quintic 1/h^3 stays well-conditioned.
                const double t_soft_target = std::max(4e-3, 6.0 * h_min);
                if (p_best.total_duration > 0.0 && p_best.total_duration < t_soft_target &&
                    std::abs(vj) < 1e-2 && std::abs(aj) < 5e-2) {
                    const double ratio = p_best.total_duration / t_soft_target;
                    const double j_soft_base = std::max(
                        1e-6, (std::abs(aj) <= 1e-12) ? (j_lim * ratio * ratio) : (j_lim * ratio));
                    for (const double m : {1.0, 0.7, 0.45, 0.25, 0.1}) {
                        if (consider(a_lim, j_soft_base * m)) break;
                    }
                }

                if (!best_ok || best_gap < h_min) {
                    bool resolved = false;
                    double internal_min_dt = std::numeric_limits<double>::infinity();
                    for (int pi = 0; pi < p_best.num_phases; ++pi) {
                        internal_min_dt = std::min(internal_min_dt, p_best.phases[static_cast<size_t>(pi)].dt);
                    }
                    // 1) Internal tiny-phase fixes (only when this joint itself has a sub-h_min phase):
                    //    - Exact single-phase deceleration near v = 0.5 * a^2 / j.
                    //    - Clip a_lim to |a0| when |a0| sits right below a_lim.
                    if (internal_min_dt < h_min) {
                        if (vj * aj < 0.0 && std::abs(vj) > 1e-12) {
                            const double j_exact = 0.5 * aj * aj / std::abs(vj);
                            if (j_exact > 1e-9 && j_exact <= j_lim * (1.0 - 1e-12)) {
                                resolved = consider(a_lim, j_exact);
                            }
                        }
                        if (!resolved && std::abs(aj) > 1e-9 && std::abs(aj) < a_lim &&
                            (a_lim - std::abs(aj)) / std::max(1e-9, j_lim) < 2.0 * h_min) {
                            resolved = consider(std::abs(aj), j_lim);
                        }
                    }
                    // 2) Conservatively scale jerk down first (minimal stopping-time impact) to separate
                    //    phase knots >= h_min while preserving full acceleration capability.
                    if (!resolved) {
                        for (const double f : kScaleFactors) {
                            if (consider(a_lim, j_lim * f)) {
                                resolved = true;
                                break;
                            }
                        }
                    }
                    // 3) Fallback: also scale a_lim if an acceleration-saturation plateau caused the conflict.
                    if (!resolved && std::abs(aj) < a_lim) {
                        for (const double f : kScaleFactors) {
                            if (consider(a_lim * f, j_lim * f)) {
                                resolved = true;
                                break;
                            }
                        }
                    }
                }

                profs[static_cast<size_t>(j)] = p_best;
                t_max = std::max(t_max, p_best.total_duration);
                for (int pi = 0; pi < p_best.num_phases; ++pi) {
                    const double te = p_best.phases[static_cast<size_t>(pi)].t0 +
                                      p_best.phases[static_cast<size_t>(pi)].dt;
                    accepted_knots.push_back(te);
                    knot_times.push_back(te);
                }
            }

            const double eps_merge = std::min(3e-5, 0.5 * h_min);
            const auto ts = dedup_times(knot_times, t_max, eps_merge);
            const int M = static_cast<int>(ts.size());
            TrajectoryNative traj;
            traj.spline_order = 5;
            traj.times.resize(M);
            traj.positions.resize(M, J);
            traj.velocities = RowMatrixXd::Zero(M, J);
            traj.accelerations = RowMatrixXd::Zero(M, J);
            for (int k = 0; k < M; ++k) {
                const double tk = ts[static_cast<size_t>(k)];
                traj.times(k) = tk;
                for (int j = 0; j < J; ++j) {
                    const auto& p = profs[static_cast<size_t>(j)];
                    if (p.num_phases <= 0) {
                        traj.positions(k, j) = req.q_now(j);
                        traj.velocities(k, j) = 0.0;
                        traj.accelerations(k, j) = 0.0;
                    } else {
                        const auto st = p.eval_at_t(tk);
                        traj.positions(k, j) = req.q_now(j) + st.s;
                        traj.velocities(k, j) = st.v;
                        traj.accelerations(k, j) = st.a;
                    }
                }
            }
            traj.positions.row(0) = req.q_now.transpose();
            traj.velocities.row(0) = req.dq_now.transpose();
            traj.accelerations.row(0) = a0_vec.transpose();
            traj.velocities.row(M - 1).setZero();
            traj.accelerations.row(M - 1).setZero();
            return traj;
        };

        // Candidate 1: near-minimum-time knot-separated 3rd-order S-curve braking with 1% headroom.
        candidates.emplace_back("certified_brake_order5", build_per_joint_order5(0.99));
        // Candidate 2: gentler 90% margin for alternative clearance / tighter conditioning.
        candidates.emplace_back("certified_brake_order5", build_per_joint_order5(0.90));
        // Candidate 3: conservative 65% safety net so even any un-separable merged knot stays within jmax.
        candidates.emplace_back("certified_brake_order5", build_per_joint_order5(0.65));

        // Candidate 4: synchronized straight-line 3rd-order S-curve along dq_now when a0 is collinear.
        const double v_norm = req.dq_now.norm();
        if (v_norm > 1e-12) {
            const Eigen::VectorXd u = req.dq_now / v_norm;
            const double a_proj = a0_vec.dot(u);
            const Eigen::VectorXd a_perp = a0_vec - a_proj * u;
            if (a_perp.lpNorm<Eigen::Infinity>() <= 1e-8) {
                double a_s_max = std::numeric_limits<double>::infinity();
                double j_s_max = std::numeric_limits<double>::infinity();
                for (int j = 0; j < J; ++j) {
                    const double uj = std::abs(u(j));
                    if (uj <= 1e-12) continue;
                    if (std::isfinite(amax(j))) a_s_max = std::min(a_s_max, amax(j) / uj);
                    if (std::isfinite(jmax(j))) j_s_max = std::min(j_s_max, jmax(j) / uj);
                }
                if (!std::isfinite(a_s_max)) a_s_max = std::max(100.0 * std::max(1.0, v_norm), 100.0);
                if (!std::isfinite(j_s_max)) j_s_max = std::max(100.0 * a_s_max, 1000.0);
                const double a_lim = std::max(std::abs(a_proj), a_s_max * 0.99);
                const auto p_sync = solve_scalar_scurve_brake_to_rest(v_norm, a_proj, a_lim, j_s_max * 0.99);
                if (p_sync.num_phases > 0 && p_sync.total_duration > 0.0) {
                    std::vector<double> kt;
                    for (int pi = 0; pi < p_sync.num_phases; ++pi) {
                        kt.push_back(p_sync.phases[static_cast<size_t>(pi)].t0 +
                                     p_sync.phases[static_cast<size_t>(pi)].dt);
                    }
                    const auto ts = dedup_times(kt, p_sync.total_duration, 3e-5);
                    const int M = static_cast<int>(ts.size());
                    TrajectoryNative traj;
                    traj.spline_order = 5;
                    traj.times.resize(M);
                    traj.positions.resize(M, J);
                    traj.velocities = RowMatrixXd::Zero(M, J);
                    traj.accelerations = RowMatrixXd::Zero(M, J);
                    for (int k = 0; k < M; ++k) {
                        const double tk = ts[static_cast<size_t>(k)];
                        traj.times(k) = tk;
                        const auto st = p_sync.eval_at_t(tk);
                        traj.positions.row(k) = (req.q_now + st.s * u).transpose();
                        traj.velocities.row(k) = (st.v * u).transpose();
                        traj.accelerations.row(k) = (st.a * u).transpose();
                    }
                    traj.positions.row(0) = req.q_now.transpose();
                    traj.velocities.row(0) = req.dq_now.transpose();
                    traj.accelerations.row(0) = a0_vec.transpose();
                    traj.velocities.row(M - 1).setZero();
                    traj.accelerations.row(M - 1).setZero();
                    candidates.emplace_back("certified_brake_order5", std::move(traj));
                }
            }
        }
    }

    res.diagnostics.retime_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_gen0).count();

    std::vector<double> samples, frames;
    std::vector<int64_t> screen_rows, screen_pairs, viol_rows, viol_pairs;
    std::string last_reason;
    double accum_val_ms = 0.0;

    for (auto& [label, cand] : candidates) {
        if (is_cancelled()) return finish_cancelled();
        if (deadline_exceeded()) return finish_timeout();

        const auto tv0 = Clock::now();
        auto vres = planner_detail::validate_trajectory_atomic(
            snap, cand, cfg, vmax, amax, jmax, lo, hi, mc_ptr,
            samples, frames, screen_rows, screen_pairs, viol_rows, viol_pairs, cancel_flag);
        accum_val_ms += std::chrono::duration<double, std::milli>(Clock::now() - tv0).count();
        res.diagnostics.strict_ccd = vres.strict_ccd;
        if (vres.cancelled || is_cancelled()) return finish_cancelled();
        if (deadline_exceeded()) return finish_timeout();

        if (vres.ok) {
            if ((cand.positions.row(0).transpose() - req.q_now).lpNorm<Eigen::Infinity>() > 1e-8 ||
                (cand.velocities.row(0).transpose() - req.dq_now).lpNorm<Eigen::Infinity>() > 1e-8 ||
                (req.has_ddq_now &&
                 (cand.accelerations.row(0).transpose() - req.ddq_now).lpNorm<Eigen::Infinity>() > 1e-8)) {
                vres.ok = false;
                vres.reason = "braking trajectory failed to preserve start boundary";
            }
        }
        if (vres.ok) {
            const int last = cand.num_waypoints() - 1;
            if (cand.velocities.row(last).lpNorm<Eigen::Infinity>() > 1e-6 ||
                (cfg.spline_order == 5 &&
                 cand.accelerations.row(last).lpNorm<Eigen::Infinity>() > 1e-5)) {
                vres.ok = false;
                vres.reason = "braking trajectory failed to reach stationary rest";
            }
        }
        if (vres.ok) {
            const LockedJointCheckResult lchk = check_locked_joints_continuous(
                cand, mask, &req.q_now, &snap.kin.joint_names());
            if (!lchk.ok) {
                vres.ok = false;
                vres.reason = "braking trajectory failed: " + lchk.reason;
            }
        }

        if (vres.ok) {
            res.success = true;
            const int M = cand.num_waypoints();
            res.waypoint_indices.resize(static_cast<size_t>(M));
            for (int k = 0; k < M; ++k) res.waypoint_indices[static_cast<size_t>(k)] = k;
            res.trajectory = std::move(cand);
            res.diagnostics.validate_ms = accum_val_ms;
            res.diagnostics.total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
            res.diagnostics.retimer_solve_path = label;
            res.diagnostics.retimer_used_fallback = false;
            res.diagnostics.retimer_fallback_reason.clear();
            return res;
        }
        last_reason = vres.reason;
    }

    res.success = false;
    res.diagnostics.validate_ms = accum_val_ms;
    res.diagnostics.total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
    res.reason = last_reason.empty()
        ? "safe braking certification failed"
        : ("safe braking certification failed: " + last_reason);
    return res;
}

CandidateBatchResultNative MotionPlannerNative::verify_and_finalize_item(
    const WorldSnapshot& snap,
    const CandidateBatchItemNative& item,
    bool cpu_fallback_on_fail) {
    using Clock = std::chrono::steady_clock;
    const auto t_ver0 = Clock::now();
    CandidateBatchResultNative out;
    out.plan.world_version = snap.version;

    const auto& req = item.request;
    const auto& cfg = req.config;
    const int J = snap.kin.num_joints();
    const int B = snap.kin.num_bodies();
    const bool has_start_bc = req.has_start_velocity || req.has_start_acceleration;
    validate_toppra_config(cfg, has_start_bc);
    const int fixed_start = has_start_bc ? 1 : (cfg.stop_at_endpoints ? 2 : 1);
    const int fixed_end = cfg.stop_at_endpoints ? 2 : 1;
    if (cfg.spline_order != 3 && cfg.spline_order != 5) {
        throw std::invalid_argument("spline_order must be 3 (cubic) or 5 (quintic)");
    }
    if (cfg.waypoints < fixed_start + fixed_end) {
        throw std::invalid_argument("waypoints must be >= fixed_start + fixed_end");
    }
    const auto mask = resolve_mask(snap, req.active_mask.empty() ? nullptr : &req.active_mask);
    const Eigen::VectorXd* v0_ptr = req.has_start_velocity ? &req.start_velocity : nullptr;
    const Eigen::VectorXd* a0_ptr = req.has_start_acceleration ? &req.start_acceleration : nullptr;
    const std::vector<PoseConstraintSpec>* mc_ptr =
        req.manifold_constraints.empty() ? nullptr : &req.manifold_constraints;
    if (mc_ptr != nullptr) {
        manifold_detail::validate_manifold_specs(snap, *mc_ptr);
    }

    const std::string bc_err = validate_start_boundary(snap, cfg, mask, v0_ptr, a0_ptr);
    if (!bc_err.empty()) {
        out.verify_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_ver0).count();
        out.plan.reason = bc_err;
        out.plan.diagnostics.validate_ms = out.verify_ms;
        out.plan.diagnostics.total_ms = out.verify_ms;
        return out;
    }

    const Eigen::VectorXd start_lock_ref = req.start_is_pose
        ? (req.has_start_seed ? req.start_seed : snap.kin.initial_q())
        : req.start_q;

    std::vector<Vec3> bpos(static_cast<size_t>(B));
    std::vector<Mat3> brot(static_cast<size_t>(B));
    Eigen::VectorXd r_tmp;

    auto check_pose_list = [&](const double* q_row, const std::vector<PoseConstraintSpec>& specs) -> bool {
        snap.kin.fk_single(q_row, bpos.data(), brot.data());
        for (const auto& cs : specs) {
            if (!snap.kin.eval_pose_constraint(cs, bpos.data(), brot.data(), nullptr, nullptr, r_tmp, nullptr)) {
                return false;
            }
        }
        return true;
    };

    // At large unwrapped coordinates a single fp32 ULP can exceed 1e-4.
    // Only accept that extra rounding for joints restored exactly before retiming.
    auto matches_boundary = [](double actual, double expected, double tolerance) {
        return std::abs(actual - expected) <= tolerance || actual == static_cast<float>(expected);
    };

    auto check_request_on_knots = [&](const RowMatrixXd& knots, const std::vector<int>& wp_map,
                                      int goal_index, std::string& err) -> bool {
        const int K_rows = static_cast<int>(knots.rows());
        if (K_rows < 2 || knots.cols() != J || !knots.allFinite()) {
            err = "candidate trajectory has invalid shape or non-finite values";
            return false;
        }
        if (static_cast<int>(wp_map.size()) != cfg.waypoints) {
            err = "waypoint_indices size mismatch";
            return false;
        }
        // 1. Start endpoint.
        if (!req.start_is_pose) {
            if (req.start_q.size() != J) {
                err = "request.start size must match num_joints";
                return false;
            }
            for (int j = 0; j < J; ++j) {
                if (!matches_boundary(knots(0, j), req.start_q(j), 1e-4)) {
                    err = "candidate start configuration does not match request.start";
                    return false;
                }
            }
        } else {
            if (!check_pose_list(knots.data(), req.start_poses) ||
                (mc_ptr != nullptr && !check_pose_list(knots.data(), *mc_ptr))) {
                err = "candidate start pose violates request.start pose constraints";
                return false;
            }
        }
        // 2. Locked inactive joints across all knots.
        for (int j = 0; j < J; ++j) {
            if (mask[static_cast<size_t>(j)]) continue;
            const double ref_j = start_lock_ref(j);
            for (int t = 0; t < K_rows; ++t) {
                if (!matches_boundary(knots(t, j), ref_j, 1e-5)) {
                    err = "locked joint moved out of active PlanningGroup at knot " + std::to_string(t);
                    return false;
                }
            }
        }
        // 3. Goal endpoint for the selected goal_index.
        const double* last_row = knots.data() + static_cast<size_t>(K_rows - 1) * static_cast<size_t>(J);
        if (!req.goal_is_pose) {
            if (goal_index < 0 || goal_index >= static_cast<int>(req.goal_qs.size())) {
                err = "candidate goal_index out of range";
                return false;
            }
            const auto& goal = req.goal_qs[static_cast<size_t>(goal_index)];
            for (int j = 0; j < J; ++j) {
                const double expected = mask[static_cast<size_t>(j)] ? goal(j) : start_lock_ref(j);
                if (!matches_boundary(last_row[j], expected, 1e-4)) {
                    err = "candidate goal configuration does not match request.goal";
                    return false;
                }
            }
        } else {
            if (goal_index < 0 || goal_index >= static_cast<int>(req.goal_pose_sets.size())) {
                err = "candidate goal_index out of range";
                return false;
            }
            if (!check_pose_list(last_row, req.goal_pose_sets[static_cast<size_t>(goal_index)]) ||
                (mc_ptr != nullptr && !check_pose_list(last_row, *mc_ptr))) {
                err = "candidate goal pose violates request.goal pose constraints";
                return false;
            }
        }
        // 4. Waypoint joint_targets via wp_map.
        for (const auto& [idx, tgt] : req.joint_targets) {
            if (idx < 0 || idx >= static_cast<int>(wp_map.size())) {
                err = "joint_target waypoint index out of range";
                return false;
            }
            const int mapped = wp_map[static_cast<size_t>(idx)];
            if (mapped < 0 || mapped >= K_rows) {
                err = "mapped waypoint index out of range";
                return false;
            }
            if ((knots.row(mapped).transpose() - tgt).lpNorm<Eigen::Infinity>() > 1e-4) {
                err = "joint position tolerance at waypoint " + std::to_string(idx);
                return false;
            }
        }
        // 5. Waypoint & path pose_constraints via wp_map.
        for (const auto& [idx, specs] : req.pose_constraints) {
            if (idx < 0 || idx >= static_cast<int>(wp_map.size())) {
                err = "pose_constraint waypoint index out of range";
                return false;
            }
            const int mapped = wp_map[static_cast<size_t>(idx)];
            if (mapped < 0 || mapped >= K_rows) {
                err = "mapped waypoint index out of range";
                return false;
            }
            if (!check_pose_list(knots.data() + static_cast<size_t>(mapped) * static_cast<size_t>(J), specs)) {
                err = "pose tolerance at waypoint " + std::to_string(idx);
                return false;
            }
        }
        return true;
    };

    std::vector<int> id_map(static_cast<size_t>(cfg.waypoints));
    for (int k = 0; k < cfg.waypoints; ++k) id_map[static_cast<size_t>(k)] = k;

    std::string last_reason = item.candidates.empty() ? "no GPU candidates provided" : "";
    double accum_retime_ms = 0.0;
    for (int c_idx = 0; c_idx < static_cast<int>(item.candidates.size()); ++c_idx) {
        const auto& cand = item.candidates[static_cast<size_t>(c_idx)];
        if (cand.positions.rows() != cfg.waypoints || cand.positions.cols() != J) {
            last_reason = "candidate waypoint count does not match request.config.waypoints";
            continue;
        }
        std::string pre_err;
        if (!check_request_on_knots(cand.positions, id_map, cand.goal_index, pre_err)) {
            last_reason = std::move(pre_err);
            continue;
        }
        // GPU knots are fp32. Restore the requested fp64 boundaries before
        // checking joint limits, clearance and the actual Hermite segments.
        RowMatrixXd positions = cand.positions;
        if (!req.start_is_pose) {
            // Preserve repeated knots of a stationary prefix after the fp32 round trip.
            for (int t = 0; t < positions.rows() - 1 && cand.positions.row(t) == cand.positions.row(0); ++t) {
                positions.row(t) = req.start_q.transpose();
            }
        }
        if (!req.goal_is_pose) {
            const auto& goal = req.goal_qs[static_cast<size_t>(cand.goal_index)];
            const int last = cfg.waypoints - 1;
            for (int t = last; t > 0 && cand.positions.row(t) == cand.positions.row(last); --t) {
                positions.row(t) = goal.transpose();
            }
        }
        for (int j = 0; j < J; ++j) {
            if (!mask[static_cast<size_t>(j)]) positions.col(j).setConstant(start_lock_ref(j));
        }
        last_reason = validate_endpoints(snap, positions.row(0).transpose(), positions.bottomRows(1).transpose(),
                                         cfg, fixed_start, fixed_end, req.manifold_constraints);
        if (!last_reason.empty()) continue;
        FinalizeResultNative fin = finalize_trajectory(snap, positions, cfg, mc_ptr, &mask, v0_ptr, a0_ptr);
        accum_retime_ms += fin.retime_ms;
        if (!fin.success) {
            last_reason = std::move(fin.reason);
            continue;
        }
        std::string post_err;
        if (!check_request_on_knots(fin.trajectory.positions, fin.waypoint_indices, cand.goal_index, post_err)) {
            last_reason = std::move(post_err);
            continue;
        }
        // Verify locked joints remain stationary (zero velocity & acceleration) along the retimed spline.
        bool lock_deriv_ok = true;
        const int K_fin = fin.trajectory.num_waypoints();
        for (int j = 0; j < J && lock_deriv_ok; ++j) {
            if (mask[static_cast<size_t>(j)]) continue;
            for (int t = 0; t < K_fin; ++t) {
                if (std::abs(fin.trajectory.velocities(t, j)) > 1e-6 ||
                    std::abs(fin.trajectory.accelerations(t, j)) > 1e-6) {
                    lock_deriv_ok = false;
                    last_reason = "locked joint has non-zero velocity or acceleration on retimed spline";
                    break;
                }
            }
        }
        if (!lock_deriv_ok) continue;
        if (cfg.stop_at_endpoints) {
            if (fin.trajectory.velocities.row(K_fin - 1).lpNorm<Eigen::Infinity>() > 1e-6 ||
                (!has_start_bc && fin.trajectory.velocities.row(0).lpNorm<Eigen::Infinity>() > 1e-6)) {
                last_reason = "retimed trajectory failed stop_at_endpoints velocity check";
                continue;
            }
        }

        out.accepted_candidate_index = c_idx;
        out.verify_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_ver0).count();
        out.plan.success = true;
        out.plan.trajectory = std::move(fin.trajectory);
        out.plan.waypoint_indices = std::move(fin.waypoint_indices);
        out.plan.goal_index = cand.goal_index;
        out.plan.world_version = snap.version;
        if (cand.has_initial_positions) {
            out.plan.has_initial_positions = true;
            out.plan.initial_positions = cand.initial_positions;
        } else {
            out.plan.has_initial_positions = true;
            out.plan.initial_positions = cand.positions;
        }
        out.plan.diagnostics.retime_ms = accum_retime_ms;
        out.plan.diagnostics.validate_ms = std::max(0.0, out.verify_ms - accum_retime_ms);
        out.plan.diagnostics.strict_ccd = fin.strict_ccd;
        out.plan.diagnostics.retimer_solve_path = fin.retimer_solve_path;
        out.plan.diagnostics.retimer_used_fallback = fin.retimer_used_fallback;
        out.plan.diagnostics.retimer_fallback_reason = fin.retimer_fallback_reason;
        out.plan.diagnostics.total_ms = out.verify_ms;
        out.plan.diagnostics.seed_strategy = cand.seed_strategy.empty() ? "gpu_lbfgs" : cand.seed_strategy;
        return out;
    }

    out.verify_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_ver0).count();
    if (cpu_fallback_on_fail) {
        const auto t_fb0 = Clock::now();
        PlanResultNative fb = plan_on_snapshot(snap, req);
        out.fallback_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_fb0).count();
        out.used_cpu_fallback = true;
        if (fb.success) {
            fb.diagnostics.seed_strategy = "gpu_fallback_cpu:" + fb.diagnostics.seed_strategy;
        }
        fb.diagnostics.validate_ms += out.verify_ms;
        fb.diagnostics.total_ms = out.verify_ms + out.fallback_ms;
        out.plan = std::move(fb);
        return out;
    }

    out.plan.success = false;
    out.plan.reason = last_reason.empty() ? "all GPU candidates failed C++ verification" : last_reason;
    out.plan.world_version = snap.version;
    if (!item.candidates.empty()) {
        const auto& first = item.candidates.front();
        out.plan.has_initial_positions = true;
        out.plan.initial_positions = first.has_initial_positions ? first.initial_positions : first.positions;
        out.plan.goal_index = first.goal_index;
    }
    out.plan.diagnostics.retime_ms = accum_retime_ms;
    out.plan.diagnostics.validate_ms = std::max(0.0, out.verify_ms - accum_retime_ms);
    out.plan.diagnostics.total_ms = out.verify_ms;
    out.plan.diagnostics.seed_strategy =
        item.candidates.empty() ? "gpu_lbfgs" : item.candidates.front().seed_strategy;
    return out;
}

std::size_t gobot_planning_plan_result_size() noexcept {
    return sizeof(PlanResultNative);
}

std::size_t gobot_planning_plan_result_align() noexcept {
    return alignof(PlanResultNative);
}

}  // namespace gobot::planning
