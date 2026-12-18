// Optional upstream C++ TOPP-RA (MIT, hungpham2511/toppra@8a2a9252, Eigen + Seidel) retiming backend.
// Compiled into gobot_planning so TOPP-RA headers stay strictly private to libgobot_planning.so.

#include "planning_retime.hpp"
#include "planning_scurve.hpp"
#include "planning_spline.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef GOBOT_PLANNING_HAS_TOPPRA
#include <toppra/algorithm/toppra.hpp>
#include <toppra/constraint/linear_joint_acceleration.hpp>
#include <toppra/constraint/linear_joint_velocity.hpp>
#include <toppra/geometric_path/piecewise_poly_path.hpp>
#include <toppra/parametrizer/const_accel.hpp>
#include <toppra/toppra.hpp>
#endif

namespace gobot::planning {

#ifdef GOBOT_PLANNING_HAS_TOPPRA
namespace {

struct SubPathResult {
    TrajectoryNative traj;
    std::vector<int> local_dedup_to_row;
    std::vector<int> seg_to_input_seg;
};

// Exact analytic 7-phase S-curve fast path for monotone collinear sub-paths when spline_order == 5
// and at least one active joint carries a finite jerk limit. Because each phase has constant jerk
// (degree 3), emitting phase switch points alongside original waypoints yields zero approximation
// error inside TrajectoryNative(spline_order=5) (c4 == c5 == 0) and exact Bernstein certification.
bool try_solve_collinear_scurve_subpath(
    const std::vector<Eigen::VectorXd>& dedup_q,
    const std::vector<double>& dedup_scale,
    const std::vector<int>& dedup_seg_to_input_seg,
    int sub_start,
    int sub_end,
    const Eigen::VectorXd& velocity_limits,
    const Eigen::VectorXd& acceleration_limits,
    const Eigen::VectorXd& safe_jmax,
    SubPathResult& out) {
    const int m = sub_end - sub_start + 1;
    if (m < 2) return false;
    const int J = static_cast<int>(dedup_q[0].size());

    // Never bypass explicit partial interior velocity damping.
    for (int i = 1; i < m - 1; ++i) {
        if (dedup_scale[static_cast<size_t>(sub_start + i)] < 1.0 - 1e-12) {
            return false;
        }
    }

    const Eigen::VectorXd& q0 = dedup_q[static_cast<size_t>(sub_start)];
    const Eigen::VectorXd& q_end = dedup_q[static_cast<size_t>(sub_end)];
    const Eigen::VectorXd delta = q_end - q0;
    const double total_dist = delta.norm();
    if (!std::isfinite(total_dist) || total_dist <= 1e-12) {
        return false;
    }
    const Eigen::VectorXd dir = delta / total_dist;

    // Verify all interior waypoints lie on the line segment [q0, q_end] in strictly monotone order.
    const double col_tol = 1e-11 * std::max(1.0, total_dist);
    std::vector<double> wp_s(static_cast<size_t>(m), 0.0);
    wp_s[0] = 0.0;
    wp_s[static_cast<size_t>(m - 1)] = total_dist;
    for (int i = 1; i < m - 1; ++i) {
        const Eigen::VectorXd diff = dedup_q[static_cast<size_t>(sub_start + i)] - q0;
        const double s_i = diff.dot(dir);
        if (s_i <= wp_s[static_cast<size_t>(i - 1)] + 1e-12 || s_i >= total_dist - 1e-12) {
            return false;
        }
        const Eigen::VectorXd perp = diff - s_i * dir;
        if (perp.lpNorm<Eigen::Infinity>() > col_tol) {
            return false;
        }
        wp_s[static_cast<size_t>(i)] = s_i;
    }

    // Compute exact effective scalar path limits along unit direction `dir`.
    double v_eff = std::numeric_limits<double>::infinity();
    double a_eff = std::numeric_limits<double>::infinity();
    double j_eff = std::numeric_limits<double>::infinity();
    for (int j = 0; j < J; ++j) {
        const double uj = std::abs(dir(j));
        if (uj <= 1e-12) continue;
        if (std::isfinite(velocity_limits(j))) v_eff = std::min(v_eff, velocity_limits(j) / uj);
        if (std::isfinite(acceleration_limits(j))) a_eff = std::min(a_eff, acceleration_limits(j) / uj);
        if (std::isfinite(safe_jmax(j))) j_eff = std::min(j_eff, safe_jmax(j) / uj);
    }
    if (!std::isfinite(j_eff) || j_eff <= 0.0) {
        // No active joint has a finite jerk limit; fall back to standard 2nd-order TOPP-RA.
        return false;
    }

    const SCurveProfile prof = solve_scalar_scurve_rest_to_rest(total_dist, v_eff, a_eff, j_eff);
    if (prof.num_phases <= 0 || !std::isfinite(prof.total_duration) || prof.total_duration <= 0.0) {
        return false;
    }

    struct MergedKnot {
        double t = 0.0;
        double s = 0.0;
        double v = 0.0;
        double a = 0.0;
        int dedup_idx = -1;  // 0..m-1 if this knot corresponds to an original waypoint
        int local_seg = 0;   // local dedup sub-segment k owning [s, next_s]
        int input_seg = 0;   // input segment owning [s, next_s]
    };

    std::vector<MergedKnot> knots;
    knots.reserve(static_cast<size_t>(m + prof.num_phases + 2));

    // Add all original deduplicated waypoints first so waypoint_indices stays exact.
    std::vector<double> wp_t(static_cast<size_t>(m), 0.0);
    for (int i = 0; i < m; ++i) {
        SCurveState st;
        if (i == 0) {
            st = {0.0, 0.0, 0.0, 0.0};
        } else if (i == m - 1) {
            st = {prof.total_duration, total_dist, 0.0, 0.0};
        } else {
            st = prof.eval_at_s(wp_s[static_cast<size_t>(i)]);
        }
        wp_t[static_cast<size_t>(i)] = st.t;
        const int seg_k = (i < m - 1) ? i : (m - 2);
        knots.push_back({
            st.t, st.s, st.v, st.a, i, seg_k,
            dedup_seg_to_input_seg[static_cast<size_t>(sub_start + seg_k)],
        });
    }

    // Add interior phase-switch knots not nearly coincident with an existing waypoint knot.
    // The merge tolerance balances 1-ULP quintic jerk cancellation (~eps*pos_scale/(j*dt^3)) against
    // the small perturbation of spanning a switch within a much wider waypoint segment (~dt/H).
    const double pos_scale = std::max({1.0, q0.lpNorm<Eigen::Infinity>(), q_end.lpNorm<Eigen::Infinity>()});
    const double s_merge_tol = 1e-12 * std::max(1.0, total_dist);
    for (int p = 0; p + 1 < prof.num_phases; ++p) {
        const auto& ph = prof.phases[static_cast<size_t>(p)];
        const double t_sw = ph.t0 + ph.dt;
        const double s_sw = ph.s1;
        // Locate owning original sub-segment k where wp_s[k] <= s_sw < wp_s[k+1].
        int seg_k = 0;
        for (int k = 0; k < m - 1; ++k) {
            if (s_sw < wp_s[static_cast<size_t>(k + 1)] || k == m - 2) {
                seg_k = k;
                break;
            }
        }
        const double seg_dt = std::max(wp_t[static_cast<size_t>(seg_k + 1)] - wp_t[static_cast<size_t>(seg_k)], 1e-12);
        const double t_merge_tol = std::clamp(
            std::pow(std::numeric_limits<double>::epsilon() * pos_scale * seg_dt / j_eff, 0.25),
            1e-9 * std::max(1.0, prof.total_duration),
            0.1 * seg_dt);
        if (t_sw <= t_merge_tol || t_sw >= prof.total_duration - t_merge_tol) continue;
        bool too_close = false;
        for (int i = 0; i < m; ++i) {
            if (std::abs(t_sw - wp_t[static_cast<size_t>(i)]) <= t_merge_tol ||
                std::abs(s_sw - wp_s[static_cast<size_t>(i)]) <= s_merge_tol) {
                too_close = true;
                break;
            }
        }
        if (too_close) continue;
        const SCurveState st = prof.eval_at_t(t_sw);
        knots.push_back({
            st.t, st.s, st.v, st.a, -1, seg_k,
            dedup_seg_to_input_seg[static_cast<size_t>(sub_start + seg_k)],
        });
    }

    std::sort(knots.begin(), knots.end(), [](const MergedKnot& a, const MergedKnot& b) {
        if (a.s != b.s) return a.s < b.s;
        return a.t < b.t;
    });

    const int K = static_cast<int>(knots.size());
    if (K < 2) return false;

    TrajectoryNative traj;
    traj.spline_order = 5;
    traj.has_dt = false;
    traj.dt = 0.0;
    traj.times = Eigen::VectorXd(K);
    traj.positions = RowMatrixXd(K, J);
    traj.velocities = RowMatrixXd(K, J);
    traj.accelerations = RowMatrixXd(K, J);

    out.local_dedup_to_row.assign(static_cast<size_t>(m), 0);
    out.seg_to_input_seg.resize(static_cast<size_t>(K - 1), 0);

    for (int i = 0; i < K; ++i) {
        const auto& kn = knots[static_cast<size_t>(i)];
        traj.times(i) = (i == 0) ? 0.0 : kn.t;
        if (kn.dedup_idx >= 0) {
            traj.positions.row(i) = dedup_q[static_cast<size_t>(sub_start + kn.dedup_idx)].transpose();
            out.local_dedup_to_row[static_cast<size_t>(kn.dedup_idx)] = i;
        } else {
            const int k0 = kn.local_seg;
            const double ds_seg = std::max(wp_s[static_cast<size_t>(k0 + 1)] - wp_s[static_cast<size_t>(k0)], 1e-18);
            const double frac = std::clamp((kn.s - wp_s[static_cast<size_t>(k0)]) / ds_seg, 0.0, 1.0);
            const Eigen::VectorXd& qa = dedup_q[static_cast<size_t>(sub_start + k0)];
            const Eigen::VectorXd& qb = dedup_q[static_cast<size_t>(sub_start + k0 + 1)];
            traj.positions.row(i) = ((1.0 - frac) * qa + frac * qb).transpose();
        }
        traj.velocities.row(i) = (kn.v * dir).transpose();
        traj.accelerations.row(i) = (kn.a * dir).transpose();
        if (i + 1 < K) {
            out.seg_to_input_seg[static_cast<size_t>(i)] = kn.input_seg;
        }
    }
    traj.velocities.row(0).setZero();
    traj.velocities.row(K - 1).setZero();
    traj.accelerations.row(0).setZero();
    traj.accelerations.row(K - 1).setZero();

    // Certified continuous bound check on the emitted quintic Hermite segments.
    // For exact S-curve phases (c4 == c5 == 0), alpha stays ~1.0 (tiny safety nudge only on FP roundoff).
    double r_v = 0.0;
    double r_a = 0.0;
    double r_j = 0.0;
    for (int k = 0; k < K - 1; ++k) {
        const double h = traj.times(k + 1) - traj.times(k);
        if (h <= 0.0) return false;
        for (int j = 0; j < J; ++j) {
            const auto pk = quintic_hermite_scalar_peaks(
                traj.positions(k, j), traj.velocities(k, j), traj.accelerations(k, j),
                traj.positions(k + 1, j), traj.velocities(k + 1, j), traj.accelerations(k + 1, j),
                h);
            if (std::isfinite(velocity_limits(j))) r_v = std::max(r_v, pk.max_vel / velocity_limits(j));
            if (std::isfinite(acceleration_limits(j))) r_a = std::max(r_a, pk.max_acc / acceleration_limits(j));
            if (std::isfinite(safe_jmax(j))) r_j = std::max(r_j, pk.max_jerk / safe_jmax(j));
        }
    }
    double alpha = std::max({1.0, r_v, std::sqrt(r_a), std::cbrt(r_j)});
    if (alpha > 1.0) {
        alpha *= (1.0 + 1e-7);
        const double inv_alpha = 1.0 / alpha;
        const double inv_alpha2 = inv_alpha * inv_alpha;
        traj.times *= alpha;
        traj.velocities *= inv_alpha;
        traj.accelerations *= inv_alpha2;
    }

    out.traj = std::move(traj);
    return true;
}

SubPathResult solve_toppra_subpath(
    const std::vector<Eigen::VectorXd>& dedup_q,
    const std::vector<double>& dedup_scale,
    const std::vector<int>& dedup_seg_to_input_seg,
    int sub_start,
    int sub_end,
    const Eigen::VectorXd& velocity_limits,
    const Eigen::VectorXd& acceleration_limits,
    const Eigen::VectorXd& safe_vmax,
    const Eigen::VectorXd& safe_amax,
    const Eigen::VectorXd& safe_jmax,
    int spline_order,
    double max_sdot_sq) {
    if (spline_order == 5) {
        SubPathResult scurve_out;
        if (try_solve_collinear_scurve_subpath(
                dedup_q, dedup_scale, dedup_seg_to_input_seg, sub_start, sub_end,
                velocity_limits, acceleration_limits, safe_jmax, scurve_out)) {
            return scurve_out;
        }
    }
    const int m = sub_end - sub_start + 1;
    const int J = static_cast<int>(dedup_q[0].size());

    toppra::Vectors q_sub(static_cast<size_t>(m));
    toppra::Vector s_sub(m);
    s_sub(0) = 0.0;
    q_sub[0] = dedup_q[static_cast<size_t>(sub_start)];
    for (int i = 1; i < m; ++i) {
        q_sub[static_cast<size_t>(i)] = dedup_q[static_cast<size_t>(sub_start + i)];
        const double ds = (q_sub[static_cast<size_t>(i)] - q_sub[static_cast<size_t>(i - 1)]).norm();
        s_sub(i) = s_sub(i - 1) + std::max(ds, 1e-12);
    }
    const double total_s = s_sub(m - 1);

    // Check if any interior knot in this sub-path has damping applied by finalize_trajectory.
    bool has_interior_damping = false;
    for (int i = 1; i < m - 1; ++i) {
        if (dedup_scale[static_cast<size_t>(sub_start + i)] < 1.0 - 1e-12) {
            has_interior_damping = true;
            break;
        }
    }

    toppra::GeometricPathPtr geom_path;
    if (!has_interior_damping) {
        toppra::BoundaryCondFull bc{toppra::BoundaryCond("natural"), toppra::BoundaryCond("natural")};
        geom_path = std::make_shared<toppra::PiecewisePolyPath>(
            toppra::PiecewisePolyPath::CubicSpline(q_sub, s_sub, bc));
    } else {
        // Shape-preserving / chord-weighted tangents scaled by knot_velocity_scales to pull
        // overshooting curves back toward collision-free straight chords.
        toppra::Vectors t_sub(static_cast<size_t>(m));
        std::vector<double> bp(static_cast<size_t>(m));
        for (int i = 0; i < m; ++i) bp[static_cast<size_t>(i)] = s_sub(i);

        t_sub[0] = (q_sub[1] - q_sub[0]) / (s_sub(1) - s_sub(0));
        t_sub[static_cast<size_t>(m - 1)] =
            (q_sub[static_cast<size_t>(m - 1)] - q_sub[static_cast<size_t>(m - 2)]) /
            (s_sub(m - 1) - s_sub(m - 2));
        for (int i = 1; i < m - 1; ++i) {
            const double ds_prev = s_sub(i) - s_sub(i - 1);
            const double ds_next = s_sub(i + 1) - s_sub(i);
            const Eigen::VectorXd d_prev = (q_sub[static_cast<size_t>(i)] - q_sub[static_cast<size_t>(i - 1)]) / ds_prev;
            const Eigen::VectorXd d_next = (q_sub[static_cast<size_t>(i + 1)] - q_sub[static_cast<size_t>(i)]) / ds_next;
            Eigen::VectorXd tang = (ds_next * d_prev + ds_prev * d_next) / (ds_prev + ds_next);
            tang *= dedup_scale[static_cast<size_t>(sub_start + i)];
            t_sub[static_cast<size_t>(i)] = std::move(tang);
        }
        geom_path = std::make_shared<toppra::PiecewisePolyPath>(
            toppra::PiecewisePolyPath::CubicHermiteSpline(q_sub, t_sub, bp));
    }

    // Construct a waypoint-aligned dense grid so every original waypoint lands on an exact gridpoint.
    const int target_n = (spline_order == 3)
        ? std::clamp(6 * (m - 1), 50, 84)
        : std::clamp(8 * (m - 1), 60, 120);
    std::vector<double> grid_vec;
    std::vector<int> grid_seg_input;
    std::vector<int> local_dedup_to_grid(static_cast<size_t>(m), 0);
    grid_vec.reserve(static_cast<size_t>(target_n + m + 8));
    grid_seg_input.reserve(static_cast<size_t>(target_n + m + 8));
    grid_vec.push_back(s_sub(0));

    for (int k = 0; k < m - 1; ++k) {
        const double s0 = s_sub(k);
        const double s1 = s_sub(k + 1);
        const double ds = s1 - s0;
        const int n_sub = std::clamp(
            static_cast<int>(std::round(static_cast<double>(target_n) * (ds / total_s))),
            2, 80);
        const int input_seg = dedup_seg_to_input_seg[static_cast<size_t>(sub_start + k)];
        for (int r = 1; r <= n_sub; ++r) {
            const double s_pt = (r == n_sub) ? s1 : (s0 + ds * (static_cast<double>(r) / static_cast<double>(n_sub)));
            grid_vec.push_back(s_pt);
            grid_seg_input.push_back(input_seg);
        }
        local_dedup_to_grid[static_cast<size_t>(k + 1)] = static_cast<int>(grid_vec.size()) - 1;
    }

    toppra::Vector gridpoints = Eigen::Map<const toppra::Vector>(grid_vec.data(), static_cast<Eigen::Index>(grid_vec.size()));

    toppra::LinearConstraintPtrs constraints;
    constraints.push_back(std::make_shared<toppra::constraint::LinearJointVelocity>(-safe_vmax, safe_vmax));
    constraints.push_back(std::make_shared<toppra::constraint::LinearJointAcceleration>(-safe_amax, safe_amax));

    toppra::algorithm::TOPPRA algo(constraints, geom_path);
    algo.setInitialXBounds(toppra::Bound{0.0, max_sdot_sq});
    algo.setGridpoints(gridpoints);

    const toppra::ReturnCode rc = algo.computePathParametrization(0.0, 0.0);
    if (rc != toppra::ReturnCode::OK) {
        throw std::runtime_error("TOPP-RA failed (code " + std::to_string(static_cast<int>(rc)) +
                                 "): " + algo.getErrorMessage());
    }

    const auto& data = algo.getParameterizationData();
    const Eigen::Index G = data.gridpoints.size();
    if (G < 2 || !data.parametrization.allFinite() || data.parametrization.size() != G) {
        throw std::runtime_error("TOPP-RA produced invalid parametrization");
    }

    // Use TOPP-RA's exact piecewise-constant-path-acceleration time grid (ConstAccel) rather than
    // global C^2 Spline refitting, avoiding Gibbs acceleration ringing across bang-bang switches.
    toppra::parametrizer::ConstAccel param(geom_path, data.gridpoints, data.parametrization);
    const toppra::Vector& raw_ts = param.getTimes();
    if (raw_ts.size() != G || !raw_ts.allFinite()) {
        throw std::runtime_error("TOPP-RA ConstAccel parametrizer produced non-finite timestamps");
    }

    // Select emitted knots from the solved ConstAccel grid:
    // - Cubic (order 3): emit all non-degenerate ConstAccel gridpoints so bang-bang switches stay exact.
    // - Quintic (order 5): emit the original dedup waypoints (subdividing very sparse m<7 paths) so
    //   forcing a(0)=a(T)=0 does not introduce artificial endpoint jerk spikes on tiny sub-segments.
    std::vector<int> kept_grid_indices;
    std::vector<int> grid_to_kept(static_cast<size_t>(G), 0);
    if (spline_order == 5) {
        std::vector<int> desired_grids;
        desired_grids.push_back(0);
        const int min_sub = (m - 1 < 6) ? static_cast<int>(std::ceil(6.0 / static_cast<double>(m - 1))) : 1;
        for (int k = 0; k < m - 1; ++k) {
            const int g0 = local_dedup_to_grid[static_cast<size_t>(k)];
            const int g1 = local_dedup_to_grid[static_cast<size_t>(k + 1)];
            for (int r = 1; r <= min_sub; ++r) {
                const int g_pick = (r == min_sub) ? g1 : (g0 + ((g1 - g0) * r) / min_sub);
                if (g_pick > desired_grids.back()) {
                    desired_grids.push_back(g_pick);
                }
            }
        }
        kept_grid_indices.reserve(desired_grids.size());
        kept_grid_indices.push_back(0);
        for (size_t idx = 1; idx < desired_grids.size(); ++idx) {
            const int gi = desired_grids[idx];
            if (raw_ts(gi) - raw_ts(kept_grid_indices.back()) > 1e-12 || idx + 1 == desired_grids.size()) {
                kept_grid_indices.push_back(gi);
            }
        }
        int cursor = 0;
        for (Eigen::Index g = 0; g < G; ++g) {
            while (cursor + 1 < static_cast<int>(kept_grid_indices.size()) &&
                   kept_grid_indices[static_cast<size_t>(cursor + 1)] <= static_cast<int>(g)) {
                ++cursor;
            }
            grid_to_kept[static_cast<size_t>(g)] = cursor;
        }
    } else {
        kept_grid_indices.reserve(static_cast<size_t>(G));
        kept_grid_indices.push_back(0);
        for (Eigen::Index i = 1; i < G; ++i) {
            const double dt_i = raw_ts(i) - raw_ts(kept_grid_indices.back());
            if (dt_i > 1e-12 || i == G - 1) {
                kept_grid_indices.push_back(static_cast<int>(i));
            }
            grid_to_kept[static_cast<size_t>(i)] = static_cast<int>(kept_grid_indices.size()) - 1;
        }
    }

    const int K = static_cast<int>(kept_grid_indices.size());
    if (K < 2) {
        throw std::runtime_error("TOPP-RA ConstAccel parametrizer returned fewer than 2 knots");
    }

    TrajectoryNative traj;
    traj.spline_order = spline_order;
    traj.has_dt = false;
    traj.dt = 0.0;
    traj.times = Eigen::VectorXd(K);
    traj.positions = RowMatrixXd(K, J);
    traj.velocities = RowMatrixXd(K, J);
    traj.accelerations = RowMatrixXd::Zero(K, J);

    for (int i = 0; i < K; ++i) {
        const int gi = kept_grid_indices[static_cast<size_t>(i)];
        const double s_i = data.gridpoints(gi);
        const double v_i = std::sqrt(std::max(0.0, data.parametrization(gi)));
        traj.times(i) = (i == 0) ? 0.0 : raw_ts(gi);
        const Eigen::VectorXd q_i = geom_path->eval_single(s_i, 0);
        const Eigen::VectorXd qp_i = geom_path->eval_single(s_i, 1);
        traj.positions.row(i) = q_i.transpose();
        traj.velocities.row(i) = (qp_i * v_i).transpose();
    }

    // Preserve exact endpoint positions and zero endpoint velocities (stationary start/end).
    traj.positions.row(0) = q_sub[0].transpose();
    traj.positions.row(K - 1) = q_sub[static_cast<size_t>(m - 1)].transpose();
    traj.velocities.row(0).setZero();
    traj.velocities.row(K - 1).setZero();

    if (spline_order == 5) {
        // Derive smooth C^2 interior knot accelerations across the emitted knots (zero at stationary endpoints).
        for (int i = 1; i < K - 1; ++i) {
            const double h_sum = std::max(traj.times(i + 1) - traj.times(i - 1), 1e-12);
            const Eigen::RowVectorXd a_i = (traj.velocities.row(i + 1) - traj.velocities.row(i - 1)) / h_sum;
            for (int j = 0; j < J; ++j) {
                traj.accelerations(i, j) = std::clamp(a_i(j), -safe_amax(j), safe_amax(j));
            }
        }
        traj.accelerations.row(0).setZero();
        traj.accelerations.row(K - 1).setZero();
    } else {
        // Store averaged cubic Hermite segment-endpoint accelerations for diagnostic inspection.
        for (int k = 0; k < K - 1; ++k) {
            const double h = traj.times(k + 1) - traj.times(k);
            if (h <= 0.0) continue;
            for (int j = 0; j < J; ++j) {
                const double d = traj.positions(k + 1, j) - traj.positions(k, j);
                const double a0 = (6.0 * d / h - 4.0 * traj.velocities(k, j) - 2.0 * traj.velocities(k + 1, j)) / h;
                const double a1 = (-6.0 * d / h + 2.0 * traj.velocities(k, j) + 4.0 * traj.velocities(k + 1, j)) / h;
                traj.accelerations(k, j) = (k == 0) ? a0 : 0.5 * (traj.accelerations(k, j) + a0);
                traj.accelerations(k + 1, j) = a1;
            }
        }
    }

    // Certified continuous bound enforcement on the exact played Hermite spline.
    // Uniform time scaling preserves the exact geometric path q(s) and C^1/C^2 continuity.
    double r_v = 0.0;
    double r_a = 0.0;
    double r_j = 0.0;
    std::vector<double> max_v_buf(static_cast<size_t>(J), 0.0);
    std::vector<double> max_a_buf(static_cast<size_t>(J), 0.0);
    Eigen::RowVectorXd dq_seg(J);

    for (int k = 0; k < K - 1; ++k) {
        const double h = traj.times(k + 1) - traj.times(k);
        if (h <= 0.0) continue;
        if (spline_order == 5) {
            for (int j = 0; j < J; ++j) {
                const auto pk = quintic_hermite_scalar_peaks(
                    traj.positions(k, j), traj.velocities(k, j), traj.accelerations(k, j),
                    traj.positions(k + 1, j), traj.velocities(k + 1, j), traj.accelerations(k + 1, j),
                    h);
                if (std::isfinite(velocity_limits(j))) r_v = std::max(r_v, pk.max_vel / velocity_limits(j));
                if (std::isfinite(acceleration_limits(j))) r_a = std::max(r_a, pk.max_acc / acceleration_limits(j));
                if (std::isfinite(safe_jmax(j))) r_j = std::max(r_j, pk.max_jerk / safe_jmax(j));
            }
        } else {
            dq_seg = traj.positions.row(k + 1) - traj.positions.row(k);
            retime_detail::hermite_segment_peaks(
                dq_seg.data(),
                traj.velocities.data() + k * J,
                traj.velocities.data() + (k + 1) * J,
                J, h, max_v_buf.data(), max_a_buf.data());
            for (int j = 0; j < J; ++j) {
                if (std::isfinite(velocity_limits(j))) r_v = std::max(r_v, max_v_buf[static_cast<size_t>(j)] / velocity_limits(j));
                if (std::isfinite(acceleration_limits(j))) r_a = std::max(r_a, max_a_buf[static_cast<size_t>(j)] / acceleration_limits(j));
            }
        }
    }

    double alpha = (spline_order == 5)
        ? std::max({1.0, r_v, std::sqrt(r_a), std::cbrt(r_j)})
        : std::max({1.0, r_v, std::sqrt(r_a)});
    if (alpha > 1.0) {
        alpha *= (1.0 + 1e-7);
        const double inv_alpha = 1.0 / alpha;
        const double inv_alpha2 = inv_alpha * inv_alpha;
        traj.times *= alpha;
        traj.velocities *= inv_alpha;
        traj.accelerations *= inv_alpha2;
    }

    SubPathResult out;
    out.traj = std::move(traj);
    out.local_dedup_to_row.resize(static_cast<size_t>(m));
    for (int i = 0; i < m; ++i) {
        out.local_dedup_to_row[static_cast<size_t>(i)] =
            grid_to_kept[static_cast<size_t>(local_dedup_to_grid[static_cast<size_t>(i)])];
    }
    out.seg_to_input_seg.resize(static_cast<size_t>(K - 1), 0);
    for (int k = 0; k < K - 1; ++k) {
        const int g0 = kept_grid_indices[static_cast<size_t>(k)];
        out.seg_to_input_seg[static_cast<size_t>(k)] = grid_seg_input[static_cast<size_t>(g0)];
    }
    return out;
}

}  // namespace
#endif  // GOBOT_PLANNING_HAS_TOPPRA

ToppraRetimeOutput retime_candidate_toppra(
    const RowMatrixXd& positions,
    const Eigen::VectorXd& velocity_limits,
    const Eigen::VectorXd& acceleration_limits,
    bool stop_at_endpoints,
    const Eigen::VectorXd* knot_velocity_scales,
    const Eigen::VectorXd* jerk_limits,
    int spline_order,
    const Eigen::VectorXd* /*lower_limits*/,
    const Eigen::VectorXd* /*upper_limits*/) {
#ifndef GOBOT_PLANNING_HAS_TOPPRA
    (void)positions;
    (void)velocity_limits;
    (void)acceleration_limits;
    (void)stop_at_endpoints;
    (void)knot_velocity_scales;
    (void)jerk_limits;
    (void)spline_order;
    throw std::runtime_error("TOPP-RA retimer is unavailable (built with GOB_BUILD_TOPPRA=OFF)");
#else
    const int T = static_cast<int>(positions.rows());
    const int J = static_cast<int>(positions.cols());
    if (T < 2 || J < 1) throw std::invalid_argument("positions must have shape [T>=2, J>=1]");
    if (!positions.allFinite()) {
        throw std::invalid_argument("positions must be finite");
    }
    if (velocity_limits.size() != J || acceleration_limits.size() != J) {
        throw std::invalid_argument("velocity/acceleration limit dimensions must match joint count");
    }
    if (spline_order != 3 && spline_order != 5) {
        throw std::invalid_argument("spline_order must be 3 (cubic) or 5 (quintic)");
    }
    if (!stop_at_endpoints) {
        throw std::invalid_argument("retimer='toppra' requires stop_at_endpoints=True in Step 1");
    }
    if (knot_velocity_scales != nullptr) {
        if (knot_velocity_scales->size() != T) {
            throw std::invalid_argument("knot_velocity_scales must match number of waypoints");
        }
        if (!knot_velocity_scales->allFinite()) {
            throw std::invalid_argument("knot_velocity_scales must be finite");
        }
    }
    if (jerk_limits != nullptr && jerk_limits->size() != J) {
        throw std::invalid_argument("jerk_limits dimension must match joint count");
    }

    Eigen::VectorXd safe_vmax(J), safe_amax(J), safe_jmax(J);
    double vmax_sq_sum = 0.0;
    for (int j = 0; j < J; ++j) {
        const double vm = velocity_limits(j);
        const double am = acceleration_limits(j);
        if (std::isnan(vm) || vm <= 0.0) throw std::invalid_argument("velocity_limits must be positive");
        if (std::isnan(am) || am <= 0.0) throw std::invalid_argument("acceleration_limits must be positive");
        safe_vmax(j) = std::isfinite(vm) ? vm : 1e4;
        safe_amax(j) = std::isfinite(am) ? am : 1e5;
        vmax_sq_sum += safe_vmax(j) * safe_vmax(j);
        if (jerk_limits != nullptr) {
            const double jm = (*jerk_limits)(j);
            if (std::isnan(jm) || jm <= 0.0) throw std::invalid_argument("jerk_limits must be positive");
            safe_jmax(j) = jm;
        } else {
            safe_jmax(j) = std::numeric_limits<double>::infinity();
        }
    }
    const double max_sdot_sq = std::clamp(4.0 * vmax_sq_sum, 100.0, 1e12);

    // Deduplicate zero-length consecutive segments (e.g. stop_at_endpoints duplicate start/goal rows),
    // while recording which deduplicated knots had consecutive duplicates so interior dwells still
    // force a full stop (v = 0, and a = 0 for quintic) via sub-path splitting.
    std::vector<Eigen::VectorXd> dedup_q;
    std::vector<double> dedup_scale;
    std::vector<uint8_t> dedup_has_duplicate;
    std::vector<int> orig_to_dedup(static_cast<size_t>(T), 0);
    std::vector<int> dedup_seg_to_input_seg;
    dedup_q.reserve(static_cast<size_t>(T));
    dedup_scale.reserve(static_cast<size_t>(T));
    dedup_has_duplicate.reserve(static_cast<size_t>(T));

    auto scale_at = [&](int k) -> double {
        if (knot_velocity_scales == nullptr) return 1.0;
        return std::clamp((*knot_velocity_scales)(k), 0.0, 1.0);
    };

    dedup_q.push_back(positions.row(0).transpose());
    dedup_scale.push_back(scale_at(0));
    dedup_has_duplicate.push_back(0);
    orig_to_dedup[0] = 0;
    for (int k = 1; k < T; ++k) {
        const Eigen::VectorXd qk = positions.row(k).transpose();
        if ((qk - dedup_q.back()).norm() > 1e-12) {
            dedup_seg_to_input_seg.push_back(k - 1);
            dedup_q.push_back(qk);
            dedup_scale.push_back(scale_at(k));
            dedup_has_duplicate.push_back(0);
        } else {
            dedup_scale.back() = std::min(dedup_scale.back(), scale_at(k));
            dedup_has_duplicate.back() = 1;
        }
        orig_to_dedup[static_cast<size_t>(k)] = static_cast<int>(dedup_q.size()) - 1;
    }

    const int M = static_cast<int>(dedup_q.size());
    ToppraRetimeOutput result;
    result.waypoint_indices.resize(static_cast<size_t>(T), 0);

    if (M == 1) {
        TrajectoryNative traj;
        traj.spline_order = spline_order;
        traj.has_dt = false;
        traj.dt = 0.0;
        traj.times = Eigen::VectorXd(2);
        traj.times << 0.0, 1e-4;
        traj.positions = RowMatrixXd(2, J);
        traj.positions.row(0) = dedup_q[0].transpose();
        traj.positions.row(1) = dedup_q[0].transpose();
        traj.velocities = RowMatrixXd::Zero(2, J);
        traj.accelerations = RowMatrixXd::Zero(2, J);
        result.trajectory = std::move(traj);
        result.waypoint_indices[static_cast<size_t>(T - 1)] = 1;
        result.segment_to_input_seg = {0};
        return result;
    }

    // Split into independent stop-to-stop sub-paths whenever an interior knot is damped to zero
    // or carries an explicit consecutive duplicate waypoint (interior dwell/stop).
    std::vector<int> split_indices;
    split_indices.push_back(0);
    for (int d = 1; d < M - 1; ++d) {
        if (dedup_has_duplicate[static_cast<size_t>(d)]) {
            dedup_scale[static_cast<size_t>(d)] = 0.0;
        }
        if (dedup_scale[static_cast<size_t>(d)] <= 1e-6) {
            split_indices.push_back(d);
        }
    }
    split_indices.push_back(M - 1);

    std::vector<SubPathResult> subs;
    subs.reserve(split_indices.size() - 1);
    int total_rows = 1;
    for (size_t s = 0; s + 1 < split_indices.size(); ++s) {
        auto sub = solve_toppra_subpath(
            dedup_q, dedup_scale, dedup_seg_to_input_seg,
            split_indices[s], split_indices[s + 1],
            velocity_limits, acceleration_limits,
            safe_vmax, safe_amax, safe_jmax,
            spline_order, max_sdot_sq);
        total_rows += sub.traj.num_waypoints() - 1;
        subs.push_back(std::move(sub));
    }

    TrajectoryNative combined;
    combined.spline_order = spline_order;
    combined.has_dt = false;
    combined.dt = 0.0;
    combined.times = Eigen::VectorXd(total_rows);
    combined.positions = RowMatrixXd(total_rows, J);
    combined.velocities = RowMatrixXd(total_rows, J);
    combined.accelerations = RowMatrixXd(total_rows, J);

    std::vector<int> dedup_to_row(static_cast<size_t>(M), 0);
    result.segment_to_input_seg.reserve(static_cast<size_t>(total_rows - 1));

    int row_cursor = 0;
    double t_offset = 0.0;
    for (size_t s = 0; s < subs.size(); ++s) {
        const auto& sub = subs[s];
        const int K = sub.traj.num_waypoints();
        const int a = split_indices[s];
        const int b = split_indices[s + 1];
        const int start_i = (s == 0) ? 0 : 1;
        if (s == 0) {
            combined.times(0) = 0.0;
            combined.positions.row(0) = sub.traj.positions.row(0);
            combined.velocities.row(0) = sub.traj.velocities.row(0);
            combined.accelerations.row(0) = sub.traj.accelerations.row(0);
            dedup_to_row[0] = 0;
        }
        const int base_row = row_cursor;
        for (int i = start_i; i < K; ++i) {
            const int dst = base_row + i;
            combined.times(dst) = t_offset + sub.traj.times(i);
            combined.positions.row(dst) = sub.traj.positions.row(i);
            combined.velocities.row(dst) = sub.traj.velocities.row(i);
            combined.accelerations.row(dst) = sub.traj.accelerations.row(i);
        }
        for (int i = 0; i <= b - a; ++i) {
            dedup_to_row[static_cast<size_t>(a + i)] = base_row + sub.local_dedup_to_row[static_cast<size_t>(i)];
        }
        for (int seg_idx : sub.seg_to_input_seg) {
            result.segment_to_input_seg.push_back(seg_idx);
        }
        t_offset += sub.traj.times(K - 1);
        row_cursor += (K - 1);
    }

    for (int k = 0; k < T; ++k) {
        result.waypoint_indices[static_cast<size_t>(k)] = dedup_to_row[static_cast<size_t>(orig_to_dedup[static_cast<size_t>(k)])];
    }
    result.trajectory = std::move(combined);
    return result;
#endif  // GOBOT_PLANNING_HAS_TOPPRA
}

}  // namespace gobot::planning
