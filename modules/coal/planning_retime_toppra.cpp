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

inline bool is_cancelled_flag(const std::atomic<bool>* cancel_flag) noexcept {
    return cancel_flag != nullptr && cancel_flag->load(std::memory_order_relaxed);
}

inline bool is_deadline_exceeded(const std::chrono::steady_clock::time_point* deadline) noexcept {
    return deadline != nullptr && std::chrono::steady_clock::now() >= *deadline;
}

struct SubPathResult {
    TrajectoryNative traj;
    std::vector<int> local_dedup_to_row;
    std::vector<int> seg_to_input_seg;
    ToppraRetimeDiagnostics diag;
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
    out.diag.solve_path = ToppraSolvePath::CollinearSCurveOrder5;
    out.diag.local_refine_iters = 0;
    out.diag.final_alpha = alpha;
    out.diag.used_fallback = false;
    return true;
}

// Fast zero-allocation evaluator for a piecewise cubic path extracted once from toppra::GeometricPath.
struct FastCubicPath {
    int num_pieces = 0;
    int dof = 0;
    double total_s = 0.0;
    std::vector<double> bp;   // size num_pieces + 1
    std::vector<double> h;    // size num_pieces
    // Flattened [piece * dof + j] for q(u) = c3*u^3 + c2*u^2 + c1*u + c0, u = s - bp[piece].
    std::vector<double> c0;
    std::vector<double> c1;
    std::vector<double> c2;
    std::vector<double> c3;

    void init(const toppra::GeometricPath& path, const toppra::Vector& s_sub, int J) {
        num_pieces = static_cast<int>(s_sub.size()) - 1;
        dof = J;
        total_s = s_sub(num_pieces);
        bp.resize(static_cast<size_t>(num_pieces + 1));
        h.resize(static_cast<size_t>(num_pieces));
        for (int k = 0; k <= num_pieces; ++k) bp[static_cast<size_t>(k)] = s_sub(k);
        const size_t total = static_cast<size_t>(num_pieces * dof);
        c0.resize(total);
        c1.resize(total);
        c2.resize(total);
        c3.resize(total);

        for (int k = 0; k < num_pieces; ++k) {
            const double hk = bp[static_cast<size_t>(k + 1)] - bp[static_cast<size_t>(k)];
            h[static_cast<size_t>(k)] = hk;
            const double s_q1 = bp[static_cast<size_t>(k)] + 0.25 * hk;
            const double s_mid = bp[static_cast<size_t>(k)] + 0.50 * hk;
            const double s_q3 = bp[static_cast<size_t>(k)] + 0.75 * hk;
            const Eigen::VectorXd d2_q1 = path.eval_single(s_q1, 2);
            const Eigen::VectorXd d2_mid = path.eval_single(s_mid, 2);
            const Eigen::VectorXd d2_q3 = path.eval_single(s_q3, 2);
            const Eigen::VectorXd d1_mid = path.eval_single(s_mid, 1);
            const Eigen::VectorXd d0_mid = path.eval_single(s_mid, 0);
            const double u = 0.5 * hk;
            const double u2 = u * u;
            const double u3 = u2 * u;
            const size_t base = static_cast<size_t>(k * dof);
            for (int j = 0; j < dof; ++j) {
                const double q3_k = (d2_q3(j) - d2_q1(j)) / (0.5 * hk);
                const double a3 = q3_k / 6.0;
                const double q2_left = d2_mid(j) - q3_k * u;
                const double a2 = 0.5 * q2_left;
                const double a1 = d1_mid(j) - 3.0 * a3 * u2 - 2.0 * a2 * u;
                const double a0 = d0_mid(j) - a3 * u3 - a2 * u2 - a1 * u;
                c3[base + static_cast<size_t>(j)] = a3;
                c2[base + static_cast<size_t>(j)] = a2;
                c1[base + static_cast<size_t>(j)] = a1;
                c0[base + static_cast<size_t>(j)] = a0;
            }
        }
    }

    int locate_piece(double s, int hint) const {
        if (s <= bp[0]) return 0;
        if (s >= bp[static_cast<size_t>(num_pieces)]) return num_pieces - 1;
        if (hint >= 0 && hint < num_pieces) {
            if (s >= bp[static_cast<size_t>(hint)] && s <= bp[static_cast<size_t>(hint + 1)]) {
                return hint;
            }
            if (hint + 1 < num_pieces &&
                s >= bp[static_cast<size_t>(hint + 1)] && s <= bp[static_cast<size_t>(hint + 2)]) {
                return hint + 1;
            }
        }
        auto it = std::upper_bound(bp.begin(), bp.end(), s);
        int idx = static_cast<int>(it - bp.begin()) - 1;
        return std::clamp(idx, 0, num_pieces - 1);
    }

    void eval_derivs(double s, int& hint, double* q1, double* q2,
                     double* q3_lo, double* q3_hi, bool& at_bp) const {
        const int k = locate_piece(s, hint);
        hint = k;
        const double u = std::clamp(s - bp[static_cast<size_t>(k)], 0.0, h[static_cast<size_t>(k)]);
        const size_t base = static_cast<size_t>(k * dof);
        for (int j = 0; j < dof; ++j) {
            const size_t idx = base + static_cast<size_t>(j);
            const double a3 = c3[idx];
            const double a2 = c2[idx];
            const double a1 = c1[idx];
            q1[j] = (3.0 * a3 * u + 2.0 * a2) * u + a1;
            q2[j] = 6.0 * a3 * u + 2.0 * a2;
            const double d3 = 6.0 * a3;
            q3_lo[j] = d3;
            q3_hi[j] = d3;
        }
        at_bp = false;
        const double bp_tol = 1e-9 * std::max(1.0, total_s);
        if (k > 0 && u <= bp_tol) {
            at_bp = true;
            const size_t prev_base = static_cast<size_t>((k - 1) * dof);
            for (int j = 0; j < dof; ++j) {
                q3_lo[j] = 6.0 * c3[prev_base + static_cast<size_t>(j)];
            }
        } else if (k + 1 < num_pieces && (h[static_cast<size_t>(k)] - u) <= bp_tol) {
            at_bp = true;
            const size_t next_base = static_cast<size_t>((k + 1) * dof);
            for (int j = 0; j < dof; ++j) {
                q3_hi[j] = 6.0 * c3[next_base + static_cast<size_t>(j)];
            }
        }
    }

    void eval_pos_derivs(double s, int& hint, double* q0, double* q1, double* q2) const {
        const int k = locate_piece(s, hint);
        hint = k;
        const double u = std::clamp(s - bp[static_cast<size_t>(k)], 0.0, h[static_cast<size_t>(k)]);
        const size_t base = static_cast<size_t>(k * dof);
        for (int j = 0; j < dof; ++j) {
            const size_t idx = base + static_cast<size_t>(j);
            const double a3 = c3[idx];
            const double a2 = c2[idx];
            const double a1 = c1[idx];
            const double a0 = c0[idx];
            q0[j] = ((a3 * u + a2) * u + a1) * u + a0;
            q1[j] = (3.0 * a3 * u + 2.0 * a2) * u + a1;
            q2[j] = 6.0 * a3 * u + 2.0 * a2;
        }
    }
};

struct RolloutPoint {
    double t = 0.0;
    double s = 0.0;
    double v = 0.0;
    double a = 0.0;
    double j = 0.0;  // constant jerk applied on [t, next.t]
};

inline void advance_rollout_cubic(double s0, double v0, double a0, double j, double tau,
                                  double& s_out, double& v_out, double& a_out) {
    const double tau2 = tau * tau;
    const double tau3 = tau2 * tau;
    s_out = s0 + v0 * tau + 0.5 * a0 * tau2 + (1.0 / 6.0) * j * tau3;
    v_out = v0 + a0 * tau + 0.5 * j * tau2;
    a_out = a0 + j * tau;
}

// Minimum distance from (v0, a0) to reduce speed to <= v_target > 0 (allowing a_end <= 0 at
// v_target, bounded so a_end can always ramp back to 0 without v < 0). Used for interior
// velocity-ceiling dips gm < G - 1 so decelerating into a corner does not deadlock demanding a=0.
double min_distance_to_reach_speed(
    double v0, double a0, double v_target, double amax_dec, double jmax_dec) {
    double s = 0.0;
    double v = v0;
    double a = a0;
    if (a > 0.0) {
        const double t0 = a / jmax_dec;
        advance_rollout_cubic(s, v, a, -jmax_dec, t0, s, v, a);
        a = 0.0;
    }
    if (v <= v_target) return s;

    // Limit max deceleration so ending at v_target with a = -a_lim can still recover to a=0 with v >= 0.
    const double a_safe_zero = std::sqrt(std::max(0.0, 2.0 * jmax_dec * v_target));
    const double a_lim = std::min(amax_dec, std::max(a_safe_zero, 1e-6));

    // If currently decelerating harder than a_lim, ramp acceleration up toward -a_lim at +jmax_dec.
    if (-a > a_lim) {
        const double a_mag = -a;
        const double t_rec = (a_mag - a_lim) / jmax_dec;
        const double dv_rec = 0.5 * (a_mag + a_lim) * t_rec;
        const double dv_need = v - v_target;
        if (dv_need <= dv_rec) {
            const double disc = std::max(0.0, a_mag * a_mag - 2.0 * jmax_dec * dv_need);
            const double denom = a_mag + std::sqrt(disc);
            const double tau = (denom > 0.0) ? std::clamp(2.0 * dv_need / denom, 0.0, t_rec) : 0.0;
            advance_rollout_cubic(s, v, a, jmax_dec, tau, s, v, a);
            return std::max(0.0, s);
        }
        advance_rollout_cubic(s, v, a, jmax_dec, t_rec, s, v, a);
        a = -a_lim;
    }

    const double a_mag = std::max(0.0, -a);
    const double dv = v - v_target;
    if (dv <= 0.0) return std::max(0.0, s);

    // Ramp a from -a_mag down toward -a_lim at -jmax_dec, then hold -a_lim if needed.
    const double t1 = std::max(0.0, (a_lim - a_mag) / jmax_dec);
    const double dv1 = 0.5 * (a_mag + a_lim) * t1;
    if (dv <= dv1) {
        const double disc = a_mag * a_mag + 2.0 * jmax_dec * dv;
        const double denom = a_mag + std::sqrt(std::max(0.0, disc));
        const double tau = (denom > 0.0) ? (2.0 * dv / denom) : 0.0;
        advance_rollout_cubic(s, v, a, -jmax_dec, tau, s, v, a);
        return std::max(0.0, s);
    }
    if (t1 > 0.0) {
        advance_rollout_cubic(s, v, a, -jmax_dec, t1, s, v, a);
    }
    const double t2 = (dv - dv1) / a_lim;
    if (t2 > 0.0) {
        advance_rollout_cubic(s, v, -a_lim, 0.0, t2, s, v, a);
    }
    return std::max(0.0, s);
}

// Invert monotonic rollout s(t) = s_query to recover exact (t, v_s, a_s) via safeguarded Newton-bisection.
SCurveState eval_rollout_at_s(const std::vector<RolloutPoint>& roll, double s_query, double total_s,
                              bool has_dock_quintic, double dock_h) {
    SCurveState st;
    const size_t N = roll.size();
    if (N < 2 || s_query <= 0.0) return st;
    if (s_query >= total_s) {
        st.t = roll.back().t;
        st.s = total_s;
        st.v = 0.0;
        st.a = 0.0;
        return st;
    }

    // Locate segment [i, i+1] with roll[i].s <= s_query <= roll[i+1].s.
    size_t lo_i = 0;
    size_t hi_i = N - 2;
    while (lo_i < hi_i) {
        const size_t mid = lo_i + (hi_i - lo_i) / 2;
        if (roll[mid + 1].s < s_query) {
            lo_i = mid + 1;
        } else {
            hi_i = mid;
        }
    }
    const size_t i = lo_i;
    const auto& p0 = roll[i];
    const auto& p1 = roll[i + 1];
    const double dt = p1.t - p0.t;
    if (dt <= 0.0 || s_query <= p0.s) {
        return {p0.t, p0.s, p0.v, p0.a};
    }
    if (s_query >= p1.s) {
        return {p1.t, p1.s, p1.v, p1.a};
    }

    // Last segment may be a quintic docking closure instead of constant-jerk cubic.
    if (has_dock_quintic && i + 2 == N && dock_h > 0.0) {
        const QuinticPoly qp = QuinticPoly::from_endpoints(p0.s, p0.v, p0.a, p1.s, p1.v, p1.a, dock_h);
        double lo = 0.0;
        double hi = 1.0;
        double u = std::clamp((s_query - p0.s) / std::max(p1.s - p0.s, 1e-18), 0.0, 1.0);
        const double s_tol = 1e-14 * std::max(1.0, total_s);
        for (int iter = 0; iter < 52; ++iter) {
            const double s_val = qp.eval_pos(u);
            const double v_val = qp.eval_vel(u);
            const double err = s_val - s_query;
            if (std::abs(err) <= s_tol || (hi - lo) <= 1e-14) break;
            if (err < 0.0) lo = u; else hi = u;
            const double ds_du = v_val * dock_h;
            if (ds_du > 1e-15) {
                const double next = u - err / ds_du;
                if (next > lo && next < hi) {
                    u = next;
                    continue;
                }
            }
            u = 0.5 * (lo + hi);
        }
        return {p0.t + u * dock_h, s_query, std::max(0.0, qp.eval_vel(u)), qp.eval_acc(u)};
    }

    double lo = 0.0;
    double hi = dt;
    double tau = std::clamp(dt * ((s_query - p0.s) / std::max(p1.s - p0.s, 1e-18)), lo, hi);
    const double s_tol = 1e-14 * std::max(1.0, total_s);
    for (int iter = 0; iter < 52; ++iter) {
        double s_val = 0.0, v_val = 0.0, a_val = 0.0;
        advance_rollout_cubic(p0.s, p0.v, p0.a, p0.j, tau, s_val, v_val, a_val);
        const double err = s_val - s_query;
        if (std::abs(err) <= s_tol || (hi - lo) <= 1e-14 * std::max(1.0, dt)) {
            return {p0.t + tau, s_query, std::max(0.0, v_val), a_val};
        }
        if (err < 0.0) lo = tau; else hi = tau;
        if (v_val > 1e-15) {
            const double next = tau - err / v_val;
            if (next > lo && next < hi) {
                tau = next;
                continue;
            }
        }
        tau = 0.5 * (lo + hi);
    }
    double s_val = 0.0, v_val = 0.0, a_val = 0.0;
    advance_rollout_cubic(p0.s, p0.v, p0.a, p0.j, tau, s_val, v_val, a_val);
    return {p0.t + tau, s_query, std::max(0.0, v_val), a_val};
}

// Step 2a-2: Curved-path state-aware (v_s, a_s) 3rd-order jerk-limited parameterization.
// - Stage 1: Computes local static path velocity ceilings (vel/centripetal/curvature-jerk) and
//            conservative braking margins on a scalable waypoint-aligned grid (supports m > 160).
// - Stage 2: Runs forward state-aware (v_s, a_s) multi-horizon look-ahead rollout with critically
//            damped ceiling tracking, bracket-then-bisect jerk search, and exact terminal docking.
// - Stage 3: Merges original waypoints + rollout switch knots, certifies via quintic_hermite_scalar_peaks,
//            locally tightens offending intervals (<= 4 iters), and explicitly falls back to Step 1 if needed.
SubPathResult solve_curved_jerk_subpath_or_fallback(
    const std::vector<Eigen::VectorXd>& dedup_q,
    const std::vector<int>& dedup_seg_to_input_seg,
    int sub_start,
    int sub_end,
    const toppra::GeometricPath& geom_path,
    const toppra::Vector& s_sub,
    const toppra::Vector& gridpoints,
    const toppra::Vector& raw_ts,
    const Eigen::VectorXd& velocity_limits,
    const Eigen::VectorXd& acceleration_limits,
    const Eigen::VectorXd& safe_jmax,
    double sd_start,
    SubPathResult&& step1_out,
    const std::chrono::steady_clock::time_point* deadline = nullptr,
    const std::atomic<bool>* cancel_flag = nullptr) {
    const int m = sub_end - sub_start + 1;
    const int J = static_cast<int>(dedup_q[0].size());
    const int G = static_cast<int>(gridpoints.size());
    const double total_s = s_sub(m - 1);

    double max_finite_jmax = 0.0;
    for (int j = 0; j < J; ++j) {
        if (std::isfinite(safe_jmax(j))) {
            max_finite_jmax = std::max(max_finite_jmax, safe_jmax(j));
        }
    }
    if (max_finite_jmax <= 0.0) {
        step1_out.diag.solve_path = ToppraSolvePath::StandardOrder5;
        step1_out.diag.used_fallback = false;
        step1_out.diag.fallback_reason.clear();
        return std::move(step1_out);
    }
    if (G < 2 || total_s <= 1e-12) {
        step1_out.diag.solve_path = ToppraSolvePath::Step1FallbackOrder5;
        step1_out.diag.used_fallback = true;
        step1_out.diag.fallback_reason = "degenerate curved grid or zero arc length";
        return std::move(step1_out);
    }
    const double j_unbounded_cap = 1e4 * max_finite_jmax;

    FastCubicPath cpath;
    cpath.init(geom_path, s_sub, J);

    std::vector<double> q1_buf(static_cast<size_t>(J), 0.0);
    std::vector<double> q2_buf(static_cast<size_t>(J), 0.0);
    std::vector<double> q3l_buf(static_cast<size_t>(J), 0.0);
    std::vector<double> q3h_buf(static_cast<size_t>(J), 0.0);
    std::vector<double> q0_tmp(static_cast<size_t>(J), 0.0);

    auto compute_acc_bounds = [&](double s, double v, int& hint, bool include_reversal_jerk,
                                  double& a_lo, double& a_hi) -> bool {
        bool at_bp = false;
        cpath.eval_derivs(s, hint, q1_buf.data(), q2_buf.data(), q3l_buf.data(), q3h_buf.data(), at_bp);
        a_lo = -1e7;
        a_hi = 1e7;
        const double v2 = v * v;
        const double v3 = v2 * v;
        for (int j = 0; j < J; ++j) {
            const double q1 = q1_buf[static_cast<size_t>(j)];
            const double q2 = q2_buf[static_cast<size_t>(j)];
            if (std::isfinite(acceleration_limits(j))) {
                const double am = acceleration_limits(j);
                const double cent = q2 * v2;
                if (std::abs(q1) > 1e-12) {
                    double lo_j = (-am - cent) / q1;
                    double hi_j = (am - cent) / q1;
                    if (q1 < 0.0) std::swap(lo_j, hi_j);
                    a_lo = std::max(a_lo, lo_j);
                    a_hi = std::min(a_hi, hi_j);
                } else if (std::abs(cent) > am * (1.0 + 1e-9)) {
                    return false;
                }
            }
            if (include_reversal_jerk && std::isfinite(safe_jmax(j)) && std::abs(q1) <= 1e-7) {
                const double jm = safe_jmax(j);
                const double coeff = 3.0 * q2 * v;
                const int sides = at_bp ? 2 : 1;
                for (int side = 0; side < sides; ++side) {
                    const double q3 = (side == 0) ? q3l_buf[static_cast<size_t>(j)] : q3h_buf[static_cast<size_t>(j)];
                    const double bias = q3 * v3;
                    if (std::abs(coeff) > 1e-12) {
                        double lo_j = (-jm - bias) / coeff;
                        double hi_j = (jm - bias) / coeff;
                        if (coeff < 0.0) std::swap(lo_j, hi_j);
                        a_lo = std::max(a_lo, lo_j);
                        a_hi = std::min(a_hi, hi_j);
                    } else if (std::abs(bias) > jm * (1.0 + 1e-9)) {
                        return false;
                    }
                }
            }
        }
        if (a_lo > a_hi) {
            if (a_lo - a_hi <= 1e-10 * std::max(1.0, std::abs(a_lo))) {
                const double mid = 0.5 * (a_lo + a_hi);
                a_lo = mid;
                a_hi = mid;
            } else {
                return false;
            }
        }
        return true;
    };

    auto compute_jerk_bounds = [&](double s, double v, double a, int& hint,
                                   double& j_lo, double& j_hi) -> bool {
        bool at_bp = false;
        cpath.eval_derivs(s, hint, q1_buf.data(), q2_buf.data(), q3l_buf.data(), q3h_buf.data(), at_bp);
        j_lo = -j_unbounded_cap;
        j_hi = j_unbounded_cap;
        const double v3 = v * v * v;
        const double va = 3.0 * v * a;
        const int sides = at_bp ? 2 : 1;
        for (int j = 0; j < J; ++j) {
            if (!std::isfinite(safe_jmax(j))) continue;
            const double jm = safe_jmax(j);
            const double q1 = q1_buf[static_cast<size_t>(j)];
            const double q2 = q2_buf[static_cast<size_t>(j)];
            for (int side = 0; side < sides; ++side) {
                const double q3 = (side == 0) ? q3l_buf[static_cast<size_t>(j)] : q3h_buf[static_cast<size_t>(j)];
                const double bias = q2 * va + q3 * v3;
                if (std::abs(q1) > 1e-12) {
                    double lo_j = (-jm - bias) / q1;
                    double hi_j = (jm - bias) / q1;
                    if (q1 < 0.0) std::swap(lo_j, hi_j);
                    j_lo = std::max(j_lo, lo_j);
                    j_hi = std::min(j_hi, hi_j);
                } else if (std::abs(bias) > jm * (1.0 + 1e-9)) {
                    return false;
                }
            }
        }
        if (j_lo > j_hi) {
            if (j_lo - j_hi <= 1e-9 * std::max(1.0, std::abs(j_lo))) {
                const double mid = 0.5 * (j_lo + j_hi);
                j_lo = mid;
                j_hi = mid;
            } else {
                return false;
            }
        }
        return true;
    };

    // Stage 1: Base static velocity ceiling v_base(s_g) and static jerk capability j_static(s_g).
    std::vector<double> v_base(static_cast<size_t>(G), 0.0);
    std::vector<double> j_static(static_cast<size_t>(G), 1.0);
    std::vector<double> a_static_dec(static_cast<size_t>(G), 1.0);
    int hint = 0;
    for (int g = 0; g < G; ++g) {
        const double sg = gridpoints(g);
        bool at_bp = false;
        cpath.eval_derivs(sg, hint, q1_buf.data(), q2_buf.data(), q3l_buf.data(), q3h_buf.data(), at_bp);
        // True local static path velocity ceiling from (q', q'', q'''±) alone.
        // Do NOT seed from toppra_x(g), which embeds the 2nd-order forward acceleration ramp from
        // v(0)=0 and would create a false velocity cliff at g=1..3 blocking 3rd-order startup.
        double v_lim = std::numeric_limits<double>::infinity();
        for (int j = 0; j < J; ++j) {
            if (std::isfinite(velocity_limits(j)) && std::abs(q1_buf[static_cast<size_t>(j)]) > 1e-12) {
                v_lim = std::min(v_lim, velocity_limits(j) / std::abs(q1_buf[static_cast<size_t>(j)]));
            }
            if (std::isfinite(acceleration_limits(j)) && std::abs(q2_buf[static_cast<size_t>(j)]) > 1e-12) {
                v_lim = std::min(v_lim, std::sqrt((0.75 * acceleration_limits(j)) / std::abs(q2_buf[static_cast<size_t>(j)])));
            }
            if (std::isfinite(safe_jmax(j))) {
                const double q3_abs = std::max(std::abs(q3l_buf[static_cast<size_t>(j)]),
                                               std::abs(q3h_buf[static_cast<size_t>(j)]));
                if (q3_abs > 1e-12) {
                    v_lim = std::min(v_lim, std::cbrt((0.88 * safe_jmax(j)) / q3_abs));
                }
            }
        }
        if (!std::isfinite(v_lim)) v_lim = 1e4;
        double a0_lo = 0.0, a0_hi = 0.0;
        double j0_lo = 0.0, j0_hi = 0.0;
        if (!compute_acc_bounds(sg, 0.0, hint, true, a0_lo, a0_hi) ||
            !compute_jerk_bounds(sg, 0.0, 0.0, hint, j0_lo, j0_hi)) {
            step1_out.diag.solve_path = ToppraSolvePath::Step1FallbackOrder5;
            step1_out.diag.used_fallback = true;
            step1_out.diag.fallback_reason = "degenerate static acc/jerk bounds on curved grid";
            return std::move(step1_out);
        }
        a_static_dec[static_cast<size_t>(g)] = std::max(1e-6, -a0_lo);
        j_static[static_cast<size_t>(g)] = std::max(1e-6, std::min(-j0_lo, j0_hi));

        // Ensure (sg, v_lim, 0) retains >= 45% static braking acceleration and >= 20% static jerk
        // headroom so centripetal acceleration never collapses tangential braking authority.
        auto v_ok = [&](double vc) -> bool {
            double al = 0.0, ah = 0.0, jl = 0.0, jh = 0.0;
            if (!compute_acc_bounds(sg, vc, hint, true, al, ah)) return false;
            if (-al < 0.45 * a_static_dec[static_cast<size_t>(g)] || ah < 0.15 * a_static_dec[static_cast<size_t>(g)]) {
                return false;
            }
            if (!compute_jerk_bounds(sg, vc, 0.0, hint, jl, jh)) return false;
            return std::min(-jl, jh) >= 0.20 * j_static[static_cast<size_t>(g)];
        };
        if (v_lim > 0.0 && !v_ok(v_lim)) {
            double lo_v = 0.0;
            double hi_v = v_lim;
            for (int it = 0; it < 14; ++it) {
                const double mid = 0.5 * (lo_v + hi_v);
                if (v_ok(mid)) lo_v = mid; else hi_v = mid;
            }
            v_lim = lo_v;
        }
        v_base[static_cast<size_t>(g)] = std::max(0.0, v_lim);
    }

    // Per-gridpoint multipliers adjusted by local refinement (<= 4 iterations).
    std::vector<double> v_mult(static_cast<size_t>(G), 1.0);
    std::vector<double> v_cap(static_cast<size_t>(G), 0.0);
    std::vector<double> a_dec_pt(static_cast<size_t>(G), 0.0);
    std::vector<double> j_dec_pt(static_cast<size_t>(G), 0.0);
    std::vector<double> a_dec_seg(static_cast<size_t>(G - 1), 0.0);
    std::vector<double> j_dec_seg(static_cast<size_t>(G - 1), 0.0);

    bool has_best = false;
    SubPathResult best_out;
    double best_alpha = std::numeric_limits<double>::infinity();
    int best_iters = 0;
    std::string last_fail_reason = "curved rollout did not converge";

    const double t_est = std::max(raw_ts(G - 1), 1e-4);
    const double dt_nom = std::clamp(t_est / 140.0, 0.0015, 0.015);
    constexpr int kMaxRefineIters = 4;
    double brake_aggr = 1.0;

    for (int refine_iter = 0; refine_iter < kMaxRefineIters; ++refine_iter) {
        if (is_cancelled_flag(cancel_flag)) {
            break;
        }
        if (is_deadline_exceeded(deadline)) {
            last_fail_reason = "curved jerk rollout time budget exceeded";
            break;
        }
        // Recompute v_cap and conservative per-interval braking margins (a_dec_seg, j_dec_seg).
        double max_v_cap = 0.0;
        for (int g = 0; g < G; ++g) {
            const double sg = gridpoints(g);
            const double vc = v_base[static_cast<size_t>(g)] * v_mult[static_cast<size_t>(g)];
            v_cap[static_cast<size_t>(g)] = vc;
            max_v_cap = std::max(max_v_cap, vc);

            double av_lo = 0.0, av_hi = 0.0;
            double ad = a_static_dec[static_cast<size_t>(g)];
            if (vc > 0.0 && compute_acc_bounds(sg, vc, hint, true, av_lo, av_hi)) {
                ad = std::min(ad, std::max(1e-6, -av_lo));
            }
            ad *= 0.94 * brake_aggr;

            auto eval_j_margin = [&](double a_try) -> double {
                double jm = j_static[static_cast<size_t>(g)];
                double jl = 0.0, jh = 0.0;
                if (vc > 0.0) {
                    if (compute_jerk_bounds(sg, vc, 0.0, hint, jl, jh)) {
                        jm = std::min(jm, std::min(-jl, jh));
                    } else {
                        return 0.0;
                    }
                    double am_lo = 0.0, am_hi = 0.0;
                    const double v_mid = 0.70 * vc;
                    if (compute_acc_bounds(sg, v_mid, hint, true, am_lo, am_hi)) {
                        const double a_neg = std::clamp(-0.85 * a_try, am_lo, 0.0);
                        if (compute_jerk_bounds(sg, v_mid, a_neg, hint, jl, jh)) {
                            jm = std::min(jm, std::min(-jl, jh));
                        } else {
                            return 0.0;
                        }
                        const double a_pos = std::clamp(0.85 * am_hi, 0.0, am_hi);
                        if (compute_jerk_bounds(sg, v_mid, a_pos, hint, jl, jh)) {
                            jm = std::min(jm, -jl);
                        } else {
                            return 0.0;
                        }
                    }
                }
                return jm;
            };

            double jd = eval_j_margin(ad);
            if (jd < 0.15 * j_static[static_cast<size_t>(g)]) {
                ad *= 0.5;
                jd = eval_j_margin(ad);
            }
            a_dec_pt[static_cast<size_t>(g)] = std::max(1e-6, ad);
            j_dec_pt[static_cast<size_t>(g)] =
                std::max(0.05 * j_static[static_cast<size_t>(g)], 0.92 * brake_aggr * jd);
        }
        if (max_v_cap <= 1e-9) {
            last_fail_reason = "velocity ceiling collapsed during local refinement";
            break;
        }

        for (int i = 0; i < G - 1; ++i) {
            a_dec_seg[static_cast<size_t>(i)] = std::min(a_dec_pt[static_cast<size_t>(i)], a_dec_pt[static_cast<size_t>(i + 1)]);
            j_dec_seg[static_cast<size_t>(i)] = std::min(j_dec_pt[static_cast<size_t>(i)], j_dec_pt[static_cast<size_t>(i + 1)]);
        }

        auto locate_grid = [&](double s_val, int g_hint) -> int {
            if (s_val <= gridpoints(0)) return 0;
            if (s_val >= gridpoints(G - 1)) return G - 2;
            int g = std::clamp(g_hint, 0, G - 2);
            while (g + 1 < G - 1 && s_val > gridpoints(g + 1)) ++g;
            while (g > 0 && s_val < gridpoints(g)) --g;
            return g;
        };

        auto interp_v_cap = [&](double s_val, int g) -> double {
            const double s0 = gridpoints(g);
            const double s1 = gridpoints(g + 1);
            const double frac = std::clamp((s_val - s0) / std::max(s1 - s0, 1e-18), 0.0, 1.0);
            return (1.0 - frac) * v_cap[static_cast<size_t>(g)] + frac * v_cap[static_cast<size_t>(g + 1)];
        };

        // State-aware (v1, a1) multi-step look-ahead braking safety check.
        // Uses exact local stopping early-exit: once (v1, a1) can stop cleanly to (0, 0) within
        // [s1, grid[gm]] using ONLY the braking bounds on [g1..gm-1], distant corners beyond gm
        // cannot constrain (v1, a1).
        auto is_state_braking_safe = [&](double s1, double v1, double a1, int g1,
                                         double j_local_cap = std::numeric_limits<double>::infinity()) -> bool {
            if (v1 < 0.0) return false;
            const double j_init = std::min(j_dec_seg[static_cast<size_t>(g1)], j_local_cap);
            if (j_init <= 1e-9) return false;
            const auto br0 = compute_braking_distance_scurve(
                v1, a1, 0.0, a_dec_seg[static_cast<size_t>(g1)], j_init);
            if (!br0.feasible) return false;
            const double d_zero_lb = br0.distance;

            double s_ramp = 0.0;
            if (a1 > 0.0) {
                const double t0 = a1 / std::max(j_init, 1e-9);
                s_ramp = v1 * t0 + (1.0 / 3.0) * a1 * t0 * t0;
            }

            double a_run = a_dec_seg[static_cast<size_t>(g1)];
            double j_run = j_init;
            for (int gm = g1 + 1; gm < G; ++gm) {
                a_run = std::min(a_run, a_dec_seg[static_cast<size_t>(gm - 1)]);
                j_run = std::min(j_run, j_dec_seg[static_cast<size_t>(gm - 1)]);
                const double dist_avail = gridpoints(gm) - s1;
                const double v_peak = (a1 > 0.0)
                    ? (v1 + 0.5 * a1 * a1 / std::max(j_run, 1e-9))
                    : v1;
                // Check velocity excursion peak over the arc-length spanned by the a1 -> 0 ramp.
                if (a1 > 0.0 && (gridpoints(gm - 1) - s1) <= s_ramp + 1e-12) {
                    const double local_v_lim = std::min(v_cap[static_cast<size_t>(gm - 1)], v_cap[static_cast<size_t>(gm)]);
                    if (v_peak > local_v_lim * (1.0 + 1e-5)) {
                        return false;
                    }
                }
                // Terminal stop (gm == G - 1): require exact zero-acceleration stop (v=0, a=0) via
                // state-aware S-curve braking. Interior ceiling dips (gm < G - 1): require reaching
                // v <= v_cap[gm] (allowing a <= 0 while continuing to decelerate into the corner).
                if (gm == G - 1) {
                    const auto br = compute_braking_distance_scurve(v1, a1, 0.0, a_run, j_run);
                    return br.feasible && br.distance <= dist_avail + 1e-12;
                }
                const double vm_tgt = v_cap[static_cast<size_t>(gm)];
                if (v_peak > vm_tgt + 1e-12) {
                    const double d_reach = min_distance_to_reach_speed(v1, a1, vm_tgt, a_run, j_run);
                    if (d_reach > dist_avail + 1e-12) {
                        return false;
                    }
                }
                // Exact early exit: only evaluate br_zero once dist_avail >= d_zero_lb (since
                // monotonic decrease of a_run, j_run guarantees br_zero.distance >= d_zero_lb).
                if (dist_avail + 1e-12 >= d_zero_lb) {
                    const auto br_zero = compute_braking_distance_scurve(v1, a1, 0.0, a_run, j_run);
                    if (br_zero.feasible && br_zero.distance <= dist_avail + 1e-12) {
                        break;
                    }
                }
            }
            return true;
        };

        // Stage 2b: Forward state-aware (v_s, a_s) rollout with bracket-then-bisect jerk search.
        // For moving-start tails (sd_start > 0), clamp/bisect initial speed v_init so (s=0, v_init, a=0)
        // is guaranteed braking-safe against every ahead corner and the terminal stop at s = total_s.
        double v_init = 0.0;
        if (sd_start > 0.0) {
            v_init = std::min(sd_start, v_cap[0]);
            if (v_init > 0.0 && !is_state_braking_safe(0.0, v_init, 0.0, 0)) {
                double lo_v = 0.0;
                double hi_v = v_init;
                for (int it = 0; it < 16; ++it) {
                    const double mid = 0.5 * (lo_v + hi_v);
                    if (is_state_braking_safe(0.0, mid, 0.0, 0)) lo_v = mid;
                    else hi_v = mid;
                }
                v_init = 0.99 * lo_v;
            }
        }
        std::vector<RolloutPoint> roll;
        roll.reserve(320);
        roll.push_back({0.0, 0.0, v_init, 0.0, 0.0});

        int g_cur = 0;
        int stall_steps = 0;
        bool rollout_ok = true;
        double fail_s = 0.0;
        constexpr int kMaxRolloutSteps = 900;

        for (int step = 0; step < kMaxRolloutSteps; ++step) {
            if ((step & 63) == 63 && (is_cancelled_flag(cancel_flag) || is_deadline_exceeded(deadline))) {
                rollout_ok = false;
                fail_s = roll.back().s;
                last_fail_reason = is_cancelled_flag(cancel_flag)
                    ? "curved jerk rollout cancelled"
                    : "curved jerk rollout time budget exceeded";
                break;
            }
            const auto& cur = roll.back();
            const double rem = total_s - cur.s;
            if (rem <= 1e-5 * total_s &&
                cur.v <= 1e-3 * max_v_cap + 1e-4 &&
                std::abs(cur.a) <= 0.1 * a_dec_pt[static_cast<size_t>(G - 1)] + 1e-3) {
                break;
            }
            // Phase-7 terminal ramp-out detection: once decelerating near the end on the final
            // constant-positive-jerk ramp to rest (v <= ~0.6 * a^2 / j_dec), hand directly to the
            // exact certified quintic terminal docking closure instead of stepping along the knife-edge.
            if (cur.a < -1e-4 && rem <= 0.05 * total_s) {
                const double j_loc = std::max(j_dec_seg[static_cast<size_t>(g_cur)], 1e-6);
                const double dv_ramp = 0.5 * cur.a * cur.a / j_loc;
                if (cur.v <= 1.15 * dv_ramp) {
                    break;
                }
            }
            // Adaptive step size near terminal docking to avoid overshooting total_s.
            double dt_step = dt_nom;
            if (rem <= 0.02 * total_s && cur.v > 1e-4) {
                dt_step = std::clamp(0.45 * rem / cur.v, 3e-4, dt_nom);
            } else if (rem <= 0.005 * total_s && cur.v <= 1e-4) {
                const double j_end = std::max(j_dec_pt[static_cast<size_t>(G - 1)], 1.0);
                dt_step = std::clamp(0.25 * std::cbrt(rem / j_end), 2e-4, dt_nom);
            }

            double a_now_lo = 0.0, a_now_hi = 0.0;
            double j_lo = 0.0, j_hi = 0.0;
            if (!compute_acc_bounds(cur.s, cur.v, hint, true, a_now_lo, a_now_hi) ||
                !compute_jerk_bounds(cur.s, cur.v, cur.a, hint, j_lo, j_hi)) {
                rollout_ok = false;
                fail_s = cur.s;
                last_fail_reason = "empty acc/jerk feasible interval during forward rollout";
                break;
            }

            bool step_found = false;
            double chosen_j = 0.0;
            double chosen_dt = dt_step;
            double next_s = cur.s, next_v = cur.v, next_a = cur.a;

            double dt_try = dt_step;
            for (int shrink = 0; shrink < 4; ++shrink) {
                auto probe_jerk = [&](double j_cand) -> bool {
                    double s1 = 0.0, v1 = 0.0, a1 = 0.0;
                    advance_rollout_cubic(cur.s, cur.v, cur.a, j_cand, dt_try, s1, v1, a1);
                    if (!std::isfinite(s1) || !std::isfinite(v1) || !std::isfinite(a1)) return false;
                    if (s1 < cur.s - 1e-14 || s1 > total_s + 1e-12 || v1 < -1e-12) return false;
                    v1 = std::max(0.0, v1);
                    const double s1_clamped = std::min(s1, total_s);
                    const int g1 = locate_grid(s1_clamped, g_cur);
                    // On falling v_cap intervals (v_cap[g+1] < v_cap[g]), allow the concave C^2 braking
                    // curve up to v_cap[g] inside [s_g, s_{g+1}] while is_state_braking_safe enforces
                    // reaching <= v_cap[g+1] by s_{g+1} and exact acc/jerk bounds are checked at s1.
                    const double v_cell_cap1 = std::max(v_cap[static_cast<size_t>(g1)], interp_v_cap(s1_clamped, g1));
                    if (s1_clamped < total_s - 1e-12 && v1 > v_cell_cap1 * (1.0 + 1e-6)) {
                        return false;
                    }
                    double al1 = 0.0, ah1 = 0.0, jl1 = 0.0, jh1 = 0.0;
                    if (!compute_acc_bounds(s1_clamped, v1, hint, true, al1, ah1)) return false;
                    if (a1 < al1 - 1e-9 || a1 > ah1 + 1e-9) return false;
                    if (!compute_jerk_bounds(s1_clamped, v1, a1, hint, jl1, jh1)) return false;
                    if (j_cand < jl1 - 1e-6 || j_cand > jh1 + 1e-6) return false;
                    // Recursive-feasibility check: measure actual available recovery jerk (-jl1 for a1>0,
                    // jh1 for a1<0) and pass it directly into is_state_braking_safe so braking stays
                    // conservatively certified without falsely rejecting safe interior deceleration.
                    const double j_req = j_dec_seg[static_cast<size_t>(g1)];
                    double j_local_cap = j_req;
                    if (a1 > 1e-9) {
                        if (-jl1 < 0.15 * j_req) return false;
                        j_local_cap = std::min(j_req, -jl1);
                    } else if (a1 < -1e-9) {
                        if (jh1 < 0.15 * j_req) return false;
                        j_local_cap = std::min(j_req, jh1);
                    }

                    // Midpoint continuous guard (prevents intra-step acc/jerk spikes on tight bends).
                    double sm = 0.0, vm = 0.0, am = 0.0;
                    advance_rollout_cubic(cur.s, cur.v, cur.a, j_cand, 0.5 * dt_try, sm, vm, am);
                    if (vm < -1e-12 || sm < cur.s - 1e-14 || sm > total_s + 1e-12) return false;
                    vm = std::max(0.0, vm);
                    const double sm_clamped = std::min(sm, total_s);
                    const int gm = locate_grid(sm_clamped, g_cur);
                    const double v_cell_capm = std::max(v_cap[static_cast<size_t>(gm)], interp_v_cap(sm_clamped, gm));
                    if (sm_clamped < total_s - 1e-12 && vm > v_cell_capm * (1.0 + 1e-5)) {
                        return false;
                    }
                    double alm = 0.0, ahm = 0.0, jlm = 0.0, jhm = 0.0;
                    if (!compute_acc_bounds(sm_clamped, vm, hint, true, alm, ahm)) return false;
                    if (am < alm - 1e-9 || am > ahm + 1e-9) return false;
                    if (!compute_jerk_bounds(sm_clamped, vm, am, hint, jlm, jhm)) return false;
                    if (j_cand < jlm - 1e-6 || j_cand > jhm + 1e-6) return false;

                    return is_state_braking_safe(s1_clamped, v1, a1, g1, j_local_cap);
                };

                // Critically damped ceiling tracking: when cruising near v_cap(s) with small |a|,
                // steer acceleration smoothly onto the ceiling slope a_slope = v_cap'(s) * v instead
                // of chattering ±j_max every step (which would create 1.5*j_max quintic spikes).
                const double v_cap_now = interp_v_cap(cur.s, g_cur);
                if (v_cap_now > 1e-6 && cur.v >= 0.975 * v_cap_now &&
                    std::abs(cur.a) <= 0.30 * a_dec_seg[static_cast<size_t>(g_cur)]) {
                    const double ds_look = std::max(cur.v * dt_try, 1e-6);
                    const double s_look = std::min(total_s, cur.s + ds_look);
                    const int g_look = locate_grid(s_look, g_cur);
                    const double v_cap_next = interp_v_cap(s_look, g_look);
                    const double a_slope = ((v_cap_next - v_cap_now) / ds_look) * cur.v;
                    // Critically damped PD target acceleration: avoids 2-cycle sign flips of cur.a.
                    const double v_err = (0.998 * v_cap_next) - (cur.v + 0.5 * cur.a * dt_try);
                    const double a_des = a_slope + 0.45 * (v_err / dt_try);
                    const double j_candidates[2] = {
                        std::clamp((a_des - cur.a) / dt_try, j_lo, j_hi),
                        std::clamp((a_slope - cur.a) / dt_try, j_lo, j_hi),
                    };
                    for (double j_track : j_candidates) {
                        if (probe_jerk(j_track)) {
                            double st_s = 0.0, st_v = 0.0, st_a = 0.0;
                            advance_rollout_cubic(cur.s, cur.v, cur.a, j_track, dt_try, st_s, st_v, st_a);
                            if (st_v >= 0.975 * v_cap_next) {
                                chosen_j = j_track;
                                chosen_dt = dt_try;
                                next_s = std::clamp(st_s, cur.s, total_s);
                                next_v = std::max(0.0, st_v);
                                next_a = st_a;
                                step_found = true;
                                break;
                            }
                        }
                    }
                    if (step_found) break;
                }

                // Review P1: Bracket-then-bisect search (never assumes feasibility is monotone from j_lo).
                std::array<double, 24> cands{};
                int n_cands = 0;
                auto push_cand = [&](double jc) {
                    if (!std::isfinite(jc)) return;
                    jc = std::clamp(jc, j_lo, j_hi);
                    if (n_cands < static_cast<int>(cands.size())) cands[static_cast<size_t>(n_cands++)] = jc;
                };
                push_cand(j_lo);
                push_cand(j_hi);
                push_cand(0.0);
                push_cand(-j_dec_seg[static_cast<size_t>(g_cur)]);
                push_cand(j_dec_seg[static_cast<size_t>(g_cur)]);
                push_cand(-cur.a / dt_try);
                push_cand((a_now_lo - cur.a) / dt_try);
                push_cand((a_now_hi - cur.a) / dt_try);
                constexpr int kGridProbes = 11;
                for (int p = 1; p < kGridProbes; ++p) {
                    const double frac = static_cast<double>(p) / static_cast<double>(kGridProbes);
                    push_cand(j_lo + frac * (j_hi - j_lo));
                }
                std::sort(cands.begin(), cands.begin() + n_cands);
                int unique_n = 0;
                for (int i = 0; i < n_cands; ++i) {
                    if (unique_n == 0 || cands[static_cast<size_t>(i)] - cands[static_cast<size_t>(unique_n - 1)] >
                                             1e-9 * std::max(1.0, j_hi - j_lo)) {
                        cands[static_cast<size_t>(unique_n++)] = cands[static_cast<size_t>(i)];
                    }
                }

                // Scan from highest candidate downward to bracket the upper edge of the feasible region.
                int best_idx = -1;
                for (int idx = unique_n - 1; idx >= 0; --idx) {
                    if (probe_jerk(cands[static_cast<size_t>(idx)])) {
                        best_idx = idx;
                        break;
                    }
                }
                if (best_idx >= 0) {
                    double j_ok = cands[static_cast<size_t>(best_idx)];
                    if (best_idx + 1 < unique_n) {
                        double lo_b = j_ok;
                        double hi_b = cands[static_cast<size_t>(best_idx + 1)];
                        for (int b = 0; b < 8; ++b) {
                            const double mid = 0.5 * (lo_b + hi_b);
                            if (probe_jerk(mid)) lo_b = mid; else hi_b = mid;
                        }
                        j_ok = lo_b;
                    }
                    chosen_j = j_ok;
                    chosen_dt = dt_try;
                    advance_rollout_cubic(cur.s, cur.v, cur.a, chosen_j, chosen_dt, next_s, next_v, next_a);
                    next_s = std::clamp(next_s, cur.s, total_s);
                    next_v = std::max(0.0, next_v);
                    step_found = true;
                    break;
                }
                dt_try *= 0.5;
                if (dt_try < 1e-4) break;
            }

            if (!step_found) {
                if (rem <= 0.05 * total_s) {
                    // Close enough to the end for exact certified quintic terminal docking.
                    break;
                }
                rollout_ok = false;
                fail_s = cur.s;
                last_fail_reason = "no feasible jerk bracket in forward rollout";
                break;
            }
            if (next_s <= cur.s + 1e-14 * total_s) {
                if (++stall_steps >= 4) {
                    rollout_ok = false;
                    fail_s = cur.s;
                    last_fail_reason = "forward rollout stalled";
                    break;
                }
            } else {
                stall_steps = 0;
            }
            roll.back().j = chosen_j;
            roll.push_back({cur.t + chosen_dt, next_s, next_v, next_a, 0.0});
            g_cur = locate_grid(next_s, g_cur);
        }

        // Terminal docking closure to exact (total_s, 0, 0).
        bool has_dock_quintic = false;
        double dock_h = 0.0;
        if (rollout_ok) {
            const auto& last = roll.back();
            const double rem = total_s - last.s;
            if (rem > 0.05 * total_s) {
                rollout_ok = false;
                fail_s = last.s;
                last_fail_reason = "forward rollout did not reach path end within step budget";
            } else if (rem > 1e-10 * total_s) {
                std::vector<double> ql(static_cast<size_t>(J)), q1l(static_cast<size_t>(J)), q2l(static_cast<size_t>(J));
                cpath.eval_pos_derivs(last.s, hint, ql.data(), q1l.data(), q2l.data());
                const Eigen::VectorXd& q_end = dedup_q[static_cast<size_t>(sub_end)];
                auto dock_feasible = [&](double h_cand) -> bool {
                    const double v2 = last.v * last.v;
                    for (int j = 0; j < J; ++j) {
                        const double p0 = ql[static_cast<size_t>(j)];
                        const double v0 = q1l[static_cast<size_t>(j)] * last.v;
                        const double a0 = q1l[static_cast<size_t>(j)] * last.a + q2l[static_cast<size_t>(j)] * v2;
                        const auto pk = quintic_hermite_scalar_peaks(p0, v0, a0, q_end(j), 0.0, 0.0, h_cand);
                        if (std::isfinite(velocity_limits(j)) && pk.max_vel > velocity_limits(j) * (1.0 + 1e-6)) return false;
                        if (std::isfinite(acceleration_limits(j)) && pk.max_acc > acceleration_limits(j) * (1.0 + 1e-6)) return false;
                        if (std::isfinite(safe_jmax(j)) && pk.max_jerk > safe_jmax(j) * (1.0 + 1e-6)) return false;
                    }
                    return true;
                };
                const double j_end = std::max(j_dec_pt[static_cast<size_t>(G - 1)], 1.0);
                const double h_base = std::max(1e-4, std::cbrt(rem / j_end));
                double h_lo_d = 0.0;
                double h_hi_d = -1.0;
                double h_probe = h_base * 0.25;
                for (int k = 0; k < 16; ++k) {
                    if (dock_feasible(h_probe)) {
                        h_hi_d = h_probe;
                        break;
                    }
                    h_lo_d = h_probe;
                    h_probe *= 1.6;
                    if (h_probe > 2.0) break;
                }
                if (h_hi_d > 0.0) {
                    if (h_lo_d > 0.0) {
                        for (int b = 0; b < 14; ++b) {
                            const double mid = 0.5 * (h_lo_d + h_hi_d);
                            if (dock_feasible(mid)) h_hi_d = mid; else h_lo_d = mid;
                        }
                    }
                    dock_h = h_hi_d;
                    has_dock_quintic = true;
                    roll.push_back({last.t + dock_h, total_s, 0.0, 0.0, 0.0});
                } else {
                    rollout_ok = false;
                    fail_s = last.s;
                    last_fail_reason = "terminal quintic docking exceeded bounds";
                }
            } else {
                roll.back().s = total_s;
                roll.back().v = 0.0;
                roll.back().a = 0.0;
            }
        }

        if (!rollout_ok) {
            if (refine_iter + 1 < kMaxRefineIters) {
                // Back off braking aggressiveness so look-ahead brakes earlier and gentler into
                // tight corners, plus widen upstream ceiling tightening around fail_s.
                brake_aggr *= 0.78;
                const int gf = locate_grid(fail_s, 0);
                const int g_lo_tight = std::max(0, gf - 12);
                const int g_hi_tight = std::min(G - 2, gf + 4);
                for (int g = g_lo_tight; g <= g_hi_tight; ++g) {
                    v_mult[static_cast<size_t>(g)] *= 0.88;
                }
                continue;
            }
            break;
        }

        // Stage 3: Merge original waypoints + selected rollout knots, project exact C^2 quintic, and certify.
        struct EmittedKnot {
            double t = 0.0;
            double s = 0.0;
            double v = 0.0;
            double a = 0.0;
            int dedup_idx = -1;
            int input_seg = 0;
        };
        std::vector<EmittedKnot> knots;
        knots.reserve(static_cast<size_t>(m + 96));

        std::vector<double> wp_t(static_cast<size_t>(m), 0.0);
        for (int i = 0; i < m; ++i) {
            SCurveState st;
            if (i == 0) {
                st = {0.0, 0.0, v_init, 0.0};
            } else if (i == m - 1) {
                st = {roll.back().t, total_s, 0.0, 0.0};
            } else {
                st = eval_rollout_at_s(roll, s_sub(i), total_s, has_dock_quintic, dock_h);
            }
            wp_t[static_cast<size_t>(i)] = st.t;
            const int seg_k = (i < m - 1) ? i : (m - 2);
            knots.push_back({
                st.t, st.s, st.v, st.a, i,
                dedup_seg_to_input_seg[static_cast<size_t>(sub_start + seg_k)],
            });
        }

        // Insert intermediate rollout knots inside sufficiently wide waypoint spans, prioritizing
        // rollout jerk-switch transitions so emitted quintic segments do not straddle sharp switches.
        const double T_roll = roll.back().t;
        const double dt_emit_min = std::clamp(T_roll / 64.0, 0.015, 0.040);
        const double wp_guard_dt = std::max(0.006, 0.30 * dt_emit_min);
        const size_t roll_end_idx = has_dock_quintic ? (roll.size() - 1) : roll.size();
        double last_extra_t = -1e9;
        int seg_cursor = 0;
        for (size_t r = 1; r + 1 < roll_end_idx; ++r) {
            const auto& rp = roll[r];
            while (seg_cursor + 1 < m - 1 && rp.s >= s_sub(seg_cursor + 1)) ++seg_cursor;
            const double t_left = wp_t[static_cast<size_t>(seg_cursor)];
            const double t_right = wp_t[static_cast<size_t>(seg_cursor + 1)];
            if (rp.t - t_left < wp_guard_dt || t_right - rp.t < wp_guard_dt) continue;
            const bool is_dock_anchor = (has_dock_quintic && r + 2 == roll.size());
            const double j_prev = roll[r - 1].j;
            const double j_jump = std::abs(rp.j - j_prev);
            const double j_ref = std::max(j_dec_pt[static_cast<size_t>(locate_grid(rp.s, 0))], 1.0);
            const bool is_switch = (j_jump > 0.35 * j_ref) && (rp.t - last_extra_t >= wp_guard_dt);
            if (!is_dock_anchor && !is_switch) {
                if (t_right - t_left < 1.8 * dt_emit_min || rp.t - last_extra_t < dt_emit_min) continue;
            }
            last_extra_t = rp.t;
            knots.push_back({
                rp.t, rp.s, rp.v, rp.a, -1,
                dedup_seg_to_input_seg[static_cast<size_t>(sub_start + seg_cursor)],
            });
        }

        std::sort(knots.begin(), knots.end(), [](const EmittedKnot& a, const EmittedKnot& b) {
            if (a.s != b.s) return a.s < b.s;
            return a.t < b.t;
        });

        const int K = static_cast<int>(knots.size());
        bool mono_ok = (K >= 2);
        for (int k = 0; k + 1 < K; ++k) {
            if (knots[static_cast<size_t>(k + 1)].t - knots[static_cast<size_t>(k)].t <= 1e-10) {
                mono_ok = false;
                break;
            }
        }
        if (!mono_ok) {
            last_fail_reason = "non-monotonic merged knot timestamps";
            if (refine_iter + 1 < kMaxRefineIters) {
                for (int g = 1; g < G - 1; ++g) v_mult[static_cast<size_t>(g)] *= 0.85;
                continue;
            }
            break;
        }

        TrajectoryNative traj;
        traj.spline_order = 5;
        traj.has_dt = false;
        traj.dt = 0.0;
        traj.times = Eigen::VectorXd(K);
        traj.positions = RowMatrixXd(K, J);
        traj.velocities = RowMatrixXd(K, J);
        traj.accelerations = RowMatrixXd(K, J);

        std::vector<int> local_map(static_cast<size_t>(m), 0);
        std::vector<int> seg_map(static_cast<size_t>(K - 1), 0);

        for (int i = 0; i < K; ++i) {
            const auto& kn = knots[static_cast<size_t>(i)];
            traj.times(i) = (i == 0) ? 0.0 : kn.t;
            cpath.eval_pos_derivs(kn.s, hint, q0_tmp.data(), q1_buf.data(), q2_buf.data());
            if (kn.dedup_idx >= 0) {
                traj.positions.row(i) = dedup_q[static_cast<size_t>(sub_start + kn.dedup_idx)].transpose();
                local_map[static_cast<size_t>(kn.dedup_idx)] = i;
            } else {
                for (int j = 0; j < J; ++j) traj.positions(i, j) = q0_tmp[static_cast<size_t>(j)];
            }
            const double v2 = kn.v * kn.v;
            for (int j = 0; j < J; ++j) {
                traj.velocities(i, j) = q1_buf[static_cast<size_t>(j)] * kn.v;
                traj.accelerations(i, j) = q1_buf[static_cast<size_t>(j)] * kn.a + q2_buf[static_cast<size_t>(j)] * v2;
            }
            if (i + 1 < K) seg_map[static_cast<size_t>(i)] = kn.input_seg;
        }
        if (v_init <= 1e-12) {
            traj.velocities.row(0).setZero();
            traj.accelerations.row(0).setZero();
        }
        traj.velocities.row(K - 1).setZero();
        traj.accelerations.row(K - 1).setZero();

        // Continuous Bernstein peak certification on every emitted quintic segment.
        double alpha = 1.0;
        std::vector<double> seg_alpha(static_cast<size_t>(K - 1), 1.0);
        for (int k = 0; k < K - 1; ++k) {
            const double h = traj.times(k + 1) - traj.times(k);
            double rv = 0.0, ra = 0.0, rj = 0.0;
            for (int j = 0; j < J; ++j) {
                const auto pk = quintic_hermite_scalar_peaks(
                    traj.positions(k, j), traj.velocities(k, j), traj.accelerations(k, j),
                    traj.positions(k + 1, j), traj.velocities(k + 1, j), traj.accelerations(k + 1, j),
                    h);
                if (std::isfinite(velocity_limits(j))) rv = std::max(rv, pk.max_vel / velocity_limits(j));
                if (std::isfinite(acceleration_limits(j))) ra = std::max(ra, pk.max_acc / acceleration_limits(j));
                if (std::isfinite(safe_jmax(j))) rj = std::max(rj, pk.max_jerk / safe_jmax(j));
            }
            const double ak = std::max({1.0, rv, std::sqrt(ra), std::cbrt(rj)});
            seg_alpha[static_cast<size_t>(k)] = ak;
            alpha = std::max(alpha, ak);
        }

        // Scale candidate if needed so every candidate recorded is 100% certified within bounds.
        double applied_alpha = alpha;
        if (applied_alpha > 1.0) {
            applied_alpha *= (1.0 + 1e-7);
            const double inv_a = 1.0 / applied_alpha;
            const double inv_a2 = inv_a * inv_a;
            traj.times *= applied_alpha;
            traj.velocities *= inv_a;
            traj.accelerations *= inv_a2;
        }

        const bool improved = !has_best || (traj.duration() < best_out.traj.duration() * (1.0 - 1e-4));
        if (!has_best || traj.duration() < best_out.traj.duration()) {
            has_best = true;
            best_out.traj = std::move(traj);
            best_out.local_dedup_to_row = std::move(local_map);
            best_out.seg_to_input_seg = std::move(seg_map);
            best_alpha = applied_alpha;
            best_iters = refine_iter;
        }

        if (alpha <= 1.03 || (refine_iter >= 1 && !improved && best_alpha <= 1.08)) {
            break;
        }
        if (refine_iter + 1 < kMaxRefineIters) {
            bool tightened = false;
            for (int k = 0; k < K - 1; ++k) {
                if (seg_alpha[static_cast<size_t>(k)] <= 1.01) continue;
                const double factor = 1.0 / std::clamp(seg_alpha[static_cast<size_t>(k)], 1.08, 1.65);
                const int g0 = locate_grid(knots[static_cast<size_t>(k)].s, 0);
                const int g1 = locate_grid(knots[static_cast<size_t>(k + 1)].s, g0);
                for (int g = std::max(0, g0 - 2); g <= std::min(G - 1, g1 + 2); ++g) {
                    v_mult[static_cast<size_t>(g)] *= factor;
                    tightened = true;
                }
            }
            if (!tightened) break;
        }
    }

    if (has_best && best_out.traj.duration() < step1_out.traj.duration() * (1.0 - 1e-6)) {
        best_out.diag.solve_path = ToppraSolvePath::CurvedJerkOrder5;
        best_out.diag.local_refine_iters = best_iters;
        best_out.diag.final_alpha = best_alpha;
        best_out.diag.used_fallback = false;
        best_out.diag.fallback_reason.clear();
        return best_out;
    }

    step1_out.diag.solve_path = ToppraSolvePath::Step1FallbackOrder5;
    step1_out.diag.used_fallback = true;
    step1_out.diag.local_refine_iters = kMaxRefineIters;
    if (has_best) {
        step1_out.diag.fallback_reason = "curved jerk duration did not improve over Step 1";
    } else {
        step1_out.diag.fallback_reason = last_fail_reason;
    }
    return std::move(step1_out);
}

toppra::GeometricPathPtr build_subpath_geom_path(
    const std::vector<Eigen::VectorXd>& dedup_q,
    const std::vector<double>& dedup_scale,
    int sub_start,
    int sub_end,
    toppra::Vectors& q_sub,
    toppra::Vector& s_sub,
    bool& has_interior_damping,
    const Eigen::VectorXd* start_tangent = nullptr) {
    const int m = sub_end - sub_start + 1;
    q_sub.resize(static_cast<size_t>(m));
    s_sub.resize(m);
    s_sub(0) = 0.0;
    q_sub[0] = dedup_q[static_cast<size_t>(sub_start)];
    for (int i = 1; i < m; ++i) {
        q_sub[static_cast<size_t>(i)] = dedup_q[static_cast<size_t>(sub_start + i)];
        const double ds = (q_sub[static_cast<size_t>(i)] - q_sub[static_cast<size_t>(i - 1)]).norm();
        s_sub(i) = s_sub(i - 1) + std::max(ds, 1e-12);
    }

    has_interior_damping = false;
    for (int i = 1; i < m - 1; ++i) {
        if (dedup_scale[static_cast<size_t>(sub_start + i)] < 1.0 - 1e-12) {
            has_interior_damping = true;
            break;
        }
    }

    if (!has_interior_damping) {
        toppra::BoundaryCond bc0 = (start_tangent != nullptr)
            ? toppra::BoundaryCond(1, *start_tangent)
            : toppra::BoundaryCond("natural");
        toppra::BoundaryCondFull bc{bc0, toppra::BoundaryCond("natural")};
        return std::make_shared<toppra::PiecewisePolyPath>(
            toppra::PiecewisePolyPath::CubicSpline(q_sub, s_sub, bc));
    }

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
    return std::make_shared<toppra::PiecewisePolyPath>(
        toppra::PiecewisePolyPath::CubicHermiteSpline(q_sub, t_sub, bp));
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
    double max_sdot_sq,
    double sd_start = 0.0,
    const Eigen::VectorXd* start_tangent = nullptr,
    const std::chrono::steady_clock::time_point* deadline = nullptr,
    const std::atomic<bool>* cancel_flag = nullptr) {
    if (spline_order == 5 && sd_start <= 0.0 && start_tangent == nullptr) {
        SubPathResult scurve_out;
        if (try_solve_collinear_scurve_subpath(
                dedup_q, dedup_scale, dedup_seg_to_input_seg, sub_start, sub_end,
                velocity_limits, acceleration_limits, safe_jmax, scurve_out)) {
            return scurve_out;
        }
    }
    const int m = sub_end - sub_start + 1;
    const int J = static_cast<int>(dedup_q[0].size());

    toppra::Vectors q_sub;
    toppra::Vector s_sub;
    bool has_interior_damping = false;
    toppra::GeometricPathPtr geom_path = build_subpath_geom_path(
        dedup_q, dedup_scale, sub_start, sub_end, q_sub, s_sub, has_interior_damping, start_tangent);
    const double total_s = s_sub(m - 1);

    // Construct a scalable waypoint-aligned grid so every original waypoint lands on an exact
    // gridpoint even when m > 160 (Review P2).
    const int n_segs = m - 1;
    const int min_sub = (spline_order == 3)
        ? ((n_segs >= 80) ? 1 : 2)
        : ((n_segs >= 120) ? 1 : 2);
    const int target_n = (spline_order == 3)
        ? std::max(n_segs, std::clamp(6 * n_segs, 50, 84))
        : std::max(n_segs, std::clamp(8 * n_segs, 80, 160));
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
            min_sub, 80);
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

    double eff_sd_start = std::max(0.0, sd_start);
    toppra::ReturnCode rc = algo.computePathParametrization(eff_sd_start, 0.0);
    if (rc != toppra::ReturnCode::OK && eff_sd_start > 0.0) {
        const auto& cs = algo.getParameterizationData().controllable_sets;
        if (cs.rows() > 0 && cs.cols() == 2 && std::isfinite(cs(0, 1)) && cs(0, 1) > 0.0) {
            eff_sd_start = std::min(eff_sd_start, 0.995 * std::sqrt(cs(0, 1)));
            rc = algo.computePathParametrization(eff_sd_start, 0.0);
        }
        if (rc != toppra::ReturnCode::OK) {
            eff_sd_start = 0.0;
            rc = algo.computePathParametrization(0.0, 0.0);
        }
    }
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

    // Preserve exact endpoint positions; preserve moving tail entry velocity/acceleration when eff_sd_start > 0.
    traj.positions.row(0) = q_sub[0].transpose();
    traj.positions.row(K - 1) = q_sub[static_cast<size_t>(m - 1)].transpose();
    const double v0_solved = std::sqrt(std::max(0.0, data.parametrization(0)));
    if (eff_sd_start <= 0.0 || v0_solved <= 1e-12) {
        traj.velocities.row(0).setZero();
    }
    traj.velocities.row(K - 1).setZero();

    if (spline_order == 5) {
        // Derive smooth C^2 interior knot accelerations across the emitted knots.
        for (int i = 1; i < K - 1; ++i) {
            const double h_sum = std::max(traj.times(i + 1) - traj.times(i - 1), 1e-12);
            const Eigen::RowVectorXd a_i = (traj.velocities.row(i + 1) - traj.velocities.row(i - 1)) / h_sum;
            for (int j = 0; j < J; ++j) {
                traj.accelerations(i, j) = std::clamp(a_i(j), -safe_amax(j), safe_amax(j));
            }
        }
        if (eff_sd_start <= 0.0 || v0_solved <= 1e-12) {
            traj.accelerations.row(0).setZero();
        } else {
            const Eigen::VectorXd qpp0 = geom_path->eval_single(s_sub(0), 2);
            for (int j = 0; j < J; ++j) {
                traj.accelerations(0, j) = std::clamp(qpp0(j) * v0_solved * v0_solved, -safe_amax(j), safe_amax(j));
            }
        }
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
    out.diag.solve_path = (spline_order == 5)
        ? ToppraSolvePath::StandardOrder5
        : ToppraSolvePath::StandardOrder3;
    out.diag.final_alpha = alpha;
    out.diag.used_fallback = false;
    out.diag.fallback_reason.clear();

    if (spline_order == 5) {
        // Without finite jerk limits on any joint that actually moves along this sub-path,
        // 2nd-order TOPP-RA + C^2 quintic output is the intended StandardOrder5 path (not a fallback).
        bool has_active_finite_jerk = false;
        for (int j = 0; j < J && !has_active_finite_jerk; ++j) {
            if (!std::isfinite(safe_jmax(j))) continue;
            const double q0j = dedup_q[static_cast<size_t>(sub_start)](j);
            for (int i = 1; i < m; ++i) {
                if (std::abs(dedup_q[static_cast<size_t>(sub_start + i)](j) - q0j) > 1e-12) {
                    has_active_finite_jerk = true;
                    break;
                }
            }
        }
        if (!has_active_finite_jerk) {
            return out;
        }
        return solve_curved_jerk_subpath_or_fallback(
            dedup_q, dedup_seg_to_input_seg, sub_start, sub_end,
            *geom_path, s_sub, data.gridpoints, raw_ts,
            velocity_limits, acceleration_limits, safe_jmax,
            eff_sd_start,
            std::move(out),
            deadline,
            cancel_flag);
    }
    return out;
}

struct HeadSolveResult {
    bool feasible = false;
    double h0 = 0.05;
    Eigen::VectorXd a0_used;
};

// Solve the Head Hermite/quintic blend connecting fixed (q0, v0, a0) to finalized Tail entry (q1, v1, a1).
// NEVER scales knot 0; strictly preserves user-supplied start_velocity and start_acceleration.
HeadSolveResult solve_head_segment(
    const Eigen::VectorXd& q0,
    const Eigen::VectorXd& v0,
    const Eigen::VectorXd& a0_fixed,
    bool has_a0,
    const Eigen::VectorXd& q1,
    const Eigen::VectorXd& v1,
    const Eigen::VectorXd& a1,
    const Eigen::VectorXd& velocity_limits,
    const Eigen::VectorXd& acceleration_limits,
    const Eigen::VectorXd& safe_amax,
    const Eigen::VectorXd& safe_jmax,
    int spline_order,
    const Eigen::VectorXd* lower_limits,
    const Eigen::VectorXd* upper_limits) {
    const int J = static_cast<int>(q0.size());
    const Eigen::VectorXd dq0 = q1 - q0;
    const double d0_norm = dq0.norm();
    HeadSolveResult res;
    res.a0_used = has_a0 ? a0_fixed : Eigen::VectorXd::Zero(J);

    const double v_scale = std::max(0.5 * (v0.norm() + v1.norm()), 0.25);
    const double min_a = std::max(safe_amax.minCoeff(), 1.0);
    double h_hint = (d0_norm > 1e-9)
        ? std::max(0.01, d0_norm / v_scale)
        : std::max(0.05, 4.0 * std::max(v0.norm(), 0.1) / min_a);
    res.h0 = h_hint;

    if (spline_order == 3) {
        auto h_opt = retime_detail::find_feasible_hermite_dt(
            dq0.data(), v0.data(), v1.data(), J,
            velocity_limits, acceleration_limits,
            q0.data(), q1.data(), lower_limits, upper_limits);
        if (h_opt.has_value()) {
            res.feasible = true;
            res.h0 = *h_opt;
        }
        return res;
    }

    // spline_order == 5 (C^2 quintic): if start_acceleration is fixed, ONLY test a0_fixed;
    // otherwise include the exact minimum-jerk free-a0 formula a0*(h) = (20*d - (12*v0 + 8*v1)*h + a1*h^2)/(3*h^2)
    // (which sets c3 = 0 and minimizes integral(j^2 dt)) alongside chord hints and zero.
    std::vector<Eigen::VectorXd> a0_cands;
    if (has_a0) {
        a0_cands.push_back(a0_fixed);
    } else {
        auto clamp_a0 = [&](Eigen::VectorXd a) -> Eigen::VectorXd {
            for (int j = 0; j < J; ++j) {
                const double cap = 0.95 * safe_amax(j);
                a(j) = std::clamp(a(j), -cap, cap);
                if (std::isfinite(velocity_limits(j)) &&
                    std::abs(v0(j)) >= velocity_limits(j) * (1.0 - 1e-6) &&
                    v0(j) * a(j) > 0.0) {
                    a(j) = 0.0;
                }
            }
            return a;
        };
        auto min_jerk_a0 = [&](double h_eval) -> Eigen::VectorXd {
            const double hh = std::max(h_eval, 0.02);
            Eigen::VectorXd a = (20.0 * dq0 - (12.0 * v0 + 8.0 * v1) * hh + a1 * (hh * hh)) / (3.0 * hh * hh);
            return clamp_a0(std::move(a));
        };
        a0_cands.push_back(min_jerk_a0(h_hint));
        a0_cands.push_back(min_jerk_a0(1.25 * h_hint));
        Eigen::VectorXd a0_chord = clamp_a0((v1 - v0) / std::max(h_hint, 0.05));
        a0_cands.push_back(a0_chord);
        a0_cands.push_back(Eigen::VectorXd::Zero(J));
    }

    double best_h = std::numeric_limits<double>::infinity();
    for (const auto& a0_try : a0_cands) {
        auto h_opt = retime_detail::find_feasible_quintic_dt(
            q0.data(), v0.data(), a0_try.data(),
            q1.data(), v1.data(), a1.data(),
            J, velocity_limits, acceleration_limits, safe_jmax,
            h_hint, lower_limits, upper_limits);
        if (h_opt.has_value() && *h_opt < best_h) {
            best_h = *h_opt;
            res.feasible = true;
            res.h0 = *h_opt;
            res.a0_used = a0_try;
        }
    }
    return res;
}

ToppraRetimeDiagnostics aggregate_subpath_diagnostics(const std::vector<SubPathResult>& subs, int spline_order) {
    ToppraRetimeDiagnostics agg_diag;
    agg_diag.solve_path = (spline_order == 5)
        ? ToppraSolvePath::StandardOrder5
        : ToppraSolvePath::StandardOrder3;
    agg_diag.final_alpha = 1.0;
    bool any_curved = false;
    bool any_collinear = false;
    bool any_fallback = false;
    for (const auto& sub : subs) {
        agg_diag.local_refine_iters += sub.diag.local_refine_iters;
        agg_diag.final_alpha = std::max(agg_diag.final_alpha, sub.diag.final_alpha);
        if (sub.diag.used_fallback || sub.diag.solve_path == ToppraSolvePath::Step1FallbackOrder5) {
            any_fallback = true;
            if (agg_diag.fallback_reason.empty()) {
                agg_diag.fallback_reason = sub.diag.fallback_reason.empty()
                    ? "Step 1 fallback"
                    : sub.diag.fallback_reason;
            }
        } else if (sub.diag.solve_path == ToppraSolvePath::CurvedJerkOrder5) {
            any_curved = true;
        } else if (sub.diag.solve_path == ToppraSolvePath::CollinearSCurveOrder5) {
            any_collinear = true;
        }
    }
    if (spline_order == 5) {
        if (any_fallback) {
            agg_diag.solve_path = ToppraSolvePath::Step1FallbackOrder5;
            agg_diag.used_fallback = true;
        } else if (any_curved) {
            agg_diag.solve_path = ToppraSolvePath::CurvedJerkOrder5;
            agg_diag.used_fallback = false;
            agg_diag.fallback_reason.clear();
        } else if (any_collinear) {
            agg_diag.solve_path = ToppraSolvePath::CollinearSCurveOrder5;
            agg_diag.used_fallback = false;
            agg_diag.fallback_reason.clear();
        } else {
            agg_diag.solve_path = ToppraSolvePath::StandardOrder5;
            agg_diag.used_fallback = false;
            agg_diag.fallback_reason.clear();
        }
    }
    return agg_diag;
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
    const Eigen::VectorXd* lower_limits,
    const Eigen::VectorXd* upper_limits,
    const Eigen::VectorXd* start_velocity,
    const Eigen::VectorXd* start_acceleration,
    const std::chrono::steady_clock::time_point* deadline,
    const std::atomic<bool>* cancel_flag) {
#ifndef GOBOT_PLANNING_HAS_TOPPRA
    (void)positions;
    (void)velocity_limits;
    (void)acceleration_limits;
    (void)stop_at_endpoints;
    (void)knot_velocity_scales;
    (void)jerk_limits;
    (void)spline_order;
    (void)lower_limits;
    (void)upper_limits;
    (void)start_velocity;
    (void)start_acceleration;
    (void)deadline;
    (void)cancel_flag;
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
        throw std::invalid_argument(
            "retimer='toppra' requires stop_at_endpoints=True (stationary goal; explicit moving start is supported)");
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
    if (lower_limits != nullptr && lower_limits->size() != J) {
        throw std::invalid_argument("lower_limits dimension must match joint count");
    }
    if (upper_limits != nullptr && upper_limits->size() != J) {
        throw std::invalid_argument("upper_limits dimension must match joint count");
    }
    if (start_velocity != nullptr && (start_velocity->size() != J || !start_velocity->allFinite())) {
        throw std::invalid_argument("start_velocity must be a finite vector of length num_joints");
    }
    if (start_acceleration != nullptr) {
        if (spline_order != 5) {
            throw std::invalid_argument("start_acceleration is only supported for quintic (spline_order=5) trajectories");
        }
        if (start_acceleration->size() != J || !start_acceleration->allFinite()) {
            throw std::invalid_argument("start_acceleration must be a finite vector of length num_joints");
        }
    }

    const bool has_v0 = (start_velocity != nullptr);
    const bool has_a0 = (start_acceleration != nullptr);
    const Eigen::VectorXd v0_fixed = has_v0 ? *start_velocity : Eigen::VectorXd::Zero(J);
    const Eigen::VectorXd a0_fixed = has_a0 ? *start_acceleration : Eigen::VectorXd::Zero(J);
    const bool moving_start =
        (has_v0 && v0_fixed.cwiseAbs().maxCoeff() > 0.0) ||
        (has_a0 && a0_fixed.cwiseAbs().maxCoeff() > 0.0);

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

    if (M == 1 && !moving_start) {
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
        result.diagnostics.solve_path = (spline_order == 5)
            ? ToppraSolvePath::StandardOrder5
            : ToppraSolvePath::StandardOrder3;
        result.diagnostics.local_refine_iters = 0;
        result.diagnostics.final_alpha = 1.0;
        result.diagnostics.used_fallback = false;
        result.diagnostics.fallback_reason.clear();
        return result;
    }

    // Moving-start Head-Blend + Tail-TOPP-RA (Step 2b-1):
    // Strictly solves & certifies Tail FIRST (including any Tail time scaling), then solves Head
    // against Tail's immutable finalized entry state (q1, v1, a1). NEVER scales or alters knot 0.
    if (moving_start) {
        const Eigen::VectorXd& q0 = dedup_q[0];

        // Head-only case (M == 1 stationary return-to-q0, or M == 2 direct q0 -> q1 to rest).
        if (M <= 2) {
            const Eigen::VectorXd& q1 = dedup_q[static_cast<size_t>(M - 1)];
            const Eigen::VectorXd z = Eigen::VectorXd::Zero(J);
            const HeadSolveResult head = solve_head_segment(
                q0, v0_fixed, a0_fixed, has_a0, q1, z, z,
                velocity_limits, acceleration_limits, safe_amax, safe_jmax,
                spline_order, lower_limits, upper_limits);
            result.head_feasible = head.feasible;
            TrajectoryNative traj;
            traj.spline_order = spline_order;
            traj.has_dt = false;
            traj.dt = 0.0;
            traj.times = Eigen::VectorXd(2);
            traj.times << 0.0, head.h0;
            traj.positions = RowMatrixXd(2, J);
            traj.positions.row(0) = q0.transpose();
            traj.positions.row(1) = q1.transpose();
            traj.velocities = RowMatrixXd::Zero(2, J);
            traj.velocities.row(0) = v0_fixed.transpose();
            traj.accelerations = RowMatrixXd::Zero(2, J);
            if (spline_order == 5) {
                traj.accelerations.row(0) = head.a0_used.transpose();
            } else {
                const double h = head.h0;
                for (int j = 0; j < J; ++j) {
                    const double d = q1(j) - q0(j);
                    traj.accelerations(0, j) = (6.0 * d / h - 4.0 * v0_fixed(j)) / h;
                    traj.accelerations(1, j) = (-6.0 * d / h + 2.0 * v0_fixed(j)) / h;
                }
            }
            result.trajectory = std::move(traj);
            if (M == 1) {
                result.waypoint_indices[static_cast<size_t>(T - 1)] = 1;
                result.segment_to_input_seg = {0};
            } else {
                for (int k = 0; k < T; ++k) {
                    result.waypoint_indices[static_cast<size_t>(k)] = orig_to_dedup[static_cast<size_t>(k)];
                }
                result.segment_to_input_seg = {dedup_seg_to_input_seg[0]};
            }
            result.diagnostics.solve_path = (spline_order == 5)
                ? ToppraSolvePath::StandardOrder5
                : ToppraSolvePath::StandardOrder3;
            result.diagnostics.local_refine_iters = 0;
            result.diagnostics.final_alpha = 1.0;
            result.diagnostics.used_fallback = false;
            result.diagnostics.fallback_reason.clear();
            return result;
        }

        // General moving start (M >= 3): Head connects q0 -> q1, Tail covers dedup_q[1 .. M-1].
        std::vector<int> tail_splits;
        tail_splits.push_back(1);
        for (int d = 2; d < M - 1; ++d) {
            if (dedup_has_duplicate[static_cast<size_t>(d)]) {
                dedup_scale[static_cast<size_t>(d)] = 0.0;
            }
            const bool should_split = (spline_order == 5)
                ? (dedup_scale[static_cast<size_t>(d)] < 1.0 - 1e-12)
                : (dedup_scale[static_cast<size_t>(d)] <= 1e-6);
            if (should_split) {
                tail_splits.push_back(d);
            }
        }
        tail_splits.push_back(M - 1);

        // Solve stationary trailing Tail sub-paths (s >= 1) once upfront; they do not depend on Head.
        std::vector<SubPathResult> trailing_subs;
        if (tail_splits.size() > 2) {
            trailing_subs.reserve(tail_splits.size() - 2);
            for (size_t s = 1; s + 1 < tail_splits.size(); ++s) {
                if (is_cancelled_flag(cancel_flag)) {
                    result.cancelled = true;
                    result.head_feasible = false;
                    return result;
                }
                if (is_deadline_exceeded(deadline)) {
                    result.timed_out = true;
                    result.head_feasible = false;
                    return result;
                }
                trailing_subs.push_back(solve_toppra_subpath(
                    dedup_q, dedup_scale, dedup_seg_to_input_seg,
                    tail_splits[s], tail_splits[s + 1],
                    velocity_limits, acceleration_limits,
                    safe_vmax, safe_amax, safe_jmax,
                    spline_order, max_sdot_sq, 0.0, nullptr, deadline, cancel_flag));
            }
        }

        const int t0_end = tail_splits[1];
        const Eigen::VectorXd& q1 = dedup_q[1];
        const bool junction_forced_stop = (dedup_has_duplicate[1] != 0) || (dedup_scale[1] <= 1e-6);

        // Derive a smooth, chord-consistent entry tangent at q1 from the full sub-path [0..t0_end]
        // when q0 -> q1 -> q2 continues forward smoothly (avoids artificial severed-end tangent jump
        // from building a natural spline starting at q1 alone). Keep natural BC on sharp hairpins
        // (e.g. braking-knot reversals) or forced stops at q1.
        Eigen::VectorXd smooth_t1;
        const Eigen::VectorXd* t1_bc_ptr = nullptr;
        if (!junction_forced_stop && t0_end >= 2) {
            const Eigen::VectorXd d01 = q1 - q0;
            const Eigen::VectorXd d12 = dedup_q[2] - q1;
            const double n01 = d01.norm();
            const double n12 = d12.norm();
            if (n01 > 1e-12 && n12 > 1e-12 && (d01.dot(d12) / (n01 * n12)) > 0.2) {
                toppra::Vectors q_full;
                toppra::Vector s_full;
                bool full_damped = false;
                auto full_geom = build_subpath_geom_path(
                    dedup_q, dedup_scale, 0, t0_end, q_full, s_full, full_damped, nullptr);
                if (!full_damped) {
                    smooth_t1 = full_geom->eval_single(s_full(1), 1);
                    if (smooth_t1.allFinite() && smooth_t1.norm() > 1e-9) {
                        t1_bc_ptr = &smooth_t1;
                    }
                }
            }
        }

        // Compute exact entry tangent/curvature of first Tail sub-path T_0 to estimate nominal entry speed
        // and run cheap (~20 us) Head pre-screening before invoking full Tail solves.
        toppra::Vectors q_t0;
        toppra::Vector s_t0;
        bool t0_damped = false;
        toppra::GeometricPathPtr t0_geom = build_subpath_geom_path(
            dedup_q, dedup_scale, 1, t0_end, q_t0, s_t0, t0_damped, t1_bc_ptr);
        const Eigen::VectorXd qp1 = t0_geom->eval_single(0.0, 1);
        const Eigen::VectorXd qpp1 = t0_geom->eval_single(0.0, 2);

        double v_nom = 0.0;
        double v_proj = 0.0;
        double v_par = 0.0;
        const double qp1_norm = qp1.norm();
        double a_par_est = std::max(safe_amax.minCoeff(), 1.0);
        if (!junction_forced_stop) {
            double v_cap1 = std::numeric_limits<double>::infinity();
            for (int j = 0; j < J; ++j) {
                const double q1j = std::abs(qp1(j));
                const double q2j = std::abs(qpp1(j));
                if (q1j > 1e-12 && std::isfinite(velocity_limits(j))) {
                    v_cap1 = std::min(v_cap1, velocity_limits(j) / q1j);
                }
                if (q2j > 1e-12 && std::isfinite(acceleration_limits(j))) {
                    const double c_scale = (spline_order == 5) ? 0.75 : 0.95;
                    v_cap1 = std::min(v_cap1, std::sqrt((c_scale * acceleration_limits(j)) / q2j));
                }
            }
            if (!std::isfinite(v_cap1)) v_cap1 = 1e4;
            v_cap1 *= dedup_scale[1];

            const double L0 = (q1 - q0).norm();
            const double L_tail = s_t0(s_t0.size() - 1);
            double v_reach = v_cap1;
            double v_tail_stop = v_cap1;
            if (qp1_norm > 1e-12) {
                const Eigen::VectorXd t1_hat = qp1 / qp1_norm;
                v_par = v0_fixed.dot(t1_hat);
                const double v0_norm = v0_fixed.norm();
                const double v_perp = (v0_fixed - v_par * t1_hat).norm();
                double a_par = std::numeric_limits<double>::infinity();
                for (int j = 0; j < J; ++j) {
                    if (std::abs(t1_hat(j)) > 1e-12) {
                        a_par = std::min(a_par, safe_amax(j) / std::abs(t1_hat(j)));
                    }
                }
                if (!std::isfinite(a_par)) a_par = 1e4;
                a_par_est = std::max(a_par, 1.0);
                v_tail_stop = std::sqrt(std::max(0.0, 2.0 * a_par * L_tail)) / qp1_norm;
                if (v_par >= 0.0) {
                    const double align = (v0_norm > 1e-9)
                        ? std::clamp(1.0 - 0.45 * (v_perp / v0_norm), 0.45, 1.0)
                        : 1.0;
                    v_reach = align * std::sqrt(v_par * v_par + 1.5 * a_par * L0) / qp1_norm;
                    v_proj = std::clamp(v_par / qp1_norm, 0.0, std::min(v_cap1, v_tail_stop));
                } else {
                    v_reach = 0.65 * std::sqrt(std::max(0.0, a_par * L0)) / qp1_norm;
                }
            }
            v_nom = std::max(0.0, std::min({v_cap1, v_tail_stop, v_reach}));
        }

        // Build deduplicated descending candidate entry speeds, always including exact velocity-matched
        // v_proj (for zero-jerk short cruise segments) and 0.0 (stationary junction).
        std::vector<double> sd_cands;
        auto push_cand = [&](double val) {
            if (val <= 1e-6) return;
            for (double existing : sd_cands) {
                if (std::abs(existing - val) <= 0.03 * std::max(existing, val)) return;
            }
            sd_cands.push_back(val);
        };
        if (!junction_forced_stop) {
            const double L0 = (q1 - q0).norm();
            // When already moving along the path on a short first segment (typical of online replanning),
            // try velocity-matched v_proj first so Head succeeds with minimal jerk on a single Tail solve.
            if (v_proj > 1e-6 && (L0 <= 0.25 || v_proj >= 0.65 * v_nom)) {
                push_cand(v_proj);
                push_cand(v_nom);
            } else {
                push_cand(v_nom);
                if (v_proj > 1e-6) push_cand(v_proj);
            }
            push_cand(0.75 * v_nom);
            push_cand(0.50 * v_nom);
            push_cand(0.25 * v_nom);
        }
        sd_cands.push_back(0.0);

        // Pre-screen all candidate junction speeds (~20 us each) upfront and rank them by estimated
        // total duration so the first full Tail TOPP-RA solve already targets the best candidate.
        struct ScreenedSdCand {
            double sd = 0.0;
            bool is_zero = false;
            bool pre_feasible = false;
            double pre_h0 = std::numeric_limits<double>::infinity();
            double est_total = std::numeric_limits<double>::infinity();
        };
        std::vector<ScreenedSdCand> screened;
        screened.reserve(sd_cands.size());
        for (double sd_try : sd_cands) {
            const bool is_zero = (sd_try <= 0.0);
            const Eigen::VectorXd v1_est = is_zero ? Eigen::VectorXd::Zero(J) : Eigen::VectorXd(qp1 * sd_try);
            Eigen::VectorXd a1_est = Eigen::VectorXd::Zero(J);
            if (!is_zero && spline_order == 5) {
                for (int j = 0; j < J; ++j) {
                    a1_est(j) = std::clamp(qpp1(j) * sd_try * sd_try, -safe_amax(j), safe_amax(j));
                }
            }
            const HeadSolveResult pre = solve_head_segment(
                q0, v0_fixed, a0_fixed, has_a0, q1, v1_est, a1_est,
                velocity_limits, acceleration_limits, safe_amax, safe_jmax,
                spline_order, lower_limits, upper_limits);
            if (!is_zero && !pre.feasible) continue;
            const double tail_save_est = (qp1_norm > 1e-12) ? (0.5 * sd_try * qp1_norm / a_par_est) : 0.0;
            screened.push_back({
                sd_try,
                is_zero,
                pre.feasible,
                pre.feasible ? pre.h0 : std::numeric_limits<double>::infinity(),
                pre.feasible ? (pre.h0 - tail_save_est) : std::numeric_limits<double>::infinity(),
            });
        }
        std::stable_sort(screened.begin(), screened.end(), [](const ScreenedSdCand& a, const ScreenedSdCand& b) {
            if (a.pre_feasible != b.pre_feasible) return a.pre_feasible > b.pre_feasible;
            if (std::abs(a.est_total - b.est_total) > 1e-6) return a.est_total < b.est_total;
            return a.sd > b.sd;
        });

        bool have_best = false;
        double best_total_dur = std::numeric_limits<double>::infinity();
        double best_sd = -1.0;
        int extra_solves_after_best = 0;
        SubPathResult best_tail0;
        HeadSolveResult best_head;

        // Also retain the sd=0 stationary-junction Tail+Head fallback if all candidates fail Head,
        // ensuring knot 0 is strictly preserved for downstream rejection / braking-knot insertion.
        bool have_zero_fallback = false;
        SubPathResult zero_tail0;
        HeadSolveResult zero_head;

        const double zero_head_dt_est = std::max(
            0.05, (q1 - q0).norm() / std::max(0.5 * safe_vmax.minCoeff(), 0.25));

        for (size_t ci = 0; ci < screened.size(); ++ci) {
            if (is_cancelled_flag(cancel_flag)) {
                result.cancelled = true;
                result.head_feasible = false;
                return result;
            }
            if (is_deadline_exceeded(deadline)) {
                if (have_best) {
                    break;
                }
                result.timed_out = true;
                result.head_feasible = false;
                return result;
            }
            const auto& cand = screened[ci];
            const double sd_try = cand.sd;
            const bool is_zero = cand.is_zero;

            if (have_best) {
                if (!cand.pre_feasible || extra_solves_after_best >= 1) {
                    continue;
                }
                if (sd_try < best_sd && cand.pre_h0 >= best_head.h0 - 0.015) {
                    continue;
                }
                if (sd_try > best_sd) {
                    const double max_tail_save = (qp1_norm > 1e-12)
                        ? (1.5 * ((sd_try - best_sd) * qp1_norm / a_par_est))
                        : 0.0;
                    if (cand.pre_h0 >= best_head.h0 + max_tail_save - 0.015) {
                        continue;
                    }
                }
                ++extra_solves_after_best;
            }

            // 1. Solve & fully certify Tail T_0 FIRST (including all Tail scaling).
            SubPathResult tail0 = solve_toppra_subpath(
                dedup_q, dedup_scale, dedup_seg_to_input_seg,
                1, t0_end,
                velocity_limits, acceleration_limits,
                safe_vmax, safe_amax, safe_jmax,
                spline_order, max_sdot_sq, sd_try,
                is_zero ? nullptr : t1_bc_ptr,
                deadline,
                cancel_flag);
            if (is_cancelled_flag(cancel_flag)) {
                result.cancelled = true;
                result.head_feasible = false;
                return result;
            }

            // 2. Extract immutable finalized junction state (q1, v1_actual, a1_actual) from certified Tail.
            const Eigen::VectorXd v1_actual = tail0.traj.velocities.row(0).transpose();
            const Eigen::VectorXd a1_actual = (spline_order == 5)
                ? Eigen::VectorXd(tail0.traj.accelerations.row(0).transpose())
                : Eigen::VectorXd::Zero(J);

            // 3. Solve Head segment connecting fixed (q0, v0, a0) to finalized (q1, v1_actual, a1_actual).
            const HeadSolveResult head = solve_head_segment(
                q0, v0_fixed, a0_fixed, has_a0, q1, v1_actual, a1_actual,
                velocity_limits, acceleration_limits, safe_amax, safe_jmax,
                spline_order, lower_limits, upper_limits);

            if (is_zero) {
                have_zero_fallback = true;
                zero_tail0 = tail0;
                zero_head = head;
            }

            if (head.feasible) {
                const double total_dur = head.h0 + tail0.traj.duration();
                if (!have_best || total_dur < best_total_dur) {
                    have_best = true;
                    best_total_dur = total_dur;
                    best_sd = sd_try;
                    best_tail0 = std::move(tail0);
                    best_head = head;
                }
                // Accept immediately if Head glided smoothly near physical travel/accel time; if Head
                // had to loop/stretch far past physical travel time, allow at most 1 more ranked candidate.
                const double v_avg_head = std::max(0.5 * (v0_fixed.norm() + v1_actual.norm()), 0.25);
                const double dv_head_dt = (v1_actual - v0_fixed).norm() / std::max(safe_amax.minCoeff(), 1.0);
                const double head_dt_ideal = std::max({0.05, (q1 - q0).norm() / v_avg_head, dv_head_dt});
                if (is_zero || (v_par >= 0.0 && head.h0 <= 1.85 * head_dt_ideal)) {
                    break;
                }
                if (v_par < 0.0 && head.h0 <= 1.5 * zero_head_dt_est) {
                    break;
                }
            }
        }

        SubPathResult chosen_tail0 = have_best ? std::move(best_tail0)
            : (have_zero_fallback ? std::move(zero_tail0)
                                  : solve_toppra_subpath(
                                        dedup_q, dedup_scale, dedup_seg_to_input_seg,
                                        1, t0_end,
                                        velocity_limits, acceleration_limits,
                                        safe_vmax, safe_amax, safe_jmax,
                                        spline_order, max_sdot_sq, 0.0));
        HeadSolveResult chosen_head = have_best ? best_head
            : (have_zero_fallback ? zero_head
                                  : solve_head_segment(
                                        q0, v0_fixed, a0_fixed, has_a0,
                                        q1, chosen_tail0.traj.velocities.row(0).transpose(),
                                        (spline_order == 5)
                                            ? Eigen::VectorXd(chosen_tail0.traj.accelerations.row(0).transpose())
                                            : Eigen::VectorXd::Zero(J),
                                        velocity_limits, acceleration_limits, safe_amax, safe_jmax,
                                        spline_order, lower_limits, upper_limits));

        result.head_feasible = chosen_head.feasible;
        std::vector<SubPathResult> tail_subs;
        tail_subs.reserve(1 + trailing_subs.size());
        tail_subs.push_back(std::move(chosen_tail0));
        for (auto& ts : trailing_subs) tail_subs.push_back(std::move(ts));

        int tail_rows = 1;
        for (const auto& sub : tail_subs) tail_rows += sub.traj.num_waypoints() - 1;
        const int total_rows = 1 + tail_rows;  // row 0 = q0; row 1 = shared junction q1; rows 2.. = rest of Tail

        TrajectoryNative combined;
        combined.spline_order = spline_order;
        combined.has_dt = false;
        combined.dt = 0.0;
        combined.times = Eigen::VectorXd(total_rows);
        combined.positions = RowMatrixXd(total_rows, J);
        combined.velocities = RowMatrixXd(total_rows, J);
        combined.accelerations = RowMatrixXd(total_rows, J);

        combined.times(0) = 0.0;
        combined.positions.row(0) = q0.transpose();
        combined.velocities.row(0) = v0_fixed.transpose();
        if (spline_order == 5) {
            combined.accelerations.row(0) = chosen_head.a0_used.transpose();
        } else {
            const double h = chosen_head.h0;
            const Eigen::RowVectorXd v1_row = tail_subs[0].traj.velocities.row(0);
            for (int j = 0; j < J; ++j) {
                const double d = q1(j) - q0(j);
                combined.accelerations(0, j) = (6.0 * d / h - 4.0 * v0_fixed(j) - 2.0 * v1_row(j)) / h;
            }
        }

        std::vector<int> dedup_to_row(static_cast<size_t>(M), 0);
        dedup_to_row[0] = 0;
        result.segment_to_input_seg.reserve(static_cast<size_t>(total_rows - 1));
        result.segment_to_input_seg.push_back(dedup_seg_to_input_seg[0]);

        int row_cursor = 1;
        double t_offset = chosen_head.h0;
        for (size_t s = 0; s < tail_subs.size(); ++s) {
            const auto& sub = tail_subs[s];
            const int K = sub.traj.num_waypoints();
            const int a = tail_splits[s];
            const int b = tail_splits[s + 1];
            const int start_i = (s == 0) ? 0 : 1;
            const int base_row = row_cursor;
            for (int i = start_i; i < K; ++i) {
                const int dst = base_row + i;
                combined.times(dst) = t_offset + sub.traj.times(i);
                combined.positions.row(dst) = sub.traj.positions.row(i);
                combined.velocities.row(dst) = sub.traj.velocities.row(i);
                combined.accelerations.row(dst) = sub.traj.accelerations.row(i);
            }
            if (s == 0 && spline_order == 3) {
                const double h = chosen_head.h0;
                const Eigen::RowVectorXd v1_row = sub.traj.velocities.row(0);
                for (int j = 0; j < J; ++j) {
                    const double d = q1(j) - q0(j);
                    const double a1_head = (-6.0 * d / h + 2.0 * v0_fixed(j) + 4.0 * v1_row(j)) / h;
                    combined.accelerations(1, j) = 0.5 * (a1_head + sub.traj.accelerations(0, j));
                }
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
            result.waypoint_indices[static_cast<size_t>(k)] =
                dedup_to_row[static_cast<size_t>(orig_to_dedup[static_cast<size_t>(k)])];
        }
        result.diagnostics = aggregate_subpath_diagnostics(tail_subs, spline_order);
        result.trajectory = std::move(combined);
        return result;
    }

    // Split into independent stop-to-stop sub-paths whenever an interior knot carries a duplicate
    // dwell or is damped to zero. Under spline_order == 5, also split selectively at actually damped
    // interior knots (dedup_scale < 1) so every sub-path stays a true C^2 natural CubicSpline with
    // continuous non-zero velocity across all undamped interior knots (avoiding C^1 Hermite q'' jumps
    // and avoiding stop-at-every-knot degeneration).
    std::vector<int> split_indices;
    split_indices.push_back(0);
    for (int d = 1; d < M - 1; ++d) {
        if (dedup_has_duplicate[static_cast<size_t>(d)]) {
            dedup_scale[static_cast<size_t>(d)] = 0.0;
        }
        const bool should_split = (spline_order == 5)
            ? (dedup_scale[static_cast<size_t>(d)] < 1.0 - 1e-12)
            : (dedup_scale[static_cast<size_t>(d)] <= 1e-6);
        if (should_split) {
            split_indices.push_back(d);
        }
    }
    split_indices.push_back(M - 1);

    std::vector<SubPathResult> subs;
    subs.reserve(split_indices.size() - 1);
    int total_rows = 1;
    for (size_t s = 0; s + 1 < split_indices.size(); ++s) {
        if (is_cancelled_flag(cancel_flag)) {
            result.cancelled = true;
            result.head_feasible = false;
            return result;
        }
        if (is_deadline_exceeded(deadline)) {
            result.timed_out = true;
            result.head_feasible = false;
            return result;
        }
        auto sub = solve_toppra_subpath(
            dedup_q, dedup_scale, dedup_seg_to_input_seg,
            split_indices[s], split_indices[s + 1],
            velocity_limits, acceleration_limits,
            safe_vmax, safe_amax, safe_jmax,
            spline_order, max_sdot_sq, 0.0, nullptr, deadline, cancel_flag);
        total_rows += sub.traj.num_waypoints() - 1;
        subs.push_back(std::move(sub));
    }
    result.diagnostics = aggregate_subpath_diagnostics(subs, spline_order);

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
