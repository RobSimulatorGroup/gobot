#include "planning_scurve.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace gobot::planning {

namespace {

inline void advance_cubic_phase(double s0, double v0, double a0, double j, double tau,
                                double& s_out, double& v_out, double& a_out) {
    const double tau2 = tau * tau;
    const double tau3 = tau2 * tau;
    s_out = s0 + v0 * tau + 0.5 * a0 * tau2 + (1.0 / 6.0) * j * tau3;
    v_out = v0 + a0 * tau + 0.5 * j * tau2;
    a_out = a0 + j * tau;
}

}  // namespace

SCurveState SCurveProfile::eval_at_t(double t) const {
    SCurveState st;
    if (num_phases <= 0 || total_duration <= 0.0) {
        st.s = total_distance;
        return st;
    }
    if (t <= 0.0) {
        st.t = 0.0;
        st.s = phases[0].s0;
        st.v = phases[0].v0;
        st.a = phases[0].a0;
        return st;
    }
    if (t >= total_duration) {
        st.t = total_duration;
        st.s = total_distance;
        const auto& last = phases[static_cast<size_t>(num_phases - 1)];
        double s_end = 0.0;
        advance_cubic_phase(last.s0, last.v0, last.a0, last.j, last.dt, s_end, st.v, st.a);
        if (std::abs(st.v) < 1e-13 * std::max(1.0, peak_velocity)) st.v = 0.0;
        if (std::abs(st.a) < 1e-13 * std::max(1.0, peak_acceleration)) st.a = 0.0;
        st.s = total_distance;
        return st;
    }
    int idx = num_phases - 1;
    for (int i = 0; i < num_phases; ++i) {
        const auto& p = phases[static_cast<size_t>(i)];
        if (t <= p.t0 + p.dt || i == num_phases - 1) {
            idx = i;
            break;
        }
    }
    const auto& p = phases[static_cast<size_t>(idx)];
    const double tau = std::clamp(t - p.t0, 0.0, p.dt);
    st.t = p.t0 + tau;
    advance_cubic_phase(p.s0, p.v0, p.a0, p.j, tau, st.s, st.v, st.a);
    st.s = std::clamp(st.s, 0.0, total_distance);
    return st;
}

SCurveState SCurveProfile::eval_at_s(double s) const {
    SCurveState st;
    if (num_phases <= 0 || total_distance <= 0.0 || s <= 0.0) {
        return st;
    }
    if (s >= total_distance) {
        st.t = total_duration;
        st.s = total_distance;
        st.v = 0.0;
        st.a = 0.0;
        return st;
    }

    // Locate the unique phase containing s (s is strictly non-decreasing across phases).
    int idx = num_phases - 1;
    for (int i = 0; i < num_phases; ++i) {
        const auto& p = phases[static_cast<size_t>(i)];
        if (s <= p.s1 || i == num_phases - 1) {
            idx = i;
            break;
        }
    }
    const auto& p = phases[static_cast<size_t>(idx)];
    if (s <= p.s0) {
        st.t = p.t0;
        st.s = p.s0;
        st.v = p.v0;
        st.a = p.a0;
        return st;
    }
    if (s >= p.s1) {
        st.t = p.t0 + p.dt;
        advance_cubic_phase(p.s0, p.v0, p.a0, p.j, p.dt, st.s, st.v, st.a);
        st.s = p.s1;
        return st;
    }

    // Safeguarded Newton-bisection on monotonic f(tau) = s(tau) - s = 0, tau in [0, p.dt].
    double lo = 0.0;
    double hi = p.dt;
    double tau = p.dt * ((s - p.s0) / std::max(p.s1 - p.s0, 1e-18));
    tau = std::clamp(tau, lo, hi);
    const double s_tol = 1e-15 * std::max(1.0, total_distance);
    for (int iter = 0; iter < 64; ++iter) {
        double s_val = 0.0, v_val = 0.0, a_val = 0.0;
        advance_cubic_phase(p.s0, p.v0, p.a0, p.j, tau, s_val, v_val, a_val);
        const double err = s_val - s;
        if (std::abs(err) <= s_tol || (hi - lo) <= 1e-15 * std::max(1.0, p.dt)) {
            st.t = p.t0 + tau;
            st.s = s;
            st.v = std::max(0.0, v_val);
            st.a = a_val;
            return st;
        }
        if (err < 0.0) {
            lo = tau;
        } else {
            hi = tau;
        }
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
    advance_cubic_phase(p.s0, p.v0, p.a0, p.j, tau, s_val, v_val, a_val);
    st.t = p.t0 + tau;
    st.s = s;
    st.v = std::max(0.0, v_val);
    st.a = a_val;
    return st;
}

SCurveProfile solve_scalar_scurve_rest_to_rest(
    double distance,
    double vmax,
    double amax,
    double jmax) {
    if (!std::isfinite(distance) || distance < 0.0) {
        throw std::invalid_argument("S-curve distance must be finite and >= 0");
    }
    if (std::isnan(vmax) || vmax <= 0.0) {
        throw std::invalid_argument("S-curve vmax must be positive (or +inf)");
    }
    if (std::isnan(amax) || amax <= 0.0) {
        throw std::invalid_argument("S-curve amax must be positive (or +inf)");
    }
    if (!std::isfinite(jmax) || jmax <= 0.0) {
        throw std::invalid_argument("S-curve jmax must be finite and positive");
    }

    SCurveProfile prof;
    prof.total_distance = distance;
    if (distance <= 0.0) {
        return prof;
    }

    double tj = 0.0;
    double ta = 0.0;
    double tv = 0.0;

    bool reached_vmax = false;
    if (std::isfinite(vmax)) {
        if (std::isfinite(amax) && vmax * jmax >= amax * amax) {
            // Case A1: Trapezoidal acceleration + cruise (7-phase candidate).
            const double tj_cand = amax / jmax;
            const double ta_cand = std::max(0.0, vmax / amax - tj_cand);
            const double d_ad = vmax * (2.0 * tj_cand + ta_cand);
            if (distance >= d_ad) {
                tj = tj_cand;
                ta = ta_cand;
                tv = (distance - d_ad) / vmax;
                reached_vmax = true;
            }
        } else {
            // Case A2: Triangular acceleration + cruise (5-phase candidate).
            const double tj_cand = std::sqrt(vmax / jmax);
            const double d_ad = 2.0 * vmax * tj_cand;
            if (distance >= d_ad) {
                tj = tj_cand;
                ta = 0.0;
                tv = (distance - d_ad) / vmax;
                reached_vmax = true;
            }
        }
    }

    if (!reached_vmax) {
        tv = 0.0;
        bool reached_amax = false;
        if (std::isfinite(amax)) {
            const double tj_a = amax / jmax;
            const double d_min_a = 2.0 * amax * tj_a * tj_a;  // 2 * A^3 / J^2
            if (distance >= d_min_a) {
                // Case B1: Trapezoidal acceleration, no cruise (6-phase).
                tj = tj_a;
                const double disc = std::max(0.0, tj * tj + 4.0 * distance / amax);
                ta = std::max(0.0, 0.5 * (-3.0 * tj + std::sqrt(disc)));
                reached_amax = true;
            }
        }
        if (!reached_amax) {
            // Case B2: Double-triangular, no cruise, no constant acceleration (4-phase).
            tj = std::cbrt(distance / (2.0 * jmax));
            ta = 0.0;
        }
    }

    const std::array<double, 7> dts = {tj, ta, tj, tv, tj, ta, tj};
    const std::array<double, 7> jerks = {jmax, 0.0, -jmax, 0.0, -jmax, 0.0, jmax};

    double t_cur = 0.0;
    double s_cur = 0.0;
    double v_cur = 0.0;
    double a_cur = 0.0;
    int count = 0;

    for (size_t i = 0; i < 7; ++i) {
        const double h = dts[i];
        if (h <= 0.0) continue;
        SCurvePhase ph;
        ph.t0 = t_cur;
        ph.dt = h;
        ph.s0 = s_cur;
        ph.v0 = v_cur;
        ph.a0 = a_cur;
        ph.j = jerks[i];
        double s_next = 0.0, v_next = 0.0, a_next = 0.0;
        advance_cubic_phase(s_cur, v_cur, a_cur, ph.j, h, s_next, v_next, a_next);
        ph.s1 = s_next;
        prof.phases[static_cast<size_t>(count++)] = ph;

        t_cur += h;
        s_cur = s_next;
        v_cur = v_next;
        a_cur = a_next;
        prof.peak_velocity = std::max(prof.peak_velocity, v_cur);
        prof.peak_acceleration = std::max(prof.peak_acceleration, std::abs(a_cur));
    }

    prof.num_phases = count;
    prof.total_duration = t_cur;
    if (count > 0) {
        prof.phases[static_cast<size_t>(count - 1)].s1 = distance;
    }
    return prof;
}

SCurveBrakingResult compute_braking_distance_scurve(
    double v0,
    double a0,
    double v_target,
    double amax_dec,
    double jmax_dec) {
    if (!std::isfinite(v0) || v0 < 0.0) {
        throw std::invalid_argument("braking v0 must be finite and >= 0");
    }
    if (!std::isfinite(a0)) {
        throw std::invalid_argument("braking a0 must be finite");
    }
    if (!std::isfinite(v_target) || v_target < 0.0) {
        throw std::invalid_argument("braking v_target must be finite and >= 0");
    }
    if (std::isnan(amax_dec) || amax_dec <= 0.0) {
        throw std::invalid_argument("braking amax_dec must be positive (or +inf)");
    }
    if (!std::isfinite(jmax_dec) || jmax_dec <= 0.0) {
        throw std::invalid_argument("braking jmax_dec must be finite and positive");
    }

    SCurveBrakingResult out;
    out.peak_velocity = v0;
    out.final_velocity = v0;

    auto append_symmetric_decel_from_zero_a = [&](double v_start) {
        const double dv = v_start - v_target;
        if (dv <= 0.0) {
            out.final_velocity = v_start;
            return;
        }
        double tj = 0.0;
        double ta = 0.0;
        if (std::isfinite(amax_dec) && dv * jmax_dec > amax_dec * amax_dec) {
            tj = amax_dec / jmax_dec;
            ta = (dv / amax_dec) - tj;
        } else {
            tj = std::sqrt(dv / jmax_dec);
            ta = 0.0;
        }
        const double t_dec = 2.0 * tj + ta;
        out.duration += t_dec;
        out.distance += 0.5 * (v_start + v_target) * t_dec;
        out.final_velocity = v_target;
    };

    if (a0 >= 0.0) {
        // Phase 0: ramp a0 -> 0 at -jmax_dec. Speed increases to v_mid during this ramp.
        const double t0 = a0 / jmax_dec;
        const double v_mid = v0 + 0.5 * a0 * t0;
        const double s0 = v0 * t0 + (1.0 / 3.0) * a0 * t0 * t0;
        out.distance = s0;
        out.duration = t0;
        out.peak_velocity = v_mid;
        append_symmetric_decel_from_zero_a(v_mid);
        return out;
    }

    // a0 < 0: currently decelerating with magnitude a_mag > 0.
    const double a_mag = -a0;
    const double t_zero = a_mag / jmax_dec;
    const double dv_min = 0.5 * a_mag * t_zero;  // minimum speed drop while ramping a0 -> 0 at +jmax_dec
    const double v_after_zero = v0 - dv_min;

    if (v_after_zero <= v_target) {
        // Immediate ramp back to a = 0 already meets or undershoots v_target.
        out.overshoot_below_target = (v_after_zero < v_target - 1e-12);
        if (v_after_zero >= 0.0) {
            out.duration = t_zero;
            out.distance = std::max(0.0, v0 * t_zero - (1.0 / 3.0) * a_mag * t_zero * t_zero);
            out.final_velocity = v_after_zero;
            return out;
        }
        // Velocity crosses zero before acceleration returns to zero: integrate up to v(tau) = 0.
        // Use cancellation-free Citardauq root 2*v0 / (a_mag + sqrt(disc)) for tiny v0.
        out.feasible = false;
        out.overshoot_below_zero = true;
        const double disc = std::max(0.0, a_mag * a_mag - 2.0 * jmax_dec * v0);
        const double denom = a_mag + std::sqrt(disc);
        const double t_stop = (denom > 0.0) ? std::clamp(2.0 * v0 / denom, 0.0, t_zero) : 0.0;
        double s_stop = 0.0, v_stop = 0.0, a_stop = 0.0;
        advance_cubic_phase(0.0, v0, -a_mag, jmax_dec, t_stop, s_stop, v_stop, a_stop);
        out.duration = t_stop;
        out.distance = std::max(0.0, s_stop);
        out.final_velocity = 0.0;
        out.final_acceleration = a_stop;
        return out;
    }

    // Need additional deceleration from (v0, -a_mag) to (v_target, 0).
    double s_cur = 0.0;
    double v_cur = v0;
    double a_cur = -a_mag;
    double t_cur = 0.0;

    // If current deceleration exceeds amax_dec, first ramp up to -amax_dec at +jmax_dec.
    if (std::isfinite(amax_dec) && a_mag > amax_dec) {
        const double t_rec = (a_mag - amax_dec) / jmax_dec;
        advance_cubic_phase(s_cur, v_cur, a_cur, jmax_dec, t_rec, s_cur, v_cur, a_cur);
        t_cur += t_rec;
        // Re-check whether ramping from -amax_dec -> 0 now suffices.
        const double t_rem_zero = amax_dec / jmax_dec;
        const double dv_rem_min = 0.5 * amax_dec * t_rem_zero;
        if (v_cur - dv_rem_min <= v_target) {
            const double v_end = v_cur - dv_rem_min;
            out.overshoot_below_target = (v_end < v_target - 1e-12);
            if (v_end >= 0.0) {
                advance_cubic_phase(s_cur, v_cur, a_cur, jmax_dec, t_rem_zero, s_cur, v_cur, a_cur);
                out.distance = std::max(0.0, s_cur);
                out.duration = t_cur + t_rem_zero;
                out.final_velocity = std::max(0.0, v_cur);
                return out;
            }
            out.feasible = false;
            out.overshoot_below_zero = true;
            const double disc = std::max(0.0, amax_dec * amax_dec - 2.0 * jmax_dec * v_cur);
            const double denom = amax_dec + std::sqrt(disc);
            const double t_stop = (denom > 0.0) ? std::clamp(2.0 * v_cur / denom, 0.0, t_rem_zero) : 0.0;
            advance_cubic_phase(s_cur, v_cur, a_cur, jmax_dec, t_stop, s_cur, v_cur, a_cur);
            out.distance = std::max(0.0, s_cur);
            out.duration = t_cur + t_stop;
            out.final_velocity = 0.0;
            out.final_acceleration = a_cur;
            return out;
        }
    }

    const double a_start_mag = std::max(0.0, -a_cur);
    const double dv = v_cur - v_target;
    double t1 = 0.0;
    double t2 = 0.0;
    double t3 = 0.0;

    bool hit_amax = false;
    if (std::isfinite(amax_dec)) {
        const double dv_reach = (amax_dec * amax_dec - 0.5 * a_start_mag * a_start_mag) / jmax_dec;
        if (dv > dv_reach) {
            t1 = std::max(0.0, (amax_dec - a_start_mag) / jmax_dec);
            t2 = (dv - dv_reach) / amax_dec;
            t3 = amax_dec / jmax_dec;
            hit_amax = true;
        }
    }
    if (!hit_amax) {
        const double a_peak = std::sqrt(std::max(a_start_mag * a_start_mag, jmax_dec * dv + 0.5 * a_start_mag * a_start_mag));
        t1 = std::max(0.0, (a_peak - a_start_mag) / jmax_dec);
        t2 = 0.0;
        t3 = a_peak / jmax_dec;
    }

    if (t1 > 0.0) {
        advance_cubic_phase(s_cur, v_cur, a_cur, -jmax_dec, t1, s_cur, v_cur, a_cur);
        t_cur += t1;
    }
    if (t2 > 0.0) {
        advance_cubic_phase(s_cur, v_cur, a_cur, 0.0, t2, s_cur, v_cur, a_cur);
        t_cur += t2;
    }
    if (t3 > 0.0) {
        advance_cubic_phase(s_cur, v_cur, a_cur, jmax_dec, t3, s_cur, v_cur, a_cur);
        t_cur += t3;
    }

    out.distance = std::max(0.0, s_cur);
    out.duration = t_cur;
    out.final_velocity = std::max(0.0, v_cur);
    return out;
}

double solve_max_safe_entry_speed_scurve(
    double ds,
    double v_target,
    double v_cap,
    double amax_dec,
    double jmax_dec) {
    if (!std::isfinite(ds) || ds < 0.0) {
        throw std::invalid_argument("solve_max_safe_entry_speed_scurve ds must be finite and >= 0");
    }
    if (!std::isfinite(v_target) || v_target < 0.0 || !std::isfinite(v_cap) || v_cap < 0.0) {
        throw std::invalid_argument("solve_max_safe_entry_speed_scurve velocities must be finite and >= 0");
    }
    if (v_cap <= v_target) return v_cap;
    if (ds <= 0.0) return std::min(v_cap, v_target);

    const auto br_cap = compute_braking_distance_scurve(v_cap, 0.0, v_target, amax_dec, jmax_dec);
    if (br_cap.feasible && br_cap.distance <= ds) {
        return v_cap;
    }

    double lo = v_target;
    double hi = v_cap;
    for (int iter = 0; iter < 28; ++iter) {
        const double mid = 0.5 * (lo + hi);
        const auto br = compute_braking_distance_scurve(mid, 0.0, v_target, amax_dec, jmax_dec);
        if (br.feasible && br.distance <= ds) {
            lo = mid;
        } else {
            hi = mid;
        }
        if (hi - lo <= 1e-12 * std::max(1.0, v_cap)) break;
    }
    return lo;
}

SCurveState SCurveBrakeProfile::eval_at_t(double t) const {
    SCurveState st;
    if (num_phases <= 0 || total_duration <= 0.0) {
        st.s = final_displacement;
        return st;
    }
    if (t <= 0.0) {
        st.t = 0.0;
        st.s = phases[0].s0;
        st.v = phases[0].v0;
        st.a = phases[0].a0;
        return st;
    }
    if (t >= total_duration) {
        st.t = total_duration;
        st.s = final_displacement;
        st.v = 0.0;
        st.a = 0.0;
        return st;
    }
    int idx = num_phases - 1;
    for (int i = 0; i < num_phases; ++i) {
        const auto& p = phases[static_cast<size_t>(i)];
        if (t <= p.t0 + p.dt || i == num_phases - 1) {
            idx = i;
            break;
        }
    }
    const auto& p = phases[static_cast<size_t>(idx)];
    const double tau = std::clamp(t - p.t0, 0.0, p.dt);
    st.t = p.t0 + tau;
    advance_cubic_phase(p.s0, p.v0, p.a0, p.j, tau, st.s, st.v, st.a);
    return st;
}

SCurveBrakeProfile solve_scalar_scurve_brake_to_rest(
    double v0,
    double a0,
    double amax,
    double jmax) {
    if (!std::isfinite(v0) || !std::isfinite(a0)) {
        throw std::invalid_argument("solve_scalar_scurve_brake_to_rest state must be finite");
    }
    if (!std::isfinite(amax) || amax <= 0.0) {
        throw std::invalid_argument("solve_scalar_scurve_brake_to_rest amax must be finite and > 0");
    }
    if (!std::isfinite(jmax) || jmax <= 0.0) {
        throw std::invalid_argument("solve_scalar_scurve_brake_to_rest jmax must be finite and > 0");
    }

    SCurveBrakeProfile prof;
    if (std::abs(v0) <= 1e-15 && std::abs(a0) <= 1e-15) {
        return prof;
    }

    const double sgn = (v0 > 1e-15 || (std::abs(v0) <= 1e-15 && a0 >= 0.0)) ? 1.0 : -1.0;
    const double v_in = sgn * v0;
    const double a_in = sgn * a0;

    double t_cur = 0.0;
    double s_cur = 0.0;
    double v_cur = v_in;
    double a_cur = a_in;
    double peak_v = std::abs(v_cur);
    double peak_a = std::abs(a_cur);

    auto append_phase = [&](double dt, double j) {
        if (dt <= 1e-14) return;
        if (prof.num_phases > 0) {
            auto& prev = prof.phases[static_cast<size_t>(prof.num_phases - 1)];
            if (std::abs(prev.j - j) <= 1e-12 * std::max(1.0, jmax)) {
                prev.dt += dt;
                advance_cubic_phase(prev.s0, prev.v0, prev.a0, prev.j, prev.dt, s_cur, v_cur, a_cur);
                prev.s1 = s_cur;
                t_cur = prev.t0 + prev.dt;
                peak_v = std::max(peak_v, std::abs(v_cur));
                peak_a = std::max(peak_a, std::abs(a_cur));
                return;
            }
        }
        SCurvePhase ph;
        ph.t0 = t_cur;
        ph.dt = dt;
        ph.s0 = s_cur;
        ph.v0 = v_cur;
        ph.a0 = a_cur;
        ph.j = j;
        advance_cubic_phase(ph.s0, ph.v0, ph.a0, ph.j, ph.dt, s_cur, v_cur, a_cur);
        ph.s1 = s_cur;
        t_cur += dt;
        peak_v = std::max(peak_v, std::abs(v_cur));
        peak_a = std::max(peak_a, std::abs(a_cur));
        prof.phases[static_cast<size_t>(prof.num_phases++)] = ph;
    };

    auto brake_from_zero_accel = [&](double v_rem) {
        const double vmag = std::abs(v_rem);
        if (vmag <= 1e-15) return;
        const double sv = (v_rem >= 0.0) ? 1.0 : -1.0;
        const double a_crit = std::sqrt(vmag * jmax);
        if (a_crit <= amax) {
            const double dt = a_crit / jmax;
            append_phase(dt, -sv * jmax);
            append_phase(dt, sv * jmax);
        } else {
            const double dt_j = amax / jmax;
            const double dt_c = std::max(0.0, (vmag - (amax * amax) / jmax) / amax);
            append_phase(dt_j, -sv * jmax);
            append_phase(dt_c, 0.0);
            append_phase(dt_j, sv * jmax);
        }
    };

    if (a_in >= 0.0) {
        // Phase 1: ramp positive acceleration to 0 at -jmax, then brake peak velocity v1 to rest.
        if (a_in > 0.0) {
            append_phase(a_in / jmax, -jmax);
        }
        brake_from_zero_accel(v_cur);
    } else {
        const double a_mag = -a_in;
        const double v_min_ramp = v_in - 0.5 * a_mag * a_mag / jmax;
        if (v_min_ramp >= 0.0 && a_mag <= amax) {
            // Can brake monotonically to rest without reversing.
            const double a_p = std::sqrt(std::max(0.0, v_in * jmax + 0.5 * a_mag * a_mag));
            if (a_p <= amax) {
                const double dt1 = std::max(0.0, (a_p - a_mag) / jmax);
                const double dt2 = a_p / jmax;
                append_phase(dt1, -jmax);
                append_phase(dt2, jmax);
            } else {
                const double dt1 = std::max(0.0, (amax - a_mag) / jmax);
                append_phase(dt1, -jmax);
                const double v_drop3 = 0.5 * amax * amax / jmax;
                const double dt2 = std::max(0.0, (v_cur - v_drop3) / amax);
                append_phase(dt2, 0.0);
                append_phase(amax / jmax, jmax);
            }
        } else {
            // Immediately ramp negative acceleration to 0 at +jmax, then brake residual velocity to rest.
            append_phase(a_mag / jmax, jmax);
            brake_from_zero_accel(v_cur);
        }
    }

    // Check interior velocity extrema inside any phase where acceleration crosses zero.
    for (int i = 0; i < prof.num_phases; ++i) {
        const auto& ph = prof.phases[static_cast<size_t>(i)];
        if (std::abs(ph.j) > 1e-15) {
            const double tau_star = -ph.a0 / ph.j;
            if (tau_star > 0.0 && tau_star < ph.dt) {
                double s_ex = 0.0, v_ex = 0.0, a_ex = 0.0;
                advance_cubic_phase(ph.s0, ph.v0, ph.a0, ph.j, tau_star, s_ex, v_ex, a_ex);
                peak_v = std::max(peak_v, std::abs(v_ex));
            }
        }
    }

    // Restore original sign.
    if (sgn < 0.0) {
        for (int i = 0; i < prof.num_phases; ++i) {
            auto& ph = prof.phases[static_cast<size_t>(i)];
            ph.s0 = -ph.s0;
            ph.s1 = -ph.s1;
            ph.v0 = -ph.v0;
            ph.a0 = -ph.a0;
            ph.j = -ph.j;
        }
        s_cur = -s_cur;
    }

    prof.total_duration = t_cur;
    prof.final_displacement = s_cur;
    prof.peak_abs_velocity = peak_v;
    prof.peak_abs_acceleration = peak_a;
    return prof;
}

}  // namespace gobot::planning
