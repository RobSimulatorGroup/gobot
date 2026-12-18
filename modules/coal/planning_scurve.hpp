#pragma once

#include <array>
#include <cstddef>

namespace gobot::planning {

struct SCurveState {
    double t = 0.0;
    double s = 0.0;
    double v = 0.0;
    double a = 0.0;
};

struct SCurvePhase {
    double t0 = 0.0;
    double dt = 0.0;
    double s0 = 0.0;
    double s1 = 0.0;
    double v0 = 0.0;
    double a0 = 0.0;
    double j = 0.0;
};

struct SCurveProfile {
    double total_distance = 0.0;
    double total_duration = 0.0;
    double peak_velocity = 0.0;
    double peak_acceleration = 0.0;
    int num_phases = 0;
    std::array<SCurvePhase, 7> phases{};

    // Evaluate exact (t, s, v, a) at query time t in [0, total_duration].
    SCurveState eval_at_t(double t) const;

    // Evaluate exact (t, s, v, a) at arc-length s in [0, total_distance] via safeguarded
    // Newton-bisection on the monotonic cubic segment.
    SCurveState eval_at_s(double s) const;
};

struct SCurveBrakingResult {
    double distance = 0.0;              // Minimum jerk-limited braking distance >= 0
    double duration = 0.0;              // Minimum jerk-limited braking time >= 0
    double peak_velocity = 0.0;         // Maximum speed reached during braking (relevant when a0 > 0)
    double final_velocity = 0.0;        // Final speed at termination (0.0 if velocity hits zero early)
    double final_acceleration = 0.0;    // Final acceleration at termination (0.0 iff feasible)
    bool feasible = true;               // True iff reached (v_final <= v_target, a_final == 0) with v(t) >= 0 throughout
    bool overshoot_below_target = false;
    bool overshoot_below_zero = false;
};

struct SCurveBrakeProfile {
    double total_duration = 0.0;
    double final_displacement = 0.0;     // Signed displacement q(T) - q(0)
    double peak_abs_velocity = 0.0;
    double peak_abs_acceleration = 0.0;
    int num_phases = 0;
    std::array<SCurvePhase, 5> phases{};

    // Evaluate exact signed (t, s, v, a) at query time t in [0, total_duration].
    SCurveState eval_at_t(double t) const;
};

// Exact closed-form analytic minimum-time 1D rest-to-rest 7-phase S-curve solver.
// Handles all 4 regimes (trapezoidal+cruise, triangular+cruise, trapezoidal+no-cruise,
// double-triangular short distance) as well as zero and sub-micron distances.
// vmax and amax may be +inf; jmax must be finite and strictly positive.
SCurveProfile solve_scalar_scurve_rest_to_rest(
    double distance,
    double vmax,
    double amax,
    double jmax);

// Exact state-aware (v0, a0) 3rd-order jerk-limited braking distance from (v0, a0) toward
// (v_final <= v_target, a_final = 0) under deceleration acceleration limit amax_dec > 0
// and jerk limit jmax_dec > 0 (finite). Properly accounts for a0 > 0 velocity excursion
// while ramping acceleration down to zero before deceleration begins.
// Terminal contract:
// - If feasible == true: maneuver stays v(t) >= 0 throughout and finishes at
//   (final_velocity <= v_target, final_acceleration == 0).
// - If feasible == false (overshoot_below_zero == true): negative a0 drives velocity to 0
//   before acceleration can ramp back to 0; returned distance/duration/final_acceleration (< 0)
//   correspond to the first zero-velocity crossing, and callers must treat (v0, a0) as infeasible
//   for a non-reversing zero-acceleration stop.
SCurveBrakingResult compute_braking_distance_scurve(
    double v0,
    double a0,
    double v_target,
    double amax_dec,
    double jmax_dec);

// Find the largest zero-acceleration entry speed v in [0, v_cap] from which (v, a0=0) can
// brake feasibly to (v_target, a_final=0) within arc-length distance `ds` under (amax_dec, jmax_dec).
double solve_max_safe_entry_speed_scurve(
    double ds,
    double v_target,
    double v_cap,
    double amax_dec,
    double jmax_dec);

// Exact minimum-time 3rd-order jerk-limited braking profile from arbitrary signed scalar state
// (v0, a0) to rest (v_final = 0, a_final = 0) under symmetric acceleration limit amax > 0 and
// finite jerk limit jmax > 0. Handles all sign combinations including strong opposing acceleration
// (v0 * a0 < 0 with |v0| < a0^2 / (2 * jmax)) by ramping acceleration to 0 and braking the small
// reversal back to exact rest. Every phase is an exact degree-3 constant-jerk polynomial.
SCurveBrakeProfile solve_scalar_scurve_brake_to_rest(
    double v0,
    double a0,
    double amax,
    double jmax);

}  // namespace gobot::planning
