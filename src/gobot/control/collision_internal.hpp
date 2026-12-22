/*
 * Internal real-time collision validation, retry state machine, and fail-closed
 * finalizer (v1.2 / M1.4).
 *
 * Kept intentionally free of Coal and Eigen headers so unit tests can exercise
 * the exact production retry state machine and SO(3) transform validator without
 * exporting test-only symbols in the public C ABI.
 *
 * Copyright (c) 2021-2026, RobSimulatorGroup.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef GOBOT_CONTROL_COLLISION_INTERNAL_HPP
#define GOBOT_CONTROL_COLLISION_INTERNAL_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#include "gobot/control/c_api.h"

namespace gobot::control::collision_detail {

inline constexpr double kNormalMinNorm = 1e-9;
inline constexpr double kUnitNormalTol = 1e-6;
inline constexpr double kWitnessDiffMinNorm = 1e-12;
inline constexpr double kEarlyStopMargin = 1e-6;
inline constexpr double kSeparatedDistFloor = -1e-9;
inline constexpr double kPenetratingDistCeil = 1e-5;
inline constexpr double kMaxSaneDistance = 1e100;

[[nodiscard]] inline bool Finite3(const double v[3]) noexcept {
    return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]);
}

[[nodiscard]] inline bool RangesOverlap(const void* a,
                                        std::size_t a_bytes,
                                        const void* b,
                                        std::size_t b_bytes) noexcept {
    if (a_bytes == 0U || b_bytes == 0U || a == nullptr || b == nullptr) {
        return false;
    }
    const std::uintptr_t a_start = reinterpret_cast<std::uintptr_t>(a);
    const std::uintptr_t b_start = reinterpret_cast<std::uintptr_t>(b);
    if (a_start > std::numeric_limits<std::uintptr_t>::max() - a_bytes ||
        b_start > std::numeric_limits<std::uintptr_t>::max() - b_bytes) {
        return true;
    }
    const std::uintptr_t a_end = a_start + a_bytes;
    const std::uintptr_t b_end = b_start + b_bytes;
    return a_start < b_end && b_start < a_end;
}

/* Validates a rigid 3D transform (`position` + row-major 3x3 SO(3) rotation):
 * - Checks non-null, `struct_size`, `reserved0 == 0`.
 * - Rejects NaN/Inf with `GOBOT_STATUS_NON_FINITE`.
 * - Rejects non-orthogonal, scaled, sheared, reflected (`det = -1`), or
 *   singular rotation matrices with `GOBOT_STATUS_INVALID_ARGUMENT`. */
[[nodiscard]] inline gobot_status_t ValidateTransformSo3(const gobot_transform_t* tf) noexcept {
    if (tf == nullptr) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    if (tf->struct_size != static_cast<std::uint32_t>(sizeof(gobot_transform_t))) {
        return GOBOT_STATUS_ABI_MISMATCH;
    }
    if (tf->reserved0 != 0U) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    if (!Finite3(tf->position)) {
        return GOBOT_STATUS_NON_FINITE;
    }
    const double* r = tf->rot_row_major;
    for (int i = 0; i < 9; ++i) {
        if (!std::isfinite(r[i])) {
            return GOBOT_STATUS_NON_FINITE;
        }
    }

    /* Check max_{i,j} |(R^T R - I)_{ij}| <= GOBOT_ROTATION_ORTHO_TOL. */
    for (int col_i = 0; col_i < 3; ++col_i) {
        for (int col_j = col_i; col_j < 3; ++col_j) {
            const double dot =
                r[0 * 3 + col_i] * r[0 * 3 + col_j] +
                r[1 * 3 + col_i] * r[1 * 3 + col_j] +
                r[2 * 3 + col_i] * r[2 * 3 + col_j];
            const double expected = (col_i == col_j) ? 1.0 : 0.0;
            const double err = std::fabs(dot - expected);
            if (!std::isfinite(err) || err > GOBOT_ROTATION_ORTHO_TOL) {
                return GOBOT_STATUS_INVALID_ARGUMENT;
            }
        }
    }

    /* Check det(R) close to +1 (strictly rejects reflections with det = -1). */
    const double det =
        r[0] * (r[4] * r[8] - r[5] * r[7]) -
        r[1] * (r[3] * r[8] - r[5] * r[6]) +
        r[2] * (r[3] * r[7] - r[4] * r[6]);
    if (!std::isfinite(det) || std::fabs(det - 1.0) > GOBOT_ROTATION_DET_TOL) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    return GOBOT_STATUS_OK;
}

enum class RawGjkStatus : std::int32_t {
    DidNotRun = 0,
    Failed = 1,
    NoCollisionEarlyStopped = 2,
    NoCollision = 3,
    CollisionWithPenetrationInformation = 4,
    Collision = 5,
};

enum class RawEpaStatus : std::int32_t {
    DidNotRun = 0,
    Valid = 1,
    AccuracyReached = 2,
    Failed = 3,
    OutOfFaces = 4,
    OutOfVertices = 5,
    Degenerated = 6,
    NonConvex = 7,
    InvalidHull = 8,
    FallBack = 9,
};

enum class QueryGuessMode : std::int32_t {
    Initial = 0,
    DefaultGuess = 1,
    CachedYAxis = 2,
};

struct QueryParams {
    bool swap_order = false;
    bool compute_penetration = false;
    bool relaxed_tolerance = false;
    bool use_distance_upper_bound = false;
    QueryGuessMode guess_mode = QueryGuessMode::Initial;
};

[[nodiscard]] inline bool IsUsableEpaStatus(RawEpaStatus epa) noexcept {
    switch (epa) {
        case RawEpaStatus::Valid:
        case RawEpaStatus::AccuracyReached:
            return true;
        case RawEpaStatus::DidNotRun:
        case RawEpaStatus::Failed:
        case RawEpaStatus::OutOfFaces:
        case RawEpaStatus::OutOfVertices:
        case RawEpaStatus::Degenerated:
        case RawEpaStatus::NonConvex:
        case RawEpaStatus::InvalidHull:
        case RawEpaStatus::FallBack:
        default:
            return false;
    }
}

/* Self-contained snapshot of a single distance query so status from query B
 * can never validate stale geometry left over from query A. */
struct RawQueryResult {
    gobot_status_t status = GOBOT_STATUS_INTERNAL_ERROR;
    RawGjkStatus gjk_status = RawGjkStatus::DidNotRun;
    RawEpaStatus epa_status = RawEpaStatus::DidNotRun;
    double dist = 0.0;
    double p1[3] = {0.0, 0.0, 0.0};
    double p2[3] = {0.0, 0.0, 0.0};
    double normal[3] = {0.0, 0.0, 0.0};
    bool epa_requested = false;

    [[nodiscard]] bool HasFiniteGeometry() const noexcept {
        return std::isfinite(dist) && std::fabs(dist) < kMaxSaneDistance &&
               Finite3(p1) && Finite3(p2) && Finite3(normal);
    }

    [[nodiscard]] bool IsCompleteValid() const noexcept {
        if (status != GOBOT_STATUS_OK || !HasFiniteGeometry()) {
            return false;
        }
        switch (gjk_status) {
            case RawGjkStatus::DidNotRun:
                /* Analytical pair (`Sphere-*`, `Capsule-Capsule`, `*-Halfspace`). */
                return true;
            case RawGjkStatus::NoCollision:
                return dist >= kSeparatedDistFloor;
            case RawGjkStatus::CollisionWithPenetrationInformation:
                return dist <= kPenetratingDistCeil;
            case RawGjkStatus::Collision:
                return epa_requested && IsUsableEpaStatus(epa_status) &&
                       dist <= kPenetratingDistCeil;
            case RawGjkStatus::Failed:
            case RawGjkStatus::NoCollisionEarlyStopped:
            default:
                return false;
        }
    }
};

struct ResolvedDistance {
    gobot_status_t status = GOBOT_STATUS_OK;
    bool has_accepted = false;
    bool early_stopped_beyond_bound = false;
    double early_stopped_lower_bound_m = 0.0;
    RawQueryResult accepted{};
    bool epa_invoked = false;
    std::int32_t query_count = 0;
    std::int32_t accepted_query_index = -1;
};

template <typename DispatchFn>
[[nodiscard]] ResolvedDistance ResolveDistanceStateMachine(
    DispatchFn&& dispatch,
    bool allow_early_stop = false,
    double distance_upper_bound = 0.0) {
    ResolvedDistance resolved;
    auto invoke = [&](const QueryParams& params, std::int32_t& out_index) -> RawQueryResult {
        out_index = resolved.query_count;
        resolved.query_count += 1;
        if (params.compute_penetration) {
            resolved.epa_invoked = true;
        }
        return dispatch(params);
    };

    /* Step 1: Primary query without EPA (`compute_penetration = false`). */
    std::int32_t idx0 = -1;
    const RawQueryResult first = invoke(
        QueryParams{false, false, false, allow_early_stop, QueryGuessMode::Initial}, idx0);
    if (first.status != GOBOT_STATUS_OK) {
        resolved.status = first.status;
        return resolved;
    }
    if (allow_early_stop &&
        first.gjk_status == RawGjkStatus::NoCollisionEarlyStopped &&
        std::isfinite(first.dist) &&
        first.dist >= distance_upper_bound - kEarlyStopMargin) {
        resolved.has_accepted = true;
        resolved.early_stopped_beyond_bound = true;
        resolved.early_stopped_lower_bound_m = first.dist;
        resolved.accepted_query_index = idx0;
        return resolved;
    }
    if (first.IsCompleteValid()) {
        resolved.has_accepted = true;
        resolved.accepted = first;
        resolved.accepted_query_index = idx0;
        return resolved;
    }

    /* Step 2: Primary query reported `GJK::Collision` (EPA deferred).
     * Cross-check `(B, A)` at Coal's 1e-6 tolerance before invoking EPA so
     * grazing/collinear false collisions recover exact separation without EPA. */
    if (first.gjk_status == RawGjkStatus::Collision) {
        std::int32_t idx_swap = -1;
        const RawQueryResult swap_check = invoke(
            QueryParams{true, false, true, false, QueryGuessMode::Initial}, idx_swap);
        if (swap_check.status != GOBOT_STATUS_OK) {
            resolved.status = swap_check.status;
            return resolved;
        }
        if (swap_check.IsCompleteValid()) {
            resolved.has_accepted = true;
            resolved.accepted = swap_check;
            resolved.accepted_query_index = idx_swap;
            return resolved;
        }
        if (swap_check.gjk_status == RawGjkStatus::Collision &&
            std::isfinite(swap_check.dist) &&
            swap_check.dist <= kPenetratingDistCeil) {
            std::int32_t idx_epa_ab = -1;
            const RawQueryResult epa_ab = invoke(
                QueryParams{false, true, false, false, QueryGuessMode::Initial}, idx_epa_ab);
            if (epa_ab.status != GOBOT_STATUS_OK) {
                resolved.status = epa_ab.status;
                return resolved;
            }
            if (epa_ab.IsCompleteValid() && epa_ab.dist <= kPenetratingDistCeil) {
                resolved.has_accepted = true;
                resolved.accepted = epa_ab;
                resolved.accepted_query_index = idx_epa_ab;
                return resolved;
            }

            std::int32_t idx_epa_ba = -1;
            const RawQueryResult epa_ba = invoke(
                QueryParams{true, true, true, false, QueryGuessMode::Initial}, idx_epa_ba);
            if (epa_ba.status != GOBOT_STATUS_OK) {
                resolved.status = epa_ba.status;
                return resolved;
            }
            if (epa_ba.IsCompleteValid() && epa_ba.dist <= kPenetratingDistCeil) {
                resolved.has_accepted = true;
                resolved.accepted = epa_ba;
                resolved.accepted_query_index = idx_epa_ba;
            }
            return resolved;
        }
        return resolved;
    }

    /* Step 3: Non-collision incomplete primary query: retry unbounded at Coal's
     * default tolerance across swapped order and alternate initial guesses. */
    const QueryParams retries[3] = {
        QueryParams{true, false, true, false, QueryGuessMode::Initial},
        QueryParams{false, false, true, false, QueryGuessMode::DefaultGuess},
        QueryParams{false, false, true, false, QueryGuessMode::CachedYAxis},
    };
    for (const QueryParams& retry : retries) {
        std::int32_t idx_retry = -1;
        const RawQueryResult candidate = invoke(retry, idx_retry);
        if (candidate.status != GOBOT_STATUS_OK) {
            resolved.status = candidate.status;
            return resolved;
        }
        if (candidate.IsCompleteValid()) {
            resolved.has_accepted = true;
            resolved.accepted = candidate;
            resolved.accepted_query_index = idx_retry;
            return resolved;
        }
    }

    return resolved;
}

inline void PopulateConservativeStop(const double pos_a[3],
                                     const double pos_b[3],
                                     gobot_collision_stop_reason_t reason,
                                     gobot_collision_distance_result_t* out) noexcept {
    std::memset(out, 0, sizeof(*out));
    out->struct_size = static_cast<std::uint32_t>(sizeof(*out));
    out->query_status = GOBOT_COLLISION_QUERY_CONSERVATIVE_STOP;
    out->stop_reason = reason;
    out->penetrating = 1U;
    out->normal_valid = 0U;
    out->hint_updated = 0U;
    out->distance_m = 0.0;
    out->lower_bound_m = 0.0;
    /* Explicitly zeroed [0, 0, 0] — NEVER emit a placeholder [0, 0, 1] normal! */
    out->normal_a_to_b[0] = 0.0;
    out->normal_a_to_b[1] = 0.0;
    out->normal_a_to_b[2] = 0.0;
    out->point_a[0] = pos_a[0];
    out->point_a[1] = pos_a[1];
    out->point_a[2] = pos_a[2];
    out->point_b[0] = pos_b[0];
    out->point_b[1] = pos_b[1];
    out->point_b[2] = pos_b[2];
}

inline gobot_status_t FinalizeDistanceResult(
    const ResolvedDistance& resolved,
    const double pos_a[3],
    const double pos_b[3],
    bool hint_valid,
    const double updated_hint_ray_a[3],
    gobot_collision_distance_result_t* out) noexcept {
    if (resolved.status != GOBOT_STATUS_OK) {
        return resolved.status;
    }

    if (resolved.early_stopped_beyond_bound) {
        std::memset(out, 0, sizeof(*out));
        out->struct_size = static_cast<std::uint32_t>(sizeof(*out));
        out->query_status = GOBOT_COLLISION_QUERY_BEYOND_BOUND;
        out->stop_reason = GOBOT_COLLISION_STOP_NONE;
        out->penetrating = 0U;
        out->normal_valid = 0U;
        out->distance_m = resolved.early_stopped_lower_bound_m;
        out->lower_bound_m = resolved.early_stopped_lower_bound_m;
        out->point_a[0] = pos_a[0];
        out->point_a[1] = pos_a[1];
        out->point_a[2] = pos_a[2];
        out->point_b[0] = pos_b[0];
        out->point_b[1] = pos_b[1];
        out->point_b[2] = pos_b[2];
        if (hint_valid && updated_hint_ray_a != nullptr) {
            out->hint_updated = 1U;
            out->updated_hint_ray_a[0] = updated_hint_ray_a[0];
            out->updated_hint_ray_a[1] = updated_hint_ray_a[1];
            out->updated_hint_ray_a[2] = updated_hint_ray_a[2];
        }
        return GOBOT_STATUS_OK;
    }

    if (!resolved.has_accepted || !resolved.accepted.IsCompleteValid()) {
        PopulateConservativeStop(
            pos_a, pos_b, GOBOT_COLLISION_STOP_SOLVER_UNCONVERGED, out);
        return GOBOT_STATUS_OK;
    }

    const double dist = resolved.accepted.dist;
    const double* p1 = resolved.accepted.p1;
    const double* p2 = resolved.accepted.p2;
    const double* n = resolved.accepted.normal;

    const double n_norm = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    bool normal_ok = std::isfinite(n_norm) && n_norm > kNormalMinNorm;
    double unit_n[3] = {0.0, 0.0, 0.0};

    if (normal_ok) {
        unit_n[0] = n[0] / n_norm;
        unit_n[1] = n[1] / n_norm;
        unit_n[2] = n[2] / n_norm;
        if (dist > kWitnessDiffMinNorm) {
            const double dx = p2[0] - p1[0];
            const double dy = p2[1] - p1[1];
            const double dz = p2[2] - p1[2];
            const double diff_len = std::sqrt(dx * dx + dy * dy + dz * dz);
            const double dot = dx * unit_n[0] + dy * unit_n[1] + dz * unit_n[2];
            if (diff_len > kWitnessDiffMinNorm && dot < 0.0) {
                unit_n[0] = -unit_n[0];
                unit_n[1] = -unit_n[1];
                unit_n[2] = -unit_n[2];
            }
        }
    } else if (dist > kWitnessDiffMinNorm) {
        const double dx = p2[0] - p1[0];
        const double dy = p2[1] - p1[1];
        const double dz = p2[2] - p1[2];
        const double diff_len = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (std::isfinite(diff_len) && diff_len > kWitnessDiffMinNorm) {
            unit_n[0] = dx / diff_len;
            unit_n[1] = dy / diff_len;
            unit_n[2] = dz / diff_len;
            normal_ok = true;
        }
    }

    if (!normal_ok || !Finite3(unit_n)) {
        PopulateConservativeStop(
            pos_a, pos_b, GOBOT_COLLISION_STOP_DEGENERATE_NORMAL, out);
        return GOBOT_STATUS_OK;
    }

    std::memset(out, 0, sizeof(*out));
    out->struct_size = static_cast<std::uint32_t>(sizeof(*out));
    out->query_status = GOBOT_COLLISION_QUERY_CERTIFIED;
    out->stop_reason = GOBOT_COLLISION_STOP_NONE;
    out->penetrating = (dist <= 0.0) ? 1U : 0U;
    out->normal_valid = 1U;
    out->distance_m = dist;
    out->lower_bound_m = dist;
    out->normal_a_to_b[0] = unit_n[0];
    out->normal_a_to_b[1] = unit_n[1];
    out->normal_a_to_b[2] = unit_n[2];
    out->point_a[0] = p1[0];
    out->point_a[1] = p1[1];
    out->point_a[2] = p1[2];
    out->point_b[0] = p2[0];
    out->point_b[1] = p2[1];
    out->point_b[2] = p2[2];
    if (hint_valid && updated_hint_ray_a != nullptr) {
        out->hint_updated = 1U;
        out->updated_hint_ray_a[0] = updated_hint_ray_a[0];
        out->updated_hint_ray_a[1] = updated_hint_ray_a[1];
        out->updated_hint_ray_a[2] = updated_hint_ray_a[2];
    }
    return GOBOT_STATUS_OK;
}

}  // namespace gobot::control::collision_detail

#endif  // GOBOT_CONTROL_COLLISION_INTERNAL_HPP
