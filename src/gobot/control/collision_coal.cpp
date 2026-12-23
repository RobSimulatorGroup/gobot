/*
 * Gobot standalone control SDK real-time Coal v3.0.4 collision backend &
 * authoritative C++ geometric query helpers (v1.2 / M1.4).
 *
 * Isolation & safety guarantees:
 * - Coal headers are included privately under `#define coal gobot_coal_rt`
 *   (immediately `#undef`-ed afterwards) matching `gobot_vendored_coal`, so
 *   static `libgobot.a` and dynamic `libgobot.so` contain ZERO `namespace coal`
 *   symbols and coexist safely with planning `libcoal.so` in the same process.
 * - Compiled with `-ffp-contract=off -fno-fast-math -fno-unsafe-math-optimizations`
 *   and `-fexceptions` (wrapped in `try/catch(...)` at every `extern "C"` exit).
 * - Pre-allocates EPA vertex/face storage once at `gobot_collision_solver_create`
 *   via `epa.reset(epa_max_iterations, epa_tolerance)` and dispatches directly
 *   through `ShapeShapeDistance<S1, S2>` (NEVER calling `coal::distance()`),
 *   guaranteeing 0 hot-loop heap allocations even on the first penetrating query.
 * - Every entry point validates the calling thread's IEEE-754 FP environment
 *   (`FE_TONEAREST`, zero FTZ/DAZ), validates transform finiteness and SO(3)
 *   orthogonality/det=+1, leaves outputs untouched on non-OK status, and emits
 *   explicit `CONSERVATIVE_STOP` with zeroed `[0, 0, 0]` normal on unconverged
 *   or degenerate queries.
 *
 * Copyright (c) 2021-2026, RobSimulatorGroup.
 * SPDX-License-Identifier: Apache-2.0
 */

#if defined(__FAST_MATH__)
#error "Gobot control SDK must not be compiled with -ffast-math or -Ofast"
#endif
#if defined(__FINITE_MATH_ONLY__) && (__FINITE_MATH_ONLY__ != 0)
#error "Gobot control SDK requires strict IEEE-754 NaN/Inf semantics (-fno-finite-math-only)"
#endif

#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

#include "alloc_check.hpp"
#include "collision_internal.hpp"
#include "fp_env_check.hpp"
#include "gobot/control/c_api.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

#if defined(__SSE2__) && !defined(GOBOT_CONTROL_DISABLE_SIMD)
#define GOBOT_CONTROL_USE_SSE2 1
#include <emmintrin.h>
#else
#define GOBOT_CONTROL_USE_SSE2 0
#endif

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-anon-enum-enum-conversion"
#pragma clang diagnostic ignored "-Wunused-parameter"
#pragma clang diagnostic ignored "-Wsign-compare"
#pragma clang diagnostic ignored "-Wpedantic"
#pragma clang diagnostic ignored "-Wshadow"
#pragma clang diagnostic ignored "-Wignored-qualifiers"
#pragma clang diagnostic ignored "-Wdeprecated-copy"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wpedantic"
#pragma GCC diagnostic ignored "-Wignored-qualifiers"
#pragma GCC diagnostic ignored "-Wdeprecated-copy"
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wunused-but-set-variable"
#pragma GCC diagnostic ignored "-Wunused-variable"
#endif
#include <Eigen/Core>

#define coal gobot_coal_rt
#include "coal/config.hh"
#include "coal/internal/shape_shape_func.h"
#include "coal/narrowphase/narrowphase.h"
#include "coal/shape/geometric_shapes.h"
#undef coal

#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

static_assert(EIGEN_WORLD_VERSION == 3 && EIGEN_MAJOR_VERSION == 4 && EIGEN_MINOR_VERSION == 0,
              "Gobot control SDK requires pinned vendored Eigen 3.4.0");
static_assert(COAL_MAJOR_VERSION == 3 && COAL_MINOR_VERSION == 0 && COAL_PATCH_VERSION == 4,
              "Gobot control SDK requires pinned vendored real-time Coal 3.0.4");
#ifndef EIGEN_MPL2_ONLY
#error "Gobot control SDK must be compiled with EIGEN_MPL2_ONLY"
#endif

/* C ABI v1.2 zero-padding struct layout locks. */
static_assert(sizeof(gobot_collision_shape_kind_t) == 4, "shape_kind must be 32-bit");
static_assert(sizeof(gobot_collision_query_status_t) == 4, "query_status must be 32-bit");
static_assert(sizeof(gobot_collision_stop_reason_t) == 4, "stop_reason must be 32-bit");
static_assert(sizeof(gobot_transform_t) == 104, "gobot_transform_t layout changed");
static_assert(offsetof(gobot_transform_t, position) == 8, "gobot_transform_t position offset");
static_assert(offsetof(gobot_transform_t, rot_row_major) == 32, "gobot_transform_t rot offset");
static_assert(sizeof(gobot_aabb_t) == 56, "gobot_aabb_t layout changed");
static_assert(sizeof(gobot_collision_local_bounds_t) == 88, "local_bounds layout changed");
static_assert(sizeof(gobot_collision_halfspace_world_t) == 40, "halfspace_world layout changed");
static_assert(sizeof(gobot_collision_solver_config_t) == 32, "solver_config layout changed");
static_assert(sizeof(gobot_collision_query_options_t) == 48, "query_options layout changed");
static_assert(sizeof(gobot_collision_distance_result_t) == 136, "distance_result layout changed");
static_assert(offsetof(gobot_collision_distance_result_t, distance_m) == 24,
              "distance_result distance_m offset");
static_assert(offsetof(gobot_collision_distance_result_t, normal_a_to_b) == 40,
              "distance_result normal offset");
static_assert(sizeof(gobot_collision_pair_index_t) == 8, "pair_index layout changed");
static_assert(sizeof(gobot_collision_broad_phase_result_t) == 16,
              "broad_phase_result layout changed");
static_assert(sizeof(gobot_collision_batch_query_t) == 56, "batch_query layout changed");
static_assert(sizeof(gobot_collision_witness_context_t) == 88, "witness_context layout changed");

namespace rt_coal = ::gobot_coal_rt;

namespace {

using gobot::control::alloc_detail::SolveAllocScope;
using gobot::control::collision_detail::FinalizeDistanceResult;
using gobot::control::collision_detail::Finite3;
using gobot::control::collision_detail::QueryGuessMode;
using gobot::control::collision_detail::QueryParams;
using gobot::control::collision_detail::RangesOverlap;
using gobot::control::collision_detail::RawEpaStatus;
using gobot::control::collision_detail::RawGjkStatus;
using gobot::control::collision_detail::RawQueryResult;
using gobot::control::collision_detail::ResolvedDistance;
using gobot::control::collision_detail::ResolveDistanceStateMachine;
using gobot::control::collision_detail::ValidateTransformSo3;
using gobot::control::detail::CheckThreadFpEnvFast;

std::atomic<std::uint64_t> g_next_shape_id{1ULL};

/* Concrete ConvexBase initialized directly from a vertex cloud with
 * `neighbors == nullptr` so Coal's GJK/EPA uses the zero-allocation linear
 * support mapping without Qhull or `visited` vector allocations. */
class PointCloudConvex final : public rt_coal::ConvexBase {
  public:
    PointCloudConvex(std::shared_ptr<std::vector<rt_coal::Vec3s>> pts, double swept_sphere_radius)
        : rt_coal::ConvexBase() {
        const auto num_pts = static_cast<unsigned int>(pts->size());
        this->initialize(std::move(pts), num_pts);
        this->setSweptSphereRadius(swept_sphere_radius);
        this->computeLocalAABB();
    }
};

inline bool FiniteVec3(const rt_coal::Vec3s& v) noexcept {
    return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]);
}

inline rt_coal::Transform3s MakeCoalTransform(const gobot_transform_t& tf) noexcept {
    const double* r = tf.rot_row_major;
    rt_coal::Matrix3s rot;
    rot(0, 0) = r[0];
    rot(0, 1) = r[1];
    rot(0, 2) = r[2];
    rot(1, 0) = r[3];
    rot(1, 1) = r[4];
    rot(1, 2) = r[5];
    rot(2, 0) = r[6];
    rot(2, 1) = r[7];
    rot(2, 2) = r[8];
    return rt_coal::Transform3s(
        rot, rt_coal::Vec3s(tf.position[0], tf.position[1], tf.position[2]));
}

inline void TransformPoint(const gobot_transform_t& tf,
                           const double local[3],
                           double out[3]) noexcept {
    const double* r = tf.rot_row_major;
    out[0] = tf.position[0] + r[0] * local[0] + r[1] * local[1] + r[2] * local[2];
    out[1] = tf.position[1] + r[3] * local[0] + r[4] * local[1] + r[5] * local[2];
    out[2] = tf.position[2] + r[6] * local[0] + r[7] * local[1] + r[8] * local[2];
}

inline void InverseRotateVec(const gobot_transform_t& tf,
                             const double v[3],
                             double out[3]) noexcept {
    const double* r = tf.rot_row_major;
    out[0] = r[0] * v[0] + r[3] * v[1] + r[6] * v[2];
    out[1] = r[1] * v[0] + r[4] * v[1] + r[7] * v[2];
    out[2] = r[2] * v[0] + r[5] * v[1] + r[8] * v[2];
}

inline void InverseTransformPoint(const gobot_transform_t& tf,
                                  const double p[3],
                                  double out[3]) noexcept {
    const double rel[3] = {
        p[0] - tf.position[0],
        p[1] - tf.position[1],
        p[2] - tf.position[2],
    };
    InverseRotateVec(tf, rel, out);
}

inline RawGjkStatus EncodeGjkStatus(rt_coal::details::GJK::Status s) noexcept {
    switch (s) {
        case rt_coal::details::GJK::DidNotRun:
            return RawGjkStatus::DidNotRun;
        case rt_coal::details::GJK::Failed:
            return RawGjkStatus::Failed;
        case rt_coal::details::GJK::NoCollisionEarlyStopped:
            return RawGjkStatus::NoCollisionEarlyStopped;
        case rt_coal::details::GJK::NoCollision:
            return RawGjkStatus::NoCollision;
        case rt_coal::details::GJK::CollisionWithPenetrationInformation:
            return RawGjkStatus::CollisionWithPenetrationInformation;
        case rt_coal::details::GJK::Collision:
            return RawGjkStatus::Collision;
        default:
            return RawGjkStatus::Failed;
    }
}

inline RawEpaStatus EncodeEpaStatus(rt_coal::details::EPA::Status s) noexcept {
    switch (s) {
        case rt_coal::details::EPA::Status::DidNotRun:
            return RawEpaStatus::DidNotRun;
        case rt_coal::details::EPA::Status::Valid:
            return RawEpaStatus::Valid;
        case rt_coal::details::EPA::Status::AccuracyReached:
            return RawEpaStatus::AccuracyReached;
        case rt_coal::details::EPA::Status::Failed:
            return RawEpaStatus::Failed;
        case rt_coal::details::EPA::Status::OutOfFaces:
            return RawEpaStatus::OutOfFaces;
        case rt_coal::details::EPA::Status::OutOfVertices:
            return RawEpaStatus::OutOfVertices;
        case rt_coal::details::EPA::Status::Degenerated:
            return RawEpaStatus::Degenerated;
        case rt_coal::details::EPA::Status::NonConvex:
            return RawEpaStatus::NonConvex;
        case rt_coal::details::EPA::Status::InvalidHull:
            return RawEpaStatus::InvalidHull;
        case rt_coal::details::EPA::Status::FallBack:
            return RawEpaStatus::FallBack;
        default:
            return RawEpaStatus::Failed;
    }
}

}  // namespace

struct gobot_collision_shape_t {
    std::uint64_t id = 0ULL;
    gobot_collision_shape_kind_t kind = GOBOT_COLLISION_SHAPE_SPHERE;
    std::unique_ptr<rt_coal::ShapeBase> geom;
    bool is_bounded = false;
    double aabb_min[3] = {0.0, 0.0, 0.0};
    double aabb_max[3] = {0.0, 0.0, 0.0};
    double sphere_center[3] = {0.0, 0.0, 0.0};
    double sphere_radius = 0.0;

    /* Immutable exact local-core geometry parameters for authoritative C++
     * transformed AABB, halfspace, broad-phase, and witness overhang helpers. */
    double param[3] = {0.0, 0.0, 0.0};
    double halfspace_offset = 0.0;
    double swept_sphere_radius = 0.0;
    double convex_max_abs_coord = 0.0;
    std::vector<double> convex_xs;
    std::vector<double> convex_ys;
    std::vector<double> convex_zs;
};

struct gobot_collision_solver_t {
    rt_coal::GJKSolver gjk;
    gobot_collision_solver_config_t config;
};

enum class BroadPhaseCachedKind : std::uint8_t {
    Invalid = 0U,
    Bounded = 1U,
    Halfspace = 2U,
};

struct BroadPhaseCachedShape {
    /* World bounding-sphere center (Bounded) or world unit normal (Halfspace). */
    double vec[3] = {0.0, 0.0, 0.0};
    /* Bounding-sphere radius (Bounded) or world plane offset (Halfspace). */
    double scalar = 0.0;
    BroadPhaseCachedKind kind = BroadPhaseCachedKind::Invalid;
    std::uint8_t pad[7] = {0U, 0U, 0U, 0U, 0U, 0U, 0U};
};

struct gobot_collision_broad_phase_workspace_t {
    std::uint64_t capacity = 0ULL;
    std::vector<BroadPhaseCachedShape> shapes;
};

namespace {

gobot_collision_shape_t* WrapShape(gobot_collision_shape_kind_t kind,
                                   std::unique_ptr<rt_coal::ShapeBase> geom,
                                   bool is_bounded,
                                   const double param[3],
                                   double halfspace_offset,
                                   double swept_sphere_radius,
                                   std::vector<double> convex_xs = {},
                                   std::vector<double> convex_ys = {},
                                   std::vector<double> convex_zs = {}) {
    auto out = std::make_unique<gobot_collision_shape_t>();
    out->id = g_next_shape_id.fetch_add(1ULL, std::memory_order_relaxed);
    out->kind = kind;
    out->is_bounded = is_bounded;
    out->param[0] = param[0];
    out->param[1] = param[1];
    out->param[2] = param[2];
    out->halfspace_offset = halfspace_offset;
    out->swept_sphere_radius = swept_sphere_radius;
    out->convex_xs = std::move(convex_xs);
    out->convex_ys = std::move(convex_ys);
    out->convex_zs = std::move(convex_zs);
    double max_abs_coord = 0.0;
    for (std::size_t k = 0; k < out->convex_xs.size(); ++k) {
        max_abs_coord = std::max(max_abs_coord, std::fabs(out->convex_xs[k]));
        max_abs_coord = std::max(max_abs_coord, std::fabs(out->convex_ys[k]));
        max_abs_coord = std::max(max_abs_coord, std::fabs(out->convex_zs[k]));
    }
    out->convex_max_abs_coord = max_abs_coord;

    if (is_bounded) {
        geom->computeLocalAABB();
        const double ssr = geom->getSweptSphereRadius();
        for (int k = 0; k < 3; ++k) {
            out->aabb_min[k] = geom->aabb_local.min_[k] - ssr;
            out->aabb_max[k] = geom->aabb_local.max_[k] + ssr;
            out->sphere_center[k] = 0.5 * (out->aabb_min[k] + out->aabb_max[k]);
        }
        const double hx = 0.5 * (out->aabb_max[0] - out->aabb_min[0]);
        const double hy = 0.5 * (out->aabb_max[1] - out->aabb_min[1]);
        const double hz = 0.5 * (out->aabb_max[2] - out->aabb_min[2]);
        const double r2 = hx * hx + hy * hy + hz * hz;
        out->sphere_radius = std::isfinite(r2) ? std::sqrt(r2) : std::hypot(hx, hy, hz);
        if (!Finite3(out->aabb_min) || !Finite3(out->aabb_max) ||
            !Finite3(out->sphere_center) || !std::isfinite(out->sphere_radius)) {
            return nullptr;
        }
    }
    out->geom = std::move(geom);
    return out.release();
}

template <typename S1, typename S2>
inline double DispatchTyped(const rt_coal::ShapeBase* s1,
                            const rt_coal::Transform3s& tf1,
                            const rt_coal::ShapeBase* s2,
                            const rt_coal::Transform3s& tf2,
                            const rt_coal::GJKSolver* solver,
                            bool compute_penetration,
                            rt_coal::Vec3s& p1,
                            rt_coal::Vec3s& p2,
                            rt_coal::Vec3s& normal) {
    return rt_coal::internal::ShapeShapeDistance<S1, S2>(
        s1, tf1, s2, tf2, solver, compute_penetration, p1, p2, normal);
}

template <typename S1>
inline gobot_status_t DispatchSecond(const rt_coal::ShapeBase* s1,
                                     const rt_coal::Transform3s& tf1,
                                     gobot_collision_shape_kind_t k2,
                                     const rt_coal::ShapeBase* s2,
                                     const rt_coal::Transform3s& tf2,
                                     const rt_coal::GJKSolver* solver,
                                     bool compute_penetration,
                                     double& dist_out,
                                     rt_coal::Vec3s& p1,
                                     rt_coal::Vec3s& p2,
                                     rt_coal::Vec3s& normal) {
    switch (k2) {
        case GOBOT_COLLISION_SHAPE_SPHERE:
            dist_out = DispatchTyped<S1, rt_coal::Sphere>(
                s1, tf1, s2, tf2, solver, compute_penetration, p1, p2, normal);
            return GOBOT_STATUS_OK;
        case GOBOT_COLLISION_SHAPE_CAPSULE:
            dist_out = DispatchTyped<S1, rt_coal::Capsule>(
                s1, tf1, s2, tf2, solver, compute_penetration, p1, p2, normal);
            return GOBOT_STATUS_OK;
        case GOBOT_COLLISION_SHAPE_BOX:
            dist_out = DispatchTyped<S1, rt_coal::Box>(
                s1, tf1, s2, tf2, solver, compute_penetration, p1, p2, normal);
            return GOBOT_STATUS_OK;
        case GOBOT_COLLISION_SHAPE_CYLINDER:
            dist_out = DispatchTyped<S1, rt_coal::Cylinder>(
                s1, tf1, s2, tf2, solver, compute_penetration, p1, p2, normal);
            return GOBOT_STATUS_OK;
        case GOBOT_COLLISION_SHAPE_ELLIPSOID:
            dist_out = DispatchTyped<S1, rt_coal::Ellipsoid>(
                s1, tf1, s2, tf2, solver, compute_penetration, p1, p2, normal);
            return GOBOT_STATUS_OK;
        case GOBOT_COLLISION_SHAPE_HALFSPACE:
            dist_out = DispatchTyped<S1, rt_coal::Halfspace>(
                s1, tf1, s2, tf2, solver, compute_penetration, p1, p2, normal);
            return GOBOT_STATUS_OK;
        case GOBOT_COLLISION_SHAPE_CONVEX:
            dist_out = DispatchTyped<S1, rt_coal::ConvexBase>(
                s1, tf1, s2, tf2, solver, compute_penetration, p1, p2, normal);
            return GOBOT_STATUS_OK;
        default:
            return GOBOT_STATUS_UNSUPPORTED;
    }
}

inline gobot_status_t DispatchPair(const gobot_collision_shape_t* shape_a,
                                   const rt_coal::Transform3s& tf_a,
                                   const gobot_collision_shape_t* shape_b,
                                   const rt_coal::Transform3s& tf_b,
                                   rt_coal::GJKSolver* gjk_solver,
                                   bool compute_penetration,
                                   double& dist,
                                   rt_coal::Vec3s& p1,
                                   rt_coal::Vec3s& p2,
                                   rt_coal::Vec3s& normal) {
    /* Reset status and support hint before every query so neither analytical
     * pairs nor unrelated prior shapes can leak stale solver state. */
    gjk_solver->gjk.status = rt_coal::details::GJK::DidNotRun;
    gjk_solver->epa.status = rt_coal::details::EPA::Status::DidNotRun;
    gjk_solver->support_func_cached_guess.setZero();
    switch (shape_a->kind) {
        case GOBOT_COLLISION_SHAPE_SPHERE:
            return DispatchSecond<rt_coal::Sphere>(
                shape_a->geom.get(), tf_a, shape_b->kind, shape_b->geom.get(), tf_b,
                gjk_solver, compute_penetration, dist, p1, p2, normal);
        case GOBOT_COLLISION_SHAPE_CAPSULE:
            return DispatchSecond<rt_coal::Capsule>(
                shape_a->geom.get(), tf_a, shape_b->kind, shape_b->geom.get(), tf_b,
                gjk_solver, compute_penetration, dist, p1, p2, normal);
        case GOBOT_COLLISION_SHAPE_BOX:
            return DispatchSecond<rt_coal::Box>(
                shape_a->geom.get(), tf_a, shape_b->kind, shape_b->geom.get(), tf_b,
                gjk_solver, compute_penetration, dist, p1, p2, normal);
        case GOBOT_COLLISION_SHAPE_CYLINDER:
            return DispatchSecond<rt_coal::Cylinder>(
                shape_a->geom.get(), tf_a, shape_b->kind, shape_b->geom.get(), tf_b,
                gjk_solver, compute_penetration, dist, p1, p2, normal);
        case GOBOT_COLLISION_SHAPE_ELLIPSOID:
            return DispatchSecond<rt_coal::Ellipsoid>(
                shape_a->geom.get(), tf_a, shape_b->kind, shape_b->geom.get(), tf_b,
                gjk_solver, compute_penetration, dist, p1, p2, normal);
        case GOBOT_COLLISION_SHAPE_HALFSPACE:
            return DispatchSecond<rt_coal::Halfspace>(
                shape_a->geom.get(), tf_a, shape_b->kind, shape_b->geom.get(), tf_b,
                gjk_solver, compute_penetration, dist, p1, p2, normal);
        case GOBOT_COLLISION_SHAPE_CONVEX:
            return DispatchSecond<rt_coal::ConvexBase>(
                shape_a->geom.get(), tf_a, shape_b->kind, shape_b->geom.get(), tf_b,
                gjk_solver, compute_penetration, dist, p1, p2, normal);
        default:
            return GOBOT_STATUS_UNSUPPORTED;
    }
}

struct SolverSettingsGuard {
    rt_coal::GJKSolver& gjk;
    double tol;
    std::size_t iter;
    rt_coal::GJKVariant var;
    rt_coal::GJKInitialGuess guess_mode;
    rt_coal::Vec3s cached_guess;
    double dist_upper_bound;

    explicit SolverSettingsGuard(rt_coal::GJKSolver& s) noexcept
        : gjk(s),
          tol(s.gjk_tolerance),
          iter(s.gjk_max_iterations),
          var(s.gjk_variant),
          guess_mode(s.gjk_initial_guess),
          cached_guess(s.cached_guess),
          dist_upper_bound(s.distance_upper_bound) {}

    ~SolverSettingsGuard() noexcept {
        gjk.gjk_tolerance = tol;
        gjk.gjk_max_iterations = iter;
        gjk.gjk_variant = var;
        gjk.gjk_initial_guess = guess_mode;
        gjk.cached_guess = cached_guess;
        gjk.distance_upper_bound = dist_upper_bound;
    }
};

inline RawQueryResult DispatchQuery(const gobot_collision_shape_t* shape_a,
                                    const rt_coal::Transform3s& tf_a,
                                    const gobot_collision_shape_t* shape_b,
                                    const rt_coal::Transform3s& tf_b,
                                    rt_coal::GJKSolver* gjk_solver,
                                    bool compute_penetration,
                                    bool swap_order) {
    RawQueryResult res;
    res.epa_requested = compute_penetration;
    rt_coal::Vec3s p1 = rt_coal::Vec3s::Zero();
    rt_coal::Vec3s p2 = rt_coal::Vec3s::Zero();
    rt_coal::Vec3s normal = rt_coal::Vec3s::Zero();

    if (!swap_order) {
        res.status = DispatchPair(
            shape_a, tf_a, shape_b, tf_b, gjk_solver, compute_penetration, res.dist, p1, p2, normal);
        res.p1[0] = p1[0];
        res.p1[1] = p1[1];
        res.p1[2] = p1[2];
        res.p2[0] = p2[0];
        res.p2[1] = p2[1];
        res.p2[2] = p2[2];
        res.normal[0] = normal[0];
        res.normal[1] = normal[1];
        res.normal[2] = normal[2];
    } else {
        res.status = DispatchPair(
            shape_b, tf_b, shape_a, tf_a, gjk_solver, compute_penetration, res.dist, p1, p2, normal);
        res.p1[0] = p2[0];
        res.p1[1] = p2[1];
        res.p1[2] = p2[2];
        res.p2[0] = p1[0];
        res.p2[1] = p1[1];
        res.p2[2] = p1[2];
        res.normal[0] = -normal[0];
        res.normal[1] = -normal[1];
        res.normal[2] = -normal[2];
    }
    res.gjk_status = EncodeGjkStatus(gjk_solver->gjk.status);
    res.epa_status = EncodeEpaStatus(gjk_solver->epa.status);
    return res;
}

inline bool ComputeTransformedAabbUnchecked(const gobot_collision_shape_t& shape,
                                            const gobot_transform_t& tf,
                                            gobot_aabb_t* out) noexcept {
    constexpr double kEps = 1e-12;
    gobot_aabb_t tmp{};
    tmp.struct_size = static_cast<std::uint32_t>(sizeof(tmp));

    if (!shape.is_bounded) {
        tmp.valid = 0U;
        *out = tmp;
        return true;
    }

    const double* r = tf.rot_row_major;
    double center[3] = {tf.position[0], tf.position[1], tf.position[2]};
    double half[3] = {0.0, 0.0, 0.0};

    switch (shape.kind) {
        case GOBOT_COLLISION_SHAPE_SPHERE: {
            const double rad = shape.param[0] + kEps;
            half[0] = rad;
            half[1] = rad;
            half[2] = rad;
            break;
        }
        case GOBOT_COLLISION_SHAPE_CAPSULE: {
            const double radius = shape.param[0];
            const double half_len = shape.param[1];
            half[0] = std::fabs(r[2]) * half_len + radius + kEps;
            half[1] = std::fabs(r[5]) * half_len + radius + kEps;
            half[2] = std::fabs(r[8]) * half_len + radius + kEps;
            break;
        }
        case GOBOT_COLLISION_SHAPE_BOX: {
            const double hx = shape.param[0];
            const double hy = shape.param[1];
            const double hz = shape.param[2];
            half[0] = std::fabs(r[0]) * hx + std::fabs(r[1]) * hy + std::fabs(r[2]) * hz + kEps;
            half[1] = std::fabs(r[3]) * hx + std::fabs(r[4]) * hy + std::fabs(r[5]) * hz + kEps;
            half[2] = std::fabs(r[6]) * hx + std::fabs(r[7]) * hy + std::fabs(r[8]) * hz + kEps;
            break;
        }
        case GOBOT_COLLISION_SHAPE_CYLINDER: {
            const double radius = shape.param[0];
            const double half_len = shape.param[1];
            /* Use the transverse row components via `hypot` rather than
             * `sqrt(1 - u_z^2)` to avoid catastrophic cancellation near
             * axis alignment (e.g., 1e-8 rad tilt where cos(theta) == 1.0 in f64). */
            half[0] = std::fabs(r[2]) * half_len + radius * std::hypot(r[0], r[1]) + kEps;
            half[1] = std::fabs(r[5]) * half_len + radius * std::hypot(r[3], r[4]) + kEps;
            half[2] = std::fabs(r[8]) * half_len + radius * std::hypot(r[6], r[7]) + kEps;
            break;
        }
        case GOBOT_COLLISION_SHAPE_ELLIPSOID: {
            const double rx = shape.param[0];
            const double ry = shape.param[1];
            const double rz = shape.param[2];
            const double e00 = r[0] * rx, e01 = r[1] * ry, e02 = r[2] * rz;
            const double e10 = r[3] * rx, e11 = r[4] * ry, e12 = r[5] * rz;
            const double e20 = r[6] * rx, e21 = r[7] * ry, e22 = r[8] * rz;
            const double s0 = e00 * e00 + e01 * e01 + e02 * e02;
            const double s1 = e10 * e10 + e11 * e11 + e12 * e12;
            const double s2 = e20 * e20 + e21 * e21 + e22 * e22;
            half[0] = (std::isfinite(s0) ? std::sqrt(s0) : std::hypot(e00, e01, e02)) + kEps;
            half[1] = (std::isfinite(s1) ? std::sqrt(s1) : std::hypot(e10, e11, e12)) + kEps;
            half[2] = (std::isfinite(s2) ? std::sqrt(s2) : std::hypot(e20, e21, e22)) + kEps;
            break;
        }
        case GOBOT_COLLISION_SHAPE_CONVEX: {
            const double lc[3] = {
                0.5 * (shape.aabb_min[0] + shape.aabb_max[0]),
                0.5 * (shape.aabb_min[1] + shape.aabb_max[1]),
                0.5 * (shape.aabb_min[2] + shape.aabb_max[2]),
            };
            const double ssr = shape.swept_sphere_radius;
            const double hc0 = std::max(0.0, 0.5 * (shape.aabb_max[0] - shape.aabb_min[0]) - ssr);
            const double hc1 = std::max(0.0, 0.5 * (shape.aabb_max[1] - shape.aabb_min[1]) - ssr);
            const double hc2 = std::max(0.0, 0.5 * (shape.aabb_max[2] - shape.aabb_min[2]) - ssr);
            TransformPoint(tf, lc, center);
            half[0] =
                std::fabs(r[0]) * hc0 + std::fabs(r[1]) * hc1 + std::fabs(r[2]) * hc2 + ssr + kEps;
            half[1] =
                std::fabs(r[3]) * hc0 + std::fabs(r[4]) * hc1 + std::fabs(r[5]) * hc2 + ssr + kEps;
            half[2] =
                std::fabs(r[6]) * hc0 + std::fabs(r[7]) * hc1 + std::fabs(r[8]) * hc2 + ssr + kEps;
            break;
        }
        case GOBOT_COLLISION_SHAPE_HALFSPACE:
        default:
            tmp.valid = 0U;
            *out = tmp;
            return true;
    }

    tmp.valid = 1U;
    tmp.min_xyz[0] = center[0] - half[0];
    tmp.min_xyz[1] = center[1] - half[1];
    tmp.min_xyz[2] = center[2] - half[2];
    tmp.max_xyz[0] = center[0] + half[0];
    tmp.max_xyz[1] = center[1] + half[1];
    tmp.max_xyz[2] = center[2] + half[2];
    if (!Finite3(tmp.min_xyz) || !Finite3(tmp.max_xyz)) {
        return false;
    }
    *out = tmp;
    return true;
}

inline bool ComputeTransformedHalfspaceUnchecked(const gobot_collision_shape_t& shape,
                                                 const gobot_transform_t& tf,
                                                 double out_normal[3],
                                                 double& out_offset) noexcept {
    if (shape.kind != GOBOT_COLLISION_SHAPE_HALFSPACE) {
        return false;
    }
    const double* r = tf.rot_row_major;
    const double nx = shape.param[0];
    const double ny = shape.param[1];
    const double nz = shape.param[2];
    const double wn[3] = {
        r[0] * nx + r[1] * ny + r[2] * nz,
        r[3] * nx + r[4] * ny + r[5] * nz,
        r[6] * nx + r[7] * ny + r[8] * nz,
    };
    const double woff =
        wn[0] * tf.position[0] + wn[1] * tf.position[1] + wn[2] * tf.position[2] +
        shape.halfspace_offset;
    if (!Finite3(wn) || !std::isfinite(woff)) {
        return false;
    }
    out_normal[0] = wn[0];
    out_normal[1] = wn[1];
    out_normal[2] = wn[2];
    out_offset = woff;
    return true;
}

inline bool ComputeBroadPhaseUnchecked(const gobot_collision_shape_t& shape_a,
                                       const gobot_transform_t& tf_a,
                                       const gobot_collision_shape_t& shape_b,
                                       const gobot_transform_t& tf_b,
                                       gobot_collision_broad_phase_result_t* out) noexcept {
    gobot_collision_broad_phase_result_t tmp{};
    tmp.struct_size = static_cast<std::uint32_t>(sizeof(tmp));
    if (shape_a.is_bounded && shape_b.is_bounded) {
        double ca[3];
        double cb[3];
        TransformPoint(tf_a, shape_a.sphere_center, ca);
        TransformPoint(tf_b, shape_b.sphere_center, cb);
        const double dx = cb[0] - ca[0];
        const double dy = cb[1] - ca[1];
        const double dz = cb[2] - ca[2];
        const double d2 = dx * dx + dy * dy + dz * dz;
        const double center_dist = std::isfinite(d2) ? std::sqrt(d2) : std::hypot(dx, dy, dz);
        const double lb = center_dist - (shape_a.sphere_radius + shape_b.sphere_radius);
        if (!std::isfinite(lb)) {
            return false;
        }
        tmp.is_valid_pair = 1U;
        tmp.lower_bound_m = lb;
        *out = tmp;
        return true;
    }
    if (shape_a.is_bounded && !shape_b.is_bounded) {
        double n[3];
        double off = 0.0;
        if (shape_b.kind == GOBOT_COLLISION_SHAPE_HALFSPACE) {
            if (!ComputeTransformedHalfspaceUnchecked(shape_b, tf_b, n, off)) {
                return false;
            }
            double ca[3];
            TransformPoint(tf_a, shape_a.sphere_center, ca);
            const double lb =
                n[0] * ca[0] + n[1] * ca[1] + n[2] * ca[2] - off - shape_a.sphere_radius;
            if (!std::isfinite(lb)) {
                return false;
            }
            tmp.is_valid_pair = 1U;
            tmp.lower_bound_m = lb;
            *out = tmp;
            return true;
        }
    }
    if (!shape_a.is_bounded && shape_b.is_bounded) {
        double n[3];
        double off = 0.0;
        if (shape_a.kind == GOBOT_COLLISION_SHAPE_HALFSPACE) {
            if (!ComputeTransformedHalfspaceUnchecked(shape_a, tf_a, n, off)) {
                return false;
            }
            double cb[3];
            TransformPoint(tf_b, shape_b.sphere_center, cb);
            const double lb =
                n[0] * cb[0] + n[1] * cb[1] + n[2] * cb[2] - off - shape_b.sphere_radius;
            if (!std::isfinite(lb)) {
                return false;
            }
            tmp.is_valid_pair = 1U;
            tmp.lower_bound_m = lb;
            *out = tmp;
            return true;
        }
    }
    tmp.is_valid_pair = 0U;
    tmp.lower_bound_m = -std::numeric_limits<double>::infinity();
    *out = tmp;
    return true;
}

/* Safe coordinate threshold below which `d2 = dx^2 + dy^2 + dz^2 <= 1.2e301 < DBL_MAX`
 * and bounded-halfspace dot products are mathematically guaranteed finite without
 * overflow, permitting a single transactional write pass into `out_results`. */
constexpr double kBroadPhaseSafeSinglePassCoordLimit = 1e150;

inline bool PrecomputeBroadPhaseShapes(
    const gobot_collision_shape_t* const* shapes,
    const gobot_transform_t* transforms,
    std::size_t n_shapes,
    BroadPhaseCachedShape* out_cache,
    bool& out_safe_single_pass) noexcept {
    bool safe_single_pass = true;
    for (std::size_t i = 0; i < n_shapes; ++i) {
        const gobot_collision_shape_t& sh = *shapes[i];
        const gobot_transform_t& tf = transforms[i];
        BroadPhaseCachedShape& dst = out_cache[i];
        if (sh.is_bounded) {
            double c[3];
            TransformPoint(tf, sh.sphere_center, c);
            const double r = sh.sphere_radius;
            if (!Finite3(c) || !std::isfinite(r)) {
                return false;
            }
            dst.vec[0] = c[0];
            dst.vec[1] = c[1];
            dst.vec[2] = c[2];
            dst.scalar = r;
            dst.kind = BroadPhaseCachedKind::Bounded;
            if (std::fabs(c[0]) > kBroadPhaseSafeSinglePassCoordLimit ||
                std::fabs(c[1]) > kBroadPhaseSafeSinglePassCoordLimit ||
                std::fabs(c[2]) > kBroadPhaseSafeSinglePassCoordLimit ||
                std::fabs(r) > kBroadPhaseSafeSinglePassCoordLimit) {
                safe_single_pass = false;
            }
        } else if (sh.kind == GOBOT_COLLISION_SHAPE_HALFSPACE) {
            double n[3];
            double off = 0.0;
            if (!ComputeTransformedHalfspaceUnchecked(sh, tf, n, off)) {
                return false;
            }
            dst.vec[0] = n[0];
            dst.vec[1] = n[1];
            dst.vec[2] = n[2];
            dst.scalar = off;
            dst.kind = BroadPhaseCachedKind::Halfspace;
            if (std::fabs(n[0]) > 2.0 || std::fabs(n[1]) > 2.0 || std::fabs(n[2]) > 2.0 ||
                std::fabs(off) > kBroadPhaseSafeSinglePassCoordLimit) {
                safe_single_pass = false;
            }
        } else {
            dst.vec[0] = 0.0;
            dst.vec[1] = 0.0;
            dst.vec[2] = 0.0;
            dst.scalar = 0.0;
            dst.kind = BroadPhaseCachedKind::Invalid;
        }
    }
    out_safe_single_pass = safe_single_pass;
    return true;
}

inline bool ComputeBroadPhaseFromCache(const BroadPhaseCachedShape& a,
                                       const BroadPhaseCachedShape& b,
                                       gobot_collision_broad_phase_result_t* out) noexcept {
    constexpr std::uint32_t kResSize =
        static_cast<std::uint32_t>(sizeof(gobot_collision_broad_phase_result_t));
    if (a.kind == BroadPhaseCachedKind::Bounded && b.kind == BroadPhaseCachedKind::Bounded) {
        const double dx = b.vec[0] - a.vec[0];
        const double dy = b.vec[1] - a.vec[1];
        const double dz = b.vec[2] - a.vec[2];
        const double d2 = dx * dx + dy * dy + dz * dz;
        const double center_dist = std::isfinite(d2) ? std::sqrt(d2) : std::hypot(dx, dy, dz);
        const double lb = center_dist - (a.scalar + b.scalar);
        if (!std::isfinite(lb)) {
            return false;
        }
        out->struct_size = kResSize;
        out->is_valid_pair = 1U;
        out->lower_bound_m = lb;
        return true;
    }
    if (a.kind == BroadPhaseCachedKind::Bounded && b.kind == BroadPhaseCachedKind::Halfspace) {
        const double lb =
            b.vec[0] * a.vec[0] + b.vec[1] * a.vec[1] + b.vec[2] * a.vec[2] - b.scalar - a.scalar;
        if (!std::isfinite(lb)) {
            return false;
        }
        out->struct_size = kResSize;
        out->is_valid_pair = 1U;
        out->lower_bound_m = lb;
        return true;
    }
    if (a.kind == BroadPhaseCachedKind::Halfspace && b.kind == BroadPhaseCachedKind::Bounded) {
        const double lb =
            a.vec[0] * b.vec[0] + a.vec[1] * b.vec[1] + a.vec[2] * b.vec[2] - a.scalar - b.scalar;
        if (!std::isfinite(lb)) {
            return false;
        }
        out->struct_size = kResSize;
        out->is_valid_pair = 1U;
        out->lower_bound_m = lb;
        return true;
    }
    out->struct_size = kResSize;
    out->is_valid_pair = 0U;
    out->lower_bound_m = -std::numeric_limits<double>::infinity();
    return true;
}

inline gobot_status_t RunBroadPhaseBatchWithCache(
    const gobot_collision_shape_t* const* shapes,
    const gobot_transform_t* transforms,
    std::size_t n_shapes,
    const gobot_collision_pair_index_t* pairs,
    std::size_t n_pairs,
    BroadPhaseCachedShape* cache,
    gobot_collision_broad_phase_result_t* out_results) noexcept {
    bool safe_single_pass = false;
    if (!PrecomputeBroadPhaseShapes(shapes, transforms, n_shapes, cache, safe_single_pass)) {
        return GOBOT_STATUS_NUMERICAL_ERROR;
    }
    if (safe_single_pass) {
        for (std::size_t p = 0; p < n_pairs; ++p) {
            const std::size_t ia = static_cast<std::size_t>(pairs[p].index_a);
            const std::size_t ib = static_cast<std::size_t>(pairs[p].index_b);
            (void)ComputeBroadPhaseFromCache(cache[ia], cache[ib], &out_results[p]);
        }
        return GOBOT_STATUS_OK;
    }
    /* Extreme-magnitude coordinates (> 1e150): two-pass transactional evaluation so
     * `out_results` stays completely untouched if any pair overflows to Inf/NaN. */
    gobot_collision_broad_phase_result_t tmp{};
    for (std::size_t p = 0; p < n_pairs; ++p) {
        const std::size_t ia = static_cast<std::size_t>(pairs[p].index_a);
        const std::size_t ib = static_cast<std::size_t>(pairs[p].index_b);
        if (!ComputeBroadPhaseFromCache(cache[ia], cache[ib], &tmp)) {
            return GOBOT_STATUS_NUMERICAL_ERROR;
        }
    }
    for (std::size_t p = 0; p < n_pairs; ++p) {
        const std::size_t ia = static_cast<std::size_t>(pairs[p].index_a);
        const std::size_t ib = static_cast<std::size_t>(pairs[p].index_b);
        (void)ComputeBroadPhaseFromCache(cache[ia], cache[ib], &out_results[p]);
    }
    return GOBOT_STATUS_OK;
}

#if defined(__GNUC__) || defined(__clang__)
#define GOBOT_COLD_NOINLINE __attribute__((noinline, cold))
#elif defined(_MSC_VER)
#define GOBOT_COLD_NOINLINE __declspec(noinline)
#else
#define GOBOT_COLD_NOINLINE
#endif

constexpr double kSafeConvexDotCoordLimit = 1e150;

GOBOT_COLD_NOINLINE bool ConvexSupportPairExtremeChecked(const gobot_collision_shape_t& shape,
                                                         const double v_pos[3],
                                                         const double v_neg[3],
                                                         double& out_h_pos,
                                                         double& out_h_neg) noexcept {
    const std::size_t n = shape.convex_xs.size();
    const double* xs = shape.convex_xs.data();
    const double* ys = shape.convex_ys.data();
    const double* zs = shape.convex_zs.data();
    const double vpx = v_pos[0], vpy = v_pos[1], vpz = v_pos[2];
    const double vnx = v_neg[0], vny = v_neg[1], vnz = v_neg[2];
    double bp = -std::numeric_limits<double>::infinity();
    double bn = -std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < n; ++i) {
        const double x = xs[i];
        const double y = ys[i];
        const double z = zs[i];
        const double px = x * vpx;
        const double py = y * vpy;
        const double pz = z * vpz;
        const double pxy = px + py;
        const double dp = pxy + pz;
        const double nx = x * vnx;
        const double ny = y * vny;
        const double nz = z * vnz;
        const double nxy = nx + ny;
        const double dn = nxy + nz;
        if (!std::isfinite(px) || !std::isfinite(py) || !std::isfinite(pz) ||
            !std::isfinite(pxy) || !std::isfinite(dp) ||
            !std::isfinite(nx) || !std::isfinite(ny) || !std::isfinite(nz) ||
            !std::isfinite(nxy) || !std::isfinite(dn)) {
            return false;
        }
        if (dp > bp) {
            bp = dp;
        }
        if (dn > bn) {
            bn = dn;
        }
    }
    out_h_pos = bp + 0.0;
    out_h_neg = bn + 0.0;
    return true;
}

GOBOT_COLD_NOINLINE bool ConvexSupportSingleExtremeChecked(const gobot_collision_shape_t& shape,
                                                           const double dir_loc[3],
                                                           double& out_h) noexcept {
    const std::size_t n = shape.convex_xs.size();
    const double* xs = shape.convex_xs.data();
    const double* ys = shape.convex_ys.data();
    const double* zs = shape.convex_zs.data();
    const double dx = dir_loc[0];
    const double dy = dir_loc[1];
    const double dz = dir_loc[2];
    double best = -std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < n; ++i) {
        const double px = xs[i] * dx;
        const double py = ys[i] * dy;
        const double pz = zs[i] * dz;
        const double pxy = px + py;
        const double dot = pxy + pz;
        if (!std::isfinite(px) || !std::isfinite(py) || !std::isfinite(pz) ||
            !std::isfinite(pxy) || !std::isfinite(dot)) {
            return false;
        }
        if (dot > best) {
            best = dot;
        }
    }
    out_h = best + 0.0;
    return true;
}

/* Leaf fast-path convex pair support: caller guarantees all vertex coords and
 * direction components satisfy `<= kSafeConvexDotCoordLimit` so zero ±Inf/NaN
 * intermediates can occur and the compiler keeps the hot batch loop 100% leaf. */
inline bool ConvexSupportPairFastUnchecked(const gobot_collision_shape_t& shape,
                                           const double v_pos[3],
                                           const double v_neg[3],
                                           double& out_h_pos,
                                           double& out_h_neg) noexcept {
    const std::size_t n = shape.convex_xs.size();
    if (n == 0U) {
        return false;
    }
    const double* xs = shape.convex_xs.data();
    const double* ys = shape.convex_ys.data();
    const double* zs = shape.convex_zs.data();
    const double vpx = v_pos[0], vpy = v_pos[1], vpz = v_pos[2];
    const double vnx = v_neg[0], vny = v_neg[1], vnz = v_neg[2];
    double bp = -std::numeric_limits<double>::infinity();
    double bn = -std::numeric_limits<double>::infinity();
    std::size_t i = 0;
#if GOBOT_CONTROL_USE_SSE2
    if (n >= 2U) {
        const __m128d vvpx = _mm_set1_pd(vpx);
        const __m128d vvpy = _mm_set1_pd(vpy);
        const __m128d vvpz = _mm_set1_pd(vpz);
        const __m128d vvnx = _mm_set1_pd(vnx);
        const __m128d vvny = _mm_set1_pd(vny);
        const __m128d vvnz = _mm_set1_pd(vnz);
        const __m128d neg_inf = _mm_set1_pd(-std::numeric_limits<double>::infinity());
        __m128d vbp0 = neg_inf;
        __m128d vbn0 = neg_inf;
        __m128d vbp1 = neg_inf;
        __m128d vbn1 = neg_inf;
        for (; i + 4U <= n; i += 4U) {
            __m128d t = _mm_loadu_pd(xs + i);
            __m128d dp0 = _mm_mul_pd(t, vvpx);
            __m128d dn0 = _mm_mul_pd(t, vvnx);
            t = _mm_loadu_pd(ys + i);
            dp0 = _mm_add_pd(dp0, _mm_mul_pd(t, vvpy));
            dn0 = _mm_add_pd(dn0, _mm_mul_pd(t, vvny));
            t = _mm_loadu_pd(zs + i);
            dp0 = _mm_add_pd(dp0, _mm_mul_pd(t, vvpz));
            dn0 = _mm_add_pd(dn0, _mm_mul_pd(t, vvnz));
            vbp0 = _mm_max_pd(dp0, vbp0);
            vbn0 = _mm_max_pd(dn0, vbn0);

            t = _mm_loadu_pd(xs + i + 2U);
            __m128d dp1 = _mm_mul_pd(t, vvpx);
            __m128d dn1 = _mm_mul_pd(t, vvnx);
            t = _mm_loadu_pd(ys + i + 2U);
            dp1 = _mm_add_pd(dp1, _mm_mul_pd(t, vvpy));
            dn1 = _mm_add_pd(dn1, _mm_mul_pd(t, vvny));
            t = _mm_loadu_pd(zs + i + 2U);
            dp1 = _mm_add_pd(dp1, _mm_mul_pd(t, vvpz));
            dn1 = _mm_add_pd(dn1, _mm_mul_pd(t, vvnz));
            vbp1 = _mm_max_pd(dp1, vbp1);
            vbn1 = _mm_max_pd(dn1, vbn1);
        }
        for (; i + 2U <= n; i += 2U) {
            __m128d t = _mm_loadu_pd(xs + i);
            __m128d dp = _mm_mul_pd(t, vvpx);
            __m128d dn = _mm_mul_pd(t, vvnx);
            t = _mm_loadu_pd(ys + i);
            dp = _mm_add_pd(dp, _mm_mul_pd(t, vvpy));
            dn = _mm_add_pd(dn, _mm_mul_pd(t, vvny));
            t = _mm_loadu_pd(zs + i);
            dp = _mm_add_pd(dp, _mm_mul_pd(t, vvpz));
            dn = _mm_add_pd(dn, _mm_mul_pd(t, vvnz));
            vbp0 = _mm_max_pd(dp, vbp0);
            vbn0 = _mm_max_pd(dn, vbn0);
        }
        vbp0 = _mm_max_pd(vbp1, vbp0);
        vbn0 = _mm_max_pd(vbn1, vbn0);
        const double bp_lo = _mm_cvtsd_f64(vbp0);
        const double bp_hi = _mm_cvtsd_f64(_mm_unpackhi_pd(vbp0, vbp0));
        bp = (bp_hi > bp_lo) ? bp_hi : bp_lo;
        const double bn_lo = _mm_cvtsd_f64(vbn0);
        const double bn_hi = _mm_cvtsd_f64(_mm_unpackhi_pd(vbn0, vbn0));
        bn = (bn_hi > bn_lo) ? bn_hi : bn_lo;
    }
#endif
    for (; i < n; ++i) {
        const double x = xs[i];
        const double y = ys[i];
        const double z = zs[i];
        const double dp = (x * vpx + y * vpy) + z * vpz;
        if (dp > bp) {
            bp = dp;
        }
        const double dn = (x * vnx + y * vny) + z * vnz;
        if (dn > bn) {
            bn = dn;
        }
    }
    /* Under strict IEEE-754 FE_TONEAREST (signed zeros preserved), `+ 0.0`
     * branchlessly canonicalizes `-0.0 -> +0.0` while leaving all non-zero
     * values bit-identical so SSE2 and scalar match across signed-zero ties. */
    out_h_pos = bp + 0.0;
    out_h_neg = bn + 0.0;
    return true;
}

inline bool SupportCoreLocal(const gobot_collision_shape_t& shape,
                             const double dir_loc[3],
                             double& out_h) noexcept {
    switch (shape.kind) {
        case GOBOT_COLLISION_SHAPE_SPHERE:
            out_h = 0.0;
            return true;
        case GOBOT_COLLISION_SHAPE_CAPSULE:
            out_h = std::fabs(dir_loc[2]) * shape.param[1];
            return true;
        case GOBOT_COLLISION_SHAPE_BOX:
            out_h = std::fabs(dir_loc[0]) * shape.param[0] +
                    std::fabs(dir_loc[1]) * shape.param[1] +
                    std::fabs(dir_loc[2]) * shape.param[2];
            return true;
        case GOBOT_COLLISION_SHAPE_CYLINDER:
            out_h = std::fabs(dir_loc[2]) * shape.param[1] +
                    shape.param[0] * std::sqrt(dir_loc[0] * dir_loc[0] + dir_loc[1] * dir_loc[1]);
            return true;
        case GOBOT_COLLISION_SHAPE_ELLIPSOID: {
            const double x = shape.param[0] * dir_loc[0];
            const double y = shape.param[1] * dir_loc[1];
            const double z = shape.param[2] * dir_loc[2];
            out_h = std::sqrt(x * x + y * y + z * z);
            return true;
        }
        case GOBOT_COLLISION_SHAPE_CONVEX: {
            const std::size_t n = shape.convex_xs.size();
            if (n == 0U) [[unlikely]] {
                return false;
            }
            const double dx = dir_loc[0];
            const double dy = dir_loc[1];
            const double dz = dir_loc[2];
            const double sum_abs_dir = std::fabs(dx) + std::fabs(dy) + std::fabs(dz);
            if (!(shape.convex_max_abs_coord <= kSafeConvexDotCoordLimit &&
                  sum_abs_dir <= kSafeConvexDotCoordLimit)) [[unlikely]] {
                return ConvexSupportSingleExtremeChecked(shape, dir_loc, out_h);
            }
            const double* xs = shape.convex_xs.data();
            const double* ys = shape.convex_ys.data();
            const double* zs = shape.convex_zs.data();
            double best = -std::numeric_limits<double>::infinity();
            std::size_t i = 0;
#if GOBOT_CONTROL_USE_SSE2
            if (n >= 2U) {
                const __m128d vdx = _mm_set1_pd(dx);
                const __m128d vdy = _mm_set1_pd(dy);
                const __m128d vdz = _mm_set1_pd(dz);
                const __m128d neg_inf = _mm_set1_pd(-std::numeric_limits<double>::infinity());
                __m128d vb0 = neg_inf;
                __m128d vb1 = neg_inf;
                for (; i + 4U <= n; i += 4U) {
                    __m128d d0 = _mm_mul_pd(_mm_loadu_pd(xs + i), vdx);
                    d0 = _mm_add_pd(d0, _mm_mul_pd(_mm_loadu_pd(ys + i), vdy));
                    d0 = _mm_add_pd(d0, _mm_mul_pd(_mm_loadu_pd(zs + i), vdz));
                    vb0 = _mm_max_pd(d0, vb0);

                    __m128d d1 = _mm_mul_pd(_mm_loadu_pd(xs + i + 2U), vdx);
                    d1 = _mm_add_pd(d1, _mm_mul_pd(_mm_loadu_pd(ys + i + 2U), vdy));
                    d1 = _mm_add_pd(d1, _mm_mul_pd(_mm_loadu_pd(zs + i + 2U), vdz));
                    vb1 = _mm_max_pd(d1, vb1);
                }
                for (; i + 2U <= n; i += 2U) {
                    __m128d d = _mm_mul_pd(_mm_loadu_pd(xs + i), vdx);
                    d = _mm_add_pd(d, _mm_mul_pd(_mm_loadu_pd(ys + i), vdy));
                    d = _mm_add_pd(d, _mm_mul_pd(_mm_loadu_pd(zs + i), vdz));
                    vb0 = _mm_max_pd(d, vb0);
                }
                vb0 = _mm_max_pd(vb1, vb0);
                const double b_lo = _mm_cvtsd_f64(vb0);
                const double b_hi = _mm_cvtsd_f64(_mm_unpackhi_pd(vb0, vb0));
                best = (b_hi > b_lo) ? b_hi : b_lo;
            }
#endif
            for (; i < n; ++i) {
                const double dot = (xs[i] * dx + ys[i] * dy) + zs[i] * dz;
                if (dot > best) {
                    best = dot;
                }
            }
            out_h = best + 0.0;
            return true;
        }
        case GOBOT_COLLISION_SHAPE_HALFSPACE:
        default:
            return false;
    }
}

inline bool IsWitnessSlopesInputSafeForFastPath(const gobot_collision_shape_t& shape,
                                                const gobot_collision_witness_context_t& ctx,
                                                const double tangent_dir_base[3],
                                                double cap_angle_rad) noexcept {
    constexpr double kSafeInputScale = 1e70;
    return shape.convex_max_abs_coord <= kSafeConvexDotCoordLimit &&
           std::fabs(ctx.n_loc[0]) <= kSafeInputScale &&
           std::fabs(ctx.n_loc[1]) <= kSafeInputScale &&
           std::fabs(ctx.n_loc[2]) <= kSafeInputScale &&
           std::fabs(tangent_dir_base[0]) <= kSafeInputScale &&
           std::fabs(tangent_dir_base[1]) <= kSafeInputScale &&
           std::fabs(tangent_dir_base[2]) <= kSafeInputScale &&
           cap_angle_rad <= kSafeInputScale;
}

template <bool ExtremeChecked>
inline bool ComputeWitnessSlopesImpl(const gobot_collision_shape_t& shape,
                                     const gobot_collision_witness_context_t& ctx,
                                     const gobot_transform_t& tf,
                                     const double tangent_dir_base[3],
                                     double cap_angle_rad,
                                     double& out_s_pos,
                                     double& out_s_neg) noexcept {
    if (ctx.is_isotropic_sphere != 0U) {
        out_s_pos = 0.0;
        out_s_neg = 0.0;
        return true;
    }
    double d_loc[3];
    InverseRotateVec(tf, tangent_dir_base, d_loc);
    const double w_d = d_loc[0] * ctx.core_witness_loc[0] +
                       d_loc[1] * ctx.core_witness_loc[1] +
                       d_loc[2] * ctx.core_witness_loc[2];
    const double v_pos[3] = {
        ctx.n_loc[0] + cap_angle_rad * d_loc[0],
        ctx.n_loc[1] + cap_angle_rad * d_loc[1],
        ctx.n_loc[2] + cap_angle_rad * d_loc[2],
    };
    const double v_neg[3] = {
        ctx.n_loc[0] - cap_angle_rad * d_loc[0],
        ctx.n_loc[1] - cap_angle_rad * d_loc[1],
        ctx.n_loc[2] - cap_angle_rad * d_loc[2],
    };
    if constexpr (ExtremeChecked) {
        if (!Finite3(d_loc) || !std::isfinite(w_d) || !Finite3(v_pos) || !Finite3(v_neg)) {
            return false;
        }
    }

    double h_pos = 0.0;
    double h_neg = 0.0;
    if (shape.kind == GOBOT_COLLISION_SHAPE_CONVEX) {
        if constexpr (ExtremeChecked) {
            if (!ConvexSupportPairExtremeChecked(shape, v_pos, v_neg, h_pos, h_neg)) {
                return false;
            }
        } else {
            if (!ConvexSupportPairFastUnchecked(shape, v_pos, v_neg, h_pos, h_neg)) {
                return false;
            }
        }
    } else {
        if (!SupportCoreLocal(shape, v_pos, h_pos) || !SupportCoreLocal(shape, v_neg, h_neg)) {
            return false;
        }
    }

    const double raw_pos = h_pos - ctx.h_n - cap_angle_rad * w_d;
    const double raw_neg = h_neg - ctx.h_n + cap_angle_rad * w_d;
    if (!std::isfinite(raw_pos) || !std::isfinite(raw_neg)) {
        return false;
    }
    const double g_pos = std::max(0.0, raw_pos);
    const double g_neg = std::max(0.0, raw_neg);
    const double s_pos = g_pos / cap_angle_rad;
    const double s_neg = g_neg / cap_angle_rad;
    if (!std::isfinite(s_pos) || !std::isfinite(s_neg)) {
        return false;
    }
    out_s_pos = s_pos;
    out_s_neg = s_neg;
    return true;
}

GOBOT_COLD_NOINLINE gobot_status_t RunWitnessSlopesBatchExtreme(
    const gobot_collision_shape_t& shape,
    const gobot_collision_witness_context_t& ctx,
    const gobot_transform_t& tf,
    const double* tangent_dirs_base_xyz,
    const double* cap_angles_rad,
    std::size_t n,
    double* out_slopes_pos,
    double* out_slopes_neg) noexcept {
    for (std::size_t i = 0; i < n; ++i) {
        double s_pos = 0.0;
        double s_neg = 0.0;
        if (!ComputeWitnessSlopesImpl<true>(
                shape, ctx, tf, tangent_dirs_base_xyz + 3U * i, cap_angles_rad[i], s_pos, s_neg)) {
            return GOBOT_STATUS_NUMERICAL_ERROR;
        }
    }
    for (std::size_t i = 0; i < n; ++i) {
        double s_pos = 0.0;
        double s_neg = 0.0;
        (void)ComputeWitnessSlopesImpl<true>(
            shape, ctx, tf, tangent_dirs_base_xyz + 3U * i, cap_angles_rad[i], s_pos, s_neg);
        out_slopes_pos[i] = s_pos;
        out_slopes_neg[i] = s_neg;
    }
    return GOBOT_STATUS_OK;
}

inline gobot_status_t ValidateWitnessContext(const gobot_collision_shape_t* shape,
                                             const gobot_collision_witness_context_t* ctx) noexcept {
    if (shape == nullptr || ctx == nullptr) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    if (ctx->struct_size != static_cast<std::uint32_t>(sizeof(*ctx))) {
        return GOBOT_STATUS_ABI_MISMATCH;
    }
    const std::uint32_t expected_iso =
        (shape->kind == GOBOT_COLLISION_SHAPE_SPHERE) ? 1U : 0U;
    if (ctx->valid != 1U || ctx->shape_kind != shape->kind || ctx->shape_id != shape->id ||
        ctx->is_isotropic_sphere != expected_iso ||
        shape->kind == GOBOT_COLLISION_SHAPE_HALFSPACE) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    if (!Finite3(ctx->n_loc) || !Finite3(ctx->core_witness_loc) ||
        !std::isfinite(ctx->h_n) || !std::isfinite(ctx->witness_support_slack_m)) {
        return GOBOT_STATUS_NON_FINITE;
    }
    return GOBOT_STATUS_OK;
}

inline gobot_status_t RunSingleDistanceValidated(
    gobot_collision_solver_t* solver,
    const gobot_collision_shape_t* shape_a,
    const gobot_transform_t& tf_a,
    const gobot_collision_shape_t* shape_b,
    const gobot_transform_t& tf_b,
    bool allow_early_stop,
    double distance_upper_bound,
    bool use_hint_ray,
    const double hint_ray_a[3],
    gobot_collision_distance_result_t* out_result) {
    const rt_coal::Transform3s coal_tf_a = MakeCoalTransform(tf_a);
    const rt_coal::Transform3s coal_tf_b = MakeCoalTransform(tf_b);

    const rt_coal::GJKInitialGuess initial_guess =
        (shape_a->is_bounded && shape_b->is_bounded)
            ? rt_coal::GJKInitialGuess::BoundingVolumeGuess
            : rt_coal::GJKInitialGuess::DefaultGuess;

    bool has_valid_hint = false;
    rt_coal::Vec3s hint_vec(0.0, 0.0, 0.0);
    if (use_hint_ray && hint_ray_a != nullptr && Finite3(hint_ray_a)) {
        hint_vec = rt_coal::Vec3s(hint_ray_a[0], hint_ray_a[1], hint_ray_a[2]);
        const double n2 = hint_vec.squaredNorm();
        has_valid_hint = std::isfinite(n2) && n2 > 1e-12;
    }

    SolverSettingsGuard settings_guard(solver->gjk);
    const double inf_bound = (std::numeric_limits<double>::max)();
    const ResolvedDistance resolved = ResolveDistanceStateMachine(
        [&](const QueryParams& params) {
            if (params.relaxed_tolerance) {
                solver->gjk.gjk_tolerance = rt_coal::GJK_DEFAULT_TOLERANCE;
                solver->gjk.gjk_max_iterations =
                    std::max<std::size_t>(settings_guard.iter, 256U);
                solver->gjk.gjk_variant = rt_coal::GJKVariant::DefaultGJK;
            } else {
                solver->gjk.gjk_tolerance = settings_guard.tol;
                solver->gjk.gjk_max_iterations = settings_guard.iter;
                solver->gjk.gjk_variant = settings_guard.var;
            }
            solver->gjk.distance_upper_bound =
                params.use_distance_upper_bound ? distance_upper_bound : inf_bound;
            switch (params.guess_mode) {
                case QueryGuessMode::Initial:
                    if (!params.swap_order && has_valid_hint) {
                        solver->gjk.gjk_initial_guess =
                            rt_coal::GJKInitialGuess::CachedGuess;
                        solver->gjk.cached_guess = hint_vec;
                    } else {
                        solver->gjk.gjk_initial_guess = initial_guess;
                    }
                    break;
                case QueryGuessMode::DefaultGuess:
                    solver->gjk.gjk_initial_guess = rt_coal::GJKInitialGuess::DefaultGuess;
                    break;
                case QueryGuessMode::CachedYAxis:
                    solver->gjk.gjk_initial_guess = rt_coal::GJKInitialGuess::CachedGuess;
                    solver->gjk.cached_guess = rt_coal::Vec3s(0.0, 1.0, 0.0);
                    break;
            }
            return DispatchQuery(shape_a, coal_tf_a, shape_b, coal_tf_b, &solver->gjk,
                                 params.compute_penetration, params.swap_order);
        },
        allow_early_stop,
        distance_upper_bound);

    double updated_ray[3] = {0.0, 0.0, 0.0};
    const bool can_cache_ray =
        resolved.status == GOBOT_STATUS_OK &&
        resolved.accepted_query_index == 0 &&
        (resolved.early_stopped_beyond_bound ||
         resolved.accepted.gjk_status == RawGjkStatus::NoCollision) &&
        FiniteVec3(solver->gjk.cached_guess) &&
        solver->gjk.cached_guess.squaredNorm() > 1e-12;
    if (can_cache_ray) {
        updated_ray[0] = solver->gjk.cached_guess[0];
        updated_ray[1] = solver->gjk.cached_guess[1];
        updated_ray[2] = solver->gjk.cached_guess[2];
    }

    return FinalizeDistanceResult(
        resolved, tf_a.position, tf_b.position, can_cache_ray, updated_ray, out_result);
}

}  // namespace

extern "C" {

const char* gobot_collision_shape_kind_string(gobot_collision_shape_kind_t kind) {
    switch (kind) {
        case GOBOT_COLLISION_SHAPE_SPHERE:
            return "SPHERE";
        case GOBOT_COLLISION_SHAPE_CAPSULE:
            return "CAPSULE";
        case GOBOT_COLLISION_SHAPE_BOX:
            return "BOX";
        case GOBOT_COLLISION_SHAPE_CYLINDER:
            return "CYLINDER";
        case GOBOT_COLLISION_SHAPE_ELLIPSOID:
            return "ELLIPSOID";
        case GOBOT_COLLISION_SHAPE_HALFSPACE:
            return "HALFSPACE";
        case GOBOT_COLLISION_SHAPE_CONVEX:
            return "CONVEX";
        default:
            return "UNKNOWN";
    }
}

const char* gobot_collision_query_status_string(gobot_collision_query_status_t query_status) {
    switch (query_status) {
        case GOBOT_COLLISION_QUERY_CERTIFIED:
            return "CERTIFIED";
        case GOBOT_COLLISION_QUERY_BEYOND_BOUND:
            return "BEYOND_BOUND";
        case GOBOT_COLLISION_QUERY_CONSERVATIVE_STOP:
            return "CONSERVATIVE_STOP";
        default:
            return "UNKNOWN";
    }
}

const char* gobot_collision_stop_reason_string(gobot_collision_stop_reason_t stop_reason) {
    switch (stop_reason) {
        case GOBOT_COLLISION_STOP_NONE:
            return "NONE";
        case GOBOT_COLLISION_STOP_SOLVER_UNCONVERGED:
            return "SOLVER_UNCONVERGED";
        case GOBOT_COLLISION_STOP_DEGENERATE_NORMAL:
            return "DEGENERATE_NORMAL";
        default:
            return "UNKNOWN";
    }
}

gobot_status_t gobot_collision_shape_create_sphere(double radius,
                                                   gobot_collision_shape_t** out_shape) {
    if (!CheckThreadFpEnvFast()) {
        return GOBOT_STATUS_FP_ENV_ERROR;
    }
    if (out_shape == nullptr) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    if (!std::isfinite(radius)) {
        return GOBOT_STATUS_NON_FINITE;
    }
    if (radius < 0.0) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    try {
        const double param[3] = {radius, 0.0, 0.0};
        gobot_collision_shape_t* wrapped = WrapShape(
            GOBOT_COLLISION_SHAPE_SPHERE, std::make_unique<rt_coal::Sphere>(radius),
            true, param, 0.0, 0.0);
        if (wrapped == nullptr) {
            return GOBOT_STATUS_NUMERICAL_ERROR;
        }
        *out_shape = wrapped;
        return GOBOT_STATUS_OK;
    } catch (...) {
        return GOBOT_STATUS_INTERNAL_ERROR;
    }
}

gobot_status_t gobot_collision_shape_create_capsule(double radius,
                                                    double half_length,
                                                    gobot_collision_shape_t** out_shape) {
    if (!CheckThreadFpEnvFast()) {
        return GOBOT_STATUS_FP_ENV_ERROR;
    }
    if (out_shape == nullptr) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    if (!std::isfinite(radius) || !std::isfinite(half_length)) {
        return GOBOT_STATUS_NON_FINITE;
    }
    if (radius < 0.0 || half_length < 0.0) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    if (!std::isfinite(2.0 * half_length)) {
        return GOBOT_STATUS_NUMERICAL_ERROR;
    }
    try {
        const double param[3] = {radius, half_length, 0.0};
        gobot_collision_shape_t* wrapped = WrapShape(
            GOBOT_COLLISION_SHAPE_CAPSULE,
            std::make_unique<rt_coal::Capsule>(radius, 2.0 * half_length),
            true, param, 0.0, radius);
        if (wrapped == nullptr) {
            return GOBOT_STATUS_NUMERICAL_ERROR;
        }
        *out_shape = wrapped;
        return GOBOT_STATUS_OK;
    } catch (...) {
        return GOBOT_STATUS_INTERNAL_ERROR;
    }
}

gobot_status_t gobot_collision_shape_create_box(double hx,
                                                double hy,
                                                double hz,
                                                gobot_collision_shape_t** out_shape) {
    if (!CheckThreadFpEnvFast()) {
        return GOBOT_STATUS_FP_ENV_ERROR;
    }
    if (out_shape == nullptr) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    if (!std::isfinite(hx) || !std::isfinite(hy) || !std::isfinite(hz)) {
        return GOBOT_STATUS_NON_FINITE;
    }
    if (hx <= 0.0 || hy <= 0.0 || hz <= 0.0) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    if (!std::isfinite(2.0 * hx) || !std::isfinite(2.0 * hy) || !std::isfinite(2.0 * hz)) {
        return GOBOT_STATUS_NUMERICAL_ERROR;
    }
    try {
        const double param[3] = {hx, hy, hz};
        gobot_collision_shape_t* wrapped = WrapShape(
            GOBOT_COLLISION_SHAPE_BOX,
            std::make_unique<rt_coal::Box>(2.0 * hx, 2.0 * hy, 2.0 * hz),
            true, param, 0.0, 0.0);
        if (wrapped == nullptr) {
            return GOBOT_STATUS_NUMERICAL_ERROR;
        }
        *out_shape = wrapped;
        return GOBOT_STATUS_OK;
    } catch (...) {
        return GOBOT_STATUS_INTERNAL_ERROR;
    }
}

gobot_status_t gobot_collision_shape_create_cylinder(double radius,
                                                     double half_length,
                                                     gobot_collision_shape_t** out_shape) {
    if (!CheckThreadFpEnvFast()) {
        return GOBOT_STATUS_FP_ENV_ERROR;
    }
    if (out_shape == nullptr) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    if (!std::isfinite(radius) || !std::isfinite(half_length)) {
        return GOBOT_STATUS_NON_FINITE;
    }
    if (radius <= 0.0 || half_length <= 0.0) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    if (!std::isfinite(2.0 * half_length)) {
        return GOBOT_STATUS_NUMERICAL_ERROR;
    }
    try {
        const double param[3] = {radius, half_length, 0.0};
        gobot_collision_shape_t* wrapped = WrapShape(
            GOBOT_COLLISION_SHAPE_CYLINDER,
            std::make_unique<rt_coal::Cylinder>(radius, 2.0 * half_length),
            true, param, 0.0, 0.0);
        if (wrapped == nullptr) {
            return GOBOT_STATUS_NUMERICAL_ERROR;
        }
        *out_shape = wrapped;
        return GOBOT_STATUS_OK;
    } catch (...) {
        return GOBOT_STATUS_INTERNAL_ERROR;
    }
}

gobot_status_t gobot_collision_shape_create_ellipsoid(double rx,
                                                      double ry,
                                                      double rz,
                                                      gobot_collision_shape_t** out_shape) {
    if (!CheckThreadFpEnvFast()) {
        return GOBOT_STATUS_FP_ENV_ERROR;
    }
    if (out_shape == nullptr) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    if (!std::isfinite(rx) || !std::isfinite(ry) || !std::isfinite(rz)) {
        return GOBOT_STATUS_NON_FINITE;
    }
    if (rx <= 0.0 || ry <= 0.0 || rz <= 0.0) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    try {
        const double param[3] = {rx, ry, rz};
        gobot_collision_shape_t* wrapped = WrapShape(
            GOBOT_COLLISION_SHAPE_ELLIPSOID,
            std::make_unique<rt_coal::Ellipsoid>(rx, ry, rz),
            true, param, 0.0, 0.0);
        if (wrapped == nullptr) {
            return GOBOT_STATUS_NUMERICAL_ERROR;
        }
        *out_shape = wrapped;
        return GOBOT_STATUS_OK;
    } catch (...) {
        return GOBOT_STATUS_INTERNAL_ERROR;
    }
}

gobot_status_t gobot_collision_shape_create_halfspace(const double normal[3],
                                                      double offset,
                                                      gobot_collision_shape_t** out_shape) {
    if (!CheckThreadFpEnvFast()) {
        return GOBOT_STATUS_FP_ENV_ERROR;
    }
    if (normal == nullptr || out_shape == nullptr) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    if (!Finite3(normal) || !std::isfinite(offset)) {
        return GOBOT_STATUS_NON_FINITE;
    }
    const double n2 = normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2];
    const double len =
        std::isfinite(n2) ? std::sqrt(n2) : std::hypot(normal[0], normal[1], normal[2]);
    if (!std::isfinite(len) || len <= 1e-12) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    const double unit_n[3] = {normal[0] / len, normal[1] / len, normal[2] / len};
    const double unit_offset = offset / len;
    if (!Finite3(unit_n) || !std::isfinite(unit_offset)) {
        return GOBOT_STATUS_NON_FINITE;
    }
    try {
        gobot_collision_shape_t* wrapped = WrapShape(
            GOBOT_COLLISION_SHAPE_HALFSPACE,
            std::make_unique<rt_coal::Halfspace>(
                rt_coal::Vec3s(unit_n[0], unit_n[1], unit_n[2]), unit_offset),
            false, unit_n, unit_offset, 0.0);
        if (wrapped == nullptr) {
            return GOBOT_STATUS_NUMERICAL_ERROR;
        }
        *out_shape = wrapped;
        return GOBOT_STATUS_OK;
    } catch (...) {
        return GOBOT_STATUS_INTERNAL_ERROR;
    }
}

gobot_status_t gobot_collision_shape_create_convex(const double* points_xyz,
                                                   uint64_t num_points,
                                                   double swept_sphere_radius,
                                                   gobot_collision_shape_t** out_shape) {
    if (!CheckThreadFpEnvFast()) {
        return GOBOT_STATUS_FP_ENV_ERROR;
    }
    if (points_xyz == nullptr || num_points == 0ULL || out_shape == nullptr) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    if (num_points > static_cast<std::uint64_t>(std::numeric_limits<unsigned int>::max()) / 3ULL) {
        return GOBOT_STATUS_CAPACITY_EXCEEDED;
    }
    if (!std::isfinite(swept_sphere_radius)) {
        return GOBOT_STATUS_NON_FINITE;
    }
    if (swept_sphere_radius < 0.0) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    const std::size_t n = static_cast<std::size_t>(num_points);
    for (std::size_t i = 0; i < n; ++i) {
        if (!Finite3(points_xyz + 3U * i)) {
            return GOBOT_STATUS_NON_FINITE;
        }
    }
    try {
        auto pts = std::make_shared<std::vector<rt_coal::Vec3s>>();
        pts->reserve(n);
        std::vector<double> xs;
        std::vector<double> ys;
        std::vector<double> zs;
        xs.reserve(n);
        ys.reserve(n);
        zs.reserve(n);
        for (std::size_t i = 0; i < n; ++i) {
            const double* p = points_xyz + 3U * i;
            pts->emplace_back(p[0], p[1], p[2]);
            xs.push_back(p[0]);
            ys.push_back(p[1]);
            zs.push_back(p[2]);
        }
        const double param[3] = {0.0, 0.0, 0.0};
        gobot_collision_shape_t* wrapped = WrapShape(
            GOBOT_COLLISION_SHAPE_CONVEX,
            std::make_unique<PointCloudConvex>(std::move(pts), swept_sphere_radius),
            true, param, 0.0, swept_sphere_radius,
            std::move(xs), std::move(ys), std::move(zs));
        if (wrapped == nullptr) {
            return GOBOT_STATUS_NUMERICAL_ERROR;
        }
        *out_shape = wrapped;
        return GOBOT_STATUS_OK;
    } catch (...) {
        return GOBOT_STATUS_INTERNAL_ERROR;
    }
}

void gobot_collision_shape_destroy(gobot_collision_shape_t* shape) {
    delete shape;
}

gobot_status_t gobot_collision_shape_kind(const gobot_collision_shape_t* shape,
                                          gobot_collision_shape_kind_t* out_kind) {
    if (!CheckThreadFpEnvFast()) {
        return GOBOT_STATUS_FP_ENV_ERROR;
    }
    if (shape == nullptr || out_kind == nullptr) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    SolveAllocScope alloc_scope;
    *out_kind = shape->kind;
    return GOBOT_STATUS_OK;
}

gobot_status_t gobot_collision_shape_convex_vertex_count(const gobot_collision_shape_t* shape,
                                                         uint64_t* out_num_vertices) {
    if (!CheckThreadFpEnvFast()) {
        return GOBOT_STATUS_FP_ENV_ERROR;
    }
    if (shape == nullptr || out_num_vertices == nullptr) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    SolveAllocScope alloc_scope;
    *out_num_vertices = static_cast<std::uint64_t>(shape->convex_xs.size());
    return GOBOT_STATUS_OK;
}

gobot_status_t gobot_collision_shape_local_bounds(const gobot_collision_shape_t* shape,
                                                  gobot_collision_local_bounds_t* out_bounds) {
    if (!CheckThreadFpEnvFast()) {
        return GOBOT_STATUS_FP_ENV_ERROR;
    }
    if (shape == nullptr || out_bounds == nullptr) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    if (out_bounds->struct_size != static_cast<std::uint32_t>(sizeof(*out_bounds))) {
        return GOBOT_STATUS_ABI_MISMATCH;
    }
    SolveAllocScope alloc_scope;
    std::memset(out_bounds, 0, sizeof(*out_bounds));
    out_bounds->struct_size = static_cast<std::uint32_t>(sizeof(*out_bounds));
    if (!shape->is_bounded) {
        out_bounds->is_bounded = 0U;
        return GOBOT_STATUS_OK;
    }
    out_bounds->is_bounded = 1U;
    for (int k = 0; k < 3; ++k) {
        out_bounds->aabb_min[k] = shape->aabb_min[k];
        out_bounds->aabb_max[k] = shape->aabb_max[k];
        out_bounds->sphere_center[k] = shape->sphere_center[k];
    }
    out_bounds->sphere_radius = shape->sphere_radius;
    return GOBOT_STATUS_OK;
}

gobot_status_t gobot_collision_solver_create(const gobot_collision_solver_config_t* config,
                                             gobot_collision_solver_t** out_solver) {
    if (!CheckThreadFpEnvFast()) {
        return GOBOT_STATUS_FP_ENV_ERROR;
    }
    if (out_solver == nullptr) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    gobot_collision_solver_config_t cfg = GOBOT_COLLISION_SOLVER_CONFIG_INIT;
    if (config != nullptr) {
        if (config->struct_size != static_cast<std::uint32_t>(sizeof(*config))) {
            return GOBOT_STATUS_ABI_MISMATCH;
        }
        if (config->reserved0 != 0U) {
            return GOBOT_STATUS_INVALID_ARGUMENT;
        }
        if (!std::isfinite(config->gjk_tolerance) || !std::isfinite(config->epa_tolerance)) {
            return GOBOT_STATUS_NON_FINITE;
        }
        if (config->gjk_max_iterations == 0U ||
            config->gjk_max_iterations > GOBOT_COLLISION_MAX_GJK_ITER ||
            config->epa_max_iterations == 0U ||
            config->epa_max_iterations > GOBOT_COLLISION_MAX_EPA_ITER ||
            config->gjk_tolerance <= 0.0 || config->epa_tolerance <= 0.0) {
            return GOBOT_STATUS_INVALID_ARGUMENT;
        }
        cfg = *config;
    }

    try {
        auto solver = std::make_unique<gobot_collision_solver_t>();
        solver->config = cfg;
        solver->gjk.enable_cached_guess = false;
        solver->gjk.gjk_max_iterations = static_cast<std::size_t>(cfg.gjk_max_iterations);
        solver->gjk.gjk_tolerance = cfg.gjk_tolerance;
        solver->gjk.epa_max_iterations = static_cast<std::size_t>(cfg.epa_max_iterations);
        solver->gjk.epa_tolerance = cfg.epa_tolerance;
        /* Upfront EPA vertex/face storage allocation so even the first
         * penetrating query executes with zero hot-loop heap allocations. */
        solver->gjk.epa.reset(solver->gjk.epa_max_iterations, solver->gjk.epa_tolerance);
        *out_solver = solver.release();
        return GOBOT_STATUS_OK;
    } catch (...) {
        return GOBOT_STATUS_INTERNAL_ERROR;
    }
}

void gobot_collision_solver_destroy(gobot_collision_solver_t* solver) {
    delete solver;
}

gobot_status_t gobot_collision_solver_config(const gobot_collision_solver_t* solver,
                                             gobot_collision_solver_config_t* out_config) {
    if (!CheckThreadFpEnvFast()) {
        return GOBOT_STATUS_FP_ENV_ERROR;
    }
    if (solver == nullptr || out_config == nullptr) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    if (out_config->struct_size != static_cast<std::uint32_t>(sizeof(*out_config))) {
        return GOBOT_STATUS_ABI_MISMATCH;
    }
    SolveAllocScope alloc_scope;
    *out_config = solver->config;
    return GOBOT_STATUS_OK;
}

gobot_status_t gobot_collision_transform_aabb(const gobot_collision_shape_t* shape,
                                              const gobot_transform_t* transform,
                                              gobot_aabb_t* out_aabb) {
    if (!CheckThreadFpEnvFast()) {
        return GOBOT_STATUS_FP_ENV_ERROR;
    }
    if (shape == nullptr || transform == nullptr || out_aabb == nullptr) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    if (out_aabb->struct_size != static_cast<std::uint32_t>(sizeof(*out_aabb))) {
        return GOBOT_STATUS_ABI_MISMATCH;
    }
    if (RangesOverlap(out_aabb, sizeof(*out_aabb), transform, sizeof(*transform))) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    const gobot_status_t tf_st = ValidateTransformSo3(transform);
    if (tf_st != GOBOT_STATUS_OK) {
        return tf_st;
    }
    SolveAllocScope alloc_scope;
    if (!ComputeTransformedAabbUnchecked(*shape, *transform, out_aabb)) {
        return GOBOT_STATUS_NUMERICAL_ERROR;
    }
    return GOBOT_STATUS_OK;
}

gobot_status_t gobot_collision_transform_aabbs(const gobot_collision_shape_t* const* shapes,
                                               const gobot_transform_t* transforms,
                                               uint64_t count,
                                               gobot_aabb_t* out_aabbs) {
    if (!CheckThreadFpEnvFast()) {
        return GOBOT_STATUS_FP_ENV_ERROR;
    }
    if (count == 0ULL) {
        return GOBOT_STATUS_OK;
    }
    if (shapes == nullptr || transforms == nullptr || out_aabbs == nullptr) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    const std::size_t n = static_cast<std::size_t>(count);
    if (n > std::numeric_limits<std::size_t>::max() / sizeof(gobot_transform_t)) {
        return GOBOT_STATUS_CAPACITY_EXCEEDED;
    }
    const std::size_t out_bytes = n * sizeof(gobot_aabb_t);
    if (RangesOverlap(out_aabbs, out_bytes, transforms, n * sizeof(gobot_transform_t)) ||
        RangesOverlap(out_aabbs, out_bytes, shapes, n * sizeof(const gobot_collision_shape_t*))) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    /* Pre-validate all inputs before mutating any output. */
    for (std::size_t i = 0; i < n; ++i) {
        if (shapes[i] == nullptr) {
            return GOBOT_STATUS_INVALID_ARGUMENT;
        }
        if (out_aabbs[i].struct_size != static_cast<std::uint32_t>(sizeof(gobot_aabb_t))) {
            return GOBOT_STATUS_ABI_MISMATCH;
        }
        const gobot_status_t tf_st = ValidateTransformSo3(&transforms[i]);
        if (tf_st != GOBOT_STATUS_OK) {
            return tf_st;
        }
    }
    SolveAllocScope alloc_scope;
    constexpr std::size_t kStackBatch = 64U;
    if (n <= kStackBatch) {
        gobot_aabb_t tmp[kStackBatch];
        for (std::size_t i = 0; i < n; ++i) {
            if (!ComputeTransformedAabbUnchecked(*shapes[i], transforms[i], &tmp[i])) {
                return GOBOT_STATUS_NUMERICAL_ERROR;
            }
        }
        std::memcpy(out_aabbs, tmp, n * sizeof(gobot_aabb_t));
    } else {
        gobot_aabb_t tmp{};
        for (std::size_t i = 0; i < n; ++i) {
            if (!ComputeTransformedAabbUnchecked(*shapes[i], transforms[i], &tmp)) {
                return GOBOT_STATUS_NUMERICAL_ERROR;
            }
        }
        for (std::size_t i = 0; i < n; ++i) {
            (void)ComputeTransformedAabbUnchecked(*shapes[i], transforms[i], &out_aabbs[i]);
        }
    }
    return GOBOT_STATUS_OK;
}

gobot_status_t gobot_collision_transform_halfspace(
    const gobot_collision_shape_t* shape,
    const gobot_transform_t* transform,
    gobot_collision_halfspace_world_t* out_halfspace) {
    if (!CheckThreadFpEnvFast()) {
        return GOBOT_STATUS_FP_ENV_ERROR;
    }
    if (shape == nullptr || transform == nullptr || out_halfspace == nullptr) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    if (out_halfspace->struct_size != static_cast<std::uint32_t>(sizeof(*out_halfspace))) {
        return GOBOT_STATUS_ABI_MISMATCH;
    }
    if (RangesOverlap(out_halfspace, sizeof(*out_halfspace), transform, sizeof(*transform))) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    const gobot_status_t tf_st = ValidateTransformSo3(transform);
    if (tf_st != GOBOT_STATUS_OK) {
        return tf_st;
    }
    SolveAllocScope alloc_scope;
    gobot_collision_halfspace_world_t tmp{};
    tmp.struct_size = static_cast<std::uint32_t>(sizeof(tmp));
    if (shape->kind == GOBOT_COLLISION_SHAPE_HALFSPACE) {
        double normal[3] = {0.0, 0.0, 0.0};
        double offset = 0.0;
        if (!ComputeTransformedHalfspaceUnchecked(*shape, *transform, normal, offset)) {
            return GOBOT_STATUS_NUMERICAL_ERROR;
        }
        tmp.valid = 1U;
        tmp.unit_normal[0] = normal[0];
        tmp.unit_normal[1] = normal[1];
        tmp.unit_normal[2] = normal[2];
        tmp.offset = offset;
    }
    *out_halfspace = tmp;
    return GOBOT_STATUS_OK;
}

gobot_status_t gobot_collision_broad_phase_lower_bound(
    const gobot_collision_shape_t* shape_a,
    const gobot_transform_t* tf_a,
    const gobot_collision_shape_t* shape_b,
    const gobot_transform_t* tf_b,
    gobot_collision_broad_phase_result_t* out_result) {
    if (!CheckThreadFpEnvFast()) {
        return GOBOT_STATUS_FP_ENV_ERROR;
    }
    if (shape_a == nullptr || tf_a == nullptr || shape_b == nullptr || tf_b == nullptr ||
        out_result == nullptr) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    if (out_result->struct_size != static_cast<std::uint32_t>(sizeof(*out_result))) {
        return GOBOT_STATUS_ABI_MISMATCH;
    }
    if (RangesOverlap(out_result, sizeof(*out_result), tf_a, sizeof(*tf_a)) ||
        RangesOverlap(out_result, sizeof(*out_result), tf_b, sizeof(*tf_b))) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    const gobot_status_t st_a = ValidateTransformSo3(tf_a);
    if (st_a != GOBOT_STATUS_OK) {
        return st_a;
    }
    const gobot_status_t st_b = ValidateTransformSo3(tf_b);
    if (st_b != GOBOT_STATUS_OK) {
        return st_b;
    }
    SolveAllocScope alloc_scope;
    if (!ComputeBroadPhaseUnchecked(*shape_a, *tf_a, *shape_b, *tf_b, out_result)) {
        return GOBOT_STATUS_NUMERICAL_ERROR;
    }
    return GOBOT_STATUS_OK;
}

gobot_status_t gobot_collision_broad_phase_batch(
    const gobot_collision_shape_t* const* shapes,
    const gobot_transform_t* transforms,
    uint64_t num_shapes,
    const gobot_collision_pair_index_t* pairs,
    uint64_t num_pairs,
    gobot_collision_broad_phase_result_t* out_results) {
    if (!CheckThreadFpEnvFast()) {
        return GOBOT_STATUS_FP_ENV_ERROR;
    }
    if (num_pairs == 0ULL) {
        if (num_shapes > 0ULL && (shapes == nullptr || transforms == nullptr)) {
            return GOBOT_STATUS_INVALID_ARGUMENT;
        }
        return GOBOT_STATUS_OK;
    }
    if (num_shapes == 0ULL || shapes == nullptr || transforms == nullptr || pairs == nullptr ||
        out_results == nullptr) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    const std::size_t n_shapes = static_cast<std::size_t>(num_shapes);
    const std::size_t n_pairs = static_cast<std::size_t>(num_pairs);
    if (n_shapes > std::numeric_limits<std::size_t>::max() / sizeof(gobot_transform_t) ||
        n_pairs > std::numeric_limits<std::size_t>::max() /
                      sizeof(gobot_collision_broad_phase_result_t)) {
        return GOBOT_STATUS_CAPACITY_EXCEEDED;
    }
    const std::size_t out_bytes = n_pairs * sizeof(gobot_collision_broad_phase_result_t);
    if (RangesOverlap(out_results, out_bytes, transforms, n_shapes * sizeof(gobot_transform_t)) ||
        RangesOverlap(out_results, out_bytes, pairs, n_pairs * sizeof(gobot_collision_pair_index_t)) ||
        RangesOverlap(out_results, out_bytes, shapes,
                      n_shapes * sizeof(const gobot_collision_shape_t*))) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }

    for (std::size_t i = 0; i < n_shapes; ++i) {
        if (shapes[i] == nullptr) {
            return GOBOT_STATUS_INVALID_ARGUMENT;
        }
        const gobot_status_t st = ValidateTransformSo3(&transforms[i]);
        if (st != GOBOT_STATUS_OK) {
            return st;
        }
    }
    for (std::size_t p = 0; p < n_pairs; ++p) {
        if (pairs[p].index_a >= num_shapes || pairs[p].index_b >= num_shapes) {
            return GOBOT_STATUS_INVALID_ARGUMENT;
        }
        if (out_results[p].struct_size !=
            static_cast<std::uint32_t>(sizeof(gobot_collision_broad_phase_result_t))) {
            return GOBOT_STATUS_ABI_MISMATCH;
        }
    }

    SolveAllocScope alloc_scope;
    /* Strictly bounded compile-time stack cache (256 * 40 B = 10 KB max, never
     * scaling with caller `num_shapes`). Larger shape arrays fall back to direct
     * evaluation or callers may pass a pre-allocated `gobot_collision_broad_phase_workspace_t`. */
    constexpr std::size_t kFixedStackShapeCache = 256U;
    if (n_shapes <= kFixedStackShapeCache) {
        BroadPhaseCachedShape stack_cache[kFixedStackShapeCache];
        return RunBroadPhaseBatchWithCache(
            shapes, transforms, n_shapes, pairs, n_pairs, stack_cache, out_results);
    }

    constexpr std::size_t kStackBatch = 64U;
    if (n_pairs <= kStackBatch) {
        gobot_collision_broad_phase_result_t tmp[kStackBatch];
        for (std::size_t p = 0; p < n_pairs; ++p) {
            const std::size_t ia = static_cast<std::size_t>(pairs[p].index_a);
            const std::size_t ib = static_cast<std::size_t>(pairs[p].index_b);
            if (!ComputeBroadPhaseUnchecked(*shapes[ia], transforms[ia], *shapes[ib], transforms[ib],
                                            &tmp[p])) {
                return GOBOT_STATUS_NUMERICAL_ERROR;
            }
        }
        std::memcpy(out_results, tmp, n_pairs * sizeof(gobot_collision_broad_phase_result_t));
    } else {
        gobot_collision_broad_phase_result_t tmp{};
        for (std::size_t p = 0; p < n_pairs; ++p) {
            const std::size_t ia = static_cast<std::size_t>(pairs[p].index_a);
            const std::size_t ib = static_cast<std::size_t>(pairs[p].index_b);
            if (!ComputeBroadPhaseUnchecked(*shapes[ia], transforms[ia], *shapes[ib], transforms[ib],
                                            &tmp)) {
                return GOBOT_STATUS_NUMERICAL_ERROR;
            }
        }
        for (std::size_t p = 0; p < n_pairs; ++p) {
            const std::size_t ia = static_cast<std::size_t>(pairs[p].index_a);
            const std::size_t ib = static_cast<std::size_t>(pairs[p].index_b);
            (void)ComputeBroadPhaseUnchecked(*shapes[ia], transforms[ia], *shapes[ib],
                                             transforms[ib], &out_results[p]);
        }
    }
    return GOBOT_STATUS_OK;
}

gobot_status_t gobot_collision_broad_phase_workspace_create(
    uint64_t max_shapes,
    gobot_collision_broad_phase_workspace_t** out_workspace) {
    if (!CheckThreadFpEnvFast()) {
        return GOBOT_STATUS_FP_ENV_ERROR;
    }
    if (out_workspace == nullptr || max_shapes == 0ULL) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    if (max_shapes > static_cast<uint64_t>(GOBOT_COLLISION_MAX_BROAD_PHASE_SHAPES)) {
        return GOBOT_STATUS_CAPACITY_EXCEEDED;
    }
    try {
        auto ws = std::make_unique<gobot_collision_broad_phase_workspace_t>();
        ws->capacity = max_shapes;
        ws->shapes.resize(static_cast<std::size_t>(max_shapes));
        *out_workspace = ws.release();
        return GOBOT_STATUS_OK;
    } catch (...) {
        return GOBOT_STATUS_INTERNAL_ERROR;
    }
}

void gobot_collision_broad_phase_workspace_destroy(
    gobot_collision_broad_phase_workspace_t* workspace) {
    delete workspace;
}

gobot_status_t gobot_collision_broad_phase_workspace_capacity(
    const gobot_collision_broad_phase_workspace_t* workspace,
    uint64_t* out_max_shapes) {
    if (!CheckThreadFpEnvFast()) {
        return GOBOT_STATUS_FP_ENV_ERROR;
    }
    if (workspace == nullptr || out_max_shapes == nullptr) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    SolveAllocScope alloc_scope;
    *out_max_shapes = workspace->capacity;
    return GOBOT_STATUS_OK;
}

gobot_status_t gobot_collision_broad_phase_batch_with_workspace(
    gobot_collision_broad_phase_workspace_t* workspace,
    const gobot_collision_shape_t* const* shapes,
    const gobot_transform_t* transforms,
    uint64_t num_shapes,
    const gobot_collision_pair_index_t* pairs,
    uint64_t num_pairs,
    gobot_collision_broad_phase_result_t* out_results) {
    if (!CheckThreadFpEnvFast()) {
        return GOBOT_STATUS_FP_ENV_ERROR;
    }
    if (workspace == nullptr) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    if (num_shapes > workspace->capacity) {
        return GOBOT_STATUS_CAPACITY_EXCEEDED;
    }
    if (num_pairs == 0ULL) {
        if (num_shapes > 0ULL && (shapes == nullptr || transforms == nullptr)) {
            return GOBOT_STATUS_INVALID_ARGUMENT;
        }
        return GOBOT_STATUS_OK;
    }
    if (num_shapes == 0ULL || shapes == nullptr || transforms == nullptr || pairs == nullptr ||
        out_results == nullptr) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    const std::size_t n_shapes = static_cast<std::size_t>(num_shapes);
    const std::size_t n_pairs = static_cast<std::size_t>(num_pairs);
    if (n_shapes > std::numeric_limits<std::size_t>::max() / sizeof(gobot_transform_t) ||
        n_pairs > std::numeric_limits<std::size_t>::max() /
                      sizeof(gobot_collision_broad_phase_result_t)) {
        return GOBOT_STATUS_CAPACITY_EXCEEDED;
    }
    const std::size_t out_bytes = n_pairs * sizeof(gobot_collision_broad_phase_result_t);
    const std::size_t ws_buf_bytes = workspace->shapes.size() * sizeof(BroadPhaseCachedShape);
    if (RangesOverlap(out_results, out_bytes, transforms, n_shapes * sizeof(gobot_transform_t)) ||
        RangesOverlap(out_results, out_bytes, pairs, n_pairs * sizeof(gobot_collision_pair_index_t)) ||
        RangesOverlap(out_results, out_bytes, shapes,
                      n_shapes * sizeof(const gobot_collision_shape_t*)) ||
        RangesOverlap(out_results, out_bytes, workspace, sizeof(*workspace)) ||
        RangesOverlap(out_results, out_bytes, workspace->shapes.data(), ws_buf_bytes)) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }

    for (std::size_t i = 0; i < n_shapes; ++i) {
        if (shapes[i] == nullptr) {
            return GOBOT_STATUS_INVALID_ARGUMENT;
        }
        const gobot_status_t st = ValidateTransformSo3(&transforms[i]);
        if (st != GOBOT_STATUS_OK) {
            return st;
        }
    }
    for (std::size_t p = 0; p < n_pairs; ++p) {
        if (pairs[p].index_a >= num_shapes || pairs[p].index_b >= num_shapes) {
            return GOBOT_STATUS_INVALID_ARGUMENT;
        }
        if (out_results[p].struct_size !=
            static_cast<std::uint32_t>(sizeof(gobot_collision_broad_phase_result_t))) {
            return GOBOT_STATUS_ABI_MISMATCH;
        }
    }

    SolveAllocScope alloc_scope;
    return RunBroadPhaseBatchWithCache(
        shapes, transforms, n_shapes, pairs, n_pairs, workspace->shapes.data(), out_results);
}

gobot_status_t gobot_collision_distance(gobot_collision_solver_t* solver,
                                        const gobot_collision_shape_t* shape_a,
                                        const gobot_transform_t* tf_a,
                                        const gobot_collision_shape_t* shape_b,
                                        const gobot_transform_t* tf_b,
                                        const gobot_collision_query_options_t* options,
                                        gobot_collision_distance_result_t* out_result) {
    if (!CheckThreadFpEnvFast()) {
        return GOBOT_STATUS_FP_ENV_ERROR;
    }
    if (solver == nullptr || shape_a == nullptr || tf_a == nullptr || shape_b == nullptr ||
        tf_b == nullptr || out_result == nullptr) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    if (out_result->struct_size != static_cast<std::uint32_t>(sizeof(*out_result))) {
        return GOBOT_STATUS_ABI_MISMATCH;
    }
    if (RangesOverlap(out_result, sizeof(*out_result), tf_a, sizeof(*tf_a)) ||
        RangesOverlap(out_result, sizeof(*out_result), tf_b, sizeof(*tf_b)) ||
        (options != nullptr &&
         RangesOverlap(out_result, sizeof(*out_result), options, sizeof(*options)))) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }

    const gobot_status_t st_a = ValidateTransformSo3(tf_a);
    if (st_a != GOBOT_STATUS_OK) {
        return st_a;
    }
    const gobot_status_t st_b = ValidateTransformSo3(tf_b);
    if (st_b != GOBOT_STATUS_OK) {
        return st_b;
    }

    bool allow_early_stop = false;
    double distance_upper_bound = 0.0;
    bool use_hint_ray = false;
    const double* hint_ray_a = nullptr;

    if (options != nullptr) {
        if (options->struct_size != static_cast<std::uint32_t>(sizeof(*options))) {
            return GOBOT_STATUS_ABI_MISMATCH;
        }
        if (options->use_upper_bound > 1U || options->use_hint_ray > 1U ||
            options->reserved0 != 0U) {
            return GOBOT_STATUS_INVALID_ARGUMENT;
        }
        if (options->use_upper_bound != 0U) {
            if (!std::isfinite(options->distance_upper_bound)) {
                return GOBOT_STATUS_NON_FINITE;
            }
            if (options->distance_upper_bound < 0.0) {
                return GOBOT_STATUS_INVALID_ARGUMENT;
            }
            allow_early_stop = true;
            distance_upper_bound = options->distance_upper_bound;
        }
        if (options->use_hint_ray != 0U) {
            if (!Finite3(options->hint_ray_a)) {
                return GOBOT_STATUS_NON_FINITE;
            }
            use_hint_ray = true;
            hint_ray_a = options->hint_ray_a;
        }
    }

    if (shape_a->kind == GOBOT_COLLISION_SHAPE_HALFSPACE &&
        shape_b->kind == GOBOT_COLLISION_SHAPE_HALFSPACE) {
        return GOBOT_STATUS_UNSUPPORTED;
    }

    try {
        SolveAllocScope alloc_scope;
        return RunSingleDistanceValidated(
            solver, shape_a, *tf_a, shape_b, *tf_b, allow_early_stop, distance_upper_bound,
            use_hint_ray, hint_ray_a, out_result);
    } catch (...) {
        return GOBOT_STATUS_INTERNAL_ERROR;
    }
}

gobot_status_t gobot_collision_distance_batch(gobot_collision_solver_t* solver,
                                              const gobot_collision_shape_t* const* shapes,
                                              const gobot_transform_t* transforms,
                                              uint64_t num_shapes,
                                              const gobot_collision_batch_query_t* queries,
                                              uint64_t num_queries,
                                              gobot_collision_distance_result_t* out_results) {
    if (!CheckThreadFpEnvFast()) {
        return GOBOT_STATUS_FP_ENV_ERROR;
    }
    if (solver == nullptr) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    if (num_queries == 0ULL) {
        if (num_shapes > 0ULL && (shapes == nullptr || transforms == nullptr)) {
            return GOBOT_STATUS_INVALID_ARGUMENT;
        }
        return GOBOT_STATUS_OK;
    }
    if (num_shapes == 0ULL || shapes == nullptr || transforms == nullptr || queries == nullptr ||
        out_results == nullptr) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    const std::size_t n_shapes = static_cast<std::size_t>(num_shapes);
    const std::size_t n_queries = static_cast<std::size_t>(num_queries);
    if (n_shapes > std::numeric_limits<std::size_t>::max() / sizeof(gobot_transform_t) ||
        n_queries > std::numeric_limits<std::size_t>::max() /
                        sizeof(gobot_collision_distance_result_t)) {
        return GOBOT_STATUS_CAPACITY_EXCEEDED;
    }
    const std::size_t out_bytes = n_queries * sizeof(gobot_collision_distance_result_t);
    if (RangesOverlap(out_results, out_bytes, transforms, n_shapes * sizeof(gobot_transform_t)) ||
        RangesOverlap(out_results, out_bytes, queries,
                      n_queries * sizeof(gobot_collision_batch_query_t)) ||
        RangesOverlap(out_results, out_bytes, shapes,
                      n_shapes * sizeof(const gobot_collision_shape_t*))) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }

    /* Pre-validate all shapes, transforms, and queries before touching outputs. */
    for (std::size_t i = 0; i < n_shapes; ++i) {
        if (shapes[i] == nullptr) {
            return GOBOT_STATUS_INVALID_ARGUMENT;
        }
        const gobot_status_t st = ValidateTransformSo3(&transforms[i]);
        if (st != GOBOT_STATUS_OK) {
            return st;
        }
    }
    for (std::size_t q = 0; q < n_queries; ++q) {
        const gobot_collision_batch_query_t& item = queries[q];
        if (item.struct_size != static_cast<std::uint32_t>(sizeof(gobot_collision_batch_query_t)) ||
            out_results[q].struct_size !=
                static_cast<std::uint32_t>(sizeof(gobot_collision_distance_result_t))) {
            return GOBOT_STATUS_ABI_MISMATCH;
        }
        if (item.index_a >= num_shapes || item.index_b >= num_shapes ||
            item.use_upper_bound > 1U || item.use_hint_ray > 1U || item.reserved0 != 0U) {
            return GOBOT_STATUS_INVALID_ARGUMENT;
        }
        if (item.use_upper_bound != 0U) {
            if (!std::isfinite(item.distance_upper_bound)) {
                return GOBOT_STATUS_NON_FINITE;
            }
            if (item.distance_upper_bound < 0.0) {
                return GOBOT_STATUS_INVALID_ARGUMENT;
            }
        }
        if (item.use_hint_ray != 0U && !Finite3(item.hint_ray_a)) {
            return GOBOT_STATUS_NON_FINITE;
        }
        if (shapes[item.index_a]->kind == GOBOT_COLLISION_SHAPE_HALFSPACE &&
            shapes[item.index_b]->kind == GOBOT_COLLISION_SHAPE_HALFSPACE) {
            return GOBOT_STATUS_UNSUPPORTED;
        }
    }

    try {
        SolveAllocScope alloc_scope;
        for (std::size_t q = 0; q < n_queries; ++q) {
            const gobot_collision_batch_query_t& item = queries[q];
            const std::size_t ia = static_cast<std::size_t>(item.index_a);
            const std::size_t ib = static_cast<std::size_t>(item.index_b);
            const gobot_status_t st = RunSingleDistanceValidated(
                solver,
                shapes[ia],
                transforms[ia],
                shapes[ib],
                transforms[ib],
                item.use_upper_bound != 0U,
                item.distance_upper_bound,
                item.use_hint_ray != 0U,
                item.use_hint_ray != 0U ? item.hint_ray_a : nullptr,
                &out_results[q]);
            if (st != GOBOT_STATUS_OK) {
                return st;
            }
        }
        return GOBOT_STATUS_OK;
    } catch (...) {
        return GOBOT_STATUS_INTERNAL_ERROR;
    }
}

gobot_status_t gobot_collision_prepare_witness_context(
    const gobot_collision_shape_t* shape,
    const gobot_transform_t* transform,
    const double outward_normal_base[3],
    const double witness_base[3],
    gobot_collision_witness_context_t* out_ctx) {
    if (!CheckThreadFpEnvFast()) {
        return GOBOT_STATUS_FP_ENV_ERROR;
    }
    if (shape == nullptr || transform == nullptr || outward_normal_base == nullptr ||
        witness_base == nullptr || out_ctx == nullptr) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    if (out_ctx->struct_size != static_cast<std::uint32_t>(sizeof(*out_ctx))) {
        return GOBOT_STATUS_ABI_MISMATCH;
    }
    if (RangesOverlap(out_ctx, sizeof(*out_ctx), transform, sizeof(*transform)) ||
        RangesOverlap(out_ctx, sizeof(*out_ctx), outward_normal_base, 3U * sizeof(double)) ||
        RangesOverlap(out_ctx, sizeof(*out_ctx), witness_base, 3U * sizeof(double))) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    const gobot_status_t tf_st = ValidateTransformSo3(transform);
    if (tf_st != GOBOT_STATUS_OK) {
        return tf_st;
    }
    if (!Finite3(outward_normal_base) || !Finite3(witness_base)) {
        return GOBOT_STATUS_NON_FINITE;
    }
    /* Strictly require a unit outward normal (rejects zero `[0, 0, 0]` normals
     * from `CONSERVATIVE_STOP` and unnormalized vectors). */
    const double n_norm = std::sqrt(
        outward_normal_base[0] * outward_normal_base[0] +
        outward_normal_base[1] * outward_normal_base[1] +
        outward_normal_base[2] * outward_normal_base[2]);
    if (!std::isfinite(n_norm) ||
        std::fabs(n_norm - 1.0) > gobot::control::collision_detail::kUnitNormalTol) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    if (shape->kind == GOBOT_COLLISION_SHAPE_HALFSPACE) {
        return GOBOT_STATUS_UNSUPPORTED;
    }

    SolveAllocScope alloc_scope;
    if (shape->kind == GOBOT_COLLISION_SHAPE_SPHERE) {
        std::memset(out_ctx, 0, sizeof(*out_ctx));
        out_ctx->struct_size = static_cast<std::uint32_t>(sizeof(*out_ctx));
        out_ctx->shape_kind = GOBOT_COLLISION_SHAPE_SPHERE;
        out_ctx->is_isotropic_sphere = 1U;
        out_ctx->valid = 1U;
        out_ctx->shape_id = shape->id;
        return GOBOT_STATUS_OK;
    }

    double n_loc[3];
    double w_loc[3];
    InverseRotateVec(*transform, outward_normal_base, n_loc);
    InverseTransformPoint(*transform, witness_base, w_loc);
    const double swept = shape->swept_sphere_radius;
    const double core_w[3] = {
        w_loc[0] - swept * n_loc[0],
        w_loc[1] - swept * n_loc[1],
        w_loc[2] - swept * n_loc[2],
    };
    double h_n = 0.0;
    if (!SupportCoreLocal(*shape, n_loc, h_n)) {
        return GOBOT_STATUS_NUMERICAL_ERROR;
    }
    const double w_n = n_loc[0] * core_w[0] + n_loc[1] * core_w[1] + n_loc[2] * core_w[2];
    const double slack_raw = h_n - w_n;
    if (!std::isfinite(h_n) || !std::isfinite(slack_raw)) {
        return GOBOT_STATUS_NUMERICAL_ERROR;
    }
    const double slack = std::max(0.0, slack_raw);

    std::memset(out_ctx, 0, sizeof(*out_ctx));
    out_ctx->struct_size = static_cast<std::uint32_t>(sizeof(*out_ctx));
    out_ctx->shape_kind = shape->kind;
    out_ctx->is_isotropic_sphere = 0U;
    out_ctx->valid = 1U;
    out_ctx->shape_id = shape->id;
    out_ctx->n_loc[0] = n_loc[0];
    out_ctx->n_loc[1] = n_loc[1];
    out_ctx->n_loc[2] = n_loc[2];
    out_ctx->core_witness_loc[0] = core_w[0];
    out_ctx->core_witness_loc[1] = core_w[1];
    out_ctx->core_witness_loc[2] = core_w[2];
    out_ctx->h_n = h_n;
    out_ctx->witness_support_slack_m = slack;
    return GOBOT_STATUS_OK;
}

gobot_status_t gobot_collision_witness_overhang_slopes(
    const gobot_collision_shape_t* shape,
    const gobot_collision_witness_context_t* ctx,
    const gobot_transform_t* transform,
    const double tangent_dir_base[3],
    double cap_angle_rad,
    double* out_slope_pos,
    double* out_slope_neg) {
    if (!CheckThreadFpEnvFast()) {
        return GOBOT_STATUS_FP_ENV_ERROR;
    }
    if (tangent_dir_base == nullptr || out_slope_pos == nullptr || out_slope_neg == nullptr) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    if (out_slope_pos == out_slope_neg ||
        RangesOverlap(out_slope_pos, sizeof(double), ctx, sizeof(*ctx)) ||
        RangesOverlap(out_slope_neg, sizeof(double), ctx, sizeof(*ctx)) ||
        RangesOverlap(out_slope_pos, sizeof(double), transform, sizeof(*transform)) ||
        RangesOverlap(out_slope_neg, sizeof(double), transform, sizeof(*transform)) ||
        RangesOverlap(out_slope_pos, sizeof(double), tangent_dir_base, 3U * sizeof(double)) ||
        RangesOverlap(out_slope_neg, sizeof(double), tangent_dir_base, 3U * sizeof(double))) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    const gobot_status_t ctx_st = ValidateWitnessContext(shape, ctx);
    if (ctx_st != GOBOT_STATUS_OK) {
        return ctx_st;
    }
    const gobot_status_t tf_st = ValidateTransformSo3(transform);
    if (tf_st != GOBOT_STATUS_OK) {
        return tf_st;
    }
    if (!Finite3(tangent_dir_base) || !std::isfinite(cap_angle_rad)) {
        return GOBOT_STATUS_NON_FINITE;
    }
    if (cap_angle_rad <= 0.0) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }

    SolveAllocScope alloc_scope;
    double s_pos = 0.0;
    double s_neg = 0.0;
    const bool ok =
        IsWitnessSlopesInputSafeForFastPath(*shape, *ctx, tangent_dir_base, cap_angle_rad)
            ? ComputeWitnessSlopesImpl<false>(
                  *shape, *ctx, *transform, tangent_dir_base, cap_angle_rad, s_pos, s_neg)
            : ComputeWitnessSlopesImpl<true>(
                  *shape, *ctx, *transform, tangent_dir_base, cap_angle_rad, s_pos, s_neg);
    if (!ok) {
        return GOBOT_STATUS_NUMERICAL_ERROR;
    }
    *out_slope_pos = s_pos;
    *out_slope_neg = s_neg;
    return GOBOT_STATUS_OK;
}

gobot_status_t gobot_collision_witness_slopes_batch(
    const gobot_collision_shape_t* shape,
    const gobot_collision_witness_context_t* ctx,
    const gobot_transform_t* transform,
    const double* tangent_dirs_base_xyz,
    const double* cap_angles_rad,
    uint64_t count,
    double* out_slopes_pos,
    double* out_slopes_neg) {
    if (!CheckThreadFpEnvFast()) {
        return GOBOT_STATUS_FP_ENV_ERROR;
    }
    const gobot_status_t ctx_st = ValidateWitnessContext(shape, ctx);
    if (ctx_st != GOBOT_STATUS_OK) {
        return ctx_st;
    }
    const gobot_status_t tf_st = ValidateTransformSo3(transform);
    if (tf_st != GOBOT_STATUS_OK) {
        return tf_st;
    }
    if (count == 0ULL) {
        return GOBOT_STATUS_OK;
    }
    if (tangent_dirs_base_xyz == nullptr || cap_angles_rad == nullptr ||
        out_slopes_pos == nullptr || out_slopes_neg == nullptr) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    const std::size_t n = static_cast<std::size_t>(count);
    if (n > std::numeric_limits<std::size_t>::max() / (3U * sizeof(double))) {
        return GOBOT_STATUS_CAPACITY_EXCEEDED;
    }
    const std::size_t out_bytes = n * sizeof(double);
    if (RangesOverlap(out_slopes_pos, out_bytes, out_slopes_neg, out_bytes) ||
        RangesOverlap(out_slopes_pos, out_bytes, ctx, sizeof(*ctx)) ||
        RangesOverlap(out_slopes_neg, out_bytes, ctx, sizeof(*ctx)) ||
        RangesOverlap(out_slopes_pos, out_bytes, transform, sizeof(*transform)) ||
        RangesOverlap(out_slopes_neg, out_bytes, transform, sizeof(*transform)) ||
        RangesOverlap(out_slopes_pos, out_bytes, tangent_dirs_base_xyz, n * 3U * sizeof(double)) ||
        RangesOverlap(out_slopes_neg, out_bytes, tangent_dirs_base_xyz, n * 3U * sizeof(double)) ||
        RangesOverlap(out_slopes_pos, out_bytes, cap_angles_rad, out_bytes) ||
        RangesOverlap(out_slopes_neg, out_bytes, cap_angles_rad, out_bytes)) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }

    bool all_safe_fast_path =
        (shape->convex_max_abs_coord <= kSafeConvexDotCoordLimit) &&
        (std::fabs(ctx->n_loc[0]) <= 1e70) && (std::fabs(ctx->n_loc[1]) <= 1e70) &&
        (std::fabs(ctx->n_loc[2]) <= 1e70);
    for (std::size_t i = 0; i < n; ++i) {
        const double* dir = tangent_dirs_base_xyz + 3U * i;
        if (!Finite3(dir) || !std::isfinite(cap_angles_rad[i])) {
            return GOBOT_STATUS_NON_FINITE;
        }
        if (cap_angles_rad[i] <= 0.0) {
            return GOBOT_STATUS_INVALID_ARGUMENT;
        }
        if (std::fabs(dir[0]) > 1e70 || std::fabs(dir[1]) > 1e70 ||
            std::fabs(dir[2]) > 1e70 || cap_angles_rad[i] > 1e70) {
            all_safe_fast_path = false;
        }
    }

    SolveAllocScope alloc_scope;
    if (ctx->is_isotropic_sphere != 0U) {
        std::memset(out_slopes_pos, 0, out_bytes);
        std::memset(out_slopes_neg, 0, out_bytes);
        return GOBOT_STATUS_OK;
    }
    if (!all_safe_fast_path) [[unlikely]] {
        return RunWitnessSlopesBatchExtreme(
            *shape, *ctx, *transform, tangent_dirs_base_xyz, cap_angles_rad, n,
            out_slopes_pos, out_slopes_neg);
    }

    constexpr std::size_t kStackBatch = 64U;
    if (n <= kStackBatch) {
        double tmp_pos[kStackBatch];
        double tmp_neg[kStackBatch];
        for (std::size_t i = 0; i < n; ++i) {
            if (!ComputeWitnessSlopesImpl<false>(
                    *shape, *ctx, *transform,
                    tangent_dirs_base_xyz + 3U * i, cap_angles_rad[i], tmp_pos[i], tmp_neg[i])) {
                return GOBOT_STATUS_NUMERICAL_ERROR;
            }
        }
        std::memcpy(out_slopes_pos, tmp_pos, out_bytes);
        std::memcpy(out_slopes_neg, tmp_neg, out_bytes);
    } else {
        for (std::size_t i = 0; i < n; ++i) {
            double s_pos = 0.0;
            double s_neg = 0.0;
            if (!ComputeWitnessSlopesImpl<false>(
                    *shape, *ctx, *transform,
                    tangent_dirs_base_xyz + 3U * i, cap_angles_rad[i], s_pos, s_neg)) {
                return GOBOT_STATUS_NUMERICAL_ERROR;
            }
        }
        for (std::size_t i = 0; i < n; ++i) {
            double s_pos = 0.0;
            double s_neg = 0.0;
            (void)ComputeWitnessSlopesImpl<false>(
                *shape, *ctx, *transform,
                tangent_dirs_base_xyz + 3U * i, cap_angles_rad[i], s_pos, s_neg);
            out_slopes_pos[i] = s_pos;
            out_slopes_neg[i] = s_neg;
        }
    }
    return GOBOT_STATUS_OK;
}

}  // extern "C"
