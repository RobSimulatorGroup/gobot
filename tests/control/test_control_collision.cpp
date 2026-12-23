/*
 * Comprehensive C++20 verification suite for Gobot M1.4 real-time Coal
 * collision backend, authoritative single/batch geometric helpers, SO(3)
 * rotation validation, three-way outcome & conservative-stop fail-closed
 * semantics, scripted state-machine fault injection, executing-thread FP
 * guards, and hot-loop zero-allocation proof (including first-penetration EPA).
 *
 * Copyright (c) 2021-2026, RobSimulatorGroup.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <array>
#include <atomic>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

#include "gobot/control/collision_internal.hpp"
#include "gobot/control/sdk.hpp"

namespace {

#define CHECK(cond, msg)                                                            \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, (msg));  \
            return 1;                                                               \
        }                                                                           \
    } while (false)

using namespace gobot::control;
using namespace gobot::control::collision_detail;

Transform3 MakeTransform(std::array<double, 3> pos, double rx, double ry, double rz) {
    const double sx = std::sin(rx), cx = std::cos(rx);
    const double sy = std::sin(ry), cy = std::cos(ry);
    const double sz = std::sin(rz), cz = std::cos(rz);
    Transform3 tf = MakeIdentityTransform();
    tf.position[0] = pos[0];
    tf.position[1] = pos[1];
    tf.position[2] = pos[2];
    tf.rot_row_major[0] = cz * cy;
    tf.rot_row_major[1] = cz * sy * sx - sz * cx;
    tf.rot_row_major[2] = cz * sy * cx + sz * sx;
    tf.rot_row_major[3] = sz * cy;
    tf.rot_row_major[4] = sz * sy * sx + cz * cx;
    tf.rot_row_major[5] = sz * sy * cx - cz * sx;
    tf.rot_row_major[6] = -sy;
    tf.rot_row_major[7] = cy * sx;
    tf.rot_row_major[8] = cy * cx;
    return tf;
}

std::vector<double> MakeFibonacciSphereVertices(std::size_t count, double radius) {
    std::vector<double> xyz;
    xyz.reserve(count * 3U);
    constexpr double kPi = 3.14159265358979323846;
    const double golden = kPi * (3.0 - std::sqrt(5.0));
    for (std::size_t i = 0; i < count; ++i) {
        const double y = 1.0 - (2.0 * static_cast<double>(i) + 1.0) / static_cast<double>(count);
        const double r = std::sqrt(std::max(0.0, 1.0 - y * y));
        const double theta = golden * static_cast<double>(i);
        xyz.push_back(radius * std::cos(theta) * r);
        xyz.push_back(radius * y);
        xyz.push_back(radius * std::sin(theta) * r);
    }
    return xyz;
}

int TestShapeCreationAndValidation() {
    CollisionShape s;
    CHECK(CollisionShape::CreateSphere(0.0, s) == GOBOT_STATUS_OK, "zero-radius sphere probe");
    CollisionShapeKind kind = GOBOT_COLLISION_SHAPE_BOX;
    CHECK(s.Kind(kind) == GOBOT_STATUS_OK && kind == GOBOT_COLLISION_SHAPE_SPHERE, "sphere kind");
    CHECK(CollisionShapeKindString(kind) == "SPHERE", "sphere kind string");
    CHECK(CollisionQueryStatusString(GOBOT_COLLISION_QUERY_CERTIFIED) == "CERTIFIED", "CERTIFIED");
    CHECK(CollisionQueryStatusString(GOBOT_COLLISION_QUERY_BEYOND_BOUND) == "BEYOND_BOUND",
          "BEYOND_BOUND");
    CHECK(CollisionQueryStatusString(GOBOT_COLLISION_QUERY_CONSERVATIVE_STOP) ==
              "CONSERVATIVE_STOP",
          "CONSERVATIVE_STOP");
    CHECK(CollisionStopReasonString(GOBOT_COLLISION_STOP_SOLVER_UNCONVERGED) ==
              "SOLVER_UNCONVERGED",
          "SOLVER_UNCONVERGED");
    CHECK(CollisionStopReasonString(GOBOT_COLLISION_STOP_DEGENERATE_NORMAL) ==
              "DEGENERATE_NORMAL",
          "DEGENERATE_NORMAL");

    CollisionShape bad;
    CHECK(CollisionShape::CreateSphere(-0.1, bad) == GOBOT_STATUS_INVALID_ARGUMENT,
          "negative sphere rejected");
    CHECK(CollisionShape::CreateSphere(std::numeric_limits<double>::quiet_NaN(), bad) ==
              GOBOT_STATUS_NON_FINITE,
          "NaN sphere rejected");
    CHECK(CollisionShape::CreateCapsule(0.0, 0.0, s) == GOBOT_STATUS_OK, "degenerate capsule ok");
    CHECK(CollisionShape::CreateCapsule(-1.0, 0.1, bad) == GOBOT_STATUS_INVALID_ARGUMENT,
          "negative capsule rejected");
    CHECK(CollisionShape::CreateBox(0.0, 0.1, 0.1, bad) == GOBOT_STATUS_INVALID_ARGUMENT,
          "zero box rejected");
    CHECK(CollisionShape::CreateCylinder(0.1, 0.0, bad) == GOBOT_STATUS_INVALID_ARGUMENT,
          "zero cylinder rejected");
    CHECK(CollisionShape::CreateEllipsoid(0.1, -0.1, 0.1, bad) == GOBOT_STATUS_INVALID_ARGUMENT,
          "negative ellipsoid rejected");
    CHECK(CollisionShape::CreateHalfspace({0.0, 0.0, 0.0}, 0.0, bad) ==
              GOBOT_STATUS_INVALID_ARGUMENT,
          "zero halfspace normal rejected");
    CHECK(CollisionShape::CreateHalfspace({0.0, 0.0, std::numeric_limits<double>::infinity()}, 0.0,
                                          bad) == GOBOT_STATUS_NON_FINITE,
          "inf halfspace normal rejected");
    const std::array<double, 2> bad_dim = {1.0, 2.0};
    CHECK(CollisionShape::CreateConvex(bad_dim, 0.0, bad) == GOBOT_STATUS_DIMENSION_MISMATCH,
          "non-multiple-of-3 convex rejected");
    const std::array<double, 3> nan_v = {0.0, std::numeric_limits<double>::quiet_NaN(), 0.0};
    CHECK(CollisionShape::CreateConvex(nan_v, 0.0, bad) == GOBOT_STATUS_NON_FINITE,
          "NaN convex vertex rejected");

    const auto cloud128 = MakeFibonacciSphereVertices(128U, 0.08);
    CHECK(CollisionShape::CreateConvex(cloud128, 0.005, s) == GOBOT_STATUS_OK,
          "128-vertex convex creation");
    std::uint64_t nverts = 0ULL;
    CHECK(s.ConvexVertexCount(nverts) == GOBOT_STATUS_OK && nverts == 128ULL, "128 vertices");
    CollisionLocalBounds lb{};
    CHECK(s.LocalBounds(lb) == GOBOT_STATUS_OK && lb.is_bounded == 1U, "convex local bounds");
    CHECK(lb.sphere_radius > 0.08, "convex bounding sphere includes radius");

    CollisionShape hs;
    CHECK(CollisionShape::CreateHalfspace({0.0, 0.0, 2.0}, 1.0, hs) == GOBOT_STATUS_OK,
          "non-unit halfspace normalized");
    CHECK(hs.LocalBounds(lb) == GOBOT_STATUS_OK && lb.is_bounded == 0U, "halfspace unbounded");
    CollisionHalfspaceWorld hsw{};
    CHECK(hs.TransformHalfspace(MakeIdentityTransform(), hsw) == GOBOT_STATUS_OK &&
              hsw.valid == 1U && std::abs(hsw.unit_normal[2] - 1.0) < 1e-12 &&
              std::abs(hsw.offset - 0.5) < 1e-12,
          "halfspace normalization check");
    return 0;
}

int TestSo3ValidationContract() {
    CollisionShape sph;
    CollisionShape box;
    CollisionSolver solver;
    CHECK(CollisionShape::CreateSphere(0.05, sph) == GOBOT_STATUS_OK, "sph");
    CHECK(CollisionShape::CreateBox(0.1, 0.1, 0.1, box) == GOBOT_STATUS_OK, "box");
    CHECK(CollisionSolver::Create(solver) == GOBOT_STATUS_OK, "solver");

    const Transform3 good = MakeTransform({0.4, 0.0, 0.0}, 0.3, -0.5, 0.7);
    const Transform3 id = MakeIdentityTransform();

    struct BadCase {
        const char* name;
        Transform3 tf;
        gobot_status_t expected;
    };

    Transform3 tf_nan = id;
    tf_nan.rot_row_major[0] = std::numeric_limits<double>::quiet_NaN();

    Transform3 tf_inf_pos = id;
    tf_inf_pos.position[1] = std::numeric_limits<double>::infinity();

    Transform3 tf_reflect = id;
    tf_reflect.rot_row_major[0] = -1.0;  // det = -1, orthogonal!

    Transform3 tf_scale = id;
    tf_scale.rot_row_major[0] = 1.001;
    tf_scale.rot_row_major[4] = 1.001;
    tf_scale.rot_row_major[8] = 1.001;

    Transform3 tf_shear = id;
    tf_shear.rot_row_major[1] = 1e-3;

    Transform3 tf_zero = id;
    for (double& v : tf_zero.rot_row_major) {
        v = 0.0;
    }

    const BadCase cases[] = {
        {"NaN rot", tf_nan, GOBOT_STATUS_NON_FINITE},
        {"Inf pos", tf_inf_pos, GOBOT_STATUS_NON_FINITE},
        {"reflection det=-1", tf_reflect, GOBOT_STATUS_INVALID_ARGUMENT},
        {"scaling 1.001*I", tf_scale, GOBOT_STATUS_INVALID_ARGUMENT},
        {"shear 1e-3", tf_shear, GOBOT_STATUS_INVALID_ARGUMENT},
        {"zero matrix", tf_zero, GOBOT_STATUS_INVALID_ARGUMENT},
    };

    for (const BadCase& tc : cases) {
        CollisionDistanceResult res = GOBOT_COLLISION_DISTANCE_RESULT_INIT;
        res.distance_m = 123.456;
        CHECK(solver.Distance(sph, tc.tf, box, good, res) == tc.expected, tc.name);
        CHECK(res.distance_m == 123.456, "failed distance must leave out_result untouched");

        Aabb3 aabb = GOBOT_AABB_INIT;
        aabb.min_xyz[0] = 77.0;
        CHECK(box.TransformAabb(tc.tf, aabb) == tc.expected, "TransformAabb rejects bad SO(3)");
        CHECK(aabb.min_xyz[0] == 77.0, "failed TransformAabb leaves output untouched");

        CollisionBroadPhaseResult bp = GOBOT_COLLISION_BROAD_PHASE_RESULT_INIT;
        bp.lower_bound_m = 55.0;
        CHECK(CollisionBroadPhaseLowerBound(sph, tc.tf, box, good, bp) == tc.expected,
              "BroadPhase rejects bad SO(3)");
        CHECK(bp.lower_bound_m == 55.0, "failed BroadPhase leaves output untouched");

        CollisionWitnessContext ctx = GOBOT_COLLISION_WITNESS_CONTEXT_INIT;
        ctx.h_n = 88.0;
        CHECK(box.PrepareWitnessContext(tc.tf, {0.0, 0.0, -1.0}, {0.0, 0.0, 0.0}, ctx) ==
                  tc.expected,
              "PrepareWitnessContext rejects bad SO(3)");
        CHECK(ctx.h_n == 88.0, "failed PrepareWitnessContext leaves output untouched");
    }
    return 0;
}

int TestAll7By7ShapesSymmetryFiniteDiffAndCollinear() {
    CollisionSolver solver;
    CHECK(CollisionSolver::Create(solver) == GOBOT_STATUS_OK, "create solver");

    std::vector<CollisionShape> shapes(7);
    std::vector<Transform3> tfs(7);
    CHECK(CollisionShape::CreateSphere(0.06, shapes[0]) == GOBOT_STATUS_OK, "s0");
    tfs[0] = MakeTransform({0.10, -0.15, 0.45}, 0.1, 0.2, 0.3);
    CHECK(CollisionShape::CreateCapsule(0.04, 0.14, shapes[1]) == GOBOT_STATUS_OK, "s1");
    tfs[1] = MakeTransform({0.12, -0.18, 0.48}, 0.4, -0.3, 0.5);
    CHECK(CollisionShape::CreateBox(0.09, 0.06, 0.11, shapes[2]) == GOBOT_STATUS_OK, "s2");
    tfs[2] = MakeTransform({0.08, -0.22, 0.42}, 0.35, -0.42, 0.55);
    CHECK(CollisionShape::CreateCylinder(0.055, 0.12, shapes[3]) == GOBOT_STATUS_OK, "s3");
    tfs[3] = MakeTransform({0.11, -0.16, 0.46}, -0.35, 0.45, -0.25);
    CHECK(CollisionShape::CreateEllipsoid(0.08, 0.05, 0.10, shapes[4]) == GOBOT_STATUS_OK, "s4");
    tfs[4] = MakeTransform({0.09, -0.19, 0.44}, 0.25, -0.5, 0.15);
    CHECK(CollisionShape::CreateHalfspace({0.0, 0.0, 1.0}, 0.0, shapes[5]) == GOBOT_STATUS_OK,
          "s5");
    tfs[5] = MakeTransform({0.0, 0.0, 0.0}, 0.05, -0.04, 0.0);
    const auto cloud = MakeFibonacciSphereVertices(48U, 0.07);
    CHECK(CollisionShape::CreateConvex(cloud, 0.005, shapes[6]) == GOBOT_STATUS_OK, "s6");
    tfs[6] = MakeTransform({0.13, -0.14, 0.47}, -0.2, 0.3, 0.4);

    for (std::size_t i = 0; i < 7U; ++i) {
        for (std::size_t j = 0; j < 7U; ++j) {
            Transform3 tf_b = tfs[j];
            if (j != 5U) {
                tf_b.position[0] += 0.42;
                tf_b.position[1] += 0.17;
                tf_b.position[2] += 0.09;
            }
            CollisionDistanceResult d_ab = GOBOT_COLLISION_DISTANCE_RESULT_INIT;
            const Status st_ab = solver.Distance(shapes[i], tfs[i], shapes[j], tf_b, d_ab);
            if (i == 5U && j == 5U) {
                CHECK(st_ab == GOBOT_STATUS_UNSUPPORTED, "Halfspace-Halfspace must be UNSUPPORTED");
                continue;
            }
            CHECK(st_ab == GOBOT_STATUS_OK, "valid pair status OK");
            CHECK(d_ab.query_status == GOBOT_COLLISION_QUERY_CERTIFIED, "separated pair CERTIFIED");
            CHECK(d_ab.normal_valid == 1U && d_ab.penetrating == 0U && d_ab.distance_m > 0.05,
                  "positive separated distance");
            const double nlen = std::sqrt(d_ab.normal_a_to_b[0] * d_ab.normal_a_to_b[0] +
                                          d_ab.normal_a_to_b[1] * d_ab.normal_a_to_b[1] +
                                          d_ab.normal_a_to_b[2] * d_ab.normal_a_to_b[2]);
            CHECK(std::abs(nlen - 1.0) < 1e-9, "unit normal length");

            CollisionDistanceResult d_ba = GOBOT_COLLISION_DISTANCE_RESULT_INIT;
            CHECK(solver.Distance(shapes[j], tf_b, shapes[i], tfs[i], d_ba) == GOBOT_STATUS_OK,
                  "swapped pair OK");
            CHECK(d_ba.query_status == GOBOT_COLLISION_QUERY_CERTIFIED, "swapped CERTIFIED");
            CHECK(std::abs(d_ab.distance_m - d_ba.distance_m) < 1e-5, "distance symmetry");
            const double ndot = d_ab.normal_a_to_b[0] * d_ba.normal_a_to_b[0] +
                                d_ab.normal_a_to_b[1] * d_ba.normal_a_to_b[1] +
                                d_ab.normal_a_to_b[2] * d_ba.normal_a_to_b[2];
            CHECK(ndot < -0.999, "anti-parallel normal symmetry");

            /* Central finite-difference normal verification on pos_b. */
            const double h = 1e-5;
            double grad[3] = {0.0, 0.0, 0.0};
            for (int axis = 0; axis < 3; ++axis) {
                Transform3 tf_p = tf_b;
                Transform3 tf_m = tf_b;
                tf_p.position[axis] += h;
                tf_m.position[axis] -= h;
                CollisionDistanceResult dp{}, dm{};
                CHECK(solver.Distance(shapes[i], tfs[i], shapes[j], tf_p, dp) == GOBOT_STATUS_OK,
                      "fd +");
                CHECK(solver.Distance(shapes[i], tfs[i], shapes[j], tf_m, dm) == GOBOT_STATUS_OK,
                      "fd -");
                grad[axis] = (dp.distance_m - dm.distance_m) / (2.0 * h);
            }
            const double align = grad[0] * d_ab.normal_a_to_b[0] +
                                 grad[1] * d_ab.normal_a_to_b[1] +
                                 grad[2] * d_ab.normal_a_to_b[2];
            CHECK(align > 0.999, "normal matches finite-difference gradient A -> B");
        }
    }

    /* Penetrating EPA pair (`Box` vs `Cylinder`, -0.03 m depth). */
    CollisionShape box_p, cyl_p;
    CHECK(CollisionShape::CreateBox(0.05, 0.05, 0.05, box_p) == GOBOT_STATUS_OK, "box_p");
    CHECK(CollisionShape::CreateCylinder(0.05, 0.05, cyl_p) == GOBOT_STATUS_OK, "cyl_p");
    Transform3 tf_bp = MakeIdentityTransform();
    Transform3 tf_cp = MakeIdentityTransform();
    tf_cp.position[0] = 0.07;  // overlap 0.05 + 0.05 - 0.07 = 0.03 m
    CollisionDistanceResult pen{};
    CHECK(solver.Distance(box_p, tf_bp, cyl_p, tf_cp, pen) == GOBOT_STATUS_OK, "pen OK");
    CHECK(pen.query_status == GOBOT_COLLISION_QUERY_CERTIFIED && pen.penetrating == 1U &&
              pen.normal_valid == 1U,
          "pen CERTIFIED");
    CHECK(std::abs(pen.distance_m + 0.03) < 1e-4, "penetration depth ~ -0.03 m");

    /* Exact collinear-simplex degeneracy reproducer (Capsule vs Cylinder, ~157.833 mm). */
    CollisionShape cap_c, cyl_c;
    CHECK(CollisionShape::CreateCapsule(0.03, 0.35, cap_c) == GOBOT_STATUS_OK, "cap_c");
    CHECK(CollisionShape::CreateCylinder(0.028, 0.05, cyl_c) == GOBOT_STATUS_OK, "cyl_c");
    Transform3 tfa_c = MakeIdentityTransform();
    tfa_c.position[0] = 0.3;
    tfa_c.position[1] = 0.0;
    tfa_c.position[2] = 0.37999999999999995;
    tfa_c.rot_row_major[0] = 1.0;
    tfa_c.rot_row_major[1] = 0.0;
    tfa_c.rot_row_major[2] = 0.0;
    tfa_c.rot_row_major[3] = 0.0;
    tfa_c.rot_row_major[4] = 2.220446049250313e-16;
    tfa_c.rot_row_major[5] = -1.0;
    tfa_c.rot_row_major[6] = 0.0;
    tfa_c.rot_row_major[7] = 1.0;
    tfa_c.rot_row_major[8] = 2.220446049250313e-16;

    Transform3 tfb_c = MakeIdentityTransform();
    tfb_c.position[0] = 0.13835336888480798;
    tfb_c.position[1] = 0.32712991810177683;
    tfb_c.position[2] = 0.5604302522034967;
    const double rb_c[9] = {
        0.699931298882971, 0.17763673550142559, -0.6917668444240399,
        -0.4101056101141519, 0.892943233412283, -0.18564959050888447,
        0.5847303356222393, 0.4136394228112376, 0.6978487389825175,
    };
    std::memcpy(tfb_c.rot_row_major, rb_c, sizeof(rb_c));

    CollisionDistanceResult dc_ab{}, dc_ba{};
    CHECK(solver.Distance(cap_c, tfa_c, cyl_c, tfb_c, dc_ab) == GOBOT_STATUS_OK, "collinear ab");
    CHECK(solver.Distance(cyl_c, tfb_c, cap_c, tfa_c, dc_ba) == GOBOT_STATUS_OK, "collinear ba");
    CHECK(dc_ab.query_status == GOBOT_COLLISION_QUERY_CERTIFIED && dc_ab.penetrating == 0U,
          "collinear ab recovers separation");
    CHECK(std::abs(dc_ab.distance_m - 0.1578332664) < 1e-5, "collinear ab ~157.833 mm");
    CHECK(std::abs(dc_ab.distance_m - dc_ba.distance_m) < 1e-5, "collinear symmetry");

    return 0;
}

int TestScriptedStateMachineAndConservativeStopContract() {
    const double pos_a[3] = {0.1, 0.2, 0.3};
    const double pos_b[3] = {0.4, 0.5, 0.6};
    const double nan = std::numeric_limits<double>::quiet_NaN();

    auto run_script = [&](const std::vector<RawQueryResult>& steps,
                          CollisionDistanceResult& out,
                          ResolvedDistance& resolved_out) {
        std::size_t cursor = 0U;
        resolved_out = ResolveDistanceStateMachine([&](const QueryParams& params) {
            RawQueryResult r{};
            r.epa_requested = params.compute_penetration;
            if (cursor >= steps.size()) {
                r.status = GOBOT_STATUS_INTERNAL_ERROR;
                return r;
            }
            r = steps[cursor++];
            r.epa_requested = params.compute_penetration;
            return r;
        });
        return FinalizeDistanceResult(resolved_out, pos_a, pos_b, false, nullptr, &out);
    };

    /* 1. Swapped GJK::Failed after primary GJK::Collision must NOT enter EPA and must
     *    emit CONSERVATIVE_STOP with normal_valid == 0 and normal == [0, 0, 0] (NEVER [0,0,1]!). */
    {
        RawQueryResult s0{};
        s0.status = GOBOT_STATUS_OK;
        s0.gjk_status = RawGjkStatus::Collision;
        s0.p1[0] = nan;
        RawQueryResult s1{};
        s1.status = GOBOT_STATUS_OK;
        s1.gjk_status = RawGjkStatus::Failed;
        s1.dist = 0.05;
        s1.normal[0] = 1.0;

        CollisionDistanceResult out{};
        ResolvedDistance resolved{};
        CHECK(run_script({s0, s1}, out, resolved) == GOBOT_STATUS_OK, "script 1 OK");
        CHECK(!resolved.epa_invoked && resolved.query_count == 2, "must not invoke EPA");
        CHECK(out.query_status == GOBOT_COLLISION_QUERY_CONSERVATIVE_STOP, "CONSERVATIVE_STOP");
        CHECK(out.stop_reason == GOBOT_COLLISION_STOP_SOLVER_UNCONVERGED, "SOLVER_UNCONVERGED");
        CHECK(out.penetrating == 1U && out.normal_valid == 0U && out.distance_m == 0.0,
              "fail-closed stop fields");
        CHECK(out.normal_a_to_b[0] == 0.0 && out.normal_a_to_b[1] == 0.0 &&
                  out.normal_a_to_b[2] == 0.0,
              "CONSERVATIVE_STOP normal MUST be zeroed [0,0,0], NEVER [0,0,1]");
    }

    /* 2. Every non-converged EPA status fails closed to CONSERVATIVE_STOP with zeroed normal. */
    const RawEpaStatus bad_epa_statuses[] = {
        RawEpaStatus::DidNotRun,
        RawEpaStatus::Failed,
        RawEpaStatus::OutOfFaces,
        RawEpaStatus::OutOfVertices,
        RawEpaStatus::Degenerated,
        RawEpaStatus::NonConvex,
        RawEpaStatus::InvalidHull,
        RawEpaStatus::FallBack,
    };
    for (RawEpaStatus bad_epa : bad_epa_statuses) {
        RawQueryResult c0{};
        c0.status = GOBOT_STATUS_OK;
        c0.gjk_status = RawGjkStatus::Collision;
        RawQueryResult c1 = c0;
        RawQueryResult e_ab = c0;
        e_ab.epa_status = bad_epa;
        e_ab.dist = -0.02;
        e_ab.normal[0] = 1.0;
        RawQueryResult e_ba = e_ab;

        CollisionDistanceResult out{};
        ResolvedDistance resolved{};
        CHECK(run_script({c0, c1, e_ab, e_ba}, out, resolved) == GOBOT_STATUS_OK, "bad EPA OK");
        CHECK(resolved.epa_invoked && resolved.query_count == 4, "EPA retried both orders");
        CHECK(out.query_status == GOBOT_COLLISION_QUERY_CONSERVATIVE_STOP, "bad EPA stop");
        CHECK(out.stop_reason == GOBOT_COLLISION_STOP_SOLVER_UNCONVERGED, "bad EPA reason");
        CHECK(out.normal_valid == 0U && out.normal_a_to_b[0] == 0.0 &&
                  out.normal_a_to_b[1] == 0.0 && out.normal_a_to_b[2] == 0.0,
              "bad EPA zero normal");
    }

    /* 3. Converged query with degenerate zero normal at dist <= 0 emits DEGENERATE_NORMAL
     *    CONSERVATIVE_STOP with zeroed normal [0,0,0] (NEVER [0,0,1]). */
    {
        RawQueryResult deg{};
        deg.status = GOBOT_STATUS_OK;
        deg.gjk_status = RawGjkStatus::DidNotRun;
        deg.dist = -0.01;
        deg.normal[0] = 0.0;
        deg.normal[1] = 0.0;
        deg.normal[2] = 0.0;

        CollisionDistanceResult out{};
        ResolvedDistance resolved{};
        CHECK(run_script({deg}, out, resolved) == GOBOT_STATUS_OK, "deg normal OK");
        CHECK(out.query_status == GOBOT_COLLISION_QUERY_CONSERVATIVE_STOP, "deg normal stop");
        CHECK(out.stop_reason == GOBOT_COLLISION_STOP_DEGENERATE_NORMAL, "DEGENERATE_NORMAL");
        CHECK(out.penetrating == 1U && out.normal_valid == 0U && out.distance_m == 0.0,
              "deg normal stop fields");
        CHECK(out.normal_a_to_b[0] == 0.0 && out.normal_a_to_b[1] == 0.0 &&
                  out.normal_a_to_b[2] == 0.0,
              "deg normal must zero normal_a_to_b");

        /* Downstream attempt to build a witness context from a zeroed normal MUST be rejected. */
        CollisionShape box;
        CHECK(CollisionShape::CreateBox(0.1, 0.1, 0.1, box) == GOBOT_STATUS_OK, "box");
        CollisionWitnessContext ctx{};
        CHECK(box.PrepareWitnessContext(
                  MakeIdentityTransform(),
                  {out.normal_a_to_b[0], out.normal_a_to_b[1], out.normal_a_to_b[2]},
                  {0.0, 0.0, 0.0},
                  ctx) == GOBOT_STATUS_INVALID_ARGUMENT,
              "zeroed conservative-stop normal must be rejected by PrepareWitnessContext");
    }

    return 0;
}

int TestBatchGeometryHelpersAndWitnessOverhang() {
    CollisionSolver solver;
    CHECK(CollisionSolver::Create(solver) == GOBOT_STATUS_OK, "solver");

    CollisionShape sph, cap, box, cyl, ell, hs, cvx;
    CHECK(CollisionShape::CreateSphere(0.08, sph) == GOBOT_STATUS_OK, "sph");
    CHECK(CollisionShape::CreateCapsule(0.03, 0.14, cap) == GOBOT_STATUS_OK, "cap");
    CHECK(CollisionShape::CreateBox(0.20, 0.05, 0.02, box) == GOBOT_STATUS_OK, "box");
    CHECK(CollisionShape::CreateCylinder(0.04, 0.15, cyl) == GOBOT_STATUS_OK, "cyl");
    CHECK(CollisionShape::CreateEllipsoid(0.05, 0.09, 0.14, ell) == GOBOT_STATUS_OK, "ell");
    CHECK(CollisionShape::CreateHalfspace({0.0, 0.0, 1.0}, 0.0, hs) == GOBOT_STATUS_OK, "hs");
    const auto pts = MakeFibonacciSphereVertices(64U, 0.07);
    CHECK(CollisionShape::CreateConvex(pts, 0.01, cvx) == GOBOT_STATUS_OK, "cvx");

    const std::array<const gobot_collision_shape_t*, 7> raw_shapes = {
        sph.Raw(), cap.Raw(), box.Raw(), cyl.Raw(), ell.Raw(), hs.Raw(), cvx.Raw(),
    };
    const std::array<Transform3, 7> tfs = {
        MakeTransform({0.10, -0.20, 0.30}, 0.3, -0.7, 1.1),
        MakeTransform({0.65, 0.25, 0.40}, -1.2, 0.4, -0.8),
        MakeTransform({-0.30, 0.55, 0.45}, 0.9, 1.3, -2.1),
        MakeTransform({0.00, 0.00, 0.85}, 0.0, 0.0, 0.5),
        MakeTransform({0.45, -0.50, 0.60}, -0.4, 0.8, 0.2),
        MakeIdentityTransform(),
        MakeTransform({-0.55, -0.35, 0.50}, 0.5, -0.2, 0.9),
    };

    /* 1. Batch AABB matches single TransformAabb bit-for-bit & never false-culls. */
    std::array<Aabb3, 7> batch_aabbs{};
    CHECK(CollisionTransformAabbs(raw_shapes, tfs, batch_aabbs) == GOBOT_STATUS_OK,
          "TransformAabbs batch OK");
    CHECK(batch_aabbs[5].valid == 0U, "Halfspace AABB invalid");
    for (std::size_t i = 0; i < 7U; ++i) {
        Aabb3 single = GOBOT_AABB_INIT;
        CHECK(gobot_collision_transform_aabb(raw_shapes[i], &tfs[i], &single) == GOBOT_STATUS_OK,
              "single TransformAabb");
        CHECK(std::memcmp(&single, &batch_aabbs[i], sizeof(Aabb3)) == 0,
              "batch AABB matches single bit-for-bit");
    }

    /* 2. Batch broad-phase matches single BroadPhaseLowerBound bit-for-bit & never overestimates. */
    std::vector<CollisionPairIndex> pairs;
    std::vector<CollisionBatchQuery> queries;
    for (std::uint32_t i = 0; i < 7U; ++i) {
        for (std::uint32_t j = i + 1U; j < 7U; ++j) {
            pairs.push_back(CollisionPairIndex{i, j});
            CollisionBatchQuery q = GOBOT_COLLISION_BATCH_QUERY_INIT;
            q.index_a = i;
            q.index_b = j;
            q.use_upper_bound = (j == 6U) ? 1U : 0U;
            q.distance_upper_bound = 0.10;
            queries.push_back(q);
        }
    }
    pairs.push_back(CollisionPairIndex{5U, 5U});  // Halfspace-Halfspace in broad-phase

    std::vector<CollisionBroadPhaseResult> bp_batch(pairs.size());
    CHECK(CollisionBroadPhaseBatch(raw_shapes, tfs, pairs, bp_batch) == GOBOT_STATUS_OK,
          "BroadPhaseBatch OK");
    CHECK(bp_batch.back().is_valid_pair == 0U && std::isinf(bp_batch.back().lower_bound_m) &&
              bp_batch.back().lower_bound_m < 0.0,
          "Halfspace-Halfspace broad-phase returns invalid / -inf");

    /* 3. Batch distance matches single distance bit-for-bit + upper-bound BEYOND_BOUND check. */
    std::vector<CollisionDistanceResult> dist_batch(queries.size());
    CHECK(solver.DistanceBatch(raw_shapes, tfs, queries, dist_batch) == GOBOT_STATUS_OK,
          "DistanceBatch OK");
    bool saw_beyond_bound = false;
    const std::array<const CollisionShape*, 7> shape_objs = {
        &sph, &cap, &box, &cyl, &ell, &hs, &cvx,
    };
    for (std::size_t k = 0; k < queries.size(); ++k) {
        const auto& q = queries[k];
        CollisionQueryOptions opt = DefaultCollisionQueryOptions();
        opt.use_upper_bound = q.use_upper_bound;
        opt.distance_upper_bound = q.distance_upper_bound;
        CollisionDistanceResult single = GOBOT_COLLISION_DISTANCE_RESULT_INIT;
        CHECK(solver.Distance(*shape_objs[q.index_a], tfs[q.index_a], *shape_objs[q.index_b],
                              tfs[q.index_b], single, &opt) == GOBOT_STATUS_OK,
              "single distance matches batch");
        CHECK(std::memcmp(&single, &dist_batch[k], sizeof(CollisionDistanceResult)) == 0,
              "DistanceBatch matches single Distance bit-for-bit");
        CollisionBroadPhaseResult bp_single = GOBOT_COLLISION_BROAD_PHASE_RESULT_INIT;
        CHECK(gobot_collision_broad_phase_lower_bound(
                  raw_shapes[q.index_a], &tfs[q.index_a], raw_shapes[q.index_b], &tfs[q.index_b],
                  &bp_single) == GOBOT_STATUS_OK,
              "single broad-phase");
        CHECK(std::memcmp(&bp_single, &bp_batch[k], sizeof(CollisionBroadPhaseResult)) == 0,
              "BroadPhaseBatch matches single bit-for-bit");
        const auto& res = dist_batch[k];
        if (res.query_status == GOBOT_COLLISION_QUERY_BEYOND_BOUND) {
            saw_beyond_bound = true;
            CHECK(res.normal_valid == 0U && res.penetrating == 0U &&
                      res.lower_bound_m >= q.distance_upper_bound - 1e-6,
                  "BEYOND_BOUND certificate");
            CHECK(res.normal_a_to_b[0] == 0.0 && res.normal_a_to_b[1] == 0.0 &&
                      res.normal_a_to_b[2] == 0.0,
                  "BEYOND_BOUND zero normal");
        } else {
            CHECK(res.query_status == GOBOT_COLLISION_QUERY_CERTIFIED, "CERTIFIED in batch");
            CHECK(bp_batch[k].is_valid_pair == 1U &&
                      bp_batch[k].lower_bound_m <= res.distance_m + 1e-7,
                  "broad-phase lower bound <= true distance");
        }
    }
    CHECK(saw_beyond_bound, "at least one bounded batch query early-stopped BEYOND_BOUND");

    /* 4. Witness context + single & batch overhang slopes (tilted box + flat-face invariance). */
    const double tilt = -0.005;
    const Transform3 tf_box = MakeTransform(
        {0.0, 0.0, 0.020 + 0.02 * std::cos(tilt) + 0.20 * std::sin(std::abs(tilt))}, 0.0, tilt, 0.0);
    CollisionDistanceResult d_box{};
    CHECK(solver.Distance(box, tf_box, hs, MakeIdentityTransform(), d_box) == GOBOT_STATUS_OK &&
              d_box.query_status == GOBOT_COLLISION_QUERY_CERTIFIED,
          "tilted box vs halfspace");
    CHECK(std::abs(d_box.distance_m - 0.020) < 1e-4, "tilted box 20 mm clearance");

    CollisionWitnessContext ctx{};
    CHECK(box.PrepareWitnessContext(
              tf_box,
              {d_box.normal_a_to_b[0], d_box.normal_a_to_b[1], d_box.normal_a_to_b[2]},
              {d_box.point_a[0], d_box.point_a[1], d_box.point_a[2]},
              ctx) == GOBOT_STATUS_OK,
          "prepare witness context");
    CHECK(ctx.witness_support_slack_m < 1e-6, "tight witness support slack");

    /* Cross-shape context mismatch & tampered isotropic flag must be rejected! */
    double bad_sp = 0.0, bad_sn = 0.0;
    CHECK(cyl.WitnessOverhangSlopes(ctx, tf_box, {1.0, 0.0, 0.0}, 0.20, bad_sp, bad_sn) ==
              GOBOT_STATUS_INVALID_ARGUMENT,
          "mismatched shape_id context rejected");
    CollisionWitnessContext tampered_ctx = ctx;
    tampered_ctx.is_isotropic_sphere = 1U;
    CHECK(box.WitnessOverhangSlopes(tampered_ctx, tf_box, {1.0, 0.0, 0.0}, 0.20, bad_sp, bad_sn) ==
              GOBOT_STATUS_INVALID_ARGUMENT,
          "tampered is_isotropic_sphere on non-sphere rejected");

    double sp = 0.0, sn = 0.0;
    CHECK(box.WitnessOverhangSlopes(ctx, tf_box, {1.0, 0.0, 0.0}, 0.20, sp, sn) == GOBOT_STATUS_OK,
          "single overhang slopes");
    CHECK(std::abs(sp - 0.39) < 0.015 && sn < 1e-3, "400 mm box overhang ~0.39 m/rad");

    /* Batch witness slopes (15 DOFs) match single calls bit-for-bit. */
    std::array<double, 15 * 3> tangents{};
    std::array<double, 15> caps{};
    for (std::size_t j = 0; j < 15U; ++j) {
        tangents[3U * j + 0U] = std::cos(0.3 * static_cast<double>(j));
        tangents[3U * j + 1U] = std::sin(0.5 * static_cast<double>(j));
        tangents[3U * j + 2U] = (j % 3U == 0U) ? 0.0 : 0.25;
        caps[j] = 0.05 + 0.02 * static_cast<double>(j);
    }
    std::array<double, 15> batch_sp{};
    std::array<double, 15> batch_sn{};
    CHECK(box.WitnessSlopesBatch(ctx, tf_box, tangents, caps, batch_sp, batch_sn) ==
              GOBOT_STATUS_OK,
          "WitnessSlopesBatch 15 DOFs");
    for (std::size_t j = 0; j < 15U; ++j) {
        double s1 = 0.0, s2 = 0.0;
        CHECK(box.WitnessOverhangSlopes(
                  ctx, tf_box,
                  {tangents[3U * j + 0U], tangents[3U * j + 1U], tangents[3U * j + 2U]},
                  caps[j], s1, s2) == GOBOT_STATUS_OK,
              "single slope for batch check");
        CHECK(batch_sp[j] == s1 && batch_sn[j] == s2, "batch slopes match single bit-for-bit");
    }

    /* Overflow on later batch element must leave earlier outputs untouched (atomic error). */
    std::array<double, 2 * 3> ovf_tangents = {1.0, 0.0, 0.0, 1e308, 0.0, 0.0};
    std::array<double, 2> ovf_caps = {0.20, 10.0};
    std::array<double, 2> ovf_sp = {77.0, 88.0};
    std::array<double, 2> ovf_sn = {99.0, 111.0};
    CHECK(box.WitnessSlopesBatch(ctx, tf_box, ovf_tangents, ovf_caps, ovf_sp, ovf_sn) ==
              GOBOT_STATUS_NUMERICAL_ERROR,
          "WitnessSlopesBatch overflow returns NUMERICAL_ERROR");
    CHECK(ovf_sp[0] == 77.0 && ovf_sp[1] == 88.0 && ovf_sn[0] == 99.0 && ovf_sn[1] == 111.0,
          "WitnessSlopesBatch overflow leaves all outputs untouched");

    /* Overflowing shape creation, AABB, and broad-phase fail closed without mutating outputs. */
    CollisionShape huge_box;
    CHECK(CollisionShape::CreateBox(1e308, 1e308, 1e308, huge_box) == GOBOT_STATUS_NUMERICAL_ERROR,
          "overflowing CreateBox rejected");
    CHECK(!huge_box.IsValid(), "failed CreateBox leaves handle invalid");

    const Transform3 tf_huge_a = MakeTransform({1e200, 0.0, 0.0}, 0.0, 0.0, 0.0);
    const Transform3 tf_huge_b = MakeTransform({-1e200, 0.0, 0.0}, 0.0, 0.0, 0.0);
    CollisionBroadPhaseResult bp_hypot = GOBOT_COLLISION_BROAD_PHASE_RESULT_INIT;
    CHECK(CollisionBroadPhaseLowerBound(sph, tf_huge_a, sph, tf_huge_b, bp_hypot) ==
              GOBOT_STATUS_OK &&
              bp_hypot.is_valid_pair == 1U && std::isfinite(bp_hypot.lower_bound_m) &&
              std::abs(bp_hypot.lower_bound_m - 2e200) < 1e188,
          "broad-phase hypot fallback handles 1e200 coordinates without spurious overflow");

    const Transform3 tf_ovf_a = MakeTransform({1e308, 0.0, 0.0}, 0.0, 0.0, 0.0);
    const Transform3 tf_ovf_b = MakeTransform({-1e308, 0.0, 0.0}, 0.0, 0.0, 0.0);
    CollisionBroadPhaseResult bp_sentinel = GOBOT_COLLISION_BROAD_PHASE_RESULT_INIT;
    bp_sentinel.lower_bound_m = 42.5;
    CHECK(CollisionBroadPhaseLowerBound(sph, tf_ovf_a, sph, tf_ovf_b, bp_sentinel) ==
              GOBOT_STATUS_NUMERICAL_ERROR,
          "broad-phase true overflow returns NUMERICAL_ERROR");
    CHECK(bp_sentinel.lower_bound_m == 42.5, "failed broad-phase leaves output untouched");

    Aabb3 aabb_sentinel = GOBOT_AABB_INIT;
    aabb_sentinel.min_xyz[0] = -13.0;
    const Transform3 tf_aabb_ovf = MakeTransform({1.79e308, 0.0, 0.0}, 0.0, 0.0, 0.0);
    CollisionShape big_box;
    CHECK(CollisionShape::CreateBox(1e307, 1.0, 1.0, big_box) == GOBOT_STATUS_OK, "big_box");
    CHECK(big_box.TransformAabb(tf_aabb_ovf, aabb_sentinel) == GOBOT_STATUS_NUMERICAL_ERROR,
          "overflowing TransformAabb returns NUMERICAL_ERROR");
    CHECK(aabb_sentinel.min_xyz[0] == -13.0, "failed TransformAabb leaves output untouched");

    /* Halfspace PrepareWitnessContext fails closed with UNSUPPORTED. */
    CollisionWitnessContext hs_ctx{};
    CHECK(hs.PrepareWitnessContext(
              MakeIdentityTransform(), {0.0, 0.0, 1.0}, {0.0, 0.0, 0.0}, hs_ctx) ==
              GOBOT_STATUS_UNSUPPORTED,
          "Halfspace witness context UNSUPPORTED");

    /* Sphere always returns (0, 0). */
    CollisionWitnessContext sph_ctx{};
    CHECK(sph.PrepareWitnessContext(
              MakeIdentityTransform(), {0.0, 0.0, -1.0}, {0.0, 0.0, -0.08}, sph_ctx) ==
              GOBOT_STATUS_OK,
          "sphere witness context");
    CHECK(sph.WitnessOverhangSlopes(
              sph_ctx, MakeIdentityTransform(), {1.0, 0.0, 0.0}, 0.30, sp, sn) ==
              GOBOT_STATUS_OK &&
              sp == 0.0 && sn == 0.0,
          "sphere overhang exact zero");
    return 0;
}

int TestCrossThreadFpGuardAndZeroAllocFirstPenetrationEpa() {
    CollisionShape box, cvx128;
    CollisionSolver solver;
    CHECK(CollisionShape::CreateBox(0.06, 0.06, 0.06, box) == GOBOT_STATUS_OK, "box");
    const auto cloud128 = MakeFibonacciSphereVertices(128U, 0.07);
    CHECK(CollisionShape::CreateConvex(cloud128, 0.005, cvx128) == GOBOT_STATUS_OK, "cvx128");
    /* Fresh solver never queried yet -> proves upfront epa.reset() eliminates first-penetration allocs! */
    CHECK(CollisionSolver::Create(solver) == GOBOT_STATUS_OK, "fresh solver");

    std::atomic<int> worker_rc{0};
    std::thread worker([&]() {
        const Transform3 tf_a = MakeTransform({0.0, 0.0, 0.0}, 0.2, -0.3, 0.4);
        const Transform3 tf_pen = MakeTransform({0.05, 0.01, -0.01}, -0.4, 0.2, 0.3);
        const Transform3 tf_sep = MakeTransform({0.35, 0.0, 0.0}, 0.1, 0.2, 0.3);

        /* 1. Rounding-mode & FTZ/DAZ guard on moved solver/shapes. */
        const int orig_round = std::fegetround();
        if (std::fesetround(FE_UPWARD) != 0) {
            worker_rc.store(1);
            return;
        }
        CollisionDistanceResult guard_res = GOBOT_COLLISION_DISTANCE_RESULT_INIT;
        guard_res.distance_m = 42.0;
        const Status fp_st = solver.Distance(box, tf_a, cvx128, tf_sep, guard_res);
        std::fesetround(orig_round);
        if (fp_st != GOBOT_STATUS_FP_ENV_ERROR || guard_res.distance_m != 42.0) {
            worker_rc.store(2);
            return;
        }

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
        std::uint32_t orig_mxcsr = 0U;
        __asm__ __volatile__("stmxcsr %0" : "=m"(orig_mxcsr));
        const std::uint32_t ftz_daz = (orig_mxcsr & ~0xE040U) | 0x8040U;
        __asm__ __volatile__("ldmxcsr %0" : : "m"(ftz_daz));
        const Status mx_st = solver.Distance(box, tf_a, cvx128, tf_sep, guard_res);
        __asm__ __volatile__("ldmxcsr %0" : : "m"(orig_mxcsr));
        if (mx_st != GOBOT_STATUS_FP_ENV_ERROR || guard_res.distance_m != 42.0) {
            worker_rc.store(3);
            return;
        }
#endif

        /* 2. Zero-allocation check on FIRST-EVER penetrating EPA query + 128-vertex convex
         *    + batch AABB/broad-phase/distance/witness slopes! */
        const bool ac = AllocCheckIsEnabled();
        if (ac) {
            if (gobot_alloc_check_reset_thread() != GOBOT_STATUS_OK ||
                gobot_alloc_check_reset_global() != GOBOT_STATUS_OK ||
                gobot_alloc_check_set_global_enabled(1U) != GOBOT_STATUS_OK) {
                worker_rc.store(4);
                return;
            }
        }

        CollisionDistanceResult pen_res{};
        if (solver.Distance(box, tf_a, cvx128, tf_pen, pen_res) != GOBOT_STATUS_OK ||
            pen_res.query_status != GOBOT_COLLISION_QUERY_CERTIFIED ||
            pen_res.penetrating != 1U || !(pen_res.distance_m < 0.0)) {
            if (ac) {
                gobot_alloc_check_set_global_enabled(0U);
            }
            worker_rc.store(5);
            return;
        }

        const std::array<const gobot_collision_shape_t*, 2> sh = {box.Raw(), cvx128.Raw()};
        const std::array<Transform3, 2> tfs_arr = {tf_a, tf_sep};
        std::array<Aabb3, 2> aabbs{};
        std::array<CollisionPairIndex, 1> pairs = {{{0U, 1U}}};
        std::array<CollisionBroadPhaseResult, 1> bps{};
        std::array<CollisionBatchQuery, 1> bqs = {GOBOT_COLLISION_BATCH_QUERY_INIT};
        bqs[0].index_a = 0U;
        bqs[0].index_b = 1U;
        std::array<CollisionDistanceResult, 1> bres{};
        CollisionWitnessContext wctx{};
        const std::array<double, 6> tangs = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0};
        const std::array<double, 2> caps = {0.15, 0.20};
        std::array<double, 2> sp_out{}, sn_out{};

        for (int iter = 0; iter < 100; ++iter) {
            if (CollisionTransformAabbs(sh, tfs_arr, aabbs) != GOBOT_STATUS_OK ||
                CollisionBroadPhaseBatch(sh, tfs_arr, pairs, bps) != GOBOT_STATUS_OK ||
                solver.DistanceBatch(sh, tfs_arr, bqs, bres) != GOBOT_STATUS_OK ||
                bres[0].query_status != GOBOT_COLLISION_QUERY_CERTIFIED ||
                cvx128.PrepareWitnessContext(
                    tf_sep,
                    {-bres[0].normal_a_to_b[0], -bres[0].normal_a_to_b[1],
                     -bres[0].normal_a_to_b[2]},
                    {bres[0].point_b[0], bres[0].point_b[1], bres[0].point_b[2]},
                    wctx) != GOBOT_STATUS_OK ||
                cvx128.WitnessSlopesBatch(wctx, tf_sep, tangs, caps, sp_out, sn_out) !=
                    GOBOT_STATUS_OK) {
                if (ac) {
                    gobot_alloc_check_set_global_enabled(0U);
                }
                worker_rc.store(6);
                return;
            }
        }

        if (ac) {
            gobot_alloc_check_set_global_enabled(0U);
            AllocCounts tc = GOBOT_ALLOC_COUNTS_INIT;
            AllocCounts gc = GOBOT_ALLOC_COUNTS_INIT;
            if (gobot_alloc_check_get_thread(&tc) != GOBOT_STATUS_OK ||
                gobot_alloc_check_get_global(&gc) != GOBOT_STATUS_OK) {
                worker_rc.store(7);
                return;
            }
            if (tc.cpp_new_count != 0ULL || tc.cpp_delete_count != 0ULL ||
                tc.eigen_malloc_count != 0ULL || gc.cpp_new_count != 0ULL ||
                gc.cpp_delete_count != 0ULL || gc.eigen_malloc_count != 0ULL) {
                std::fprintf(stderr,
                             "FAIL: collision hot loop allocated! thread=(%llu,%llu,%llu) "
                             "global=(%llu,%llu,%llu)\n",
                             static_cast<unsigned long long>(tc.cpp_new_count),
                             static_cast<unsigned long long>(tc.cpp_delete_count),
                             static_cast<unsigned long long>(tc.eigen_malloc_count),
                             static_cast<unsigned long long>(gc.cpp_new_count),
                             static_cast<unsigned long long>(gc.cpp_delete_count),
                             static_cast<unsigned long long>(gc.eigen_malloc_count));
                worker_rc.store(8);
                return;
            }
        }
    });
    worker.join();
    CHECK(worker_rc.load() == 0, "worker thread FP guard + first-penetration zero-alloc passed");
    return 0;
}

int TestCylinderConservativeAabbEnclosure() {
    auto verify_pose = [](const CollisionShape& cyl,
                          double radius,
                          double half_len,
                          const Transform3& tf,
                          const char* label) -> int {
        Aabb3 aabb = GOBOT_AABB_INIT;
        CHECK(cyl.TransformAabb(tf, aabb) == GOBOT_STATUS_OK && aabb.valid == 1U, label);
        const double* r = tf.rot_row_major;
        const double* p = tf.position;

        auto check_local_pt = [&](double lx, double ly, double lz) -> int {
            const double wx = p[0] + r[0] * lx + r[1] * ly + r[2] * lz;
            const double wy = p[1] + r[3] * lx + r[4] * ly + r[5] * lz;
            const double wz = p[2] + r[6] * lx + r[7] * ly + r[8] * lz;
            if (wx < aabb.min_xyz[0] || wx > aabb.max_xyz[0] ||
                wy < aabb.min_xyz[1] || wy > aabb.max_xyz[1] ||
                wz < aabb.min_xyz[2] || wz > aabb.max_xyz[2]) {
                std::fprintf(stderr,
                             "FAIL [%s]: surface pt (%.17g, %.17g, %.17g) outside AABB "
                             "min=(%.17g, %.17g, %.17g) max=(%.17g, %.17g, %.17g)\n",
                             label, wx, wy, wz,
                             aabb.min_xyz[0], aabb.min_xyz[1], aabb.min_xyz[2],
                             aabb.max_xyz[0], aabb.max_xyz[1], aabb.max_xyz[2]);
                return 1;
            }
            return 0;
        };

        /* 1. Exact analytical extremal rim points along every world axis. */
        constexpr double kPi = 3.14159265358979323846;
        for (int axis = 0; axis < 3; ++axis) {
            const double r0 = r[axis * 3 + 0];
            const double r1 = r[axis * 3 + 1];
            const double theta = (r0 == 0.0 && r1 == 0.0) ? 0.0 : std::atan2(r1, r0);
            const double c = std::cos(theta);
            const double s = std::sin(theta);
            double axis_max = -std::numeric_limits<double>::infinity();
            double axis_min = std::numeric_limits<double>::infinity();
            for (double sign_r : {1.0, -1.0}) {
                for (double sign_z : {1.0, -1.0}) {
                    const double lx = sign_r * radius * c;
                    const double ly = sign_r * radius * s;
                    const double lz = sign_z * half_len;
                    if (check_local_pt(lx, ly, lz) != 0) {
                        return 1;
                    }
                    const double w = p[axis] + r[axis * 3 + 0] * lx + r[axis * 3 + 1] * ly +
                                     r[axis * 3 + 2] * lz;
                    axis_max = std::max(axis_max, w);
                    axis_min = std::min(axis_min, w);
                }
            }
            /* Conservative AND tight (within ~5e-12 m of exact surface extremum). */
            CHECK(aabb.max_xyz[axis] >= axis_max && aabb.max_xyz[axis] - axis_max < 1e-11,
                  "cylinder AABB max conservative & tight");
            CHECK(aabb.min_xyz[axis] <= axis_min && axis_min - aabb.min_xyz[axis] < 1e-11,
                  "cylinder AABB min conservative & tight");
        }

        /* 2. Dense rim sampling on both endcaps. */
        constexpr int kSamples = 64;
        for (int k = 0; k < kSamples; ++k) {
            const double th = (2.0 * kPi * static_cast<double>(k)) / static_cast<double>(kSamples);
            const double lx = radius * std::cos(th);
            const double ly = radius * std::sin(th);
            if (check_local_pt(lx, ly, half_len) != 0 || check_local_pt(lx, ly, -half_len) != 0) {
                return 1;
            }
        }
        return 0;
    };

    /* Exact P1 reproducer: r=0.1 m, half_len=0.2 m, rotY = 1e-8 rad. */
    CollisionShape cyl_repro;
    CHECK(CollisionShape::CreateCylinder(0.1, 0.2, cyl_repro) == GOBOT_STATUS_OK, "cyl_repro");
    {
        const double theta = 1e-8;
        const Transform3 tf_repro = MakeTransform({0.0, 0.0, 0.0}, 0.0, theta, 0.0);
        Aabb3 aabb = GOBOT_AABB_INIT;
        CHECK(cyl_repro.TransformAabb(tf_repro, aabb) == GOBOT_STATUS_OK, "repro TransformAabb");
        const double exact_z = 0.2 * std::cos(theta) + 0.1 * std::sin(theta);
        CHECK(aabb.max_xyz[2] >= exact_z, "repro max_z encloses actual surface z");
        CHECK(aabb.min_xyz[2] <= -exact_z, "repro min_z encloses actual surface -z");
        if (verify_pose(cyl_repro, 0.1, 0.2, tf_repro, "repro_rotY_1e-8") != 0) {
            return 1;
        }
    }

    /* Near-axis-aligned and pure rotations around all 3 world axes. */
    constexpr double kPi = 3.14159265358979323846;
    const std::array<double, 15> small_angles = {
        0.0,    1e-12,  -1e-12, 1e-10,  -1e-10, 1e-8,   -1e-8,
        1e-6,   -1e-6,  1e-4,   -1e-4,  1e-2,   -1e-2,  0.5 * kPi, -0.5 * kPi,
    };
    const std::array<double, 5> base_angles = {0.0, 0.5 * kPi, -0.5 * kPi, kPi, -kPi};
    const std::array<double, 4> offsets = {0.0, 1e-10, 1e-8, -1e-8};
    for (double a : small_angles) {
        if (verify_pose(cyl_repro, 0.1, 0.2, MakeTransform({0.1, -0.2, 0.3}, a, 0.0, 0.0),
                        "near_x") != 0 ||
            verify_pose(cyl_repro, 0.1, 0.2, MakeTransform({0.1, -0.2, 0.3}, 0.0, a, 0.0),
                        "near_y") != 0 ||
            verify_pose(cyl_repro, 0.1, 0.2, MakeTransform({0.1, -0.2, 0.3}, 0.0, 0.0, a),
                        "near_z") != 0) {
            return 1;
        }
    }
    for (double base : base_angles) {
        for (double off : offsets) {
            const double ang = base + off;
            if (verify_pose(cyl_repro, 0.1, 0.2, MakeTransform({0.0, 0.0, 0.0}, ang, 0.0, 0.0),
                            "axis_x_offset") != 0 ||
                verify_pose(cyl_repro, 0.1, 0.2, MakeTransform({0.0, 0.0, 0.0}, 0.0, ang, 0.0),
                            "axis_y_offset") != 0 ||
                verify_pose(cyl_repro, 0.1, 0.2, MakeTransform({0.0, 0.0, 0.0}, 0.0, 0.0, ang),
                            "axis_z_offset") != 0) {
                return 1;
            }
        }
    }

    /* Deterministic pseudo-random SO(3) poses across 3 cylinder aspect ratios. */
    const std::array<std::pair<double, double>, 3> aspect_ratios = {{
        {0.10, 0.20},
        {0.50, 0.01},
        {0.01, 0.80},
    }};
    std::uint64_t rng = 0x51A7C011D3B9E201ULL;
    auto next_unit = [&]() -> double {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        const std::uint64_t hi = rng >> 11U;
        return static_cast<double>(hi) * (1.0 / 9007199254740992.0) * 2.0 - 1.0;
    };

    for (const auto& [rad, hlen] : aspect_ratios) {
        CollisionShape cyl;
        CHECK(CollisionShape::CreateCylinder(rad, hlen, cyl) == GOBOT_STATUS_OK, "aspect cyl");
        for (int trial = 0; trial < 80; ++trial) {
            double qx = next_unit();
            double qy = next_unit();
            double qz = next_unit();
            double qw = next_unit();
            const double qn = std::sqrt(qx * qx + qy * qy + qz * qz + qw * qw);
            if (qn < 1e-9) {
                qw = 1.0;
                qx = qy = qz = 0.0;
            } else {
                qx /= qn;
                qy /= qn;
                qz /= qn;
                qw /= qn;
            }
            Transform3 tf = MakeIdentityTransform();
            tf.position[0] = 3.0 * next_unit();
            tf.position[1] = 3.0 * next_unit();
            tf.position[2] = 3.0 * next_unit();
            tf.rot_row_major[0] = 1.0 - 2.0 * (qy * qy + qz * qz);
            tf.rot_row_major[1] = 2.0 * (qx * qy - qz * qw);
            tf.rot_row_major[2] = 2.0 * (qx * qz + qy * qw);
            tf.rot_row_major[3] = 2.0 * (qx * qy + qz * qw);
            tf.rot_row_major[4] = 1.0 - 2.0 * (qx * qx + qz * qz);
            tf.rot_row_major[5] = 2.0 * (qy * qz - qx * qw);
            tf.rot_row_major[6] = 2.0 * (qx * qz - qy * qw);
            tf.rot_row_major[7] = 2.0 * (qy * qz + qx * qw);
            tf.rot_row_major[8] = 1.0 - 2.0 * (qx * qx + qy * qy);
            if (verify_pose(cyl, rad, hlen, tf, "random_so3_cyl") != 0) {
                return 1;
            }
        }
    }
    return 0;
}

}  // namespace

int main() {
    if (TestShapeCreationAndValidation() != 0) {
        return 1;
    }
    if (TestSo3ValidationContract() != 0) {
        return 2;
    }
    if (TestAll7By7ShapesSymmetryFiniteDiffAndCollinear() != 0) {
        return 3;
    }
    if (TestScriptedStateMachineAndConservativeStopContract() != 0) {
        return 4;
    }
    if (TestBatchGeometryHelpersAndWitnessOverhang() != 0) {
        return 5;
    }
    if (TestCrossThreadFpGuardAndZeroAllocFirstPenetrationEpa() != 0) {
        return 6;
    }
    if (TestCylinderConservativeAabbEnclosure() != 0) {
        return 7;
    }
    std::printf("ControlSdk.CollisionCoal PASS (ALLOC_CHECK=%d)\n",
                AllocCheckIsEnabled() ? 1 : 0);
    return 0;
}
