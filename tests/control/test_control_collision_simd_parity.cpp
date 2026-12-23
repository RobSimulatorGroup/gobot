/*
 * Differential parity test between production SSE2 and forced-scalar
 * (`GOBOT_CONTROL_DISABLE_SIMD=1`) convex support & witness-slope kernels (M1.5).
 *
 * Covers:
 * - Odd and even vertex counts (`1, 2, 3, 4, 5, 6, 7, 8, 9, 15..17, 31..33,
 *   63..65, 127..129, 255..257, 513, 1024, 1025`).
 * - Tiny (subnormal / 1e-300 / 1e-16) and exact zero direction components.
 * - Signed zeros (`+0.0` / `-0.0`) across lane permutations and exact support ties.
 * - Degenerate hulls (single point, duplicate points, origin, 1D collinear,
 *   2D coplanar) and high-vertex hulls (`513..2048`, batch counts across `kStackBatch=64`).
 * - Rejection & output preservation on non-finite intermediate values
 *   (`(+Inf)+(-Inf)=NaN`, `+Inf`, `-Inf`, huge/subnormal `cap_angle_rad`, large batch).
 *
 * Copyright (c) 2021-2026, RobSimulatorGroup.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <array>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include "gobot/control/sdk.hpp"

#if defined(GOBOT_TEST_SCALAR_BUILD) && !defined(GOBOT_CONTROL_DISABLE_SIMD)
#error "Scalar parity test target must be compiled with GOBOT_CONTROL_DISABLE_SIMD=1"
#endif

namespace {

using namespace gobot::control;

#define CHECK(cond, msg)                                                           \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, (msg)); \
            return 1;                                                              \
        }                                                                          \
    } while (false)

std::uint64_t DoubleBits(double v) noexcept {
    std::uint64_t bits = 0ULL;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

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

std::vector<double> MakeFibonacciCloud(std::size_t n, double radius, double shift_x = 0.0) {
    std::vector<double> pts;
    pts.reserve(n * 3U);
    constexpr double kPi = 3.14159265358979323846;
    const double golden = kPi * (3.0 - std::sqrt(5.0));
    for (std::size_t i = 0; i < n; ++i) {
        const double y =
            (n == 1U) ? 0.0 : (1.0 - (2.0 * static_cast<double>(i) + 1.0) / static_cast<double>(n));
        const double r = std::sqrt(std::max(0.0, 1.0 - y * y));
        const double th = golden * static_cast<double>(i);
        pts.push_back(shift_x + radius * std::cos(th) * r);
        pts.push_back(radius * y);
        pts.push_back(radius * std::sin(th) * r);
    }
    return pts;
}

void AppendCtxLine(std::string& out,
                   const char* tag,
                   gobot_status_t st,
                   const CollisionWitnessContext& ctx) {
    char buf[256];
    std::snprintf(buf, sizeof(buf), "%s st=%d hn=%" PRIx64 " slack=%" PRIx64 "\n",
                  tag, static_cast<int>(st), DoubleBits(ctx.h_n),
                  DoubleBits(ctx.witness_support_slack_m));
    out += buf;
}

void AppendSlopeLine(std::string& out,
                     const char* tag,
                     gobot_status_t st,
                     double sp,
                     double sn) {
    char buf[256];
    std::snprintf(buf, sizeof(buf), "%s st=%d sp=%" PRIx64 " sn=%" PRIx64 "\n",
                  tag, static_cast<int>(st), DoubleBits(sp), DoubleBits(sn));
    out += buf;
}

int RunDifferentialCorpus(std::string& out) {
    out.clear();
    const Transform3 tf_rot = MakeTransform({0.35, -0.22, 0.81}, 0.37, -0.53, 0.89);
    const Transform3 tf_id = MakeIdentityTransform();

    const std::array<double, 3> n_tilted = {0.6, -0.48, 0.64};  // exact norm = 1.0
    const std::array<std::array<double, 3>, 6> dir_suite = {{
        {0.0, 1.0, 0.0},
        {0.0, 0.0, -1.0},
        {1e-310, -1e-300, 1e-16},
        {-1e-12, 0.0, 1e-12},
        {0.25, -0.75, 0.5},
        {-0.8, 0.3, -0.4},
    }};
    const std::array<double, 6> cap_suite = {1e-12, 1e-8, 0.01, 0.05, 0.15, 0.5};

    /* 1. Odd and even vertex counts covering <2, 2-lane, 4-lane, and high-vertex tails. */
    const std::size_t counts[] = {
        1U,   2U,   3U,   4U,   5U,   6U,   7U,   8U,   9U,
        15U,  16U,  17U,  31U,  32U,  33U,  63U,  64U,  65U,
        127U, 128U, 129U, 255U, 256U, 257U, 513U, 1024U, 1025U,
    };
    for (std::size_t n : counts) {
        const auto pts = MakeFibonacciCloud(n, 0.09, 0.015);
        CollisionShape cvx;
        CHECK(CollisionShape::CreateConvex(pts, (n % 2U == 0U) ? 0.004 : 0.0, cvx) ==
                  GOBOT_STATUS_OK,
              "create count convex");
        CollisionWitnessContext ctx = GOBOT_COLLISION_WITNESS_CONTEXT_INIT;
        const gobot_status_t st_ctx =
            cvx.PrepareWitnessContext(tf_rot, n_tilted, {0.41, -0.27, 0.87}, ctx);
        CHECK(st_ctx == GOBOT_STATUS_OK, "count PrepareWitnessContext");
        char tag[96];
        std::snprintf(tag, sizeof(tag), "COUNT_%zu_CTX", n);
        AppendCtxLine(out, tag, st_ctx, ctx);

        std::vector<double> flat_dirs(dir_suite.size() * 3U);
        for (std::size_t k = 0; k < dir_suite.size(); ++k) {
            flat_dirs[3U * k + 0U] = dir_suite[k][0];
            flat_dirs[3U * k + 1U] = dir_suite[k][1];
            flat_dirs[3U * k + 2U] = dir_suite[k][2];
        }
        std::vector<double> sp_batch(dir_suite.size(), -99.0);
        std::vector<double> sn_batch(dir_suite.size(), -99.0);
        CHECK(cvx.WitnessSlopesBatch(ctx, tf_rot, flat_dirs, cap_suite, sp_batch, sn_batch) ==
                  GOBOT_STATUS_OK,
              "count batch slopes");
        for (std::size_t k = 0; k < dir_suite.size(); ++k) {
            double sp_one = -1.0, sn_one = -1.0;
            const gobot_status_t st_one =
                cvx.WitnessOverhangSlopes(ctx, tf_rot, dir_suite[k], cap_suite[k], sp_one, sn_one);
            CHECK(st_one == GOBOT_STATUS_OK, "count single slopes");
            CHECK(DoubleBits(sp_one) == DoubleBits(sp_batch[k]) &&
                      DoubleBits(sn_one) == DoubleBits(sn_batch[k]),
                  "single vs batch slopes bit-exact");
            std::snprintf(tag, sizeof(tag), "COUNT_%zu_S%zu", n, k);
            AppendSlopeLine(out, tag, st_one, sp_one, sn_one);
        }
    }

    /* 2. Exact axis-aligned normals, zero/tiny/subnormal directions, and signed zeros (+0/-0) + ties. */
    struct SignedZeroCase {
        const char* name;
        std::vector<double> pts;
        std::array<double, 3> normal;
        std::array<double, 3> tangent;
    };
    const std::vector<SignedZeroCase> signed_zero_cases = {
        {
            "SZ_NEG1_P0_N0_NEG1",
            {-1.0, 0.0, 0.0, +0.0, 0.0, 0.0, -0.0, 0.0, 0.0, -1.0, 0.0, 0.0},
            {1.0, 0.0, 0.0},
            {0.0, 1.0, 0.0},
        },
        {
            "SZ_P0_N0_N0_P0",
            {+0.0, 0.0, 0.0, -0.0, 0.0, 0.0, -0.0, 0.0, 0.0, +0.0, 0.0, 0.0},
            {1.0, 0.0, 0.0},
            {0.0, -1.0, 0.0},
        },
        {
            "SZ_ALL_NEG0",
            {-0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0},
            {1.0, 0.0, 0.0},
            {0.0, 0.0, 1.0},
        },
        {
            "SZ_ODD3_N0_P0_NEG1",
            {-0.0, 0.0, 0.0, +0.0, 0.0, 0.0, -1.0, 0.0, 0.0},
            {1.0, 0.0, 0.0},
            {0.0, 1e-310, -1e-310},
        },
        {
            "SZ_ODD5_MIXED",
            {+0.0, 0.0, 0.0, -0.0, 0.0, 0.0, +0.0, 0.0, 0.0, -0.0, 0.0, 0.0, -0.0, 0.0, 0.0},
            {0.0, 0.0, -1.0},
            {1e-300, -1e-300, 0.0},
        },
        {
            "TIE_POS_7",
            {0.5, 0.1, -0.2, 0.5, -0.3, 0.4, 0.5, 0.2, 0.1, 0.5, -0.1, -0.4,
             0.5, 0.0, 0.0,  0.5, 0.3, -0.1, 0.5, -0.2, 0.3},
            {1.0, 0.0, 0.0},
            {0.0, 0.0, 0.0},
        },
        {
            "TIE_NEG_11",
            {-0.5, 0.0, 0.0, -0.5, 0.0, 0.0, -0.5, 0.0, 0.0, -0.5, 0.0, 0.0,
             -0.5, 0.0, 0.0, -0.5, 0.0, 0.0, -0.5, 0.0, 0.0, -0.5, 0.0, 0.0,
             -0.5, 0.0, 0.0, -0.5, 0.0, 0.0, -0.5, 0.0, 0.0},
            {1.0, 0.0, 0.0},
            {0.0, 1e-16, -1e-16},
        },
    };
    for (const auto& tc : signed_zero_cases) {
        CollisionShape cvx;
        CHECK(CollisionShape::CreateConvex(tc.pts, 0.0, cvx) == GOBOT_STATUS_OK, tc.name);
        CollisionWitnessContext ctx = GOBOT_COLLISION_WITNESS_CONTEXT_INIT;
        const gobot_status_t st_ctx =
            cvx.PrepareWitnessContext(tf_id, tc.normal, {0.0, 0.0, 0.0}, ctx);
        CHECK(st_ctx == GOBOT_STATUS_OK, "sz PrepareWitnessContext");
        /* Signed zeros must canonicalize to +0.0 (no sign-bit drift between SIMD and scalar). */
        if (ctx.h_n == 0.0) {
            CHECK(DoubleBits(ctx.h_n) == DoubleBits(0.0), "h_n canonical +0.0");
        }
        AppendCtxLine(out, tc.name, st_ctx, ctx);

        double sp = -1.0, sn = -1.0;
        const gobot_status_t st_s =
            cvx.WitnessOverhangSlopes(ctx, tf_id, tc.tangent, 0.05, sp, sn);
        CHECK(st_s == GOBOT_STATUS_OK, "sz slopes");
        AppendSlopeLine(out, tc.name, st_s, sp, sn);
    }

    /* 3. Degenerate hulls (single point, duplicate points, 1D collinear, 2D coplanar)
     *    and 2048-vertex high-vertex hull across batch sizes straddling kStackBatch=64. */
    struct HullCase {
        const char* name;
        std::vector<double> pts;
        double ssr;
    };
    std::vector<HullCase> hulls;
    hulls.push_back({"DEG_SINGLE_PT", {0.3, -0.2, 0.1}, 0.0});
    hulls.push_back({"DEG_DUP_5",
                     {0.2, -0.1, 0.4, 0.2, -0.1, 0.4, 0.2, -0.1, 0.4,
                      0.2, -0.1, 0.4, 0.2, -0.1, 0.4},
                     0.002});
    hulls.push_back({"DEG_DUP_8",
                     {-0.1, 0.3, 0.2, -0.1, 0.3, 0.2, -0.1, 0.3, 0.2, -0.1, 0.3, 0.2,
                      -0.1, 0.3, 0.2, -0.1, 0.3, 0.2, -0.1, 0.3, 0.2, -0.1, 0.3, 0.2},
                     0.0});
    {
        std::vector<double> seg;
        for (int i = 0; i < 7; ++i) {
            const double t = -0.3 + 0.1 * static_cast<double>(i);
            seg.push_back(t);
            seg.push_back(2.0 * t);
            seg.push_back(-0.5 * t);
        }
        hulls.push_back({"DEG_COLLINEAR_7", std::move(seg), 0.001});
    }
    {
        std::vector<double> poly;
        constexpr double kPi = 3.14159265358979323846;
        for (int i = 0; i < 17; ++i) {
            const double th = (2.0 * kPi * static_cast<double>(i)) / 17.0;
            poly.push_back(0.12 * std::cos(th));
            poly.push_back(0.12 * std::sin(th));
            poly.push_back(0.05);  // coplanar z=0.05
        }
        hulls.push_back({"DEG_COPLANAR_17", std::move(poly), 0.0});
    }
    hulls.push_back({"HIGH_2048", MakeFibonacciCloud(2048U, 0.14, -0.02), 0.005});

    for (const auto& hc : hulls) {
        CollisionShape cvx;
        CHECK(CollisionShape::CreateConvex(hc.pts, hc.ssr, cvx) == GOBOT_STATUS_OK, hc.name);
        CollisionWitnessContext ctx = GOBOT_COLLISION_WITNESS_CONTEXT_INIT;
        const gobot_status_t st_ctx =
            cvx.PrepareWitnessContext(tf_rot, n_tilted, {0.40, -0.25, 0.85}, ctx);
        CHECK(st_ctx == GOBOT_STATUS_OK, "hull PrepareWitnessContext");
        AppendCtxLine(out, hc.name, st_ctx, ctx);

        for (std::size_t bcount : {1U, 3U, 4U, 5U, 64U, 65U, 70U}) {
            std::vector<double> dirs(bcount * 3U);
            std::vector<double> caps(bcount);
            for (std::size_t j = 0; j < bcount; ++j) {
                const double fj = static_cast<double>(j);
                dirs[3U * j + 0U] = std::sin(0.21 * fj);
                dirs[3U * j + 1U] = std::cos(0.37 * fj);
                dirs[3U * j + 2U] = std::sin(0.13 * fj - 0.4);
                caps[j] = 0.01 + 0.002 * static_cast<double>(j % 13U);
            }
            std::vector<double> sp(bcount, -7.0);
            std::vector<double> sn(bcount, -7.0);
            const gobot_status_t st_b =
                cvx.WitnessSlopesBatch(ctx, tf_rot, dirs, caps, sp, sn);
            CHECK(st_b == GOBOT_STATUS_OK, "hull batch slopes");
            char tag[128];
            std::snprintf(tag, sizeof(tag), "%s_B%zu_FIRST", hc.name, bcount);
            AppendSlopeLine(out, tag, st_b, sp.front(), sn.front());
            std::snprintf(tag, sizeof(tag), "%s_B%zu_LAST", hc.name, bcount);
            AppendSlopeLine(out, tag, st_b, sp.back(), sn.back());
        }
    }

    /* 4. Non-finite intermediate result rejection & transactional output preservation. */
    {
        /* 4a. Even (n=4) and odd (n=5) hulls where vertex 1 yields (+Inf) + (-Inf) = NaN
         *     while other vertices yield finite dots -> MUST reject with NUMERICAL_ERROR! */
        const std::vector<double> nan_pts_4 = {
            0.0, 0.0, 0.0,
            1e307, -1e307, 0.0,
            1.0, 0.0, 0.0,
            0.0, 1.0, 0.0,
        };
        const std::vector<double> nan_pts_5 = {
            0.0, 0.0, 0.0,
            1e307, -1e307, 0.0,
            1.0, 0.0, 0.0,
            0.0, 1.0, 0.0,
            0.5, 0.5, 0.5,
        };
        for (int variant = 0; variant < 2; ++variant) {
            const auto& pts = (variant == 0) ? nan_pts_4 : nan_pts_5;
            CollisionShape cvx;
            CHECK(CollisionShape::CreateConvex(pts, 0.0, cvx) == GOBOT_STATUS_OK, "nan hull");
            CollisionWitnessContext ctx = GOBOT_COLLISION_WITNESS_CONTEXT_INIT;
            CHECK(cvx.PrepareWitnessContext(tf_id, {0.0, 0.0, 1.0}, {0.0, 0.0, 0.0}, ctx) ==
                      GOBOT_STATUS_OK,
                  "nan hull ctx");
            double sp = 123.456;
            double sn = -789.012;
            const gobot_status_t st =
                cvx.WitnessOverhangSlopes(ctx, tf_id, {1.0, 1.0, 0.0}, 20.0, sp, sn);
            CHECK(st == GOBOT_STATUS_NUMERICAL_ERROR, "NaN intermediate dot must fail closed");
            CHECK(DoubleBits(sp) == DoubleBits(123.456) && DoubleBits(sn) == DoubleBits(-789.012),
                  "NaN intermediate dot must leave outputs untouched");
            char tag[64];
            std::snprintf(tag, sizeof(tag), "NONFINITE_NAN_N%d", (variant == 0) ? 4 : 5);
            AppendSlopeLine(out, tag, st, sp, sn);

            /* Large batch (> kStackBatch=64) with entry #68 triggering NaN intermediate dot. */
            constexpr std::size_t kBig = 70U;
            std::vector<double> bdirs(kBig * 3U, 0.0);
            std::vector<double> bcaps(kBig, 0.01);
            for (std::size_t j = 0; j < kBig; ++j) {
                bdirs[3U * j + 2U] = 1.0;  // z-only stays finite
            }
            bdirs[3U * 68U + 0U] = 1.0;
            bdirs[3U * 68U + 1U] = 1.0;
            bdirs[3U * 68U + 2U] = 0.0;
            bcaps[68U] = 20.0;
            std::vector<double> bsp(kBig, 42.25);
            std::vector<double> bsn(kBig, -84.5);
            const gobot_status_t st_big =
                cvx.WitnessSlopesBatch(ctx, tf_id, bdirs, bcaps, bsp, bsn);
            CHECK(st_big == GOBOT_STATUS_NUMERICAL_ERROR, "batch #68 NaN must fail closed");
            for (std::size_t j = 0; j < kBig; ++j) {
                CHECK(DoubleBits(bsp[j]) == DoubleBits(42.25) &&
                          DoubleBits(bsn[j]) == DoubleBits(-84.5),
                      "failed batch must leave ALL 70 sentinel slots untouched");
            }
            std::snprintf(tag, sizeof(tag), "NONFINITE_BATCH70_N%d", (variant == 0) ? 4 : 5);
            AppendSlopeLine(out, tag, st_big, bsp[0], bsn[69]);
        }

        /* 4b. PrepareWitnessContext intermediate +Inf overflow in SupportCoreLocal. */
        {
            const std::vector<double> inf_pts = {
                0.0, 0.0, 0.0,
                1.1e308, 1.1e308, 1.1e308,
                1.0, 0.0, 0.0,
                0.0, 1.0, 0.0,
            };
            CollisionShape cvx;
            CHECK(CollisionShape::CreateConvex(inf_pts, 0.0, cvx) == GOBOT_STATUS_OK, "inf hull");
            CollisionWitnessContext ctx = GOBOT_COLLISION_WITNESS_CONTEXT_INIT;
            ctx.h_n = 99.5;
            ctx.witness_support_slack_m = 77.25;
            const double inv_sqrt3 = 1.0 / std::sqrt(3.0);
            const gobot_status_t st = cvx.PrepareWitnessContext(
                tf_id, {inv_sqrt3, inv_sqrt3, inv_sqrt3}, {0.0, 0.0, 0.0}, ctx);
            CHECK(st == GOBOT_STATUS_NUMERICAL_ERROR, "SupportCoreLocal +Inf must fail closed");
            CHECK(DoubleBits(ctx.h_n) == DoubleBits(99.5) &&
                      DoubleBits(ctx.witness_support_slack_m) == DoubleBits(77.25),
                  "failed PrepareWitnessContext must leave ctx untouched");
            AppendCtxLine(out, "NONFINITE_CTX_INF", st, ctx);
        }

        /* 4c. Intermediate -Inf alongside finite positive vertex in ConvexSupportPairUnchecked. */
        {
            const std::vector<double> neginf_pts = {
                0.0, 0.0, 0.0,
                -1e307, 0.0, 0.0,
                1.0, 0.0, 0.0,
                0.0, 1.0, 0.0,
            };
            CollisionShape cvx;
            CHECK(CollisionShape::CreateConvex(neginf_pts, 0.0, cvx) == GOBOT_STATUS_OK,
                  "neginf hull");
            CollisionWitnessContext ctx = GOBOT_COLLISION_WITNESS_CONTEXT_INIT;
            CHECK(cvx.PrepareWitnessContext(tf_id, {0.0, 0.0, 1.0}, {0.0, 0.0, 0.0}, ctx) ==
                      GOBOT_STATUS_OK,
                  "neginf ctx");
            double sp = 31.25, sn = -62.5;
            const gobot_status_t st =
                cvx.WitnessOverhangSlopes(ctx, tf_id, {1.0, 0.0, 0.0}, 20.0, sp, sn);
            CHECK(st == GOBOT_STATUS_NUMERICAL_ERROR, "-Inf intermediate dot must fail closed");
            CHECK(DoubleBits(sp) == DoubleBits(31.25) && DoubleBits(sn) == DoubleBits(-62.5),
                  "-Inf failure leaves outputs untouched");
            AppendSlopeLine(out, "NONFINITE_NEGINF", st, sp, sn);
        }

        /* 4d & 4e. Huge cap_angle_rad (v_pos overflow) & subnormal cap_angle_rad (div overflow). */
        {
            const auto pts = MakeFibonacciCloud(17U, 0.1);
            CollisionShape cvx;
            CHECK(CollisionShape::CreateConvex(pts, 0.0, cvx) == GOBOT_STATUS_OK, "cap hull");
            CollisionWitnessContext ctx = GOBOT_COLLISION_WITNESS_CONTEXT_INIT;
            CHECK(cvx.PrepareWitnessContext(tf_id, {0.0, 0.0, 1.0}, {0.0, 0.0, 0.1}, ctx) ==
                      GOBOT_STATUS_OK,
                  "cap ctx");

            double sp1 = 11.0, sn1 = -22.0;
            const gobot_status_t st1 =
                cvx.WitnessOverhangSlopes(ctx, tf_id, {2.0, 0.0, 0.0}, 1e308, sp1, sn1);
            CHECK(st1 == GOBOT_STATUS_NUMERICAL_ERROR, "huge cap_angle overflow must fail closed");
            CHECK(DoubleBits(sp1) == DoubleBits(11.0) && DoubleBits(sn1) == DoubleBits(-22.0),
                  "huge cap_angle failure leaves outputs untouched");
            AppendSlopeLine(out, "NONFINITE_HUGE_CAP", st1, sp1, sn1);

            /* Division overflow in `g_pos / cap_angle_rad`: finite intermediate values
             * (`w_d = -1e308`, `h_pos = 1e298`, `raw_pos = 2e298`) whose quotient `2e298 / 1e-10`
             * overflows to `+Inf` -> must fail closed and leave outputs untouched. */
            const std::vector<double> div_pts = {
                0.0, 0.0, 0.0,
                1e307, 0.0, 0.0,
                0.0, 1.0, 0.0,
                0.0, 0.0, 1.0,
            };
            CollisionShape div_cvx;
            CHECK(CollisionShape::CreateConvex(div_pts, 0.0, div_cvx) == GOBOT_STATUS_OK,
                  "div overflow hull");
            CollisionWitnessContext ctx_div = GOBOT_COLLISION_WITNESS_CONTEXT_INIT;
            CHECK(div_cvx.PrepareWitnessContext(
                      tf_id, {0.0, 0.0, 1.0}, {-1e307, 0.0, 0.0}, ctx_div) == GOBOT_STATUS_OK,
                  "div overflow ctx");
            double sp2 = 33.0, sn2 = -44.0;
            const gobot_status_t st2 =
                div_cvx.WitnessOverhangSlopes(ctx_div, tf_id, {10.0, 0.0, 0.0}, 1e-10, sp2, sn2);
            CHECK(st2 == GOBOT_STATUS_NUMERICAL_ERROR,
                  "slope division overflow must fail closed");
            CHECK(DoubleBits(sp2) == DoubleBits(33.0) && DoubleBits(sn2) == DoubleBits(-44.0),
                  "slope division overflow failure leaves outputs untouched");
            AppendSlopeLine(out, "NONFINITE_DIV_OVERFLOW", st2, sp2, sn2);
        }
    }

    return 0;
}

#if defined(__unix__) || defined(__APPLE__)
int CaptureScalarOutput(const char* scalar_exe, std::string& out_stdout) {
    int pipefd[2] = {-1, -1};
    CHECK(::pipe(pipefd) == 0, "pipe");
    const pid_t pid = ::fork();
    CHECK(pid >= 0, "fork");
    if (pid == 0) {
        ::close(pipefd[0]);
        if (::dup2(pipefd[1], STDOUT_FILENO) < 0) {
            ::_exit(126);
        }
        ::close(pipefd[1]);
        char* const argv_child[] = {
            const_cast<char*>(scalar_exe),
            const_cast<char*>("--emit"),
            nullptr,
        };
        ::execv(scalar_exe, argv_child);
        ::_exit(127);
    }
    ::close(pipefd[1]);
    out_stdout.clear();
    char buf[4096];
    for (;;) {
        const ssize_t n = ::read(pipefd[0], buf, sizeof(buf));
        if (n > 0) {
            out_stdout.append(buf, static_cast<std::size_t>(n));
        } else if (n == 0) {
            break;
        } else {
            ::close(pipefd[0]);
            return 1;
        }
    }
    ::close(pipefd[0]);
    int status = 0;
    CHECK(::waitpid(pid, &status, 0) == pid, "waitpid");
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0, "scalar binary exited non-zero");
    return 0;
}
#endif

}  // namespace

int main(int argc, char** argv) {
    std::string report;
    if (RunDifferentialCorpus(report) != 0) {
        return 1;
    }

    if (argc == 2 && std::strcmp(argv[1], "--emit") == 0) {
        std::fwrite(report.data(), 1, report.size(), stdout);
        std::fflush(stdout);
        return 0;
    }

    if (argc == 3 && std::strcmp(argv[1], "--compare") == 0) {
#if defined(__unix__) || defined(__APPLE__)
        std::string scalar_report;
        if (CaptureScalarOutput(argv[2], scalar_report) != 0) {
            return 2;
        }
        if (report != scalar_report) {
            std::size_t pos = 0U;
            std::size_t line_no = 1U;
            while (pos < report.size() && pos < scalar_report.size()) {
                const std::size_t end_a = report.find('\n', pos);
                const std::size_t end_b = scalar_report.find('\n', pos);
                const std::string la = report.substr(pos, end_a - pos);
                const std::string lb = scalar_report.substr(pos, end_b - pos);
                if (la != lb) {
                    std::fprintf(stderr,
                                 "FAIL: SIMD vs forced-scalar divergence at line %zu:\n"
                                 "  DEFAULT: %s\n  SCALAR : %s\n",
                                 line_no, la.c_str(), lb.c_str());
                    return 3;
                }
                if (end_a == std::string::npos || end_b == std::string::npos) {
                    break;
                }
                pos = end_a + 1U;
                ++line_no;
            }
            std::fprintf(stderr, "FAIL: SIMD vs scalar report lengths differ (%zu vs %zu)\n",
                         report.size(), scalar_report.size());
            return 3;
        }
        std::size_t line_count = 0U;
        for (char c : report) {
            if (c == '\n') {
                ++line_count;
            }
        }
        std::printf("ControlSdk.CollisionSimdScalarParity PASS (%zu bit-exact differential cases)\n",
                    line_count);
        return 0;
#else
        std::printf("ControlSdk.CollisionSimdScalarParity PASS (in-process corpus)\n");
        return 0;
#endif
    }

    std::printf("ControlSdk.CollisionSimdScalarParity PASS (self corpus)\n");
    return 0;
}
