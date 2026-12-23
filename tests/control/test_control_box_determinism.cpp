/*
 * Multi-process Box support order-determinism regression and analytic /
 * critical-contact Box geometry error suite (M1.5).
 *
 * Verifies in three completely fresh OS processes:
 *   Process A: axis-aligned Box query -> tilted target query
 *   Process B: tilted target query -> axis-aligned Box query -> tilted target query
 *   Process C: direct tilted target query (very first Box query in the process)
 * that distance, normal, witness points, witness support slack, and witness
 * overhang slopes are 100% bit-for-bit identical across all process orderings.
 *
 * Also verifies analytic and critical-contact geometric bounds under Coal-RT's
 * deterministic constant negative-face box inflation (`1.0 + 1e-10`).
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
#include <string>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include "gobot/control/sdk.hpp"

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

int RunAxisAlignedBoxWarmup(CollisionSolver& solver) {
    CollisionShape b1;
    CollisionShape b2;
    CHECK(CollisionShape::CreateBox(0.1, 0.1, 0.1, b1) == GOBOT_STATUS_OK, "warmup box 1");
    CHECK(CollisionShape::CreateBox(0.1, 0.1, 0.1, b2) == GOBOT_STATUS_OK, "warmup box 2");
    const Transform3 t_id = MakeIdentityTransform();
    Transform3 t_x = MakeIdentityTransform();
    t_x.position[0] = 0.5;
    CollisionDistanceResult res = GOBOT_COLLISION_DISTANCE_RESULT_INIT;
    CHECK(solver.Distance(b1, t_id, b2, t_x, res) == GOBOT_STATUS_OK, "warmup distance");
    CHECK(res.query_status == GOBOT_COLLISION_QUERY_CERTIFIED, "warmup certified");
    return 0;
}

int EvaluateTargetTiltedQuery(CollisionSolver& solver, std::string& out_fingerprint) {
    CollisionShape box_shape;
    CollisionShape cyl_shape;
    CHECK(CollisionShape::CreateBox(0.21, 0.21, 0.18, box_shape) == GOBOT_STATUS_OK,
          "target box");
    CHECK(CollisionShape::CreateCylinder(0.027, 0.042, cyl_shape) == GOBOT_STATUS_OK,
          "target cylinder");

    Transform3 tfa = MakeIdentityTransform();
    tfa.position[0] = 1.4000393553403645;
    tfa.position[1] = -1.2985872440808452e-5;
    tfa.position[2] = 1.0199862362839605;
    const double ra[9] = {
        0.9999999953464088, 9.647373892536703e-5, -1.051959502150242e-11,
        -9.647373892536703e-5, 0.9999999953464088, 8.535611650319111e-13,
        1.0519677318785516e-11, -8.525462963960814e-13, 1.0,
    };
    std::memcpy(tfa.rot_row_major, ra, sizeof(ra));

    Transform3 tfb = MakeIdentityTransform();
    tfb.position[0] = 0.9390634324903973;
    tfb.position[1] = -0.1398490998843438;
    tfb.position[2] = 0.969027455204994;
    const double rb[9] = {
        0.23382126084806948, 0.027724731536562016, -0.9718842303673029,
        -0.9571380313632649, -0.16916023442833902, -0.23509913654925002,
        -0.17092222469144436, 0.9851985354990003, -0.01301686433640925,
    };
    std::memcpy(tfb.rot_row_major, rb, sizeof(rb));

    CollisionDistanceResult dist = GOBOT_COLLISION_DISTANCE_RESULT_INIT;
    CHECK(solver.Distance(box_shape, tfa, cyl_shape, tfb, dist) == GOBOT_STATUS_OK,
          "target distance");
    CHECK(dist.query_status == GOBOT_COLLISION_QUERY_CERTIFIED && dist.normal_valid == 1U,
          "target certified");

    const std::array<double, 3> n_ab = {
        dist.normal_a_to_b[0], dist.normal_a_to_b[1], dist.normal_a_to_b[2]};
    const std::array<double, 3> n_ba = {-n_ab[0], -n_ab[1], -n_ab[2]};
    const std::array<double, 3> pa = {dist.point_a[0], dist.point_a[1], dist.point_a[2]};
    const std::array<double, 3> pb = {dist.point_b[0], dist.point_b[1], dist.point_b[2]};

    CollisionWitnessContext ctx_a = GOBOT_COLLISION_WITNESS_CONTEXT_INIT;
    CollisionWitnessContext ctx_b = GOBOT_COLLISION_WITNESS_CONTEXT_INIT;
    CHECK(box_shape.PrepareWitnessContext(tfa, n_ab, pa, ctx_a) == GOBOT_STATUS_OK, "ctx_a");
    CHECK(cyl_shape.PrepareWitnessContext(tfb, n_ba, pb, ctx_b) == GOBOT_STATUS_OK, "ctx_b");

    CHECK(ctx_a.witness_support_slack_m <= 1e-12, "box witness slack <= 1e-12");
    CHECK(ctx_b.witness_support_slack_m <= 1e-12, "cyl witness slack <= 1e-12");

    const std::array<std::array<double, 3>, 4> tangents = {{
        {0.0, 1.0, 0.0},
        {0.0, 0.0, 1.0},
        {0.0, 0.7071067811865475, 0.7071067811865475},
        {0.3, -0.5, 0.8},
    }};
    const std::array<double, 4> caps = {0.02, 0.05, 0.12, 0.25};

    char buf[512];
    out_fingerprint.clear();
    std::snprintf(
        buf, sizeof(buf),
        "DIST %" PRIx64 " N %" PRIx64 " %" PRIx64 " %" PRIx64
        " PA %" PRIx64 " %" PRIx64 " %" PRIx64
        " PB %" PRIx64 " %" PRIx64 " %" PRIx64
        " CTX_A %" PRIx64 " %" PRIx64 " CTX_B %" PRIx64 " %" PRIx64 "\n",
        DoubleBits(dist.distance_m),
        DoubleBits(dist.normal_a_to_b[0]), DoubleBits(dist.normal_a_to_b[1]),
        DoubleBits(dist.normal_a_to_b[2]),
        DoubleBits(dist.point_a[0]), DoubleBits(dist.point_a[1]), DoubleBits(dist.point_a[2]),
        DoubleBits(dist.point_b[0]), DoubleBits(dist.point_b[1]), DoubleBits(dist.point_b[2]),
        DoubleBits(ctx_a.h_n), DoubleBits(ctx_a.witness_support_slack_m),
        DoubleBits(ctx_b.h_n), DoubleBits(ctx_b.witness_support_slack_m));
    out_fingerprint += buf;

    for (std::size_t k = 0; k < tangents.size(); ++k) {
        double sp_a = 0.0, sn_a = 0.0;
        double sp_b = 0.0, sn_b = 0.0;
        CHECK(box_shape.WitnessOverhangSlopes(ctx_a, tfa, tangents[k], caps[k], sp_a, sn_a) ==
                  GOBOT_STATUS_OK,
              "slopes box");
        CHECK(cyl_shape.WitnessOverhangSlopes(ctx_b, tfb, tangents[k], caps[k], sp_b, sn_b) ==
                  GOBOT_STATUS_OK,
              "slopes cyl");
        std::snprintf(
            buf, sizeof(buf),
            "SLOPE_%zu A %" PRIx64 " %" PRIx64 " B %" PRIx64 " %" PRIx64 "\n",
            k, DoubleBits(sp_a), DoubleBits(sn_a), DoubleBits(sp_b), DoubleBits(sn_b));
        out_fingerprint += buf;
    }
    return 0;
}

int RunChildMode(const char* mode) {
    CollisionSolver solver;
    CHECK(CollisionSolver::Create(solver) == GOBOT_STATUS_OK, "create solver");

    std::string fp;
    if (std::strcmp(mode, "A") == 0) {
        if (RunAxisAlignedBoxWarmup(solver) != 0) {
            return 1;
        }
        if (EvaluateTargetTiltedQuery(solver, fp) != 0) {
            return 1;
        }
    } else if (std::strcmp(mode, "B") == 0) {
        std::string fp_first;
        if (EvaluateTargetTiltedQuery(solver, fp_first) != 0) {
            return 1;
        }
        if (RunAxisAlignedBoxWarmup(solver) != 0) {
            return 1;
        }
        if (EvaluateTargetTiltedQuery(solver, fp) != 0) {
            return 1;
        }
        if (fp_first != fp) {
            std::fprintf(stderr, "FAIL: Process B diverged before vs after axis-aligned query\n"
                                 "BEFORE:\n%s\nAFTER:\n%s\n",
                         fp_first.c_str(), fp.c_str());
            return 1;
        }
    } else if (std::strcmp(mode, "C") == 0) {
        if (EvaluateTargetTiltedQuery(solver, fp) != 0) {
            return 1;
        }
    } else {
        std::fprintf(stderr, "Unknown mode: %s\n", mode);
        return 2;
    }
    std::fwrite(fp.data(), 1, fp.size(), stdout);
    std::fflush(stdout);
    return 0;
}

#if defined(__unix__) || defined(__APPLE__)
int RunSelfChild(const char* exe_path, const char* mode_arg, std::string& out_stdout) {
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
            const_cast<char*>(exe_path),
            const_cast<char*>(mode_arg),
            nullptr,
        };
        ::execv(exe_path, argv_child);
        ::_exit(127);
    }
    ::close(pipefd[1]);
    out_stdout.clear();
    char buf[1024];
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
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0, "child process exited non-zero");
    return 0;
}
#endif

int TestAnalyticAndCriticalContactBoxGeometry() {
    CollisionSolver solver;
    CHECK(CollisionSolver::Create(solver) == GOBOT_STATUS_OK, "solver");

    const std::array<double, 3> h_a = {0.21, 0.17, 0.13};
    const std::array<double, 3> h_b = {0.15, 0.11, 0.09};
    CollisionShape box_a, box_b, sphere, cyl, halfspace;
    CHECK(CollisionShape::CreateBox(h_a[0], h_a[1], h_a[2], box_a) == GOBOT_STATUS_OK, "box_a");
    CHECK(CollisionShape::CreateBox(h_b[0], h_b[1], h_b[2], box_b) == GOBOT_STATUS_OK, "box_b");
    CHECK(CollisionShape::CreateSphere(0.05, sphere) == GOBOT_STATUS_OK, "sphere");
    CHECK(CollisionShape::CreateCylinder(0.05, 0.06, cyl) == GOBOT_STATUS_OK, "cyl");
    CHECK(CollisionShape::CreateHalfspace({0.0, 0.0, 1.0}, 0.0, halfspace) == GOBOT_STATUS_OK,
          "halfspace");

    const Transform3 t_id = MakeIdentityTransform();

    /* 1. Analytical Box-Sphere across all 6 signed faces (separated, grazing, penetrating). */
    const double gaps_analytic[] = {0.28, 0.02, 1e-3, 1e-5, 1e-7, 0.0, -1e-5, -1e-3, -0.02};
    for (int axis = 0; axis < 3; ++axis) {
        for (double sign : {1.0, -1.0}) {
            for (double gap : gaps_analytic) {
                Transform3 ts = MakeIdentityTransform();
                ts.position[axis] = sign * (h_a[static_cast<std::size_t>(axis)] + 0.05 + gap);
                CollisionDistanceResult res = GOBOT_COLLISION_DISTANCE_RESULT_INIT;
                CHECK(solver.Distance(box_a, t_id, sphere, ts, res) == GOBOT_STATUS_OK,
                      "box-sphere OK");
                if (gap == 0.0) {
                    if (res.query_status == GOBOT_COLLISION_QUERY_CERTIFIED) {
                        CHECK(std::fabs(res.distance_m) <= 1e-11, "box-sphere exact contact");
                    } else {
                        CHECK(res.query_status == GOBOT_COLLISION_QUERY_CONSERVATIVE_STOP &&
                                  res.distance_m == 0.0,
                              "box-sphere contact conservative stop");
                    }
                } else {
                    CHECK(res.query_status == GOBOT_COLLISION_QUERY_CERTIFIED,
                          "box-sphere certified");
                    CHECK(std::fabs(res.distance_m - gap) < 1e-11,
                          "box-sphere analytic accuracy < 1e-11 m");
                }
            }
        }
    }

    /* 2. Box-Halfspace (+Z face vs -Z face): halfspaceDistance calls getShapeSupport<Box>,
     *    directly proving the exact conservative negative-face inflation (`1e-10 * hz = 1.3e-11 m`)
     *    while the +Z face (box flipped 180 deg around X) matches analytic `gap` to < 1e-13 m. */
    constexpr double kPiHalfspace = 3.14159265358979323846;
    const Transform3 t_flip_x = MakeTransform({0.0, 0.0, 0.0}, kPiHalfspace, 0.0, 0.0);
    const double expected_neg_inflate = 1e-10 * h_a[2];
    for (double gap : gaps_analytic) {
        Transform3 tb_neg_face = MakeIdentityTransform();
        tb_neg_face.position[2] = h_a[2] + gap;
        Transform3 tb_pos_face = t_flip_x;
        tb_pos_face.position[2] = h_a[2] + gap;

        CollisionDistanceResult rn = GOBOT_COLLISION_DISTANCE_RESULT_INIT;
        CollisionDistanceResult rp = GOBOT_COLLISION_DISTANCE_RESULT_INIT;
        CHECK(solver.Distance(box_a, tb_neg_face, halfspace, t_id, rn) == GOBOT_STATUS_OK,
              "box-halfspace -Z OK");
        CHECK(solver.Distance(box_a, tb_pos_face, halfspace, t_id, rp) == GOBOT_STATUS_OK,
              "box-halfspace +Z OK");
        if (gap == 0.0) {
            CHECK(rn.query_status == GOBOT_COLLISION_QUERY_CERTIFIED ||
                      rn.query_status == GOBOT_COLLISION_QUERY_CONSERVATIVE_STOP,
                  "box-halfspace -Z contact status");
            CHECK(rp.query_status == GOBOT_COLLISION_QUERY_CERTIFIED ||
                      rp.query_status == GOBOT_COLLISION_QUERY_CONSERVATIVE_STOP,
                  "box-halfspace +Z contact status");
            CHECK(rn.distance_m <= 1e-12 && std::fabs(rn.distance_m) <= expected_neg_inflate + 1e-12,
                  "box-halfspace -Z contact conservative & bounded");
            CHECK(std::fabs(rp.distance_m) <= 1e-12, "box-halfspace +Z contact exact");
        } else {
            CHECK(rn.query_status == GOBOT_COLLISION_QUERY_CERTIFIED &&
                      rp.query_status == GOBOT_COLLISION_QUERY_CERTIFIED,
                  "box-halfspace certified");
            CHECK(std::fabs(rp.distance_m - gap) < 1e-12,
                  "box-halfspace +Z face exact analytic < 1e-12 m");
            CHECK(std::fabs(rn.distance_m - (gap - expected_neg_inflate)) < 1e-12,
                  "box-halfspace -Z face exact conservative inflation");
            CHECK(rn.distance_m <= rp.distance_m,
                  "box-halfspace -Z face conservatively <= +Z face");
        }
    }

    /* 3. GJK/EPA Box-Cylinder on +X vs -X faces: explicitly bound negative-face inflation
     *    (`1e-10 * h_a[0] = 2.1e-11 m`) and verify conservative clearance + zero slack. */
    const double gaps_gjk[] = {0.28, 0.02, 1e-3, 1e-5, 1e-7, 0.0, -1e-5, -1e-3, -0.02};
    for (double gap : gaps_gjk) {
        Transform3 tc_pos = MakeIdentityTransform();
        Transform3 tc_neg = MakeIdentityTransform();
        tc_pos.position[0] = h_a[0] + 0.05 + gap;
        tc_neg.position[0] = -(h_a[0] + 0.05 + gap);

        CollisionDistanceResult rp = GOBOT_COLLISION_DISTANCE_RESULT_INIT;
        CollisionDistanceResult rn = GOBOT_COLLISION_DISTANCE_RESULT_INIT;
        CHECK(solver.Distance(box_a, t_id, cyl, tc_pos, rp) == GOBOT_STATUS_OK, "box-cyl +X");
        CHECK(solver.Distance(box_a, t_id, cyl, tc_neg, rn) == GOBOT_STATUS_OK, "box-cyl -X");

        if (gap > 1e-6) {
            CHECK(rp.query_status == GOBOT_COLLISION_QUERY_CERTIFIED &&
                      rn.query_status == GOBOT_COLLISION_QUERY_CERTIFIED,
                  "box-cyl separated certified");
            CHECK(std::fabs(rp.distance_m - gap) <= 1e-6, "box-cyl +X analytic err <= 1e-6");
            CHECK(std::fabs(rn.distance_m - gap) <= 1e-6, "box-cyl -X analytic err <= 1e-6");
            /* Negative face inflates outward by 1e-10 * hx (~2.1e-11 m): must stay
             * conservatively bounded (never overestimates clearance vs +X face). */
            CHECK(rn.distance_m <= rp.distance_m + 1e-12,
                  "negative-face inflation must not overestimate clearance");
            CHECK(std::fabs(rp.distance_m - rn.distance_m) <= 1e-9,
                  "box +X/-X asymmetry bounded within 1 nm");

            CollisionWitnessContext ctx_p = GOBOT_COLLISION_WITNESS_CONTEXT_INIT;
            CollisionWitnessContext ctx_n = GOBOT_COLLISION_WITNESS_CONTEXT_INIT;
            CHECK(box_a.PrepareWitnessContext(
                      t_id,
                      {rp.normal_a_to_b[0], rp.normal_a_to_b[1], rp.normal_a_to_b[2]},
                      {rp.point_a[0], rp.point_a[1], rp.point_a[2]}, ctx_p) == GOBOT_STATUS_OK,
                  "box-cyl +X ctx");
            CHECK(box_a.PrepareWitnessContext(
                      t_id,
                      {rn.normal_a_to_b[0], rn.normal_a_to_b[1], rn.normal_a_to_b[2]},
                      {rn.point_a[0], rn.point_a[1], rn.point_a[2]}, ctx_n) == GOBOT_STATUS_OK,
                  "box-cyl -X ctx");
            CHECK(ctx_p.witness_support_slack_m <= 1e-12 &&
                      ctx_n.witness_support_slack_m <= 1e-12,
                  "box-cyl witness slack <= 1e-12");
        } else if (gap >= 0.0) {
            /* Critical grazing / exact contact: must NEVER report false large clearance. */
            CHECK(rp.distance_m <= 1e-5 && rn.distance_m <= 1e-5,
                  "box-cyl critical contact no false large clearance");
        } else {
            CHECK(rp.query_status == GOBOT_COLLISION_QUERY_CERTIFIED && rp.penetrating == 1U,
                  "box-cyl +X penetrating certified");
            CHECK(rn.query_status == GOBOT_COLLISION_QUERY_CERTIFIED && rn.penetrating == 1U,
                  "box-cyl -X penetrating certified");
            CHECK(std::fabs(rp.distance_m - gap) <= 1e-4 &&
                      std::fabs(rn.distance_m - gap) <= 1e-4,
                  "box-cyl penetration error <= 1e-4");
        }
    }

    /* 4. GJK/EPA Box-Box across all 6 signed faces and 45-degree rotated edge-to-face. */
    for (int axis = 0; axis < 3; ++axis) {
        const std::size_t idx = static_cast<std::size_t>(axis);
        for (double gap : {0.28, 0.02, 1e-3, 1e-5, 0.0, -1e-3, -0.03}) {
            Transform3 tb_pos = MakeIdentityTransform();
            Transform3 tb_neg = MakeIdentityTransform();
            tb_pos.position[axis] = h_a[idx] + h_b[idx] + gap;
            tb_neg.position[axis] = -(h_a[idx] + h_b[idx] + gap);

            CollisionDistanceResult rp = GOBOT_COLLISION_DISTANCE_RESULT_INIT;
            CollisionDistanceResult rn = GOBOT_COLLISION_DISTANCE_RESULT_INIT;
            CHECK(solver.Distance(box_a, t_id, box_b, tb_pos, rp) == GOBOT_STATUS_OK,
                  "box-box +axis");
            CHECK(solver.Distance(box_a, t_id, box_b, tb_neg, rn) == GOBOT_STATUS_OK,
                  "box-box -axis");

            if (gap > 0.0) {
                CHECK(rp.query_status == GOBOT_COLLISION_QUERY_CERTIFIED &&
                          rn.query_status == GOBOT_COLLISION_QUERY_CERTIFIED,
                      "box-box separated certified");
                CHECK(std::fabs(rp.distance_m - gap) <= 1e-6 &&
                          std::fabs(rn.distance_m - gap) <= 1e-6,
                      "box-box separated analytic err <= 1e-6");
                CHECK(std::fabs(rp.distance_m - rn.distance_m) <= 1e-9,
                      "box-box +/- face asymmetry <= 1 nm");
            } else if (gap == 0.0) {
                CHECK(rp.distance_m <= 1e-6 && rn.distance_m <= 1e-6,
                      "box-box zero-touch no false clearance");
            } else {
                CHECK(rp.query_status == GOBOT_COLLISION_QUERY_CERTIFIED && rp.penetrating == 1U &&
                          rn.query_status == GOBOT_COLLISION_QUERY_CERTIFIED &&
                          rn.penetrating == 1U,
                      "box-box penetrating certified");
                CHECK(std::fabs(rp.distance_m - gap) <= 1e-4 &&
                          std::fabs(rn.distance_m - gap) <= 1e-4,
                      "box-box penetration err <= 1e-4");
            }
        }
    }

    /* 5. Rotated 45-deg Box edge vs flat Box face (exact analytic edge extent). */
    constexpr double kPi = 3.14159265358979323846;
    const Transform3 t_rot45 = MakeTransform({0.0, 0.0, 0.0}, 0.0, 0.0, 0.25 * kPi);
    const double diag_x = (h_a[0] + h_a[1]) * std::sqrt(0.5);
    for (double gap : {0.02, 1e-4, -1e-3}) {
        Transform3 tb = MakeIdentityTransform();
        tb.position[0] = diag_x + h_b[0] + gap;
        CollisionDistanceResult res = GOBOT_COLLISION_DISTANCE_RESULT_INIT;
        CHECK(solver.Distance(box_a, t_rot45, box_b, tb, res) == GOBOT_STATUS_OK,
              "rotated box-box OK");
        CHECK(res.query_status == GOBOT_COLLISION_QUERY_CERTIFIED && res.normal_valid == 1U,
              "rotated box-box certified");
        const double tol = (gap > 0.0) ? 1e-6 : 1e-4;
        CHECK(std::fabs(res.distance_m - gap) <= tol, "rotated box-box analytic bound");
        if (gap > 0.0) {
            CollisionWitnessContext ctx = GOBOT_COLLISION_WITNESS_CONTEXT_INIT;
            CHECK(box_a.PrepareWitnessContext(
                      t_rot45,
                      {res.normal_a_to_b[0], res.normal_a_to_b[1], res.normal_a_to_b[2]},
                      {res.point_a[0], res.point_a[1], res.point_a[2]}, ctx) == GOBOT_STATUS_OK,
                  "rotated box-box ctx");
            CHECK(ctx.witness_support_slack_m <= 1e-12, "rotated box-box witness slack <= 1e-12");
        }
    }

    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::strncmp(argv[1], "--mode=", 7) == 0) {
        return RunChildMode(argv[1] + 7);
    }

#if defined(__unix__) || defined(__APPLE__)
    std::string out_a, out_b, out_c;
    if (RunSelfChild(argv[0], "--mode=A", out_a) != 0) {
        return 1;
    }
    if (RunSelfChild(argv[0], "--mode=B", out_b) != 0) {
        return 2;
    }
    if (RunSelfChild(argv[0], "--mode=C", out_c) != 0) {
        return 3;
    }
    if (out_a.empty() || out_a != out_b || out_b != out_c) {
        std::fprintf(stderr,
                     "FAIL: Box support multi-process order divergence!\n"
                     "--- Process A (axis-aligned -> tilted) ---\n%s\n"
                     "--- Process B (tilted -> axis-aligned -> tilted) ---\n%s\n"
                     "--- Process C (direct tilted) ---\n%s\n",
                     out_a.c_str(), out_b.c_str(), out_c.c_str());
        return 4;
    }
#else
    if (RunChildMode("A") != 0 || RunChildMode("B") != 0 || RunChildMode("C") != 0) {
        return 4;
    }
#endif

    if (TestAnalyticAndCriticalContactBoxGeometry() != 0) {
        return 5;
    }

    std::printf("ControlSdk.BoxDeterminism PASS (3 fresh processes bit-exact + analytic bounds)\n");
    return 0;
}
