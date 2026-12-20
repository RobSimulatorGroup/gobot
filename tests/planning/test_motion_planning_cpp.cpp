#include "planning_online.hpp"
#include "planning_planner.hpp"
#include "planning_qp.hpp"
#include "planning_scurve.hpp"
#include "planning_shapes.hpp"
#include "planning_spline.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <memory>
#include <thread>
#include <vector>

namespace gp = gobot::planning;

namespace {

// Build a simple 2-DOF revolute planar arm (L1 = 0.5 m, L2 = 0.5 m) with a sphere tip
// and an optional world box obstacle — 100% pure C++, zero Python dependency.
std::shared_ptr<gp::PlanningWorld> make_planar_arm_world() {
    auto world = std::make_shared<gp::PlanningWorld>();

    // Bodies: 0=base, 1=link1 (rot Z at base), 2=link2 (rot Z at x=0.5), 3=tip (fixed at x=0.5)
    std::vector<int> parent = {-1, 0, 1, 2};
    std::vector<int> kinds = {4, 1, 1, 0};
    std::vector<int> joint_idx = {-1, 0, 1, -1};

    const gp::Mat3 I3 = gp::Mat3::Identity();
    std::vector<gp::Mat3> a_rot(4, I3), b_rot(4, I3);
    std::vector<gp::Vec3> a_pos = {
        gp::Vec3::Zero(),
        gp::Vec3::Zero(),
        gp::Vec3(0.5, 0.0, 0.0),
        gp::Vec3(0.5, 0.0, 0.0),
    };
    std::vector<gp::Vec3> b_pos(4, gp::Vec3::Zero());
    std::vector<gp::Vec3> axes = {
        gp::Vec3::UnitX(),
        gp::Vec3::UnitZ(),
        gp::Vec3::UnitZ(),
        gp::Vec3::UnitX(),
    };
    std::vector<gp::KinematicsModel::Branch> branches = {
        {"arm", 0, gp::Vec3::Zero(), I3},
    };
    std::vector<std::string> body_names = {"arm::base", "arm::link1", "arm::link2", "arm::tip"};
    std::vector<std::string> joint_names = {"arm::j1", "arm::j2"};
    Eigen::VectorXd lower(2), upper(2), vel(2), acc(2), init_q(2);
    lower << -M_PI, -M_PI;
    upper << M_PI, M_PI;
    vel << 2.0, 2.0;
    acc << 6.0, 6.0;
    init_q << 0.0, 0.0;

    std::unordered_map<std::string, int> link_index = {
        {"arm::base", 0}, {"arm::link1", 1}, {"arm::link2", 2}, {"arm::tip", 3},
    };
    world->init_kinematics(parent, kinds, joint_idx, a_rot, a_pos, b_rot, b_pos, axes,
                           branches, body_names, joint_names, lower, upper, vel, acc, init_q, link_index);

    auto tip_shape = std::make_shared<gp::CollisionShape>();
    tip_shape->label = "tip_sphere";
    tip_shape->kind = 2;
    tip_shape->radius = 0.04;
    tip_shape->convex = std::make_shared<coal::Sphere>(0.04);
    tip_shape->finalize_bounds();

    gp::WorldShape tip_ws;
    tip_ws.name = "arm/tip/sphere";
    tip_ws.link_key = "arm::tip";
    tip_ws.body_id = 3;
    tip_ws.local_frame.setZero();
    tip_ws.local_frame.leftCols<3>() = I3;
    tip_ws.shape = tip_shape;
    world->add_shape(tip_ws);

    return world;
}

void add_box_obstacle(gp::PlanningWorld& world, const std::string& name,
                      const gp::Vec3& size, const gp::Vec3& pos) {
    auto sh = std::make_shared<gp::CollisionShape>();
    sh->label = name;
    sh->kind = 1;
    sh->box_half_size = size * 0.5;
    sh->convex = std::make_shared<coal::Box>(size);
    sh->finalize_bounds();

    gp::WorldShape ws;
    ws.name = name;
    ws.link_key = "::" + name;
    ws.body_id = -1;
    ws.local_frame.setZero();
    ws.local_frame.leftCols<3>() = gp::Mat3::Identity();
    ws.local_frame.col(3) = pos;
    ws.shape = sh;
    world.add_shape(ws);
}

}  // namespace

TEST(MotionPlanningCpp, StandalonePlanAndHermiteBounds) {
    auto world = make_planar_arm_world();
    add_box_obstacle(*world, "pillar", gp::Vec3(0.16, 0.16, 0.30), gp::Vec3(0.70, 0.45, 0.0));

    gp::MotionPlannerNative planner(world);
    gp::MotionPlanRequestNative req;
    req.start_q = (Eigen::VectorXd(2) << 0.0, 0.0).finished();
    req.goal_qs = {(Eigen::VectorXd(2) << 1.4, 0.0).finished()};
    req.config.waypoints = 12;
    req.config.margin = 0.005;
    req.config.has_world_margin = true;
    req.config.world_margin = 0.015;
    req.config.collision_substeps = 6;
    req.config.stop_at_endpoints = true;

    const auto res = planner.plan(req);
    ASSERT_TRUE(res.success) << res.reason;
    EXPECT_GT(res.trajectory.duration(), 0.0);

    auto snap = world->snapshot();
    const auto bchk = gp::check_trajectory_bounds(
        res.trajectory, snap->kin.velocity_limit(), snap->kin.acceleration_limit(), true, true, 1e-5);
    EXPECT_TRUE(bchk.ok) << bchk.reason;

    // Verify continuous Hermite CCD passes on the returned trajectory.
    std::vector<double> samples, frames;
    res.trajectory.sample_segments(12, samples);
    const int64_t S = static_cast<int64_t>(samples.size() / 2);
    frames.resize(static_cast<size_t>(S * snap->shapes.size() * 12));
    snap->compute_frames(samples.data(), S, frames.data());
    const Eigen::VectorXd margins = snap->pair_margins(0.005, 0.015);
    auto hit = snap->first_violation_continuous(
        res.trajectory.positions.data(), res.trajectory.num_waypoints(), 12,
        frames.data(), margins.data(), false, 5e-4,
        res.trajectory.times.data(), res.trajectory.velocities.data());
    EXPECT_FALSE(hit.has_value());
}

TEST(MotionPlanningCpp, KinematicChainCCDCatchesCurvedArcObstacle) {
    // 180-degree revolute sweep of tip at radius 1.0 m:
    // Start q0 = (0, 0) -> tip at (+1, 0), Goal q1 = (pi, 0) -> tip at (-1, 0).
    // Straight-line chord displacement of tip in 3D is 2.0 m, while curved arc passes through (0, +1.0)!
    // Place a small obstacle at (0.0, 1.0, 0.0): endpoints are > 1.3 m away, yet the revolute arc hits it dead-on!
    auto world = make_planar_arm_world();
    add_box_obstacle(*world, "arc_post", gp::Vec3(0.08, 0.08, 0.30), gp::Vec3(0.0, 1.0, 0.0));
    auto snap = world->snapshot();

    gp::RowMatrixXd q_path(2, 2);
    q_path << 0.0, 0.0,
              M_PI, 0.0;
    std::vector<double> frames(static_cast<size_t>(2 * snap->shapes.size() * 12));
    snap->compute_frames(q_path.data(), 2, frames.data());
    const Eigen::VectorXd margins = snap->pair_margins(0.005, 0.01);

    // At substeps=1, discrete endpoint check sees zero collision.
    std::vector<int64_t> rows, pids;
    snap->screen_aabbs(frames.data(), 2, margins.data(), false, 1, rows, pids);
    EXPECT_FALSE(snap->first_violation_indexed(frames.data(), 2, rows.data(), pids.data(),
                                               static_cast<int64_t>(rows.size()), margins.data(), false).has_value());

    // Kinematic-chain Lipschitz CCD must catch the curved-arc collision at u ~ 0.5!
    auto ccd = snap->first_violation_continuous(q_path.data(), 2, 1, frames.data(), margins.data(), false, 5e-4);
    ASSERT_TRUE(ccd.has_value());
    EXPECT_EQ(ccd->seg, 0);
    EXPECT_GT(ccd->u, 0.35);
    EXPECT_LT(ccd->u, 0.65);
    EXPECT_LT(ccd->distance, 0.01);
}

TEST(MotionPlanningCpp, ConcurrentWorldMutationDuringPlanningIsThreadSafe) {
    auto world = make_planar_arm_world();
    // Place moving box well inside the 1.0 m reach envelope so all oscillation phases are cleanly feasible.
    add_box_obstacle(*world, "moving_box", gp::Vec3(0.14, 0.14, 0.30), gp::Vec3(0.50, 0.50, 0.0));
    gp::MotionPlannerNative planner(world);

    std::atomic<bool> stop{false};
    std::atomic<int> mutations{0};
    std::thread mutator([&] {
        int step = 0;
        while (!stop.load(std::memory_order_relaxed)) {
            gp::Frame f = gp::Frame::Zero();
            f.leftCols<3>() = gp::Mat3::Identity();
            f.col(3) = gp::Vec3(0.50, 0.45 + 0.15 * std::sin(0.1 * step), 0.0);
            world->update_obstacle_pose("moving_box", f);
            if ((step % 5) == 0) {
                const std::string tmp = "temp_obs";
                add_box_obstacle(*world, tmp, gp::Vec3(0.05, 0.05, 0.05), gp::Vec3(-0.8, -0.8, 0.0));
                world->remove_obstacle(tmp);
            }
            ++step;
            ++mutations;
        }
    });

    gp::MotionPlanRequestNative req;
    req.start_q = (Eigen::VectorXd(2) << 0.0, 0.35).finished();
    req.goal_qs = {(Eigen::VectorXd(2) << 1.2, 0.35).finished()};
    req.config.waypoints = 12;
    req.config.margin = 0.005;
    req.config.has_world_margin = true;
    req.config.world_margin = 0.01;
    req.config.collision_substeps = 6;

    std::vector<gp::MotionPlanRequestNative> batch(8, req);
    for (int iter = 0; iter < 5; ++iter) {
        auto out = planner.plan_batch(batch, 8);
        ASSERT_EQ(out.size(), batch.size());
        for (const auto& r : out) {
            EXPECT_TRUE(r.success) << r.reason;
        }
    }
    stop.store(true, std::memory_order_relaxed);
    mutator.join();
    EXPECT_GT(mutations.load(), 0);
}

TEST(MotionPlanningCpp, RevolutePlusUnboundedPrismaticHermiteCCDCatchesMidSegmentExtension) {
    // 2-DOF robot: Joint 0 = revolute Z (unbounded), Joint 1 = prismatic X (unbounded).
    // Link 2 carries a 5 cm sphere at local origin.
    auto world = std::make_shared<gp::PlanningWorld>();
    std::vector<int> parent = {-1, 0, 1};
    std::vector<int> kinds = {4, 1, 3};  // root base, revolute, prismatic
    std::vector<int> joint_idx = {-1, 0, 1};
    std::vector<gp::Mat3> a_rot(3, gp::Mat3::Identity()), b_rot(3, gp::Mat3::Identity());
    std::vector<gp::Vec3> a_pos(3, gp::Vec3::Zero()), b_pos(3, gp::Vec3::Zero());
    std::vector<gp::Vec3> axes = {gp::Vec3::UnitX(), gp::Vec3::UnitZ(), gp::Vec3::UnitX()};
    std::vector<gp::KinematicsModel::Branch> branches = {{"arm", 0, gp::Vec3::Zero(), gp::Mat3::Identity()}};
    std::vector<std::string> body_names = {"base", "link1", "tip"};
    std::vector<std::string> joint_names = {"j_rev", "j_pris"};
    const double inf = std::numeric_limits<double>::infinity();
    Eigen::VectorXd lower(2), upper(2), vel(2), acc(2), init_q(2);
    lower << -inf, -inf;
    upper << inf, inf;
    vel << 10.0, 10.0;
    acc << 50.0, 50.0;
    init_q << 0.0, 0.0;
    std::unordered_map<std::string, int> link_index = {{"arm::base", 0}, {"arm::link1", 1}, {"arm::tip", 2}};
    world->init_kinematics(parent, kinds, joint_idx, a_rot, a_pos, b_rot, b_pos, axes, branches,
                           body_names, joint_names, lower, upper, vel, acc, init_q, link_index);

    auto tip_shape = std::make_shared<gp::CollisionShape>();
    tip_shape->label = "tip_ball";
    tip_shape->kind = 2;
    tip_shape->radius = 0.05;
    tip_shape->convex = std::make_shared<coal::Sphere>(0.05);
    tip_shape->finalize_bounds();

    gp::WorldShape tip;
    tip.name = "tip_ball";
    tip.link_key = "arm::tip";
    tip.body_id = 2;
    tip.local_frame.setZero();
    tip.local_frame.leftCols<3>() = gp::Mat3::Identity();
    tip.shape = tip_shape;
    world->add_shape(std::move(tip));

    // At u = 0.5: q_rev = pi/2, q_pris = 1.0 m -> tip center at (0, 1.0, 0), radius 0.05.
    // Box centered at (0, 1.06, 0) with size (0.04, 0.04, 0.20) -> y in [1.04, 1.08] -> 10 mm penetration!
    add_box_obstacle(*world, "post", gp::Vec3(0.04, 0.04, 0.20), gp::Vec3(0.0, 1.06, 0.0));
    auto snap = world->snapshot();

    gp::RowMatrixXd q_wp(2, 2), v_wp(2, 2);
    q_wp << 0.0, 0.0,
            M_PI, 0.0;
    v_wp << 0.0, 4.0,
            0.0, -4.0;
    const double times[2] = {0.0, 1.0};

    // Must catch the 10 mm mid-segment Hermite penetration for every collision_substeps value!
    for (int substeps : {1, 2, 4, 8, 16, 24}) {
        const int64_t S = substeps + 1;
        gp::RowMatrixXd samples(S, 2);
        for (int s = 0; s < S; ++s) {
            const double u = static_cast<double>(s) / static_cast<double>(substeps);
            const double u2 = u * u, u3 = u2 * u;
            const double h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
            const double h10 = u3 - 2.0 * u2 + u;
            const double h01 = -2.0 * u3 + 3.0 * u2;
            const double h11 = u3 - u2;
            for (int j = 0; j < 2; ++j) {
                samples(s, j) = h00 * q_wp(0, j) + h10 * v_wp(0, j) + h01 * q_wp(1, j) + h11 * v_wp(1, j);
            }
        }
        auto val = snap->validate_trajectory_collision(
            q_wp.data(), 2, samples.data(), S, substeps, 0.0, 0.0, true, 5e-4, times, v_wp.data(), false);
        EXPECT_FALSE(val.valid) << "Missed 10 mm Hermite prismatic+revolute collision at substeps=" << substeps;
    }
}

TEST(MotionPlanningCpp, AtomicSyncBatchPublishesSingleSnapshotAndIsExceptionSafe) {
    auto world = make_planar_arm_world();
    constexpr int N_OBS = 32;
    for (int i = 0; i < N_OBS; ++i) {
        add_box_obstacle(*world, "box_" + std::to_string(i), gp::Vec3(0.05, 0.05, 0.10),
                         gp::Vec3(0.2 + 0.05 * i, 1.0, 0.0));
    }

    const uint64_t v0 = world->version();
    const uint64_t tv0 = world->topology_version();

    // 1. No-op sync must not publish a new version.
    gp::SyncBatch empty_batch;
    const auto noop = world->apply_sync_batch(empty_batch);
    EXPECT_FALSE(noop.changed);
    EXPECT_EQ(noop.version, v0);
    EXPECT_EQ(noop.topology_version, tv0);
    EXPECT_EQ(world->version(), v0);

    // 2. Move all 32 obstacles + robot base in one atomic batch -> version +1, topology_version +0.
    gp::SyncBatch move_batch;
    move_batch.base_updates.push_back({0, gp::Vec3(0.10, -0.05, 0.0), gp::Mat3::Identity()});
    for (int i = 0; i < N_OBS; ++i) {
        gp::Frame f = gp::Frame::Zero();
        f.leftCols<3>() = gp::Mat3::Identity();
        f.col(3) = gp::Vec3(0.2 + 0.05 * i, -1.0, 0.0);
        move_batch.pose_updates.push_back({"box_" + std::to_string(i), f});
    }
    const auto moved = world->apply_sync_batch(move_batch);
    EXPECT_TRUE(moved.changed);
    EXPECT_EQ(moved.version, v0 + 1);
    EXPECT_EQ(moved.topology_version, tv0);
    EXPECT_EQ(moved.poses_updated, N_OBS);
    EXPECT_EQ(moved.robot_bases_updated, 1);

    // Verify PlanResultNative records the exact world_version used during planning.
    gp::MotionPlannerNative planner(world);
    gp::MotionPlanRequestNative req;
    req.start_q = (Eigen::VectorXd(2) << 0.0, 0.0).finished();
    req.goal_qs = {(Eigen::VectorXd(2) << 0.5, 0.2).finished()};
    req.config.waypoints = 8;
    const auto plan_res = planner.plan(req);
    ASSERT_TRUE(plan_res.success) << plan_res.reason;
    EXPECT_EQ(plan_res.world_version, moved.version);

    // 3. Atomic failure: valid base + pose update combined with invalid remove must throw and leave state untouched.
    gp::SyncBatch bad_batch;
    bad_batch.base_updates.push_back({0, gp::Vec3(9.0, 9.0, 0.0), gp::Mat3::Identity()});
    gp::Frame bad_f = gp::Frame::Zero();
    bad_f.leftCols<3>() = gp::Mat3::Identity();
    bad_f.col(3) = gp::Vec3(5.0, 5.0, 0.0);
    bad_batch.pose_updates.push_back({"box_0", bad_f});
    bad_batch.remove_names.push_back("nonexistent_obstacle");
    EXPECT_THROW(world->apply_sync_batch(bad_batch), std::invalid_argument);
    EXPECT_EQ(world->version(), moved.version);
    EXPECT_EQ(world->topology_version(), moved.topology_version);
    auto snap_after_fail = world->snapshot();
    EXPECT_NEAR(snap_after_fail->shapes[snap_after_fail->shape_index.at("box_0")].local_frame(1, 3), -1.0, 1e-12);

    // 4. Concurrent atomic observation: all 32 obstacles toggle between y=+1.0 and y=-1.0 in lockstep.
    // Readers must NEVER observe a half-updated state where some boxes are at +1 and others at -1!
    std::atomic<bool> stop{false};
    std::thread writer([&] {
        bool sign = false;
        while (!stop.load(std::memory_order_relaxed)) {
            sign = !sign;
            const double y = sign ? 1.0 : -1.0;
            gp::SyncBatch b;
            for (int i = 0; i < N_OBS; ++i) {
                gp::Frame f = gp::Frame::Zero();
                f.leftCols<3>() = gp::Mat3::Identity();
                f.col(3) = gp::Vec3(0.2 + 0.05 * i, y, 0.0);
                b.pose_updates.push_back({"box_" + std::to_string(i), f});
            }
            world->apply_sync_batch(b);
        }
    });
    for (int iter = 0; iter < 500; ++iter) {
        auto s = world->snapshot();
        const double y0 = s->shapes[s->shape_index.at("box_0")].local_frame(1, 3);
        for (int i = 1; i < N_OBS; ++i) {
            const double yi = s->shapes[s->shape_index.at("box_" + std::to_string(i))].local_frame(1, 3);
            ASSERT_DOUBLE_EQ(yi, y0) << "Observed torn half-updated snapshot across obstacles!";
        }
    }
    stop.store(true, std::memory_order_relaxed);
    writer.join();
}

TEST(MotionPlanningCpp, AcmLayeringPreservesUserOverridesAcrossSync) {
    auto world = make_planar_arm_world();
    add_box_obstacle(*world, "obs_a", gp::Vec3(0.10, 0.10, 0.10), gp::Vec3(0.5, 0.0, 0.0));
    ASSERT_EQ(world->num_pairs(), 1);

    // Auto-disable (arm::tip, ::obs_a) -> 0 active pairs.
    world->set_auto_collision_disabled("arm::tip", "::obs_a");
    EXPECT_EQ(world->num_pairs(), 0);

    // User explicitly re-enables (arm::tip, ::obs_a) -> overrides auto ACM -> 1 active pair.
    world->set_collision_enabled("arm::tip", "::obs_a", true);
    EXPECT_EQ(world->num_pairs(), 1);

    // Sync batch adds another obstacle -> user override on obs_a must remain active.
    auto sh_b = std::make_shared<gp::CollisionShape>();
    sh_b->label = "obs_b";
    sh_b->kind = 1;
    sh_b->box_half_size = gp::Vec3(0.05, 0.05, 0.05);
    sh_b->convex = std::make_shared<coal::Box>(gp::Vec3(0.10, 0.10, 0.10));
    sh_b->finalize_bounds();
    gp::WorldShape ws_b;
    ws_b.name = "obs_b";
    ws_b.link_key = "::obs_b";
    ws_b.body_id = -1;
    ws_b.local_frame.setZero();
    ws_b.local_frame.leftCols<3>() = gp::Mat3::Identity();
    ws_b.local_frame.col(3) = gp::Vec3(-0.5, 0.0, 0.0);
    ws_b.shape = sh_b;
    gp::SyncBatch add_b;
    add_b.add_shapes.push_back(ws_b);
    world->apply_sync_batch(add_b);
    EXPECT_EQ(world->num_pairs(), 2);

    // User disables obs_b -> survives subsequent pose sync.
    world->set_collision_enabled("arm::tip", "::obs_b", false);
    EXPECT_EQ(world->num_pairs(), 1);
}

TEST(MotionPlanningCpp, QuinticSplineC2ContinuityGlobalScalingAndBounds) {
    auto world = make_planar_arm_world();
    add_box_obstacle(*world, "pillar", gp::Vec3(0.16, 0.16, 0.30), gp::Vec3(0.70, 0.45, 0.0));
    world->set_jerk_limits((Eigen::VectorXd(2) << 12.0, 12.0).finished());

    gp::MotionPlannerNative planner(world);
    gp::MotionPlanRequestNative req;
    req.start_q = (Eigen::VectorXd(2) << 0.0, 0.0).finished();
    req.goal_qs = {(Eigen::VectorXd(2) << 1.4, 0.0).finished()};
    req.config.waypoints = 12;
    req.config.margin = 0.005;
    req.config.has_world_margin = true;
    req.config.world_margin = 0.015;
    req.config.collision_substeps = 6;
    req.config.stop_at_endpoints = true;
    req.config.spline_order = 5;
    req.config.strict_ccd = true;

    const auto res = planner.plan(req);
    ASSERT_TRUE(res.success) << res.reason;
    ASSERT_EQ(res.trajectory.spline_order, 5);
    EXPECT_GT(res.trajectory.duration(), 0.0);

    // Endpoint rest conditions: v(0) = a(0) = v(T) = a(T) = 0.
    Eigen::VectorXd p, v, a, jk;
    res.trajectory.sample_single(res.trajectory.times(0), p, &v, &a, &jk);
    EXPECT_NEAR(v.norm(), 0.0, 1e-10);
    EXPECT_NEAR(a.norm(), 0.0, 1e-10);
    res.trajectory.sample_single(res.trajectory.times(res.trajectory.num_waypoints() - 1), p, &v, &a, &jk);
    EXPECT_NEAR(v.norm(), 0.0, 1e-10);
    EXPECT_NEAR(a.norm(), 0.0, 1e-10);

    // Verify C^2 continuity (pos, vel, acc) across every interior knot, and both left/right jerk <= limit.
    const double eps = 1e-7;
    for (int k = 1; k + 1 < res.trajectory.num_waypoints(); ++k) {
        const double tk = res.trajectory.times(k);
        if (tk - res.trajectory.times(k - 1) <= 1e-5 || res.trajectory.times(k + 1) - tk <= 1e-5) continue;
        Eigen::VectorXd pl, vl, al, jl, pr, vr, ar, jr;
        res.trajectory.sample_single(tk - eps, pl, &vl, &al, &jl);
        res.trajectory.sample_single(tk + eps, pr, &vr, &ar, &jr);
        EXPECT_NEAR((pr - pl).norm(), 0.0, 1e-4);
        EXPECT_NEAR((vr - vl).norm(), 0.0, 1e-4);
        EXPECT_NEAR((ar - al).norm(), 0.0, 1e-3);
        EXPECT_LE(jl.cwiseAbs().maxCoeff(), 12.0 * (1.0 + 1e-4));
        EXPECT_LE(jr.cwiseAbs().maxCoeff(), 12.0 * (1.0 + 1e-4));
    }

    // Dense check over 1000 samples confirms |v| <= 2, |a| <= 6, |j| <= 12 everywhere.
    auto snap = world->snapshot();
    const auto bchk = gp::check_trajectory_bounds(
        res.trajectory, snap->kin.velocity_limit(), snap->kin.acceleration_limit(),
        true, true, 1e-5, &snap->kin.lower(), &snap->kin.upper(), &snap->kin.jerk_limit(), true);
    EXPECT_TRUE(bchk.ok) << bchk.reason;
    const double dur = res.trajectory.duration();
    for (int i = 0; i <= 1000; ++i) {
        res.trajectory.sample_single(dur * static_cast<double>(i) / 1000.0, p, &v, &a, &jk);
        EXPECT_LE(v.cwiseAbs().maxCoeff(), 2.0 * (1.0 + 1e-5));
        EXPECT_LE(a.cwiseAbs().maxCoeff(), 6.0 * (1.0 + 1e-5));
        EXPECT_LE(jk.cwiseAbs().maxCoeff(), 12.0 * (1.0 + 1e-5));
    }
}

TEST(MotionPlanningCpp, QuinticMidSegmentPositionExcursionAndFixedDtJerkOnlyFailure) {
    // Counterexample 1: both knots strictly inside [-1.0, 1.0], yet mid-segment quintic exceeds +1.0!
    gp::TrajectoryNative traj;
    traj.spline_order = 5;
    traj.times = (Eigen::VectorXd(2) << 0.0, 1.0).finished();
    traj.positions.resize(2, 1);
    traj.positions << 0.90, 0.90;
    traj.velocities.resize(2, 1);
    traj.velocities << 1.0, -1.0;
    traj.accelerations.resize(2, 1);
    traj.accelerations << 0.0, 0.0;

    const Eigen::VectorXd lo = Eigen::VectorXd::Constant(1, -1.0);
    const Eigen::VectorXd hi = Eigen::VectorXd::Constant(1, 1.0);
    const Eigen::VectorXd vmax = Eigen::VectorXd::Constant(1, 10.0);
    const Eigen::VectorXd amax = Eigen::VectorXd::Constant(1, 50.0);
    const Eigen::VectorXd jmax = Eigen::VectorXd::Constant(1, 500.0);

    // At u = 0.5: p(0.5) = 0.9 + (5/16)*1.0 = 1.2125 > 1.0!
    const auto pos_chk = gp::check_trajectory_bounds(traj, vmax, amax, true, true, 1e-5, &lo, &hi, &jmax, true);
    EXPECT_FALSE(pos_chk.ok);
    EXPECT_NE(pos_chk.reason.find("position"), std::string::npos);
    EXPECT_NE(pos_chk.reason.find("segment 0"), std::string::npos);
    EXPECT_NE(pos_chk.reason.find("joint 0"), std::string::npos);

    // Counterexample 2: fixed dt where velocity and acceleration are well inside limits, ONLY jerk exceeds limit!
    gp::RowMatrixXd wp(2, 1);
    wp << 0.0, 0.2;
    const Eigen::VectorXd vmax2 = Eigen::VectorXd::Constant(1, 5.0);
    const Eigen::VectorXd amax2 = Eigen::VectorXd::Constant(1, 20.0);
    const Eigen::VectorXd jmax2 = Eigen::VectorXd::Constant(1, 10.0);  // 60*0.2 / 0.5^3 = 96 > 10!
    const auto fixed_traj = gp::retime_trajectory(wp, vmax2, amax2, true, true, 0.5, nullptr, &jmax2, 5);
    EXPECT_DOUBLE_EQ(fixed_traj.times(1) - fixed_traj.times(0), 0.5);  // Fixed dt preserved!
    const auto jerk_chk = gp::check_trajectory_bounds(
        fixed_traj, vmax2, amax2, true, true, 1e-5, &lo, &hi, &jmax2, true);
    EXPECT_FALSE(jerk_chk.ok);
    EXPECT_NE(jerk_chk.reason.find("jerk"), std::string::npos);
    EXPECT_NE(jerk_chk.reason.find("segment 0"), std::string::npos);
    EXPECT_NE(jerk_chk.reason.find("joint 0"), std::string::npos);
}

TEST(MotionPlanningCpp, QuinticUnboundedPrismaticCCDCatchesMidSegmentExtension) {
    // 2-DOF revolute + unbounded prismatic arm on a quintic spline that extends to ~1.25 m at u=0.5!
    auto world = std::make_shared<gp::PlanningWorld>();
    std::vector<int> parent = {-1, 0, 1};
    std::vector<int> kinds = {4, 1, 3};
    std::vector<int> joint_idx = {-1, 0, 1};
    std::vector<gp::Mat3> a_rot(3, gp::Mat3::Identity()), b_rot(3, gp::Mat3::Identity());
    std::vector<gp::Vec3> a_pos(3, gp::Vec3::Zero()), b_pos(3, gp::Vec3::Zero());
    std::vector<gp::Vec3> axes = {gp::Vec3::UnitX(), gp::Vec3::UnitZ(), gp::Vec3::UnitX()};
    std::vector<gp::KinematicsModel::Branch> branches = {{"arm", 0, gp::Vec3::Zero(), gp::Mat3::Identity()}};
    std::vector<std::string> body_names = {"base", "link1", "tip"};
    std::vector<std::string> joint_names = {"j_rev", "j_pris"};
    const double inf = std::numeric_limits<double>::infinity();
    Eigen::VectorXd lower(2), upper(2), vel(2), acc(2), init_q(2);
    lower << -inf, -inf;
    upper << inf, inf;
    vel << 10.0, 10.0;
    acc << 50.0, 50.0;
    init_q << 0.0, 0.0;
    std::unordered_map<std::string, int> link_index = {{"arm::base", 0}, {"arm::link1", 1}, {"arm::tip", 2}};
    world->init_kinematics(parent, kinds, joint_idx, a_rot, a_pos, b_rot, b_pos, axes, branches,
                           body_names, joint_names, lower, upper, vel, acc, init_q, link_index);

    auto tip_shape = std::make_shared<gp::CollisionShape>();
    tip_shape->label = "tip_ball";
    tip_shape->kind = 2;
    tip_shape->radius = 0.05;
    tip_shape->convex = std::make_shared<coal::Sphere>(0.05);
    tip_shape->finalize_bounds();
    gp::WorldShape tip;
    tip.name = "tip_ball";
    tip.link_key = "arm::tip";
    tip.body_id = 2;
    tip.local_frame.setZero();
    tip.local_frame.leftCols<3>() = gp::Mat3::Identity();
    tip.shape = tip_shape;
    world->add_shape(std::move(tip));

    // Quintic: p_pris(0)=p_pris(1)=0, v_pris(0)=+3.2, v_pris(1)=-3.2, a=0, h=1 -> p_pris(0.5) = (5/16)*3.2 = 1.0 m!
    // At u = 0.5: q_rev = pi/2, tip center = (0, 1.0, 0), radius 0.05. Box at (0, 1.06, 0) size 0.04 -> 10 mm penetration!
    add_box_obstacle(*world, "post", gp::Vec3(0.04, 0.04, 0.20), gp::Vec3(0.0, 1.06, 0.0));
    auto snap = world->snapshot();

    gp::TrajectoryNative traj;
    traj.spline_order = 5;
    traj.times = (Eigen::VectorXd(2) << 0.0, 1.0).finished();
    traj.positions.resize(2, 2);
    traj.positions << 0.0, 0.0,
                      M_PI, 0.0;
    traj.velocities.resize(2, 2);
    traj.velocities << 0.0, 3.2,
                       0.0, -3.2;
    traj.accelerations = gp::RowMatrixXd::Zero(2, 2);

    for (int substeps : {1, 2, 4, 8, 16}) {
        std::vector<double> samples;
        traj.sample_segments(substeps, samples);
        const int64_t S = static_cast<int64_t>(samples.size() / 2);
        auto val = snap->validate_trajectory_collision(
            traj.positions.data(), 2, samples.data(), S, substeps,
            0.0, 0.0, true, 5e-4, traj.times.data(), traj.velocities.data(), false,
            traj.accelerations.data(), 5);
        EXPECT_FALSE(val.valid) << "Missed 10 mm quintic prismatic+revolute collision at substeps=" << substeps;
    }

    // Time-scaling invariance regression (cubic & quintic): scaling h = 1.0 s -> 5e-13 s with
    // v -> v / h and a -> a / h^2 preserves the exact geometric curve; at substeps=1 (only collision-free
    // endpoints sampled), CCD must catch the identical mid-segment penetration for both orders.
    for (int order : {3, 5}) {
        // Choose endpoint velocity so u=0.5 reaches q_pris = 1.0 m:
        // cubic:   p(0.5) = (h/8)*(v0 - v1) = 1.0  -> v0 = +4.0/h, v1 = -4.0/h
        // quintic: p(0.5) = (5*h/32)*(v0 - v1) = 1.0 -> v0 = +3.2/h, v1 = -3.2/h
        const double v_base = (order == 5) ? 3.2 : 4.0;
        Eigen::VectorXd mid_ref;
        for (double h_scale : {1.0, 5e-13}) {
            gp::TrajectoryNative t_scaled;
            t_scaled.spline_order = order;
            t_scaled.times = (Eigen::VectorXd(2) << 0.0, h_scale).finished();
            t_scaled.positions.resize(2, 2);
            t_scaled.positions << 0.0, 0.0,
                                  M_PI, 0.0;
            t_scaled.velocities.resize(2, 2);
            t_scaled.velocities << 0.0, v_base / h_scale,
                                   0.0, -v_base / h_scale;
            t_scaled.accelerations = gp::RowMatrixXd::Zero(2, 2);

            Eigen::VectorXd mid_q;
            t_scaled.sample_single(0.5 * h_scale, mid_q);
            if (h_scale == 1.0) {
                mid_ref = mid_q;
            } else {
                EXPECT_NEAR(mid_q(0), mid_ref(0), 1e-12);
                EXPECT_NEAR(mid_q(1), mid_ref(1), 1e-12);
            }

            std::vector<double> samples;
            t_scaled.sample_segments(1, samples);  // only safe endpoints sampled!
            auto val = snap->validate_trajectory_collision(
                t_scaled.positions.data(), 2, samples.data(), 2, 1,
                0.0, 0.0, true, 5e-4,
                t_scaled.times.data(), t_scaled.velocities.data(), true,
                (order == 5) ? t_scaled.accelerations.data() : nullptr, order);
            EXPECT_FALSE(val.valid)
                << "Tiny-duration CCD missed mid-segment collision for order=" << order << ", h=" << h_scale;
        }
    }
}

TEST(MotionPlanningCpp, QuinticNearZeroC5AccelerationPeakLimitLengthsZeroDtAndSplineOrder) {
    // 1. P1: Near-zero c5 (qa ~ 1e-15 vs qb = 2, qc = -1) where naive quadratic formula suffers cancellation
    //    and drops the interior acceleration peak at u = 0.5!
    //    p0=p1=0, v0=v1=0, a0=1.0, a1=1.0 + 4e-15, h=1.0:
    //    At u=0.5: a(0.5) = 1 - 6*(0.5) + 6*(0.25) = -0.5 ... wait, let's make |a(0.5)| > max(|a0|, |a1|):
    //    p0=0, p1=0, v0=0, v1=0, a0=-1.0, a1=-1.0 - 4e-15, h=1.0 -> c2=-0.5, c3=+1.0, c4=-0.5, c5 ~ -2e-15;
    //    Even stronger: p0=0, p1=0, v0=+1.0, v1=-1.0, a0=0.0, a1=4e-15, h=1.0:
    //    c3 = -2.0, c4 = +1.0, c5 = 2e-15 -> qa = 2e-14, qb = 4.0, qc = -2.0 -> u* = 0.5:
    //    a(0) = 0, a(1) = 4e-15, a(0.5) = 6*(-2)*(0.5) + 12*(1)*(0.25) = -3.0!!
    {
        const double p0 = 0.0, p1 = 0.0, v0 = 1.0, v1 = -1.0, a0 = 0.0, a1 = 4e-15, h = 1.0;
        const auto pk = gp::quintic_hermite_scalar_peaks(p0, v0, a0, p1, v1, a1, h);
        EXPECT_GE(pk.max_acc, 3.0 - 1e-9) << "Underestimated interior quintic acceleration peak with tiny c5!";

        gp::TrajectoryNative traj;
        traj.spline_order = 5;
        traj.times = (Eigen::VectorXd(2) << 0.0, 1.0).finished();
        traj.positions.resize(2, 1); traj.positions << p0, p1;
        traj.velocities.resize(2, 1); traj.velocities << v0, v1;
        traj.accelerations.resize(2, 1); traj.accelerations << a0, a1;
        const Eigen::VectorXd vmax = Eigen::VectorXd::Constant(1, 10.0);
        const Eigen::VectorXd amax = Eigen::VectorXd::Constant(1, 2.0);  // True peak is 3.0 > 2.0!
        const auto chk = gp::check_trajectory_bounds(traj, vmax, amax, true, true, 1e-5);
        EXPECT_FALSE(chk.ok);
        EXPECT_NE(chk.reason.find("acceleration"), std::string::npos);
    }

    // 2. P1: Wrong-length limit vectors must throw std::invalid_argument (never skip or read OOB).
    {
        gp::TrajectoryNative traj;
        traj.spline_order = 5;
        traj.times = (Eigen::VectorXd(2) << 0.0, 1.0).finished();
        traj.positions = gp::RowMatrixXd::Zero(2, 2);
        traj.velocities = gp::RowMatrixXd::Zero(2, 2);
        traj.accelerations = gp::RowMatrixXd::Zero(2, 2);
        const Eigen::VectorXd ok2 = Eigen::VectorXd::Constant(2, 5.0);
        const Eigen::VectorXd bad1 = Eigen::VectorXd::Constant(1, 5.0);
        EXPECT_THROW(gp::check_trajectory_bounds(traj, bad1, ok2), std::invalid_argument);
        EXPECT_THROW(gp::check_trajectory_bounds(traj, ok2, bad1), std::invalid_argument);
        EXPECT_THROW(gp::check_trajectory_bounds(traj, ok2, ok2, true, true, 1e-5, &bad1, &ok2), std::invalid_argument);
        EXPECT_THROW(gp::check_trajectory_bounds(traj, ok2, ok2, true, true, 1e-5, nullptr, nullptr, &bad1), std::invalid_argument);
        EXPECT_THROW(gp::retime_trajectory(traj.positions, bad1, ok2), std::invalid_argument);
        EXPECT_THROW(gp::retime_trajectory(traj.positions, ok2, ok2, true, false, 0.0, nullptr, &bad1, 5), std::invalid_argument);
    }

    // 3. P2: Zero-duration moving segment & non-monotonic timestamps must fail check_trajectory_bounds.
    {
        gp::TrajectoryNative traj;
        traj.spline_order = 5;
        traj.times = (Eigen::VectorXd(2) << 0.0, 0.0).finished();
        traj.positions.resize(2, 1); traj.positions << 0.0, 0.5;
        traj.velocities = gp::RowMatrixXd::Zero(2, 1);
        traj.accelerations = gp::RowMatrixXd::Zero(2, 1);
        const Eigen::VectorXd lim = Eigen::VectorXd::Constant(1, 10.0);
        const auto chk = gp::check_trajectory_bounds(traj, lim, lim, true, true, 1e-5);
        EXPECT_FALSE(chk.ok);
        EXPECT_NE(chk.reason.find("Zero-duration"), std::string::npos);

        traj.times << 1.0, 0.5;
        traj.positions << 0.0, 0.0;
        const auto chk_neg = gp::check_trajectory_bounds(traj, lim, lim, true, true, 1e-5);
        EXPECT_FALSE(chk_neg.ok);
        EXPECT_NE(chk_neg.reason.find("non-monotonic"), std::string::npos);
    }

    // 4. P2: Invalid spline_order=4 and invalid jerk_scale<=0 must throw in MotionPlannerNative::plan.
    {
        auto world = make_planar_arm_world();
        gp::MotionPlannerNative planner(world);
        gp::MotionPlanRequestNative req;
        req.start_q = (Eigen::VectorXd(2) << 0.0, 0.0).finished();
        req.goal_qs = {(Eigen::VectorXd(2) << 0.2, 0.1).finished()};
        req.config.spline_order = 4;
        EXPECT_THROW(planner.plan(req), std::invalid_argument);
        req.config.spline_order = 5;
        req.config.jerk_scale = 0.0;
        EXPECT_THROW(planner.plan(req), std::invalid_argument);
        req.config.jerk_scale = -1.0;
        EXPECT_THROW(planner.plan(req), std::invalid_argument);
    }

    // 5. P1: Quintic CCD missing all/some spline params or empty/mismatched samples must throw.
    {
        auto world = make_planar_arm_world();
        auto snap = world->snapshot();
        gp::RowMatrixXd q_wp = gp::RowMatrixXd::Zero(2, 2);
        gp::RowMatrixXd v_wp = gp::RowMatrixXd::Zero(2, 2);
        const double ts[2] = {0.0, 1.0};
        // Missing accelerations with times+velocities:
        EXPECT_THROW(
            snap->validate_trajectory_collision(
                q_wp.data(), 2, q_wp.data(), 2, 1, 0.0, 0.0, false, 5e-4, ts, v_wp.data(), false, nullptr, 5),
            std::invalid_argument);
        // Missing ALL spline params with spline_order=5:
        EXPECT_THROW(
            snap->validate_trajectory_collision(
                q_wp.data(), 2, q_wp.data(), 2, 1, 0.0, 0.0, false, 5e-4, nullptr, nullptr, false, nullptr, 5),
            std::invalid_argument);
        // Empty samples (S=0) must throw (never falsely pass!):
        EXPECT_THROW(
            snap->validate_trajectory_collision(
                q_wp.data(), 2, q_wp.data(), 0, 1, 0.0, 0.0, false, 5e-4, nullptr, nullptr, false, nullptr, 3),
            std::invalid_argument);
    }

    // 6. P2: Tiny positive duration playback must reach the exact endpoint; detach restores original link_key.
    {
        gp::TrajectoryNative tiny_play;
        tiny_play.spline_order = 5;
        tiny_play.times = (Eigen::VectorXd(2) << 0.0, 5e-13).finished();
        tiny_play.positions.resize(2, 1); tiny_play.positions << 0.0, 1.0;
        tiny_play.velocities = gp::RowMatrixXd::Zero(2, 1);
        tiny_play.accelerations = gp::RowMatrixXd::Zero(2, 1);
        Eigen::VectorXd p_end;
        tiny_play.sample_single(5e-13, p_end);
        EXPECT_NEAR(p_end(0), 1.0, 1e-12);
        double p_batch[1] = {0.0};
        const double t_q[1] = {5e-13};
        tiny_play.sample_batch(t_q, 1, p_batch);
        EXPECT_NEAR(p_batch[0], 1.0, 1e-12);

        // Detaching a payload originally from a non-selected body link ("wp::body") must restore "wp::body" ACM filtering!
        auto world = make_planar_arm_world();
        auto sh = std::make_shared<gp::CollisionShape>();
        sh->label = "wp_box";
        sh->kind = 1;
        sh->box_half_size = gp::Vec3(0.05, 0.05, 0.05);
        sh->convex = std::make_shared<coal::Box>(gp::Vec3(0.10, 0.10, 0.10));
        sh->finalize_bounds();
        gp::WorldShape ws;
        ws.name = "wp/body/box";
        ws.link_key = "wp::body";
        ws.body_id = -1;
        ws.local_frame.setZero();
        ws.local_frame.leftCols<3>() = gp::Mat3::Identity();
        ws.local_frame.col(3) = gp::Vec3(0.8, 0.0, 0.0);
        ws.shape = sh;
        world->add_shape(ws);
        world->set_collision_enabled("arm::tip", "wp::body", false);
        ASSERT_EQ(world->num_pairs(), 0);
        gp::Frame loc = gp::Frame::Zero();
        loc.leftCols<3>() = gp::Mat3::Identity();
        world->attach_object("wp/body/box", "arm::tip", loc, {});
        world->detach_object("wp/body/box", (Eigen::VectorXd(2) << 0.0, 0.0).finished());
        // Original link_key "wp::body" restored -> ACM rule ("arm::tip", "wp::body") = disabled still applies!
        EXPECT_EQ(world->num_pairs(), 0);
    }

    // 6. P2: Tiny non-zero displacement (5e-13) must NOT skip jerk retiming; tiny positive dt (5e-13) must NOT bypass bounds.
    {
        gp::RowMatrixXd wp(2, 1);
        wp << 0.0, 5e-13;
        const Eigen::VectorXd vmax = Eigen::VectorXd::Constant(1, 2.0);
        const Eigen::VectorXd amax = Eigen::VectorXd::Constant(1, 5.0);
        const Eigen::VectorXd jmax = Eigen::VectorXd::Constant(1, 5.0);
        const auto retimed = gp::retime_trajectory(wp, vmax, amax, true, false, 0.0, nullptr, &jmax, 5);
        const auto chk_tiny = gp::check_trajectory_bounds(retimed, vmax, amax, true, true, 1e-5, nullptr, nullptr, &jmax, true);
        EXPECT_TRUE(chk_tiny.ok) << chk_tiny.reason;

        gp::TrajectoryNative tiny_h;
        tiny_h.spline_order = 5;
        tiny_h.times = (Eigen::VectorXd(2) << 0.0, 5e-13).finished();
        tiny_h.positions.resize(2, 1); tiny_h.positions << 0.0, 5e-13;
        tiny_h.velocities = gp::RowMatrixXd::Zero(2, 1);
        tiny_h.accelerations = gp::RowMatrixXd::Zero(2, 1);
        const auto chk_short = gp::check_trajectory_bounds(tiny_h, vmax, amax, true, true, 1e-5, nullptr, nullptr, &jmax, true);
        EXPECT_FALSE(chk_short.ok);

        // One-sided lower_limits only must be enforced (not ignored).
        gp::TrajectoryNative one_side;
        one_side.spline_order = 5;
        one_side.times = (Eigen::VectorXd(2) << 0.0, 1.0).finished();
        one_side.positions.resize(2, 1); one_side.positions << -0.5, -0.5;
        one_side.velocities = gp::RowMatrixXd::Zero(2, 1);
        one_side.accelerations = gp::RowMatrixXd::Zero(2, 1);
        const Eigen::VectorXd lo_only = Eigen::VectorXd::Constant(1, 0.0);
        const auto chk_lo = gp::check_trajectory_bounds(one_side, vmax, amax, true, true, 1e-5, &lo_only, nullptr);
        EXPECT_FALSE(chk_lo.ok);
    }
}

TEST(MotionPlanningCpp, CartesianLinearCircularArcAndTcpOffset) {
    auto world = make_planar_arm_world();
    auto snap = world->snapshot();
    gp::MotionPlannerNative planner(world);

    // Non-trivial TCP offset on arm::tip (body 3)
    const gp::Vec3 tcp_pos(0.05, 0.02, 0.0);
    const double ang_off = 0.35;
    gp::Mat3 tcp_rot = gp::Mat3::Identity();
    tcp_rot << std::cos(ang_off), -std::sin(ang_off), 0.0,
               std::sin(ang_off),  std::cos(ang_off), 0.0,
               0.0,                0.0,               1.0;

    auto eval_tcp = [&](const Eigen::VectorXd& q) {
        std::vector<gp::Vec3> bp(static_cast<size_t>(snap->kin.num_bodies()));
        std::vector<gp::Mat3> br(static_cast<size_t>(snap->kin.num_bodies()));
        snap->kin.fk_single(q.data(), bp.data(), br.data());
        return std::make_pair(gp::Vec3(bp[3] + br[3] * tcp_pos), gp::Mat3(br[3] * tcp_rot));
    };

    const Eigen::VectorXd q_start = (Eigen::VectorXd(2) << 0.4, 0.9).finished();
    const auto [p0, r0] = eval_tcp(q_start);

    // 1. Linear MoveL + Directed Circular Arc MoveC for both cubic (order=3) and quintic (order=5).
    const gp::Vec3 p1 = p0 + gp::Vec3(-0.18, 0.14, 0.0);
    // Directed circular arc from p1 through p_via to p2 (radius ~0.12 m in XY plane).
    const gp::Vec3 arc_c = p1 + gp::Vec3(-0.12, 0.0, 0.0);
    const gp::Vec3 p_via = arc_c + gp::Vec3(0.0, 0.12, 0.0);
    const gp::Vec3 p2 = arc_c + gp::Vec3(-0.12, 0.0, 0.0);

    for (int order : {3, 5}) {
        gp::CartesianPlanRequestNative req;
        req.start_q = q_start;
        req.link_id = 3;
        req.tcp_offset_position = tcp_pos;
        req.tcp_offset_rotation = tcp_rot;
        req.config.max_step = 0.02;
        req.config.max_pos_error = 1e-3;
        req.config.spline_order = order;
        req.config.avoid_collisions = false;

        gp::CartesianWaypointNative wp0;
        wp0.motion_type = gp::CartesianMotionType::Linear;
        wp0.position = p1;
        wp0.blend_radius = 0.0;

        gp::CartesianWaypointNative wp1;
        wp1.motion_type = gp::CartesianMotionType::Circular;
        wp1.via_position = p_via;
        wp1.has_via_position = true;
        wp1.position = p2;
        wp1.blend_radius = 0.0;

        req.waypoints = {wp0, wp1};
        const auto res = planner.plan_cartesian_path(req);
        ASSERT_TRUE(res.success) << "order=" << order << " reason=" << res.reason;
        ASSERT_TRUE(res.has_trajectory);
        EXPECT_DOUBLE_EQ(res.fraction, 1.0);
        EXPECT_EQ(res.completed_waypoints, 2);
        EXPECT_EQ(res.world_version, snap->version);
        EXPECT_LE(res.max_pos_error, req.config.max_pos_error + 1e-6);

        // Dense independent verification along the actual played spline: every point lies on line p0->p1 or arc p1->p_via->p2.
        const int S = 160;
        bool passed_near_via = false;
        const double T_dur = res.trajectory.duration();
        for (int i = 0; i <= S; ++i) {
            const double t = T_dur * static_cast<double>(i) / static_cast<double>(S);
            Eigen::VectorXd q_s;
            res.trajectory.sample_single(t, q_s);
            const auto [pt, rt] = eval_tcp(q_s);
            (void)rt;
            // Distance to line segment [p0, p1]
            const gp::Vec3 d_lin = p1 - p0;
            const double u_lin = std::clamp((pt - p0).dot(d_lin) / d_lin.squaredNorm(), 0.0, 1.0);
            const double err_lin = (pt - (p0 + u_lin * d_lin)).norm();
            // Distance to upper semicircle arc around arc_c with radius 0.12 (y >= arc_c.y)
            const gp::Vec3 rel = pt - arc_c;
            double err_arc = std::abs(rel.head<2>().norm() - 0.12) + std::abs(rel.z());
            if (rel.y() < -1e-3) err_arc += 1.0;  // Must be on the directed upper arc passing p_via!
            if ((pt - p_via).norm() < 0.015) passed_near_via = true;
            EXPECT_LE(std::min(err_lin, err_arc), req.config.max_pos_error + 1e-4)
                << "order=" << order << " sample=" << i;
        }
        EXPECT_TRUE(passed_near_via);
        const auto bchk = gp::check_trajectory_bounds(
            res.trajectory, snap->kin.velocity_limit(), snap->kin.acceleration_limit(),
            true, true, 1e-5, &snap->kin.lower(), &snap->kin.upper(), &snap->kin.jerk_limit(), order == 5);
        EXPECT_TRUE(bchk.ok) << bchk.reason;
    }

    // 2. Degenerate / collinear / duplicate circular arcs must throw std::invalid_argument.
    {
        gp::CartesianPlanRequestNative bad;
        bad.start_q = q_start;
        bad.link_id = 3;
        bad.tcp_offset_position = tcp_pos;
        bad.tcp_offset_rotation = tcp_rot;
        gp::CartesianWaypointNative wp;
        wp.motion_type = gp::CartesianMotionType::Circular;
        wp.has_via_position = true;
        // Collinear triplet
        wp.via_position = p0 + gp::Vec3(0.05, 0.0, 0.0);
        wp.position = p0 + gp::Vec3(0.10, 0.0, 0.0);
        bad.waypoints = {wp};
        EXPECT_THROW(planner.plan_cartesian_path(bad), std::invalid_argument);
        // Duplicate via == start
        wp.via_position = p0;
        wp.position = p0 + gp::Vec3(0.05, 0.05, 0.0);
        bad.waypoints = {wp};
        EXPECT_THROW(planner.plan_cartesian_path(bad), std::invalid_argument);
    }
}

TEST(MotionPlanningCpp, CartesianCornerHandlingAndSplineDeviationGuard) {
    auto world = make_planar_arm_world();
    auto snap = world->snapshot();
    gp::MotionPlannerNative planner(world);

    auto eval_tip = [&](const Eigen::VectorXd& q) {
        std::vector<gp::Vec3> bp(static_cast<size_t>(snap->kin.num_bodies()));
        std::vector<gp::Mat3> br(static_cast<size_t>(snap->kin.num_bodies()));
        snap->kin.fk_single(q.data(), bp.data(), br.data());
        return bp[3];
    };

    const Eigen::VectorXd q_start = (Eigen::VectorXd(2) << 0.25, 1.1).finished();
    const gp::Vec3 p0 = eval_tip(q_start);
    const gp::Vec3 p_corner = p0 + gp::Vec3(-0.18, 0.0, 0.0);
    const gp::Vec3 p_end = p_corner + gp::Vec3(0.0, 0.18, 0.0);

    // 1. Sharp corner (blend_radius == 0): must come to exact zero velocity at corner and never cut it.
    gp::CartesianPlanRequestNative req_sharp;
    req_sharp.start_q = q_start;
    req_sharp.link_id = 3;
    req_sharp.config.max_step = 0.03;
    req_sharp.config.max_pos_error = 1e-3;
    req_sharp.config.avoid_collisions = false;
    req_sharp.config.spline_order = 5;
    req_sharp.waypoints = {
        {gp::CartesianMotionType::Linear, p_corner, false, gp::Mat3::Identity(), false, gp::Vec3::Zero(), 0.0},
        {gp::CartesianMotionType::Linear, p_end,    false, gp::Mat3::Identity(), false, gp::Vec3::Zero(), 0.0},
    };
    const auto res_sharp = planner.plan_cartesian_path(req_sharp);
    ASSERT_TRUE(res_sharp.success) << res_sharp.reason;

    int corner_knot = -1;
    double best_corner_d = 1e9;
    for (int k = 0; k < res_sharp.trajectory.num_waypoints(); ++k) {
        const double d = (eval_tip(res_sharp.trajectory.positions.row(k).transpose()) - p_corner).norm();
        if (d < best_corner_d) { best_corner_d = d; corner_knot = k; }
    }
    ASSERT_GT(corner_knot, 0);
    ASSERT_LT(corner_knot, res_sharp.trajectory.num_waypoints() - 1);
    EXPECT_LT(best_corner_d, 1e-3);
    EXPECT_LT(res_sharp.trajectory.velocities.row(corner_knot).norm(), 1e-12);
    EXPECT_LT(res_sharp.trajectory.accelerations.row(corner_knot).norm(), 1e-12);

    // 2. Blended corner (blend_radius = 0.05): non-zero speed through blend and bounded corner distance.
    gp::CartesianPlanRequestNative req_blend = req_sharp;
    req_blend.waypoints[0].blend_radius = 0.05;
    const auto res_blend = planner.plan_cartesian_path(req_blend);
    ASSERT_TRUE(res_blend.success) << res_blend.reason;
    double min_dist_to_corner = 1e9;
    double speed_at_closest = 0.0;
    for (int i = 0; i <= 100; ++i) {
        const double t = res_blend.trajectory.duration() * static_cast<double>(i) / 100.0;
        Eigen::VectorXd qs, vs;
        res_blend.trajectory.sample_single(t, qs, &vs);
        const double d = (eval_tip(qs) - p_corner).norm();
        if (d < min_dist_to_corner) {
            min_dist_to_corner = d;
            speed_at_closest = vs.norm();
        }
    }
    EXPECT_GT(min_dist_to_corner, 0.005);   // Actually rounded the corner
    EXPECT_LE(min_dist_to_corner, 0.05);    // Strictly inside blend_radius
    EXPECT_GT(speed_at_closest, 1e-3);      // Smooth motion through blend (no full stop)

    // 3. Direct counterexample: all IK knots lie EXACTLY on the line (error == 0 at knots),
    // yet mid-segment spline bows off the line by > 10 mm -> verify_spline_tcp_deviation MUST reject it,
    // and plan_cartesian_path with coarse max_step MUST automatically refine it!
    {
        const Eigen::VectorXd q_a = q_start;
        const gp::Vec3 p_b = p0 + gp::Vec3(-0.32, 0.10, 0.0);
        // Solve exact IK for endpoint p_b.
        gp::PoseConstraintSpec target;
        target.link_id = 3;
        target.has_position = true;
        target.position = p_b;
        target.pos_tol = gp::Vec3::Constant(1e-6);
        const auto ik_b = planner.solve_ik({target}, &q_a, nullptr, 0.0, 0.0, 40, 1, false, 0);
        ASSERT_TRUE(ik_b.success);

        gp::TrajectoryNative coarse_traj;
        coarse_traj.spline_order = 3;
        coarse_traj.times = (Eigen::VectorXd(2) << 0.0, 1.0).finished();
        coarse_traj.positions.resize(2, 2);
        coarse_traj.positions.row(0) = q_a.transpose();
        coarse_traj.positions.row(1) = ik_b.q.transpose();
        coarse_traj.velocities = gp::RowMatrixXd::Zero(2, 2);
        coarse_traj.accelerations = gp::RowMatrixXd::Zero(2, 2);

        gp::cartesian_detail::CartesianPrimitive lin_prim;
        lin_prim.kind = gp::cartesian_detail::CartesianPrimitive::Kind::Linear;
        lin_prim.p0 = p0;
        lin_prim.p1 = p_b;
        lin_prim.arc_length = (p_b - p0).norm();
        const auto chk = gp::cartesian_detail::verify_spline_tcp_deviation(
            *snap, 3, gp::Vec3::Zero(), gp::Mat3::Identity(),
            coarse_traj, {lin_prim}, {0}, {0.0}, {1.0}, 1e-3, 1e-2);
        EXPECT_FALSE(chk.ok);
        EXPECT_GT(chk.max_pos_err, 5e-3);

        // Now ask plan_cartesian_path with huge max_step=1.0 (initially 1 segment) and tight max_pos_error=1e-3:
        gp::CartesianPlanRequestNative req_coarse;
        req_coarse.start_q = q_a;
        req_coarse.link_id = 3;
        req_coarse.config.max_step = 1.0;
        req_coarse.config.max_pos_error = 1e-3;
        req_coarse.config.max_subdivision_depth = 6;
        req_coarse.config.avoid_collisions = false;
        req_coarse.waypoints = {
            {gp::CartesianMotionType::Linear, p_b, false, gp::Mat3::Identity(), false, gp::Vec3::Zero(), 0.0},
        };
        const auto res_ref = planner.plan_cartesian_path(req_coarse);
        ASSERT_TRUE(res_ref.success) << res_ref.reason;
        EXPECT_GT(res_ref.trajectory.num_waypoints(), 2);
        EXPECT_LE(res_ref.max_pos_error, 1e-3 + 1e-6);

        // Drive post-retiming midpoint insertion directly, bypassing initial path subdivision.
        std::vector<gp::cartesian_detail::CartesianKnot> knots(2);
        knots[0].q = q_a;
        knots[1].q = ik_b.q;
        knots[1].tau = 1.0;
        auto finalize = [&](double max_step) {
            auto cfg = req_coarse.config;
            cfg.max_step = max_step;
            cfg.jump_threshold_revolute = 3.0;
            return gp::cartesian_detail::finalize_and_verify_cartesian_prefix(
                *snap, 3, gp::Vec3::Zero(), gp::Mat3::Identity(), {1, 1}, cfg,
                snap->pair_margins(0.0, 0.0), {lin_prim}, knots);
        };
        const auto refined = finalize(1.0);
        ASSERT_TRUE(refined.ok) << refined.reason;
        EXPECT_GT(refined.trajectory.num_waypoints(), 2);
        EXPECT_FALSE(finalize(0.01).ok);
    }
}

TEST(MotionPlanningCpp, CartesianObstaclePartialPrefixJumpAndUnwrap) {
    // 1. Obstacle blocking middle of linear path -> monotone verified partial prefix (0 < fraction < 1).
    auto world = make_planar_arm_world();
    auto eval_tip = [&](const gp::WorldSnapshot& s, const Eigen::VectorXd& q) {
        std::vector<gp::Vec3> bp(static_cast<size_t>(s.kin.num_bodies()));
        std::vector<gp::Mat3> br(static_cast<size_t>(s.kin.num_bodies()));
        s.kin.fk_single(q.data(), bp.data(), br.data());
        return bp[3];
    };
    const Eigen::VectorXd q_start = (Eigen::VectorXd(2) << 0.25, 1.1).finished();
    const gp::Vec3 p0 = eval_tip(*world->snapshot(), q_start);
    const gp::Vec3 p_end = p0 + gp::Vec3(-0.30, 0.0, 0.0);
    // Put a blocking box halfway along the line p0 -> p_end.
    add_box_obstacle(*world, "blocker", gp::Vec3(0.08, 0.20, 0.20), p0 + gp::Vec3(-0.18, 0.0, 0.0));

    gp::MotionPlannerNative planner(world);
    gp::CartesianPlanRequestNative req;
    req.start_q = q_start;
    req.link_id = 3;
    req.config.max_step = 0.02;
    req.config.max_pos_error = 1e-3;
    req.config.avoid_collisions = true;
    req.config.margin = 0.002;
    req.config.has_world_margin = true;
    req.config.world_margin = 0.005;
    req.config.strict_ccd = true;
    req.waypoints = {
        {gp::CartesianMotionType::Linear, p_end, false, gp::Mat3::Identity(), false, gp::Vec3::Zero(), 0.0},
    };
    const auto res = planner.plan_cartesian_path(req);
    EXPECT_FALSE(res.success);
    ASSERT_TRUE(res.has_trajectory);
    EXPECT_GT(res.fraction, 0.1);
    EXPECT_LT(res.fraction, 0.9);
    EXPECT_EQ(res.completed_waypoints, 0);
    EXPECT_FALSE(res.reason.empty());

    // Verify the returned partial trajectory passes strict continuous CCD!
    auto snap = world->snapshot();
    std::vector<double> samples;
    res.trajectory.sample_segments(8, samples);
    const auto vres = snap->validate_trajectory_collision(
        res.trajectory.positions.data(), res.trajectory.num_waypoints(),
        samples.data(), static_cast<int64_t>(samples.size() / 2), 8,
        req.config.margin, req.config.effective_world_margin(), true, 5e-4,
        res.trajectory.times.data(), res.trajectory.velocities.data(), true,
        res.trajectory.accelerations.data(), res.trajectory.spline_order);
    EXPECT_TRUE(vres.valid) << vres.reason;

    // 2. Tight jump_threshold_revolute fails when max_subdivision_depth=0, succeeds when adaptive subdivision enabled.
    auto clear_world = make_planar_arm_world();
    gp::MotionPlannerNative clear_planner(clear_world);
    gp::CartesianPlanRequestNative jreq;
    jreq.start_q = q_start;
    jreq.link_id = 3;
    jreq.config.max_step = 0.25;  // coarse step producing > 0.2 rad jump
    jreq.config.jump_threshold_revolute = 0.15;
    jreq.config.max_subdivision_depth = 0;
    jreq.config.avoid_collisions = false;
    jreq.waypoints = {
        {gp::CartesianMotionType::Linear, p_end, false, gp::Mat3::Identity(), false, gp::Vec3::Zero(), 0.0},
    };
    const auto j_fail = clear_planner.plan_cartesian_path(jreq);
    EXPECT_FALSE(j_fail.success);
    EXPECT_LT(j_fail.fraction, 1.0);

    jreq.config.max_subdivision_depth = 5;
    const auto j_ok = clear_planner.plan_cartesian_path(jreq);
    EXPECT_TRUE(j_ok.success) << j_ok.reason;
    EXPECT_DOUBLE_EQ(j_ok.fraction, 1.0);

    // 3. Continuous revolute unwrapping across +pi without a 2*pi flip.
    {
        Eigen::VectorXd q_prev(2), q_wrapped(2), lo(2), hi(2);
        q_prev << 3.10, 0.5;
        q_wrapped << -3.08, 0.5;  // equivalent to +3.2032 rad (only +0.1032 rad away from 3.10!)
        lo << -2.0 * M_PI, -M_PI;
        hi <<  2.0 * M_PI,  M_PI;
        std::vector<uint8_t> is_pris = {0, 0};
        std::vector<uint8_t> mask = {1, 1};
        gp::cartesian_detail::unwrap_revolute_near(q_wrapped, q_prev, lo, hi, is_pris, mask);
        EXPECT_NEAR(q_wrapped(0), -3.08 + 2.0 * M_PI, 1e-12);
    }
}

TEST(MotionPlanningCpp, CartesianReviewCounterexamplesMoveCViaBlendRotPureRotAndFirstSegPrefix) {
    // 1. P1: Small near-full YZ circular arc (R=1.5 mm) on an XY-only arm MUST NOT skip via_position and report success!
    {
        auto world = make_planar_arm_world();
        auto snap = world->snapshot();
        gp::MotionPlannerNative planner(world);
        const Eigen::VectorXd q0 = (Eigen::VectorXd(2) << 0.4, 0.9).finished();
        std::vector<gp::Vec3> bp(static_cast<size_t>(snap->kin.num_bodies()));
        std::vector<gp::Mat3> br(static_cast<size_t>(snap->kin.num_bodies()));
        snap->kin.fk_single(q0.data(), bp.data(), br.data());
        const gp::Vec3 p0 = bp[3];

        // Circle in YZ plane centered at p0 + (0, 0, 1.5mm) with radius 1.5 mm.
        // p0 is at bottom (0, 0, 0); via is at top (0, 0, +3mm); end is near bottom (0, -0.3mm, +0.03mm) -> ~348 deg arc!
        const double R = 0.0015;
        const gp::Vec3 c = p0 + gp::Vec3(0.0, 0.0, R);
        const gp::Vec3 p_via = c + gp::Vec3(0.0, 0.0, R);  // +3.0 mm in unreachable Z
        const double ang_end = -0.5 * M_PI + 2.0 * M_PI - 0.15;
        const gp::Vec3 p_end = c + gp::Vec3(0.0, R * std::cos(ang_end), R * std::sin(ang_end));

        gp::CartesianPlanRequestNative req;
        req.start_q = q0;
        req.link_id = 3;
        req.config.max_step = 0.01;
        req.config.max_pos_error = 1e-3;
        req.config.avoid_collisions = false;
        req.waypoints = {
            {gp::CartesianMotionType::Circular, p_end, false, gp::Mat3::Identity(), true, p_via, 0.0},
        };
        const auto res = planner.plan_cartesian_path(req);
        EXPECT_FALSE(res.success);
        EXPECT_LT(res.fraction, 1.0);
        EXPECT_EQ(res.completed_waypoints, 0);
    }

    // 2. P1: Blended transition from constrained orientation to free orientation MUST reach the specified orientation!
    // Build a 3-DOF X-Y-Yaw planar robot (independent slide X, slide Y, revolute Z).
    {
        auto world = std::make_shared<gp::PlanningWorld>();
        std::vector<int> parent = {-1, 0, 1, 2};
        std::vector<int> kinds = {4, 3, 3, 1};
        std::vector<int> joint_idx = {-1, 0, 1, 2};
        const gp::Mat3 I3 = gp::Mat3::Identity();
        std::vector<gp::Mat3> a_rot(4, I3), b_rot(4, I3);
        std::vector<gp::Vec3> a_pos(4, gp::Vec3::Zero()), b_pos(4, gp::Vec3::Zero());
        std::vector<gp::Vec3> axes = {gp::Vec3::UnitX(), gp::Vec3::UnitX(), gp::Vec3::UnitY(), gp::Vec3::UnitZ()};
        std::vector<gp::KinematicsModel::Branch> branches = {{"xyyaw", 0, gp::Vec3::Zero(), I3}};
        std::vector<std::string> bnames = {"xyyaw::base", "xyyaw::bx", "xyyaw::by", "xyyaw::tip"};
        std::vector<std::string> jnames = {"xyyaw::jx", "xyyaw::jy", "xyyaw::jyaw"};
        Eigen::VectorXd lo(3), hi(3), vel(3), acc(3), qinit(3);
        lo << -2.0, -2.0, -3.14;
        hi <<  2.0,  2.0,  3.14;
        vel << 2.0, 2.0, 3.0;
        acc << 6.0, 6.0, 10.0;
        qinit << 0.0, 0.0, 0.0;
        std::unordered_map<std::string, int> lidx = {
            {"xyyaw::base", 0}, {"xyyaw::bx", 1}, {"xyyaw::by", 2}, {"xyyaw::tip", 3},
        };
        world->init_kinematics(parent, kinds, joint_idx, a_rot, a_pos, b_rot, b_pos, axes,
                               branches, bnames, jnames, lo, hi, vel, acc, qinit, lidx);

        gp::MotionPlannerNative planner(world);
        const double yaw_target = 1.0;
        gp::Mat3 r_target = gp::Mat3::Identity();
        r_target << std::cos(yaw_target), -std::sin(yaw_target), 0.0,
                    std::sin(yaw_target),  std::cos(yaw_target), 0.0,
                    0.0,                   0.0,                  1.0;

        gp::CartesianPlanRequestNative req;
        req.start_q = qinit;
        req.link_id = 3;
        req.config.max_step = 0.02;
        req.config.max_rot_step = 0.05;
        req.config.max_pos_error = 1e-3;
        req.config.max_rot_error = 1e-2;
        req.config.avoid_collisions = false;
        req.waypoints = {
            {gp::CartesianMotionType::Linear, gp::Vec3(0.4, 0.0, 0.0), true, r_target, false, gp::Vec3::Zero(), 0.15},
            {gp::CartesianMotionType::Linear, gp::Vec3(0.4, 0.4, 0.0), false, gp::Mat3::Identity(), false, gp::Vec3::Zero(), 0.0},
        };
        const auto res = planner.plan_cartesian_path(req);
        ASSERT_TRUE(res.success) << res.reason;

        // Verify the played trajectory actually reaches yaw_target within max_rot_error = 0.01 rad!
        double min_rot_err = 1e9;
        for (int i = 0; i <= 200; ++i) {
            const double t = res.trajectory.duration() * static_cast<double>(i) / 200.0;
            Eigen::VectorXd qs;
            res.trajectory.sample_single(t, qs);
            min_rot_err = std::min(min_rot_err, std::abs(qs(2) - yaw_target));
        }
        EXPECT_LE(min_rot_err, req.config.max_rot_error);
    }

    // 3. P2: Pure-rotation second waypoint after a free-orientation arc failing IK must NOT report fraction=1 or completed_waypoints=2!
    {
        auto world = make_planar_arm_world();
        auto snap = world->snapshot();
        gp::MotionPlannerNative planner(world);
        const Eigen::VectorXd q0 = (Eigen::VectorXd(2) << 0.4, 0.9).finished();
        std::vector<gp::Vec3> bp(static_cast<size_t>(snap->kin.num_bodies()));
        std::vector<gp::Mat3> br(static_cast<size_t>(snap->kin.num_bodies()));
        snap->kin.fk_single(q0.data(), bp.data(), br.data());
        const gp::Vec3 p0 = bp[3];
        const gp::Mat3 r0 = br[3];

        // Segment 0: free-orientation circular arc in XY plane (succeeds, changes tip yaw away from r0).
        const gp::Vec3 arc_c = p0 + gp::Vec3(-0.10, 0.0, 0.0);
        const gp::Vec3 p_via = arc_c + gp::Vec3(0.0, 0.10, 0.0);
        const gp::Vec3 p1 = arc_c + gp::Vec3(-0.10, 0.0, 0.0);
        // Segment 1: pure rotation in place back to r0 (impossible for 2-DOF arm while holding position p1!).
        gp::CartesianPlanRequestNative req;
        req.start_q = q0;
        req.link_id = 3;
        req.config.max_step = 0.02;
        req.config.max_pos_error = 1e-3;
        req.config.max_rot_error = 1e-2;
        req.config.avoid_collisions = false;
        req.waypoints = {
            {gp::CartesianMotionType::Circular, p1, false, gp::Mat3::Identity(), true, p_via, 0.0},
            {gp::CartesianMotionType::Linear,   p1, true,  r0,                   false, gp::Vec3::Zero(), 0.0},
        };
        const auto res = planner.plan_cartesian_path(req);
        EXPECT_FALSE(res.success);
        ASSERT_TRUE(res.has_trajectory);
        EXPECT_EQ(res.completed_waypoints, 1);
        EXPECT_LT(res.fraction, 1.0);
        EXPECT_GT(res.fraction, 0.2);
    }

    // 4. P2: Collision inside the FIRST single IK segment (1.4 m with coarse max_step) must still bisect and recover executable prefix!
    {
        auto world = std::make_shared<gp::PlanningWorld>();
        std::vector<int> parent = {-1, 0};
        std::vector<int> kinds = {4, 3};
        std::vector<int> joint_idx = {-1, 0};
        const gp::Mat3 I3 = gp::Mat3::Identity();
        std::vector<gp::Mat3> a_rot(2, I3), b_rot(2, I3);
        std::vector<gp::Vec3> a_pos(2, gp::Vec3::Zero()), b_pos(2, gp::Vec3::Zero());
        std::vector<gp::Vec3> axes = {gp::Vec3::UnitX(), gp::Vec3::UnitX()};
        std::vector<gp::KinematicsModel::Branch> branches = {{"slider", 0, gp::Vec3::Zero(), I3}};
        std::vector<std::string> bnames = {"slider::base", "slider::tip"};
        std::vector<std::string> jnames = {"slider::jx"};
        Eigen::VectorXd lo(1), hi(1), vel(1), acc(1), qinit(1);
        lo << -1.0; hi << 2.0; vel << 2.0; acc << 6.0; qinit << 0.0;
        std::unordered_map<std::string, int> lidx = {{"slider::base", 0}, {"slider::tip", 1}};
        world->init_kinematics(parent, kinds, joint_idx, a_rot, a_pos, b_rot, b_pos, axes,
                               branches, bnames, jnames, lo, hi, vel, acc, qinit, lidx);

        auto sh = std::make_shared<gp::CollisionShape>();
        sh->label = "tip_sphere";
        sh->kind = 2;
        sh->radius = 0.04;
        sh->convex = std::make_shared<coal::Sphere>(0.04);
        sh->finalize_bounds();
        gp::WorldShape tip_ws;
        tip_ws.name = "slider/tip/sphere";
        tip_ws.link_key = "slider::tip";
        tip_ws.body_id = 1;
        tip_ws.local_frame.setZero();
        tip_ws.local_frame.leftCols<3>() = I3;
        tip_ws.shape = sh;
        world->add_shape(tip_ws);

        // Place thin blocking wall at x = 0.36 m (width 0.04 -> face at x = 0.34, tip radius 0.04 -> hits at x = 0.30).
        // Notice: start (0.0), midpoint (0.70), and end (1.40) are ALL collision-free, so IK produces 1 segment [0, 1.4],
        // and continuous CCD fails on seg 0! Sub-segment bisection MUST recover the ~0.29 m executable prefix!
        add_box_obstacle(*world, "wall", gp::Vec3(0.04, 0.30, 0.30), gp::Vec3(0.36, 0.0, 0.0));

        gp::MotionPlannerNative planner(world);
        gp::CartesianPlanRequestNative req;
        req.start_q = qinit;
        req.link_id = 1;
        req.config.max_step = 2.0;  // single nominal IK segment spanning 1.4 m
        req.config.jump_threshold_prismatic = 5.0;
        req.config.max_subdivision_depth = 0;
        req.config.avoid_collisions = true;
        req.config.margin = 0.002;
        req.config.has_world_margin = true;
        req.config.world_margin = 0.005;
        req.config.strict_ccd = true;
        req.waypoints = {
            {gp::CartesianMotionType::Linear, gp::Vec3(1.4, 0.0, 0.0), false, gp::Mat3::Identity(), false, gp::Vec3::Zero(), 0.0},
        };
        const auto res = planner.plan_cartesian_path(req);
        EXPECT_FALSE(res.success);
        ASSERT_TRUE(res.has_trajectory) << res.reason;
        EXPECT_GT(res.fraction, 0.15);  // > 0.21 m out of 1.4 m
        EXPECT_LT(res.fraction, 0.25);  // < 0.35 m out of 1.4 m
        EXPECT_EQ(res.completed_waypoints, 0);

        auto snap = world->snapshot();
        std::vector<double> samples;
        res.trajectory.sample_segments(8, samples);
        const auto vres = snap->validate_trajectory_collision(
            res.trajectory.positions.data(), res.trajectory.num_waypoints(),
            samples.data(), static_cast<int64_t>(samples.size()), 8,
            req.config.margin, req.config.effective_world_margin(), true, 5e-4,
            res.trajectory.times.data(), res.trajectory.velocities.data(), true,
            res.trajectory.accelerations.data(), res.trajectory.spline_order);
        EXPECT_TRUE(vres.valid) << vres.reason;
    }

    // 5. P1: 180-deg hairpin reversal blend (forward 30 mm, back 30 mm, blend_radius=6 mm) MUST reach the 27 mm apex!
    {
        auto world = std::make_shared<gp::PlanningWorld>();
        std::vector<int> parent = {-1, 0};
        std::vector<int> kinds = {4, 3};
        std::vector<int> joint_idx = {-1, 0};
        const gp::Mat3 I3 = gp::Mat3::Identity();
        std::vector<gp::Mat3> a_rot(2, I3), b_rot(2, I3);
        std::vector<gp::Vec3> a_pos(2, gp::Vec3::Zero()), b_pos(2, gp::Vec3::Zero());
        std::vector<gp::Vec3> axes = {gp::Vec3::UnitX(), gp::Vec3::UnitX()};
        std::vector<gp::KinematicsModel::Branch> branches = {{"slider", 0, gp::Vec3::Zero(), I3}};
        std::vector<std::string> bnames = {"slider::base", "slider::tip"};
        std::vector<std::string> jnames = {"slider::jx"};
        Eigen::VectorXd lo(1), hi(1), vel(1), acc(1), qinit(1);
        lo << -1.0; hi << 2.0; vel << 2.0; acc << 6.0; qinit << 0.0;
        std::unordered_map<std::string, int> lidx = {{"slider::base", 0}, {"slider::tip", 1}};
        world->init_kinematics(parent, kinds, joint_idx, a_rot, a_pos, b_rot, b_pos, axes,
                               branches, bnames, jnames, lo, hi, vel, acc, qinit, lidx);

        gp::MotionPlannerNative planner(world);
        for (int order : {3, 5}) {
            gp::CartesianPlanRequestNative req;
            req.start_q = qinit;
            req.link_id = 1;
            req.config.max_step = 0.01;
            req.config.max_pos_error = 1e-3;
            req.config.spline_order = order;
            req.config.avoid_collisions = false;
            req.waypoints = {
                {gp::CartesianMotionType::Linear, gp::Vec3(0.030, 0.0, 0.0), false, I3, false, gp::Vec3::Zero(), 0.006},
                {gp::CartesianMotionType::Linear, gp::Vec3(0.000, 0.0, 0.0), false, I3, false, gp::Vec3::Zero(), 0.0},
            };
            const auto res = planner.plan_cartesian_path(req);
            ASSERT_TRUE(res.success) << "order=" << order << " reason=" << res.reason;
            double max_x = -1.0;
            for (int i = 0; i <= 200; ++i) {
                Eigen::VectorXd qs;
                res.trajectory.sample_single(res.trajectory.duration() * static_cast<double>(i) / 200.0, qs);
                max_x = std::max(max_x, qs(0));
            }
            // Bezier apex is at 24mm + 0.5*6mm = 27mm; playback must reach within max_pos_error (1mm) of 27mm!
            EXPECT_NEAR(max_x, 0.027, 1e-3) << "order=" << order;
        }

        // P2: 200 mm hairpin reversal with 38 mm blend and max_step=10 mm -> EVERY adjacent IK knot pair
        // must have TCP spacing <= max_step (within IK tolerance) via de Casteljau control-polygon length bound!
        gp::CartesianPlanRequestNative req_big_blend;
        req_big_blend.start_q = qinit;
        req_big_blend.link_id = 1;
        req_big_blend.config.max_step = 0.01;
        req_big_blend.config.max_pos_error = 1e-3;
        req_big_blend.config.avoid_collisions = false;
        req_big_blend.waypoints = {
            {gp::CartesianMotionType::Linear, gp::Vec3(0.200, 0.0, 0.0), false, I3, false, gp::Vec3::Zero(), 0.038},
            {gp::CartesianMotionType::Linear, gp::Vec3(0.000, 0.0, 0.0), false, I3, false, gp::Vec3::Zero(), 0.0},
        };
        const auto res_big = planner.plan_cartesian_path(req_big_blend);
        ASSERT_TRUE(res_big.success) << res_big.reason;
        double max_knot_step = 0.0;
        for (int k = 0; k + 1 < res_big.trajectory.num_waypoints(); ++k) {
            max_knot_step = std::max(max_knot_step,
                                     std::abs(res_big.trajectory.positions(k + 1, 0) - res_big.trajectory.positions(k, 0)));
        }
        EXPECT_LE(max_knot_step, req_big_blend.config.max_step + 0.5 * req_big_blend.config.max_pos_error);
    }

    // 6. P2: IK collision exhausting subdivision depth on the first interval still bisects to recover executable prefix;
    //        P2: Later IK failure must NOT overwrite earlier collision truncation reason;
    //        P3: Zero-length wp[0] == start preserves completed_waypoints=1 when wp[1] fails!
    {
        auto world = std::make_shared<gp::PlanningWorld>();
        std::vector<int> parent = {-1, 0};
        std::vector<int> kinds = {4, 3};
        std::vector<int> joint_idx = {-1, 0};
        const gp::Mat3 I3 = gp::Mat3::Identity();
        std::vector<gp::Mat3> a_rot(2, I3), b_rot(2, I3);
        std::vector<gp::Vec3> a_pos(2, gp::Vec3::Zero()), b_pos(2, gp::Vec3::Zero());
        std::vector<gp::Vec3> axes = {gp::Vec3::UnitX(), gp::Vec3::UnitX()};
        std::vector<gp::KinematicsModel::Branch> branches = {{"slider", 0, gp::Vec3::Zero(), I3}};
        std::vector<std::string> bnames = {"slider::base", "slider::tip"};
        std::vector<std::string> jnames = {"slider::jx"};
        Eigen::VectorXd lo(1), hi(1), vel(1), acc(1), qinit(1);
        lo << -1.0; hi << 2.0; vel << 2.0; acc << 6.0; qinit << 0.0;
        std::unordered_map<std::string, int> lidx = {{"slider::base", 0}, {"slider::tip", 1}};
        world->init_kinematics(parent, kinds, joint_idx, a_rot, a_pos, b_rot, b_pos, axes,
                               branches, bnames, jnames, lo, hi, vel, acc, qinit, lidx);

        auto sh = std::make_shared<gp::CollisionShape>();
        sh->label = "tip_sphere";
        sh->kind = 2;
        sh->radius = 0.04;
        sh->convex = std::make_shared<coal::Sphere>(0.04);
        sh->finalize_bounds();
        gp::WorldShape tip_ws;
        tip_ws.name = "slider/tip/sphere";
        tip_ws.link_key = "slider::tip";
        tip_ws.body_id = 1;
        tip_ws.local_frame.setZero();
        tip_ws.local_frame.leftCols<3>() = I3;
        tip_ws.shape = sh;
        world->add_shape(tip_ws);

        // Obstacle covering x=0.0875 (first depth-4 subdivision node of 1.4 m!) while leaving first ~25 mm clear:
        // box center x=0.11, size_x=0.08 -> face at 0.07, sphere r=0.04 + margin 0.005 -> hits at x=0.025 m!
        add_box_obstacle(*world, "near_wall", gp::Vec3(0.08, 0.30, 0.30), gp::Vec3(0.11, 0.0, 0.0));

        gp::MotionPlannerNative planner(world);
        gp::CartesianPlanRequestNative req_ik_col;
        req_ik_col.start_q = qinit;
        req_ik_col.link_id = 1;
        req_ik_col.config.max_step = 2.0;
        req_ik_col.config.jump_threshold_prismatic = 5.0;
        req_ik_col.config.max_subdivision_depth = 4;
        req_ik_col.config.avoid_collisions = true;
        req_ik_col.config.margin = 0.002;
        req_ik_col.config.has_world_margin = true;
        req_ik_col.config.world_margin = 0.005;
        req_ik_col.config.strict_ccd = true;
        req_ik_col.waypoints = {
            {gp::CartesianMotionType::Linear, gp::Vec3(1.4, 0.0, 0.0), false, I3, false, gp::Vec3::Zero(), 0.0},
        };
        const auto res_ik_col = planner.plan_cartesian_path(req_ik_col);
        EXPECT_FALSE(res_ik_col.success);
        ASSERT_TRUE(res_ik_col.has_trajectory) << res_ik_col.reason;
        EXPECT_GT(res_ik_col.fraction, 0.01);
        EXPECT_LT(res_ik_col.fraction, 0.03);

        // Now move wall to x=0.36 (thin width 0.04 -> seg 0 passes coarse IK, fails CCD verification at ~0.295 m)
        // AND add unreachable wp[1] in Z -> reason MUST report seg 0 collision/clearance, NOT wp[1] IK pose error!
        gp::Frame f_wall = gp::Frame::Zero();
        f_wall.leftCols<3>() = I3;
        f_wall.col(3) = gp::Vec3(0.36, 0.0, 0.0);
        world->remove_obstacle("near_wall");
        add_box_obstacle(*world, "thin_wall", gp::Vec3(0.04, 0.30, 0.30), gp::Vec3(0.36, 0.0, 0.0));
        gp::CartesianPlanRequestNative req_reason = req_ik_col;
        req_reason.config.max_subdivision_depth = 0;
        req_reason.waypoints = {
            {gp::CartesianMotionType::Linear, gp::Vec3(1.4, 0.0, 0.0), false, I3, false, gp::Vec3::Zero(), 0.0},
            {gp::CartesianMotionType::Linear, gp::Vec3(1.4, 0.0, 0.2), false, I3, false, gp::Vec3::Zero(), 0.0},
        };
        const auto res_reason = planner.plan_cartesian_path(req_reason);
        EXPECT_FALSE(res_reason.success);
        ASSERT_TRUE(res_reason.has_trajectory);
        EXPECT_NE(res_reason.reason.find("clearance"), std::string::npos) << "got reason: " << res_reason.reason;
        EXPECT_NE(res_reason.reason.find("thin_wall"), std::string::npos) << "got reason: " << res_reason.reason;

        // P3: wp[0] == start pose, wp[1] unreachable in Z -> fraction == 0, completed_waypoints == 1!
        gp::CartesianPlanRequestNative req_zero0;
        req_zero0.start_q = qinit;
        req_zero0.link_id = 1;
        req_zero0.config.avoid_collisions = false;
        req_zero0.waypoints = {
            {gp::CartesianMotionType::Linear, gp::Vec3(0.0, 0.0, 0.0), false, I3, false, gp::Vec3::Zero(), 0.0},
            {gp::CartesianMotionType::Linear, gp::Vec3(0.0, 0.0, 0.2), false, I3, false, gp::Vec3::Zero(), 0.0},
        };
        const auto res_zero0 = planner.plan_cartesian_path(req_zero0);
        EXPECT_FALSE(res_zero0.success);
        EXPECT_FALSE(res_zero0.has_trajectory);
        EXPECT_DOUBLE_EQ(res_zero0.fraction, 0.0);
        EXPECT_EQ(res_zero0.completed_waypoints, 1);
    }
}

namespace {

// Build a 4-DOF spatial arm (base yaw Z, shoulder pitch Y, elbow pitch Y, wrist pitch Y)
// carrying a cup sphere at its end-effector, for constrained global manifold planning tests.
std::shared_ptr<gp::PlanningWorld> make_upright_cup_arm_world() {
    auto world = std::make_shared<gp::PlanningWorld>();
    // Bodies:
    // 0: base (root at origin)
    // 1: turret (revolute Z at (0, 0, 0.2))
    // 2: upper_arm (revolute Y at (0, 0, 0.1))
    // 3: forearm (revolute Y at (0.45, 0, 0))
    // 4: cup (revolute Y at (0.40, 0, 0))
    std::vector<int> parent = {-1, 0, 1, 2, 3};
    std::vector<int> kinds = {4, 1, 1, 1, 1};
    std::vector<int> joint_idx = {-1, 0, 1, 2, 3};
    const gp::Mat3 I3 = gp::Mat3::Identity();
    std::vector<gp::Mat3> a_rot(5, I3), b_rot(5, I3);
    std::vector<gp::Vec3> a_pos = {
        gp::Vec3::Zero(),
        gp::Vec3(0.0, 0.0, 0.20),
        gp::Vec3(0.0, 0.0, 0.10),
        gp::Vec3(0.45, 0.0, 0.0),
        gp::Vec3(0.40, 0.0, 0.0),
    };
    std::vector<gp::Vec3> b_pos(5, gp::Vec3::Zero());
    std::vector<gp::Vec3> axes = {
        gp::Vec3::UnitX(),
        gp::Vec3::UnitZ(),
        gp::Vec3::UnitY(),
        gp::Vec3::UnitY(),
        gp::Vec3::UnitY(),
    };
    std::vector<gp::KinematicsModel::Branch> branches = {{"cup_arm", 0, gp::Vec3::Zero(), I3}};
    std::vector<std::string> bnames = {
        "cup_arm::base", "cup_arm::turret", "cup_arm::upper_arm", "cup_arm::forearm", "cup_arm::cup",
    };
    std::vector<std::string> jnames = {
        "cup_arm::yaw", "cup_arm::shoulder", "cup_arm::elbow", "cup_arm::wrist",
    };
    Eigen::VectorXd lo(4), hi(4), vel(4), acc(4), qinit(4);
    lo << -3.0, -1.6, -2.4, -2.5;
    hi <<  3.0,  1.6,  2.4,  2.5;
    vel << 2.0, 2.0, 2.5, 3.0;
    acc << 6.0, 6.0, 8.0, 10.0;
    qinit << 0.0, -0.4, 0.8, -0.4;  // shoulder + elbow + wrist == 0 => cup Z is strictly upright (+Z)!
    std::unordered_map<std::string, int> lidx = {
        {"cup_arm::base", 0}, {"cup_arm::turret", 1}, {"cup_arm::upper_arm", 2},
        {"cup_arm::forearm", 3}, {"cup_arm::cup", 4},
    };
    world->init_kinematics(parent, kinds, joint_idx, a_rot, a_pos, b_rot, b_pos, axes,
                           branches, bnames, jnames, lo, hi, vel, acc, qinit, lidx);

    // Add cup sphere collision shape on body 4 and forearm capsule on body 3.
    auto cup_sh = std::make_shared<gp::CollisionShape>();
    cup_sh->label = "cup_sphere";
    cup_sh->kind = 2;
    cup_sh->radius = 0.045;
    cup_sh->convex = std::make_shared<coal::Sphere>(0.045);
    cup_sh->finalize_bounds();
    gp::WorldShape cup_ws;
    cup_ws.name = "cup_arm/cup/sphere";
    cup_ws.link_key = "cup_arm::cup";
    cup_ws.body_id = 4;
    cup_ws.local_frame.setZero();
    cup_ws.local_frame.leftCols<3>() = I3;
    cup_ws.shape = cup_sh;
    world->add_shape(cup_ws);

    return world;
}

}  // namespace

TEST(MotionPlanningCpp, ManifoldAntiParallelPiDegeneracyAndContinuousSplineVerification) {
    auto world = make_upright_cup_arm_world();
    auto snap = world->snapshot();

    gp::PoseConstraintSpec upright;
    upright.link_id = 4;
    upright.has_rotation = true;
    upright.rotation = gp::Mat3::Identity();
    upright.rot_tol = gp::Vec3(0.05, 0.05, std::numeric_limits<double>::infinity());

    // 1. Exact anti-parallel pi configuration (shoulder + elbow + wrist == pi => cup upside down!).
    // eval_pose_constraint residual vanishes to (0, 0), yet true angle is pi -> MUST be rejected!
    Eigen::VectorXd q_upside_down(4);
    q_upside_down << 0.0, 1.0, 1.141592653589793, 1.0;  // sum == pi
    std::vector<gp::Vec3> bp(5);
    std::vector<gp::Mat3> br(5);
    snap->kin.fk_single(q_upside_down.data(), bp.data(), br.data());
    const auto ev = gp::manifold_detail::eval_constraint_norm(upright, bp.data(), br.data(), 1.0);
    EXPECT_FALSE(ev.ok);
    EXPECT_TRUE(ev.antipodal);
    EXPECT_NEAR(ev.rot_err, M_PI, 1e-4);

    // Projection operator must reject the anti-parallel pi singularity instead of returning residual=0!
    Eigen::VectorXd q_proj;
    std::vector<uint8_t> mask(4, 1);
    EXPECT_FALSE(gp::manifold_detail::project_onto_manifold(*snap, {upright}, mask, q_upside_down, q_proj));

    // 2. Mid-segment continuous spline manifold violation (both endpoints strictly upright, midpoint tilts 0.3 rad!):
    Eigen::VectorXd q_up(4);
    q_up << 0.0, -0.4, 0.8, -0.4;
    for (int order : {3, 5}) {
        gp::TrajectoryNative bad_traj;
        bad_traj.spline_order = order;
        bad_traj.times = (Eigen::VectorXd(2) << 0.0, 1.0).finished();
        bad_traj.positions.resize(2, 4);
        bad_traj.positions.row(0) = q_up.transpose();
        bad_traj.positions.row(1) = q_up.transpose();
        bad_traj.velocities = gp::RowMatrixXd::Zero(2, 4);
        // Opposing wrist velocities push midpoint wrist pitch by ~0.35 rad while endpoints stay at 0 tilt!
        bad_traj.velocities(0, 3) =  1.4;
        bad_traj.velocities(1, 3) = -1.4;
        bad_traj.accelerations = gp::RowMatrixXd::Zero(2, 4);
        const auto mchk = gp::verify_spline_manifold_constraints(*snap, bad_traj, {upright}, false);
        EXPECT_FALSE(mchk.ok) << "order=" << order;
        EXPECT_GT(mchk.max_rot_err, 0.2) << "order=" << order;
    }
}

TEST(MotionPlanningCpp, ConstrainedBiRRTUprightCupAroundPillar) {
    auto world = make_upright_cup_arm_world();
    // Place a tall blocking pillar directly on the straight yaw sweep (x ~ 0.72, y = 0.0) so
    // the arm must fold inward or lift over/around while keeping the cup strictly upright!
    add_box_obstacle(*world, "pillar", gp::Vec3(0.22, 0.16, 0.60), gp::Vec3(0.72, 0.0, 0.35));

    gp::PoseConstraintSpec upright;
    upright.link_id = 4;
    upright.has_rotation = true;
    upright.rotation = gp::Mat3::Identity();
    upright.rot_tol = gp::Vec3(0.05, 0.05, std::numeric_limits<double>::infinity());

    // Start on -Y side (yaw=-0.8), Goal on +Y side (yaw=+0.8), both strictly upright (sum of pitch == 0).
    Eigen::VectorXd q_start(4), q_goal(4);
    q_start << -0.8, -0.4, 0.8, -0.4;
    q_goal  <<  0.8, -0.4, 0.8, -0.4;

    gp::MotionPlannerNative planner(world);

    // 1. Out-of-manifold start must be cleanly rejected.
    {
        gp::MotionPlanRequestNative bad_req;
        bad_req.start_q = (Eigen::VectorXd(4) << -0.8, -0.4, 0.8, 0.2).finished();  // tilted 0.6 rad
        bad_req.goal_qs = {q_goal};
        bad_req.manifold_constraints = {upright};
        const auto bad_res = planner.plan(bad_req);
        EXPECT_FALSE(bad_res.success);
        EXPECT_NE(bad_res.reason.find("manifold"), std::string::npos);
    }

    // 2. Plan upright cup around pillar for BOTH cubic (order=3) and quintic (order=5) splines!
    for (int order : {3, 5}) {
        gp::MotionPlanRequestNative req;
        req.start_q = q_start;
        req.goal_qs = {q_goal};
        req.manifold_constraints = {upright};
        req.config.waypoints = 16;
        req.config.margin = 0.002;
        req.config.has_world_margin = true;
        req.config.world_margin = 0.01;
        req.config.spline_order = order;
        req.config.strict_ccd = true;
        req.config.stop_at_endpoints = true;
        req.config.rrt_timeout_s = 2.0;

        const auto res = planner.plan(req);
        ASSERT_TRUE(res.success) << "order=" << order << " reason=" << res.reason;
        EXPECT_GT(res.trajectory.duration(), 0.0);

        auto snap = world->snapshot();
        // Dense independent check: cup Z axis stays within 0.05 rad of world +Z everywhere along the played spline!
        std::vector<gp::Vec3> bp(5);
        std::vector<gp::Mat3> br(5);
        double worst_tilt = 0.0;
        for (int i = 0; i <= 200; ++i) {
            const double t = res.trajectory.duration() * static_cast<double>(i) / 200.0;
            Eigen::VectorXd qs;
            res.trajectory.sample_single(t, qs);
            snap->kin.fk_single(qs.data(), bp.data(), br.data());
            const double cos_ang = std::clamp(br[4].col(2).z(), -1.0, 1.0);
            const double tilt = std::acos(cos_ang);
            worst_tilt = std::max(worst_tilt, tilt);
        }
        EXPECT_LE(worst_tilt, 0.05 + 1e-5) << "order=" << order;

        // Independent certified manifold + strict CCD + bounds verification.
        const auto mchk = gp::verify_spline_manifold_constraints(*snap, res.trajectory, {upright}, false);
        EXPECT_TRUE(mchk.ok) << mchk.reason;
        std::vector<double> samples;
        res.trajectory.sample_segments(8, samples);
        const auto cchk = snap->validate_trajectory_collision(
            res.trajectory.positions.data(), res.trajectory.num_waypoints(),
            samples.data(), static_cast<int64_t>(samples.size() / 4), 8,
            req.config.margin, req.config.effective_world_margin(), true, 5e-4,
            res.trajectory.times.data(), res.trajectory.velocities.data(), true,
            res.trajectory.accelerations.data(), res.trajectory.spline_order);
        EXPECT_TRUE(cchk.valid) << cchk.reason;
    }
}

TEST(MotionPlanningCpp, ManifoldReviewRegressionsFallbackDurationSameEndpointsResampleFreeAxisPiAndTinyTol) {
    auto world = make_upright_cup_arm_world();
    add_box_obstacle(*world, "pillar", gp::Vec3(0.22, 0.16, 0.60), gp::Vec3(0.72, 0.0, 0.35));
    auto snap = world->snapshot();
    gp::MotionPlannerNative planner(world);

    gp::PoseConstraintSpec upright;
    upright.link_id = 4;
    upright.has_rotation = true;
    upright.rotation = gp::Mat3::Identity();
    upright.rot_tol = gp::Vec3(0.05, 0.05, std::numeric_limits<double>::infinity());

    Eigen::VectorXd q_start(4), q_goal(4);
    q_start << -0.8, -0.4, 0.8, -0.4;
    q_goal  <<  0.8, -0.4, 0.8, -0.4;
    std::vector<uint8_t> mask(4, 1);

    // 1. P1 #3: Identical start == goal in plan_constrained_birrt MUST emit >= 2 waypoints (never size 1 / OOB)!
    {
        const auto rrt_same = gp::plan_constrained_birrt(
            *snap, q_start, q_start, {upright}, mask, 0.002, 0.01, 0.25, 1000, 1.0, 42, false, 16, 10);
        EXPECT_TRUE(rrt_same.success);
        EXPECT_EQ(rrt_same.waypoints.size(), 10u);
        EXPECT_GE(rrt_same.dense_waypoints.size(), 2u);
    }

    // 2. P2 #5: Coarse output_waypoints=2 around blocking pillar MUST NOT mark a pillar-cutting chord as success=True!
    {
        const auto rrt_coarse = gp::plan_constrained_birrt(
            *snap, q_start, q_goal, {upright}, mask, 0.002, 0.01, 0.25, 2000, 1.5, 42, false, 32, 2);
        EXPECT_FALSE(rrt_coarse.success);
    }

    // 3. P1 #1: Raw CBiRRT fallback MUST NOT bypass user-specified waypoint pose_constraints when SQP fails!
    {
        gp::MotionPlanRequestNative req_wp;
        req_wp.start_q = q_start;
        req_wp.goal_qs = {q_goal};
        req_wp.manifold_constraints = {upright};
        gp::PoseConstraintSpec unreachable_via;
        unreachable_via.link_id = 4;
        unreachable_via.has_position = true;
        unreachable_via.position = gp::Vec3(5.0, 5.0, 5.0);  // unreachable!
        unreachable_via.pos_tol = gp::Vec3::Constant(1e-3);
        req_wp.pose_constraints.emplace_back(8, std::vector<gp::PoseConstraintSpec>{unreachable_via});
        req_wp.config.waypoints = 16;
        req_wp.config.margin = 0.002;
        req_wp.config.has_world_margin = true;
        req_wp.config.world_margin = 0.01;
        req_wp.config.rrt_timeout_s = 1.0;
        const auto res_wp = planner.plan(req_wp);
        EXPECT_FALSE(res_wp.success);
    }

    // 4. P1 #2: Fixed-dt request must preserve exact waypoint count & duration (never replaced by variable dense_rrt!).
    {
        gp::MotionPlanRequestNative req_dt;
        req_dt.start_q = q_start;
        req_dt.goal_qs = {q_goal};
        req_dt.manifold_constraints = {upright};
        req_dt.config.waypoints = 12;
        req_dt.config.has_dt = true;
        req_dt.config.dt = 0.25;
        req_dt.config.margin = 0.002;
        req_dt.config.has_world_margin = true;
        req_dt.config.world_margin = 0.01;
        req_dt.config.rrt_timeout_s = 1.5;
        const auto res_dt = planner.plan(req_dt);
        if (res_dt.success) {
            EXPECT_EQ(res_dt.trajectory.num_waypoints(), 12);
            EXPECT_NEAR(res_dt.trajectory.duration(), 11.0 * 0.25, 1e-9);
        }
    }

    // 5. P2 #7: Rotating through pi around a free axis (free_count == 2: constrain X only, Y & Z free)
    // MUST PASS continuous manifold verification instead of being falsely rejected near pi!
    {
        auto clear_world = make_upright_cup_arm_world();
        auto csnap = clear_world->snapshot();
        gp::PoseConstraintSpec free_yz;
        free_yz.link_id = 4;
        free_yz.has_rotation = true;
        free_yz.rotation = gp::Mat3::Identity();
        free_yz.rot_tol = gp::Vec3(0.05,
                                   std::numeric_limits<double>::infinity(),
                                   std::numeric_limits<double>::infinity());
        // Pure yaw sweep from 2.9 rad across pi (3.14159) to 3.3 rad (with pitch sum == 0 -> exact phi_x == 0!).
        gp::TrajectoryNative yaw_pi_traj;
        yaw_pi_traj.spline_order = 3;
        yaw_pi_traj.times = (Eigen::VectorXd(2) << 0.0, 1.0).finished();
        yaw_pi_traj.positions.resize(2, 4);
        yaw_pi_traj.positions << 2.9, -0.4, 0.8, -0.4,
                                 3.3, -0.4, 0.8, -0.4;
        yaw_pi_traj.velocities = gp::RowMatrixXd::Zero(2, 4);
        yaw_pi_traj.accelerations = gp::RowMatrixXd::Zero(2, 4);
        const auto mchk = gp::verify_spline_manifold_constraints(*csnap, yaw_pi_traj, {free_yz}, false);
        EXPECT_TRUE(mchk.ok) << mchk.reason;
    }

    // 6. P2 #9: Tiny user tolerance (1e-10) must NOT be silently relaxed to 1e-9!
    {
        auto clear_world = make_upright_cup_arm_world();
        auto csnap = clear_world->snapshot();
        Eigen::VectorXd q0(4);
        q0 << 0.0, -0.4, 0.8, -0.4;
        std::vector<gp::Vec3> bp(5);
        std::vector<gp::Mat3> br(5);
        csnap->kin.fk_single(q0.data(), bp.data(), br.data());

        gp::PoseConstraintSpec tiny_tol;
        tiny_tol.link_id = 4;
        tiny_tol.has_position = true;
        tiny_tol.position = bp[4] + gp::Vec3(5e-10, 0.0, 0.0);  // violates 1e-10 tol by 5x!
        tiny_tol.pos_tol = gp::Vec3::Constant(1e-10);

        gp::TrajectoryNative stat_traj;
        stat_traj.spline_order = 3;
        stat_traj.times = (Eigen::VectorXd(2) << 0.0, 1.0).finished();
        stat_traj.positions.resize(2, 4);
        stat_traj.positions.row(0) = q0.transpose();
        stat_traj.positions.row(1) = q0.transpose();
        stat_traj.velocities = gp::RowMatrixXd::Zero(2, 4);
        stat_traj.accelerations = gp::RowMatrixXd::Zero(2, 4);
        const auto mchk = gp::verify_spline_manifold_constraints(*csnap, stat_traj, {tiny_tol}, false);
        EXPECT_FALSE(mchk.ok);
    }

    // 7. Review Round 2 P2: Continuous manifold check MUST reject a spline that peaks slightly above
    //    tolerance (e.g. 1.0003 * tol, previously leaked by 5e-4 slack!).
    {
        auto clear_world = make_upright_cup_arm_world();
        auto csnap = clear_world->snapshot();
        // Keep base yaw=0, elbow=0, wrist=0, shoulder q1(u) = 0 at endpoints and peaks at 1.0003 * 0.05 rad
        // at midpoint via cubic Hermite velocities v0 = +4 * peak, v1 = -4 * peak!
        const double tol = 0.05;
        const double peak = tol * 1.0003;  // exceeds tol by only 0.03% (3e-4)!
        gp::TrajectoryNative slight_over;
        slight_over.spline_order = 3;
        slight_over.times = (Eigen::VectorXd(2) << 0.0, 1.0).finished();
        slight_over.positions = gp::RowMatrixXd::Zero(2, 4);
        slight_over.velocities = gp::RowMatrixXd::Zero(2, 4);
        slight_over.accelerations = gp::RowMatrixXd::Zero(2, 4);
        // For cubic Hermite with q0=q1=0, v0=v, v1=-v on h=1: q(0.5) = v * 0.25 -> v = 4 * peak.
        slight_over.velocities(0, 1) = 4.0 * peak;
        slight_over.velocities(1, 1) = -4.0 * peak;
        const auto mchk = gp::verify_spline_manifold_constraints(*csnap, slight_over, {upright}, false);
        EXPECT_FALSE(mchk.ok) << "spline peaking at 1.0003 * tol must be rejected";
    }

    // 8. Review Round 2 P2: Midpoint refinement in finalize_trajectory returns exact original waypoint_indices mapping!
    {
        auto clear_world = make_upright_cup_arm_world();
        auto csnap = clear_world->snapshot();
        // Straight joint chord between two upright poses with large shoulder/elbow sweep causes midpoint tilt
        // exceeding 0.01 rad, forcing finalize_trajectory to insert projected midpoints!
        Eigen::VectorXd qa(4), qb_seed(4), qb(4), qc(4);
        qa << -0.5, -0.8,  1.6, -0.8;
        qb_seed << 0.0, 0.8, -1.6, 0.8;
        qc <<  0.5, -0.8,  1.6, -0.8;
        std::vector<gp::Vec3> bp_a(5);
        std::vector<gp::Mat3> br_a(5);
        csnap->kin.fk_single(qa.data(), bp_a.data(), br_a.data());

        gp::PoseConstraintSpec z_plane;
        z_plane.link_id = 4;
        z_plane.has_position = true;
        z_plane.position = bp_a[4];
        z_plane.pos_tol = gp::Vec3(std::numeric_limits<double>::infinity(),
                                   std::numeric_limits<double>::infinity(),
                                   0.01);
        const std::vector<gp::PoseConstraintSpec> z_specs{z_plane};
        ASSERT_TRUE(gp::manifold_detail::project_onto_manifold(*csnap, z_specs, mask, qb_seed, qb, 2.0, 0.1, 30));

        gp::RowMatrixXd coarse(3, 4);
        coarse.row(0) = qa.transpose();
        coarse.row(1) = qb.transpose();
        coarse.row(2) = qc.transpose();

        gp::SolverConfigNative fcfg;
        fcfg.margin = 0.0;
        fcfg.has_world_margin = true;
        fcfg.world_margin = 0.0;
        const auto fin = gp::finalize_trajectory(*csnap, coarse, fcfg, &z_specs, &mask);
        ASSERT_TRUE(fin.success) << fin.reason;
        EXPECT_GT(fin.trajectory.num_waypoints(), 3);
        ASSERT_EQ(fin.waypoint_indices.size(), 3u);
        EXPECT_EQ(fin.waypoint_indices[0], 0);
        EXPECT_GT(fin.waypoint_indices[1], 0);
        EXPECT_LT(fin.waypoint_indices[1], fin.trajectory.num_waypoints() - 1);
        EXPECT_EQ(fin.waypoint_indices[2], fin.trajectory.num_waypoints() - 1);
        for (int k = 0; k < 3; ++k) {
            EXPECT_TRUE(fin.trajectory.positions.row(fin.waypoint_indices[static_cast<size_t>(k)]).isApprox(
                coarse.row(k), 1e-12));
        }
    }

    // 9. Review Round 2 P2: Multi-seed (num_seeds > 1) constrained global planning retains & uses dense CBiRRT fallback!
    {
        gp::MotionPlanRequestNative req_ms;
        req_ms.start_q = q_start;
        req_ms.goal_qs = {q_goal};
        req_ms.manifold_constraints = {upright};
        req_ms.config.waypoints = 2;  // too coarse for SQP alone; requires dense CBiRRT fallback!
        req_ms.config.num_seeds = 4;
        req_ms.config.use_global_seeding = true;
        req_ms.config.margin = 0.002;
        req_ms.config.has_world_margin = true;
        req_ms.config.world_margin = 0.01;
        req_ms.config.rrt_timeout_s = 2.0;
        req_ms.config.strict_ccd = true;
        const auto res_ms = planner.plan(req_ms);
        ASSERT_TRUE(res_ms.success) << res_ms.reason;
        EXPECT_EQ(res_ms.diagnostics.seed_strategy, "constrained_birrt");
        EXPECT_GT(res_ms.trajectory.num_waypoints(), 2);
        ASSERT_EQ(res_ms.waypoint_indices.size(), 2u);
        EXPECT_EQ(res_ms.waypoint_indices.front(), 0);
        EXPECT_EQ(res_ms.waypoint_indices.back(), res_ms.trajectory.num_waypoints() - 1);
    }

    // 10. Review Round 2 P3: Zero tolerance in manifold_constraints is explicitly rejected at entry.
    {
        gp::PoseConstraintSpec zero_pos;
        zero_pos.link_id = 4;
        zero_pos.has_position = true;
        zero_pos.position = gp::Vec3::Zero();
        zero_pos.pos_tol = gp::Vec3(0.0, 0.01, 0.01);

        gp::MotionPlanRequestNative req_z;
        req_z.start_q = q_start;
        req_z.goal_qs = {q_start};
        req_z.manifold_constraints = {zero_pos};
        EXPECT_THROW(planner.plan(req_z), std::invalid_argument);
    }
}

TEST(MotionPlanningCpp, VoxelEsdfExactEdtTrilinearGradientAndExteriorBounds) {
    // 1. Single occupied voxel at (5, 5, 5) in an 11x11x11 grid, resolution = 0.1 m.
    const int N = 11;
    const double h = 0.1;
    const gp::Vec3 origin(-0.55, -0.55, -0.55);  // center of (5,5,5) is (0, 0, 0)
    std::vector<uint8_t> occ(static_cast<size_t>(N * N * N), 0);
    occ[static_cast<size_t>((5 * N + 5) * N + 5)] = 1;

    auto grid = gp::VoxelESDF::from_occupancy_grid(occ.data(), N, N, N, origin, h);
    ASSERT_TRUE(grid->valid());
    EXPECT_FALSE(grid->is_empty);
    EXPECT_NEAR(grid->query(gp::Vec3(0.0, 0.0, 0.0)), -0.5 * h, 1e-6);
    EXPECT_NEAR(grid->query(gp::Vec3(0.1, 0.0, 0.0)),  0.5 * h, 1e-6);
    EXPECT_NEAR(grid->query(gp::Vec3(0.2, 0.0, 0.0)),  1.5 * h, 1e-6);
    EXPECT_NEAR(grid->query(gp::Vec3(0.1, 0.1, 0.0)), (std::sqrt(2.0) - 0.5) * h, 1e-6);

    // Exact zero-crossing at the face between (5,5,5) and (6,5,5) (x = +0.05) with d(sdf)/dx == +1.
    gp::Vec3 grad_face;
    const double d_face = grid->query(gp::Vec3(0.05, 0.0, 0.0), &grad_face);
    EXPECT_NEAR(d_face, 0.0, 1e-6);
    EXPECT_NEAR(grad_face(0), 1.0, 1e-5);

    // On a planar occupied wall (ix == 5), the face gradient is purely (+1, 0, 0).
    {
        std::vector<uint8_t> wall_occ(static_cast<size_t>(N * N * N), 0);
        for (int iy = 0; iy < N; ++iy) {
            for (int iz = 0; iz < N; ++iz) {
                wall_occ[static_cast<size_t>((5 * N + iy) * N + iz)] = 1;
            }
        }
        auto wall_grid = gp::VoxelESDF::from_occupancy_grid(wall_occ.data(), N, N, N, origin, h);
        gp::Vec3 gw;
        const double dw = wall_grid->query(gp::Vec3(0.05, 0.0, 0.0), &gw);
        EXPECT_NEAR(dw, 0.0, 1e-6);
        EXPECT_NEAR(gw(0), 1.0, 1e-5);
        EXPECT_NEAR(gw(1), 0.0, 1e-5);
        EXPECT_NEAR(gw(2), 0.0, 1e-5);
    }

    // Finite-difference verification of analytic trilinear + exterior smooth gradient.
    const std::vector<gp::Vec3> probe_pts = {
        gp::Vec3(0.13, 0.07, -0.04),   // interior cell
        gp::Vec3(0.85, 0.12, -0.03),   // outside +X face
        gp::Vec3(0.85, 0.90, 0.80),    // outside 3D corner
    };
    const double eps = 1e-5;
    for (const auto& p : probe_pts) {
        gp::Vec3 g_ana;
        grid->query(p, &g_ana);
        for (int a = 0; a < 3; ++a) {
            gp::Vec3 dp = gp::Vec3::Zero();
            dp(a) = eps;
            const double fd = (grid->query(p + dp) - grid->query(p - dp)) / (2.0 * eps);
            EXPECT_NEAR(g_ana(a), fd, 1e-5) << "axis " << a << " at " << p.transpose();
        }
    }

    // 2. All-occupied 5x5x5 grid: outer shell = -0.5*h, 1-in = -1.5*h, center = -2.5*h.
    std::vector<uint8_t> full_occ(static_cast<size_t>(5 * 5 * 5), 1);
    auto full_grid = gp::VoxelESDF::from_occupancy_grid(full_occ.data(), 5, 5, 5, gp::Vec3::Zero(), h);
    EXPECT_NEAR(full_grid->query(gp::Vec3(0.05, 0.05, 0.05)), -0.5 * h, 1e-6);
    EXPECT_NEAR(full_grid->query(gp::Vec3(0.15, 0.15, 0.15)), -1.5 * h, 1e-6);
    EXPECT_NEAR(full_grid->query(gp::Vec3(0.25, 0.25, 0.25)), -2.5 * h, 1e-6);
    // Exterior point just beyond x = 0 face (x = -0.02 -> 0.07 from cell center 0.05 -> -0.05 + 0.07 = +0.02).
    EXPECT_NEAR(full_grid->query(gp::Vec3(-0.02, 0.25, 0.25)), 0.02, 1e-5);

    // 3. Empty occupancy grid and empty point cloud return +inf.
    std::vector<uint8_t> empty_occ(static_cast<size_t>(4 * 4 * 4), 0);
    auto empty_grid = gp::VoxelESDF::from_occupancy_grid(empty_occ.data(), 4, 4, 4, gp::Vec3::Zero(), h);
    EXPECT_TRUE(empty_grid->is_empty);
    EXPECT_TRUE(std::isinf(empty_grid->query(gp::Vec3(0.1, 0.1, 0.1))));

    auto empty_pc = gp::VoxelESDF::from_point_cloud(nullptr, 0, h);
    EXPECT_TRUE(empty_pc->is_empty);

    // 4. Point cloud with inflation radius.
    const double pc_pts[3] = {0.25, 0.25, 0.25};
    auto pc_grid = gp::VoxelESDF::from_point_cloud(pc_pts, 1, 0.1, std::nullopt, std::nullopt, 0.2, 0.03);
    EXPECT_FALSE(pc_grid->is_empty);
    EXPECT_LT(pc_grid->query(gp::Vec3(0.25, 0.25, 0.25)), -0.04);

    // 5. Custom ESDF array with slope 2.0 computes certified lipschitz_bound >= 2.0.
    std::vector<double> custom_vals(static_cast<size_t>(5 * 5 * 5), 0.0);
    for (int ix = 0; ix < 5; ++ix) {
        for (int iy = 0; iy < 5; ++iy) {
            for (int iz = 0; iz < 5; ++iz) {
                custom_vals[static_cast<size_t>((ix * 5 + iy) * 5 + iz)] = 2.0 * (static_cast<double>(ix) * h);
            }
        }
    }
    auto custom_grid = gp::VoxelESDF::from_esdf_array(custom_vals.data(), 5, 5, 5, gp::Vec3::Zero(), h);
    EXPECT_GE(custom_grid->lipschitz_bound, 2.0 - 1e-5);
}

TEST(MotionPlanningCpp, LinkSphereCoverConservativeAndEsdfPlanningEndToEnd) {
    // 1. Verify conservative sphere-cover encloses every corner/extremum for Sphere, Capsule, Cylinder, Box, Mesh.
    auto check_encloses = [](const std::vector<std::pair<gp::Vec3, double>>& sphs, const gp::Vec3& p) {
        for (const auto& [c, r] : sphs) {
            if ((p - c).norm() <= r + 1e-9) return true;
        }
        return false;
    };
    {
        gp::CollisionShape box_sh;
        box_sh.kind = 1;
        box_sh.box_half_size = gp::Vec3(0.03, 0.04, 0.18);
        const auto sphs = gp::esdf_detail::generate_shape_sphere_cover(box_sh);
        EXPECT_GE(sphs.size(), 3u);
        for (int sx : {-1, 1}) for (int sy : {-1, 1}) for (int sz : {-1, 1}) {
            EXPECT_TRUE(check_encloses(sphs, gp::Vec3(sx * 0.03, sy * 0.04, sz * 0.18)));
        }
    }
    {
        gp::CollisionShape cap_sh;
        cap_sh.kind = 4;
        cap_sh.radius = 0.05;
        cap_sh.height = 0.30;
        const auto sphs = gp::esdf_detail::generate_shape_sphere_cover(cap_sh);
        EXPECT_GE(sphs.size(), 2u);
        for (double z : {-0.15, -0.075, 0.0, 0.075, 0.15}) {
            EXPECT_TRUE(check_encloses(sphs, gp::Vec3(0.05, 0.0, z)));
            EXPECT_TRUE(check_encloses(sphs, gp::Vec3(0.0, -0.05, z)));
        }
        EXPECT_TRUE(check_encloses(sphs, gp::Vec3(0.0, 0.0, 0.20)));
        EXPECT_TRUE(check_encloses(sphs, gp::Vec3(0.0, 0.0, -0.20)));
    }
    {
        gp::CollisionShape cyl_sh;
        cyl_sh.kind = 3;
        cyl_sh.radius = 0.04;
        cyl_sh.height = 0.24;
        const auto sphs = gp::esdf_detail::generate_shape_sphere_cover(cyl_sh);
        EXPECT_GE(sphs.size(), 2u);
        EXPECT_TRUE(check_encloses(sphs, gp::Vec3(0.04, 0.0, 0.12)));
        EXPECT_TRUE(check_encloses(sphs, gp::Vec3(0.0, 0.04, -0.12)));
    }
    {
        gp::CollisionShape mesh_sh;
        mesh_sh.kind = 5;
        mesh_sh.hull_points = {
            gp::Vec3(-0.02, -0.02, -0.15), gp::Vec3(0.02, -0.02, -0.15),
            gp::Vec3(-0.02,  0.02, -0.15), gp::Vec3(0.02,  0.02, -0.15),
            gp::Vec3(-0.02, -0.02,  0.15), gp::Vec3(0.02, -0.02,  0.15),
            gp::Vec3(-0.02,  0.02,  0.15), gp::Vec3(0.02,  0.02,  0.15),
        };
        const auto sphs = gp::esdf_detail::generate_shape_sphere_cover(mesh_sh);
        EXPECT_GE(sphs.size(), 2u);
        for (const auto& v : mesh_sh.hull_points) {
            EXPECT_TRUE(check_encloses(sphs, v));
        }
    }

    // 2. End-to-end ESDF-only planning (zero static Coal pairs!) on the 4-DOF arm.
    auto world = make_upright_cup_arm_world();
    ASSERT_EQ(world->num_pairs(), 0);
    EXPECT_GT(world->num_link_spheres(), 0);
    auto snap_before = world->snapshot();
    const uint64_t ver_before = world->version();

    // Place a vertical voxel pillar centered at (x=0.70, y=0.0, z in [0.0, 0.8]) directly blocking yaw sweep from -0.8 to +0.8!
    const int nx = 30, ny = 30, nz = 20;
    const double res = 0.04;
    const gp::Vec3 origin(0.10, -0.60, 0.0);
    std::vector<uint8_t> occ(static_cast<size_t>(nx * ny * nz), 0);
    for (int ix = 0; ix < nx; ++ix) {
        const double x = origin(0) + (ix + 0.5) * res;
        for (int iy = 0; iy < ny; ++iy) {
            const double y = origin(1) + (iy + 0.5) * res;
            if (std::abs(x - 0.72) <= 0.07 && std::abs(y) <= 0.07) {
                for (int iz = 0; iz < nz; ++iz) {
                    occ[static_cast<size_t>((ix * ny + iy) * nz + iz)] = 1;
                }
            }
        }
    }
    world->set_occupancy_grid(occ.data(), nx, ny, nz, origin, res);
    EXPECT_TRUE(world->has_esdf());
    EXPECT_FALSE(snap_before->has_esdf());  // immutable CoW snapshot isolation!
    EXPECT_GT(world->version(), ver_before);

    Eigen::VectorXd q_start(4), q_goal(4);
    q_start << -0.75, -0.4, 0.8, -0.4;
    q_goal  <<  0.75, -0.4, 0.8, -0.4;

    // Straight line through the ESDF pillar must be rejected by validate_trajectory_collision!
    {
        auto snap = world->snapshot();
        gp::RowMatrixXd straight(2, 4);
        straight.row(0) = q_start.transpose();
        straight.row(1) = q_goal.transpose();
        std::vector<double> samples;
        gp::detail::build_segment_samples(straight, 1, true, samples);
        // Even with substeps=1 (endpoints free, mid-segment passes through pillar), ESDF continuous CCD catches it!
        const auto vres = snap->validate_trajectory_collision(
            straight.data(), 2, samples.data(), 2, 1, 0.002, 0.01, true, 5e-4,
            nullptr, nullptr, true);
        EXPECT_FALSE(vres.valid);
        EXPECT_NE(vres.reason.find("esdf"), std::string::npos) << vres.reason;
    }

    // MotionPlannerNative plans a smooth collision-free detour around the ESDF pillar (quintic + strict_ccd)!
    gp::MotionPlannerNative planner(world);
    gp::MotionPlanRequestNative req;
    req.start_q = q_start;
    req.goal_qs = {q_goal};
    req.config.waypoints = 14;
    req.config.margin = 0.002;
    req.config.has_world_margin = true;
    req.config.world_margin = 0.015;
    req.config.spline_order = 5;
    req.config.strict_ccd = true;
    req.config.rrt_timeout_s = 1.5;

    const auto plan_res = planner.plan(req);
    ASSERT_TRUE(plan_res.success) << plan_res.reason;
    EXPECT_EQ(plan_res.world_version, world->version());

    // Independent strict_ccd verification + direct sphere ESDF clearance check.
    {
        auto snap = world->snapshot();
        std::vector<double> samples;
        plan_res.trajectory.sample_segments(8, samples);
        const int64_t S = static_cast<int64_t>(samples.size() / 4);
        const auto vres = snap->validate_trajectory_collision(
            plan_res.trajectory.positions.data(), plan_res.trajectory.num_waypoints(),
            samples.data(), S, 8, 0.002, 0.015, true, 5e-4,
            plan_res.trajectory.times.data(), plan_res.trajectory.velocities.data(), true,
            plan_res.trajectory.accelerations.data(), plan_res.trajectory.spline_order);
        EXPECT_TRUE(vres.valid) << vres.reason;

        std::vector<double> sdists(static_cast<size_t>(S) * snap->esdf_spheres.size());
        snap->query_esdf_sphere_distances(samples.data(), S, sdists.data());
        for (double d : sdists) {
            EXPECT_GE(d, 0.015 - 1e-4);
        }
    }

    // 3. ACM override disabling ESDF on cup link allows straight-line path; re-enabling blocks it again.
    world->set_collision_enabled("cup_arm::cup", "::esdf", false);
    EXPECT_EQ(world->num_esdf_spheres(), 0);
    world->set_collision_enabled("cup_arm::cup", "::esdf", true);
    EXPECT_GT(world->num_esdf_spheres(), 0);

    // 4. Custom link spheres override and clear_esdf.
    world->set_link_spheres("cup_arm::cup", {{gp::Vec3::Zero(), 0.06}});
    EXPECT_EQ(world->num_esdf_spheres(), 1);
    world->clear_link_spheres("cup_arm::cup");
    EXPECT_EQ(world->num_esdf_spheres(), 1);  // auto sphere restored
    world->clear_esdf();
    EXPECT_FALSE(world->has_esdf());
}

TEST(MotionPlanningCpp, OccupiedVoxelClearanceBoundsAnalyticBoxes) {
    const double h = 0.1;
    const gp::Vec3 origin(-0.2, 0.1, 0.3);
    // Both a boundary cell and an internal cell. Probe edges, faces, corners and exterior.
    std::array<uint8_t, 27> occupied{};
    occupied[0] = occupied[13] = 1;
    const auto grid = gp::VoxelESDF::from_occupancy_grid(occupied.data(), 3, 3, 3, origin, h);
    for (int x = -3; x <= 16; ++x) for (int y = -3; y <= 16; ++y) for (int z = -3; z <= 16; ++z) {
        const gp::Vec3 p = origin + 0.25 * h * gp::Vec3(x, y, z);
        double exact = std::numeric_limits<double>::infinity();
        for (int i : {0, 1}) {
            const gp::Vec3 center = origin + gp::Vec3::Constant((i + 0.5) * h);
            const gp::Vec3 gap = (p - center).cwiseAbs().array() - 0.5 * h;
            exact = std::min(exact, gap.cwiseMax(0.0).norm());
        }
        ASSERT_LE(grid->collision_distance(p), exact + 1e-12) << p.transpose();
    }
    const auto inflated = gp::VoxelESDF::from_occupancy_grid(occupied.data(), 1, 1, 1, origin, h, 0.01, 0.2);
    const gp::Vec3 inside_inflation = origin + gp::Vec3(0.22, 0.05, 0.05);
    EXPECT_LT(inflated->query(inside_inflation), 0.0);
    EXPECT_LT(inflated->collision_distance(inside_inflation), 0.0);
    const std::array<int, 3> too_large{1 << 22, 1 << 22, 1 << 22};
    EXPECT_THROW(gp::VoxelESDF::from_point_cloud(nullptr, 0, h, origin, too_large), std::invalid_argument);

    gp::CollisionShape tiny;
    tiny.kind = 4;
    tiny.radius = 1e-6;
    tiny.height = 8e-7;
    const gp::Vec3 tip(0, 0, tiny.radius + 0.5 * tiny.height);
    const auto cover = gp::esdf_detail::generate_shape_sphere_cover(tiny);
    EXPECT_TRUE(std::any_of(cover.begin(), cover.end(), [&](const auto& sphere) {
        return (tip - sphere.first).norm() <= sphere.second;
    }));
}

TEST(MotionPlanningCpp, StartBoundaryRetimeCubicQuinticAndCounterexamples) {
    const Eigen::VectorXd vmax = (Eigen::VectorXd(2) << 2.0, 2.0).finished();
    const Eigen::VectorXd amax = (Eigen::VectorXd(2) << 6.0, 6.0).finished();
    const Eigen::VectorXd jmax = (Eigen::VectorXd(2) << 40.0, 40.0).finished();
    const Eigen::VectorXd lo = (Eigen::VectorXd(2) << -3.0, -3.0).finished();
    const Eigen::VectorXd hi = (Eigen::VectorXd(2) << 3.0, 3.0).finished();

    gp::RowMatrixXd pos(4, 2);
    pos << 0.0, 0.0,
           0.4, 0.2,
           0.8, 0.5,
           1.2, 0.8;

    // 1. Cubic TOPP with aligned, transverse, and braking start velocities.
    const std::vector<Eigen::Vector2d> test_v0s = {
        Eigen::Vector2d(1.2, 0.6),
        Eigen::Vector2d(0.0, -1.0),
        Eigen::Vector2d(-1.4, -0.5),
    };
    for (const auto& v0_2 : test_v0s) {
        Eigen::VectorXd v0 = v0_2;
        const auto traj = gp::retime_trajectory(
            pos, vmax, amax, true, false, 0.0, nullptr, nullptr, 3, &v0, nullptr, &lo, &hi);
        Eigen::VectorXd p0(2), v_eval(2), a_eval(2);
        traj.sample_single(0.0, p0, &v_eval, &a_eval);
        EXPECT_LT((p0 - pos.row(0).transpose()).lpNorm<Eigen::Infinity>(), 1e-12);
        EXPECT_LT((v_eval - v0).lpNorm<Eigen::Infinity>(), 1e-12);
        const auto chk = gp::check_trajectory_bounds(traj, vmax, amax, true, true, 1e-5, &lo, &hi);
        EXPECT_TRUE(chk.ok) << chk.reason;
    }

    // 2. Quintic with fixed start_velocity and optional start_acceleration (C^2 continuity at t=0).
    {
        Eigen::VectorXd v0 = (Eigen::VectorXd(2) << 0.8, -0.4).finished();
        Eigen::VectorXd a0 = (Eigen::VectorXd(2) << 1.5, -1.0).finished();
        const auto traj = gp::retime_trajectory(
            pos, vmax, amax, true, false, 0.0, nullptr, &jmax, 5, &v0, &a0, &lo, &hi);
        Eigen::VectorXd p0(2), v_eval(2), a_eval(2);
        traj.sample_single(0.0, p0, &v_eval, &a_eval);
        EXPECT_LT((p0 - pos.row(0).transpose()).lpNorm<Eigen::Infinity>(), 1e-12);
        EXPECT_LT((v_eval - v0).lpNorm<Eigen::Infinity>(), 1e-12);
        EXPECT_LT((a_eval - a0).lpNorm<Eigen::Infinity>(), 1e-12);
        const auto chk = gp::check_trajectory_bounds(traj, vmax, amax, true, true, 1e-5, &lo, &hi, &jmax, true);
        EXPECT_TRUE(chk.ok) << chk.reason;
    }

    // 3. Counterexample: duplicate first waypoint (q1 == q0) with non-zero start_velocity must NOT zero v(0).
    {
        gp::RowMatrixXd dup_pos(3, 2);
        dup_pos << 0.0, 0.0,
                   0.0, 0.0,
                   0.6, 0.4;
        Eigen::VectorXd v0 = (Eigen::VectorXd(2) << 0.8, -0.5).finished();
        const auto traj_c = gp::retime_trajectory(
            dup_pos, vmax, amax, true, false, 0.0, nullptr, nullptr, 3, &v0, nullptr, &lo, &hi);
        EXPECT_LT((traj_c.velocities.row(0).transpose() - v0).lpNorm<Eigen::Infinity>(), 1e-12);
        const auto chk_c = gp::check_trajectory_bounds(traj_c, vmax, amax, true, true, 1e-5, &lo, &hi);
        EXPECT_TRUE(chk_c.ok) << chk_c.reason;

        const auto traj_q = gp::retime_trajectory(
            dup_pos, vmax, amax, true, false, 0.0, nullptr, &jmax, 5, &v0, nullptr, &lo, &hi);
        EXPECT_LT((traj_q.velocities.row(0).transpose() - v0).lpNorm<Eigen::Infinity>(), 1e-12);
        const auto chk_q = gp::check_trajectory_bounds(traj_q, vmax, amax, true, true, 1e-5, &lo, &hi, &jmax, true);
        EXPECT_TRUE(chk_q.ok) << chk_q.reason;
    }

    // 4. Counterexample: start_acceleration on cubic spline_order == 3 must throw invalid_argument.
    {
        Eigen::VectorXd v0 = (Eigen::VectorXd(2) << 0.5, 0.0).finished();
        Eigen::VectorXd a0 = (Eigen::VectorXd(2) << 1.0, 0.0).finished();
        EXPECT_THROW(
            gp::retime_trajectory(pos, vmax, amax, true, false, 0.0, nullptr, nullptr, 3, &v0, &a0),
            std::invalid_argument);
    }

    // 5. Deterministic infeasible counterexample: joint already at +vmax with fixed a0 > 0
    // cannot have any C^2 curve within velocity limits, proving boundaries are preserved and rejected.
    {
        Eigen::VectorXd v0 = (Eigen::VectorXd(2) << 2.0, 0.0).finished();
        Eigen::VectorXd a0 = (Eigen::VectorXd(2) << 1.0, 0.0).finished();
        EXPECT_THROW(gp::retime_trajectory(pos, vmax, amax, true, false, 0.0, nullptr, &jmax,
                                           5, &v0, &a0, &lo, &hi), std::invalid_argument);
    }
}

TEST(MotionPlanningCpp, ExactHermiteSuffixSlicingAndAmbiguityDetection) {
    const Eigen::VectorXd vmax = (Eigen::VectorXd(2) << 2.0, 2.0).finished();
    const Eigen::VectorXd amax = (Eigen::VectorXd(2) << 6.0, 6.0).finished();
    const Eigen::VectorXd jmax = (Eigen::VectorXd(2) << 40.0, 40.0).finished();

    gp::RowMatrixXd pos(5, 2);
    pos << 0.0, 0.0,
           0.3, 0.4,
           0.7, 0.2,
           1.1, 0.8,
           1.4, 0.6;

    for (int order : {3, 5}) {
        const auto traj = gp::retime_trajectory(pos, vmax, amax, true, false, 0.0, nullptr, &jmax, order);
        const double t_anchor = 0.37 * traj.duration();
        const auto suffix = gp::slice_trajectory_suffix(traj, t_anchor);
        EXPECT_DOUBLE_EQ(suffix.times(0), 0.0);
        EXPECT_NEAR(suffix.duration(), traj.duration() - t_anchor, 1e-12);

        Eigen::VectorXd p_orig(2), v_orig(2), a_orig(2);
        Eigen::VectorXd p_suf(2), v_suf(2), a_suf(2);
        for (int k = 0; k <= 25; ++k) {
            const double dt = suffix.duration() * (static_cast<double>(k) / 25.0);
            traj.sample_single(t_anchor + dt, p_orig, &v_orig, &a_orig);
            suffix.sample_single(dt, p_suf, &v_suf, &a_suf);
            EXPECT_LT((p_orig - p_suf).lpNorm<Eigen::Infinity>(), 1e-11);
            EXPECT_LT((v_orig - v_suf).lpNorm<Eigen::Infinity>(), 1e-10);
            if (order == 5) {
                EXPECT_LT((a_orig - a_suf).lpNorm<Eigen::Infinity>(), 1e-9);
            }
        }
    }

    // Reversal trajectory (0 -> 1 -> 0) queried with q=0.5, dq=0.0 produces multiple matches -> ambiguous == true!
    gp::RowMatrixXd rev_pos(5, 2);
    rev_pos << 0.0, 0.0,
               0.5, 0.0,
               1.0, 0.0,
               0.5, 0.0,
               0.0, 0.0;
    const auto rev_traj = gp::retime_trajectory(rev_pos, vmax, amax, true, false, 0.0, nullptr, nullptr, 3);
    const Eigen::VectorXd q_mid = (Eigen::VectorXd(2) << 0.5, 0.0).finished();
    const Eigen::VectorXd dq_zero = Eigen::VectorXd::Zero(2);
    const auto match = gp::find_anchor_on_trajectory(rev_traj, q_mid, dq_zero);
    EXPECT_TRUE(match.ambiguous);
}

TEST(MotionPlanningCpp, AnchorDistinguishesLoopsPausesAndUniqueStates) {
    // q(u) = (u-1/4)(u-1/2)(u-3/4) passes through the same (q,dq) twice
    // inside one segment. At the middle crossing the velocity has opposite sign.
    gp::TrajectoryNative traj;
    traj.times = Eigen::Vector2d(0., 1.);
    traj.positions = Eigen::Vector2d(-3./32., 3./32.);
    traj.velocities = Eigen::Vector2d::Constant(11./16.);
    traj.accelerations = Eigen::Vector2d(-3., 3.);
    Eigen::VectorXd q, dq;
    for (int order : {3, 5}) {
        traj.spline_order = order;
        traj.sample_single(0.25, q, &dq);
        EXPECT_TRUE(gp::find_anchor_on_trajectory(traj, q, dq).ambiguous);
        traj.sample_single(0.5, q, &dq);
        auto unique = gp::find_anchor_on_trajectory(traj, q, dq);
        EXPECT_FALSE(unique.ambiguous);
        EXPECT_NEAR(unique.t_anchor, 0.5, 1e-13);
    }
    traj.positions.setZero();
    traj.velocities.setZero();
    traj.accelerations.setZero();
    traj.sample_single(0., q, &dq);
    EXPECT_TRUE(gp::find_anchor_on_trajectory(traj, q, dq).ambiguous);
    traj.times.setZero();
    EXPECT_FALSE(gp::find_anchor_on_trajectory(traj, q, dq).ambiguous);
}

TEST(MotionPlanningCpp, ReactiveReplanningHierarchyFallbackAndBudget) {
    auto world = make_upright_cup_arm_world();
    gp::MotionPlannerNative planner(world);

    const Eigen::VectorXd start = (Eigen::VectorXd(4) << -0.75, -0.4, 0.8, -0.4).finished();
    const Eigen::VectorXd goal = (Eigen::VectorXd(4) << 0.75, -0.4, 0.8, -0.4).finished();

    gp::MotionPlanRequestNative init_req;
    init_req.start_q = start;
    init_req.goal_qs = {goal};
    init_req.config.waypoints = 14;
    init_req.config.margin = 0.002;
    init_req.config.has_world_margin = true;
    init_req.config.world_margin = 0.01;
    init_req.config.stop_at_endpoints = true;
    init_req.config.strict_ccd = true;
    const auto init_res = planner.plan(init_req);
    ASSERT_TRUE(init_res.success) << init_res.reason;

    const double t_cut = 0.30 * init_res.trajectory.duration();
    Eigen::VectorXd q_now(4), dq_now(4), ddq_now(4);
    init_res.trajectory.sample_single(t_cut, q_now, &dq_now, &ddq_now);

    // 1. Exact state + unchanged world -> direct exact Hermite suffix reuse.
    {
        gp::ReplanRequestNative rreq;
        rreq.q_now = q_now;
        rreq.dq_now = dq_now;
        rreq.has_prev_traj = true;
        rreq.prev_traj = init_res.trajectory;
        rreq.has_t_on_prev = true;
        rreq.t_on_prev = t_cut;
        rreq.config = init_req.config;
        const auto rres = planner.replan(rreq);
        ASSERT_TRUE(rres.success) << rres.reason;
        EXPECT_EQ(rres.diagnostics.seed_strategy, "reused_prev");
        EXPECT_EQ(rres.world_version, world->version());
        Eigen::VectorXd p0(4), v0(4);
        rres.trajectory.sample_single(0.0, p0, &v0);
        EXPECT_LT((p0 - q_now).lpNorm<Eigen::Infinity>(), 1e-6);
        EXPECT_LT((v0 - dq_now).lpNorm<Eigen::Infinity>(), 1e-5);
    }

    // 2. Measured state drift beyond numerical tolerance -> disables reuse, runs warm-start SQP from exact q_now, dq_now.
    {
        Eigen::VectorXd q_drifted = q_now;
        q_drifted(1) += 0.015;
        gp::ReplanRequestNative rreq;
        rreq.q_now = q_drifted;
        rreq.dq_now = dq_now;
        rreq.has_prev_traj = true;
        rreq.prev_traj = init_res.trajectory;
        rreq.has_t_on_prev = true;
        rreq.t_on_prev = t_cut;
        rreq.config = init_req.config;
        const auto rres = planner.replan(rreq);
        ASSERT_TRUE(rres.success) << rres.reason;
        EXPECT_EQ(rres.diagnostics.seed_strategy, "warm_start");
        Eigen::VectorXd p0(4), v0(4);
        rres.trajectory.sample_single(0.0, p0, &v0);
        EXPECT_LT((p0 - q_drifted).lpNorm<Eigen::Infinity>(), 1e-9);
        EXPECT_LT((v0 - dq_now).lpNorm<Eigen::Infinity>(), 1e-9);
    }

    // 3. Locked inactive joint with non-zero start_velocity -> boundary conflict failure.
    {
        gp::ReplanRequestNative rreq;
        rreq.q_now = q_now;
        rreq.dq_now = dq_now;
        rreq.dq_now(3) = 0.25;
        rreq.has_prev_traj = true;
        rreq.prev_traj = init_res.trajectory;
        rreq.active_mask = {1, 1, 1, 0};
        rreq.config = init_req.config;
        const auto rres = planner.replan(rreq);
        EXPECT_FALSE(rres.success);
        EXPECT_NE(rres.reason.find("locked joint"), std::string::npos);
    }

    // 4. Dynamic obstacle spawns right on the old path -> replans smoothly around it while preserving (q_now, dq_now).
    {
        add_box_obstacle(*world, "dynamic_wall", gp::Vec3(0.14, 0.14, 0.60), gp::Vec3(0.72, 0.0, 0.40));

        gp::ReplanRequestNative rreq;
        rreq.q_now = q_now;
        rreq.dq_now = dq_now;
        rreq.has_prev_traj = true;
        rreq.prev_traj = init_res.trajectory;
        rreq.has_t_on_prev = true;
        rreq.t_on_prev = t_cut;
        rreq.config = init_req.config;
        rreq.time_budget_s = 0.5;
        const auto rres = planner.replan(rreq);
        ASSERT_TRUE(rres.success) << rres.reason;
        EXPECT_NE(rres.diagnostics.seed_strategy, "reused_prev");
        EXPECT_EQ(rres.world_version, world->version());
        Eigen::VectorXd p0(4), v0(4);
        rres.trajectory.sample_single(0.0, p0, &v0);
        EXPECT_LT((p0 - q_now).lpNorm<Eigen::Infinity>(), 1e-9);
        EXPECT_LT((v0 - dq_now).lpNorm<Eigen::Infinity>(), 1e-9);

        // Verify strict_ccd on the replanned trajectory!
        auto snap = world->snapshot();
        std::vector<double> samples;
        rres.trajectory.sample_segments(8, samples);
        const int64_t S = static_cast<int64_t>(samples.size() / 4);
        const auto vchk = snap->validate_trajectory_collision(
            rres.trajectory.positions.data(), rres.trajectory.num_waypoints(),
            samples.data(), S, 8, 0.002, 0.01, true, 5e-4,
            rres.trajectory.times.data(), rres.trajectory.velocities.data(), true,
            rres.trajectory.accelerations.data(), rres.trajectory.spline_order);
        EXPECT_TRUE(vchk.valid) << vchk.reason;

        // 5. Tiny time_budget_s expires cleanly with timed_out == true.
        rreq.time_budget_s = 1e-6;
        const auto tres = planner.replan(rreq);
        EXPECT_FALSE(tres.success);
        EXPECT_TRUE(tres.diagnostics.timed_out);
        EXPECT_NE(tres.reason.find("budget"), std::string::npos);
    }
}

TEST(MotionPlanningCpp, GpuSceneExportMatchesSnapshot) {
    auto world = make_upright_cup_arm_world();
    add_box_obstacle(*world, "box_obs", gp::Vec3(0.20, 0.20, 0.40), gp::Vec3(0.70, 0.15, 0.30));

    // Attach an occupancy grid ESDF.
    std::vector<uint8_t> occ(8 * 8 * 8, 0);
    occ[(4 * 8 + 4) * 8 + 4] = 1;
    world->set_occupancy_grid(occ.data(), 8, 8, 8, gp::Vec3(-0.2, -0.2, 0.0), 0.1, 1.0, 0.02);

    auto snap = world->snapshot();
    const auto exp = snap->export_gpu_scene();
    EXPECT_EQ(exp.version, snap->version);
    EXPECT_EQ(exp.topology_version, snap->topology_version);
    EXPECT_EQ(exp.num_bodies, snap->kin.num_bodies());
    EXPECT_EQ(exp.num_joints, snap->kin.num_joints());
    EXPECT_GE(exp.num_spheres, static_cast<int>(snap->link_spheres.size()));
    int esdf_active_cnt = 0;
    for (uint8_t flag : exp.sphere_esdf_active) esdf_active_cnt += (flag != 0 ? 1 : 0);
    EXPECT_EQ(esdf_active_cnt, static_cast<int>(snap->esdf_spheres.size()));
    EXPECT_EQ(exp.num_static, 1);
    EXPECT_TRUE(exp.has_esdf);
    EXPECT_EQ(exp.esdf_nx, 8);
    EXPECT_EQ(exp.esdf_ny, 8);
    EXPECT_EQ(exp.esdf_nz, 8);
    EXPECT_EQ(exp.esdf_from_occupancy, 1);
    EXPECT_NEAR(exp.esdf_inflation_radius, 0.02f, 1e-6f);
    EXPECT_FALSE(exp.static_sphere_pairs.empty());

    // Disabling a link against the static obstacle via ACM must remove its pairs in GPU export too.
    const size_t pairs_before = exp.static_sphere_pairs.size();
    ASSERT_FALSE(snap->link_spheres.empty());
    std::string static_lk;
    for (const auto& ws : snap->shapes) {
        if (ws.body_id < 0) { static_lk = ws.link_key; break; }
    }
    ASSERT_FALSE(static_lk.empty());
    world->set_collision_enabled(snap->link_spheres[0].link_key, static_lk, false);
    const auto exp2 = world->snapshot()->export_gpu_scene();
    EXPECT_LT(exp2.static_sphere_pairs.size(), pairs_before);
}

TEST(MotionPlanningCpp, BatchCandidateVerificationEnforcesFullRequest) {
    // 2-DOF prismatic arm: joint 0 moves along X, joint 1 moves along Y.
    auto world = std::make_shared<gp::PlanningWorld>();
    std::vector<int> parent = {-1, 0, 1};
    std::vector<int> kinds = {0, 3, 3};
    std::vector<int> joint_idx = {-1, 0, 1};
    std::vector<gp::Mat3> a_rot(3, gp::Mat3::Identity());
    std::vector<gp::Vec3> a_pos(3, gp::Vec3::Zero());
    std::vector<gp::Mat3> b_rot(3, gp::Mat3::Identity());
    std::vector<gp::Vec3> b_pos(3, gp::Vec3::Zero());
    std::vector<gp::Vec3> axes = {gp::Vec3::Zero(), gp::Vec3::UnitX(), gp::Vec3::UnitY()};
    std::vector<gp::KinematicsModel::Branch> branches = {{"slide", 0, gp::Vec3::Zero(), gp::Mat3::Identity()}};
    std::vector<std::string> body_names = {"slide::base", "slide::car_x", "slide::ee"};
    std::vector<std::string> joint_names = {"slide::jx", "slide::jy"};
    Eigen::VectorXd lo(2), hi(2), vmax(2), amax(2), q0(2);
    lo << -1.0, -1.0;
    hi << 1.0, 1.0;
    vmax << 2.0, 2.0;
    amax << 4.0, 4.0;
    q0 << -0.8, 0.0;
    std::unordered_map<std::string, int> link_index = {{"slide::base", 0}, {"slide::car_x", 1}, {"slide::ee", 2}};
    world->init_kinematics(parent, kinds, joint_idx, a_rot, a_pos, b_rot, b_pos, axes, branches,
                           body_names, joint_names, lo, hi, vmax, amax, q0, link_index);

    auto ee_shape = std::make_shared<gp::CollisionShape>();
    ee_shape->label = "ee_sphere";
    ee_shape->kind = 2;
    ee_shape->radius = 0.04;
    ee_shape->convex = std::make_shared<coal::Sphere>(0.04);
    ee_shape->finalize_bounds();
    gp::WorldShape ws;
    ws.name = "slide/ee/sphere";
    ws.link_key = "slide::ee";
    ws.body_id = 2;
    ws.local_frame = gp::Frame::Zero();
    ws.local_frame.leftCols<3>().setIdentity();
    ws.shape = ee_shape;
    world->add_shape(std::move(ws));

    gp::MotionPlannerNative planner(world);
    auto snap = world->snapshot();

    gp::MotionPlanRequestNative req;
    req.start_q = Eigen::Vector2d(-0.8, 0.0);
    req.goal_qs = {Eigen::Vector2d(0.2, 0.0)};
    req.config.waypoints = 6;
    req.config.strict_ccd = true;
    req.config.margin = 0.005;
    req.config.world_margin = 0.005;
    // Specify intermediate waypoint 2 at x = -0.45 m.
    req.joint_targets.emplace_back(2, Eigen::Vector2d(-0.45, 0.0));

    // Candidate 0: collision-free, valid endpoints, but misses waypoint 2 by 10 cm (x = -0.55 m).
    gp::RowMatrixXd bad_via(6, 2);
    bad_via << -0.80, 0.0,
               -0.68, 0.0,
               -0.55, 0.0,
               -0.30, 0.0,
               -0.05, 0.0,
                0.20, 0.0;

    // Candidate 1: satisfies waypoint 2 exactly (x = -0.45 m).
    gp::RowMatrixXd good_via(6, 2);
    good_via << -0.80, 0.0,
                -0.62, 0.0,
                -0.45, 0.0,
                -0.23, 0.0,
                -0.01, 0.0,
                 0.20, 0.0;

    // 1. Only bad candidate with cpu_fallback_on_fail=false -> must be strictly rejected!
    {
        gp::CandidateBatchItemNative item;
        item.request = req;
        item.candidates.push_back({bad_via, 0, "gpu_lbfgs", false, {}});
        const auto res = planner.finalize_candidates_batch(*snap, {item}, false);
        ASSERT_EQ(res.size(), 1u);
        EXPECT_FALSE(res[0].plan.success);
        EXPECT_EQ(res[0].accepted_candidate_index, -1);
        EXPECT_FALSE(res[0].used_cpu_fallback);
        EXPECT_NE(res[0].plan.reason.find("waypoint 2"), std::string::npos);
    }

    // 2. Ranked [bad_via, good_via] -> rejects candidate 0 and accepts candidate 1 without CPU fallback!
    {
        gp::CandidateBatchItemNative item;
        item.request = req;
        item.candidates.push_back({bad_via, 0, "gpu_lbfgs", false, {}});
        item.candidates.push_back({good_via, 0, "gpu_lbfgs", false, {}});
        const auto res = planner.finalize_candidates_batch(*snap, {item}, false);
        ASSERT_EQ(res.size(), 1u);
        ASSERT_TRUE(res[0].plan.success) << res[0].plan.reason;
        EXPECT_EQ(res[0].accepted_candidate_index, 1);
        EXPECT_FALSE(res[0].used_cpu_fallback);
        const int wp2 = res[0].plan.waypoint_indices[2];
        EXPECT_NEAR(res[0].plan.trajectory.positions(wp2, 0), -0.45, 1e-4);
    }

    // FP32 clamping cannot turn an out-of-bounds request into a valid endpoint.
    for (bool test_start : {true, false}) {
        gp::CandidateBatchItemNative item;
        item.request = req;
        gp::RowMatrixXd knots = good_via;
        if (test_start) {
            item.request.start_q(0) = -1.00005;
            knots(0, 0) = -1.;
        } else {
            item.request.goal_qs.front()(0) = 1.00005;
            knots(knots.rows() - 1, 0) = 1.;
        }
        item.candidates.push_back({knots, 0, "gpu_lbfgs", false, {}});
        const auto res = planner.finalize_candidates_batch(*snap, {item}, false);
        EXPECT_FALSE(res.front().plan.success);
        EXPECT_NE(res.front().plan.reason.find("joint limits"), std::string::npos);
    }

    // 3. Locked inactive joint moved -> strictly rejected even if collision-free.
    {
        gp::MotionPlanRequestNative lock_req = req;
        lock_req.joint_targets.clear();
        lock_req.active_mask = {1, 0};  // lock jy at 0.0
        gp::RowMatrixXd drifted = good_via;
        drifted(2, 1) = 0.05;
        gp::CandidateBatchItemNative item;
        item.request = lock_req;
        item.candidates.push_back({drifted, 0, "gpu_lbfgs", false, {}});
        const auto res = planner.finalize_candidates_batch(*snap, {item}, false);
        EXPECT_FALSE(res[0].plan.success);
        EXPECT_NE(res[0].plan.reason.find("locked joint"), std::string::npos);
    }

    // 4. All candidates fail + cpu_fallback_on_fail=true -> falls back cleanly to C++ planner.
    {
        gp::CandidateBatchItemNative item;
        item.request = req;
        item.candidates.push_back({bad_via, 0, "gpu_lbfgs", false, {}});
        const auto res = planner.finalize_candidates_batch(*snap, {item}, true);
        ASSERT_EQ(res.size(), 1u);
        ASSERT_TRUE(res[0].plan.success) << res[0].plan.reason;
        EXPECT_EQ(res[0].accepted_candidate_index, -1);
        EXPECT_TRUE(res[0].used_cpu_fallback);
        const int wp2 = res[0].plan.waypoint_indices[2];
        EXPECT_NEAR(res[0].plan.trajectory.positions(wp2, 0), -0.45, 1e-4);
    }
}

TEST(MotionPlanningCpp, MeshShapeConvexHullAndDegeneracy) {
    // 1. Collinear vertices must throw explicitly (matching Python world.py).
    {
        std::vector<gp::Vec3> verts = {{0, 0, 0}, {1, 0, 0}, {2, 0, 0}};
        std::vector<uint32_t> idxs = {0, 1, 2};
        EXPECT_THROW(gp::make_mesh_shape("collinear", verts, idxs), std::invalid_argument);
    }

    // 2. Coplanar polygon produces exact 2D convex hull without throwing or falling back to bloated OBB.
    {
        std::vector<gp::Vec3> verts = {
            {0.0, 0.0, 0.5}, {1.0, 0.0, 0.5}, {1.0, 1.0, 0.5},
            {0.0, 1.0, 0.5}, {0.5, 0.5, 0.5}  // interior point must be dropped from hull
        };
        std::vector<uint32_t> idxs = {0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4};
        auto sh = gp::make_mesh_shape("coplanar_quad", verts, idxs);
        ASSERT_NE(sh, nullptr);
        EXPECT_EQ(sh->kind, 5);
        EXPECT_EQ(sh->hull_points.size(), 4u);
        EXPECT_NE(sh->convex, nullptr);
        EXPECT_NE(sh->original, nullptr);
    }

    // 3. 3D non-convex L-shaped mesh: exact 3D convex hull + exact BVH original preserves concave notch.
    {
        // Build an L-shape extruded along Z: two boxes [0..1, 0..0.2] and [0..0.2, 0.2..1.0], Z in [0..0.4].
        // Point (0.7, 0.7, 0.2) is outside the L-shape and outside the convex hull of the L-shape?
        // Actually (0.7, 0.7) is OUTSIDE the diagonal (1,0.2)-(0.2,1) (x+y=1.4 > 1.2)!
        // An AABB/OBB [0..1, 0..1] would falsely cover (0.7, 0.7, 0.2), whereas the exact 3D convex hull does not!
        std::vector<gp::Vec3> verts;
        std::vector<uint32_t> idxs;
        auto add_box = [&](double x0, double x1, double y0, double y1, double z0, double z1) {
            const uint32_t base = static_cast<uint32_t>(verts.size());
            verts.push_back({x0, y0, z0}); verts.push_back({x1, y0, z0});
            verts.push_back({x1, y1, z0}); verts.push_back({x0, y1, z0});
            verts.push_back({x0, y0, z1}); verts.push_back({x1, y0, z1});
            verts.push_back({x1, y1, z1}); verts.push_back({x0, y1, z1});
            const uint32_t tris[36] = {
                0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7,
                0, 1, 5, 0, 5, 4, 2, 3, 7, 2, 7, 6,
                0, 4, 7, 0, 7, 3, 1, 2, 6, 1, 6, 5
            };
            for (uint32_t t : tris) idxs.push_back(base + t);
        };
        add_box(0.0, 1.0, 0.0, 0.2, 0.0, 0.4);
        add_box(0.0, 0.2, 0.2, 1.0, 0.0, 0.4);

        auto l_shape = gp::make_mesh_shape("l_bracket", verts, idxs);
        auto probe = gp::make_sphere_shape("probe", 0.05);
        gp::Frame f_id = gp::Frame::Zero();
        f_id.leftCols<3>() = gp::Mat3::Identity();
        gp::Frame f_probe = f_id;
        f_probe.col(3) = gp::Vec3(0.75, 0.75, 0.2);  // inside AABB [0..1]^2, outside true convex hull (x+y <= 1.2)
        double dist_cvx[10] = {};
        gp::eval_coal_distance(*l_shape, *probe, f_id.data(), f_probe.data(), false, 10.0, dist_cvx);
        EXPECT_GT(dist_cvx[0], 0.10) << "True 3D convex hull must leave outside corner open (unlike AABB/OBB)";
    }
}

TEST(MotionPlanningCpp, PreviewIKPreservesCollidingCandidateAndESDF) {
    // 2-DOF planar XY slider arm with box obstacle at (0.5, 0.0, 0.0) of size 0.2^3.
    gp::PlanningWorld world;
    std::vector<int> parent = {-1, 0, 1};
    std::vector<int> kinds = {4, 3, 3};
    std::vector<int> jidx = {-1, 0, 1};
    std::vector<gp::Mat3> a_rot(3, gp::Mat3::Identity());
    std::vector<gp::Vec3> a_pos(3, gp::Vec3::Zero());
    std::vector<gp::Mat3> b_rot(3, gp::Mat3::Identity());
    std::vector<gp::Vec3> b_pos(3, gp::Vec3::Zero());
    std::vector<gp::Vec3> axes = {gp::Vec3::UnitX(), gp::Vec3::UnitX(), gp::Vec3::UnitY()};
    std::vector<gp::KinematicsModel::Branch> branches = {{"arm", 0, gp::Vec3::Zero(), gp::Mat3::Identity()}};
    std::vector<std::string> bnames = {"arm::base", "arm::x", "arm::ee"};
    std::vector<std::string> jnames = {"arm::jx", "arm::jy"};
    Eigen::VectorXd lo(2), hi(2), vel(2), acc(2), init_q(2);
    lo << -1.0, -1.0;
    hi << 1.0, 1.0;
    vel << 2.0, 2.0;
    acc << 5.0, 5.0;
    init_q << 0.0, 0.0;
    std::unordered_map<std::string, int> lmap = {{"arm::base", 0}, {"arm::x", 1}, {"arm::ee", 2}};
    world.init_kinematics(parent, kinds, jidx, a_rot, a_pos, b_rot, b_pos, axes,
                          branches, bnames, jnames, lo, hi, vel, acc, init_q, lmap);
    {
        gp::WorldShape ee_ws;
        ee_ws.name = "arm/ee";
        ee_ws.link_key = "arm::ee";
        ee_ws.body_id = 2;
        ee_ws.local_frame = gp::Frame::Zero();
        ee_ws.local_frame.leftCols<3>() = gp::Mat3::Identity();
        ee_ws.layer = 1;
        ee_ws.mask = 1;
        ee_ws.shape = gp::make_sphere_shape("ee_sphere", 0.05);
        world.add_shape(std::move(ee_ws));
    }
    {
        gp::WorldShape box_ws;
        box_ws.name = "wall_box";
        box_ws.link_key = "::wall";
        box_ws.body_id = -1;
        box_ws.local_frame = gp::Frame::Zero();
        box_ws.local_frame.leftCols<3>() = gp::Mat3::Identity();
        box_ws.local_frame.col(3) = gp::Vec3(0.5, 0.0, 0.0);
        box_ws.layer = 1;
        box_ws.mask = 1;
        box_ws.shape = gp::make_box_shape("wall_box", gp::Vec3(0.2, 0.2, 0.2));
        world.add_shape(std::move(box_ws));
    }

    auto snap = world.snapshot();
    std::vector<uint8_t> mask = {1, 1};
    gp::PreviewIKConfigNative cfg;
    cfg.check_rotation = false;
    cfg.margin = 0.0;
    cfg.world_margin = 0.01;

    // 1. Free space -> Ok (green)
    auto ok_res = gp::solve_ik_preview_on_snapshot(
        *snap, 2, gp::Vec3::Zero(), gp::Mat3::Identity(),
        gp::Vec3(0.1, 0.4, 0.0), gp::Mat3::Identity(), init_q, mask, cfg);
    EXPECT_EQ(ok_res.status, gp::PreviewIKStatus::Ok);
    EXPECT_LT(ok_res.pos_err, 1e-3);
    EXPECT_GT(ok_res.min_distance, 0.01);

    // 2. Inside box -> Collision (orange), MUST preserve colliding q reaching target + witness!
    auto col_res = gp::solve_ik_preview_on_snapshot(
        *snap, 2, gp::Vec3::Zero(), gp::Mat3::Identity(),
        gp::Vec3(0.5, 0.0, 0.0), gp::Mat3::Identity(), ok_res.q, mask, cfg);
    EXPECT_EQ(col_res.status, gp::PreviewIKStatus::Collision);
    ASSERT_EQ(col_res.q.size(), 2);
    EXPECT_NEAR(col_res.q(0), 0.5, 2e-3);
    EXPECT_NEAR(col_res.q(1), 0.0, 2e-3);
    EXPECT_LT(col_res.min_distance, 0.0);
    EXPECT_FALSE(col_res.collision_pair.empty());
    EXPECT_TRUE(col_res.has_witness);

    EXPECT_NEAR((col_res.witness_a - gp::Vec3(col_res.q(0), col_res.q(1), 0.0)).norm(), 0.05, 1e-5);
    EXPECT_NEAR((col_res.witness_b - gp::Vec3(0.5, 0.0, 0.0)).cwiseAbs().maxCoeff(), 0.10, 1e-5);

    // 3. Outside joint limits -> PoseNotSolved (red)
    auto far_res = gp::solve_ik_preview_on_snapshot(
        *snap, 2, gp::Vec3::Zero(), gp::Mat3::Identity(),
        gp::Vec3(2.5, 0.0, 0.0), gp::Mat3::Identity(), ok_res.q, mask, cfg);
    EXPECT_EQ(far_res.status, gp::PreviewIKStatus::PoseNotSolved);
    EXPECT_GT(far_res.pos_err, 1.0);
}

TEST(MotionPlanningCpp, CooperativeCancelAndSampledSplineClearance) {
    auto world = make_planar_arm_world();
    {
        gp::WorldShape obs;
        obs.name = "mid_obstacle";
        obs.link_key = "::obs";
        obs.body_id = -1;
        obs.local_frame = gp::Frame::Zero();
        obs.local_frame.leftCols<3>() = gp::Mat3::Identity();
        obs.local_frame.col(3) = gp::Vec3(0.45, 0.45, 0.0);
        obs.layer = 1;
        obs.mask = 1;
        obs.shape = gp::make_sphere_shape("mid_obstacle", 0.08);
        world->add_shape(std::move(obs));
    }
    auto snap = world->snapshot();
    gp::MotionPlannerNative planner(world);

    const Eigen::VectorXd q_start = (Eigen::VectorXd(2) << -0.3, 0.2).finished();
    const Eigen::VectorXd q_goal = (Eigen::VectorXd(2) << 1.1, 0.4).finished();

    // 1. Pre-cancelled pose-goal request must cancel cleanly before endpoint IK / SQP.
    {
        std::atomic<bool> cancel{true};
        gp::MotionPlanRequestNative req;
        req.start_q = q_start;
        req.goal_is_pose = true;
        gp::PoseConstraintSpec tgt;
        tgt.link_id = 3;
        tgt.has_position = true;
        tgt.position = gp::Vec3(0.2, 0.7, 0.0);
        tgt.pos_tol = gp::Vec3::Constant(1e-3);
        req.goal_pose_sets = {{tgt}};
        req.config.num_seeds = 1;
        const auto res = planner.plan_with_snapshot(*snap, req, nullptr, &cancel);
        EXPECT_FALSE(res.success);
        EXPECT_TRUE(res.diagnostics.cancelled);
        EXPECT_FALSE(res.diagnostics.timed_out);
    }

    // 2. Single-seed SQP (B == 1) and BiRRT honor cancel_flag cleanly.
    {
        std::atomic<bool> cancel{true};
        gp::MotionPlanRequestNative req;
        req.start_q = q_start;
        req.goal_qs = {q_goal};
        req.config.num_seeds = 1;
        const auto res = planner.plan_with_snapshot(*snap, req, nullptr, &cancel);
        EXPECT_FALSE(res.success);
        EXPECT_TRUE(res.diagnostics.cancelled);
        EXPECT_FALSE(res.diagnostics.timed_out);

        const std::vector<uint8_t> mask = {1, 1};
        const auto rrt = snap->plan_birrt(q_start, q_goal, mask, 0.002, 0.01, 0.2, 1000, 1.0, 42, true, 16, 16, &cancel);
        EXPECT_FALSE(rrt.success);
        EXPECT_TRUE(rrt.cancelled);
    }

    // 3. Multi-seed race without external cancel succeeds with cancelled == false,
    // and evaluate_trajectory_sampled_clearance reports finite clearance & world witnesses on the final spline.
    {
        std::atomic<bool> cancel{false};
        gp::MotionPlanRequestNative req;
        req.start_q = q_start;
        req.goal_qs = {q_goal};
        req.config.num_seeds = 3;
        req.config.first_feasible = true;
        req.config.strict_ccd = true;
        req.config.margin = 0.002;
        req.config.has_world_margin = true;
        req.config.world_margin = 0.01;
        const auto res = planner.plan_with_snapshot(*snap, req, nullptr, &cancel);
        ASSERT_TRUE(res.success) << res.reason;
        EXPECT_FALSE(res.diagnostics.cancelled);
        EXPECT_FALSE(res.diagnostics.timed_out);

        const auto clearance = gp::evaluate_trajectory_sampled_clearance(
            *snap, res.trajectory, req.config.margin, req.config.world_margin, 8, true, &cancel);
        EXPECT_TRUE(clearance.valid);
        EXPECT_FALSE(clearance.mesh_intersection);
        EXPECT_GT(clearance.min_distance, 0.0);
        EXPECT_GE(clearance.worst_time, 0.0);
        EXPECT_LE(clearance.worst_time, res.trajectory.duration() + 1e-9);
        EXPECT_FALSE(clearance.shape_pair.empty());
        EXPECT_TRUE(clearance.has_witness);
        EXPECT_GT((clearance.witness_a - clearance.witness_b).norm(), 0.0);
    }
}

TEST(MotionPlanningCpp, CancelDuringDirectManifoldResampling) {
    const auto world = make_planar_arm_world();
    const auto snap = world->snapshot();
    gp::PoseConstraintSpec upright;
    upright.link_id = 3;
    upright.has_rotation = true;
    upright.rotation = gp::Mat3::Identity();
    upright.rot_tol = gp::Vec3(0.05, 0.05, std::numeric_limits<double>::infinity());
    const Eigen::Vector2d start(0.0, 0.0), goal(0.1, 0.0);
    std::atomic<bool> stop{false};
    std::thread cancel([&stop] {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        stop.store(true);
    });
    const auto result = gp::plan_constrained_birrt(*snap, start, goal, {upright}, {1, 1},
            0.002, 0.01, 0.2, 1000, 5.0, 42, true, 16, 250000, &stop);
    cancel.join();
    EXPECT_TRUE(result.cancelled);
    EXPECT_FALSE(result.success);
    EXPECT_TRUE(result.waypoints.empty());
    EXPECT_TRUE(result.dense_waypoints.empty());
}

TEST(MotionPlanningCpp, ToppraRetimerBackendAndPlanIntegration) {
    if (!gp::gobot_planning_has_toppra()) {
        gp::RowMatrixXd q(2, 1);
        q << 0.0, 1.0;
        const Eigen::VectorXd ones = Eigen::VectorXd::Ones(1);
        EXPECT_THROW(
            gp::retime_trajectory(q, ones, ones, true, false, 0.0, nullptr, nullptr, 3, nullptr, nullptr, nullptr, nullptr,
                                  gp::RetimerType::Toppra),
            std::runtime_error);
        GTEST_SKIP() << "Built with GOB_BUILD_TOPPRA=OFF";
    }

    // 1. 1-DOF analytic time optimality: distance 1 rad, vmax = 1 rad/s, amax = 1 rad/s^2 -> 2.00 s.
    {
        gp::RowMatrixXd q(2, 1);
        q << 0.0, 1.0;
        const Eigen::VectorXd vmax = Eigen::VectorXd::Constant(1, 1.0);
        const Eigen::VectorXd amax = Eigen::VectorXd::Constant(1, 1.0);
        const auto traj = gp::retime_trajectory(
            q, vmax, amax, true, false, 0.0, nullptr, nullptr, 3, nullptr, nullptr, nullptr, nullptr,
            gp::RetimerType::Toppra);
        EXPECT_NEAR(traj.duration(), 2.0, 1e-3);
        EXPECT_NEAR(traj.positions(0, 0), 0.0, 1e-12);
        EXPECT_NEAR(traj.positions(traj.num_waypoints() - 1, 0), 1.0, 1e-12);
        EXPECT_NEAR(traj.velocities(0, 0), 0.0, 1e-12);
        EXPECT_NEAR(traj.velocities(traj.num_waypoints() - 1, 0), 0.0, 1e-12);
        const auto chk = gp::check_trajectory_bounds(traj, vmax, amax, true, true, 1e-5);
        EXPECT_TRUE(chk.ok) << chk.reason;
    }

    // 2. Duplicate endpoint waypoints (stop_at_endpoints SQP convention) & stationary path.
    {
        gp::RowMatrixXd q_dup(5, 1);
        q_dup << 0.0, 0.0, 0.5, 1.0, 1.0;
        const Eigen::VectorXd vmax = Eigen::VectorXd::Constant(1, 1.0);
        const Eigen::VectorXd amax = Eigen::VectorXd::Constant(1, 1.0);
        const auto out = gp::retime_candidate_toppra(q_dup, vmax, amax, true, nullptr, nullptr, 3);
        EXPECT_NEAR(out.trajectory.duration(), 2.0, 1e-3);
        ASSERT_EQ(out.waypoint_indices.size(), 5u);
        EXPECT_EQ(out.waypoint_indices[0], 0);
        EXPECT_EQ(out.waypoint_indices[1], 0);
        EXPECT_EQ(out.waypoint_indices[3], out.trajectory.num_waypoints() - 1);
        EXPECT_EQ(out.waypoint_indices[4], out.trajectory.num_waypoints() - 1);
        EXPECT_NEAR(out.trajectory.positions(out.waypoint_indices[2], 0), 0.5, 1e-9);

        gp::RowMatrixXd q_stat(3, 2);
        q_stat << 0.2, -0.4, 0.2, -0.4, 0.2, -0.4;
        const Eigen::VectorXd v2 = Eigen::VectorXd::Constant(2, 2.0);
        const Eigen::VectorXd a2 = Eigen::VectorXd::Constant(2, 5.0);
        const auto stat_out = gp::retime_candidate_toppra(q_stat, v2, a2, true, nullptr, nullptr, 5);
        EXPECT_EQ(stat_out.trajectory.num_waypoints(), 2);
        EXPECT_DOUBLE_EQ(stat_out.trajectory.velocities.cwiseAbs().maxCoeff(), 0.0);
        EXPECT_DOUBLE_EQ(stat_out.trajectory.accelerations.cwiseAbs().maxCoeff(), 0.0);

        // Interior duplicate waypoints must preserve an exact mid-trajectory stop (not be erased as a no-op).
        gp::RowMatrixXd q_stop(4, 1);
        q_stop << 0.0, 0.5, 0.5, 1.0;
        const auto stop_c3 = gp::retime_candidate_toppra(q_stop, vmax, amax, true, nullptr, nullptr, 3);
        EXPECT_NEAR(stop_c3.trajectory.duration(), 2.0 * std::sqrt(2.0), 2e-3);
        EXPECT_EQ(stop_c3.waypoint_indices[1], stop_c3.waypoint_indices[2]);
        EXPECT_NEAR(stop_c3.trajectory.positions(stop_c3.waypoint_indices[1], 0), 0.5, 1e-12);
        EXPECT_NEAR(stop_c3.trajectory.velocities(stop_c3.waypoint_indices[1], 0), 0.0, 1e-12);

        const Eigen::VectorXd j1 = Eigen::VectorXd::Constant(1, 20.0);
        const auto stop_c5 = gp::retime_candidate_toppra(q_stop, vmax, amax, true, nullptr, &j1, 5);
        EXPECT_EQ(stop_c5.waypoint_indices[1], stop_c5.waypoint_indices[2]);
        EXPECT_NEAR(stop_c5.trajectory.velocities(stop_c5.waypoint_indices[1], 0), 0.0, 1e-12);
        EXPECT_NEAR(stop_c5.trajectory.accelerations(stop_c5.waypoint_indices[1], 0), 0.0, 1e-12);
        const auto chk_stop5 = gp::check_trajectory_bounds(stop_c5.trajectory, vmax, amax, true, true, 1e-5, nullptr, nullptr, &j1, true);
        EXPECT_TRUE(chk_stop5.ok) << chk_stop5.reason;

        // Non-finite waypoints (NaN / Inf) and non-finite knot_velocity_scales must throw (never skipped as duplicates).
        gp::RowMatrixXd q_nan(3, 1);
        q_nan << 0.0, std::numeric_limits<double>::quiet_NaN(), 1.0;
        EXPECT_THROW(gp::retime_candidate_toppra(q_nan, vmax, amax, true, nullptr, nullptr, 3), std::invalid_argument);
        gp::RowMatrixXd q_inf(3, 1);
        q_inf << 0.0, std::numeric_limits<double>::infinity(), 1.0;
        EXPECT_THROW(gp::retime_candidate_toppra(q_inf, vmax, amax, true, nullptr, nullptr, 3), std::invalid_argument);
        gp::RowMatrixXd q_ok(3, 1);
        q_ok << 0.0, 0.5, 1.0;
        Eigen::VectorXd ks_nan(3);
        ks_nan << 1.0, std::numeric_limits<double>::quiet_NaN(), 1.0;
        EXPECT_THROW(gp::retime_candidate_toppra(q_ok, vmax, amax, true, &ks_nan, nullptr, 3), std::invalid_argument);
    }

    // 3. Interior knot damping (0.5 and 0.0 stop-split) for cubic and C^2 quintic.
    {
        gp::RowMatrixXd q(5, 2);
        q << 0.0, 0.0,
             0.3, 0.1,
             0.6, 0.4,
             0.9, 0.3,
             1.2, 0.0;
        const Eigen::VectorXd vmax = Eigen::VectorXd::Constant(2, 2.0);
        const Eigen::VectorXd amax = Eigen::VectorXd::Constant(2, 6.0);
        const Eigen::VectorXd jmax = Eigen::VectorXd::Constant(2, 60.0);
        Eigen::VectorXd ks(5);
        ks << 1.0, 0.5, 0.0, 1.0, 1.0;

        for (int order : {3, 5}) {
            const auto out = gp::retime_candidate_toppra(q, vmax, amax, true, &ks, &jmax, order);
            const auto chk = gp::check_trajectory_bounds(
                out.trajectory, vmax, amax, true, true, 1e-5, nullptr, nullptr, &jmax, order == 5);
            EXPECT_TRUE(chk.ok) << "order=" << order << " reason=" << chk.reason;
            const int mid_row = out.waypoint_indices[2];
            EXPECT_NEAR(out.trajectory.velocities.row(mid_row).norm(), 0.0, 1e-9);
            EXPECT_NEAR((out.trajectory.positions.row(mid_row) - q.row(2)).norm(), 0.0, 1e-9);
        }
    }

    // 4. End-to-end MotionPlannerNative::plan() with RetimerType::Toppra (order 3 & 5, strict CCD, waypoint_indices).
    {
        const auto world = make_planar_arm_world();
        // Add an obstacle so continuous strict CCD runs against a real collision pair.
        auto obs_shape = std::make_shared<gp::CollisionShape>();
        obs_shape->label = "toppra_obs";
        obs_shape->kind = 1;
        obs_shape->box_half_size = gp::Vec3(0.06, 0.06, 0.06);
        obs_shape->convex = std::make_shared<coal::Box>(gp::Vec3(0.12, 0.12, 0.12));
        obs_shape->finalize_bounds();
        gp::WorldShape ws;
        ws.name = "obs/box";
        ws.link_key = "obs::box";
        ws.body_id = -1;
        ws.local_frame.setZero();
        ws.local_frame.leftCols<3>() = gp::Mat3::Identity();
        ws.local_frame.col(3) = gp::Vec3(0.8, 0.8, 0.0);
        ws.shape = obs_shape;
        world->add_shape(ws);

        gp::MotionPlannerNative planner(world);
        const Eigen::Vector2d q_start(0.1, 0.2);
        const Eigen::Vector2d q_mid(0.5, 0.6);
        const Eigen::Vector2d q_goal(0.9, 0.3);

        for (int order : {3, 5}) {
            gp::MotionPlanRequestNative req;
            req.start_q = q_start;
            req.goal_qs = {q_goal};
            req.joint_targets = {{5, q_mid}};
            req.config.waypoints = 12;
            req.config.stop_at_endpoints = true;
            req.config.strict_ccd = true;
            req.config.spline_order = order;
            req.config.retimer = gp::RetimerType::Toppra;

            const auto res = planner.plan(req);
            ASSERT_TRUE(res.success) << "order=" << order << " reason=" << res.reason;
            EXPECT_EQ(res.diagnostics.strict_ccd, gp::StrictCCDResult::Passed);
            ASSERT_EQ(res.waypoint_indices.size(), 12u);
            EXPECT_NEAR((res.trajectory.positions.row(res.waypoint_indices[5]).transpose() - q_mid).norm(), 0.0, 1e-5);
            EXPECT_NEAR(res.trajectory.velocities.row(0).norm(), 0.0, 1e-12);
            EXPECT_NEAR(res.trajectory.velocities.row(res.trajectory.num_waypoints() - 1).norm(), 0.0, 1e-12);
            if (order == 5) {
                EXPECT_NEAR(res.trajectory.accelerations.row(0).norm(), 0.0, 1e-12);
                EXPECT_NEAR(res.trajectory.accelerations.row(res.trajectory.num_waypoints() - 1).norm(), 0.0, 1e-12);
            }
        }

        // 5. Explicit rejections for unsupported Step-1 TOPP-RA modes.
        gp::MotionPlanRequestNative bad_req;
        bad_req.start_q = q_start;
        bad_req.goal_qs = {q_goal};
        bad_req.config.retimer = gp::RetimerType::Toppra;
        bad_req.config.stop_at_endpoints = false;
        EXPECT_THROW(planner.plan(bad_req), std::invalid_argument);

        bad_req.config.stop_at_endpoints = true;
        bad_req.config.has_dt = true;
        bad_req.config.dt = 0.1;
        EXPECT_THROW(planner.plan(bad_req), std::invalid_argument);

        bad_req.config.has_dt = false;
        bad_req.config.spline_order = 3;
        bad_req.has_start_acceleration = true;
        bad_req.start_acceleration = Eigen::Vector2d(0.5, 0.0);
        EXPECT_THROW(planner.plan(bad_req), std::invalid_argument);

        gp::ReplanRequestNative rep_req;
        rep_req.q_now = q_start;
        rep_req.dq_now = Eigen::Vector2d::Zero();
        rep_req.has_goal = true;
        rep_req.goal_qs = {q_goal};
        rep_req.config.retimer = gp::RetimerType::Toppra;
        rep_req.config.stop_at_endpoints = false;
        EXPECT_THROW(planner.replan(rep_req), std::invalid_argument);

        rep_req.config.stop_at_endpoints = true;
        rep_req.config.has_dt = true;
        rep_req.config.dt = 0.1;
        EXPECT_THROW(planner.replan(rep_req), std::invalid_argument);

        rep_req.config.has_dt = false;
        rep_req.config.spline_order = 3;
        rep_req.has_ddq_now = true;
        rep_req.ddq_now = Eigen::Vector2d(0.2, 0.0);
        EXPECT_THROW(planner.replan(rep_req), std::invalid_argument);

        rep_req.has_ddq_now = false;
        const auto rep_ok = planner.replan(rep_req);
        ASSERT_TRUE(rep_ok.success) << rep_ok.reason;
        EXPECT_FALSE(rep_ok.diagnostics.retimer_solve_path.empty());
        EXPECT_NE(rep_ok.diagnostics.retimer_solve_path, "builtin");
        EXPECT_EQ(rep_ok.diagnostics.retimer_solve_path == "step1_fallback_order5",
                  rep_ok.diagnostics.retimer_used_fallback);
        EXPECT_EQ(rep_ok.diagnostics.retimer_used_fallback,
                  !rep_ok.diagnostics.retimer_fallback_reason.empty());
    }
}

TEST(MotionPlanningCpp, ScalarSCurveRegimesEvalAndStateAwareBraking) {
    // 1. All 4 closed-form rest-to-rest S-curve regimes.
    struct RegimeCase {
        const char* name;
        double dist, vmax, amax, jmax;
        int expected_phases;
        double expected_duration;
        double expected_peak_v;
        double expected_peak_a;
    };
    const double b1_tj = 4.0 / 20.0;
    const double b1_ta = 0.5 * (-3.0 * b1_tj + std::sqrt(b1_tj * b1_tj + 4.0 * 1.0 / 4.0));
    const double b2_tj = std::cbrt(0.1 / (2.0 * 20.0));
    const std::vector<RegimeCase> cases = {
        {"A1_trap_cruise", 5.0, 2.0, 4.0, 20.0, 7, 3.2, 2.0, 4.0},
        {"A2_tri_cruise", 5.0, 1.0, 10.0, 4.0, 5, 6.0, 1.0, 2.0},
        {"B1_trap_nocruise", 1.0, 5.0, 4.0, 20.0, 6, 4.0 * b1_tj + 2.0 * b1_ta, 4.0 * (b1_tj + b1_ta), 4.0},
        {"B2_tri_nocruise", 0.1, 5.0, 4.0, 20.0, 4, 4.0 * b2_tj, 20.0 * b2_tj * b2_tj, 20.0 * b2_tj},
    };

    for (const auto& c : cases) {
        const auto prof = gp::solve_scalar_scurve_rest_to_rest(c.dist, c.vmax, c.amax, c.jmax);
        EXPECT_EQ(prof.num_phases, c.expected_phases) << c.name;
        EXPECT_NEAR(prof.total_duration, c.expected_duration, 1e-12) << c.name;
        EXPECT_NEAR(prof.peak_velocity, c.expected_peak_v, 1e-12) << c.name;
        EXPECT_NEAR(prof.peak_acceleration, c.expected_peak_a, 1e-12) << c.name;

        const auto st0 = prof.eval_at_t(0.0);
        EXPECT_DOUBLE_EQ(st0.s, 0.0) << c.name;
        EXPECT_DOUBLE_EQ(st0.v, 0.0) << c.name;
        EXPECT_DOUBLE_EQ(st0.a, 0.0) << c.name;

        const auto st1 = prof.eval_at_t(prof.total_duration);
        EXPECT_NEAR(st1.s, c.dist, 1e-12) << c.name;
        EXPECT_NEAR(st1.v, 0.0, 1e-12) << c.name;
        EXPECT_NEAR(st1.a, 0.0, 1e-12) << c.name;

        double prev_s = -1.0;
        for (int i = 0; i <= 100; ++i) {
            const double t = prof.total_duration * (static_cast<double>(i) / 100.0);
            const auto st = prof.eval_at_t(t);
            EXPECT_GE(st.s, prev_s - 1e-14) << c.name;
            prev_s = st.s;
            EXPECT_GE(st.v, -1e-13) << c.name;
            EXPECT_LE(st.v, c.vmax + 1e-12) << c.name;
            EXPECT_LE(std::abs(st.a), c.amax + 1e-12) << c.name;

            const auto inv = prof.eval_at_s(st.s);
            EXPECT_NEAR(inv.t, st.t, 1e-10) << c.name << " i=" << i;
            EXPECT_NEAR(inv.v, st.v, 1e-10) << c.name << " i=" << i;
            EXPECT_NEAR(inv.a, st.a, 1e-9) << c.name << " i=" << i;
        }
    }

    // 2. Degenerate distances & infinite velocity/acceleration limits.
    {
        const auto p0 = gp::solve_scalar_scurve_rest_to_rest(0.0, 2.0, 6.0, 30.0);
        EXPECT_EQ(p0.num_phases, 0);
        EXPECT_DOUBLE_EQ(p0.total_duration, 0.0);
        EXPECT_DOUBLE_EQ(p0.eval_at_t(0.0).s, 0.0);
        EXPECT_DOUBLE_EQ(p0.eval_at_s(0.0).t, 0.0);

        const double d_tiny = 1e-8;
        const auto p_tiny = gp::solve_scalar_scurve_rest_to_rest(d_tiny, 2.0, 6.0, 30.0);
        EXPECT_EQ(p_tiny.num_phases, 4);
        EXPECT_NEAR(p_tiny.total_duration, 4.0 * std::cbrt(d_tiny / 60.0), 1e-14);
        const auto st_mid = p_tiny.eval_at_s(0.5 * d_tiny);
        EXPECT_NEAR(st_mid.t, 0.5 * p_tiny.total_duration, 1e-11);

        const double inf = std::numeric_limits<double>::infinity();
        const auto p_inf_va = gp::solve_scalar_scurve_rest_to_rest(2.0, inf, inf, 10.0);
        EXPECT_EQ(p_inf_va.num_phases, 4);
        EXPECT_NEAR(p_inf_va.total_duration, 4.0 * std::cbrt(2.0 / 20.0), 1e-12);

        const auto p_inf_a = gp::solve_scalar_scurve_rest_to_rest(5.0, 1.0, inf, 4.0);
        EXPECT_EQ(p_inf_a.num_phases, 5);
        EXPECT_NEAR(p_inf_a.total_duration, 6.0, 1e-12);

        EXPECT_THROW(gp::solve_scalar_scurve_rest_to_rest(-0.1, 1.0, 1.0, 1.0), std::invalid_argument);
        EXPECT_THROW(gp::solve_scalar_scurve_rest_to_rest(1.0, 1.0, 1.0, inf), std::invalid_argument);
        EXPECT_THROW(gp::solve_scalar_scurve_rest_to_rest(1.0, 0.0, 1.0, 1.0), std::invalid_argument);
    }

    // 3. State-aware (v0, a0) 3rd-order braking distance.
    {
        const double amax = 4.0;
        const double jmax = 20.0;

        // 3a. a0 == 0: triangular (dv=0.5 <= 16/20=0.8) and trapezoidal (dv=2.0 > 0.8).
        const auto b_tri = gp::compute_braking_distance_scurve(0.5, 0.0, 0.0, amax, jmax);
        const double t_tri = 2.0 * std::sqrt(0.5 / jmax);
        EXPECT_TRUE(b_tri.feasible);
        EXPECT_NEAR(b_tri.duration, t_tri, 1e-12);
        EXPECT_NEAR(b_tri.distance, 0.5 * 0.5 * t_tri, 1e-12);
        EXPECT_NEAR(b_tri.final_velocity, 0.0, 1e-12);
        EXPECT_NEAR(b_tri.final_acceleration, 0.0, 1e-12);
        EXPECT_FALSE(b_tri.overshoot_below_target);

        const auto b_trap = gp::compute_braking_distance_scurve(2.0, 0.0, 0.0, amax, jmax);
        const double t_trap = 2.0 / amax + amax / jmax;  // 0.5 + 0.2 = 0.7 s
        EXPECT_TRUE(b_trap.feasible);
        EXPECT_NEAR(b_trap.duration, t_trap, 1e-12);
        EXPECT_NEAR(b_trap.distance, 0.5 * 2.0 * t_trap, 1e-12);
        EXPECT_NEAR(b_trap.final_velocity, 0.0, 1e-12);
        EXPECT_NEAR(b_trap.final_acceleration, 0.0, 1e-12);

        // 3b. Critical P1 case: positive acceleration a0 > 0 entering deceleration zone!
        // Ramping a0=+3.0 -> 0 takes t0=0.15s, increases speed to v_mid=1.0 + 0.225 = 1.225 m/s,
        // and covers s0 = 1.0*0.15 + (1/3)*3.0*0.0225 = 0.1725 m BEFORE deceleration even starts!
        const auto b_zero = gp::compute_braking_distance_scurve(1.0, 0.0, 0.0, amax, jmax);
        const auto b_pos = gp::compute_braking_distance_scurve(1.0, 3.0, 0.0, amax, jmax);
        const double t0 = 3.0 / jmax;
        const double v_mid = 1.0 + 0.5 * 3.0 * t0;
        const double s0 = 1.0 * t0 + (1.0 / 3.0) * 3.0 * t0 * t0;
        const double t_dec_mid = v_mid / amax + amax / jmax;
        EXPECT_NEAR(b_pos.peak_velocity, v_mid, 1e-12);
        EXPECT_NEAR(b_pos.duration, t0 + t_dec_mid, 1e-12);
        EXPECT_NEAR(b_pos.distance, s0 + 0.5 * v_mid * t_dec_mid, 1e-12);
        EXPECT_GT(b_pos.distance, 2.0 * b_zero.distance);

        // Positive a0 starting BELOW v_target whose velocity excursion crosses ABOVE v_target.
        const auto b_cross = gp::compute_braking_distance_scurve(0.9, 3.0, 1.0, amax, jmax);
        EXPECT_GT(b_cross.peak_velocity, 1.0);
        EXPECT_NEAR(b_cross.final_velocity, 1.0, 1e-12);
        EXPECT_GT(b_cross.distance, 0.0);

        // 3c. Negative a0 < 0 (already decelerating): shorter stopping distance than a0 == 0.
        const auto b_neg_trap = gp::compute_braking_distance_scurve(2.0, -2.0, 0.0, amax, jmax);
        EXPECT_LT(b_neg_trap.distance, b_trap.distance);
        EXPECT_NEAR(b_neg_trap.final_velocity, 0.0, 1e-12);
        EXPECT_FALSE(b_neg_trap.overshoot_below_target);

        const auto b_neg_tri = gp::compute_braking_distance_scurve(0.5, -2.0, 0.0, amax, jmax);
        EXPECT_LT(b_neg_tri.distance, b_tri.distance);
        EXPECT_NEAR(b_neg_tri.final_velocity, 0.0, 1e-12);
        EXPECT_FALSE(b_neg_tri.overshoot_below_target);

        // 3d. Negative a0 overshooting v_target (but staying > 0) vs overshooting below zero.
        const auto b_under_tgt = gp::compute_braking_distance_scurve(1.0, -4.0, 0.8, amax, jmax);
        // dv_min = 0.5 * 16 / 20 = 0.4 -> v_after_zero = 0.6 < 0.8.
        EXPECT_TRUE(b_under_tgt.feasible);
        EXPECT_TRUE(b_under_tgt.overshoot_below_target);
        EXPECT_FALSE(b_under_tgt.overshoot_below_zero);
        EXPECT_NEAR(b_under_tgt.final_velocity, 0.6, 1e-12);
        EXPECT_NEAR(b_under_tgt.final_acceleration, 0.0, 1e-12);

        const auto b_under_zero = gp::compute_braking_distance_scurve(0.2, -4.0, 0.0, amax, jmax);
        // dv_min = 0.4 > v0 = 0.2 -> velocity crosses zero before a returns to 0 (infeasible).
        EXPECT_FALSE(b_under_zero.feasible);
        EXPECT_TRUE(b_under_zero.overshoot_below_target);
        EXPECT_TRUE(b_under_zero.overshoot_below_zero);
        EXPECT_DOUBLE_EQ(b_under_zero.final_velocity, 0.0);
        EXPECT_LT(b_under_zero.final_acceleration, -1.0);
        EXPECT_GT(b_under_zero.distance, 0.0);
        EXPECT_LT(b_under_zero.duration, 4.0 / jmax);

        // P2 regression: (v0=0.1, a0=-1.0, jmax=1.0) -> t_stop = 1 - sqrt(0.8), a_final = -sqrt(0.8) < 0.
        const auto b_p2 = gp::compute_braking_distance_scurve(0.1, -1.0, 0.0, 2.0, 1.0);
        EXPECT_FALSE(b_p2.feasible);
        EXPECT_TRUE(b_p2.overshoot_below_zero);
        EXPECT_DOUBLE_EQ(b_p2.final_velocity, 0.0);
        EXPECT_NEAR(b_p2.duration, 1.0 - std::sqrt(0.8), 1e-12);
        EXPECT_NEAR(b_p2.final_acceleration, -std::sqrt(0.8), 1e-12);

        // P3 regression: tiny v0=1e-18 under a0=-1.0, jmax=1.0 must not suffer catastrophic cancellation.
        const auto b_p3 = gp::compute_braking_distance_scurve(1e-18, -1.0, 0.0, 2.0, 1.0);
        EXPECT_FALSE(b_p3.feasible);
        EXPECT_TRUE(b_p3.overshoot_below_zero);
        EXPECT_NEAR(b_p3.duration, 1e-18, 1e-30);
        EXPECT_NEAR(b_p3.distance, 5e-37, 1e-48);
        EXPECT_NEAR(b_p3.final_acceleration, -1.0, 1e-12);

        // 3e. Over-limit negative deceleration (a0 = -6.0 < -amax = -4.0) recovers smoothly.
        const auto b_over = gp::compute_braking_distance_scurve(3.0, -6.0, 0.0, amax, jmax);
        EXPECT_TRUE(b_over.feasible);
        EXPECT_FALSE(b_over.overshoot_below_target);
        EXPECT_NEAR(b_over.final_velocity, 0.0, 1e-12);
        EXPECT_NEAR(b_over.final_acceleration, 0.0, 1e-12);
        EXPECT_GT(b_over.distance, 0.0);
        EXPECT_LT(b_over.distance, gp::compute_braking_distance_scurve(3.0, 0.0, 0.0, amax, jmax).distance);
    }
}

TEST(MotionPlanningCpp, ToppraCollinearStraightPathExactSCurveOrder5) {
    if (!gp::gobot_planning_has_toppra()) {
        GTEST_SKIP() << "Built with GOB_BUILD_TOPPRA=OFF";
    }

    // 1. 1-DOF exact S-curve duration & exact degree-3 (c4==0, c5==0) segments across all 4 regimes.
    const std::array<std::array<double, 4>, 4> regimes = {{
        {5.0, 2.0, 4.0, 20.0},
        {5.0, 1.0, 10.0, 4.0},
        {1.0, 5.0, 4.0, 20.0},
        {0.1, 5.0, 4.0, 20.0},
    }};
    for (const auto& r : regimes) {
        gp::RowMatrixXd q(2, 1);
        q << 0.0, r[0];
        const Eigen::VectorXd vmax = Eigen::VectorXd::Constant(1, r[1]);
        const Eigen::VectorXd amax = Eigen::VectorXd::Constant(1, r[2]);
        const Eigen::VectorXd jmax = Eigen::VectorXd::Constant(1, r[3]);
        const auto ref = gp::solve_scalar_scurve_rest_to_rest(r[0], r[1], r[2], r[3]);
        const auto out = gp::retime_candidate_toppra(q, vmax, amax, true, nullptr, &jmax, 5);
        EXPECT_NEAR(out.trajectory.duration(), ref.total_duration, 1e-5);
        ASSERT_EQ(out.waypoint_indices.size(), 2u);
        EXPECT_EQ(out.waypoint_indices[0], 0);
        EXPECT_EQ(out.waypoint_indices[1], out.trajectory.num_waypoints() - 1);

        const auto chk = gp::check_trajectory_bounds(
            out.trajectory, vmax, amax, true, true, 1e-5, nullptr, nullptr, &jmax, true);
        EXPECT_TRUE(chk.ok) << chk.reason;

        // Every emitted quintic segment must be exact degree-3 (c4 == 0, c5 == 0).
        for (int k = 0; k + 1 < out.trajectory.num_waypoints(); ++k) {
            const double h = out.trajectory.times(k + 1) - out.trajectory.times(k);
            const auto poly = gp::QuinticPoly::from_endpoints(
                out.trajectory.positions(k, 0), out.trajectory.velocities(k, 0), out.trajectory.accelerations(k, 0),
                out.trajectory.positions(k + 1, 0), out.trajectory.velocities(k + 1, 0), out.trajectory.accelerations(k + 1, 0),
                h);
            EXPECT_NEAR(poly.c4, 0.0, 1e-9);
            EXPECT_NEAR(poly.c5, 0.0, 1e-9);
        }
    }

    // 2. Multi-DOF straight path (7-DOF Panda-like limits): duration invariant to waypoint density (2, 14, 65).
    {
        Eigen::VectorXd q0(7), q1(7), vmax(7), amax(7), jmax(7);
        q0 << 0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785;
        q1 << 1.2, 0.35, -0.6, -1.1, 0.8, 2.2, -0.5;
        vmax << 1.41, 1.41, 1.41, 1.41, 1.70, 1.70, 1.70;
        amax << 9.75, 4.875, 6.5, 8.125, 9.75, 13.0, 13.0;
        jmax = Eigen::VectorXd::Constant(7, 97.5);

        const Eigen::VectorXd delta = q1 - q0;
        const double dist = delta.norm();
        const Eigen::VectorXd dir = delta / dist;
        double v_eff = std::numeric_limits<double>::infinity();
        double a_eff = std::numeric_limits<double>::infinity();
        double j_eff = std::numeric_limits<double>::infinity();
        for (int j = 0; j < 7; ++j) {
            const double uj = std::abs(dir(j));
            if (uj > 1e-12) {
                v_eff = std::min(v_eff, vmax(j) / uj);
                a_eff = std::min(a_eff, amax(j) / uj);
                j_eff = std::min(j_eff, jmax(j) / uj);
            }
        }
        const double expected_T = gp::solve_scalar_scurve_rest_to_rest(dist, v_eff, a_eff, j_eff).total_duration;

        for (int n_wp : {2, 14, 65}) {
            gp::RowMatrixXd wp(n_wp, 7);
            for (int i = 0; i < n_wp; ++i) {
                const double u = static_cast<double>(i) / static_cast<double>(n_wp - 1);
                wp.row(i) = ((1.0 - u) * q0 + u * q1).transpose();
            }
            const auto out = gp::retime_candidate_toppra(wp, vmax, amax, true, nullptr, &jmax, 5);
            EXPECT_NEAR(out.trajectory.duration(), expected_T, 1e-3) << "n_wp=" << n_wp;
            ASSERT_EQ(out.waypoint_indices.size(), static_cast<size_t>(n_wp));
            for (int i = 0; i < n_wp; ++i) {
                EXPECT_NEAR((out.trajectory.positions.row(out.waypoint_indices[static_cast<size_t>(i)]) - wp.row(i)).norm(),
                            0.0, 1e-12)
                    << "n_wp=" << n_wp << " i=" << i;
            }
            ASSERT_EQ(out.segment_to_input_seg.size(), static_cast<size_t>(out.trajectory.num_waypoints() - 1));
            for (size_t s = 0; s < out.segment_to_input_seg.size(); ++s) {
                EXPECT_GE(out.segment_to_input_seg[s], 0);
                EXPECT_LT(out.segment_to_input_seg[s], n_wp - 1);
                if (s > 0) EXPECT_GE(out.segment_to_input_seg[s], out.segment_to_input_seg[s - 1]);
            }
            const auto chk = gp::check_trajectory_bounds(
                out.trajectory, vmax, amax, true, true, 1e-5, nullptr, nullptr, &jmax, true);
            EXPECT_TRUE(chk.ok) << "n_wp=" << n_wp << " reason=" << chk.reason;
        }
    }

    // 3. Sub-micron move, interior stop-split, reversal, and interior damping all behave cleanly.
    {
        const Eigen::VectorXd vmax = Eigen::VectorXd::Constant(1, 2.0);
        const Eigen::VectorXd amax = Eigen::VectorXd::Constant(1, 6.0);
        const Eigen::VectorXd jmax = Eigen::VectorXd::Constant(1, 30.0);

        // Sub-micron 1e-8 rad starting at offset 1.0 (stresses ULP cancellation).
        gp::RowMatrixXd q_tiny(2, 1);
        q_tiny << 1.0, 1.0 + 1e-8;
        const auto out_tiny = gp::retime_candidate_toppra(q_tiny, vmax, amax, true, nullptr, &jmax, 5);
        const auto ref_tiny = gp::solve_scalar_scurve_rest_to_rest(1e-8, 2.0, 6.0, 30.0);
        EXPECT_NEAR(out_tiny.trajectory.duration(), ref_tiny.total_duration, 1e-5);
        const auto chk_tiny = gp::check_trajectory_bounds(
            out_tiny.trajectory, vmax, amax, true, true, 1e-5, nullptr, nullptr, &jmax, true);
        EXPECT_TRUE(chk_tiny.ok) << chk_tiny.reason;

        // Interior duplicate waypoint -> exact 2 * T_half with zero velocity & acceleration at midpoint.
        gp::RowMatrixXd q_stop(4, 1);
        q_stop << 0.0, 0.5, 0.5, 1.0;
        const auto out_stop = gp::retime_candidate_toppra(q_stop, vmax, amax, true, nullptr, &jmax, 5);
        const double t_half = gp::solve_scalar_scurve_rest_to_rest(0.5, 2.0, 6.0, 30.0).total_duration;
        EXPECT_NEAR(out_stop.trajectory.duration(), 2.0 * t_half, 1e-5);
        EXPECT_EQ(out_stop.waypoint_indices[1], out_stop.waypoint_indices[2]);
        EXPECT_NEAR(out_stop.trajectory.velocities(out_stop.waypoint_indices[1], 0), 0.0, 1e-12);
        EXPECT_NEAR(out_stop.trajectory.accelerations(out_stop.waypoint_indices[1], 0), 0.0, 1e-12);
        const auto chk_stop = gp::check_trajectory_bounds(
            out_stop.trajectory, vmax, amax, true, true, 1e-5, nullptr, nullptr, &jmax, true);
        EXPECT_TRUE(chk_stop.ok) << chk_stop.reason;

        // Reversal path (non-monotone) bypasses collinear S-curve and stays valid.
        gp::RowMatrixXd q_rev(3, 1);
        q_rev << 0.0, 0.6, 0.0;
        const auto out_rev = gp::retime_candidate_toppra(q_rev, vmax, amax, true, nullptr, &jmax, 5);
        EXPECT_NE(out_rev.diagnostics.solve_path, gp::ToppraSolvePath::CollinearSCurveOrder5);
        const auto chk_rev = gp::check_trajectory_bounds(
            out_rev.trajectory, vmax, amax, true, true, 1e-5, nullptr, nullptr, &jmax, true);
        EXPECT_TRUE(chk_rev.ok) << chk_rev.reason;
    }
}

TEST(MotionPlanningCpp, ToppraCurvedJerkStressDampedScalableAndFallback) {
    if (!gp::gobot_planning_has_toppra()) {
        GTEST_SKIP() << "Built with GOB_BUILD_TOPPRA=OFF";
    }

    // 1. solve_max_safe_entry_speed_scurve exactness.
    {
        const double v_ok = gp::solve_max_safe_entry_speed_scurve(0.25, 0.0, 3.0, 4.0, 20.0);
        EXPECT_GT(v_ok, 0.0);
        EXPECT_LT(v_ok, 3.0);
        const auto br_ok = gp::compute_braking_distance_scurve(v_ok, 0.0, 0.0, 4.0, 20.0);
        EXPECT_TRUE(br_ok.feasible);
        EXPECT_LE(br_ok.distance, 0.25 + 1e-11);
        const auto br_over = gp::compute_braking_distance_scurve(v_ok + 1e-3, 0.0, 0.0, 4.0, 20.0);
        EXPECT_GT(br_over.distance, 0.25);
        EXPECT_DOUBLE_EQ(gp::solve_max_safe_entry_speed_scurve(5.0, 0.0, 1.0, 4.0, 20.0), 1.0);
    }

    // Helper: verify C^2 continuity across interior knots and strict continuous bounds.
    auto verify_c2_and_bounds = [](const gp::TrajectoryNative& traj,
                                   const Eigen::VectorXd& vmax,
                                   const Eigen::VectorXd& amax,
                                   const Eigen::VectorXd& jmax,
                                   const char* label) {
        ASSERT_EQ(traj.spline_order, 5) << label;
        const auto chk = gp::check_trajectory_bounds(
            traj, vmax, amax, true, true, 1e-5, nullptr, nullptr, &jmax, true);
        EXPECT_TRUE(chk.ok) << label << ": " << chk.reason;
        EXPECT_NEAR(traj.velocities.row(0).norm(), 0.0, 1e-12) << label;
        EXPECT_NEAR(traj.velocities.row(traj.num_waypoints() - 1).norm(), 0.0, 1e-12) << label;
        EXPECT_NEAR(traj.accelerations.row(0).norm(), 0.0, 1e-12) << label;
        EXPECT_NEAR(traj.accelerations.row(traj.num_waypoints() - 1).norm(), 0.0, 1e-12) << label;

        const double eps = 1e-7;
        for (int k = 1; k + 1 < traj.num_waypoints(); ++k) {
            const double tk = traj.times(k);
            if (tk - traj.times(k - 1) <= 1e-5 || traj.times(k + 1) - tk <= 1e-5) continue;
            Eigen::VectorXd pl, vl, al, jl, pr, vr, ar, jr;
            traj.sample_single(tk - eps, pl, &vl, &al, &jl);
            traj.sample_single(tk + eps, pr, &vr, &ar, &jr);
            EXPECT_NEAR((pr - pl).norm(), 0.0, 1e-4) << label << " k=" << k;
            EXPECT_NEAR((vr - vl).norm(), 0.0, 1e-4) << label << " k=" << k;
            EXPECT_NEAR((ar - al).norm(), 0.0, 1e-3) << label << " k=" << k;
        }
    };

    // 2. Stress: Positive acceleration entering a sharp 90-degree deceleration bend + short stop.
    {
        gp::RowMatrixXd wp(10, 2);
        wp << 0.00, 0.00,
              0.30, 0.00,
              0.60, 0.00,
              0.90, 0.02,
              1.15, 0.12,
              1.28, 0.32,
              1.32, 0.56,
              1.33, 0.78,
              1.33, 0.94,
              1.33, 1.05;
        const Eigen::VectorXd vmax = Eigen::VectorXd::Constant(2, 2.0);
        const Eigen::VectorXd amax = Eigen::VectorXd::Constant(2, 6.0);
        const Eigen::VectorXd jmax = Eigen::VectorXd::Constant(2, 40.0);

        const auto out = gp::retime_candidate_toppra(wp, vmax, amax, true, nullptr, &jmax, 5);
        EXPECT_EQ(out.diagnostics.solve_path, gp::ToppraSolvePath::CurvedJerkOrder5);
        EXPECT_FALSE(out.diagnostics.used_fallback) << out.diagnostics.fallback_reason;
        verify_c2_and_bounds(out.trajectory, vmax, amax, jmax, "pos_acc_into_bend");
        ASSERT_EQ(out.waypoint_indices.size(), 10u);
        for (int i = 0; i < 10; ++i) {
            EXPECT_NEAR((out.trajectory.positions.row(out.waypoint_indices[static_cast<size_t>(i)]) - wp.row(i)).norm(),
                        0.0, 1e-12);
        }
        const auto builtin = gp::retime_trajectory(wp, vmax, amax, true, false, 0.0, nullptr, &jmax, 5);
        EXPECT_LT(out.trajectory.duration(), builtin.duration());
    }

    // 3. Stress: Consecutive tight S-curves with multi-joint reversals (q'_j crossing 0).
    {
        constexpr int N = 16;
        gp::RowMatrixXd wp(N, 3);
        for (int i = 0; i < N; ++i) {
            const double u = static_cast<double>(i) / static_cast<double>(N - 1);
            wp(i, 0) = 1.6 * u + 0.25 * std::sin(2.0 * M_PI * u);
            wp(i, 1) = 0.55 * std::sin(2.0 * M_PI * u);
            wp(i, 2) = 0.35 * (1.0 - std::cos(2.0 * M_PI * u));
        }
        const Eigen::VectorXd vmax = Eigen::VectorXd::Constant(3, 1.8);
        const Eigen::VectorXd amax = Eigen::VectorXd::Constant(3, 6.5);
        const Eigen::VectorXd jmax = Eigen::VectorXd::Constant(3, 60.0);

        const auto out = gp::retime_candidate_toppra(wp, vmax, amax, true, nullptr, &jmax, 5);
        EXPECT_EQ(out.diagnostics.solve_path, gp::ToppraSolvePath::CurvedJerkOrder5);
        EXPECT_FALSE(out.diagnostics.used_fallback) << out.diagnostics.fallback_reason;
        verify_c2_and_bounds(out.trajectory, vmax, amax, jmax, "consecutive_s_curves");
        const auto builtin = gp::retime_trajectory(wp, vmax, amax, true, false, 0.0, nullptr, &jmax, 5);
        EXPECT_LT(out.trajectory.duration(), builtin.duration());
    }

    // 4. Scalable grid (m > 160) & dense curved waypoint invariance: m = 14, 65, and 200.
    {
        const Eigen::VectorXd vmax = Eigen::VectorXd::Constant(3, 1.8);
        const Eigen::VectorXd amax = Eigen::VectorXd::Constant(3, 6.5);
        const Eigen::VectorXd jmax = Eigen::VectorXd::Constant(3, 65.0);

        double dur_14 = 0.0;
        for (int m : {14, 65, 200}) {
            gp::RowMatrixXd wp(m, 3);
            for (int i = 0; i < m; ++i) {
                const double u = static_cast<double>(i) / static_cast<double>(m - 1);
                wp(i, 0) = 2.0 * u;
                wp(i, 1) = 0.45 * std::sin(M_PI * u);
                wp(i, 2) = -0.35 * std::sin(2.0 * M_PI * u);
            }
            const auto out = gp::retime_candidate_toppra(wp, vmax, amax, true, nullptr, &jmax, 5);
            EXPECT_EQ(out.diagnostics.solve_path, gp::ToppraSolvePath::CurvedJerkOrder5) << "m=" << m;
            EXPECT_FALSE(out.diagnostics.used_fallback) << "m=" << m << " reason=" << out.diagnostics.fallback_reason;
            verify_c2_and_bounds(out.trajectory, vmax, amax, jmax, "scalable_dense_curve");

            ASSERT_EQ(out.waypoint_indices.size(), static_cast<size_t>(m));
            for (int i = 0; i < m; ++i) {
                EXPECT_NEAR((out.trajectory.positions.row(out.waypoint_indices[static_cast<size_t>(i)]) - wp.row(i)).norm(),
                            0.0, 1e-12)
                    << "m=" << m << " i=" << i;
            }
            if (m == 14) {
                dur_14 = out.trajectory.duration();
            } else {
                EXPECT_LE(out.trajectory.duration(), dur_14 * 1.15) << "m=" << m;
            }
            const auto builtin = gp::retime_trajectory(wp, vmax, amax, true, false, 0.0, nullptr, &jmax, 5);
            EXPECT_LT(out.trajectory.duration(), builtin.duration()) << "m=" << m;
        }
    }

    // 5. Selective damped-knot handling (Review P1): 1 damped interior knot must NOT degenerate into
    //    stop-at-every-knot across the remaining undamped interior knots.
    {
        constexpr int N = 10;
        gp::RowMatrixXd wp(N, 2);
        for (int i = 0; i < N; ++i) {
            const double u = static_cast<double>(i) / static_cast<double>(N - 1);
            wp(i, 0) = 2.2 * u;
            wp(i, 1) = 0.45 * std::sin(M_PI * u);
        }
        const Eigen::VectorXd vmax = Eigen::VectorXd::Constant(2, 2.0);
        const Eigen::VectorXd amax = Eigen::VectorXd::Constant(2, 6.0);
        const Eigen::VectorXd jmax = Eigen::VectorXd::Constant(2, 50.0);

        Eigen::VectorXd ks_single = Eigen::VectorXd::Ones(N);
        ks_single(4) = 0.5;  // Single damped knot in the middle
        const auto out_single = gp::retime_candidate_toppra(wp, vmax, amax, true, &ks_single, &jmax, 5);
        verify_c2_and_bounds(out_single.trajectory, vmax, amax, jmax, "single_damped_knot");
        EXPECT_FALSE(out_single.diagnostics.used_fallback) << out_single.diagnostics.fallback_reason;

        int interior_stops = 0;
        for (int i = 1; i < N - 1; ++i) {
            const int row = out_single.waypoint_indices[static_cast<size_t>(i)];
            const double spd = out_single.trajectory.velocities.row(row).norm();
            if (spd < 1e-6) {
                ++interior_stops;
                EXPECT_EQ(i, 4) << "Unexpected stop at undamped interior knot " << i;
                EXPECT_NEAR(out_single.trajectory.accelerations.row(row).norm(), 0.0, 1e-12);
            } else {
                EXPECT_GT(spd, 0.1) << "Undamped interior knot " << i << " nearly stalled";
            }
        }
        EXPECT_EQ(interior_stops, 1);

        // Compare against stopping at every interior knot to prove no stop-at-every-knot degeneration.
        Eigen::VectorXd ks_all_zero = Eigen::VectorXd::Zero(N);
        ks_all_zero(0) = 1.0;
        ks_all_zero(N - 1) = 1.0;
        const auto out_all_stops = gp::retime_candidate_toppra(wp, vmax, amax, true, &ks_all_zero, &jmax, 5);
        EXPECT_LT(out_single.trajectory.duration(), out_all_stops.trajectory.duration() * 0.70);
    }

    // 6. Diagnostics observability & strict fallback consistency contract (Review P2).
    //    Invariant: (solve_path == Step1FallbackOrder5) == used_fallback == !fallback_reason.empty().
    {
        auto assert_diag_consistent = [](const gp::ToppraRetimeDiagnostics& d, const char* tag) {
            const bool is_fb_path = (d.solve_path == gp::ToppraSolvePath::Step1FallbackOrder5);
            EXPECT_EQ(is_fb_path, d.used_fallback)
                << tag << " solve_path=" << gp::toppra_solve_path_name(d.solve_path)
                << " used_fallback=" << d.used_fallback;
            EXPECT_EQ(d.used_fallback, !d.fallback_reason.empty())
                << tag << " used_fallback=" << d.used_fallback
                << " fallback_reason='" << d.fallback_reason << "'";
        };

        // 6a. Order-3 diagnostics report StandardOrder3, no fallback.
        gp::RowMatrixXd wp_c(4, 2);
        wp_c << 0.0, 0.0,
                0.3, 0.2,
                0.7, 0.1,
                1.0, 0.0;
        const Eigen::VectorXd vmax = Eigen::VectorXd::Constant(2, 2.0);
        const Eigen::VectorXd amax = Eigen::VectorXd::Constant(2, 6.0);
        const auto out3 = gp::retime_candidate_toppra(wp_c, vmax, amax, true, nullptr, nullptr, 3);
        EXPECT_EQ(out3.diagnostics.solve_path, gp::ToppraSolvePath::StandardOrder3);
        EXPECT_FALSE(out3.diagnostics.used_fallback);
        assert_diag_consistent(out3.diagnostics, "order3");

        // 6b. Order-5 without finite jerk limits (nullptr or +inf, curved or collinear, or stationary M==1,
        //     or finite jerk only on stationary joints) is an intended StandardOrder5 path, NOT a fallback.
        const auto out5_null_curved = gp::retime_candidate_toppra(wp_c, vmax, amax, true, nullptr, nullptr, 5);
        EXPECT_EQ(out5_null_curved.diagnostics.solve_path, gp::ToppraSolvePath::StandardOrder5);
        EXPECT_FALSE(out5_null_curved.diagnostics.used_fallback);
        assert_diag_consistent(out5_null_curved.diagnostics, "order5_null_curved");
        EXPECT_TRUE(gp::check_trajectory_bounds(
            out5_null_curved.trajectory, vmax, amax, true, true, 1e-5, nullptr, nullptr, nullptr, false).ok);

        const Eigen::VectorXd j_inf = Eigen::VectorXd::Constant(2, std::numeric_limits<double>::infinity());
        const auto out5_inf_curved = gp::retime_candidate_toppra(wp_c, vmax, amax, true, nullptr, &j_inf, 5);
        EXPECT_EQ(out5_inf_curved.diagnostics.solve_path, gp::ToppraSolvePath::StandardOrder5);
        EXPECT_FALSE(out5_inf_curved.diagnostics.used_fallback);
        assert_diag_consistent(out5_inf_curved.diagnostics, "order5_inf_curved");
        EXPECT_TRUE(gp::check_trajectory_bounds(
            out5_inf_curved.trajectory, vmax, amax, true, true, 1e-5, nullptr, nullptr, &j_inf, true).ok);

        gp::RowMatrixXd wp_line(3, 2);
        wp_line << 0.0, 0.0,
                   0.5, 0.0,
                   1.0, 0.0;
        const auto out5_null_line = gp::retime_candidate_toppra(wp_line, vmax, amax, true, nullptr, nullptr, 5);
        EXPECT_EQ(out5_null_line.diagnostics.solve_path, gp::ToppraSolvePath::StandardOrder5);
        assert_diag_consistent(out5_null_line.diagnostics, "order5_null_line");

        const auto out5_inf_line = gp::retime_candidate_toppra(wp_line, vmax, amax, true, nullptr, &j_inf, 5);
        EXPECT_EQ(out5_inf_line.diagnostics.solve_path, gp::ToppraSolvePath::StandardOrder5);
        assert_diag_consistent(out5_inf_line.diagnostics, "order5_inf_line");

        Eigen::VectorXd j_partial_inf(2);
        j_partial_inf << std::numeric_limits<double>::infinity(), 40.0;  // joint 0 moves (+inf), joint 1 stationary
        const auto out5_partial_inf = gp::retime_candidate_toppra(
            wp_line, vmax, amax, true, nullptr, &j_partial_inf, 5);
        EXPECT_EQ(out5_partial_inf.diagnostics.solve_path, gp::ToppraSolvePath::StandardOrder5);
        assert_diag_consistent(out5_partial_inf.diagnostics, "order5_partial_inf");

        gp::RowMatrixXd wp_dwell(2, 2);
        wp_dwell << 0.2, -0.3,
                    0.2, -0.3;
        const auto out5_dwell = gp::retime_candidate_toppra(wp_dwell, vmax, amax, true, nullptr, nullptr, 5);
        EXPECT_EQ(out5_dwell.diagnostics.solve_path, gp::ToppraSolvePath::StandardOrder5);
        assert_diag_consistent(out5_dwell.diagnostics, "order5_dwell");

        // 6c. Deterministic fallback trigger: essentially unbounded finite jerk (jmax=1e6) where Step-1
        //     2nd-order TOPP-RA already hits minimal duration, proving fallback path is exercised & certified.
        const Eigen::VectorXd j_huge = Eigen::VectorXd::Constant(2, 1e6);
        const auto out_fb = gp::retime_candidate_toppra(wp_c, vmax, amax, true, nullptr, &j_huge, 5);
        EXPECT_EQ(out_fb.diagnostics.solve_path, gp::ToppraSolvePath::Step1FallbackOrder5);
        EXPECT_TRUE(out_fb.diagnostics.used_fallback);
        assert_diag_consistent(out_fb.diagnostics, "deterministic_step1_fallback");
        verify_c2_and_bounds(out_fb.trajectory, vmax, amax, j_huge, "deterministic_step1_fallback");

        // 6d. Pathological zigzag micro-oscillation under tight jerk stays certified and never throws.
        gp::RowMatrixXd wp_zig(9, 2);
        wp_zig << 0.00,  0.00,
                  0.05,  0.20,
                  0.10, -0.20,
                  0.15,  0.20,
                  0.20, -0.20,
                  0.25,  0.20,
                  0.30, -0.20,
                  0.35,  0.20,
                  0.40,  0.00;
        const Eigen::VectorXd j_tight = Eigen::VectorXd::Constant(2, 2.0);
        const auto out_zig = gp::retime_candidate_toppra(wp_zig, vmax, amax, true, nullptr, &j_tight, 5);
        verify_c2_and_bounds(out_zig.trajectory, vmax, amax, j_tight, "pathological_zigzag");
        assert_diag_consistent(out_zig.diagnostics, "pathological_zigzag");
        if (!out_zig.diagnostics.used_fallback) {
            EXPECT_EQ(out_zig.diagnostics.solve_path, gp::ToppraSolvePath::CurvedJerkOrder5);
        }
    }
}

TEST(MotionPlanningCpp, ToppraMovingStartHeadBlendOrder3AndOrder5) {
    if (!gp::gobot_planning_has_toppra()) {
        GTEST_SKIP() << "Built with GOB_BUILD_TOPPRA=OFF";
    }

    const Eigen::VectorXd vmax = (Eigen::VectorXd(2) << 2.0, 2.0).finished();
    const Eigen::VectorXd amax = (Eigen::VectorXd(2) << 6.0, 6.0).finished();
    const Eigen::VectorXd jmax = (Eigen::VectorXd(2) << 40.0, 40.0).finished();
    const Eigen::VectorXd lo = (Eigen::VectorXd(2) << -3.0, -3.0).finished();
    const Eigen::VectorXd hi = (Eigen::VectorXd(2) << 3.0, 3.0).finished();

    auto assert_diag_consistent = [](const gp::ToppraRetimeDiagnostics& d, const char* tag) {
        const bool is_fb = (d.solve_path == gp::ToppraSolvePath::Step1FallbackOrder5);
        EXPECT_EQ(is_fb, d.used_fallback) << tag;
        EXPECT_EQ(d.used_fallback, !d.fallback_reason.empty()) << tag;
    };

    auto verify_moving_start = [&](const gp::ToppraRetimeOutput& out,
                                   const gp::RowMatrixXd& wp,
                                   int order,
                                   const Eigen::VectorXd* v0_exp,
                                   const Eigen::VectorXd* a0_exp,
                                   const Eigen::VectorXd& vm,
                                   const Eigen::VectorXd& am,
                                   const Eigen::VectorXd* jm,
                                   const Eigen::VectorXd* lo_p,
                                   const Eigen::VectorXd* hi_p,
                                   const char* tag) {
        const auto& traj = out.trajectory;
        ASSERT_GE(traj.num_waypoints(), 2) << tag;
        ASSERT_EQ(static_cast<int>(out.waypoint_indices.size()), wp.rows()) << tag;
        ASSERT_EQ(static_cast<int>(out.segment_to_input_seg.size()), traj.num_waypoints() - 1) << tag;
        assert_diag_consistent(out.diagnostics, tag);

        // Exact waypoint mapping and start/end boundary preservation.
        for (int k = 0; k < wp.rows(); ++k) {
            const int row = out.waypoint_indices[static_cast<size_t>(k)];
            ASSERT_GE(row, 0) << tag;
            ASSERT_LT(row, traj.num_waypoints()) << tag;
            EXPECT_LT((traj.positions.row(row) - wp.row(k)).lpNorm<Eigen::Infinity>(), 1e-11) << tag << " k=" << k;
        }
        Eigen::VectorXd p0(2), v0_eval(2), a0_eval(2);
        traj.sample_single(0.0, p0, &v0_eval, &a0_eval);
        EXPECT_LT((p0 - wp.row(0).transpose()).lpNorm<Eigen::Infinity>(), 1e-12) << tag;
        if (v0_exp != nullptr) {
            EXPECT_LT((v0_eval - *v0_exp).lpNorm<Eigen::Infinity>(), 1e-12) << tag;
            EXPECT_LT((traj.velocities.row(0).transpose() - *v0_exp).lpNorm<Eigen::Infinity>(), 1e-12) << tag;
        } else {
            EXPECT_LT(v0_eval.lpNorm<Eigen::Infinity>(), 1e-12) << tag;
        }
        if (a0_exp != nullptr) {
            EXPECT_LT((a0_eval - *a0_exp).lpNorm<Eigen::Infinity>(), 1e-12) << tag;
            EXPECT_LT((traj.accelerations.row(0).transpose() - *a0_exp).lpNorm<Eigen::Infinity>(), 1e-12) << tag;
        }
        // Stationary goal (stop_at_endpoints == true).
        const int last = traj.num_waypoints() - 1;
        EXPECT_LT(traj.velocities.row(last).lpNorm<Eigen::Infinity>(), 1e-12) << tag;
        if (order == 5) {
            EXPECT_LT(traj.accelerations.row(last).lpNorm<Eigen::Infinity>(), 1e-12) << tag;
        }

        // Continuity across Head-Tail junction knot (order 3: C^1 pos/vel; order 5: C^2 pos/vel/acc).
        if (traj.num_waypoints() >= 3) {
            const double t_junc = traj.times(1);
            const double eps = std::min({1e-7, 0.25 * t_junc, 0.25 * (traj.times(2) - t_junc)});
            ASSERT_GT(eps, 0.0) << tag;
            Eigen::VectorXd pl(2), vl(2), al(2), pr(2), vr(2), ar(2);
            traj.sample_single(t_junc - eps, pl, &vl, &al);
            traj.sample_single(t_junc + eps, pr, &vr, &ar);
            EXPECT_LT((pl - pr).lpNorm<Eigen::Infinity>(), 1e-5) << tag;
            EXPECT_LT((vl - vr).lpNorm<Eigen::Infinity>(), 1e-4) << tag;
            if (order == 5) {
                EXPECT_LT((al - ar).lpNorm<Eigen::Infinity>(), 1e-3) << tag;
            }
        }

        const auto chk = gp::check_trajectory_bounds(
            traj, vm, am, true, true, 1e-5, lo_p, hi_p, jm, order == 5 && jm != nullptr);
        EXPECT_TRUE(chk.ok) << tag << " reason=" << chk.reason;
    };

    gp::RowMatrixXd wp_curved(6, 2);
    wp_curved << 0.00, 0.00,
                 0.35, 0.15,
                 0.75, 0.50,
                 1.15, 0.65,
                 1.50, 0.35,
                 1.80, 0.05;

    // 1. Aligned, 90-deg transverse, and 180-deg reversing start velocities for order 3 (C^1) and order 5 (C^2).
    {
        const auto stat3 = gp::retime_candidate_toppra(wp_curved, vmax, amax, true, nullptr, nullptr, 3, &lo, &hi);
        const auto stat5 = gp::retime_candidate_toppra(wp_curved, vmax, amax, true, nullptr, &jmax, 5, &lo, &hi);

        struct MoveCase {
            const char* name;
            Eigen::Vector2d v0;
            bool has_a0;
            Eigen::Vector2d a0;
        };
        const std::vector<MoveCase> cases = {
            {"aligned_v0_only", Eigen::Vector2d(1.3, 0.55), false, Eigen::Vector2d::Zero()},
            {"aligned_v0_a0", Eigen::Vector2d(1.1, 0.45), true, Eigen::Vector2d(1.2, 0.6)},
            {"transverse_90deg", Eigen::Vector2d(-0.4, 1.0), true, Eigen::Vector2d(0.8, -1.2)},
            {"reversing_180deg", Eigen::Vector2d(-1.2, -0.5), true, Eigen::Vector2d(-1.0, -0.4)},
        };
        for (const auto& tc : cases) {
            Eigen::VectorXd v0 = tc.v0;
            Eigen::VectorXd a0 = tc.a0;

            const auto out3 = gp::retime_candidate_toppra(
                wp_curved, vmax, amax, true, nullptr, nullptr, 3, &lo, &hi, &v0, nullptr);
            EXPECT_EQ(out3.diagnostics.solve_path, gp::ToppraSolvePath::StandardOrder3);
            verify_moving_start(out3, wp_curved, 3, &v0, nullptr, vmax, amax, nullptr, &lo, &hi, tc.name);

            const auto out5 = gp::retime_candidate_toppra(
                wp_curved, vmax, amax, true, nullptr, &jmax, 5, &lo, &hi, &v0, tc.has_a0 ? &a0 : nullptr);
            verify_moving_start(
                out5, wp_curved, 5, &v0, tc.has_a0 ? &a0 : nullptr, vmax, amax, &jmax, &lo, &hi, tc.name);

            if (std::string(tc.name) == "aligned_v0_only") {
                EXPECT_LT(out3.trajectory.duration(), stat3.trajectory.duration());
                EXPECT_LT(out5.trajectory.duration(), stat5.trajectory.duration());
                EXPECT_EQ(out5.diagnostics.solve_path, gp::ToppraSolvePath::CurvedJerkOrder5);
            }
        }
    }

    // 2. Zero velocity + non-zero acceleration (v0 = 0, a0 != 0) on order 5 (both v0=nullptr and v0=0).
    {
        Eigen::VectorXd v0_zero = Eigen::VectorXd::Zero(2);
        Eigen::VectorXd a0 = (Eigen::VectorXd(2) << 1.8, -1.2).finished();

        const auto out_null_v = gp::retime_candidate_toppra(
            wp_curved, vmax, amax, true, nullptr, &jmax, 5, &lo, &hi, nullptr, &a0);
        verify_moving_start(out_null_v, wp_curved, 5, nullptr, &a0, vmax, amax, &jmax, &lo, &hi, "v0_null_a0_nonzero");

        const auto out_zero_v = gp::retime_candidate_toppra(
            wp_curved, vmax, amax, true, nullptr, &jmax, 5, &lo, &hi, &v0_zero, &a0);
        verify_moving_start(out_zero_v, wp_curved, 5, &v0_zero, &a0, vmax, amax, &jmax, &lo, &hi, "v0_zero_a0_nonzero");
    }

    // 3. Short first cruise segment under tight jerk (exercises velocity-matched v_proj entry candidate).
    {
        gp::RowMatrixXd wp_short(5, 2);
        wp_short << 0.00, 0.00,
                    0.08, 0.00,
                    0.50, 0.05,
                    1.00, 0.20,
                    1.40, 0.25;
        Eigen::VectorXd v0 = (Eigen::VectorXd(2) << 1.5, 0.0).finished();
        Eigen::VectorXd a0 = Eigen::VectorXd::Zero(2);
        const Eigen::VectorXd j_tight = Eigen::VectorXd::Constant(2, 25.0);
        const auto out_sc = gp::retime_candidate_toppra(
            wp_short, vmax, amax, true, nullptr, &j_tight, 5, &lo, &hi, &v0, &a0);
        verify_moving_start(out_sc, wp_short, 5, &v0, &a0, vmax, amax, &j_tight, &lo, &hi, "short_cruise_seg0");
    }

    // 4. Tail-scaling invariance: even when Tail triggers alpha > 1.0 scaling, knot-0 (v0, a0) MUST NOT change.
    {
        Eigen::VectorXd v0 = (Eigen::VectorXd(2) << 0.9, 0.3).finished();
        Eigen::VectorXd a0 = (Eigen::VectorXd(2) << 1.4, -0.8).finished();
        const Eigen::VectorXd j_huge = Eigen::VectorXd::Constant(2, 1e6);
        const auto out_ts = gp::retime_candidate_toppra(
            wp_curved, vmax, amax, true, nullptr, &j_huge, 5, &lo, &hi, &v0, &a0);
        verify_moving_start(out_ts, wp_curved, 5, &v0, &a0, vmax, amax, &j_huge, &lo, &hi, "tail_scale_knot0_invariant");
    }

    // 5. Head-only topologies: M==2 (2 waypoints), duplicate leading waypoint [q0, q0, q1], and M==1 stationary return.
    {
        Eigen::VectorXd v0 = (Eigen::VectorXd(2) << 0.8, -0.4).finished();
        Eigen::VectorXd a0 = (Eigen::VectorXd(2) << 1.0, -0.6).finished();

        gp::RowMatrixXd wp2(2, 2);
        wp2 << 0.0, 0.0,
               0.6, 0.4;
        gp::RowMatrixXd wp_dup(3, 2);
        wp_dup << 0.0, 0.0,
                  0.0, 0.0,
                  0.6, 0.4;
        gp::RowMatrixXd wp_same(2, 2);
        wp_same << 0.0, 0.0,
                   0.0, 0.0;

        for (int order : {3, 5}) {
            const Eigen::VectorXd* a_ptr = (order == 5) ? &a0 : nullptr;
            const Eigen::VectorXd* j_ptr = (order == 5) ? &jmax : nullptr;
            const auto o2 = gp::retime_candidate_toppra(wp2, vmax, amax, true, nullptr, j_ptr, order, &lo, &hi, &v0, a_ptr);
            verify_moving_start(o2, wp2, order, &v0, a_ptr, vmax, amax, j_ptr, &lo, &hi, "two_wp_moving");

            const auto od = gp::retime_candidate_toppra(wp_dup, vmax, amax, true, nullptr, j_ptr, order, &lo, &hi, &v0, a_ptr);
            verify_moving_start(od, wp_dup, order, &v0, a_ptr, vmax, amax, j_ptr, &lo, &hi, "dup_start_moving");

            const auto os = gp::retime_candidate_toppra(wp_same, vmax, amax, true, nullptr, j_ptr, order, &lo, &hi, &v0, a_ptr);
            verify_moving_start(os, wp_same, order, &v0, a_ptr, vmax, amax, j_ptr, &lo, &hi, "same_pt_moving");
        }
    }

    // 6. Deterministic rejection of infeasible moving starts (never silently drop/scale knot 0).
    {
        Eigen::VectorXd v0_ok = (Eigen::VectorXd(2) << 0.5, 0.0).finished();
        Eigen::VectorXd a0_ok = (Eigen::VectorXd(2) << 1.0, 0.0).finished();
        // 6a. start_acceleration on order 3 throws invalid_argument.
        EXPECT_THROW(
            gp::retime_trajectory(wp_curved, vmax, amax, true, false, 0.0, nullptr, nullptr, 3,
                                  &v0_ok, &a0_ok, &lo, &hi, gp::RetimerType::Toppra),
            std::invalid_argument);

        // 6b. |v0| == vmax with outward a0 > 0 throws invalid_argument.
        Eigen::VectorXd v0_at_lim = (Eigen::VectorXd(2) << 2.0, 0.0).finished();
        Eigen::VectorXd a0_out = (Eigen::VectorXd(2) << 1.0, 0.0).finished();
        EXPECT_THROW(
            gp::retime_trajectory(wp_curved, vmax, amax, true, false, 0.0, nullptr, &jmax, 5,
                                  &v0_at_lim, &a0_out, &lo, &hi, gp::RetimerType::Toppra),
            std::invalid_argument);

        // 6c. Insufficient braking distance before joint lower limit (q0=0.02, lo=0.0, v0=-1.8, amax=4.0 -> d_brake=0.405 > 0.02).
        gp::RowMatrixXd wp_wall(4, 2);
        wp_wall << 0.02, 0.0,
                   0.30, 0.1,
                   0.70, 0.2,
                   1.00, 0.0;
        const Eigen::VectorXd lo_wall = (Eigen::VectorXd(2) << 0.0, -3.0).finished();
        const Eigen::VectorXd am_wall = Eigen::VectorXd::Constant(2, 4.0);
        Eigen::VectorXd v0_wall = (Eigen::VectorXd(2) << -1.8, 0.0).finished();
        for (int order : {3, 5}) {
            const Eigen::VectorXd* j_ptr = (order == 5) ? &jmax : nullptr;
            // Direct candidate preserves exact v0 so bounds check catches segment 0 cleanly.
            const auto raw_wall = gp::retime_candidate_toppra(
                wp_wall, vmax, am_wall, true, nullptr, j_ptr, order, &lo_wall, &hi, &v0_wall, nullptr);
            EXPECT_FALSE(raw_wall.head_feasible);
            EXPECT_LT((raw_wall.trajectory.velocities.row(0).transpose() - v0_wall).lpNorm<Eigen::Infinity>(), 1e-12);
            const auto b_wall = gp::check_trajectory_bounds(
                raw_wall.trajectory, vmax, am_wall, true, true, 1e-5, &lo_wall, &hi, j_ptr, order == 5);
            EXPECT_FALSE(b_wall.ok);
            ASSERT_FALSE(b_wall.bad_segments.empty());
            EXPECT_EQ(b_wall.bad_segments.front(), 0);
            EXPECT_THROW(
                gp::retime_trajectory(wp_wall, vmax, am_wall, true, false, 0.0, nullptr, j_ptr, order,
                                      &v0_wall, nullptr, &lo_wall, &hi, gp::RetimerType::Toppra),
                std::invalid_argument);
        }

        // 6d. Near-joint-limit reversal spline overshoot (Head feasible, Tail overshoots upper limit):
        //     - Internal retime_candidate_toppra() returns candidate without throwing so planner can damp.
        //     - certify_toppra_output() and retime_trajectory() reject both discrete & continuous-only excursions.
        //     - Damping the reversal knot recovers a certified feasible trajectory (order=3).
        gp::RowMatrixXd wp_rev(5, 1);
        wp_rev << 0.0, 0.2, 0.99, 1.0, 0.2;
        const Eigen::VectorXd vm1 = Eigen::VectorXd::Constant(1, 2.0);
        const Eigen::VectorXd am1 = Eigen::VectorXd::Constant(1, 1.0);
        const Eigen::VectorXd jm1 = Eigen::VectorXd::Constant(1, 10.0);
        const Eigen::VectorXd lo1 = Eigen::VectorXd::Constant(1, -1.0);
        const Eigen::VectorXd hi1 = Eigen::VectorXd::Constant(1, 1.0);
        const Eigen::VectorXd v01 = Eigen::VectorXd::Constant(1, 0.1);
        struct RevCase {
            int order;
            bool finite_j;
            bool moving;
        };
        const std::vector<RevCase> rev_cases = {
            {3, false, false},
            {3, false, true},
            {5, false, true},  // discrete knots stay <= 1.0, continuous quintic overshoots ~1.077
            {5, true, false},
            {5, true, true},
        };
        for (const auto& rc : rev_cases) {
            const Eigen::VectorXd* jp = rc.finite_j ? &jm1 : nullptr;
            const Eigen::VectorXd* vp = rc.moving ? &v01 : nullptr;
            const auto cand = gp::retime_candidate_toppra(
                wp_rev, vm1, am1, true, nullptr, jp, rc.order, &lo1, &hi1, vp, nullptr);
            EXPECT_TRUE(cand.head_feasible);
            const auto b_rev = gp::check_trajectory_bounds(
                cand.trajectory, vm1, am1, true, true, 1e-5, &lo1, &hi1, jp, rc.order == 5);
            EXPECT_FALSE(b_rev.ok);
            EXPECT_THROW(
                gp::certify_toppra_output(cand, vm1, am1, rc.order, jp, vp, nullptr, &lo1, &hi1),
                std::invalid_argument);
            EXPECT_THROW(
                gp::retime_trajectory(wp_rev, vm1, am1, true, false, 0.0, nullptr, jp, rc.order,
                                      vp, nullptr, &lo1, &hi1, gp::RetimerType::Toppra),
                std::invalid_argument);
        }
        Eigen::VectorXd ks_rev(5);
        ks_rev << 1.0, 1.0, 1.0, 0.0, 1.0;
        const auto damped_ok = gp::retime_candidate_toppra(
            wp_rev, vm1, am1, true, &ks_rev, nullptr, 3, &lo1, &hi1, &v01, nullptr);
        EXPECT_NO_THROW(gp::certify_toppra_output(
            damped_ok, vm1, am1, 3, nullptr, &v01, nullptr, &lo1, &hi1));
        EXPECT_LE(damped_ok.trajectory.positions.maxCoeff(), 1.0 + 1e-6);
        EXPECT_NEAR(damped_ok.trajectory.velocities(0, 0), 0.1, 1e-12);
    }

    // 7. End-to-end MotionPlannerNative::plan() with RetimerType::Toppra, moving start, braking knot, and junction CCD.
    {
        const auto world = make_planar_arm_world();
        // Obstacle near the upper-right workspace so moving-start paths & junction splines require real CCD checking.
        auto obs_shape = std::make_shared<gp::CollisionShape>();
        obs_shape->label = "junction_obs";
        obs_shape->kind = 1;
        obs_shape->box_half_size = gp::Vec3(0.06, 0.06, 0.06);
        obs_shape->convex = std::make_shared<coal::Box>(gp::Vec3(0.12, 0.12, 0.12));
        obs_shape->finalize_bounds();
        gp::WorldShape ws;
        ws.name = "obs/junction_box";
        ws.link_key = "obs::junction_box";
        ws.body_id = -1;
        ws.local_frame.setZero();
        ws.local_frame.leftCols<3>() = gp::Mat3::Identity();
        ws.local_frame.col(3) = gp::Vec3(0.65, 0.42, 0.0);
        ws.shape = obs_shape;
        world->add_shape(ws);

        gp::MotionPlannerNative planner(world);
        const Eigen::Vector2d q_start(0.05, 0.15);
        const Eigen::Vector2d q_goal(0.95, 0.25);

        for (int order : {3, 5}) {
            // 7a. Aligned moving start + obstacle avoidance + strict CCD.
            gp::MotionPlanRequestNative req;
            req.start_q = q_start;
            req.goal_qs = {q_goal};
            req.has_start_velocity = true;
            req.start_velocity = Eigen::Vector2d(0.8, 0.2);
            if (order == 5) {
                req.has_start_acceleration = true;
                req.start_acceleration = Eigen::Vector2d(0.6, -0.4);
            }
            req.config.waypoints = 12;
            req.config.stop_at_endpoints = true;
            req.config.strict_ccd = true;
            req.config.spline_order = order;
            req.config.retimer = gp::RetimerType::Toppra;

            const auto res = planner.plan(req);
            ASSERT_TRUE(res.success) << "aligned order=" << order << " reason=" << res.reason;
            EXPECT_EQ(res.diagnostics.strict_ccd, gp::StrictCCDResult::Passed);
            EXPECT_LT((res.trajectory.velocities.row(0).transpose() - req.start_velocity).lpNorm<Eigen::Infinity>(), 1e-8);
            if (order == 5) {
                EXPECT_LT((res.trajectory.accelerations.row(0).transpose() - req.start_acceleration).lpNorm<Eigen::Infinity>(), 1e-8);
            }
            // Verify junction continuity on planned trajectory.
            const double t1 = res.trajectory.times(1);
            const double eps = std::min({1e-7, 0.25 * t1, 0.25 * (res.trajectory.times(2) - t1)});
            Eigen::VectorXd pl(2), vl(2), al(2), pr(2), vr(2), ar(2);
            res.trajectory.sample_single(t1 - eps, pl, &vl, &al);
            res.trajectory.sample_single(t1 + eps, pr, &vr, &ar);
            EXPECT_LT((pl - pr).lpNorm<Eigen::Infinity>(), 1e-5);
            EXPECT_LT((vl - vr).lpNorm<Eigen::Infinity>(), 1e-4);
            if (order == 5) {
                EXPECT_LT((al - ar).lpNorm<Eigen::Infinity>(), 1e-3);
            }

            // 7b. Reversing start velocity (moving away from goal, requiring smooth reversal / braking knot).
            gp::MotionPlanRequestNative rev_req = req;
            rev_req.start_velocity = Eigen::Vector2d(-0.9, -0.3);
            if (order == 5) {
                rev_req.start_acceleration = Eigen::Vector2d(-0.5, 0.2);
            }
            const auto rev_res = planner.plan(rev_req);
            ASSERT_TRUE(rev_res.success) << "reversing order=" << order << " reason=" << rev_res.reason;
            EXPECT_EQ(rev_res.diagnostics.strict_ccd, gp::StrictCCDResult::Passed);
            EXPECT_LT((rev_res.trajectory.velocities.row(0).transpose() - rev_req.start_velocity).lpNorm<Eigen::Infinity>(), 1e-8);
            if (order == 5) {
                EXPECT_LT((rev_res.trajectory.accelerations.row(0).transpose() - rev_req.start_acceleration).lpNorm<Eigen::Infinity>(), 1e-8);
            }
        }

        // 7c. Braking-collision counterexample: place obstacle immediately along the negative braking path
        //     behind q_start so any continuous braking excursion collides; planner must reject (never drop v0).
        auto block_shape = std::make_shared<gp::CollisionShape>();
        block_shape->label = "brake_blocker";
        block_shape->kind = 1;
        block_shape->box_half_size = gp::Vec3(0.12, 0.12, 0.12);
        block_shape->convex = std::make_shared<coal::Box>(gp::Vec3(0.24, 0.24, 0.24));
        block_shape->finalize_bounds();
        gp::WorldShape ws_block;
        ws_block.name = "obs/brake_blocker";
        ws_block.link_key = "obs::brake_blocker";
        ws_block.body_id = -1;
        ws_block.local_frame.setZero();
        ws_block.local_frame.leftCols<3>() = gp::Mat3::Identity();
        // At q=(-0.15, 0.0), link2 tip sits near (0.85, -0.15); place blocker right behind q_start=(0.05, 0.15)
        // in the negative joint-1 sweep while keeping q_start itself collision-free.
        ws_block.local_frame.col(3) = gp::Vec3(0.80, -0.22, 0.0);
        ws_block.shape = block_shape;
        world->add_shape(ws_block);

        gp::MotionPlanRequestNative blk_req;
        blk_req.start_q = q_start;
        blk_req.goal_qs = {q_goal};
        blk_req.has_start_velocity = true;
        blk_req.start_velocity = Eigen::Vector2d(-2.5, -1.5);
        blk_req.config.waypoints = 10;
        blk_req.config.stop_at_endpoints = true;
        blk_req.config.strict_ccd = true;
        blk_req.config.spline_order = 5;
        blk_req.config.retimer = gp::RetimerType::Toppra;
        blk_req.config.acceleration_scale = 0.4;  // long braking distance right into blocker
        const auto blk_res = planner.plan(blk_req);
        if (blk_res.success) {
            // If a trajectory is ever returned, it MUST preserve exact start velocity AND pass strict CCD.
            EXPECT_EQ(blk_res.diagnostics.strict_ccd, gp::StrictCCDResult::Passed);
            EXPECT_LT((blk_res.trajectory.velocities.row(0).transpose() - blk_req.start_velocity).lpNorm<Eigen::Infinity>(), 1e-8);
        } else {
            EXPECT_FALSE(blk_res.reason.empty());
        }
    }
}

TEST(MotionPlanningCpp, ToppraOnlineReplanHandoffAndDynamicObstacleRevalidation) {
    if (!gp::gobot_planning_has_toppra()) {
        GTEST_SKIP() << "Built with GOB_BUILD_TOPPRA=OFF";
    }

    auto check_retimer_diag_invariant = [](const gp::PlanDiagnosticsNative& diag) {
        EXPECT_FALSE(diag.retimer_solve_path.empty());
        EXPECT_NE(diag.retimer_solve_path, "builtin");
        const bool is_fallback = (diag.retimer_solve_path == "step1_fallback_order5");
        EXPECT_EQ(is_fallback, diag.retimer_used_fallback);
        EXPECT_EQ(diag.retimer_used_fallback, !diag.retimer_fallback_reason.empty());
    };

    const Eigen::VectorXd start = (Eigen::VectorXd(4) << -0.75, -0.4, 0.8, -0.4).finished();
    const Eigen::VectorXd goal = (Eigen::VectorXd(4) << 0.75, -0.4, 0.8, -0.4).finished();

    for (const int order : {3, 5}) {
        SCOPED_TRACE("spline_order=" + std::to_string(order));
        auto world = make_upright_cup_arm_world();
        // Add a background obstacle so collision pairs exist from the initial plan (strict_ccd runs).
        add_box_obstacle(*world, "far_bg_box", gp::Vec3(0.10, 0.10, 0.10), gp::Vec3(-2.5, -2.5, 0.5));
        gp::MotionPlannerNative planner(world);

        gp::MotionPlanRequestNative init_req;
        init_req.start_q = start;
        init_req.goal_qs = {goal};
        init_req.config.waypoints = 14;
        init_req.config.margin = 0.002;
        init_req.config.has_world_margin = true;
        init_req.config.world_margin = 0.01;
        init_req.config.stop_at_endpoints = true;
        init_req.config.strict_ccd = true;
        init_req.config.spline_order = order;
        init_req.config.retimer = gp::RetimerType::Toppra;

        const auto init_res = planner.plan(init_req);
        ASSERT_TRUE(init_res.success) << init_res.reason;
        EXPECT_EQ(init_res.diagnostics.strict_ccd, gp::StrictCCDResult::Passed);
        check_retimer_diag_invariant(init_res.diagnostics);

        // Pick a moving handoff point with substantial non-zero velocity/acceleration while still
        // leaving physical braking/detour room before a suddenly spawned obstacle at y=0.
        const double t_cut = 0.18 * init_res.trajectory.duration();
        Eigen::VectorXd q_now(4), dq_now(4), ddq_now(4);
        init_res.trajectory.sample_single(t_cut, q_now, &dq_now, &ddq_now);
        EXPECT_GT(dq_now.norm(), 0.3);

        // 1. Exact state + unchanged world -> Stage 1 suffix reuse with strict_ccd & diagnostics.
        gp::PlanResultNative r_reuse;
        {
            gp::ReplanRequestNative rreq;
            rreq.q_now = q_now;
            rreq.dq_now = dq_now;
            if (order == 5) {
                rreq.has_ddq_now = true;
                rreq.ddq_now = ddq_now;
            }
            rreq.has_prev_traj = true;
            rreq.prev_traj = init_res.trajectory;
            rreq.has_t_on_prev = true;
            rreq.t_on_prev = t_cut;
            rreq.config = init_req.config;
            r_reuse = planner.replan(rreq);
            ASSERT_TRUE(r_reuse.success) << r_reuse.reason;
            EXPECT_EQ(r_reuse.diagnostics.seed_strategy, "reused_prev");
            EXPECT_EQ(r_reuse.diagnostics.retimer_solve_path, "reused_prev");
            EXPECT_FALSE(r_reuse.diagnostics.retimer_used_fallback);
            EXPECT_TRUE(r_reuse.diagnostics.retimer_fallback_reason.empty());
            EXPECT_EQ(r_reuse.diagnostics.strict_ccd, gp::StrictCCDResult::Passed);
            EXPECT_EQ(r_reuse.world_version, world->version());
            Eigen::VectorXd p0(4), v0(4), a0(4);
            r_reuse.trajectory.sample_single(0.0, p0, &v0, &a0);
            EXPECT_LT((p0 - q_now).lpNorm<Eigen::Infinity>(), 1e-8);
            EXPECT_LT((v0 - dq_now).lpNorm<Eigen::Infinity>(), 1e-8);
            if (order == 5) {
                EXPECT_LT((a0 - ddq_now).lpNorm<Eigen::Infinity>(), 1e-8);
            }
        }

        // 2. Harmless far-away dynamic obstacle updates world_version; Stage 1 re-validates and reuses safely.
        {
            const uint64_t v_before = world->version();
            add_box_obstacle(*world, "far_box", gp::Vec3(0.10, 0.10, 0.10), gp::Vec3(-2.5, 2.5, 0.5));
            EXPECT_GT(world->version(), v_before);

            gp::ReplanRequestNative rreq;
            rreq.q_now = q_now;
            rreq.dq_now = dq_now;
            if (order == 5) {
                rreq.has_ddq_now = true;
                rreq.ddq_now = ddq_now;
            }
            rreq.has_prev_traj = true;
            rreq.prev_traj = init_res.trajectory;
            rreq.has_t_on_prev = true;
            rreq.t_on_prev = t_cut;
            rreq.config = init_req.config;
            const auto r_far = planner.replan(rreq);
            ASSERT_TRUE(r_far.success) << r_far.reason;
            EXPECT_EQ(r_far.diagnostics.seed_strategy, "reused_prev");
            EXPECT_EQ(r_far.diagnostics.retimer_solve_path, "reused_prev");
            EXPECT_EQ(r_far.diagnostics.strict_ccd, gp::StrictCCDResult::Passed);
            EXPECT_EQ(r_far.world_version, world->version());
        }

        // 3. Measured state drift disables Stage 1 reuse and replans from drifted state with TOPP-RA.
        {
            Eigen::VectorXd q_drifted = q_now;
            q_drifted(1) += 0.015;
            gp::ReplanRequestNative rreq;
            rreq.q_now = q_drifted;
            rreq.dq_now = dq_now;
            if (order == 5) {
                rreq.has_ddq_now = true;
                rreq.ddq_now = ddq_now;
            }
            rreq.has_prev_traj = true;
            rreq.prev_traj = init_res.trajectory;
            rreq.has_t_on_prev = true;
            rreq.t_on_prev = t_cut;
            rreq.config = init_req.config;
            const auto r_drift = planner.replan(rreq);
            ASSERT_TRUE(r_drift.success) << r_drift.reason;
            EXPECT_NE(r_drift.diagnostics.seed_strategy, "reused_prev");
            EXPECT_NE(r_drift.diagnostics.retimer_solve_path, "reused_prev");
            check_retimer_diag_invariant(r_drift.diagnostics);
            EXPECT_EQ(r_drift.diagnostics.strict_ccd, gp::StrictCCDResult::Passed);
            Eigen::VectorXd p0(4), v0(4), a0(4);
            r_drift.trajectory.sample_single(0.0, p0, &v0, &a0);
            EXPECT_LT((p0 - q_drifted).lpNorm<Eigen::Infinity>(), 1e-8);
            EXPECT_LT((v0 - dq_now).lpNorm<Eigen::Infinity>(), 1e-8);
            if (order == 5) {
                EXPECT_LT((a0 - ddq_now).lpNorm<Eigen::Infinity>(), 1e-8);
            }
            auto snap = world->snapshot();
            const auto bchk = gp::check_trajectory_bounds(
                r_drift.trajectory, snap->kin.velocity_limit(), snap->kin.acceleration_limit(),
                true, true, 1e-5, &snap->kin.lower(), &snap->kin.upper(),
                &snap->kin.jerk_limit(), order == 5);
            EXPECT_TRUE(bchk.ok) << bchk.reason;
        }

        // 4. Blocking dynamic obstacle on remaining suffix invalidates reuse and forces moving-start TOPP-RA replan.
        add_box_obstacle(*world, "dynamic_wall", gp::Vec3(0.14, 0.14, 0.60), gp::Vec3(0.72, 0.0, 0.40));
        EXPECT_NE(r_reuse.world_version, world->version());
        {
            auto snap = world->snapshot();
            std::vector<double> old_samples;
            r_reuse.trajectory.sample_segments(8, old_samples);
            const auto old_chk = snap->validate_trajectory_collision(
                r_reuse.trajectory.positions.data(), r_reuse.trajectory.num_waypoints(),
                old_samples.data(), static_cast<int64_t>(old_samples.size() / 4), 8,
                0.002, 0.01, true, 5e-4,
                r_reuse.trajectory.times.data(), r_reuse.trajectory.velocities.data(), true,
                r_reuse.trajectory.accelerations.data(), r_reuse.trajectory.spline_order);
            EXPECT_FALSE(old_chk.valid);
        }

        gp::PlanResultNative r_detour;
        {
            gp::ReplanRequestNative rreq;
            rreq.q_now = q_now;
            rreq.dq_now = dq_now;
            if (order == 5) {
                rreq.has_ddq_now = true;
                rreq.ddq_now = ddq_now;
            }
            rreq.has_prev_traj = true;
            rreq.prev_traj = init_res.trajectory;
            rreq.has_t_on_prev = true;
            rreq.t_on_prev = t_cut;
            rreq.config = init_req.config;
            rreq.time_budget_s = 1.0;
            r_detour = planner.replan(rreq);
            ASSERT_TRUE(r_detour.success) << r_detour.reason;
            EXPECT_NE(r_detour.diagnostics.seed_strategy, "reused_prev");
            EXPECT_NE(r_detour.diagnostics.retimer_solve_path, "reused_prev");
            check_retimer_diag_invariant(r_detour.diagnostics);
            EXPECT_EQ(r_detour.diagnostics.strict_ccd, gp::StrictCCDResult::Passed);
            EXPECT_EQ(r_detour.world_version, world->version());

            Eigen::VectorXd p0(4), v0(4), a0(4);
            r_detour.trajectory.sample_single(0.0, p0, &v0, &a0);
            EXPECT_LT((p0 - q_now).lpNorm<Eigen::Infinity>(), 1e-8);
            EXPECT_LT((v0 - dq_now).lpNorm<Eigen::Infinity>(), 1e-8);
            if (order == 5) {
                EXPECT_LT((a0 - ddq_now).lpNorm<Eigen::Infinity>(), 1e-8);
            }
            const int last = r_detour.trajectory.num_waypoints() - 1;
            EXPECT_LT(r_detour.trajectory.velocities.row(last).lpNorm<Eigen::Infinity>(), 1e-6);
            if (order == 5) {
                EXPECT_LT(r_detour.trajectory.accelerations.row(last).lpNorm<Eigen::Infinity>(), 1e-5);
            }

            auto snap = world->snapshot();
            const auto bchk = gp::check_trajectory_bounds(
                r_detour.trajectory, snap->kin.velocity_limit(), snap->kin.acceleration_limit(),
                true, true, 1e-5, &snap->kin.lower(), &snap->kin.upper(),
                &snap->kin.jerk_limit(), order == 5);
            EXPECT_TRUE(bchk.ok) << bchk.reason;

            std::vector<double> samples;
            r_detour.trajectory.sample_segments(8, samples);
            const auto vchk = snap->validate_trajectory_collision(
                r_detour.trajectory.positions.data(), r_detour.trajectory.num_waypoints(),
                samples.data(), static_cast<int64_t>(samples.size() / 4), 8,
                0.002, 0.01, true, 5e-4,
                r_detour.trajectory.times.data(), r_detour.trajectory.velocities.data(), true,
                r_detour.trajectory.accelerations.data(), r_detour.trajectory.spline_order);
            EXPECT_TRUE(vchk.valid) << vchk.reason;
        }

        // 5. Scheduled future handoff accounting for robot motion during planning + goal shift.
        {
            const double t_switch = std::min(0.08, 0.25 * r_detour.trajectory.duration());
            Eigen::VectorXd q_h(4), dq_h(4), ddq_h(4);
            r_detour.trajectory.sample_single(t_switch, q_h, &dq_h, &ddq_h);

            Eigen::VectorXd goal2 = goal;
            goal2(0) -= 0.15;

            gp::ReplanRequestNative rreq;
            rreq.q_now = q_h;
            rreq.dq_now = dq_h;
            if (order == 5) {
                rreq.has_ddq_now = true;
                rreq.ddq_now = ddq_h;
            }
            rreq.has_goal = true;
            rreq.goal_qs = {goal2};
            rreq.has_prev_traj = true;
            rreq.prev_traj = r_detour.trajectory;
            rreq.has_t_on_prev = true;
            rreq.t_on_prev = t_switch;
            rreq.config = init_req.config;
            rreq.time_budget_s = 1.0;

            const auto r_handoff = planner.replan(rreq);
            ASSERT_TRUE(r_handoff.success) << r_handoff.reason;
            EXPECT_NE(r_handoff.diagnostics.seed_strategy, "reused_prev");
            check_retimer_diag_invariant(r_handoff.diagnostics);
            EXPECT_EQ(r_handoff.diagnostics.strict_ccd, gp::StrictCCDResult::Passed);
            EXPECT_EQ(r_handoff.world_version, world->version());

            Eigen::VectorXd p0(4), v0(4), a0(4);
            r_handoff.trajectory.sample_single(0.0, p0, &v0, &a0);
            EXPECT_LT((p0 - q_h).lpNorm<Eigen::Infinity>(), 1e-8);
            EXPECT_LT((v0 - dq_h).lpNorm<Eigen::Infinity>(), 1e-8);
            if (order == 5) {
                EXPECT_LT((a0 - ddq_h).lpNorm<Eigen::Infinity>(), 1e-8);
            }
            EXPECT_LT((r_handoff.trajectory.positions.bottomRows<1>().transpose() - goal2).lpNorm<Eigen::Infinity>(), 1e-6);

            auto snap = world->snapshot();
            const auto bchk = gp::check_trajectory_bounds(
                r_handoff.trajectory, snap->kin.velocity_limit(), snap->kin.acceleration_limit(),
                true, true, 1e-5, &snap->kin.lower(), &snap->kin.upper(),
                &snap->kin.jerk_limit(), order == 5);
            EXPECT_TRUE(bchk.ok) << bchk.reason;
        }

        // 6. Dynamic obstacle moved onto q_now itself -> rejects cleanly, never reuses colliding suffix.
        {
            auto snap = world->snapshot();
            const int B = snap->kin.num_bodies();
            std::vector<gp::Vec3> bpos(static_cast<size_t>(B));
            std::vector<gp::Mat3> brot(static_cast<size_t>(B));
            snap->kin.fk_single(q_now.data(), bpos.data(), brot.data());
            add_box_obstacle(*world, "start_blocker", gp::Vec3(0.24, 0.24, 0.24), bpos.back());

            gp::ReplanRequestNative rreq;
            rreq.q_now = q_now;
            rreq.dq_now = dq_now;
            if (order == 5) {
                rreq.has_ddq_now = true;
                rreq.ddq_now = ddq_now;
            }
            rreq.has_prev_traj = true;
            rreq.prev_traj = init_res.trajectory;
            rreq.has_t_on_prev = true;
            rreq.t_on_prev = t_cut;
            rreq.config = init_req.config;
            const auto r_blocked = planner.replan(rreq);
            EXPECT_FALSE(r_blocked.success);
            EXPECT_NE(r_blocked.diagnostics.seed_strategy, "reused_prev");
            EXPECT_EQ(r_blocked.world_version, world->version());
        }
    }
}

TEST(MotionPlanningCpp, ScalarSCurveBrakeToRestAllRegimesAndCertifiedBraking) {
    // 1. Exact 1D 3rd-order jerk-limited brake-to-rest across all sign and reversal regimes.
    struct BrakeCase {
        const char* name;
        double v0, a0, amax, jmax;
    };
    const std::vector<BrakeCase> cases = {
        {"rest", 0.0, 0.0, 6.0, 40.0},
        {"pos_v_zero_a_tri", 0.3, 0.0, 6.0, 40.0},
        {"pos_v_zero_a_trap", 2.0, 0.0, 4.0, 30.0},
        {"neg_v_zero_a_trap", -2.0, 0.0, 4.0, 30.0},
        {"same_sign_pos", 1.5, 3.0, 6.0, 40.0},
        {"same_sign_neg", -1.5, -3.0, 6.0, 40.0},
        {"opp_sign_no_rev_tri", 1.2, -2.0, 6.0, 40.0},
        {"opp_sign_no_rev_trap", 2.5, -2.0, 4.0, 30.0},
        {"opp_sign_with_rev", 0.1, -4.0, 6.0, 20.0},
        {"opp_sign_with_rev_neg", -0.1, 4.0, 6.0, 20.0},
        {"zero_v_pos_a", 0.0, 3.0, 6.0, 30.0},
        {"zero_v_neg_a", 0.0, -3.0, 6.0, 30.0},
    };
    for (const auto& c : cases) {
        SCOPED_TRACE(c.name);
        const auto prof = gp::solve_scalar_scurve_brake_to_rest(c.v0, c.a0, c.amax, c.jmax);
        if (std::abs(c.v0) <= 1e-15 && std::abs(c.a0) <= 1e-15) {
            EXPECT_EQ(prof.num_phases, 0);
            EXPECT_DOUBLE_EQ(prof.total_duration, 0.0);
            EXPECT_DOUBLE_EQ(prof.final_displacement, 0.0);
            continue;
        }
        EXPECT_GT(prof.num_phases, 0);
        EXPECT_LE(prof.num_phases, 5);
        EXPECT_GT(prof.total_duration, 0.0);

        const auto st0 = prof.eval_at_t(0.0);
        EXPECT_NEAR(st0.s, 0.0, 1e-12);
        EXPECT_NEAR(st0.v, c.v0, 1e-12);
        EXPECT_NEAR(st0.a, c.a0, 1e-12);

        const auto st_end = prof.eval_at_t(prof.total_duration);
        EXPECT_NEAR(st_end.s, prof.final_displacement, 1e-12);
        EXPECT_NEAR(st_end.v, 0.0, 1e-11);
        EXPECT_NEAR(st_end.a, 0.0, 1e-11);

        // Verify phase continuity, jerk bounds, acceleration bounds, and terminal raw state.
        const auto& last_ph = prof.phases[static_cast<size_t>(prof.num_phases - 1)];
        const double v_raw = last_ph.v0 + last_ph.a0 * last_ph.dt + 0.5 * last_ph.j * last_ph.dt * last_ph.dt;
        const double a_raw = last_ph.a0 + last_ph.j * last_ph.dt;
        EXPECT_NEAR(v_raw, 0.0, 1e-10);
        EXPECT_NEAR(a_raw, 0.0, 1e-10);

        for (int i = 0; i < prof.num_phases; ++i) {
            const auto& ph = prof.phases[static_cast<size_t>(i)];
            EXPECT_LE(std::abs(ph.j), c.jmax + 1e-9);
            EXPECT_GT(ph.dt, 0.0);
        }
        constexpr int N = 120;
        for (int k = 0; k <= N; ++k) {
            const double t = prof.total_duration * static_cast<double>(k) / static_cast<double>(N);
            const auto st = prof.eval_at_t(t);
            EXPECT_LE(std::abs(st.a), c.amax + 1e-9);
            EXPECT_LE(std::abs(st.v), prof.peak_abs_velocity + 1e-9);
        }
    }

    // 2. slice_trajectory_interval preserves exact cubic and quintic polynomials.
    {
        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> pts(5, 2);
        pts << 0.0, 0.0,
               0.3, 0.1,
               0.7, 0.4,
               1.0, 0.6,
               1.2, 0.8;
        Eigen::VectorXd vm = Eigen::Vector2d(2.0, 2.0);
        Eigen::VectorXd am = Eigen::Vector2d(5.0, 5.0);
        Eigen::VectorXd jm = Eigen::Vector2d(40.0, 40.0);
        for (const int order : {3, 5}) {
            const auto traj = gp::retime_trajectory(pts, vm, am, true, false, 0.0, nullptr, &jm, order);
            const double ta = 0.22 * traj.duration();
            const double tb = 0.77 * traj.duration();
            const auto sub = gp::slice_trajectory_interval(traj, ta, tb);
            EXPECT_DOUBLE_EQ(sub.times(0), 0.0);
            EXPECT_NEAR(sub.duration(), tb - ta, 1e-12);
            for (int k = 0; k <= 25; ++k) {
                const double u = static_cast<double>(k) / 25.0;
                const double dt = u * (tb - ta);
                Eigen::VectorXd p_orig(2), v_orig(2), a_orig(2);
                Eigen::VectorXd p_sub(2), v_sub(2), a_sub(2);
                traj.sample_single(ta + dt, p_orig, &v_orig, &a_orig);
                sub.sample_single(dt, p_sub, &v_sub, &a_sub);
                EXPECT_LT((p_sub - p_orig).lpNorm<Eigen::Infinity>(), 1e-11);
                EXPECT_LT((v_sub - v_orig).lpNorm<Eigen::Infinity>(), 1e-10);
                if (order == 5) {
                    EXPECT_LT((a_sub - a_orig).lpNorm<Eigen::Infinity>(), 1e-9);
                }
            }
            const auto zero_slice = gp::slice_trajectory_interval(traj, ta, ta);
            EXPECT_EQ(zero_slice.num_waypoints(), 2);
            EXPECT_DOUBLE_EQ(zero_slice.duration(), 0.0);
            EXPECT_THROW(gp::slice_trajectory_interval(traj, tb, ta), std::invalid_argument);
        }
    }

    // 3. Multi-DOF certified braking (order 3 & order 5): clear space, obstacle failure,
    //    joint-limit failure, boundary violation, cancellation, and timeout.
    for (const int order : {3, 5}) {
        SCOPED_TRACE("braking_order=" + std::to_string(order));
        auto world = make_upright_cup_arm_world();
        add_box_obstacle(*world, "far_bg", gp::Vec3(0.10, 0.10, 0.10), gp::Vec3(-2.5, -2.5, 0.5));
        gp::MotionPlannerNative planner(world);

        gp::BrakingRequestNative breq;
        breq.q_now = (Eigen::VectorXd(4) << -0.5, -0.4, 0.8, -0.4).finished();
        breq.dq_now = (Eigen::VectorXd(4) << 1.2, 0.3, -0.4, 0.2).finished();
        if (order == 5) {
            breq.has_ddq_now = true;
            breq.ddq_now = (Eigen::VectorXd(4) << 2.0, -1.5, 1.0, -0.5).finished();
        }
        breq.config.spline_order = order;
        breq.config.strict_ccd = true;
        breq.config.margin = 0.002;
        breq.config.has_world_margin = true;
        breq.config.world_margin = 0.01;

        const auto bres = planner.plan_braking_trajectory(breq);
        ASSERT_TRUE(bres.success) << bres.reason;
        EXPECT_EQ(bres.world_version, world->version());
        EXPECT_EQ(bres.diagnostics.strict_ccd, gp::StrictCCDResult::Passed);
        EXPECT_EQ(bres.diagnostics.seed_strategy, "safe_brake");
        EXPECT_EQ(bres.diagnostics.retimer_solve_path,
                  order == 5 ? "certified_brake_order5" : "certified_brake_order3");

        Eigen::VectorXd p0(4), v0(4), a0(4);
        bres.trajectory.sample_single(0.0, p0, &v0, &a0);
        EXPECT_LT((p0 - breq.q_now).lpNorm<Eigen::Infinity>(), 1e-9);
        EXPECT_LT((v0 - breq.dq_now).lpNorm<Eigen::Infinity>(), 1e-9);
        if (order == 5) {
            EXPECT_LT((a0 - breq.ddq_now).lpNorm<Eigen::Infinity>(), 1e-9);
        }
        const int last = bres.trajectory.num_waypoints() - 1;
        EXPECT_LT(bres.trajectory.velocities.row(last).lpNorm<Eigen::Infinity>(), 1e-6);
        if (order == 5) {
            EXPECT_LT(bres.trajectory.accelerations.row(last).lpNorm<Eigen::Infinity>(), 1e-5);
        }
        auto snap = world->snapshot();
        const auto bchk = gp::check_trajectory_bounds(
            bres.trajectory, snap->kin.velocity_limit(), snap->kin.acceleration_limit(),
            true, true, 1e-5, &snap->kin.lower(), &snap->kin.upper(),
            &snap->kin.jerk_limit(), order == 5);
        EXPECT_TRUE(bchk.ok) << bchk.reason;

        // Cancellation returns cancelled=true and no trajectory.
        std::atomic<bool> cancel_flag{true};
        const auto cres = planner.plan_braking_trajectory(breq, &cancel_flag);
        EXPECT_FALSE(cres.success);
        EXPECT_TRUE(cres.diagnostics.cancelled);

        // Joint limit exceeded during braking -> must fail certification explicitly.
        gp::BrakingRequestNative lim_req = breq;
        lim_req.q_now(0) = 2.98;  // upper limit is 3.0; braking from +1.2 rad/s travels > 0.12 rad
        lim_req.dq_now(0) = 1.2;
        const auto lres = planner.plan_braking_trajectory(lim_req);
        EXPECT_FALSE(lres.success);
        EXPECT_FALSE(lres.reason.empty());

        // Start velocity exceeding vmax -> rejected cleanly.
        gp::BrakingRequestNative bad_v = breq;
        bad_v.dq_now(0) = 5.0;  // vmax(0) == 2.0
        const auto vres = planner.plan_braking_trajectory(bad_v);
        EXPECT_FALSE(vres.success);
        EXPECT_FALSE(vres.reason.empty());

        // Obstacle placed directly on the braking trajectory midpoint -> must fail certification!
        Eigen::VectorXd q_mid(4);
        bres.trajectory.sample_single(0.5 * bres.trajectory.duration(), q_mid);
        std::vector<gp::Vec3> bpos(static_cast<size_t>(snap->kin.num_bodies()));
        std::vector<gp::Mat3> brot(static_cast<size_t>(snap->kin.num_bodies()));
        snap->kin.fk_single(q_mid.data(), bpos.data(), brot.data());
        add_box_obstacle(*world, "brake_obs", gp::Vec3(0.24, 0.24, 0.24), bpos.back());
        const auto ores = planner.plan_braking_trajectory(breq);
        EXPECT_FALSE(ores.success);
        EXPECT_FALSE(ores.reason.empty());
    }
}

TEST(MotionPlanningCpp, Order5BrakingMultiJointKnotSeparationAndStress) {
    if (!gp::gobot_planning_has_toppra()) {
        GTEST_SKIP() << "Built with GOB_BUILD_TOPPRA=OFF";
    }

    auto world = make_upright_cup_arm_world();
    add_box_obstacle(*world, "far_box", gp::Vec3(0.10, 0.10, 0.10), gp::Vec3(-2.5, -2.5, 0.5));
    gp::MotionPlannerNative planner(world);
    auto snap = world->snapshot();

    gp::SolverConfigNative cfg;
    cfg.waypoints = 14;
    cfg.margin = 0.002;
    cfg.has_world_margin = true;
    cfg.world_margin = 0.01;
    cfg.stop_at_endpoints = true;
    cfg.strict_ccd = true;
    cfg.spline_order = 5;
    cfg.retimer = gp::RetimerType::Toppra;
    cfg.velocity_scale = 0.6;
    cfg.acceleration_scale = 0.75;
    cfg.jerk_scale = 0.75;

    const Eigen::VectorXd vmax = snap->kin.velocity_limit() * cfg.velocity_scale;
    const Eigen::VectorXd amax = snap->kin.acceleration_limit() * cfg.acceleration_scale;
    const Eigen::VectorXd jmax = snap->kin.jerk_limit() * cfg.jerk_scale;

    auto verify_brake = [&](const Eigen::VectorXd& q, const Eigen::VectorXd& dq,
                            const Eigen::VectorXd& ddq, const std::string& label) -> double {
        gp::BrakingRequestNative req;
        req.q_now = q;
        req.dq_now = dq;
        req.has_ddq_now = true;
        req.ddq_now = ddq;
        req.config = cfg;
        const auto res = planner.plan_braking_trajectory(req);
        EXPECT_TRUE(res.success) << label << ": " << res.reason;
        if (!res.success) return -1.0;

        Eigen::VectorXd p0(4), v0(4), a0(4);
        res.trajectory.sample_single(0.0, p0, &v0, &a0);
        EXPECT_LT((p0 - q).lpNorm<Eigen::Infinity>(), 1e-8) << label;
        EXPECT_LT((v0 - dq).lpNorm<Eigen::Infinity>(), 1e-8) << label;
        EXPECT_LT((a0 - ddq).lpNorm<Eigen::Infinity>(), 1e-8) << label;
        const int last = res.trajectory.num_waypoints() - 1;
        EXPECT_LT(res.trajectory.velocities.row(last).lpNorm<Eigen::Infinity>(), 1e-6) << label;
        EXPECT_LT(res.trajectory.accelerations.row(last).lpNorm<Eigen::Infinity>(), 1e-5) << label;

        const auto bchk = gp::check_trajectory_bounds(
            res.trajectory, vmax, amax, true, true, 1e-5,
            &snap->kin.lower(), &snap->kin.upper(), &jmax, true);
        EXPECT_TRUE(bchk.ok) << label << ": " << bchk.reason;
        return res.trajectory.duration();
    };

    const Eigen::VectorXd q_open = (Eigen::VectorXd(4) << 0.0, -0.4, 0.8, -0.4).finished();

    // 1) Identical vs near-identical multi-joint states (must separate knots without 3x slowdown).
    const double dur_ident = verify_brake(
        q_open,
        (Eigen::VectorXd(4) << 0.4, 0.4, 0.4, 0.4).finished(),
        (Eigen::VectorXd(4) << -1.5, -1.5, -1.5, -1.5).finished(),
        "identical_4dof");
    ASSERT_GT(dur_ident, 0.0);

    for (const double eps : {1e-9, 1e-6, 1e-5, 2e-4}) {
        Eigen::VectorXd dq(4), ddq(4);
        for (int j = 0; j < 4; ++j) {
            dq(j) = 0.4 + j * eps;
            ddq(j) = -1.5 + j * eps;
        }
        const double dur = verify_brake(q_open, dq, ddq, "near_identical_eps=" + std::to_string(eps));
        EXPECT_GT(dur, 0.0);
        EXPECT_LE(dur, 1.25 * dur_ident) << "excessive braking slowdown for eps=" << eps;
    }

    // 2) Near single-phase deceleration boundary v ≈ 0.5 * a^2 / j across all joints.
    {
        const double a_dec = 0.5 * amax(0);
        const double v_crit = 0.5 * a_dec * a_dec / jmax(0);
        verify_brake(
            q_open,
            (Eigen::VectorXd(4) << v_crit + 1e-6, v_crit + 5e-5, v_crit + 3e-4, v_crit - 5e-5).finished(),
            Eigen::VectorXd::Constant(4, -a_dec),
            "near_single_phase_boundary");
    }

    // 3) Near acceleration saturation |a0| ≈ amax and mixed near-rest residuals.
    verify_brake(
        q_open,
        (Eigen::VectorXd(4) << 0.5, 0.5, 0.5, 0.5).finished(),
        (Eigen::VectorXd(4) << -amax(0), -amax(1) + 1e-5, -amax(2) + 5e-4, -amax(3) + 1e-2).finished(),
        "near_amax_saturation");
    verify_brake(
        q_open,
        (Eigen::VectorXd(4) << 0.6, 1e-6, 1e-4, 2e-3).finished(),
        (Eigen::VectorXd(4) << 1.5, 0.0, -1e-4, -0.02).finished(),
        "mixed_near_rest_residuals");

    // 4) Dense 200-point sweep along a real curved order-5 trajectory (0/200 dynamics failures).
    gp::MotionPlanRequestNative init_req;
    init_req.start_q = (Eigen::VectorXd(4) << -0.75, -0.4, 0.8, -0.4).finished();
    init_req.goal_qs = {(Eigen::VectorXd(4) << 0.75, -0.2, 0.5, -0.3).finished()};
    init_req.config = cfg;
    const auto init_res = planner.plan(init_req);
    ASSERT_TRUE(init_res.success) << init_res.reason;
    const double dur = init_res.trajectory.duration();
    for (int i = 0; i <= 200; ++i) {
        const double t = dur * (static_cast<double>(i) / 200.0);
        Eigen::VectorXd q(4), dq(4), ddq(4);
        init_res.trajectory.sample_single(t, q, &dq, &ddq);
        verify_brake(q, dq, ddq, "traj_sweep_i=" + std::to_string(i));
    }
}

TEST(MotionPlanningCpp, ToppraOnlineSafetyTimeoutCancelStalePrefixBrakeEstopAndRecovery) {
    if (!gp::gobot_planning_has_toppra()) {
        GTEST_SKIP() << "Built with GOB_BUILD_TOPPRA=OFF";
    }

    const Eigen::VectorXd start = (Eigen::VectorXd(4) << -0.75, -0.4, 0.8, -0.4).finished();
    const Eigen::VectorXd goal = (Eigen::VectorXd(4) << 0.75, -0.4, 0.8, -0.4).finished();

    for (const int order : {3, 5}) {
        SCOPED_TRACE("online_safety_order=" + std::to_string(order));
        auto world = make_upright_cup_arm_world();
        add_box_obstacle(*world, "bg_box", gp::Vec3(0.10, 0.10, 0.10), gp::Vec3(-2.5, -2.5, 0.5));
        gp::MotionPlannerNative planner(world);

        gp::SolverConfigNative cfg;
        cfg.waypoints = 14;
        cfg.margin = 0.002;
        cfg.has_world_margin = true;
        cfg.world_margin = 0.01;
        cfg.stop_at_endpoints = true;
        cfg.strict_ccd = true;
        cfg.spline_order = order;
        cfg.retimer = gp::RetimerType::Toppra;
        cfg.velocity_scale = 0.6;
        cfg.acceleration_scale = 0.8;
        cfg.jerk_scale = 0.8;

        gp::MotionPlanRequestNative init_req;
        init_req.start_q = start;
        init_req.goal_qs = {goal};
        init_req.config = cfg;
        const auto init_res = planner.plan(init_req);
        ASSERT_TRUE(init_res.success) << init_res.reason;

        gp::OnlineTrajectoryExecutor exec(world, cfg);
        const auto st_start = exec.start_trajectory(init_res);
        ASSERT_EQ(st_start.state, gp::ExecutionState::Executing);
        ASSERT_EQ(st_start.outcome, gp::HandoffOutcome::Committed);

        const double dur = init_res.trajectory.duration();
        const double t_now = 0.06 * dur;
        const double t_handoff = 0.42 * dur;
        Eigen::VectorXd q_sw(4), dq_sw(4), ddq_sw(4);
        init_res.trajectory.sample_single(t_handoff, q_sw, &dq_sw, &ddq_sw);

        gp::ReplanRequestNative base_rep;
        base_rep.q_now = q_sw;
        base_rep.dq_now = dq_sw;
        if (order == 5) {
            base_rep.has_ddq_now = true;
            base_rep.ddq_now = ddq_sw;
        }
        base_rep.has_prev_traj = true;
        base_rep.prev_traj = init_res.trajectory;
        base_rep.has_t_on_prev = true;
        base_rep.t_on_prev = t_handoff;
        base_rep.config = cfg;

        // 1a. Timeout discarded cleanly; remaining active trajectory still safe -> ContinuedActive.
        {
            gp::OnlineTrajectoryExecutor ex1a(world, cfg);
            ASSERT_EQ(ex1a.start_trajectory(init_res).outcome, gp::HandoffOutcome::Committed);
            gp::ReplanRequestNative to_req = base_rep;
            to_req.time_budget_s = 1e-6;
            const auto to_res = planner.replan(to_req);
            EXPECT_FALSE(to_res.success);
            EXPECT_TRUE(to_res.diagnostics.timed_out);
            const auto step = ex1a.commit_replan(to_res, t_now, t_handoff);
            EXPECT_EQ(step.state, gp::ExecutionState::Executing);
            EXPECT_EQ(step.outcome, gp::HandoffOutcome::ContinuedActive);
            EXPECT_EQ(step.discard_reason, gp::PlanDiscardReason::TimedOut);
        }

        // 1b. Cancelled plan discarded cleanly -> ContinuedActive.
        {
            gp::OnlineTrajectoryExecutor ex1b(world, cfg);
            ASSERT_EQ(ex1b.start_trajectory(init_res).outcome, gp::HandoffOutcome::Committed);
            std::atomic<bool> cancel_flag{true};
            const auto c_res = planner.replan(base_rep, &cancel_flag);
            EXPECT_FALSE(c_res.success);
            EXPECT_TRUE(c_res.diagnostics.cancelled);
            const auto step = ex1b.commit_replan(c_res, t_now, t_handoff);
            EXPECT_EQ(step.state, gp::ExecutionState::Executing);
            EXPECT_EQ(step.outcome, gp::HandoffOutcome::ContinuedActive);
            EXPECT_EQ(step.discard_reason, gp::PlanDiscardReason::Cancelled);
        }

        // 1c. Stale world_version (world mutates while planning on older snapshot) -> strictly rejected!
        {
            gp::OnlineTrajectoryExecutor ex1c(world, cfg);
            ASSERT_EQ(ex1c.start_trajectory(init_res).outcome, gp::HandoffOutcome::Committed);
            auto old_snap = world->snapshot();
            add_box_obstacle(*world, "far_update", gp::Vec3(0.10, 0.10, 0.10), gp::Vec3(-2.6, 2.5, 0.5));
            const auto stale_res = planner.replan_with_snapshot(*old_snap, base_rep);
            ASSERT_TRUE(stale_res.success) << stale_res.reason;
            EXPECT_EQ(stale_res.world_version, old_snap->version);
            EXPECT_NE(stale_res.world_version, world->version());

            const auto step = ex1c.commit_replan(stale_res, t_now, t_handoff);
            EXPECT_EQ(step.state, gp::ExecutionState::Executing);
            EXPECT_EQ(step.outcome, gp::HandoffOutcome::ContinuedActive);
            EXPECT_EQ(step.discard_reason, gp::PlanDiscardReason::StaleWorldVersion);
        }

        // 1d. Timeout when remaining suffix beyond t_handoff is blocked (prefix [t_now, t_handoff] still clear)
        //     -> MUST NOT continue doomed active trajectory; immediately enters certified Braking!
        {
            // Start executor BEFORE spawning the late obstacle so initial trajectory is genuinely certified.
            const auto clean_init = planner.plan(init_req);
            ASSERT_TRUE(clean_init.success) << clean_init.reason;
            gp::OnlineTrajectoryExecutor exec_late(world, cfg);
            ASSERT_EQ(exec_late.start_trajectory(clean_init).outcome, gp::HandoffOutcome::Committed);

            auto snap = world->snapshot();
            Eigen::VectorXd q_late(4);
            clean_init.trajectory.sample_single(0.75 * clean_init.trajectory.duration(), q_late);
            std::vector<gp::Vec3> bpos(static_cast<size_t>(snap->kin.num_bodies()));
            std::vector<gp::Mat3> brot(static_cast<size_t>(snap->kin.num_bodies()));
            snap->kin.fk_single(q_late.data(), bpos.data(), brot.data());
            add_box_obstacle(*world, "late_suffix_wall", gp::Vec3(0.14, 0.14, 0.30), bpos.back());

            gp::ReplanRequestNative to_req = base_rep;
            to_req.time_budget_s = 1e-6;
            const auto to_res = planner.replan(to_req);
            EXPECT_TRUE(to_res.diagnostics.timed_out);
            const auto step = exec_late.commit_replan(to_res, t_now, t_handoff);
            EXPECT_TRUE(step.prefix_safe);
            EXPECT_EQ(step.discard_reason, gp::PlanDiscardReason::TimedOut);
            EXPECT_EQ(step.state, gp::ExecutionState::Braking);
            EXPECT_EQ(step.outcome, gp::HandoffOutcome::EnteredBraking);
            EXPECT_TRUE(step.braking_certified);

            world->remove_obstacle("late_suffix_wall");
        }

        // 2. P1: Obstacle intrudes into [t_now, t_handoff] prefix while [t_handoff, T] stays CLEAR!
        //    Replan from t_handoff SUCCEEDS, yet executor MUST reject handoff and enter certified Braking!
        {
            auto snap = world->snapshot();
            const double t_intrude = 0.24 * dur;
            Eigen::VectorXd q_intrude(4);
            init_res.trajectory.sample_single(t_intrude, q_intrude);
            std::vector<gp::Vec3> bpos(static_cast<size_t>(snap->kin.num_bodies()));
            std::vector<gp::Mat3> brot(static_cast<size_t>(snap->kin.num_bodies()));
            snap->kin.fk_single(q_intrude.data(), bpos.data(), brot.data());
            add_box_obstacle(*world, "prefix_intruder", gp::Vec3(0.12, 0.12, 0.24), bpos.back());

            const auto good_suffix_plan = planner.replan(base_rep);
            ASSERT_TRUE(good_suffix_plan.success) << good_suffix_plan.reason;
            EXPECT_EQ(good_suffix_plan.world_version, world->version());

            const auto step = exec.commit_replan(good_suffix_plan, t_now, t_handoff);
            EXPECT_FALSE(step.prefix_safe);
            EXPECT_EQ(step.discard_reason, gp::PlanDiscardReason::UnsafeExecutionPrefix);
            EXPECT_EQ(step.state, gp::ExecutionState::Braking);
            EXPECT_EQ(step.outcome, gp::HandoffOutcome::EnteredBraking);
            EXPECT_TRUE(step.braking_certified);
            ASSERT_TRUE(exec.has_active_trajectory());

            // Verify certified braking trajectory continuity, bounds, and strict_ccd!
            Eigen::VectorXd q_at_now(4), dq_at_now(4), ddq_at_now(4);
            init_res.trajectory.sample_single(t_now, q_at_now, &dq_at_now, &ddq_at_now);
            const auto& brake_traj = exec.active_trajectory();
            Eigen::VectorXd bp0(4), bv0(4), ba0(4);
            brake_traj.sample_single(0.0, bp0, &bv0, &ba0);
            EXPECT_LT((bp0 - q_at_now).lpNorm<Eigen::Infinity>(), 1e-8);
            EXPECT_LT((bv0 - dq_at_now).lpNorm<Eigen::Infinity>(), 1e-8);
            if (order == 5) {
                EXPECT_LT((ba0 - ddq_at_now).lpNorm<Eigen::Infinity>(), 1e-8);
            }
            const auto vchk = gp::validate_trajectory_on_snapshot(*world->snapshot(), brake_traj, cfg);
            EXPECT_TRUE(vchk.ok) << vchk.reason;
            EXPECT_EQ(vchk.strict_ccd, gp::StrictCCDResult::Passed);
        }

        // 3 & 5. Advance certified braking to Stopped, clear obstacle, replan with TOPP-RA and recover!
        {
            int guard = 0;
            while (exec.state() == gp::ExecutionState::Braking && guard++ < 50) {
                const auto bstep = exec.advance_braking(0.05);
                EXPECT_NE(bstep.state, gp::ExecutionState::EmergencyStop) << bstep.reason;
            }
            ASSERT_EQ(exec.state(), gp::ExecutionState::Stopped);
            const Eigen::VectorXd q_stopped = exec.stopped_position();
            ASSERT_EQ(q_stopped.size(), 4);

            // Clear the prefix intruder and recover toward goal with TOPP-RA.
            world->remove_obstacle("prefix_intruder");
            gp::ReplanRequestNative rec_req;
            rec_req.q_now = q_stopped;
            rec_req.dq_now = Eigen::VectorXd::Zero(4);
            if (order == 5) {
                rec_req.has_ddq_now = true;
                rec_req.ddq_now = Eigen::VectorXd::Zero(4);
            }
            rec_req.has_goal = true;
            rec_req.goal_qs = {goal};
            rec_req.config = cfg;
            const auto rec_plan = planner.replan(rec_req);
            ASSERT_TRUE(rec_plan.success) << rec_plan.reason;
            EXPECT_EQ(rec_plan.diagnostics.strict_ccd, gp::StrictCCDResult::Passed);

            const auto rec_step = exec.commit_replan(rec_plan, 0.0, 0.0);
            EXPECT_EQ(rec_step.state, gp::ExecutionState::Executing);
            EXPECT_EQ(rec_step.outcome, gp::HandoffOutcome::Committed);
            EXPECT_EQ(rec_step.discard_reason, gp::PlanDiscardReason::None);
            EXPECT_LT((exec.active_trajectory().positions.bottomRows<1>().transpose() - goal).lpNorm<Eigen::Infinity>(), 1e-6);
        }

        // 4. Uncertifiable braking -> independent latching EmergencyStop -> safe reset -> recovery!
        {
            const auto& active = exec.active_trajectory();
            const double t_fast = 0.25 * active.duration();
            Eigen::VectorXd q_fast(4), dq_fast(4), ddq_fast(4);
            active.sample_single(t_fast, q_fast, &dq_fast, &ddq_fast);
            auto snap = world->snapshot();
            std::vector<gp::Vec3> bpos(static_cast<size_t>(snap->kin.num_bodies()));
            std::vector<gp::Mat3> brot(static_cast<size_t>(snap->kin.num_bodies()));
            snap->kin.fk_single(q_fast.data(), bpos.data(), brot.data());
            add_box_obstacle(*world, "estop_blocker", gp::Vec3(0.28, 0.28, 0.28), bpos.back());

            const auto estop_step = exec.validate_prefix_or_brake(
                t_fast, std::min(t_fast + 0.05, active.duration()));
            EXPECT_EQ(estop_step.state, gp::ExecutionState::EmergencyStop);
            EXPECT_EQ(estop_step.outcome, gp::HandoffOutcome::TriggeredEmergencyStop);
            EXPECT_FALSE(estop_step.braking_certified);
            EXPECT_FALSE(exec.has_active_trajectory());
            EXPECT_FALSE(estop_step.reason.empty());

            // Latching check: cannot silently commit a plan or reset while settled pose is colliding.
            const auto latch_chk = exec.commit_replan(init_res, 0.0, 0.0);
            EXPECT_EQ(latch_chk.state, gp::ExecutionState::EmergencyStop);
            EXPECT_EQ(latch_chk.outcome, gp::HandoffOutcome::RejectedInEmergencyStop);
            EXPECT_EQ(latch_chk.discard_reason, gp::PlanDiscardReason::EmergencyStopLatched);

            const auto bad_reset = exec.reset_from_emergency_stop(q_fast);
            EXPECT_EQ(bad_reset.state, gp::ExecutionState::EmergencyStop);
            EXPECT_EQ(bad_reset.outcome, gp::HandoffOutcome::RejectedInEmergencyStop);

            // Clear obstacle -> explicit safe reset unlocks Stopped -> fresh plan recovers Executing!
            world->remove_obstacle("estop_blocker");
            const auto good_reset = exec.reset_from_emergency_stop(q_fast);
            EXPECT_EQ(good_reset.state, gp::ExecutionState::Stopped);
            EXPECT_EQ(good_reset.outcome, gp::HandoffOutcome::ReachedStopped);

            gp::ReplanRequestNative post_req;
            post_req.q_now = q_fast;
            post_req.dq_now = Eigen::VectorXd::Zero(4);
            if (order == 5) {
                post_req.has_ddq_now = true;
                post_req.ddq_now = Eigen::VectorXd::Zero(4);
            }
            post_req.has_goal = true;
            post_req.goal_qs = {goal};
            post_req.config = cfg;
            const auto post_plan = planner.replan(post_req);
            ASSERT_TRUE(post_plan.success) << post_plan.reason;
            const auto post_step = exec.commit_replan(post_plan, 0.0, 0.0);
            EXPECT_EQ(post_step.state, gp::ExecutionState::Executing);
            EXPECT_EQ(post_step.outcome, gp::HandoffOutcome::Committed);
        }
    }
}

TEST(MotionPlanningCpp, OnlineExecutorStartGuardsAndCandidateRecertification) {
    if (!gp::gobot_planning_has_toppra()) {
        GTEST_SKIP() << "Built with GOB_BUILD_TOPPRA=OFF";
    }

    const Eigen::VectorXd start = (Eigen::VectorXd(4) << -0.75, -0.4, 0.8, -0.4).finished();
    const Eigen::VectorXd goal = (Eigen::VectorXd(4) << 0.75, -0.4, 0.8, -0.4).finished();

    for (const int order : {3, 5}) {
        SCOPED_TRACE("recert_order=" + std::to_string(order));
        auto world = make_upright_cup_arm_world();
        add_box_obstacle(*world, "bg_box", gp::Vec3(0.10, 0.10, 0.10), gp::Vec3(-2.5, -2.5, 0.5));
        gp::MotionPlannerNative planner(world);

        gp::SolverConfigNative cfg;
        cfg.waypoints = 14;
        cfg.margin = 0.002;
        cfg.has_world_margin = true;
        cfg.world_margin = 0.01;
        cfg.stop_at_endpoints = true;
        cfg.strict_ccd = true;
        cfg.spline_order = order;
        cfg.retimer = gp::RetimerType::Toppra;
        cfg.velocity_scale = 0.6;
        cfg.acceleration_scale = 0.8;
        cfg.jerk_scale = 0.8;

        gp::MotionPlanRequestNative init_req;
        init_req.start_q = start;
        init_req.goal_qs = {goal};
        init_req.config = cfg;
        const auto init_res = planner.plan(init_req);
        ASSERT_TRUE(init_res.success) << init_res.reason;
        const double dur = init_res.trajectory.duration();

        // P1-2a: Tampered initial trajectory rejected by start_trajectory() from Idle!
        {
            gp::OnlineTrajectoryExecutor fresh_exec(world, cfg);

            // Out-of-limits tampered position (same world_version!).
            gp::PlanResultNative bad_pos = init_res;
            bad_pos.trajectory.positions(2, 0) = 100.0;
            const auto r_pos = fresh_exec.start_trajectory(bad_pos);
            EXPECT_EQ(r_pos.state, gp::ExecutionState::Idle);
            EXPECT_EQ(r_pos.discard_reason, gp::PlanDiscardReason::CandidateUncertified);
            EXPECT_FALSE(fresh_exec.has_active_trajectory());

            // Mismatched spline_order.
            gp::PlanResultNative bad_ord = init_res;
            bad_ord.trajectory.spline_order = (order == 5) ? 3 : 5;
            const auto r_ord = fresh_exec.start_trajectory(bad_ord);
            EXPECT_EQ(r_ord.state, gp::ExecutionState::Idle);
            EXPECT_EQ(r_ord.discard_reason, gp::PlanDiscardReason::CandidateUncertified);

            // Non-monotonic timestamps.
            gp::PlanResultNative bad_t = init_res;
            bad_t.trajectory.times(2) = bad_t.trajectory.times(1) - 0.01;
            const auto r_t = fresh_exec.start_trajectory(bad_t);
            EXPECT_EQ(r_t.state, gp::ExecutionState::Idle);
            EXPECT_EQ(r_t.discard_reason, gp::PlanDiscardReason::CandidateUncertified);

            // Non-finite velocity.
            gp::PlanResultNative bad_nan = init_res;
            bad_nan.trajectory.velocities(1, 0) = std::numeric_limits<double>::quiet_NaN();
            const auto r_nan = fresh_exec.start_trajectory(bad_nan);
            EXPECT_EQ(r_nan.state, gp::ExecutionState::Idle);
            EXPECT_EQ(r_nan.discard_reason, gp::PlanDiscardReason::CandidateUncertified);

            // Spoofed world_version on colliding trajectory.
            auto snap = world->snapshot();
            Eigen::VectorXd q_mid(4);
            init_res.trajectory.sample_single(0.5 * dur, q_mid);
            std::vector<gp::Vec3> bpos(static_cast<size_t>(snap->kin.num_bodies()));
            std::vector<gp::Mat3> brot(static_cast<size_t>(snap->kin.num_bodies()));
            snap->kin.fk_single(q_mid.data(), bpos.data(), brot.data());
            add_box_obstacle(*world, "spoof_wall", gp::Vec3(0.18, 0.18, 0.30), bpos.back());

            gp::PlanResultNative spoofed = init_res;
            spoofed.world_version = world->version();
            const auto r_col = fresh_exec.start_trajectory(spoofed);
            EXPECT_EQ(r_col.state, gp::ExecutionState::Idle);
            EXPECT_EQ(r_col.discard_reason, gp::PlanDiscardReason::CandidateUncertified);
            EXPECT_FALSE(fresh_exec.has_active_trajectory());

            world->remove_obstacle("spoof_wall");
        }

        // Re-plan cleanly after removing spoof_wall so world_version matches.
        const auto clean_init = planner.plan(init_req);
        ASSERT_TRUE(clean_init.success) << clean_init.reason;
        const double cdur = clean_init.trajectory.duration();

        gp::OnlineTrajectoryExecutor exec(world, cfg);
        ASSERT_EQ(exec.start_trajectory(clean_init).outcome, gp::HandoffOutcome::Committed);

        // P1-1: Calling start_trajectory() while Executing MUST be rejected (cannot teleport back to t=0)!
        const double t_now = 0.06 * cdur;
        const double t_sw = 0.65 * cdur;
        Eigen::VectorXd q_sw(4), dq_sw(4), ddq_sw(4);
        clean_init.trajectory.sample_single(t_sw, q_sw, &dq_sw, &ddq_sw);
        {
            gp::ReplanRequestNative to_req;
            to_req.q_now = q_sw;
            to_req.dq_now = dq_sw;
            if (order == 5) {
                to_req.has_ddq_now = true;
                to_req.ddq_now = ddq_sw;
            }
            to_req.has_prev_traj = true;
            to_req.prev_traj = clean_init.trajectory;
            to_req.has_t_on_prev = true;
            to_req.t_on_prev = t_sw;
            to_req.config = cfg;
            to_req.time_budget_s = 1e-6;
            const auto to_res = planner.replan(to_req);
            const auto st_to = exec.commit_replan(to_res, t_now, t_sw);
            ASSERT_EQ(st_to.outcome, gp::HandoffOutcome::ContinuedActive);
            ASSERT_NEAR(exec.t_on_active(), t_sw, 1e-12);

            const auto st_restart = exec.start_trajectory(clean_init);
            EXPECT_EQ(st_restart.state, gp::ExecutionState::Executing);
            EXPECT_EQ(st_restart.outcome, gp::HandoffOutcome::ContinuedActive);
            EXPECT_EQ(st_restart.discard_reason, gp::PlanDiscardReason::InvalidExecutorState);
            EXPECT_FALSE(st_restart.prefix_safe);
            EXPECT_NEAR(exec.t_on_active(), t_sw, 1e-12);

            // P1 (time monotonicity) + P2 (prefix_safe == false when rejected without prefix certification):
            const auto st_rewind = exec.commit_replan(clean_init, 0.0, 0.0);
            EXPECT_EQ(st_rewind.state, gp::ExecutionState::Executing);
            EXPECT_EQ(st_rewind.outcome, gp::HandoffOutcome::ContinuedActive);
            EXPECT_EQ(st_rewind.discard_reason, gp::PlanDiscardReason::InvalidExecutionTime);
            EXPECT_FALSE(st_rewind.prefix_safe);
            EXPECT_NEAR(exec.t_on_active(), t_sw, 1e-12);
            EXPECT_EQ(exec.active_trajectory().num_waypoints(), clean_init.trajectory.num_waypoints());

            const auto st_rewind_partial = exec.commit_replan(clean_init, 0.30 * cdur, t_sw);
            EXPECT_EQ(st_rewind_partial.state, gp::ExecutionState::Executing);
            EXPECT_EQ(st_rewind_partial.outcome, gp::HandoffOutcome::ContinuedActive);
            EXPECT_EQ(st_rewind_partial.discard_reason, gp::PlanDiscardReason::InvalidExecutionTime);
            EXPECT_FALSE(st_rewind_partial.prefix_safe);
            EXPECT_NEAR(exec.t_on_active(), t_sw, 1e-12);

            const auto st_pref_rewind = exec.validate_prefix_or_brake(0.0, 0.05);
            EXPECT_EQ(st_pref_rewind.state, gp::ExecutionState::Executing);
            EXPECT_EQ(st_pref_rewind.outcome, gp::HandoffOutcome::ContinuedActive);
            EXPECT_EQ(st_pref_rewind.discard_reason, gp::PlanDiscardReason::InvalidExecutionTime);
            EXPECT_FALSE(st_pref_rewind.prefix_safe);
            EXPECT_NEAR(exec.t_on_active(), t_sw, 1e-12);
        }

        // P1-2b: Tampered candidate in commit_replan() rejected (ContinuedActive when old suffix safe,
        //        EnteredBraking when old suffix is blocked, TriggeredEmergencyStop when braking fails).
        gp::OnlineTrajectoryExecutor exec_tamp(world, cfg);
        ASSERT_EQ(exec_tamp.start_trajectory(clean_init).outcome, gp::HandoffOutcome::Committed);
        {
            const double t_a = 0.06 * cdur;
            const double t_b = 0.22 * cdur;
            const double t_c = 0.38 * cdur;
            Eigen::VectorXd qb(4), dqb(4), ddqb(4);
            clean_init.trajectory.sample_single(t_b, qb, &dqb, &ddqb);

            gp::ReplanRequestNative rreq;
            rreq.q_now = qb;
            rreq.dq_now = dqb;
            if (order == 5) {
                rreq.has_ddq_now = true;
                rreq.ddq_now = ddqb;
            }
            rreq.has_prev_traj = true;
            rreq.prev_traj = clean_init.trajectory;
            rreq.has_t_on_prev = true;
            rreq.t_on_prev = t_b;
            rreq.config = cfg;
            const auto valid_rep = planner.replan(rreq);
            ASSERT_TRUE(valid_rep.success) << valid_rep.reason;

            gp::PlanResultNative bad_rep = valid_rep;
            bad_rep.trajectory.positions(2, 0) = 100.0;
            const auto st_bad_safe = exec_tamp.commit_replan(bad_rep, t_a, t_b);
            EXPECT_EQ(st_bad_safe.state, gp::ExecutionState::Executing);
            EXPECT_EQ(st_bad_safe.outcome, gp::HandoffOutcome::ContinuedActive);
            EXPECT_EQ(st_bad_safe.discard_reason, gp::PlanDiscardReason::CandidateUncertified);

            // Now block remaining suffix beyond t_c while keeping [t_b, t_c] prefix safe ->
            // tampered candidate rejected AND executor immediately transitions to certified Braking!
            auto snap = world->snapshot();
            Eigen::VectorXd q_late(4);
            clean_init.trajectory.sample_single(0.80 * cdur, q_late);
            std::vector<gp::Vec3> bpos(static_cast<size_t>(snap->kin.num_bodies()));
            std::vector<gp::Mat3> brot(static_cast<size_t>(snap->kin.num_bodies()));
            snap->kin.fk_single(q_late.data(), bpos.data(), brot.data());
            add_box_obstacle(*world, "tamper_suffix_wall", gp::Vec3(0.14, 0.14, 0.30), bpos.back());

            bad_rep.world_version = world->version();
            const auto st_bad_brake = exec_tamp.commit_replan(bad_rep, t_b, t_c);
            EXPECT_TRUE(st_bad_brake.prefix_safe);
            EXPECT_EQ(st_bad_brake.discard_reason, gp::PlanDiscardReason::CandidateUncertified);
            EXPECT_EQ(st_bad_brake.state, gp::ExecutionState::Braking);
            EXPECT_EQ(st_bad_brake.outcome, gp::HandoffOutcome::EnteredBraking);
            EXPECT_TRUE(st_bad_brake.braking_certified);

            // P1-1: Calling start_trajectory() while Braking MUST be rejected!
            const auto st_brk_restart = exec_tamp.start_trajectory(clean_init);
            EXPECT_EQ(st_brk_restart.state, gp::ExecutionState::Braking);
            EXPECT_EQ(st_brk_restart.outcome, gp::HandoffOutcome::ContinuedBraking);
            EXPECT_EQ(st_brk_restart.discard_reason, gp::PlanDiscardReason::InvalidExecutorState);

            // P1 (braking time monotonicity): advance braking once, then verify stale/regressed
            // commit_replan() and validate_prefix_or_brake() are BOTH rejected with InvalidExecutionTime!
            const double bdur = exec_tamp.active_trajectory().duration();
            if (bdur > 0.04) {
                const double step_b = std::min(0.03, 0.4 * bdur);
                const auto st_adv = exec_tamp.advance_braking(step_b);
                ASSERT_EQ(st_adv.state, gp::ExecutionState::Braking);
                const double t_brk_cur = exec_tamp.t_on_active();
                ASSERT_GT(t_brk_cur, 0.0);

                const auto st_brk_rewind = exec_tamp.commit_replan(clean_init, 0.0, 0.5 * t_brk_cur);
                EXPECT_EQ(st_brk_rewind.state, gp::ExecutionState::Braking);
                EXPECT_EQ(st_brk_rewind.outcome, gp::HandoffOutcome::ContinuedBraking);
                EXPECT_EQ(st_brk_rewind.discard_reason, gp::PlanDiscardReason::InvalidExecutionTime);
                EXPECT_FALSE(st_brk_rewind.prefix_safe);
                EXPECT_TRUE(st_brk_rewind.braking_certified);
                EXPECT_NEAR(exec_tamp.t_on_active(), t_brk_cur, 1e-12);

                const auto st_brk_pref_rewind = exec_tamp.validate_prefix_or_brake(0.0, 0.5 * t_brk_cur);
                EXPECT_EQ(st_brk_pref_rewind.state, gp::ExecutionState::Braking);
                EXPECT_EQ(st_brk_pref_rewind.outcome, gp::HandoffOutcome::ContinuedBraking);
                EXPECT_EQ(st_brk_pref_rewind.discard_reason, gp::PlanDiscardReason::InvalidExecutionTime);
                EXPECT_FALSE(st_brk_pref_rewind.prefix_safe);
                EXPECT_TRUE(st_brk_pref_rewind.braking_certified);
                EXPECT_NEAR(exec_tamp.t_on_active(), t_brk_cur, 1e-12);

                // Monotonic commit_replan() while Braking advances cleanly without error.
                const double next_tb = std::min(t_brk_cur + 0.02, bdur);
                const auto st_brk_fwd = exec_tamp.commit_replan(clean_init, t_brk_cur, next_tb);
                EXPECT_NE(st_brk_fwd.state, gp::ExecutionState::EmergencyStop);
                EXPECT_EQ(st_brk_fwd.discard_reason, gp::PlanDiscardReason::None);
                EXPECT_NEAR(exec_tamp.t_on_active(), next_tb, 1e-12);
            }

            // Finish braking to Stopped.
            int guard = 0;
            while (exec_tamp.state() == gp::ExecutionState::Braking && guard++ < 60) {
                ASSERT_NE(exec_tamp.advance_braking(0.05).state, gp::ExecutionState::EmergencyStop);
            }
            ASSERT_EQ(exec_tamp.state(), gp::ExecutionState::Stopped);
            world->remove_obstacle("tamper_suffix_wall");

            // P1-1: Calling start_trajectory() from Stopped with a discontinuous start_q MUST be rejected!
            const auto fresh_from_start = planner.plan(init_req);
            ASSERT_TRUE(fresh_from_start.success);
            const auto st_disc = exec_tamp.start_trajectory(fresh_from_start);
            EXPECT_EQ(st_disc.state, gp::ExecutionState::Stopped);
            EXPECT_EQ(st_disc.discard_reason, gp::PlanDiscardReason::HandoffDiscontinuity);
            EXPECT_GT(st_disc.max_pos_jump, 1e-3);

            // Calling start_trajectory() from Stopped with a certified plan from (q_stopped, 0[, 0]) succeeds!
            gp::MotionPlanRequestNative from_stop_req = init_req;
            from_stop_req.start_q = exec_tamp.stopped_position();
            const auto from_stop_plan = planner.plan(from_stop_req);
            ASSERT_TRUE(from_stop_plan.success) << from_stop_plan.reason;
            const auto st_ok_start = exec_tamp.start_trajectory(from_stop_plan);
            EXPECT_EQ(st_ok_start.state, gp::ExecutionState::Executing);
            EXPECT_EQ(st_ok_start.outcome, gp::HandoffOutcome::Committed);
            EXPECT_EQ(st_ok_start.discard_reason, gp::PlanDiscardReason::None);
        }

        // P1-2c: Tampered candidate when old suffix is blocked AND braking fails -> EmergencyStop!
        {
            const auto& cur = exec_tamp.active_trajectory();
            const double t_fast = 0.25 * cur.duration();
            Eigen::VectorXd q_fast(4);
            cur.sample_single(t_fast, q_fast);
            auto snap = world->snapshot();
            std::vector<gp::Vec3> bpos(static_cast<size_t>(snap->kin.num_bodies()));
            std::vector<gp::Mat3> brot(static_cast<size_t>(snap->kin.num_bodies()));
            snap->kin.fk_single(q_fast.data(), bpos.data(), brot.data());
            add_box_obstacle(*world, "tamper_estop_wall", gp::Vec3(0.28, 0.28, 0.28), bpos.back());

            gp::PlanResultNative bad_cand = clean_init;
            bad_cand.world_version = world->version();
            bad_cand.trajectory.positions(2, 0) = 100.0;
            const auto st_es = exec_tamp.commit_replan(bad_cand, t_fast, std::min(t_fast + 0.05, cur.duration()));
            EXPECT_EQ(st_es.state, gp::ExecutionState::EmergencyStop);
            EXPECT_EQ(st_es.outcome, gp::HandoffOutcome::TriggeredEmergencyStop);
            EXPECT_FALSE(st_es.braking_certified);
            EXPECT_FALSE(exec_tamp.has_active_trajectory());
        }
    }
}

TEST(MotionPlanningCpp, ToppraOnline20HzStagedTimingAndMultiScenarioStress) {
    if (!gp::gobot_planning_has_toppra()) {
        GTEST_SKIP() << "Built with GOB_BUILD_TOPPRA=OFF";
    }

    using SteadyClock = std::chrono::steady_clock;
    auto elapsed_ms = [](SteadyClock::time_point t0) {
        return std::chrono::duration<double, std::milli>(SteadyClock::now() - t0).count();
    };
    auto percentile = [](std::vector<double> vals, double p) {
        if (vals.empty()) return 0.0;
        std::sort(vals.begin(), vals.end());
        const double idx = (p / 100.0) * static_cast<double>(vals.size() - 1);
        const size_t lo = static_cast<size_t>(std::floor(idx));
        const size_t hi = std::min(vals.size() - 1, lo + 1);
        const double frac = idx - static_cast<double>(lo);
        return vals[lo] * (1.0 - frac) + vals[hi] * frac;
    };

    const Eigen::VectorXd start = (Eigen::VectorXd(4) << -0.75, -0.4, 0.8, -0.4).finished();
    const Eigen::VectorXd goal = (Eigen::VectorXd(4) << 0.75, -0.4, 0.8, -0.4).finished();
    constexpr double dt_tick = 0.05;  // 20 Hz (50 ms budget)

    for (const int order : {3, 5}) {
        SCOPED_TRACE("stress_20hz_order=" + std::to_string(order));
        auto world = make_upright_cup_arm_world();
        add_box_obstacle(*world, "bg_box", gp::Vec3(0.10, 0.10, 0.10), gp::Vec3(-2.5, -2.5, 0.5));
        add_box_obstacle(*world, "bg_beacon", gp::Vec3(0.08, 0.08, 0.08), gp::Vec3(-2.6, 2.4, 0.5));
        gp::MotionPlannerNative planner(world);

        gp::SolverConfigNative cfg;
        cfg.waypoints = 14;
        cfg.margin = 0.002;
        cfg.has_world_margin = true;
        cfg.world_margin = 0.01;
        cfg.stop_at_endpoints = true;
        cfg.strict_ccd = true;
        cfg.spline_order = order;
        cfg.retimer = gp::RetimerType::Toppra;
        cfg.velocity_scale = 0.6;
        cfg.acceleration_scale = 0.8;
        cfg.jerk_scale = 0.8;

        gp::MotionPlanRequestNative init_req;
        init_req.start_q = start;
        init_req.goal_qs = {goal};
        init_req.config = cfg;
        const auto init_res = planner.plan(init_req);
        ASSERT_TRUE(init_res.success) << init_res.reason;

        // 1. Staged timing invariants + microsecond-sliver quintic braking slice regression:
        //    advancing a certified braking trajectory right across (knot + 2e-5 s) must never
        //    fail with spurious 60*ulp/h^3 jerk cancellation!
        {
            gp::OnlineTrajectoryExecutor ex_brk(world, cfg);
            const auto st0 = ex_brk.start_trajectory(init_res);
            ASSERT_EQ(st0.outcome, gp::HandoffOutcome::Committed);
            EXPECT_GT(st0.candidate_certify_ms, 0.0);
            EXPECT_GE(st0.total_ms, st0.candidate_certify_ms - 1e-3);

            Eigen::VectorXd q_m(4), dq_m(4), ddq_m(4);
            init_res.trajectory.sample_single(0.35 * init_res.trajectory.duration(), q_m, &dq_m, &ddq_m);
            const auto st_b = ex_brk.trigger_braking(q_m, dq_m, (order == 5) ? &ddq_m : nullptr);
            ASSERT_EQ(st_b.state, gp::ExecutionState::Braking);
            ASSERT_TRUE(st_b.braking_certified);
            EXPECT_GT(st_b.braking_certify_ms, 0.0);
            EXPECT_GE(st_b.total_ms, st_b.braking_certify_ms - 1e-3);

            const auto& btr = ex_brk.active_trajectory();
            ASSERT_GE(btr.num_waypoints(), 2);
            // Force a 20-microsecond sliver right past an interior knot if present, then finish to rest.
            if (btr.num_waypoints() >= 3 && btr.times(1) + 2e-5 < btr.duration()) {
                const auto st_sliver = ex_brk.advance_braking(btr.times(1) + 2e-5);
                EXPECT_NE(st_sliver.state, gp::ExecutionState::EmergencyStop) << st_sliver.reason;
                EXPECT_EQ(st_sliver.outcome, gp::HandoffOutcome::ContinuedBraking) << st_sliver.reason;
                EXPECT_GT(st_sliver.prefix_validate_ms, 0.0);
                EXPECT_EQ(st_sliver.braking_certify_ms, 0.0);
            }
            int guard = 0;
            while (ex_brk.state() == gp::ExecutionState::Braking && guard++ < 60) {
                const auto st_adv = ex_brk.advance_braking(dt_tick);
                EXPECT_NE(st_adv.state, gp::ExecutionState::EmergencyStop) << st_adv.reason;
                EXPECT_TRUE(std::isfinite(st_adv.prefix_validate_ms) && st_adv.prefix_validate_ms >= 0.0);
                EXPECT_GE(st_adv.total_ms, st_adv.prefix_validate_ms - 1e-3);
            }
            EXPECT_EQ(ex_brk.state(), gp::ExecutionState::Stopped);
        }

        // 2. Scenario 1 (Static continuous replanning) + Scenario 3 (High-frequency concurrent version
        //    updates) + Scenario 4 (Forced timeouts & cooperative cancellation) + Scenario 5 (Multi-cycle
        //    brake -> Stopped -> recover + E-stop latch/reset) at 20 Hz with full certification timing.
        {
            gp::OnlineTrajectoryExecutor exec(world, cfg);
            ASSERT_EQ(exec.start_trajectory(init_res).outcome, gp::HandoffOutcome::Committed);

            std::vector<double> full_tick_ms;
            std::vector<double> prefix_ms_vals;
            std::vector<double> cert_ms_vals;
            double max_pj = 0.0, max_vj = 0.0, max_aj = 0.0;
            int stale_discards = 0;
            int stale_commits = 0;
            int timeout_discards = 0;
            int cancel_discards = 0;
            int fresh_commits = 0;
            int reused_commits = 0;

            auto make_pos_frame = [](const gp::Vec3& p) {
                gp::Frame f = gp::Frame::Zero();
                f.leftCols<3>() = gp::Mat3::Identity();
                f.col(3) = p;
                return f;
            };
            // Background mutator bumping world_version at ~200 Hz during the high-freq window.
            std::atomic<bool> stop_bg{false};
            std::atomic<int> bg_bumps{0};
            std::thread bg_thread([&]() {
                int i = 0;
                while (!stop_bg.load(std::memory_order_relaxed)) {
                    const double dy = 0.02 * std::sin(0.15 * static_cast<double>(i++));
                    world->update_obstacle_pose("bg_beacon", make_pos_frame(gp::Vec3(-2.6, 2.4 + dy, 0.5)));
                    bg_bumps.fetch_add(1, std::memory_order_relaxed);
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                }
            });

            bool reached = false;
            for (int tick = 0; tick < 120; ++tick) {
                const auto t_tick0 = SteadyClock::now();
                const auto& cur = exec.active_trajectory();
                const double t_now = exec.t_on_active();
                const double t_sw = std::min(t_now + dt_tick, cur.duration());
                Eigen::VectorXd q_sw(4), dq_sw(4), ddq_sw(4);
                cur.sample_single(t_sw, q_sw, &dq_sw, &ddq_sw);

                gp::ReplanRequestNative rreq;
                rreq.q_now = q_sw;
                rreq.dq_now = dq_sw;
                if (order == 5) {
                    rreq.has_ddq_now = true;
                    rreq.ddq_now = ddq_sw;
                }
                rreq.has_prev_traj = true;
                rreq.prev_traj = cur;
                rreq.has_t_on_prev = true;
                rreq.t_on_prev = t_sw;
                rreq.has_goal = true;
                rreq.goal_qs = {goal};
                rreq.reuse_if_valid = !(tick > 0 && (tick % 5 == 0) && tick <= 25 && (cur.duration() - t_sw) > 0.25);
                rreq.time_budget_s = (tick == 2 || tick == 10) ? 1e-6 : 0.034;
                rreq.config = cfg;

                std::atomic<bool> cancel_tok{tick == 4 || tick == 14};
                const auto rres = planner.replan(rreq, &cancel_tok);
                if (tick == 6 || tick == 12) {
                    // Deterministic stale version bump between replan() and commit_replan().
                    world->update_obstacle_pose("bg_beacon", make_pos_frame(gp::Vec3(-2.58, 2.42, 0.5)));
                }
                const auto step = exec.commit_replan(rres, t_now, t_sw);
                const double tot_ms = elapsed_ms(t_tick0);
                full_tick_ms.push_back(tot_ms);
                prefix_ms_vals.push_back(step.prefix_validate_ms);
                if (step.candidate_certify_ms > 0.0) cert_ms_vals.push_back(step.candidate_certify_ms);

                EXPECT_GE(step.total_ms, step.prefix_validate_ms + step.candidate_certify_ms +
                                         step.suffix_validate_ms + step.braking_certify_ms - 1e-2);
                if (rres.success && rres.world_version != step.world_version &&
                    step.outcome == gp::HandoffOutcome::Committed) {
                    ++stale_commits;
                }
                if (step.discard_reason == gp::PlanDiscardReason::StaleWorldVersion) ++stale_discards;
                if (step.discard_reason == gp::PlanDiscardReason::TimedOut) ++timeout_discards;
                if (step.discard_reason == gp::PlanDiscardReason::Cancelled) ++cancel_discards;
                if (step.outcome == gp::HandoffOutcome::Committed) {
                    max_pj = std::max(max_pj, step.max_pos_jump);
                    max_vj = std::max(max_vj, step.max_vel_jump);
                    if (order == 5) max_aj = std::max(max_aj, step.max_acc_jump);
                    if (rres.diagnostics.seed_strategy == "reused_prev") ++reused_commits;
                    else ++fresh_commits;
                }

                Eigen::VectorXd q_end(4), dq_end(4);
                exec.active_trajectory().sample_single(exec.t_on_active(), q_end, &dq_end);
                if ((q_end - goal).norm() < 1e-3 && dq_end.norm() < 1e-3) {
                    reached = true;
                    break;
                }
            }
            stop_bg.store(true, std::memory_order_relaxed);
            bg_thread.join();

            EXPECT_TRUE(reached);
            EXPECT_EQ(stale_commits, 0);
            EXPECT_GT(bg_bumps.load(), 0);
            EXPECT_GE(stale_discards, 2);
            EXPECT_GE(timeout_discards, 2);
            EXPECT_GE(cancel_discards, 2);
            EXPECT_GT(reused_commits + fresh_commits, 0);
            EXPECT_LE(max_pj, 1e-6);
            EXPECT_LE(max_vj, 1e-5);
            if (order == 5) EXPECT_LE(max_aj, 1e-4);
            EXPECT_LT(percentile(full_tick_ms, 95.0), 50.0);
            EXPECT_GT(percentile(prefix_ms_vals, 50.0), 0.0);
        }

        // 3. Multi-cycle Brake -> Stopped -> Recover (3 cycles) + EmergencyStop -> Reset -> Recover.
        {
            gp::MotionPlanRequestNative req_ab = init_req;
            gp::MotionPlanRequestNative req_ba = init_req;
            req_ba.start_q = goal;
            req_ba.goal_qs = {start};
            const auto plan_ab = planner.plan(req_ab);
            const auto plan_ba = planner.plan(req_ba);
            ASSERT_TRUE(plan_ab.success && plan_ba.success);

            gp::OnlineTrajectoryExecutor ex_cyc(world, cfg);
            ASSERT_EQ(ex_cyc.start_trajectory(plan_ab).outcome, gp::HandoffOutcome::Committed);
            Eigen::VectorXd target = goal;
            int brake_cycles = 0;
            int recoveries = 0;
            for (int c = 0; c < 3; ++c) {
                const auto& cur = ex_cyc.active_trajectory();
                const double t_now = std::min(0.15 * cur.duration(), cur.duration());
                Eigen::VectorXd q_now(4), dq_now(4), ddq_now(4);
                cur.sample_single(t_now, q_now, &dq_now, &ddq_now);
                const auto st_b = ex_cyc.trigger_braking(q_now, dq_now, (order == 5) ? &ddq_now : nullptr);
                ASSERT_EQ(st_b.state, gp::ExecutionState::Braking) << st_b.reason;
                ASSERT_TRUE(st_b.braking_certified);
                int guard = 0;
                while (ex_cyc.state() == gp::ExecutionState::Braking && guard++ < 80) {
                    const auto st_a = ex_cyc.advance_braking(dt_tick);
                    ASSERT_NE(st_a.state, gp::ExecutionState::EmergencyStop) << st_a.reason;
                }
                ASSERT_EQ(ex_cyc.state(), gp::ExecutionState::Stopped);
                ++brake_cycles;

                target = ((c % 2) == 0) ? goal : start;
                gp::MotionPlanRequestNative rec_req = init_req;
                rec_req.start_q = ex_cyc.stopped_position();
                rec_req.goal_qs = {target};
                const auto rec_plan = planner.plan(rec_req);
                ASSERT_TRUE(rec_plan.success) << rec_plan.reason;
                const auto st_rec = ex_cyc.commit_replan(rec_plan, 0.0, 0.0);
                ASSERT_EQ(st_rec.state, gp::ExecutionState::Executing) << st_rec.reason;
                ASSERT_EQ(st_rec.outcome, gp::HandoffOutcome::Committed);
                EXPECT_LE(st_rec.max_pos_jump, 1e-6);
                EXPECT_LE(st_rec.max_vel_jump, 1e-5);
                if (order == 5) EXPECT_LE(st_rec.max_acc_jump, 1e-4);
                ++recoveries;
            }
            EXPECT_EQ(brake_cycles, 3);
            EXPECT_EQ(recoveries, 3);
        }

        // 4. Verify deadline / cancellation propagation directly inside retime_candidate_toppra().
        {
            const Eigen::VectorXd vmax = world->snapshot()->kin.velocity_limit() * cfg.velocity_scale;
            const Eigen::VectorXd amax = world->snapshot()->kin.acceleration_limit() * cfg.acceleration_scale;
            const Eigen::VectorXd jmax = world->snapshot()->kin.jerk_limit() * cfg.jerk_scale;
            const Eigen::VectorXd& lo = world->snapshot()->kin.lower();
            const Eigen::VectorXd& hi = world->snapshot()->kin.upper();
            Eigen::VectorXd v0(4), a0(4);
            init_res.trajectory.sample_single(0.2 * init_res.trajectory.duration(), v0, &v0, &a0);

            std::atomic<bool> cancel_now{true};
            const auto out_c = gp::retime_candidate_toppra(
                init_res.trajectory.positions, vmax, amax, true, nullptr, &jmax, order, &lo, &hi,
                &v0, (order == 5) ? &a0 : nullptr, nullptr, &cancel_now);
            EXPECT_TRUE(out_c.cancelled);
            EXPECT_FALSE(out_c.head_feasible);

            const auto expired = SteadyClock::now() - std::chrono::milliseconds(1);
            const auto out_t = gp::retime_candidate_toppra(
                init_res.trajectory.positions, vmax, amax, true, nullptr, &jmax, order, &lo, &hi,
                &v0, (order == 5) ? &a0 : nullptr, &expired, nullptr);
            EXPECT_TRUE(out_t.timed_out);
            EXPECT_FALSE(out_t.head_feasible);
        }

        // 5. P1/P2: Real wall-clock > 50 ms computation overrun late-handoff verification.
        //    Candidate targets scheduled t_sw = t_plan_start + 50 ms, then sleeps 65 ms in real
        //    wall-clock time so the robot reaches t_actual > t_sw. Callers MUST pass live t_actual
        //    as t_now (commit_replan(cand, t_actual, t_actual) or (t_actual, t_next)) so any
        //    triggered braking starts strictly from the live state at t_actual with zero jump!
        {
            const auto fresh_init = planner.plan(init_req);
            ASSERT_TRUE(fresh_init.success) << fresh_init.reason;
            gp::OnlineTrajectoryExecutor ex_late(world, cfg);
            ASSERT_EQ(ex_late.start_trajectory(fresh_init).outcome, gp::HandoffOutcome::Committed);
            const double dur = fresh_init.trajectory.duration();

            // 5a. Real > 50 ms delay with safe remaining suffix -> HandoffDiscontinuity + ContinuedActive.
            const double t_plan1 = 0.12 * dur;
            const double t_sw1 = std::min(t_plan1 + dt_tick, dur);
            Eigen::VectorXd q_sw1(4), dq_sw1(4), ddq_sw1(4);
            fresh_init.trajectory.sample_single(t_sw1, q_sw1, &dq_sw1, &ddq_sw1);
            gp::ReplanRequestNative late_req;
            late_req.q_now = q_sw1;
            late_req.dq_now = dq_sw1;
            if (order == 5) {
                late_req.has_ddq_now = true;
                late_req.ddq_now = ddq_sw1;
            }
            late_req.has_prev_traj = true;
            late_req.prev_traj = fresh_init.trajectory;
            late_req.has_t_on_prev = true;
            late_req.t_on_prev = t_sw1;
            late_req.config = cfg;

            const auto t_wall0 = SteadyClock::now();
            const auto late_cand = planner.replan(late_req);
            ASSERT_TRUE(late_cand.success) << late_cand.reason;
            std::this_thread::sleep_for(std::chrono::milliseconds(65));
            const double dt_actual = std::chrono::duration<double>(SteadyClock::now() - t_wall0).count();
            ASSERT_GT(dt_actual, dt_tick);
            const double t_actual1 = std::min(t_plan1 + dt_actual, dur);
            ASSERT_GT(t_actual1, t_sw1 + 1e-3);

            const auto st_late_safe = ex_late.commit_replan(late_cand, t_actual1, t_actual1);
            EXPECT_EQ(st_late_safe.state, gp::ExecutionState::Executing);
            EXPECT_EQ(st_late_safe.outcome, gp::HandoffOutcome::ContinuedActive);
            EXPECT_EQ(st_late_safe.discard_reason, gp::PlanDiscardReason::HandoffDiscontinuity);
            EXPECT_TRUE(st_late_safe.prefix_safe);
            EXPECT_GT(st_late_safe.max_pos_jump, 1e-4);
            EXPECT_NEAR(ex_late.t_on_active(), t_actual1, 1e-12);

            // Backdating the same late candidate to (t_plan1, t_sw1) after t_on_active moved to t_actual1 is blocked!
            const auto st_back = ex_late.commit_replan(late_cand, t_plan1, t_sw1);
            EXPECT_EQ(st_back.state, gp::ExecutionState::Executing);
            EXPECT_EQ(st_back.outcome, gp::HandoffOutcome::ContinuedActive);
            EXPECT_EQ(st_back.discard_reason, gp::PlanDiscardReason::InvalidExecutionTime);
            EXPECT_FALSE(st_back.prefix_safe);
            EXPECT_NEAR(ex_late.t_on_active(), t_actual1, 1e-12);

            // 5b. Real > 50 ms delay while an obstacle blocks downstream suffix -> Braking from live t_actual2!
            const double t_plan2 = ex_late.t_on_active();
            const double t_sw2 = std::min(t_plan2 + dt_tick, dur);
            Eigen::VectorXd q_sw2(4), dq_sw2(4), ddq_sw2(4);
            fresh_init.trajectory.sample_single(t_sw2, q_sw2, &dq_sw2, &ddq_sw2);
            late_req.q_now = q_sw2;
            late_req.dq_now = dq_sw2;
            if (order == 5) late_req.ddq_now = ddq_sw2;
            late_req.t_on_prev = t_sw2;

            const auto t_wall1 = SteadyClock::now();
            auto late_cand2 = planner.replan(late_req);
            ASSERT_TRUE(late_cand2.success) << late_cand2.reason;
            std::this_thread::sleep_for(std::chrono::milliseconds(65));
            auto snap = world->snapshot();
            Eigen::VectorXd q_down(4);
            fresh_init.trajectory.sample_single(std::min(0.88 * dur, dur - 0.04), q_down);
            std::vector<gp::Vec3> bpos(static_cast<size_t>(snap->kin.num_bodies()));
            std::vector<gp::Mat3> brot(static_cast<size_t>(snap->kin.num_bodies()));
            snap->kin.fk_single(q_down.data(), bpos.data(), brot.data());
            add_box_obstacle(*world, "wallclock_late_wall", gp::Vec3(0.14, 0.14, 0.30), bpos.back());
            const double dt_actual2 = std::chrono::duration<double>(SteadyClock::now() - t_wall1).count();
            const double t_actual2 = std::min(t_plan2 + dt_actual2, dur);

            Eigen::VectorXd q_live2(4), dq_live2(4), ddq_live2(4);
            fresh_init.trajectory.sample_single(t_actual2, q_live2, &dq_live2, &ddq_live2);
            const auto st_late_brk = ex_late.commit_replan(late_cand2, t_actual2, t_actual2);
            ASSERT_EQ(st_late_brk.state, gp::ExecutionState::Braking) << st_late_brk.reason;
            EXPECT_EQ(st_late_brk.outcome, gp::HandoffOutcome::EnteredBraking);
            EXPECT_TRUE(st_late_brk.braking_certified);
            {
                Eigen::VectorXd bp0(4), bv0(4), ba0(4);
                ex_late.active_trajectory().sample_single(0.0, bp0, &bv0, &ba0);
                EXPECT_LE((bp0 - q_live2).lpNorm<Eigen::Infinity>(), 1e-8);
                EXPECT_LE((bv0 - dq_live2).lpNorm<Eigen::Infinity>(), 1e-8);
                if (order == 5) {
                    EXPECT_LE((ba0 - ddq_live2).lpNorm<Eigen::Infinity>(), 1e-8);
                }
            }
            world->remove_obstacle("wallclock_late_wall");

            // 5c. Real > 50 ms delay + upcoming prefix collision [t_actual3, t_next3] ->
            //     UnsafeExecutionPrefix certified Braking anchored strictly at live t_actual3!
            const auto fresh_init3 = planner.plan(init_req);
            ASSERT_TRUE(fresh_init3.success) << fresh_init3.reason;
            gp::OnlineTrajectoryExecutor ex_pref(world, cfg);
            ASSERT_EQ(ex_pref.start_trajectory(fresh_init3).outcome, gp::HandoffOutcome::Committed);
            const double dur3 = fresh_init3.trajectory.duration();
            const double t_plan3 = 0.08 * dur3;
            const double t_sw3 = std::min(t_plan3 + dt_tick, dur3);
            Eigen::VectorXd q_sw3(4), dq_sw3(4), ddq_sw3(4);
            fresh_init3.trajectory.sample_single(t_sw3, q_sw3, &dq_sw3, &ddq_sw3);
            late_req.prev_traj = fresh_init3.trajectory;
            late_req.q_now = q_sw3;
            late_req.dq_now = dq_sw3;
            if (order == 5) late_req.ddq_now = ddq_sw3;
            late_req.t_on_prev = t_sw3;

            const auto t_wall2 = SteadyClock::now();
            const auto late_cand3 = planner.replan(late_req);
            ASSERT_TRUE(late_cand3.success) << late_cand3.reason;
            std::this_thread::sleep_for(std::chrono::milliseconds(65));
            const double dt_actual3 = std::chrono::duration<double>(SteadyClock::now() - t_wall2).count();
            const double t_actual3 = std::min(t_plan3 + dt_actual3, dur3);
            const double t_probe3 = std::min(t_actual3 + 0.50, dur3 - 0.05);
            const double t_next3 = std::min(t_probe3 + 0.02, dur3);
            auto snap3 = world->snapshot();
            Eigen::VectorXd q_p3(4);
            fresh_init3.trajectory.sample_single(t_probe3, q_p3);
            snap3->kin.fk_single(q_p3.data(), bpos.data(), brot.data());
            add_box_obstacle(*world, "wallclock_prefix_wall", gp::Vec3(0.12, 0.12, 0.24), bpos.back());

            Eigen::VectorXd q_live3(4), dq_live3(4), ddq_live3(4);
            fresh_init3.trajectory.sample_single(t_actual3, q_live3, &dq_live3, &ddq_live3);
            const auto st_pref_brk = ex_pref.commit_replan(late_cand3, t_actual3, t_next3);
            ASSERT_EQ(st_pref_brk.state, gp::ExecutionState::Braking) << st_pref_brk.reason;
            EXPECT_EQ(st_pref_brk.outcome, gp::HandoffOutcome::EnteredBraking);
            EXPECT_EQ(st_pref_brk.discard_reason, gp::PlanDiscardReason::UnsafeExecutionPrefix);
            EXPECT_FALSE(st_pref_brk.prefix_safe);
            EXPECT_TRUE(st_pref_brk.braking_certified);
            {
                Eigen::VectorXd bp0(4), bv0(4), ba0(4);
                ex_pref.active_trajectory().sample_single(0.0, bp0, &bv0, &ba0);
                EXPECT_LE((bp0 - q_live3).lpNorm<Eigen::Infinity>(), 1e-8);
                EXPECT_LE((bv0 - dq_live3).lpNorm<Eigen::Infinity>(), 1e-8);
                if (order == 5) {
                    EXPECT_LE((ba0 - ddq_live3).lpNorm<Eigen::Infinity>(), 1e-8);
                }
            }
            world->remove_obstacle("wallclock_prefix_wall");
        }
    }
}

TEST(MotionPlanningCpp, AbiLayoutSingletonAndCrossDsoOwnership) {
    const auto local_abi = gp::current_tu_planning_abi_info();
    const auto lib_abi = gp::gobot_planning_abi_info();
    EXPECT_EQ(local_abi.abi_version, lib_abi.abi_version);
    EXPECT_EQ(local_abi.eigen_max_align_bytes, lib_abi.eigen_max_align_bytes);
    EXPECT_EQ(local_abi.eigen_max_static_align_bytes, lib_abi.eigen_max_static_align_bytes);
    EXPECT_EQ(local_abi.eigen_malloc_already_aligned, lib_abi.eigen_malloc_already_aligned);
    EXPECT_EQ(local_abi.frame_size, lib_abi.frame_size);
    EXPECT_EQ(local_abi.frame_align, lib_abi.frame_align);
    EXPECT_EQ(local_abi.world_shape_size, lib_abi.world_shape_size);
    EXPECT_EQ(local_abi.world_shape_align, lib_abi.world_shape_align);
    EXPECT_EQ(local_abi.collision_shape_size, lib_abi.collision_shape_size);
    EXPECT_EQ(local_abi.collision_shape_align, lib_abi.collision_shape_align);
    EXPECT_EQ(local_abi.kinematics_model_size, lib_abi.kinematics_model_size);
    EXPECT_EQ(local_abi.kinematics_model_align, lib_abi.kinematics_model_align);
    EXPECT_EQ(local_abi, lib_abi);
    EXPECT_EQ(sizeof(gp::VoxelESDF), gp::gobot_planning_voxel_esdf_size());
    EXPECT_EQ(alignof(gp::VoxelESDF), gp::gobot_planning_voxel_esdf_align());
    EXPECT_EQ(sizeof(gp::L1BoxQPResult), gp::gobot_planning_l1_box_qp_result_size());
    EXPECT_EQ(alignof(gp::L1BoxQPResult), gp::gobot_planning_l1_box_qp_result_align());
    EXPECT_EQ(sizeof(gp::TrajectoryNative), gp::gobot_planning_trajectory_native_size());
    EXPECT_EQ(alignof(gp::TrajectoryNative), gp::gobot_planning_trajectory_native_align());
    EXPECT_EQ(sizeof(gp::WorldSnapshot), gp::gobot_planning_world_snapshot_size());
    EXPECT_EQ(alignof(gp::WorldSnapshot), gp::gobot_planning_world_snapshot_align());
    EXPECT_EQ(sizeof(gp::SQPJobSpecNative), gp::gobot_planning_sqp_job_spec_size());
    EXPECT_EQ(alignof(gp::SQPJobSpecNative), gp::gobot_planning_sqp_job_spec_align());
    EXPECT_EQ(sizeof(gp::ManifoldSplineCheckResult), gp::gobot_planning_manifold_spline_check_result_size());
    EXPECT_EQ(alignof(gp::ManifoldSplineCheckResult), gp::gobot_planning_manifold_spline_check_result_align());
    EXPECT_EQ(sizeof(gp::CartesianPlanRequestNative), gp::gobot_planning_cartesian_plan_request_size());
    EXPECT_EQ(alignof(gp::CartesianPlanRequestNative), gp::gobot_planning_cartesian_plan_request_align());
    EXPECT_EQ(sizeof(gp::PreviewIKResultNative), gp::gobot_planning_preview_ik_result_size());
    EXPECT_EQ(alignof(gp::PreviewIKResultNative), gp::gobot_planning_preview_ik_result_align());
    EXPECT_EQ(sizeof(gp::PlanResultNative), gp::gobot_planning_plan_result_size());
    EXPECT_EQ(alignof(gp::PlanResultNative), gp::gobot_planning_plan_result_align());

    // ThreadPool::instance() must resolve to the single libgobot_planning.so instance.
    const auto local_pool_addr = reinterpret_cast<std::uintptr_t>(&gp::ThreadPool::instance());
    const auto lib_pool_addr = gp::gobot_planning_thread_pool_address();
    EXPECT_NE(lib_pool_addr, 0u);
    EXPECT_EQ(local_pool_addr, lib_pool_addr);

    // Cross-DSO Eigen dynamic allocation, mutation, and destruction across caller <-> libgobot_planning.so.
    auto world = make_planar_arm_world();
    auto snap = world->snapshot();
    Eigen::Vector2d q(0.25, -0.35);
    std::vector<gp::Vec3> bpos(static_cast<size_t>(snap->kin.num_bodies()));
    std::vector<gp::Mat3> brot(static_cast<size_t>(snap->kin.num_bodies()));
    std::vector<gp::Vec3> jorig(static_cast<size_t>(snap->kin.num_joints()));
    std::vector<gp::Vec3> jaxis(static_cast<size_t>(snap->kin.num_joints()));
    snap->kin.fk_single(q.data(), bpos.data(), brot.data(), jorig.data(), jaxis.data());

    gp::PoseConstraintSpec spec;
    spec.link_id = snap->kin.num_bodies() - 1;
    spec.has_position = true;
    spec.has_rotation = true;
    spec.position = bpos[static_cast<size_t>(spec.link_id)] + gp::Vec3(0.05, -0.02, 0.0);
    spec.rotation = brot[static_cast<size_t>(spec.link_id)];
    Eigen::VectorXd residual;
    Eigen::MatrixXd jacobian;
    EXPECT_FALSE(snap->kin.eval_pose_constraint(spec, bpos.data(), brot.data(), jorig.data(), jaxis.data(), residual, &jacobian));
    EXPECT_EQ(residual.size(), 6);
    EXPECT_EQ(jacobian.rows(), 6);
    EXPECT_EQ(jacobian.cols(), snap->kin.num_joints());
    residual *= 2.0;
    jacobian.conservativeResize(6, snap->kin.num_joints() + 1);
    jacobian.col(snap->kin.num_joints()).setZero();

    // Cross-DSO VoxelESDF + Coal BVHModel/Convex mesh creation, distance query, and destruction.
    std::vector<uint8_t> occ(8 * 8 * 8, 0);
    occ[3 * 64 + 3 * 8 + 3] = 1;
    auto esdf = gp::VoxelESDF::from_occupancy_grid(occ.data(), 8, 8, 8, gp::Vec3::Zero(), 0.05);
    gp::Vec3 grad = gp::Vec3::Zero();
    const double d_esdf = esdf->query(gp::Vec3(0.25, 0.25, 0.25), &grad);
    EXPECT_TRUE(std::isfinite(d_esdf));
    EXPECT_TRUE(grad.allFinite());

    const std::vector<gp::Vec3> tetra_verts = {
        {0.0, 0.0, 0.0}, {0.1, 0.0, 0.0}, {0.0, 0.1, 0.0}, {0.0, 0.0, 0.1}
    };
    const std::vector<uint32_t> tetra_idx = {0, 2, 1, 0, 1, 3, 1, 2, 3, 2, 0, 3};
    auto probe = gp::make_sphere_shape("abi_probe_sphere", 0.03);
    for (int i = 0; i < 60; ++i) {
        auto mesh = gp::make_mesh_shape("abi_mesh_" + std::to_string(i), tetra_verts, tetra_idx);
        ASSERT_NE(mesh->original, nullptr);
        ASSERT_NE(mesh->convex, nullptr);
        coal::DistanceRequest dreq;
        coal::DistanceResult dres;
        coal::Transform3s tf_a = coal::Transform3s::Identity();
        coal::Transform3s tf_b(coal::Matrix3s::Identity(), coal::Vec3s(0.3, 0.0, 0.0));
        const double dist = coal::distance(mesh->original.get(), tf_a, probe->convex.get(), tf_b, dreq, dres);
        EXPECT_GT(dist, 0.1);
    }
}

TEST(MotionPlanningCpp, ThreadPoolNestedConcurrentAndExceptionRecovery) {
    auto& pool = gp::ThreadPool::instance();
    EXPECT_GE(pool.max_threads(), 1u);

    // Nested parallel_for must not deadlock.
    constexpr int64_t kOuter = 16;
    constexpr int64_t kInner = 64;
    std::vector<int64_t> row_sums(static_cast<size_t>(kOuter), 0);
    pool.parallel_for(kOuter, 1, [&](int64_t ob, int64_t oe) {
        for (int64_t r = ob; r < oe; ++r) {
            std::atomic<int64_t> sum{0};
            pool.parallel_for(kInner, 4, [&](int64_t ib, int64_t ie) {
                int64_t local = 0;
                for (int64_t c = ib; c < ie; ++c) {
                    local += r * kInner + c;
                }
                sum.fetch_add(local, std::memory_order_relaxed);
            });
            row_sums[static_cast<size_t>(r)] = sum.load(std::memory_order_relaxed);
        }
    });
    int64_t total = 0;
    for (int64_t v : row_sums) total += v;
    const int64_t n = kOuter * kInner;
    EXPECT_EQ(total, n * (n - 1) / 2);

    // Concurrent external callers.
    std::atomic<int> failures{0};
    std::vector<std::thread> callers;
    for (int t = 0; t < 4; ++t) {
        callers.emplace_back([&, t] {
            for (int round = 0; round < 8; ++round) {
                std::vector<int> out(128, 0);
                pool.parallel_for(128, 8, [&](int64_t b, int64_t e) {
                    for (int64_t i = b; i < e; ++i) {
                        out[static_cast<size_t>(i)] = static_cast<int>(i + t + round);
                    }
                });
                for (int64_t i = 0; i < 128; ++i) {
                    if (out[static_cast<size_t>(i)] != static_cast<int>(i + t + round)) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }
        });
    }
    for (auto& th : callers) th.join();
    EXPECT_EQ(failures.load(), 0);

    // Exception propagation + clean subsequent execution.
    if (pool.max_threads() > 1u) {
        EXPECT_THROW(
            pool.parallel_for(256, 8, [](int64_t b, int64_t e) {
                if (b > 0 && b < e) throw std::runtime_error("pool worker error");
            }),
            std::runtime_error);
    }
    EXPECT_THROW(
        pool.parallel_for(256, 8, [](int64_t b, int64_t e) {
            if (b == 0 && e > 0) throw std::runtime_error("pool caller error");
        }),
        std::runtime_error);
    std::atomic<int64_t> recovered{0};
    pool.parallel_for(256, 8, [&](int64_t b, int64_t e) {
        int64_t local = 0;
        for (int64_t i = b; i < e; ++i) local += i;
        recovered.fetch_add(local, std::memory_order_relaxed);
    });
    EXPECT_EQ(recovered.load(), 256LL * 255LL / 2LL);
}

TEST(MotionPlanningCpp, ConfigurationClearanceAndTrajectoryProfileMatchesSweep) {
    auto world = make_upright_cup_arm_world();
    add_box_obstacle(*world, "side_pillar", gp::Vec3(0.18, 0.18, 0.50), gp::Vec3(0.55, 0.22, 0.35));

    // Verify set_acceleration_limits validation and CoW snapshot version bump.
    const uint64_t ver_before = world->version();
    Eigen::VectorXd new_acc = Eigen::VectorXd::Constant(4, 6.5);
    world->set_acceleration_limits(new_acc);
    EXPECT_EQ(world->version(), ver_before + 1);
    EXPECT_TRUE(world->snapshot()->kin.acceleration_limit().isApprox(new_acc, 1e-12));
    EXPECT_THROW(world->set_acceleration_limits(Eigen::VectorXd::Constant(3, 5.0)), std::invalid_argument);
    EXPECT_THROW(world->set_acceleration_limits(Eigen::VectorXd::Constant(4, -1.0)), std::invalid_argument);

    gp::MotionPlannerNative planner(world);
    gp::MotionPlanRequestNative req;
    req.start_q = (Eigen::VectorXd(4) << -0.5, 0.35, -0.55, 0.2).finished();
    req.goal_qs = {(Eigen::VectorXd(4) << 0.5, 0.35, -0.55, 0.2).finished()};
    req.config.waypoints = 12;
    req.config.margin = 0.002;
    req.config.has_world_margin = true;
    req.config.world_margin = 0.01;
    req.config.stop_at_endpoints = true;
    req.config.retime = true;

    const auto res = planner.plan(req);
    ASSERT_TRUE(res.success) << res.reason;

    const auto snap = world->snapshot();
    const auto sweep = gp::evaluate_trajectory_sampled_clearance(
        *snap, res.trajectory, 0.002, 0.01, 4, true, nullptr);
    ASSERT_TRUE(sweep.valid);
    ASSERT_EQ(static_cast<int>(sweep.sample_times.size()), sweep.samples_checked);
    ASSERT_EQ(static_cast<int>(sweep.sample_min_distances.size()), sweep.samples_checked);
    ASSERT_EQ(static_cast<int>(sweep.sample_required_margins.size()), sweep.samples_checked);
    ASSERT_EQ(static_cast<int>(sweep.sample_is_self.size()), sweep.samples_checked);
    ASSERT_EQ(static_cast<int>(sweep.sample_mesh_intersection.size()), sweep.samples_checked);
    ASSERT_EQ(static_cast<int>(sweep.sample_margin_violation.size()), sweep.samples_checked);
    EXPECT_DOUBLE_EQ(sweep.sample_times.front(), res.trajectory.times(0));
    EXPECT_DOUBLE_EQ(sweep.sample_times.back(), res.trajectory.times(res.trajectory.num_waypoints() - 1));
    EXPECT_FALSE(sweep.margin_violation);

    // Find worst sample by margin-aware ranking and confirm it matches sweep summary.
    size_t worst_idx = 0;
    auto sample_rank = [&](size_t i) {
        return std::make_tuple(
            sweep.sample_mesh_intersection[i] == 0,
            sweep.sample_margin_violation[i] == 0,
            sweep.sample_min_distances[i] - sweep.sample_required_margins[i],
            sweep.sample_min_distances[i]);
    };
    for (size_t i = 1; i < sweep.sample_times.size(); ++i) {
        if (sample_rank(i) < sample_rank(worst_idx)) worst_idx = i;
    }
    EXPECT_NEAR(sweep.sample_min_distances[worst_idx], sweep.min_distance, 1e-9);
    EXPECT_DOUBLE_EQ(sweep.sample_required_margins[worst_idx], sweep.required_margin);
    EXPECT_EQ(sweep.sample_is_self[worst_idx] != 0, sweep.is_self);
    EXPECT_EQ(sweep.sample_margin_violation[worst_idx] != 0, sweep.margin_violation);

    // Single-configuration query at worst_time must match the sweep minimum distance, margin metadata, and witness.
    Eigen::VectorXd q_worst(4);
    res.trajectory.sample_single(sweep.worst_time, q_worst);
    const auto single = gp::evaluate_configuration_clearance(*snap, q_worst, 0.002, 0.01, true);
    ASSERT_TRUE(single.valid);
    EXPECT_NEAR(single.min_distance, sweep.min_distance, 1e-9);
    EXPECT_EQ(single.is_self, sweep.is_self);
    EXPECT_DOUBLE_EQ(single.required_margin, sweep.required_margin);
    EXPECT_EQ(single.margin_violation, sweep.margin_violation);
    EXPECT_EQ(single.shape_pair, sweep.shape_pair);
    EXPECT_EQ(single.has_witness, sweep.has_witness);
    if (single.has_witness) {
        EXPECT_LT((single.witness_a - sweep.witness_a).norm(), 1e-9);
        EXPECT_LT((single.witness_b - sweep.witness_b).norm(), 1e-9);
    }

    // Invalid configuration size or NaN must safely return invalid without throwing.
    EXPECT_FALSE(gp::evaluate_configuration_clearance(*snap, Eigen::VectorXd::Zero(2), 0.002, 0.01, true).valid);
    Eigen::VectorXd q_nan = q_worst;
    q_nan(0) = std::numeric_limits<double>::quiet_NaN();
    EXPECT_FALSE(gp::evaluate_configuration_clearance(*snap, q_nan, 0.002, 0.01, true).valid);
}

TEST(MotionPlanningCpp, ClearanceDistinguishesSelfAndWorldMarginViolations) {
    auto world = make_planar_arm_world();
    // At q = [0, 0], arm::tip sphere (r = 0.04) is centered at (1.0, 0, 0).
    // Add a non-adjacent mobile shape on arm::base (r = 0.04) at (0.916, 0, 0) -> 4 mm self clearance.
    auto base_sphere = std::make_shared<gp::CollisionShape>();
    base_sphere->label = "base_probe";
    base_sphere->kind = 2;
    base_sphere->radius = 0.04;
    base_sphere->convex = std::make_shared<coal::Sphere>(0.04);
    base_sphere->finalize_bounds();
    gp::WorldShape base_ws;
    base_ws.name = "arm/base/probe";
    base_ws.link_key = "arm::base";
    base_ws.body_id = 0;
    base_ws.local_frame.setZero();
    base_ws.local_frame.leftCols<3>() = gp::Mat3::Identity();
    base_ws.local_frame.col(3) = gp::Vec3(0.916, 0.0, 0.0);
    base_ws.shape = base_sphere;
    world->add_shape(base_ws);

    // Add world box (half-size 0.05) at x = 1.095 -> left face at 1.045, tip right face at 1.040 -> 5 mm world gap.
    add_box_obstacle(*world, "close_box", gp::Vec3(0.10, 0.10, 0.10), gp::Vec3(1.095, 0.0, 0.0));

    const Eigen::Vector2d q0(0.0, 0.0);
    const auto snap_5mm = world->snapshot();

    // Self margin = 2 mm (4 mm self gap is SAFE), World margin = 10 mm (5 mm world gap is VIOLATING).
    // World violation must win over the physically closer but safe self pair.
    const auto clr_viol = gp::evaluate_configuration_clearance(*snap_5mm, q0, 0.002, 0.010, true);
    ASSERT_TRUE(clr_viol.valid);
    EXPECT_FALSE(clr_viol.mesh_intersection);
    EXPECT_FALSE(clr_viol.is_self);
    EXPECT_DOUBLE_EQ(clr_viol.required_margin, 0.010);
    EXPECT_TRUE(clr_viol.margin_violation);
    EXPECT_NEAR(clr_viol.min_distance, 0.005, 1e-4);

    // Trajectory sweep across q0 must report identical world-margin violation and per-sample flags.
    gp::TrajectoryNative traj;
    traj.times = (Eigen::VectorXd(2) << 0.0, 1.0).finished();
    traj.positions.resize(2, 2);
    traj.positions << 0.0, 0.0, 0.0, 0.0;
    traj.velocities = gp::RowMatrixXd::Zero(2, 2);
    traj.accelerations = gp::RowMatrixXd::Zero(2, 2);
    traj.spline_order = 3;
    const auto sweep_viol = gp::evaluate_trajectory_sampled_clearance(
        *snap_5mm, traj, 0.002, 0.010, 2, true, nullptr);
    ASSERT_TRUE(sweep_viol.valid);
    EXPECT_FALSE(sweep_viol.is_self);
    EXPECT_DOUBLE_EQ(sweep_viol.required_margin, 0.010);
    EXPECT_TRUE(sweep_viol.margin_violation);
    EXPECT_NEAR(sweep_viol.min_distance, 0.005, 1e-4);
    ASSERT_FALSE(sweep_viol.sample_margin_violation.empty());
    EXPECT_EQ(sweep_viol.sample_margin_violation[0], 1u);
    EXPECT_EQ(sweep_viol.sample_is_self[0], 0u);
    EXPECT_DOUBLE_EQ(sweep_viol.sample_required_margins[0], 0.010);

    // Negative world_margin falls back to self margin (2 mm) -> both 4 mm and 5 mm are safe; 4 mm self pair wins.
    const auto clr_fallback = gp::evaluate_configuration_clearance(*snap_5mm, q0, 0.002, -1.0, true);
    ASSERT_TRUE(clr_fallback.valid);
    EXPECT_TRUE(clr_fallback.is_self);
    EXPECT_DOUBLE_EQ(clr_fallback.required_margin, 0.002);
    EXPECT_FALSE(clr_fallback.margin_violation);
    EXPECT_NEAR(clr_fallback.min_distance, 0.004, 1e-4);

    // Move world box out to 11 mm gap (1.101) -> both safe, world headroom +1 mm < self headroom +2 mm.
    gp::Frame box_11mm = gp::Frame::Zero();
    box_11mm.leftCols<3>() = gp::Mat3::Identity();
    box_11mm.col(3) = gp::Vec3(1.101, 0.0, 0.0);
    world->update_obstacle_pose("close_box", box_11mm);
    const auto clr_safe_world = gp::evaluate_configuration_clearance(*world->snapshot(), q0, 0.002, 0.010, true);
    ASSERT_TRUE(clr_safe_world.valid);
    EXPECT_FALSE(clr_safe_world.is_self);
    EXPECT_DOUBLE_EQ(clr_safe_world.required_margin, 0.010);
    EXPECT_FALSE(clr_safe_world.margin_violation);
    EXPECT_NEAR(clr_safe_world.min_distance, 0.011, 1e-4);

    // Move world box far away (30 mm gap -> headroom +20 mm > self headroom +2 mm) -> safe self pair wins.
    gp::Frame box_30mm = gp::Frame::Zero();
    box_30mm.leftCols<3>() = gp::Mat3::Identity();
    box_30mm.col(3) = gp::Vec3(1.120, 0.0, 0.0);
    world->update_obstacle_pose("close_box", box_30mm);
    const auto clr_safe_self = gp::evaluate_configuration_clearance(*world->snapshot(), q0, 0.002, 0.010, true);
    ASSERT_TRUE(clr_safe_self.valid);
    EXPECT_TRUE(clr_safe_self.is_self);
    EXPECT_DOUBLE_EQ(clr_safe_self.required_margin, 0.002);
    EXPECT_FALSE(clr_safe_self.margin_violation);
    EXPECT_NEAR(clr_safe_self.min_distance, 0.004, 1e-4);
}

TEST(MotionPlanningCpp, ContinuousLockedJointCertificationAndUnifiedTolerances) {
    auto world = make_planar_arm_world();
    world->set_jerk_limits(Eigen::Vector2d(100.0, 100.0));
    const auto snap = world->snapshot();
    const std::vector<uint8_t> lock_j0 = {0u, 1u};

    auto make_two_knot = [&](int order, double dur,
                             double p0, double p1,
                             double v0, double v1,
                             double a0 = 0.0, double a1 = 0.0) {
        gp::TrajectoryNative t;
        t.spline_order = order;
        t.times = (Eigen::VectorXd(2) << 0.0, dur).finished();
        t.positions = gp::RowMatrixXd::Zero(2, 2);
        t.velocities = gp::RowMatrixXd::Zero(2, 2);
        t.accelerations = gp::RowMatrixXd::Zero(2, 2);
        t.positions(0, 0) = p0;
        t.positions(1, 0) = p1;
        t.velocities(0, 0) = v0;
        t.velocities(1, 0) = v1;
        t.accelerations(0, 0) = a0;
        t.accelerations(1, 0) = a1;
        return t;
    };

    auto run_all_layers = [&](const gp::TrajectoryNative& t, int order,
                              const std::vector<uint8_t>* mask,
                              bool req_start_rest, bool req_goal_rest) {
        gp::SolverConfigNative cfg;
        cfg.spline_order = order;
        cfg.stop_at_endpoints = req_goal_rest;
        cfg.strict_ccd = false;

        gp::TrajectoryCertificationOptions opts;
        opts.allow_zero_duration_segments = false;
        opts.require_matching_spline_order = true;
        opts.require_stationary_start = req_start_rest;
        opts.require_stationary_goal = req_goal_rest;
        opts.fail_fast = false;
        const auto cert = gp::certify_trajectory_on_snapshot(
            *snap, t, cfg, mask, nullptr, nullptr, opts, nullptr);

        gp::OnlineTrajectoryExecutor ex(world, cfg);
        if (mask != nullptr) ex.set_active_mask(*mask);
        gp::PlanResultNative pr;
        pr.success = true;
        pr.world_version = snap->version;
        pr.trajectory = t;
        const auto step = ex.start_trajectory(pr);
        return std::make_pair(cert, step);
    };

    // 1. P1 quintic locked-joint continuous drift counterexamples (waypoints all <= 9e-7 or 9e-10!).
    //    (a) T = 1000 s, a0 = a1 = 9e-7 -> interior midpoint excursion = 0.028125 rad
    //    (b) T = 40000 s, a0 = a1 = 9e-10 -> interior midpoint excursion = 0.045 rad (2.58 deg!)
    //    (c) T = 40000 s, a0 = +9e-10, a1 = -9e-10 (midpoint is 0, interior peaks at u ~= 0.276/0.724)
    //    (d) T = 0.01 s, v0 = 9e-10, v1 = -9e-10, a0 = a1 = 0 -> interior acc spike ~1.8e-7 > 1e-9
    for (const auto& [label, traj] : std::vector<std::pair<std::string, gp::TrajectoryNative>>{
             {"o5_1000s_9e-7", make_two_knot(5, 1000.0, 0.0, 0.0, 0.0, 0.0, 9e-7, 9e-7)},
             {"o5_40000s_9e-10", make_two_knot(5, 40000.0, 0.0, 0.0, 0.0, 0.0, 9e-10, 9e-10)},
             {"o5_40000s_antisym", make_two_knot(5, 40000.0, 0.0, 0.0, 0.0, 0.0, 9e-10, -9e-10)},
             {"o5_short_acc_spike", make_two_knot(5, 0.01, 0.0, 0.0, 9e-10, -9e-10, 0.0, 0.0)},
         }) {
        const auto lchk = gp::check_locked_joints_continuous(traj, lock_j0, nullptr, &snap->kin.joint_names());
        EXPECT_FALSE(lchk.ok) << label;
        EXPECT_EQ(lchk.bad_joint, 0) << label;
        EXPECT_EQ(lchk.bad_segment, 0) << label;

        const auto [cert, step] = run_all_layers(traj, 5, &lock_j0, true, true);
        EXPECT_FALSE(cert.inactive_joints_locked) << label;
        EXPECT_FALSE(cert.ok) << label;
        EXPECT_NE(step.outcome, gp::HandoffOutcome::Committed) << label;
        EXPECT_EQ(step.discard_reason, gp::PlanDiscardReason::CandidateUncertified) << label;
    }

    // 2. P1 cubic (order=3) locked-joint continuous drift counterexamples:
    //    (a) T = 40000 s, v0 = 9e-10, v1 = -9e-10 -> interior midpoint excursion = 9e-6 rad > 1e-9
    //    (b) T = 0.01 s, p0 = 0, p1 = 5e-10, v0 = v1 = 0 -> interior vel peak = 7.5e-8 rad/s > 1e-9
    for (const auto& [label, traj] : std::vector<std::pair<std::string, gp::TrajectoryNative>>{
             {"o3_40000s_9e-10", make_two_knot(3, 40000.0, 0.0, 0.0, 9e-10, -9e-10)},
             {"o3_short_vel_spike", make_two_knot(3, 0.01, 0.0, 5e-10, 0.0, 0.0)},
         }) {
        const auto lchk = gp::check_locked_joints_continuous(traj, lock_j0, nullptr, &snap->kin.joint_names());
        EXPECT_FALSE(lchk.ok) << label;
        EXPECT_EQ(lchk.bad_joint, 0) << label;

        const auto [cert, step] = run_all_layers(traj, 3, &lock_j0, true, true);
        EXPECT_FALSE(cert.inactive_joints_locked) << label;
        EXPECT_FALSE(cert.ok) << label;
        EXPECT_NE(step.outcome, gp::HandoffOutcome::Committed) << label;
        EXPECT_EQ(step.discard_reason, gp::PlanDiscardReason::CandidateUncertified) << label;
    }

    // Sub-tolerance genuinely locked cubic and quintic trajectories MUST still pass cleanly.
    for (int order : {3, 5}) {
        const auto ok_traj = make_two_knot(order, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        const auto [cert, step] = run_all_layers(ok_traj, order, &lock_j0, true, true);
        EXPECT_TRUE(cert.ok) << "order=" << order << " reason=" << cert.reason;
        EXPECT_EQ(step.outcome, gp::HandoffOutcome::Committed) << "order=" << order << " reason=" << step.reason;
    }
    {
        // Quintic with truly sub-tolerance continuous excursion: a = 1e-14 on T = 1000 s -> peak = 3.125e-10 <= 1e-9.
        const auto tiny_o5 = make_two_knot(5, 1000.0, 0.0, 0.0, 0.0, 0.0, 1e-14, 1e-14);
        const auto lchk = gp::check_locked_joints_continuous(tiny_o5, lock_j0);
        EXPECT_TRUE(lchk.ok) << lchk.reason;
        EXPECT_LT(lchk.max_pos_err, 5e-10);
    }

    // 3. P2-1 unified tolerances parity between certify_trajectory_on_snapshot and OnlineTrajectoryExecutor:
    //    - Time origin: 5e-10 (> 1e-12, < old 1e-9) -> rejected by BOTH.
    //    - Goal velocity: 5e-5 (> 1e-6, < old 1e-4) -> rejected by BOTH (order 3 & 5).
    //    - Quintic goal acceleration: 5e-5 (> 1e-5, < old 1e-4) -> rejected by BOTH.
    //    - Start velocity 5e-5 & quintic start acceleration 5e-5 -> rejected by stationary_start.
    for (int order : {3, 5}) {
        auto t_shift = make_two_knot(order, 1.0, 0.0, 0.0, 0.0, 0.0);
        t_shift.times(0) = 5e-10;
        t_shift.times(1) = 1.0 + 5e-10;
        const auto [c_shift, s_shift] = run_all_layers(t_shift, order, nullptr, true, true);
        EXPECT_FALSE(c_shift.timing_valid);
        EXPECT_FALSE(c_shift.ok);
        EXPECT_EQ(s_shift.discard_reason, gp::PlanDiscardReason::CandidateUncertified);

        auto t_vgoal = make_two_knot(order, 1.0, 0.0, 0.0, 0.0, 5e-5);
        const auto [c_vg, s_vg] = run_all_layers(t_vgoal, order, nullptr, true, true);
        EXPECT_FALSE(c_vg.stationary_goal);
        EXPECT_FALSE(c_vg.ok);
        EXPECT_EQ(s_vg.discard_reason, gp::PlanDiscardReason::CandidateUncertified);

        auto t_vstart = make_two_knot(order, 1.0, 0.0, 0.0, 5e-5, 0.0);
        const auto [c_vs, _] = run_all_layers(t_vstart, order, nullptr, true, true);
        EXPECT_FALSE(c_vs.stationary_start);
        EXPECT_FALSE(c_vs.ok);
    }
    {
        auto t_agoal = make_two_knot(5, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5e-5);
        const auto [c_ag, s_ag] = run_all_layers(t_agoal, 5, nullptr, true, true);
        EXPECT_FALSE(c_ag.stationary_goal);
        EXPECT_FALSE(c_ag.ok);
        EXPECT_EQ(s_ag.discard_reason, gp::PlanDiscardReason::CandidateUncertified);

        auto t_astart = make_two_knot(5, 1.0, 0.0, 0.0, 0.0, 0.0, 5e-5, 0.0);
        const auto [c_as, _] = run_all_layers(t_astart, 5, nullptr, true, true);
        EXPECT_FALSE(c_as.stationary_start);
        EXPECT_FALSE(c_as.ok);
    }
}
