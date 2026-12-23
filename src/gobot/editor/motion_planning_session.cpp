/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/editor/motion_planning_session.hpp"

#if defined(GOBOT_HAS_PLANNING)
#include "planning_qp.hpp"
#endif

#include "gobot/log.hpp"
#include "gobot/scene/node.hpp"
#include "gobot/scene/robot_3d.hpp"

#include <algorithm>
#include <cmath>
#include <unordered_set>
#include <utility>

namespace gobot {

namespace {

void ColorsForPlanPreview(bool is_stale, Color* albedo, Color* emissive) {
    if (is_stale) {
        *albedo = Color(0.98f, 0.56f, 0.10f, 0.48f);
        *emissive = Color(0.28f, 0.12f, 0.02f, 1.0f);
    } else {
        *albedo = Color(0.16f, 0.78f, 0.96f, 0.44f);
        *emissive = Color(0.04f, 0.20f, 0.28f, 1.0f);
    }
}

bool DoubleDiffers(double a, double b) noexcept {
    return std::abs(a - b) > 1e-12;
}

#if defined(GOBOT_HAS_PLANNING)
planning::SolverConfigNative BuildSolverConfigNative(const MotionPlanningConfig& cfg,
                                                     int spline_order_override = 0) {
    planning::SolverConfigNative native_cfg;
    native_cfg.waypoints = cfg.waypoints;
    native_cfg.margin = cfg.margin;
    native_cfg.has_world_margin = true;
    native_cfg.world_margin = cfg.world_margin;
    native_cfg.velocity_scale = cfg.velocity_scale;
    native_cfg.acceleration_scale = cfg.acceleration_scale;
    native_cfg.jerk_scale = cfg.jerk_scale;
    native_cfg.spline_order = (spline_order_override == 3 || spline_order_override == 5)
            ? spline_order_override
            : cfg.spline_order;
    native_cfg.retimer = (cfg.retimer == MotionPlanningRetimer::Toppra)
            ? planning::RetimerType::Toppra
            : planning::RetimerType::Builtin;
    native_cfg.stop_at_endpoints = cfg.stop_at_endpoints;
    native_cfg.strict_ccd = cfg.strict_ccd;
    native_cfg.use_global_seeding = cfg.use_global_seeding;
    native_cfg.num_seeds = cfg.num_seeds;
    native_cfg.retime = true;
    return native_cfg;
}

std::vector<Vector3> BuildEndEffectorPathPoints(const planning::TrajectoryNative& traj,
                                                const planning::WorldSnapshot& snap,
                                                int ee_link_id,
                                                const std::atomic<bool>* cancel_flag,
                                                bool* out_cancelled) {
    if (out_cancelled != nullptr) {
        *out_cancelled = false;
    }
    std::vector<Vector3> pts;
    const int T = traj.num_waypoints();
    const int J = traj.num_joints();
    const int ee_id = (ee_link_id >= 0 && ee_link_id < snap.kin.num_bodies())
            ? ee_link_id
            : (snap.kin.num_bodies() - 1);
    const int ee_substeps = 8;
    if (T < 2 || J != snap.kin.num_joints() || ee_id < 0) {
        return pts;
    }
    std::vector<double> samples;
    traj.sample_segments(ee_substeps, samples);
    const int64_t S = static_cast<int64_t>((T - 1) * ee_substeps + 1);
    std::vector<planning::Vec3> bpos(static_cast<std::size_t>(snap.kin.num_bodies()));
    std::vector<planning::Mat3> brot(static_cast<std::size_t>(snap.kin.num_bodies()));
    pts.reserve(static_cast<std::size_t>(S));
    for (int64_t s = 0; s < S; ++s) {
        if (cancel_flag != nullptr && cancel_flag->load(std::memory_order_relaxed)) {
            if (out_cancelled != nullptr) {
                *out_cancelled = true;
            }
            pts.clear();
            return pts;
        }
        snap.kin.fk_single(samples.data() + s * J, bpos.data(), brot.data());
        pts.push_back(bpos[static_cast<std::size_t>(ee_id)].template cast<RealType>());
    }
    return pts;
}

std::vector<std::string> ResolveCanonicalJointNames(const PlanningSceneBridge& bridge,
                                                    const planning::WorldSnapshot& snap) {
    const int J = snap.kin.num_joints();
    if (static_cast<int>(snap.kin.joint_names().size()) == J) {
        return snap.kin.joint_names();
    }
    const auto& short_names = bridge.GetJointNames();
    const std::string& robot_name = bridge.GetRobotName();
    std::vector<std::string> names;
    names.reserve(short_names.size());
    for (const std::string& jn : short_names) {
        names.push_back(robot_name.empty() ? jn : (robot_name + "::" + jn));
    }
    return names;
}
#endif

} // namespace

MotionPlanningSession::MotionPlanningSession()
    : shared_bridge_(nullptr) {
    StartWorker();
}

MotionPlanningSession::MotionPlanningSession(PlanningSceneBridge* shared_bridge)
    : shared_bridge_(shared_bridge) {
    StartWorker();
}

MotionPlanningSession::~MotionPlanningSession() {
    StopWorker();
}

bool MotionPlanningSession::IsAvailable() noexcept {
    return PlanningSceneBridge::IsPlanningAvailable();
}

bool MotionPlanningSession::IsToppraAvailable() noexcept {
#if defined(GOBOT_HAS_PLANNING)
    return planning::gobot_planning_has_toppra();
#else
    return false;
#endif
}

#if defined(GOBOT_HAS_PLANNING)
TrajectoryProfileCache MotionPlanningSession::BuildProfileCacheForTrajectory(
        const planning::TrajectoryNative& trajectory,
        const planning::WorldSnapshot& snapshot,
        const MotionPlanningConfig& config,
        const std::vector<std::string>& joint_names) {
    TrajectoryProfileCache cache;
    const int T = trajectory.num_waypoints();
    const int J = trajectory.num_joints();
    if (T < 2 || J <= 0 || trajectory.times.size() != T) {
        return cache;
    }

    cache.valid = true;
    cache.spline_order = trajectory.spline_order;
    cache.duration_s = std::max(0.0, static_cast<double>(trajectory.times(T - 1) - trajectory.times(0)));
    cache.self_margin = config.margin;
    cache.world_margin = config.world_margin;
    cache.waypoint_times.resize(static_cast<std::size_t>(T));
    for (int k = 0; k < T; ++k) {
        cache.waypoint_times[static_cast<std::size_t>(k)] = static_cast<double>(trajectory.times(k));
    }

    // Always preserve all T original knots. Subdivide segments only while total samples <= kTargetMaxSamples.
    constexpr int kTargetMaxSamples = 512;
    int substeps = 1;
    if (T < kTargetMaxSamples) {
        substeps = std::clamp((kTargetMaxSamples - 1) / (T - 1), 1, 8);
    }
    const std::size_t S = static_cast<std::size_t>((T - 1) * substeps + 1);
    cache.sample_times.resize(S);
    std::size_t idx = 0;
    for (int seg = 0; seg < T - 1; ++seg) {
        const double t0 = static_cast<double>(trajectory.times(seg));
        const double t1 = static_cast<double>(trajectory.times(seg + 1));
        for (int s = 0; s < substeps; ++s) {
            const double u = static_cast<double>(s) / static_cast<double>(substeps);
            cache.sample_times[idx++] = t0 + u * (t1 - t0);
        }
    }
    cache.sample_times[idx++] = static_cast<double>(trajectory.times(T - 1));

    const std::size_t total_elems = S * static_cast<std::size_t>(J);
    std::vector<double> flat_pos(total_elems, 0.0);
    std::vector<double> flat_vel(total_elems, 0.0);
    std::vector<double> flat_acc(total_elems, 0.0);
    std::vector<double> flat_jerk(total_elems, 0.0);
    trajectory.sample_batch(cache.sample_times.data(),
                            static_cast<std::int64_t>(S),
                            flat_pos.data(),
                            flat_vel.data(),
                            flat_acc.data(),
                            flat_jerk.data());

    const bool has_kin_limits = (snapshot.kin.num_joints() == J);
    cache.joints.resize(static_cast<std::size_t>(J));
    for (int j = 0; j < J; ++j) {
        TrajectoryJointProfile& jp = cache.joints[static_cast<std::size_t>(j)];
        if (static_cast<std::size_t>(j) < joint_names.size()) {
            jp.joint_name = joint_names[static_cast<std::size_t>(j)];
        } else {
            jp.joint_name = "joint_" + std::to_string(j);
        }
        if (has_kin_limits) {
            jp.lower_limit = static_cast<double>(snapshot.kin.lower()(j));
            jp.upper_limit = static_cast<double>(snapshot.kin.upper()(j));
            const double vlim = static_cast<double>(snapshot.kin.velocity_limit()(j));
            const double alim = static_cast<double>(snapshot.kin.acceleration_limit()(j));
            const double jlim = static_cast<double>(snapshot.kin.jerk_limit()(j));
            jp.velocity_limit = std::isfinite(vlim) ? vlim * config.velocity_scale : vlim;
            jp.acceleration_limit = std::isfinite(alim) ? alim * config.acceleration_scale : alim;
            jp.jerk_limit = std::isfinite(jlim) ? jlim * config.jerk_scale : jlim;
        }
        jp.positions.resize(S);
        jp.velocities.resize(S);
        jp.accelerations.resize(S);
        jp.jerks.resize(S);
        double min_p = std::numeric_limits<double>::infinity();
        double max_p = -std::numeric_limits<double>::infinity();
        double peak_v = 0.0;
        double peak_a = 0.0;
        double peak_j = 0.0;
        for (std::size_t s = 0; s < S; ++s) {
            const std::size_t off = s * static_cast<std::size_t>(J) + static_cast<std::size_t>(j);
            const double p = flat_pos[off];
            const double v = flat_vel[off];
            const double a = flat_acc[off];
            const double jk = flat_jerk[off];
            jp.positions[s] = p;
            jp.velocities[s] = v;
            jp.accelerations[s] = a;
            jp.jerks[s] = jk;
            min_p = std::min(min_p, p);
            max_p = std::max(max_p, p);
            peak_v = std::max(peak_v, std::abs(v));
            peak_a = std::max(peak_a, std::abs(a));
            peak_j = std::max(peak_j, std::abs(jk));
        }
        jp.sampled_min_position = std::isfinite(min_p) ? min_p : 0.0;
        jp.sampled_max_position = std::isfinite(max_p) ? max_p : 0.0;
        jp.sampled_peak_velocity = peak_v;
        jp.sampled_peak_acceleration = peak_a;
        jp.sampled_peak_jerk = peak_j;
    }
    return cache;
}
#endif

#if defined(GOBOT_HAS_PLANNING)
planning::PlanningAbiInfo MotionPlanningSession::GetEditorRuntimePlanningAbiInfo() noexcept {
    return planning::current_tu_planning_abi_info();
}

std::pair<std::size_t, std::size_t> MotionPlanningSession::GetEditorRuntimeVoxelEsdfLayout() noexcept {
    return {sizeof(planning::VoxelESDF), alignof(planning::VoxelESDF)};
}

std::pair<std::size_t, std::size_t> MotionPlanningSession::GetEditorRuntimeWorldSnapshotLayout() noexcept {
    return {sizeof(planning::WorldSnapshot), alignof(planning::WorldSnapshot)};
}

std::pair<std::size_t, std::size_t> MotionPlanningSession::GetEditorRuntimeTrajectoryNativeLayout() noexcept {
    return {sizeof(planning::TrajectoryNative), alignof(planning::TrajectoryNative)};
}

std::pair<std::size_t, std::size_t> MotionPlanningSession::GetEditorRuntimeL1BoxQpResultLayout() noexcept {
    return {sizeof(planning::L1BoxQPResult), alignof(planning::L1BoxQPResult)};
}

std::pair<std::size_t, std::size_t> MotionPlanningSession::GetEditorRuntimeSqpJobSpecLayout() noexcept {
    return {sizeof(planning::SQPJobSpecNative), alignof(planning::SQPJobSpecNative)};
}

std::pair<std::size_t, std::size_t> MotionPlanningSession::GetEditorRuntimeManifoldSplineCheckResultLayout() noexcept {
    return {sizeof(planning::ManifoldSplineCheckResult), alignof(planning::ManifoldSplineCheckResult)};
}

std::pair<std::size_t, std::size_t> MotionPlanningSession::GetEditorRuntimePlanResultLayout() noexcept {
    return {sizeof(planning::PlanResultNative), alignof(planning::PlanResultNative)};
}

std::uintptr_t MotionPlanningSession::GetEditorRuntimeThreadPoolAddress() noexcept {
    return reinterpret_cast<std::uintptr_t>(&planning::ThreadPool::instance());
}
#endif

void MotionPlanningSession::StartWorker() {
#if defined(GOBOT_HAS_PLANNING)
    if (worker_.joinable()) {
        return;
    }
    worker_stop_ = false;
    worker_ = std::thread(&MotionPlanningSession::WorkerLoop, this);
#endif
}

void MotionPlanningSession::StopWorker() {
#if defined(GOBOT_HAS_PLANNING)
    if (active_cancel_flag_) {
        active_cancel_flag_->store(true, std::memory_order_relaxed);
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        worker_stop_ = true;
        if (has_pending_ && pending_.cancel_flag) {
            pending_.cancel_flag->store(true, std::memory_order_relaxed);
        }
        has_pending_ = false;
    }
    cv_.notify_all();
    if (worker_.joinable()) {
        worker_.join();
    }
#endif
}

bool MotionPlanningSession::SolverConfigChanged(const MotionPlanningConfig& a,
                                                const MotionPlanningConfig& b) noexcept {
    return a.end_effector_link != b.end_effector_link ||
           a.use_all_joints != b.use_all_joints ||
           a.selected_joint_names != b.selected_joint_names ||
           DoubleDiffers(a.margin, b.margin) ||
           DoubleDiffers(a.world_margin, b.world_margin) ||
           DoubleDiffers(a.velocity_scale, b.velocity_scale) ||
           DoubleDiffers(a.acceleration_scale, b.acceleration_scale) ||
           DoubleDiffers(a.jerk_scale, b.jerk_scale) ||
           DoubleDiffers(a.default_acceleration_limit, b.default_acceleration_limit) ||
           a.use_default_jerk_limit != b.use_default_jerk_limit ||
           (a.use_default_jerk_limit && DoubleDiffers(a.default_jerk_limit, b.default_jerk_limit)) ||
           a.spline_order != b.spline_order ||
           a.retimer != b.retimer ||
           a.stop_at_endpoints != b.stop_at_endpoints ||
           a.strict_ccd != b.strict_ccd ||
           a.use_global_seeding != b.use_global_seeding ||
           a.waypoints != b.waypoints ||
           a.num_seeds != b.num_seeds ||
           DoubleDiffers(a.timeout_s, b.timeout_s);
}

void MotionPlanningSession::MarkConfigMutated() {
    ++request_revision_;
    MarkTrajectoryStale();
}

void MotionPlanningSession::MarkTrajectoryStale() {
    if (has_trajectory_) {
        if (status_ == MotionPlanningStatus::Ready) {
            status_ = MotionPlanningStatus::Stale;
            last_status_message_ = "Scene or parameters changed; Re-Plan required.";
        }
        debug_overlay_.is_stale = true;
        execution_eligibility_.snapshot_matches = false;
        execution_eligibility_.executable_in_mujoco = false;
        if (execution_eligibility_.reason.empty()) {
            execution_eligibility_.reason = "Scene or parameters changed; Re-Plan required.";
        }
        if (timeline_.visible) {
            RebuildPreviewOverlayAtCurrentTime();
        }
    }
}

void MotionPlanningSession::ClearTrajectoryAndPreview() {
    has_trajectory_ = false;
    timeline_.visible = false;
    timeline_.playing = false;
    timeline_.current_time_s = 0.0;
    timeline_.ping_pong_direction = 1;
    trajectory_duration_s_ = 0.0;
    trajectory_waypoints_ = 0;
    preview_overlay_meshes_.clear();
    debug_overlay_ = TrajectoryDebugOverlayData{};
    ResetCurrentTimeClearanceCache();
    profile_cache_ = TrajectoryProfileCache{};
    execution_eligibility_ = TrajectoryExecutionEligibility{};
    last_retimer_name_.clear();
    last_retimer_solve_path_.clear();
    last_retimer_used_fallback_ = false;
    last_retimer_fallback_reason_.clear();
    planned_snapshot_id_ = PlanningSnapshotIdentity{};
    planned_request_revision_ = 0;
    strict_ccd_status_ = StrictCCDStatus::Disabled;
#if defined(GOBOT_HAS_PLANNING)
    trajectory_ = planning::TrajectoryNative{};
    planned_snapshot_.reset();
#endif
}

void MotionPlanningSession::InvalidateActiveRequest() {
    if (active_cancel_flag_) {
        active_cancel_flag_->store(true, std::memory_order_relaxed);
        active_cancel_flag_.reset();
    }
    if (active_request_seq_ > 0) {
        disqualified_before_seq_ = std::max(disqualified_before_seq_, active_request_seq_ + 1);
        active_request_seq_ = 0;
    } else {
        disqualified_before_seq_ = std::max(disqualified_before_seq_, next_request_seq_ + 1);
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (has_pending_ && pending_.cancel_flag) {
        pending_.cancel_flag->store(true, std::memory_order_relaxed);
    }
    has_pending_ = false;
}

void MotionPlanningSession::SetPinnedRobotId(ObjectID robot_id) {
    if (pinned_robot_id_ == robot_id) {
        return;
    }
    pinned_robot_id_ = robot_id;
}

void MotionPlanningSession::SetConfig(const MotionPlanningConfig& config) {
    const bool solver_changed = SolverConfigChanged(config_, config);
    const bool witness_toggled = (config_.show_collision_witnesses != config.show_collision_witnesses);
    config_ = config;
    if (config_.spline_order != 3 && config_.spline_order != 5) {
        config_.spline_order = 3;
    }
    config_.waypoints = std::max(4, config_.waypoints);
    config_.num_seeds = std::max(1, config_.num_seeds);
    config_.velocity_scale = std::clamp(config_.velocity_scale, 0.05, 1.0);
    config_.acceleration_scale = std::clamp(config_.acceleration_scale, 0.05, 1.0);
    config_.jerk_scale = std::clamp(config_.jerk_scale, 0.05, 1.0);
    config_.default_acceleration_limit = std::clamp(config_.default_acceleration_limit, 0.1, 1000.0);
    config_.default_jerk_limit = std::clamp(config_.default_jerk_limit, 0.5, 10000.0);
    config_.margin = std::max(0.0, config_.margin);
    config_.world_margin = std::max(0.0, config_.world_margin);
    config_.timeout_s = std::max(0.1, config_.timeout_s);
    GetBridge().SetDefaultDynamicLimits(config_.default_acceleration_limit,
                                        config_.use_default_jerk_limit,
                                        config_.default_jerk_limit);
    if (solver_changed) {
        MarkConfigMutated();
    } else if (witness_toggled && timeline_.visible && has_trajectory_) {
        UpdateCurrentTimeClearance(/*force=*/config_.show_collision_witnesses);
    }
}

int MotionPlanningSession::ResolveEndEffectorLinkId() const {
    const PlanningSceneBridge& bridge = GetBridge();
    if (!config_.end_effector_link.empty()) {
        if (const int id = bridge.FindLinkId(config_.end_effector_link); id >= 0) {
            return id;
        }
    }
    return bridge.GetDefaultEndEffectorLinkId();
}

bool MotionPlanningSession::ValidateConfiguredReferences(const PlanningSceneBridge& bridge,
                                                         std::string* out_reason) const {
    if (!config_.end_effector_link.empty() && bridge.FindLinkId(config_.end_effector_link) < 0) {
        if (out_reason != nullptr) {
            *out_reason = "Configured end-effector link '" + config_.end_effector_link +
                          "' was not found on the current robot.";
        }
        return false;
    }

    if (!config_.use_all_joints) {
        const auto& available_joints = bridge.GetJointNames();
        for (const std::string& requested_joint : config_.selected_joint_names) {
            if (std::find(available_joints.begin(), available_joints.end(), requested_joint) ==
                available_joints.end()) {
                if (out_reason != nullptr) {
                    *out_reason = "Selected joint '" + requested_joint +
                                  "' was not found on the current robot.";
                }
                return false;
            }
        }
        const auto mask = BuildActiveMask(bridge);
        if (std::none_of(mask.begin(), mask.end(), [](auto active) { return active != 0; })) {
            if (out_reason != nullptr) {
                *out_reason = "Select at least one active joint on the current robot.";
            }
            return false;
        }
    }

    return true;
}

std::vector<std::uint8_t> MotionPlanningSession::BuildActiveMask(const PlanningSceneBridge& bridge) const {
    const auto& joint_names = bridge.GetJointNames();
    const std::size_t J = joint_names.size();
    if (config_.use_all_joints) {
        return std::vector<std::uint8_t>(J, 1);
    }
    std::unordered_set<std::string> selected(config_.selected_joint_names.begin(),
                                             config_.selected_joint_names.end());
    std::vector<std::uint8_t> mask(J, 0);
    for (std::size_t j = 0; j < J; ++j) {
        if (selected.contains(joint_names[j])) {
            mask[j] = 1;
        }
    }
    return mask;
}

bool MotionPlanningSession::CaptureStartFromCurrentRobot() {
    const PlanningSceneBridge& bridge = GetBridge();
    if (!bridge.IsReady()) {
        return false;
    }
    const Eigen::VectorXd& cur = bridge.GetCurrentJointPositions();
    if (cur.size() == 0) {
        return false;
    }
    start_q_ = cur;
    has_start_q_ = true;
    MarkConfigMutated();
    return true;
}

bool MotionPlanningSession::CaptureGoalFromCurrentRobot() {
    const PlanningSceneBridge& bridge = GetBridge();
    if (!bridge.IsReady()) {
        return false;
    }
    const Eigen::VectorXd& cur = bridge.GetCurrentJointPositions();
    if (cur.size() == 0) {
        return false;
    }
    goal_q_ = cur;
    has_goal_q_ = true;
    MarkConfigMutated();
    return true;
}

bool MotionPlanningSession::CaptureGoalFromIKGhost(const InteractiveIKGhostSession& ghost,
                                                   std::string* out_reason) {
    const PlanningSceneBridge& bridge = GetBridge();
    if (!bridge.IsReady()) {
        if (out_reason != nullptr) *out_reason = "Planning scene is not synchronized.";
        return false;
    }
    if (!ValidateConfiguredReferences(bridge, out_reason)) {
        return false;
    }
    const PlanningSnapshotIdentity cur_id = bridge.GetCurrentSnapshotIdentity();
    std::string expected_ee = config_.end_effector_link;
    if (expected_ee.empty()) {
        const int ee_id = bridge.GetDefaultEndEffectorLinkId();
        if (ee_id >= 0 && static_cast<std::size_t>(ee_id) < bridge.GetLinkNames().size()) {
            expected_ee = bridge.GetLinkNames()[static_cast<std::size_t>(ee_id)];
        }
    }
    Eigen::VectorXd q;
    if (!ghost.TryGetExactSolvedGoal(cur_id, expected_ee, &q, out_reason)) {
        return false;
    }
    goal_q_ = std::move(q);
    has_goal_q_ = true;
    MarkConfigMutated();
    return true;
}

bool MotionPlanningSession::PushGoalToIKGhost(InteractiveIKGhostSession* ghost,
                                              std::string* out_reason) const {
    if (ghost == nullptr) {
        if (out_reason != nullptr) *out_reason = "IK Ghost session is unavailable.";
        return false;
    }
    if (!has_goal_q_) {
        if (out_reason != nullptr) *out_reason = "Goal joint state is not set for the current robot.";
        return false;
    }
    const PlanningSceneBridge& bridge = GetBridge();
    if (!bridge.IsReady()) {
        if (out_reason != nullptr) {
            *out_reason = bridge.HasSyncError() ? bridge.GetLastSyncError()
                                                : "Planning scene is not synchronized.";
        }
        return false;
    }
    if (!ValidateConfiguredReferences(bridge, out_reason)) {
        return false;
    }
    const int ee_id = ResolveEndEffectorLinkId();
    if (ee_id < 0 || static_cast<std::size_t>(ee_id) >= bridge.GetLinkNames().size()) {
        if (out_reason != nullptr) *out_reason = "No end-effector link is available on the current robot.";
        return false;
    }
    const std::string& ee_name = bridge.GetLinkNames().at(static_cast<std::size_t>(ee_id));
    Affine3 ee_pose = Affine3::Identity();
    if (!bridge.ComputeLinkWorldTransform(goal_q_, ee_id, &ee_pose)) {
        if (out_reason != nullptr) {
            *out_reason = "Failed to compute end-effector pose for link '" + ee_name + "'.";
        }
        return false;
    }
    if (!ghost->IsEnabled()) {
        ghost->SetEnabled(true);
    }
    if (!ghost->GetBridge().GetCurrentSnapshotIdentity().MatchesSnapshot(bridge.GetCurrentSnapshotIdentity())) {
        if (out_reason != nullptr) {
            *out_reason = "IK Ghost is not synchronized with the current planning snapshot.";
        }
        return false;
    }
    if (!ghost->SetEndEffectorLink(ee_name) || !ghost->HasActiveTarget()) {
        if (out_reason != nullptr) {
            *out_reason = "IK Ghost could not bind end-effector link '" + ee_name + "'.";
        }
        return false;
    }
    ghost->SetTargetPose(ee_pose);
    return true;
}

void MotionPlanningSession::SetStartJointPositions(const Eigen::VectorXd& q) {
    start_q_ = q;
    has_start_q_ = (q.size() > 0);
    MarkConfigMutated();
}

void MotionPlanningSession::SetGoalJointPositions(const Eigen::VectorXd& q) {
    goal_q_ = q;
    has_goal_q_ = (q.size() > 0);
    MarkConfigMutated();
}

bool MotionPlanningSession::StartPlan() {
#if !defined(GOBOT_HAS_PLANNING)
    status_ = MotionPlanningStatus::Unavailable;
    last_status_message_ = "Motion planning requires GOB_BUILD_COAL=ON.";
    return false;
#else
    if (suspended_for_play_mode_) {
        last_status_message_ = "Planning is suspended during Play Mode.";
        return false;
    }
    if (config_.retimer == MotionPlanningRetimer::Toppra && !IsToppraAvailable()) {
        status_ = MotionPlanningStatus::Failed;
        last_status_message_ = "TOPP-RA retimer is unavailable (built with GOB_BUILD_TOPPRA=OFF).";
        return false;
    }
    if (config_.retimer == MotionPlanningRetimer::Toppra && !config_.stop_at_endpoints) {
        status_ = MotionPlanningStatus::Failed;
        last_status_message_ = "TOPP-RA retimer requires Stop at Endpoints.";
        return false;
    }

    GetBridge().SetDefaultDynamicLimits(config_.default_acceleration_limit,
                                        config_.use_default_jerk_limit,
                                        config_.default_jerk_limit);
    const PlanningSceneBridge& bridge = GetBridge();
    if (!bridge.IsReady()) {
        status_ = bridge.HasSyncError() ? MotionPlanningStatus::SyncError : MotionPlanningStatus::Unavailable;
        last_status_message_ = bridge.HasSyncError() ? bridge.GetLastSyncError() : "No active robot synchronized.";
        return false;
    }

    const auto snap = bridge.CaptureSnapshot();
    const PlanningSnapshotIdentity snap_id = bridge.GetCurrentSnapshotIdentity();
    if (!snap || !snap_id.IsValid()) {
        status_ = MotionPlanningStatus::SyncError;
        last_status_message_ = "Failed to capture planning snapshot.";
        return false;
    }

    InvalidateActiveRequest();
    strict_ccd_status_ = config_.strict_ccd ? StrictCCDStatus::NotRun : StrictCCDStatus::Disabled;
    const int J = snap->kin.num_joints();
    if (!has_start_q_ || start_q_.size() != J) {
        start_q_ = bridge.GetCurrentJointPositions();
        has_start_q_ = (start_q_.size() == J);
    }
    if (!has_goal_q_ || goal_q_.size() != J) {
        status_ = MotionPlanningStatus::Failed;
        last_status_message_ = "Goal joint state is not set for the current robot.";
        return false;
    }

    std::string ref_error;
    if (!ValidateConfiguredReferences(bridge, &ref_error)) {
        status_ = MotionPlanningStatus::Failed;
        last_status_message_ = std::move(ref_error);
        return false;
    }

    PendingPlanRequest req;
    req.active_mask = BuildActiveMask(bridge);
    if (std::none_of(req.active_mask.begin(), req.active_mask.end(), [](auto active) { return active != 0; })) {
        status_ = MotionPlanningStatus::Failed;
        last_status_message_ = "Select at least one active joint on the current robot.";
        return false;
    }
    req.submitted_at = std::chrono::steady_clock::now();
    req.request_seq = ++next_request_seq_;
    req.request_revision = request_revision_;
    req.snapshot_id = snap_id;
    req.cancel_flag = std::make_shared<std::atomic<bool>>(false);
    req.ee_link_id = ResolveEndEffectorLinkId();
    req.start_q = start_q_;
    req.goal_q = goal_q_;
    req.joint_names = bridge.GetJointNames();
    req.config = config_;
    req.snapshot = snap;

    active_request_seq_ = req.request_seq;
    active_cancel_flag_ = req.cancel_flag;
    status_ = MotionPlanningStatus::Planning;
    last_status_message_ = "Planning...";

    {
        std::lock_guard<std::mutex> lock(mutex_);
        pending_ = std::move(req);
        has_pending_ = true;
    }
    cv_.notify_one();
    return true;
#endif
}

bool MotionPlanningSession::RePlan() {
    // In edit mode, Re-Plan directly re-plans from saved Start, Goal, and the latest WorldSnapshot.
    return StartPlan();
}

void MotionPlanningSession::Stop() {
    const bool was_planning = (active_request_seq_ != 0) || (status_ == MotionPlanningStatus::Planning);
    InvalidateActiveRequest();
    if (was_planning) {
        status_ = MotionPlanningStatus::Cancelled;
        last_status_message_ = "Planning stopped by user.";
    }
}

bool MotionPlanningSession::IsTrajectoryExecutable() const noexcept {
    return has_trajectory_ &&
           !suspended_for_play_mode_ &&
           status_ == MotionPlanningStatus::Ready &&
           execution_eligibility_.executable_in_mujoco &&
           planned_snapshot_id_.MatchesSnapshot(bound_snapshot_id_) &&
           planned_request_revision_ == request_revision_;
}

TrajectoryExecutionEligibility MotionPlanningSession::RevalidateExecutionEligibility(
        const Eigen::VectorXd* expected_locked_q) {
#if !defined(GOBOT_HAS_PLANNING)
    (void)expected_locked_q;
    TrajectoryExecutionEligibility out;
    out.reason = "Motion planning requires GOB_BUILD_COAL=ON.";
    execution_eligibility_ = out;
    return out;
#else
    TrajectoryExecutionEligibility out;
    if (!has_trajectory_ || trajectory_.num_waypoints() < 2) {
        out.reason = "No planned or imported trajectory available.";
        execution_eligibility_ = out;
        return out;
    }
    const PlanningSceneBridge& bridge = GetBridge();
    if (!bridge.IsReady()) {
        out.reason = bridge.HasSyncError() ? bridge.GetLastSyncError() : "Planning scene is not synchronized.";
        execution_eligibility_ = out;
        return out;
    }
    const auto live_snap = bridge.CaptureSnapshot();
    const PlanningSnapshotIdentity cur_id = bridge.GetCurrentSnapshotIdentity();
    if (!live_snap || !cur_id.IsValid()) {
        out.reason = "Current planning snapshot unavailable.";
        execution_eligibility_ = out;
        return out;
    }
    if (planned_snapshot_id_.IsValid() && !cur_id.SameTopology(planned_snapshot_id_)) {
        out.reason = "Current scene robot topology does not match trajectory.";
        execution_eligibility_ = out;
        return out;
    }
    const bool snapshot_matches = planned_snapshot_id_.MatchesSnapshot(cur_id) &&
                                  planned_request_revision_ == request_revision_;
    const planning::SolverConfigNative scfg = BuildSolverConfigNative(config_, trajectory_.spline_order);
    const std::vector<std::uint8_t> active_mask = BuildActiveMask(bridge);
    out = EvaluateTrajectoryExecutionEligibility(
            *live_snap, trajectory_, scfg, active_mask, snapshot_matches,
            /*joint_mapping_ok=*/true, expected_locked_q);
    execution_eligibility_ = out;
    return out;
#endif
}

bool MotionPlanningSession::ExportTrajectoryToJsonFile(const std::string& path,
                                                       std::string* out_error) const {
#if !defined(GOBOT_HAS_PLANNING)
    (void)path;
    if (out_error != nullptr) {
        *out_error = "Motion planning requires GOB_BUILD_COAL=ON.";
    }
    return false;
#else
    if (!has_trajectory_ || !planned_snapshot_ || trajectory_.num_waypoints() < 2) {
        if (out_error != nullptr) {
            *out_error = "No trajectory available to export.";
        }
        return false;
    }
    const PlanningSceneBridge& bridge = GetBridge();
    const std::vector<std::string> canon_names = ResolveCanonicalJointNames(bridge, *planned_snapshot_);
    if (static_cast<int>(canon_names.size()) != trajectory_.num_joints()) {
        if (out_error != nullptr) {
            *out_error = "Robot joint names do not match trajectory dimension.";
        }
        return false;
    }

    TrajectoryJsonMetadata meta;
    meta.retimer = last_retimer_name_;
    meta.retimer_solve_path = last_retimer_solve_path_;
    meta.seed_strategy = last_seed_strategy_;
    meta.strict_ccd = config_.strict_ccd;
    meta.has_margin = true;
    meta.margin = config_.margin;
    meta.has_world_margin = true;
    meta.world_margin = config_.world_margin;
    meta.has_velocity_scale = true;
    meta.velocity_scale = config_.velocity_scale;
    meta.has_acceleration_scale = true;
    meta.acceleration_scale = config_.acceleration_scale;
    meta.has_jerk_scale = true;
    meta.jerk_scale = config_.jerk_scale;
    meta.has_stop_at_endpoints = true;
    meta.stop_at_endpoints = config_.stop_at_endpoints;
    const std::vector<std::uint8_t> active_mask = BuildActiveMask(bridge);
    if (active_mask.size() == canon_names.size()) {
        for (std::size_t j = 0; j < canon_names.size(); ++j) {
            if (active_mask[j] != 0) {
                meta.active_joints.push_back(canon_names[j]);
            }
        }
    }

    return WriteTrajectoryJsonFile(path, trajectory_, bridge.GetRobotName(), canon_names, meta, out_error);
#endif
}

bool MotionPlanningSession::ImportTrajectoryFromJsonFile(const std::string& path,
                                                         std::string* out_error) {
#if !defined(GOBOT_HAS_PLANNING)
    (void)path;
    if (out_error != nullptr) {
        *out_error = "Motion planning requires GOB_BUILD_COAL=ON.";
    }
    return false;
#else
    if (suspended_for_play_mode_) {
        if (out_error != nullptr) {
            *out_error = "Cannot import trajectory while Play Mode is active.";
        }
        return false;
    }
    PlanningSceneBridge& bridge = GetBridge();
    bridge.SetDefaultDynamicLimits(config_.default_acceleration_limit,
                                   config_.use_default_jerk_limit,
                                   config_.default_jerk_limit);
    if (!bridge.IsReady()) {
        if (out_error != nullptr) {
            *out_error = bridge.HasSyncError() ? bridge.GetLastSyncError()
                                               : "No active robot synchronized for trajectory import.";
        }
        return false;
    }
    const auto live_snap = bridge.CaptureSnapshot();
    const PlanningSnapshotIdentity cur_id = bridge.GetCurrentSnapshotIdentity();
    if (!live_snap || !cur_id.IsValid()) {
        if (out_error != nullptr) {
            *out_error = "Current planning snapshot unavailable.";
        }
        return false;
    }

    ImportedTrajectoryDocument doc;
    if (!ReadTrajectoryJsonFile(path, &doc, out_error)) {
        return false;
    }

    const std::vector<std::string> canon_names = ResolveCanonicalJointNames(bridge, *live_snap);
    planning::TrajectoryNative reordered;
    if (!RemapTrajectoryJointsToRobot(doc, bridge.GetRobotName(), bridge.GetJointNames(),
                                      canon_names, &reordered, out_error)) {
        return false;
    }

    const planning::SolverConfigNative scfg = BuildSolverConfigNative(config_, reordered.spline_order);
    const std::vector<std::uint8_t> active_mask = BuildActiveMask(bridge);
    const TrajectoryExecutionEligibility elig = EvaluateTrajectoryExecutionEligibility(
            *live_snap, reordered, scfg, active_mask,
            /*snapshot_matches=*/true, /*joint_mapping_ok=*/true);
    if (!elig.valid) {
        if (out_error != nullptr) {
            *out_error = elig.reason.empty() ? "Imported trajectory is structurally invalid." : elig.reason;
        }
        return false;
    }

    // Commit imported trajectory cleanly and disqualify any in-flight planning request.
    InvalidateActiveRequest();
    {
        std::lock_guard<std::mutex> lock(mutex_);
        completed_clearance_.reset();
    }

    const int T = reordered.num_waypoints();
    trajectory_ = std::move(reordered);
    planned_snapshot_ = live_snap;
    planned_snapshot_id_ = cur_id;
    bound_snapshot_id_ = cur_id;
    planned_request_revision_ = request_revision_;
    has_trajectory_ = true;
    trajectory_waypoints_ = T;
    trajectory_spline_order_ = trajectory_.spline_order;
    trajectory_duration_s_ = std::max(0.0, static_cast<double>(trajectory_.times(T - 1) - trajectory_.times(0)));
    start_q_ = trajectory_.positions.row(0).transpose();
    goal_q_ = trajectory_.positions.row(T - 1).transpose();
    has_start_q_ = true;
    has_goal_q_ = true;

    execution_eligibility_ = elig;
    strict_ccd_status_ = elig.strict_ccd_status;
    last_total_ms_ = 0.0;
    last_seed_strategy_ = doc.metadata.seed_strategy.empty() ? "imported" : doc.metadata.seed_strategy;
    last_retimer_name_ = doc.metadata.retimer;
    last_retimer_solve_path_ = doc.metadata.retimer_solve_path;
    last_retimer_used_fallback_ = false;
    last_retimer_fallback_reason_.clear();

    profile_cache_ = BuildProfileCacheForTrajectory(trajectory_, *live_snap, config_, bridge.GetJointNames());

    TrajectoryDebugOverlayData dbg;
    dbg.valid = true;
    dbg.is_stale = !elig.dynamics_and_collision_ok;
    dbg.ee_path_points = BuildEndEffectorPathPoints(trajectory_, *live_snap, ResolveEndEffectorLinkId(), nullptr, nullptr);
    try {
        auto clearance = planning::evaluate_trajectory_sampled_clearance(
                *live_snap, trajectory_, config_.margin, config_.world_margin, 8, true, nullptr);
        if (clearance.valid) {
            dbg.has_sampled_clearance = true;
            dbg.sampled_mesh_intersection = clearance.mesh_intersection;
            dbg.sampled_is_self = clearance.is_self;
            dbg.sampled_margin_violation = clearance.margin_violation;
            dbg.sampled_min_distance = clearance.min_distance;
            dbg.sampled_required_margin = clearance.required_margin;
            dbg.sampled_worst_time = clearance.worst_time;
            dbg.sampled_shape_pair = std::move(clearance.shape_pair);
            dbg.has_witness_points = clearance.has_witness;
            dbg.witness_a = clearance.witness_a.template cast<RealType>();
            dbg.witness_b = clearance.witness_b.template cast<RealType>();
            if (clearance.sample_times.size() == clearance.sample_min_distances.size() &&
                clearance.sample_times.size() == clearance.sample_required_margins.size() &&
                clearance.sample_times.size() == clearance.sample_is_self.size() &&
                clearance.sample_times.size() == clearance.sample_mesh_intersection.size() &&
                clearance.sample_times.size() == clearance.sample_margin_violation.size() &&
                !clearance.sample_times.empty()) {
                profile_cache_.has_clearance_profile = true;
                profile_cache_.clearance_times = std::move(clearance.sample_times);
                profile_cache_.clearance_min_distances = std::move(clearance.sample_min_distances);
                profile_cache_.clearance_required_margins = std::move(clearance.sample_required_margins);
                profile_cache_.clearance_is_self = std::move(clearance.sample_is_self);
                profile_cache_.clearance_mesh_intersection = std::move(clearance.sample_mesh_intersection);
                profile_cache_.clearance_margin_violation = std::move(clearance.sample_margin_violation);
            }
        }
    } catch (const std::exception& ex) {
        LOG_ERROR("MotionPlanningSession sampled clearance failed during import: {}", ex.what());
    }
    debug_overlay_ = std::move(dbg);

    if (elig.dynamics_and_collision_ok) {
        status_ = MotionPlanningStatus::Ready;
        last_status_message_ = elig.executable_in_mujoco
                ? "Imported (Ready)"
                : ("Imported (Inspection only): " + elig.reason);
    } else {
        status_ = MotionPlanningStatus::Stale;
        last_status_message_ = "Imported trajectory failed current-scene validation: " + elig.reason;
    }

    timeline_.visible = true;
    timeline_.playing = false;
    timeline_.current_time_s = 0.0;
    timeline_.ping_pong_direction = 1;
    ResetCurrentTimeClearanceCache();
    RebuildPreviewOverlayAtCurrentTime();
    return true;
#endif
}

bool MotionPlanningSession::StartPreview() {
    if (!has_trajectory_) {
        return false;
    }
    if (!timeline_.visible) {
        timeline_.current_time_s = 0.0;
        timeline_.ping_pong_direction = 1;
    } else if (timeline_.loop_mode == TrajectoryLoopMode::Once &&
               timeline_.current_time_s >= trajectory_duration_s_ - 1e-6) {
        timeline_.current_time_s = 0.0;
    }
    timeline_.visible = true;
    timeline_.playing = true;
    RebuildPreviewOverlayAtCurrentTime();
    return true;
}

void MotionPlanningSession::PausePreview() {
    if (!has_trajectory_) {
        timeline_.playing = false;
        return;
    }
    timeline_.playing = false;
    if (timeline_.visible) {
        RebuildPreviewOverlayAtCurrentTime();
    }
}

void MotionPlanningSession::StopPreview() {
    timeline_.visible = false;
    timeline_.playing = false;
    timeline_.current_time_s = 0.0;
    timeline_.ping_pong_direction = 1;
    preview_overlay_meshes_.clear();
    ResetCurrentTimeClearanceCache();
}

bool MotionPlanningSession::SeekPreviewTime(double time_seconds) {
    if (!has_trajectory_ || !std::isfinite(time_seconds)) {
        return false;
    }
    timeline_.visible = true;
    timeline_.playing = false;
    timeline_.current_time_s = std::clamp(time_seconds, 0.0, trajectory_duration_s_);
    RebuildPreviewOverlayAtCurrentTime();
    return true;
}

bool MotionPlanningSession::StepPreview(int steps) {
    if (!has_trajectory_) {
        return false;
    }
    const double base_t = timeline_.visible ? timeline_.current_time_s : 0.0;
    const double dt = std::max(1e-4, timeline_.step_dt_s);
    return SeekPreviewTime(base_t + static_cast<double>(steps) * dt);
}

bool MotionPlanningSession::JumpToWaypoint(int waypoint_index) {
    if (!has_trajectory_ || profile_cache_.waypoint_times.empty()) {
        return false;
    }
    const int clamped = std::clamp(waypoint_index, 0, static_cast<int>(profile_cache_.waypoint_times.size()) - 1);
    const double t0 = profile_cache_.waypoint_times.front();
    return SeekPreviewTime(profile_cache_.waypoint_times[static_cast<std::size_t>(clamped)] - t0);
}

bool MotionPlanningSession::JumpToWorstClearance() {
    if (!has_trajectory_ || !debug_overlay_.has_sampled_clearance) {
        return false;
    }
    const double t0 = profile_cache_.waypoint_times.empty() ? 0.0 : profile_cache_.waypoint_times.front();
    return SeekPreviewTime(debug_overlay_.sampled_worst_time - t0);
}

void MotionPlanningSession::SetPreviewPlaybackSpeed(double speed) {
    if (!std::isfinite(speed)) return;
    timeline_.playback_speed = std::clamp(speed, 0.1, 2.0);
}

void MotionPlanningSession::SetPreviewLoopMode(TrajectoryLoopMode mode) {
    timeline_.loop_mode = mode;
    if (mode != TrajectoryLoopMode::PingPong) {
        timeline_.ping_pong_direction = 1;
    }
}

void MotionPlanningSession::SetPreviewStepDt(double step_dt_s) {
    if (!std::isfinite(step_dt_s)) return;
    timeline_.step_dt_s = std::clamp(step_dt_s, 1e-4, 1.0);
}

void MotionPlanningSession::RefreshCurrentTimeClearance(bool force) {
    UpdateCurrentTimeClearance(force);
}

void MotionPlanningSession::AdvanceTimeline(double dt_seconds) {
    if (!timeline_.visible || !timeline_.playing || !has_trajectory_ ||
        !std::isfinite(dt_seconds) || dt_seconds <= 0.0) {
        return;
    }
    if (trajectory_duration_s_ <= 1e-9) {
        timeline_.current_time_s = 0.0;
        timeline_.playing = false;
        RebuildPreviewOverlayAtCurrentTime();
        return;
    }
    const double step = dt_seconds * timeline_.playback_speed;
    switch (timeline_.loop_mode) {
        case TrajectoryLoopMode::Once: {
            const double next_t = timeline_.current_time_s + step;
            if (next_t >= trajectory_duration_s_) {
                timeline_.current_time_s = trajectory_duration_s_;
                timeline_.playing = false;
            } else {
                timeline_.current_time_s = next_t;
            }
            break;
        }
        case TrajectoryLoopMode::Loop: {
            double next_t = std::fmod(timeline_.current_time_s + step, trajectory_duration_s_);
            if (next_t < 0.0) next_t += trajectory_duration_s_;
            timeline_.current_time_s = std::clamp(next_t, 0.0, trajectory_duration_s_);
            break;
        }
        case TrajectoryLoopMode::PingPong: {
            const double period = 2.0 * trajectory_duration_s_;
            const double phase_cur = (timeline_.ping_pong_direction >= 0)
                    ? timeline_.current_time_s
                    : (period - timeline_.current_time_s);
            double phase = std::fmod(phase_cur + step, period);
            if (phase < 0.0) phase += period;
            if (phase < trajectory_duration_s_) {
                timeline_.current_time_s = std::clamp(phase, 0.0, trajectory_duration_s_);
                timeline_.ping_pong_direction = 1;
            } else {
                timeline_.current_time_s = std::clamp(period - phase, 0.0, trajectory_duration_s_);
                timeline_.ping_pong_direction = -1;
            }
            break;
        }
    }
    RebuildPreviewOverlayAtCurrentTime();
}

void MotionPlanningSession::ResetCurrentTimeClearanceCache() {
    current_time_clearance_ = CurrentTimeClearanceData{};
    last_clearance_query_time_ = std::numeric_limits<double>::quiet_NaN();
    last_clearance_snapshot_id_ = PlanningSnapshotIdentity{};
    last_clearance_self_margin_ = std::numeric_limits<double>::quiet_NaN();
    last_clearance_world_margin_ = std::numeric_limits<double>::quiet_NaN();
}

void MotionPlanningSession::UpdateCurrentTimeClearance(bool force) {
#if defined(GOBOT_HAS_PLANNING)
    if (suspended_for_play_mode_ || !timeline_.visible || !has_trajectory_ || !planned_snapshot_ ||
        trajectory_.num_waypoints() < 2 || !config_.show_collision_witnesses) {
        ResetCurrentTimeClearanceCache();
        return;
    }

    const PlanningSceneBridge& bridge = GetBridge();
    const PlanningSnapshotIdentity cur_id = bridge.GetCurrentSnapshotIdentity();
    const auto live_snap = bridge.IsReady() ? bridge.CaptureSnapshot() : nullptr;

    const double t0 = trajectory_.times.size() > 0 ? static_cast<double>(trajectory_.times(0)) : 0.0;
    const double query_t = t0 + timeline_.current_time_s;
    const int J = trajectory_.num_joints();

    if (!live_snap || !cur_id.IsValid()) {
        ResetCurrentTimeClearanceCache();
        current_time_clearance_.query_time_s = query_t;
        current_time_clearance_.error_message = "Live planning snapshot unavailable.";
        return;
    }

    const bool topology_compatible =
            (J > 0) &&
            (live_snap->kin.num_joints() == J) &&
            (!planned_snapshot_id_.IsValid() || cur_id.SameTopology(planned_snapshot_id_));
    if (!topology_compatible) {
        ResetCurrentTimeClearanceCache();
        current_time_clearance_.query_time_s = query_t;
        current_time_clearance_.error_message = "Current scene robot topology is incompatible with trajectory.";
        return;
    }

    const bool same_time = std::isfinite(last_clearance_query_time_) &&
                           std::abs(query_t - last_clearance_query_time_) <= 1e-6;
    const bool same_snap = cur_id.MatchesSnapshot(last_clearance_snapshot_id_);
    const bool same_margins = std::isfinite(last_clearance_self_margin_) &&
                              std::isfinite(last_clearance_world_margin_) &&
                              !DoubleDiffers(config_.margin, last_clearance_self_margin_) &&
                              !DoubleDiffers(config_.world_margin, last_clearance_world_margin_);
    if (!force && same_time && same_snap && same_margins &&
        (current_time_clearance_.valid || current_time_clearance_.query_failed)) {
        return;
    }

    last_clearance_query_time_ = query_t;
    last_clearance_snapshot_id_ = cur_id;
    last_clearance_self_margin_ = config_.margin;
    last_clearance_world_margin_ = config_.world_margin;
    current_time_clearance_ = CurrentTimeClearanceData{};
    current_time_clearance_.query_time_s = query_t;
    current_time_clearance_.uses_live_snapshot = true;

    try {
        if (clearance_query_hook_) {
            clearance_query_hook_(query_t);
        }
        Eigen::VectorXd q(J);
        trajectory_.sample_single(query_t, q, nullptr, nullptr);
        const planning::ConfigurationClearanceNative clr = planning::evaluate_configuration_clearance(
                *live_snap, q, config_.margin, config_.world_margin, /*verify_original=*/true);
        current_time_clearance_.valid = clr.valid;
        current_time_clearance_.mesh_intersection = clr.mesh_intersection;
        current_time_clearance_.is_self = clr.is_self;
        current_time_clearance_.margin_violation = clr.margin_violation;
        current_time_clearance_.min_distance = clr.min_distance;
        current_time_clearance_.required_margin = clr.required_margin;
        current_time_clearance_.shape_pair = clr.shape_pair;
        current_time_clearance_.has_witness_points = clr.has_witness;
        current_time_clearance_.witness_a = clr.witness_a.template cast<RealType>();
        current_time_clearance_.witness_b = clr.witness_b.template cast<RealType>();
    } catch (const std::exception& ex) {
        current_time_clearance_ = CurrentTimeClearanceData{};
        current_time_clearance_.query_time_s = query_t;
        current_time_clearance_.query_failed = true;
        current_time_clearance_.uses_live_snapshot = true;
        current_time_clearance_.error_message = ex.what();
        LOG_ERROR("MotionPlanningSession live clearance query failed at t={:.3f}s: {}",
                  query_t, ex.what());
    } catch (...) {
        current_time_clearance_ = CurrentTimeClearanceData{};
        current_time_clearance_.query_time_s = query_t;
        current_time_clearance_.query_failed = true;
        current_time_clearance_.uses_live_snapshot = true;
        current_time_clearance_.error_message = "Unknown error during live clearance query.";
        LOG_ERROR("MotionPlanningSession live clearance query failed at t={:.3f}s with unknown exception.",
                  query_t);
    }
#else
    (void)force;
    ResetCurrentTimeClearanceCache();
#endif
}

void MotionPlanningSession::RebuildPreviewOverlayAtCurrentTime() {
#if defined(GOBOT_HAS_PLANNING)
    if (!timeline_.visible || !has_trajectory_ || !planned_snapshot_) {
        preview_overlay_meshes_.clear();
        return;
    }
    const int J = trajectory_.num_joints();
    if (J <= 0 || trajectory_.num_waypoints() < 2) {
        preview_overlay_meshes_.clear();
        return;
    }
    const double t0 = trajectory_.times.size() > 0 ? static_cast<double>(trajectory_.times(0)) : 0.0;
    Eigen::VectorXd q(J);
    trajectory_.sample_single(t0 + timeline_.current_time_s, q, nullptr, nullptr);
    Color albedo;
    Color emissive;
    const bool is_stale = (status_ == MotionPlanningStatus::Stale) || debug_overlay_.is_stale;
    ColorsForPlanPreview(is_stale, &albedo, &emissive);
    preview_overlay_meshes_ = GetBridge().BuildGhostOverlayMeshes(*planned_snapshot_, q, albedo, emissive);
    UpdateCurrentTimeClearance(/*force=*/false);
#else
    preview_overlay_meshes_.clear();
#endif
}

std::vector<LinkSphereOverlay> MotionPlanningSession::CollectCurrentLinkSpheres() const {
    const PlanningSceneBridge& bridge = GetBridge();
    if (!bridge.IsReady()) {
        return {};
    }
#if defined(GOBOT_HAS_PLANNING)
    if (timeline_.visible && has_trajectory_ && planned_snapshot_ && trajectory_.num_waypoints() >= 2) {
        const double t0 = trajectory_.times.size() > 0 ? static_cast<double>(trajectory_.times(0)) : 0.0;
        Eigen::VectorXd q(trajectory_.num_joints());
        trajectory_.sample_single(t0 + timeline_.current_time_s, q, nullptr, nullptr);
        return bridge.CollectLinkSpheres(*planned_snapshot_, q);
    }
#endif
    return bridge.CollectLinkSpheres(bridge.GetCurrentJointPositions());
}

void MotionPlanningSession::Update(const Node* scene_root,
                                   const Robot3D* active_robot,
                                   std::uint64_t scene_epoch,
                                   std::uint64_t scene_change_version,
                                   bool is_play_mode,
                                   double dt_seconds) {
#if !defined(GOBOT_HAS_PLANNING)
    (void)scene_root;
    (void)active_robot;
    (void)scene_epoch;
    (void)scene_change_version;
    (void)is_play_mode;
    (void)dt_seconds;
    status_ = MotionPlanningStatus::Unavailable;
    last_status_message_ = "Motion planning requires GOB_BUILD_COAL=ON.";
    ClearTrajectoryAndPreview();
    return;
#else
    if (is_play_mode) {
        const bool was_planning = (status_ == MotionPlanningStatus::Planning) || (active_request_seq_ != 0);
        if (was_planning) {
            InvalidateActiveRequest();
            if (has_trajectory_) {
                const bool exact_match = planned_snapshot_id_.MatchesSnapshot(bound_snapshot_id_) &&
                                         planned_request_revision_ == request_revision_;
                status_ = exact_match ? MotionPlanningStatus::Ready : MotionPlanningStatus::Stale;
                debug_overlay_.is_stale = !exact_match;
                last_status_message_ = exact_match
                        ? "Ready"
                        : "Scene or parameters changed; Re-Plan required.";
            } else {
                status_ = MotionPlanningStatus::Cancelled;
                last_status_message_ = "Planning cancelled upon entering Play Mode.";
            }
        }
        // Suspend planning without discarding cached start/goal/trajectory; restore on Play stop.
        suspended_for_play_mode_ = true;
        timeline_.playing = false;
        preview_overlay_meshes_.clear();
        ResetCurrentTimeClearanceCache();
        return;
    }

    const bool resumed_from_play = suspended_for_play_mode_;
    suspended_for_play_mode_ = false;

    if (scene_root == nullptr || active_robot == nullptr) {
        InvalidateActiveRequest();
        ClearTrajectoryAndPreview();
        bound_snapshot_id_ = PlanningSnapshotIdentity{};
        has_start_q_ = false;
        has_goal_q_ = false;
        start_q_.resize(0);
        goal_q_.resize(0);
        status_ = MotionPlanningStatus::Unavailable;
        last_status_message_ = "No active robot in scene.";
        return;
    }

    PlanningSceneBridge& bridge = GetBridge();
    bridge.SetDefaultDynamicLimits(config_.default_acceleration_limit,
                                   config_.use_default_jerk_limit,
                                   config_.default_jerk_limit);
    if (!bridge.EnsureSynced(scene_root, active_robot, scene_epoch, scene_change_version)) {
        InvalidateActiveRequest();
        ClearTrajectoryAndPreview();
        bound_snapshot_id_ = PlanningSnapshotIdentity{};
        status_ = MotionPlanningStatus::SyncError;
        last_status_message_ = bridge.GetLastSyncError().empty()
                ? "Planning scene synchronization failed."
                : bridge.GetLastSyncError();
        return;
    }

    const PlanningSnapshotIdentity cur_id = bridge.GetCurrentSnapshotIdentity();
    if (!cur_id.IsValid()) {
        InvalidateActiveRequest();
        ClearTrajectoryAndPreview();
        bound_snapshot_id_ = PlanningSnapshotIdentity{};
        status_ = MotionPlanningStatus::SyncError;
        last_status_message_ = "Planning snapshot unavailable.";
        return;
    }

    // Detect topology rebuild or robot/scene switch (different scene_epoch, robot_id, or world_generation).
    if (!bound_snapshot_id_.IsValid() || !bound_snapshot_id_.SameTopology(cur_id)) {
        InvalidateActiveRequest();
        ClearTrajectoryAndPreview();
        bound_snapshot_id_ = cur_id;
        start_q_ = bridge.GetCurrentJointPositions();
        has_start_q_ = (start_q_.size() > 0);
        goal_q_.resize(0);
        has_goal_q_ = false;
        status_ = MotionPlanningStatus::Idle;
        last_status_message_.clear();
    } else if (!bound_snapshot_id_.MatchesSnapshot(cur_id)) {
        // Same robot topology, but world_version / snapshot changed (e.g. obstacle or base moved).
        bound_snapshot_id_ = cur_id;
        MarkTrajectoryStale();
    } else if (status_ == MotionPlanningStatus::SyncError || status_ == MotionPlanningStatus::Unavailable) {
        status_ = MotionPlanningStatus::Idle;
        last_status_message_.clear();
    }
    if (resumed_from_play && timeline_.visible && has_trajectory_) {
        RebuildPreviewOverlayAtCurrentTime();
    }

    // Drain completed results from worker thread.
    std::deque<CompletedPlanResult> ready_results;
    std::optional<SampledClearanceUpdate> sampled;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        ready_results.swap(completed_queue_);
        sampled.swap(completed_clearance_);
    }

    for (CompletedPlanResult& res : ready_results) {
        // Disqualify any result from a stopped or superseded request (UI-frame immediate disqualification).
        if (res.request_seq < disqualified_before_seq_ || res.request_seq != active_request_seq_) {
            continue;
        }

        active_request_seq_ = 0;
        strict_ccd_status_ = res.strict_ccd;
        last_completed_request_seq_ = res.request_seq;
        last_total_ms_ = res.total_ms;
        last_seed_strategy_ = res.seed_strategy;
        last_retimer_name_ = res.retimer_name;
        last_retimer_solve_path_ = res.retimer_solve_path;
        last_retimer_used_fallback_ = res.retimer_used_fallback;
        last_retimer_fallback_reason_ = res.retimer_fallback_reason;

        if (res.cancelled) {
            status_ = MotionPlanningStatus::Cancelled;
            last_status_message_ = "Planning stopped by user.";
            continue;
        }

        if (res.timed_out) {
            status_ = MotionPlanningStatus::TimedOut;
            last_status_message_ = res.reason.empty() ? "Planning timed out." : res.reason;
            continue;
        }

        if (!res.success) {
            status_ = MotionPlanningStatus::Failed;
            last_status_message_ = res.reason.empty() ? "Planning failed." : res.reason;
            continue;
        }

        // Reject success if robot topology changed while planning was in flight.
        if (!res.snapshot_id.SameTopology(cur_id)) {
            ClearTrajectoryAndPreview();
            status_ = MotionPlanningStatus::Idle;
            continue;
        }

        trajectory_ = std::move(res.trajectory);
        planned_snapshot_ = std::move(res.snapshot);
        planned_snapshot_id_ = res.snapshot_id;
        planned_request_revision_ = res.request_revision;
        debug_overlay_ = std::move(res.debug_overlay);
        profile_cache_ = std::move(res.profile_cache);
        execution_eligibility_ = std::move(res.execution_eligibility);
        ResetCurrentTimeClearanceCache();
        has_trajectory_ = (trajectory_.num_waypoints() >= 2);
        trajectory_waypoints_ = trajectory_.num_waypoints();
        trajectory_spline_order_ = trajectory_.spline_order;
        trajectory_duration_s_ = (trajectory_.times.size() >= 2)
                ? static_cast<double>(trajectory_.times(trajectory_.times.size() - 1) - trajectory_.times(0))
                : 0.0;

        // Ready requires BOTH exact current snapshot identity AND current request revision.
        const bool exact_match = planned_snapshot_id_.MatchesSnapshot(cur_id) &&
                                 planned_request_revision_ == request_revision_;
        if (exact_match) {
            status_ = MotionPlanningStatus::Ready;
            debug_overlay_.is_stale = false;
            last_status_message_ = "Ready";
        } else {
            status_ = MotionPlanningStatus::Stale;
            debug_overlay_.is_stale = true;
            execution_eligibility_.snapshot_matches = false;
            execution_eligibility_.executable_in_mujoco = false;
            if (execution_eligibility_.reason.empty()) {
                execution_eligibility_.reason = "Scene or parameters changed during planning; Re-Plan required.";
            }
            last_status_message_ = "Scene or parameters changed during planning; Re-Plan required.";
        }
        if (timeline_.visible) {
            timeline_.current_time_s = 0.0;
            timeline_.ping_pong_direction = 1;
            RebuildPreviewOverlayAtCurrentTime();
        }
    }

    if (sampled && has_trajectory_ && sampled->request_seq == last_completed_request_seq_) {
        const auto& clearance = sampled->clearance;
        debug_overlay_.has_sampled_clearance = clearance.valid;
        debug_overlay_.sampled_mesh_intersection = clearance.mesh_intersection;
        debug_overlay_.sampled_is_self = clearance.is_self;
        debug_overlay_.sampled_margin_violation = clearance.margin_violation;
        debug_overlay_.sampled_min_distance = clearance.min_distance;
        debug_overlay_.sampled_required_margin = clearance.required_margin;
        debug_overlay_.sampled_worst_time = clearance.worst_time;
        debug_overlay_.sampled_shape_pair = std::move(sampled->clearance.shape_pair);
        debug_overlay_.has_witness_points = clearance.has_witness;
        debug_overlay_.witness_a = clearance.witness_a.template cast<RealType>();
        debug_overlay_.witness_b = clearance.witness_b.template cast<RealType>();
        if (clearance.valid &&
            clearance.sample_times.size() == clearance.sample_min_distances.size() &&
            clearance.sample_times.size() == clearance.sample_required_margins.size() &&
            clearance.sample_times.size() == clearance.sample_is_self.size() &&
            clearance.sample_times.size() == clearance.sample_mesh_intersection.size() &&
            clearance.sample_times.size() == clearance.sample_margin_violation.size() &&
            !clearance.sample_times.empty()) {
            profile_cache_.has_clearance_profile = true;
            profile_cache_.clearance_times = std::move(sampled->clearance.sample_times);
            profile_cache_.clearance_min_distances = std::move(sampled->clearance.sample_min_distances);
            profile_cache_.clearance_required_margins = std::move(sampled->clearance.sample_required_margins);
            profile_cache_.clearance_is_self = std::move(sampled->clearance.sample_is_self);
            profile_cache_.clearance_mesh_intersection = std::move(sampled->clearance.sample_mesh_intersection);
            profile_cache_.clearance_margin_violation = std::move(sampled->clearance.sample_margin_violation);
        }
    }

    // Advance read-only timeline playback if playing.
    AdvanceTimeline(dt_seconds);
#endif
}

void MotionPlanningSession::WorkerLoop() {
#if defined(GOBOT_HAS_PLANNING)
    while (true) {
        PendingPlanRequest req;
        WorkerHook before_hook;
        WorkerHook after_hook;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_.wait(lock, [this] { return worker_stop_ || has_pending_; });
            if (worker_stop_) {
                return;
            }
            req = std::move(pending_);
            has_pending_ = false;
            worker_busy_ = true;
            before_hook = before_plan_hook_;
            after_hook = after_plan_hook_;
        }

        CompletedPlanResult out;
        out.request_seq = req.request_seq;
        out.request_revision = req.request_revision;
        out.snapshot_id = req.snapshot_id;
        out.strict_ccd = req.config.strict_ccd ? StrictCCDStatus::NotRun : StrictCCDStatus::Disabled;
        out.snapshot = req.snapshot;

        using Clock = std::chrono::steady_clock;
        const auto deadline = req.submitted_at + std::chrono::duration_cast<Clock::duration>(
                std::chrono::duration<double>(req.config.timeout_s));
        const std::atomic<bool>* cancel_ptr = req.cancel_flag.get();
        if (before_hook) {
            before_hook(req.request_seq, *req.cancel_flag);
        }

        if (cancel_ptr != nullptr && cancel_ptr->load(std::memory_order_relaxed)) {
            out.cancelled = true;
            out.reason = "planning cancelled";
        } else if (Clock::now() >= deadline) {
            out.timed_out = true;
            out.reason = "Planning timed out.";
        } else if (!req.snapshot) {
            out.success = false;
            out.reason = "Invalid planning snapshot";
        } else {
            try {
                planning::MotionPlanRequestNative native_req;
                native_req.start_is_pose = false;
                native_req.start_q = req.start_q;
                native_req.goal_is_pose = false;
                native_req.goal_qs = {req.goal_q};
                native_req.active_mask = req.active_mask;
                native_req.config = BuildSolverConfigNative(req.config);

                // Plan directly against the immutable snapshot (no PlanningWorld mutation needed).
                auto dummy_world = std::make_shared<planning::PlanningWorld>();
                planning::MotionPlannerNative planner(dummy_world);
                planning::PlanResultNative res = planner.plan_with_snapshot(
                        *req.snapshot, native_req, &deadline, cancel_ptr);

                out.success = res.success;
                out.cancelled = res.diagnostics.cancelled;
                out.timed_out = res.diagnostics.timed_out;
                if (res.diagnostics.strict_ccd == planning::StrictCCDResult::Passed) {
                    out.strict_ccd = StrictCCDStatus::Passed;
                } else if (res.diagnostics.strict_ccd == planning::StrictCCDResult::Failed) {
                    out.strict_ccd = StrictCCDStatus::Failed;
                }
                out.seed_strategy = res.diagnostics.seed_strategy;
                out.retimer_name = planning::retimer_type_name(native_req.config.retimer);
                out.retimer_solve_path = res.diagnostics.retimer_solve_path;
                out.retimer_used_fallback = res.diagnostics.retimer_used_fallback;
                out.retimer_fallback_reason = res.diagnostics.retimer_fallback_reason;
                out.reason = res.reason;

                if (res.success && !out.cancelled &&
                    !(cancel_ptr != nullptr && cancel_ptr->load(std::memory_order_relaxed))) {
                    out.trajectory = std::move(res.trajectory);
                    out.profile_cache = BuildProfileCacheForTrajectory(
                            out.trajectory, *req.snapshot, req.config, req.joint_names);

                    // Compute debug overlay data from the FINAL retimed spline + planned snapshot.
                    TrajectoryDebugOverlayData dbg;
                    dbg.valid = true;
                    dbg.is_stale = false;

                    bool ee_cancelled = false;
                    dbg.ee_path_points = BuildEndEffectorPathPoints(
                            out.trajectory, *req.snapshot, req.ee_link_id, cancel_ptr, &ee_cancelled);
                    if (ee_cancelled) {
                        out.cancelled = true;
                        out.success = false;
                        out.reason = "planning cancelled";
                    }

                    if (out.success && !out.cancelled) {
                        out.debug_overlay = std::move(dbg);
                        out.execution_eligibility = EvaluateTrajectoryExecutionEligibility(
                                *req.snapshot, out.trajectory, native_req.config, req.active_mask,
                                /*snapshot_matches=*/true, /*joint_mapping_ok=*/true);
                    }
                }
            } catch (const std::exception& ex) {
                out.success = false;
                out.reason = ex.what();
            }
        }

        const auto finished = Clock::now();
        out.total_ms = std::chrono::duration<double, std::milli>(finished - req.submitted_at).count();
        if (!out.cancelled && finished >= deadline) {
            out.success = false;
            out.timed_out = true;
            out.reason = "Planning timed out.";
        }
        // Make the validated plan visible before the optional mesh-distance sweep.
        planning::TrajectoryNative diagnostic_trajectory;
        if (out.success) diagnostic_trajectory = out.trajectory;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            completed_queue_.push_back(std::move(out));
        }
        if (after_hook) {
            after_hook(req.request_seq, *req.cancel_flag);
        }
        if (diagnostic_trajectory.num_waypoints() >= 2 && !cancel_ptr->load(std::memory_order_relaxed)) {
            try {
                auto clearance = planning::evaluate_trajectory_sampled_clearance(
                        *req.snapshot, diagnostic_trajectory, req.config.margin, req.config.world_margin,
                        8, true, cancel_ptr);
                if (clearance.valid) {
                    std::lock_guard<std::mutex> lock(mutex_);
                    completed_clearance_ = SampledClearanceUpdate{req.request_seq, std::move(clearance)};
                }
            } catch (const std::exception&) {
                // Missing distance diagnostics leave the independently validated trajectory usable.
            }
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            worker_busy_ = false;
        }
        idle_cv_.notify_all();
    }
#endif
}

void MotionPlanningSession::SetTestWorkerHooks(WorkerHook before_plan, WorkerHook after_plan) {
    std::lock_guard<std::mutex> lock(mutex_);
    before_plan_hook_ = std::move(before_plan);
    after_plan_hook_ = std::move(after_plan);
}

void MotionPlanningSession::SetTestClearanceQueryHook(ClearanceQueryHook hook) {
    clearance_query_hook_ = std::move(hook);
}

bool MotionPlanningSession::WaitForIdle(std::chrono::milliseconds timeout) {
#if !defined(GOBOT_HAS_PLANNING)
    (void)timeout;
    return true;
#else
    std::unique_lock<std::mutex> lock(mutex_);
    return idle_cv_.wait_for(lock, timeout, [this] { return !has_pending_ && !worker_busy_; });
#endif
}

MotionPlanningDiagnostics MotionPlanningSession::GetDiagnostics() const {
    MotionPlanningDiagnostics d;
    d.status = status_;
    d.strict_ccd_status = strict_ccd_status_;
    d.current_snapshot_id = bound_snapshot_id_;
    d.planned_snapshot_id = planned_snapshot_id_;
    d.request_revision = request_revision_;
    d.planned_request_revision = planned_request_revision_;
    d.active_request_seq = active_request_seq_;
    d.last_completed_request_seq = last_completed_request_seq_;
    d.total_ms = last_total_ms_;
    d.trajectory_duration_s = trajectory_duration_s_;
    d.num_waypoints = trajectory_waypoints_;
    d.spline_order = trajectory_spline_order_;
    d.seed_strategy = last_seed_strategy_;
    d.retimer_name = last_retimer_name_;
    d.retimer_solve_path = last_retimer_solve_path_;
    d.retimer_used_fallback = last_retimer_used_fallback_;
    d.retimer_fallback_reason = last_retimer_fallback_reason_;
    d.suspended_for_play_mode = suspended_for_play_mode_;
    d.status_message = last_status_message_;
    d.has_sampled_clearance = debug_overlay_.has_sampled_clearance;
    d.sampled_mesh_intersection = debug_overlay_.sampled_mesh_intersection;
    d.sampled_is_self = debug_overlay_.sampled_is_self;
    d.sampled_margin_violation = debug_overlay_.sampled_margin_violation;
    d.sampled_min_distance = debug_overlay_.sampled_min_distance;
    d.sampled_required_margin = debug_overlay_.sampled_required_margin;
    d.sampled_worst_time = debug_overlay_.sampled_worst_time;
    d.sampled_shape_pair = debug_overlay_.sampled_shape_pair;
    d.has_witness_points = debug_overlay_.has_witness_points;
    d.execution_eligibility = execution_eligibility_;
    return d;
}

} // namespace gobot
