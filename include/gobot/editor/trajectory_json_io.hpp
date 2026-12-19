/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "gobot_export.h"

#if defined(GOBOT_HAS_PLANNING)
#include "planning_planner.hpp"
#endif

#include <Eigen/Core>

#include <cstdint>
#include <string>
#include <vector>

namespace gobot {

enum class StrictCCDStatus {
    Disabled = 0,
    Passed = 1,
    Failed = 2,
    NotRun = 3,
};

struct TrajectoryJsonMetadata {
    std::string retimer;
    std::string retimer_solve_path;
    std::string seed_strategy;
    bool strict_ccd = false;
    bool has_margin = false;
    double margin = 0.0;
    bool has_world_margin = false;
    double world_margin = 0.0;
    bool has_velocity_scale = false;
    double velocity_scale = 1.0;
    bool has_acceleration_scale = false;
    double acceleration_scale = 1.0;
    bool has_jerk_scale = false;
    double jerk_scale = 1.0;
    bool has_stop_at_endpoints = false;
    bool stop_at_endpoints = true;
    std::vector<std::string> active_joints;
};

struct TrajectoryExecutionEligibility {
    bool valid = false;                     // Structurally valid and inspectable on timeline
    bool executable_in_mujoco = false;      // Passed ALL 6 MuJoCo execution gates on matching snapshot
    bool snapshot_matches = false;          // Evaluated against current live snapshot (Ready vs Stale)
    bool dynamics_and_collision_ok = false; // Gate 1: validate_trajectory_on_snapshot()
    bool timing_valid = false;              // Gate 2: |times[0]| <= 1e-12, strictly increasing, T >= 2, finite
    bool joint_mapping_ok = false;          // Gate 3: unique bijective mapping to current robot joints
    bool inactive_joints_locked = false;    // Gate 4: locked joints continuously invariant <= 1e-9 on every segment
    bool stationary_start = false;          // Gate 5: max|v(0)| <= 1e-6 (and quintic max|a(0)| <= 1e-5)
    bool stationary_goal = false;           // Gate 6: max|v(T)| <= 1e-6 (and quintic max|a(T)| <= 1e-5)
    StrictCCDStatus strict_ccd_status = StrictCCDStatus::Disabled;
    std::string reason;
};

GOBOT_EXPORT std::string ResolveTrajectoryIoPath(const std::string& path);

#if defined(GOBOT_HAS_PLANNING)

struct ImportedTrajectoryDocument {
    std::string robot_name;
    std::vector<std::string> joint_names;
    planning::TrajectoryNative trajectory;
    TrajectoryJsonMetadata metadata;
};

GOBOT_EXPORT bool SerializeTrajectoryToJsonString(
        const planning::TrajectoryNative& trajectory,
        const std::string& robot_name,
        const std::vector<std::string>& joint_names,
        const TrajectoryJsonMetadata& metadata,
        std::string* out_json,
        std::string* out_error = nullptr);

GOBOT_EXPORT bool ParseTrajectoryFromJsonString(
        const std::string& json_text,
        ImportedTrajectoryDocument* out_doc,
        std::string* out_error = nullptr);

GOBOT_EXPORT bool WriteTrajectoryJsonFile(
        const std::string& path,
        const planning::TrajectoryNative& trajectory,
        const std::string& robot_name,
        const std::vector<std::string>& joint_names,
        const TrajectoryJsonMetadata& metadata,
        std::string* out_error = nullptr);

GOBOT_EXPORT bool ReadTrajectoryJsonFile(
        const std::string& path,
        ImportedTrajectoryDocument* out_doc,
        std::string* out_error = nullptr);

GOBOT_EXPORT bool RemapTrajectoryJointsToRobot(
        const ImportedTrajectoryDocument& doc,
        const std::string& target_robot_name,
        const std::vector<std::string>& target_short_joint_names,
        const std::vector<std::string>& target_canonical_joint_names,
        planning::TrajectoryNative* out_reordered,
        std::string* out_error = nullptr);

GOBOT_EXPORT TrajectoryExecutionEligibility EvaluateTrajectoryExecutionEligibility(
        const planning::WorldSnapshot& snapshot,
        const planning::TrajectoryNative& trajectory,
        const planning::SolverConfigNative& solver_cfg,
        const std::vector<std::uint8_t>& active_mask,
        bool snapshot_matches = true,
        bool joint_mapping_ok = true,
        const Eigen::VectorXd* expected_locked_q = nullptr);

#endif

} // namespace gobot
