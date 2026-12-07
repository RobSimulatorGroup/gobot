#pragma once

#include "planning_world.hpp"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace gobot::planning {

struct SQPJobSpecNative {
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> initial;  // (T, J)
    int fixed = 1;                  // legacy symmetric endpoint count (1 or 2)
    int fixed_start = -1;           // if >= 0, overrides fixed at start
    int fixed_end = -1;             // if >= 0, overrides fixed at end
    bool has_dt_vel = false;
    double dt_vel = 0.0;
    double dt_smooth = 0.25;
    double dt_start_smooth = 0.0;   // if > 0, overrides virtual-predecessor dt in smoothness cost
    bool has_start_velocity = false;
    Eigen::VectorXd start_velocity; // (J,)
    std::vector<uint8_t> active_mask;  // (J,)
    std::vector<std::pair<int, std::vector<PoseConstraintSpec>>> pose_constraints;
    std::vector<std::pair<int, Eigen::VectorXd>> joint_targets;
    double margin = 0.002;
    double world_margin = 0.002;
    int collision_substeps = 8;
    double max_segment_length = 0.0;  // <= 0 means disabled
    int iterations = 40;
    bool first_feasible = true;
    bool strict_ccd = false;
    double velocity_scale = 1.0;
    double acceleration_scale = 1.0;
    bool has_deadline = false;
    std::chrono::steady_clock::time_point deadline;
    std::string seed_strategy = "straight";
    int goal_index = 0;
};

struct SQPJobResultNative {
    bool success = false;
    bool timed_out = false;
    bool cancelled = false;
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> positions;
    std::string reason;
    int qp_calls = 0;
    int sqp_iterations = 0;
    double sqp_ms = 0.0;
    double validate_ms = 0.0;
    std::vector<double> witnesses;  // flat [K * 6]
    double cost = std::numeric_limits<double>::infinity();
    std::string seed_strategy;
    int goal_index = 0;
};

namespace detail {

constexpr double kCollisionLinearizationBufferM = 0.05;

void build_segment_samples(
    const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>& q,
    int substeps,
    bool include_goal,
    std::vector<double>& out_samples);

}  // namespace detail

SQPJobResultNative solve_sqp_job(const WorldSnapshot& snap,
                                 const SQPJobSpecNative& spec,
                                 const std::atomic<bool>* cancel_flag = nullptr,
                                 const std::atomic<bool>* race_flag = nullptr);

std::vector<SQPJobResultNative> solve_sqp_batch(const WorldSnapshot& snap,
                                                const std::vector<SQPJobSpecNative>& specs,
                                                bool race = false,
                                                const std::atomic<bool>* cancel_flag = nullptr);

std::vector<SQPJobResultNative> solve_sqp_batch(const PlanningWorld& world,
                                                const std::vector<SQPJobSpecNative>& specs,
                                                bool race = false,
                                                const std::atomic<bool>* cancel_flag = nullptr);

std::size_t gobot_planning_sqp_job_spec_size() noexcept;
std::size_t gobot_planning_sqp_job_spec_align() noexcept;

}  // namespace gobot::planning
