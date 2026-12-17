/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <string>
#include <vector>

#include "gobot/core/math/math_defs.hpp"
#include "gobot_export.h"

namespace gobot {

struct LocomotionCommandConfig {
    RealType step_dt{0.02};
    std::array<RealType, 2> resampling_time{3.0, 8.0};
    std::array<RealType, 2> linear_velocity_x{-0.6, 1.0};
    std::array<RealType, 2> linear_velocity_y{-0.4, 0.4};
    std::array<RealType, 2> angular_velocity_z{-0.8, 0.8};
    std::array<RealType, 2> heading{-3.14, 3.14};
    RealType standing_environment_ratio{0.1};
    RealType heading_environment_ratio{0.3};
    RealType world_environment_ratio{0.0};
    RealType forward_environment_ratio{0.2};
    RealType run_environment_ratio{0.0};
    RealType turn_in_place_environment_ratio{0.0};
    RealType stand_exit_turn_in_place_probability{0.0};
    RealType stand_exit_run_probability{0.0};
    std::array<RealType, 2> stand_exit_run_velocity_x{1.2, 2.2};
    RealType turn_in_place_deadband{0.2};
    RealType low_speed_straight_environment_ratio{0.0};
    std::array<RealType, 2> low_speed_straight_speed_range{0.08, 0.25};
    RealType low_speed_environment_ratio{0.0};
    std::array<RealType, 4> low_speed_mode_probabilities{0.40, 0.40, 0.10, 0.10};
    std::array<RealType, 2> low_speed_straight_range{0.08, 0.30};
    RealType low_speed_straight_backward_probability{0.5};
    std::array<RealType, 2> low_speed_turn_range{0.18, 0.65};
    std::array<RealType, 2> low_speed_lateral_range{0.15, 0.28};
    std::array<RealType, 2> low_speed_mixed_linear_velocity_x{-0.30, 0.40};
    std::array<RealType, 2> low_speed_mixed_linear_velocity_y{-0.20, 0.20};
    std::array<RealType, 2> low_speed_mixed_angular_velocity_z{-0.40, 0.40};
    RealType low_speed_min_magnitude{0.10};
    std::array<RealType, 2> run_velocity_x{1.5, 2.5};
    bool heading_command{true};
    RealType heading_control_stiffness{0.5};
    RealType zero_small_xy_threshold{0.0};
    // Forward, turn, stand, reverse, strafe, run. All zero retains legacy sampling.
    std::array<RealType, 6> mode_probabilities{};
    bool external_commands{false};
    RealType minimum_forward_velocity{0.3};
    RealType minimum_moving_velocity{0.1};
    std::uint64_t seed{1};
};

class GOBOT_EXPORT LocomotionCommandRuntime {
public:
    static constexpr std::size_t kCommandDimension = 3;
    static constexpr std::size_t kQuaternionDimension = 4;
    static constexpr std::size_t kRangeCount = 8;

    explicit LocomotionCommandRuntime(std::size_t environment_count = 0);

    std::size_t GetEnvironmentCount() const;

    void Configure(const LocomotionCommandConfig& config);

    bool IsConfigured() const;

    std::vector<std::string> SaveRandomState() const;
    void RestoreRandomState(const std::vector<std::string>& states);

    RealType GetStepDt() const;

    void SetVelocityRanges(const std::array<RealType, 2>& linear_velocity_x,
                           const std::array<RealType, 2>& linear_velocity_y,
                           const std::array<RealType, 2>& angular_velocity_z);

    void SetRunSampling(RealType run_environment_ratio,
                        const std::array<RealType, 2>& run_velocity_x);

    void SetLowSpeedStraightSampling(RealType low_speed_straight_environment_ratio,
                                     const std::array<RealType, 2>& speed_range);

    void SetLowSpeedSampling(RealType low_speed_environment_ratio,
                             const std::array<RealType, 4>& mode_probabilities,
                             const std::array<RealType, 2>& straight_range,
                             RealType straight_backward_probability,
                             const std::array<RealType, 2>& turn_range,
                             const std::array<RealType, 2>& lateral_range,
                             const std::array<RealType, 2>& mixed_linear_velocity_x,
                             const std::array<RealType, 2>& mixed_linear_velocity_y,
                             const std::array<RealType, 2>& mixed_angular_velocity_z,
                             RealType min_magnitude);

    void SetStandExitRunSampling(RealType stand_exit_run_probability,
                                 const std::array<RealType, 2>& velocity_x_range);

    void Reset(std::span<const std::size_t> environment_indices);

    void SetCommands(std::span<const std::size_t> environment_indices,
                     std::span<const float> commands,
                     std::span<const float> heading_targets,
                     std::span<const float> time_left);

    void SetSteps(std::span<const std::size_t> environment_indices,
                  std::span<const std::uint32_t> steps);

    void SetStepResamplingEnabled(bool enabled);

    // Newly reset environments retain their full command duration.
    void Advance(std::span<const float> base_quaternions,
                 std::span<const std::uint8_t> reset_mask = {});

    void UpdateFrames(std::span<const float> base_quaternions);

    std::span<float> Commands();
    std::span<const float> Commands() const;

    std::span<float> TargetCommands();
    std::span<const float> TargetCommands() const;

    std::span<float> WorldCommands();
    std::span<const float> WorldCommands() const;

    std::span<float> StopTime();
    std::span<const float> StopTime() const;

    std::span<float> PreStopCommands();
    std::span<const float> PreStopCommands() const;

    std::span<std::uint8_t> PreStopModes();
    std::span<const std::uint8_t> PreStopModes() const;

    std::span<float> HeadingTargets();
    std::span<const float> HeadingTargets() const;

    std::span<float> HeadingErrors();
    std::span<const float> HeadingErrors() const;

    std::span<float> TimeLeft();
    std::span<const float> TimeLeft() const;

    std::span<std::uint32_t> Steps();
    std::span<const std::uint32_t> Steps() const;

    std::span<std::uint8_t> HeadingEnvironmentMask();
    std::span<const std::uint8_t> HeadingEnvironmentMask() const;

    std::span<std::uint8_t> StandingEnvironmentMask();
    std::span<const std::uint8_t> StandingEnvironmentMask() const;

    std::span<std::uint8_t> WorldEnvironmentMask();
    std::span<const std::uint8_t> WorldEnvironmentMask() const;

    std::span<std::uint8_t> ForwardEnvironmentMask();
    std::span<const std::uint8_t> ForwardEnvironmentMask() const;

    std::span<std::uint8_t> RunEnvironmentMask();
    std::span<const std::uint8_t> RunEnvironmentMask() const;

    std::span<std::uint8_t> TurnInPlaceEnvironmentMask();
    std::span<const std::uint8_t> TurnInPlaceEnvironmentMask() const;

    std::span<std::uint8_t> CommandModes();
    std::span<const std::uint8_t> CommandModes() const;

    std::span<float> Ranges();
    std::span<const float> Ranges() const;

private:
    enum RangeIndex : std::size_t {
        LinearVelocityXMin = 0,
        LinearVelocityXMax,
        LinearVelocityYMin,
        LinearVelocityYMax,
        AngularVelocityZMin,
        AngularVelocityZMax,
        HeadingMin,
        HeadingMax,
    };

    void Allocate(std::size_t environment_count);

    void RequireEnvironmentIndex(std::size_t environment_index) const;

    void SeedEnvironmentGenerators(std::uint64_t seed);

    float Uniform(std::size_t environment_index, float lower, float upper);

    void Resample(std::size_t environment_index, bool is_reset = false);

    void SampleTurnInPlace(std::size_t environment_index);

    void SampleStandExitRun(std::size_t environment_index);

    void SampleLowSpeedStraight(std::size_t environment_index);

    void SampleLowSpeedModes(std::size_t environment_index);

    void UpdateTransitionState(std::size_t environment_index,
                               bool is_reset,
                               bool previous_standing,
                               const std::array<float, kCommandDimension>& previous_target,
                               std::uint8_t previous_mode);

    void AdvanceStopTimers(std::span<const std::uint8_t> reset_mask);

    void AdvanceTimersAndResample(std::span<const std::uint8_t> reset_mask);

    void AdvanceStepAndResample(std::size_t environment_index);

    void UpdateEnvironmentFrame(std::size_t environment_index,
                                std::span<const float> base_quaternions);

    static float WrapToPi(float value);

    std::size_t environment_count_{0};
    LocomotionCommandConfig config_;
    bool configured_{false};
    bool step_resampling_enabled_{false};
    std::vector<std::mt19937> environment_rngs_;
    std::vector<float> commands_;
    std::vector<float> target_commands_;
    std::vector<float> world_commands_;
    std::vector<float> stop_time_;
    std::vector<float> pre_stop_commands_;
    std::vector<std::uint8_t> pre_stop_modes_;
    std::vector<float> heading_targets_;
    std::vector<float> heading_errors_;
    std::vector<float> time_left_;
    std::vector<std::uint32_t> steps_;
    std::vector<std::uint8_t> heading_environment_mask_;
    std::vector<std::uint8_t> standing_environment_mask_;
    std::vector<std::uint8_t> world_environment_mask_;
    std::vector<std::uint8_t> forward_environment_mask_;
    std::vector<std::uint8_t> run_environment_mask_;
    std::vector<std::uint8_t> turn_in_place_environment_mask_;
    std::vector<float> ranges_;
    std::vector<std::uint8_t> command_modes_;
};

} // namespace gobot
