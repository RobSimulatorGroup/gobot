/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/simulation/locomotion_command_runtime.hpp"

#include <algorithm>
#include <sstream>
#include <stdexcept>
#include <cmath>
#include <stdexcept>

#include <fmt/format.h>

namespace gobot {
namespace {

float ClampRatio(RealType value) {
    return static_cast<float>(std::clamp<RealType>(value, 0.0, 1.0));
}

std::array<float, 2> OrderedRange(const std::array<RealType, 2>& range) {
    const float first = static_cast<float>(range[0]);
    const float second = static_cast<float>(range[1]);
    return first <= second ? std::array<float, 2>{first, second}
                           : std::array<float, 2>{second, first};
}

} // namespace

LocomotionCommandRuntime::LocomotionCommandRuntime(std::size_t environment_count) {
    Allocate(environment_count);
}

void LocomotionCommandRuntime::Allocate(std::size_t environment_count) {
    environment_count_ = environment_count;
    commands_.assign(environment_count_ * kCommandDimension, 0.0f);
    target_commands_.assign(environment_count_ * kCommandDimension, 0.0f);
    world_commands_.assign(environment_count_ * kCommandDimension, 0.0f);
    stop_time_.assign(environment_count_, 0.0f);
    pre_stop_commands_.assign(environment_count_ * kCommandDimension, 0.0f);
    pre_stop_modes_.assign(environment_count_, 2);
    heading_targets_.assign(environment_count_, 0.0f);
    heading_errors_.assign(environment_count_, 0.0f);
    time_left_.assign(environment_count_, 0.0f);
    steps_.assign(environment_count_, 0);
    heading_environment_mask_.assign(environment_count_, 0);
    standing_environment_mask_.assign(environment_count_, 0);
    world_environment_mask_.assign(environment_count_, 0);
    forward_environment_mask_.assign(environment_count_, 0);
    run_environment_mask_.assign(environment_count_, 0);
    turn_in_place_environment_mask_.assign(environment_count_, 0);
    command_modes_.assign(environment_count_, 6);
    ranges_.assign(kRangeCount, 0.0f);
    SeedEnvironmentGenerators(config_.seed);
}

std::vector<std::string> LocomotionCommandRuntime::SaveRandomState() const {
    std::vector<std::string> states;
    states.reserve(environment_rngs_.size());
    for (const auto& generator : environment_rngs_) {
        std::ostringstream stream;
        stream << generator;
        states.push_back(stream.str());
    }
    return states;
}

void LocomotionCommandRuntime::RestoreRandomState(const std::vector<std::string>& states) {
    if (states.size() != environment_rngs_.size()) {
        throw std::invalid_argument("command RNG state must have one entry per environment");
    }
    auto generators = environment_rngs_;
    for (std::size_t index = 0; index < states.size(); ++index) {
        std::istringstream stream(states[index]);
        if (!(stream >> generators[index])) {
            throw std::invalid_argument("invalid command RNG state");
        }
    }
    environment_rngs_ = std::move(generators);
}

std::size_t LocomotionCommandRuntime::GetEnvironmentCount() const {
    return environment_count_;
}

void LocomotionCommandRuntime::Configure(const LocomotionCommandConfig& config) {
    RealType probability_sum = 0;
    for (const auto weight : config.mode_probabilities) {
        if (!std::isfinite(weight) || weight < 0) {
            throw std::invalid_argument("command probabilities must be finite and nonnegative");
        }
        probability_sum += weight;
    }
    if (probability_sum > 0 && std::abs(probability_sum - 1.0) > 1.e-6) {
        throw std::invalid_argument("command probabilities must sum to one");
    }
    if (config.minimum_forward_velocity <= 0 || config.minimum_moving_velocity <= 0) {
        throw std::invalid_argument("minimum command speeds must be positive");
    }
    if (!std::isfinite(config.turn_in_place_deadband) || config.turn_in_place_deadband < 0.0) {
        throw std::invalid_argument("turn_in_place_deadband must be finite and nonnegative");
    }
    if (!std::isfinite(config.low_speed_straight_environment_ratio) ||
        config.low_speed_straight_environment_ratio < 0.0 ||
        config.low_speed_straight_environment_ratio > 1.0) {
        throw std::invalid_argument(
                "low_speed_straight_environment_ratio must be finite and within [0, 1]");
    }
    if (!std::isfinite(config.low_speed_straight_speed_range[0]) ||
        !std::isfinite(config.low_speed_straight_speed_range[1]) ||
        config.low_speed_straight_speed_range[0] <= 0.0 ||
        config.low_speed_straight_speed_range[1] < config.low_speed_straight_speed_range[0]) {
        throw std::invalid_argument(
                "low_speed_straight_speed_range must satisfy 0 < min <= max");
    }
    config_ = config;
    config_.step_dt = std::max<RealType>(config.step_dt, 1.0e-9);
    const auto resampling_time = OrderedRange(config.resampling_time);
    config_.resampling_time = {
            std::max<RealType>(0.0, resampling_time[0]),
            std::max<RealType>(0.0, resampling_time[1])};
    config_.standing_environment_ratio = ClampRatio(config.standing_environment_ratio);
    config_.heading_environment_ratio = ClampRatio(config.heading_environment_ratio);
    config_.world_environment_ratio = ClampRatio(config.world_environment_ratio);
    config_.forward_environment_ratio = ClampRatio(config.forward_environment_ratio);
    config_.turn_in_place_environment_ratio = ClampRatio(config.turn_in_place_environment_ratio);
    config_.stand_exit_turn_in_place_probability =
            ClampRatio(config.stand_exit_turn_in_place_probability);
    SetStandExitRunSampling(config.stand_exit_run_probability,
                            config.stand_exit_run_velocity_x);
    SetLowSpeedStraightSampling(config.low_speed_straight_environment_ratio,
                                config.low_speed_straight_speed_range);
    SetLowSpeedSampling(config.low_speed_environment_ratio,
                        config.low_speed_mode_probabilities,
                        config.low_speed_straight_range,
                        config.low_speed_straight_backward_probability,
                        config.low_speed_turn_range,
                        config.low_speed_lateral_range,
                        config.low_speed_mixed_linear_velocity_x,
                        config.low_speed_mixed_linear_velocity_y,
                        config.low_speed_mixed_angular_velocity_z,
                        config.low_speed_min_magnitude);
    SetRunSampling(config.run_environment_ratio, config.run_velocity_x);
    config_.zero_small_xy_threshold = std::max<RealType>(0.0, config.zero_small_xy_threshold);

    SetVelocityRanges(config.linear_velocity_x,
                      config.linear_velocity_y,
                      config.angular_velocity_z);
    const auto heading = OrderedRange(config.heading);
    config_.heading = {heading[0], heading[1]};
    ranges_[HeadingMin] = heading[0];
    ranges_[HeadingMax] = heading[1];
    SeedEnvironmentGenerators(config.seed);
    configured_ = true;
}

void LocomotionCommandRuntime::SetRunSampling(
        RealType run_environment_ratio,
        const std::array<RealType, 2>& run_velocity_x) {
    config_.run_environment_ratio = ClampRatio(run_environment_ratio);
    const auto ordered = OrderedRange(run_velocity_x);
    config_.run_velocity_x = {
            std::max<RealType>(0.0, ordered[0]),
            std::max<RealType>(0.0, ordered[1])};
}

void LocomotionCommandRuntime::SetLowSpeedStraightSampling(
        RealType low_speed_straight_environment_ratio,
        const std::array<RealType, 2>& speed_range) {
    if (!std::isfinite(low_speed_straight_environment_ratio) ||
        low_speed_straight_environment_ratio < 0.0 ||
        low_speed_straight_environment_ratio > 1.0) {
        throw std::invalid_argument(
                "low_speed_straight_environment_ratio must be finite and within [0, 1]");
    }
    if (!std::isfinite(speed_range[0]) || !std::isfinite(speed_range[1]) ||
        speed_range[0] <= 0.0 || speed_range[1] < speed_range[0]) {
        throw std::invalid_argument(
                "low_speed_straight_speed_range must satisfy 0 < min <= max");
    }
    config_.low_speed_straight_environment_ratio =
            ClampRatio(low_speed_straight_environment_ratio);
    config_.low_speed_straight_speed_range = {speed_range[0], speed_range[1]};
}

void LocomotionCommandRuntime::SetLowSpeedSampling(
        RealType low_speed_environment_ratio,
        const std::array<RealType, 4>& mode_probabilities,
        const std::array<RealType, 2>& straight_range,
        RealType straight_backward_probability,
        const std::array<RealType, 2>& turn_range,
        const std::array<RealType, 2>& lateral_range,
        const std::array<RealType, 2>& mixed_linear_velocity_x,
        const std::array<RealType, 2>& mixed_linear_velocity_y,
        const std::array<RealType, 2>& mixed_angular_velocity_z,
        RealType min_magnitude) {
    if (!std::isfinite(low_speed_environment_ratio) ||
        low_speed_environment_ratio < 0.0 ||
        low_speed_environment_ratio > 1.0) {
        throw std::invalid_argument(
                "low_speed_environment_ratio must be finite and within [0, 1]");
    }
    RealType prob_sum = 0.0;
    for (const auto p : mode_probabilities) {
        if (!std::isfinite(p) || p < 0.0) {
            throw std::invalid_argument(
                    "low_speed_mode_probabilities must be finite and nonnegative");
        }
        prob_sum += p;
    }
    if (std::abs(prob_sum - 1.0) > 1.0e-6) {
        throw std::invalid_argument("low_speed_mode_probabilities must sum to one");
    }
    auto check_pos_range = [](const std::array<RealType, 2>& r, const char* name) {
        if (!std::isfinite(r[0]) || !std::isfinite(r[1]) || r[0] <= 0.0 || r[1] < r[0]) {
            throw std::invalid_argument(std::string(name) + " must satisfy 0 < min <= max");
        }
    };
    auto check_ordered_range = [](const std::array<RealType, 2>& r, const char* name) {
        if (!std::isfinite(r[0]) || !std::isfinite(r[1]) || r[1] < r[0]) {
            throw std::invalid_argument(std::string(name) + " must satisfy min <= max");
        }
    };
    check_pos_range(straight_range, "low_speed_straight_range");
    check_pos_range(turn_range, "low_speed_turn_range");
    check_pos_range(lateral_range, "low_speed_lateral_range");
    check_ordered_range(mixed_linear_velocity_x, "low_speed_mixed_linear_velocity_x");
    check_ordered_range(mixed_linear_velocity_y, "low_speed_mixed_linear_velocity_y");
    check_ordered_range(mixed_angular_velocity_z, "low_speed_mixed_angular_velocity_z");
    if (!std::isfinite(straight_backward_probability) ||
        straight_backward_probability < 0.0 ||
        straight_backward_probability > 1.0) {
        throw std::invalid_argument(
                "low_speed_straight_backward_probability must be finite and within [0, 1]");
    }
    if (!std::isfinite(min_magnitude) || min_magnitude < 0.0) {
        throw std::invalid_argument("low_speed_min_magnitude must be finite and nonnegative");
    }
    config_.low_speed_environment_ratio = ClampRatio(low_speed_environment_ratio);
    config_.low_speed_mode_probabilities = mode_probabilities;
    config_.low_speed_straight_range = straight_range;
    config_.low_speed_straight_backward_probability = ClampRatio(straight_backward_probability);
    config_.low_speed_turn_range = turn_range;
    config_.low_speed_lateral_range = lateral_range;
    config_.low_speed_mixed_linear_velocity_x = mixed_linear_velocity_x;
    config_.low_speed_mixed_linear_velocity_y = mixed_linear_velocity_y;
    config_.low_speed_mixed_angular_velocity_z = mixed_angular_velocity_z;
    config_.low_speed_min_magnitude = min_magnitude;
}

void LocomotionCommandRuntime::SetStandExitRunSampling(
        RealType stand_exit_run_probability,
        const std::array<RealType, 2>& velocity_x_range) {
    if (!std::isfinite(stand_exit_run_probability) ||
        stand_exit_run_probability < 0.0 ||
        stand_exit_run_probability > 1.0) {
        throw std::invalid_argument(
                "stand_exit_run_probability must be finite and within [0, 1]");
    }
    if (!std::isfinite(velocity_x_range[0]) ||
        !std::isfinite(velocity_x_range[1]) ||
        velocity_x_range[0] <= 0.0 ||
        velocity_x_range[1] < velocity_x_range[0]) {
        throw std::invalid_argument(
                "stand_exit_run_velocity_x must satisfy 0 < min <= max");
    }
    config_.stand_exit_run_probability = ClampRatio(stand_exit_run_probability);
    config_.stand_exit_run_velocity_x = velocity_x_range;
}

bool LocomotionCommandRuntime::IsConfigured() const {
    return configured_;
}

RealType LocomotionCommandRuntime::GetStepDt() const {
    return config_.step_dt;
}

void LocomotionCommandRuntime::SetVelocityRanges(
        const std::array<RealType, 2>& linear_velocity_x,
        const std::array<RealType, 2>& linear_velocity_y,
        const std::array<RealType, 2>& angular_velocity_z) {
    const auto x = OrderedRange(linear_velocity_x);
    const auto y = OrderedRange(linear_velocity_y);
    const auto yaw = OrderedRange(angular_velocity_z);
    config_.linear_velocity_x = {x[0], x[1]};
    config_.linear_velocity_y = {y[0], y[1]};
    config_.angular_velocity_z = {yaw[0], yaw[1]};
    if (ranges_.size() != kRangeCount) {
        ranges_.assign(kRangeCount, 0.0f);
    }
    ranges_[LinearVelocityXMin] = x[0];
    ranges_[LinearVelocityXMax] = x[1];
    ranges_[LinearVelocityYMin] = y[0];
    ranges_[LinearVelocityYMax] = y[1];
    ranges_[AngularVelocityZMin] = yaw[0];
    ranges_[AngularVelocityZMax] = yaw[1];
}

void LocomotionCommandRuntime::Reset(std::span<const std::size_t> environment_indices) {
    if (!configured_) {
        return;
    }
    for (const std::size_t environment_index : environment_indices) {
        RequireEnvironmentIndex(environment_index);
        Resample(environment_index, /*is_reset=*/true);
        time_left_[environment_index] = Uniform(
                environment_index,
                static_cast<float>(config_.resampling_time[0]),
                static_cast<float>(config_.resampling_time[1]));
    }
}

void LocomotionCommandRuntime::SetCommands(
        std::span<const std::size_t> environment_indices,
        std::span<const float> commands,
        std::span<const float> heading_targets,
        std::span<const float> time_left) {
    const std::size_t count = environment_indices.size();
    if (commands.size() != count * kCommandDimension) {
        throw std::invalid_argument("commands must contain len(environment_indices) * 3 values");
    }
    if (heading_targets.size() != count) {
        throw std::invalid_argument("heading_targets must contain len(environment_indices) values");
    }
    if (time_left.size() != count) {
        throw std::invalid_argument("time_left must contain len(environment_indices) values");
    }

    for (std::size_t row = 0; row < count; ++row) {
        const std::size_t environment_index = environment_indices[row];
        RequireEnvironmentIndex(environment_index);
        const std::size_t destination = environment_index * kCommandDimension;
        const std::size_t source = row * kCommandDimension;
        const bool previous_standing = standing_environment_mask_[environment_index] != 0;
        const std::array<float, kCommandDimension> previous_target{
                target_commands_[destination + 0],
                target_commands_[destination + 1],
                target_commands_[destination + 2]};
        const std::uint8_t previous_mode = command_modes_[environment_index];
        for (std::size_t axis = 0; axis < kCommandDimension; ++axis) {
            commands_[destination + axis] = commands[source + axis];
            target_commands_[destination + axis] = commands[source + axis];
            world_commands_[destination + axis] = commands[source + axis];
        }
        heading_targets_[environment_index] = heading_targets[row];
        heading_errors_[environment_index] = 0.0f;
        time_left_[environment_index] = time_left[row];
        heading_environment_mask_[environment_index] = config_.heading_command && !config_.external_commands ? 1 : 0;
        const bool zero_xy =
                std::abs(commands[source + 0]) <= 1.0e-6f &&
                std::abs(commands[source + 1]) <= 1.0e-6f;
        const bool zero_yaw = std::abs(commands[source + 2]) <= 1.0e-6f;
        standing_environment_mask_[environment_index] = (zero_xy && zero_yaw) ? 1 : 0;
        turn_in_place_environment_mask_[environment_index] = (zero_xy && !zero_yaw) ? 1 : 0;
        world_environment_mask_[environment_index] = 0;
        forward_environment_mask_[environment_index] = 0;
        run_environment_mask_[environment_index] = 0;
        UpdateTransitionState(
                environment_index,
                /*is_reset=*/false,
                previous_standing,
                previous_target,
                previous_mode);
    }
}

void LocomotionCommandRuntime::SetSteps(
        std::span<const std::size_t> environment_indices,
        std::span<const std::uint32_t> steps) {
    if (steps.size() != environment_indices.size()) {
        throw std::invalid_argument("steps must contain len(environment_indices) values");
    }
    for (std::size_t row = 0; row < environment_indices.size(); ++row) {
        const std::size_t environment_index = environment_indices[row];
        RequireEnvironmentIndex(environment_index);
        steps_[environment_index] = steps[row];
    }
}

void LocomotionCommandRuntime::SetStepResamplingEnabled(bool enabled) {
    step_resampling_enabled_ = enabled;
}

void LocomotionCommandRuntime::Advance(std::span<const float> base_quaternions,
                                       std::span<const std::uint8_t> reset_mask) {
    if (!configured_) {
        return;
    }
    if (base_quaternions.size() != environment_count_ * kQuaternionDimension) {
        throw std::invalid_argument("base_quaternions must contain environment_count * 4 values");
    }
    if (!reset_mask.empty() && reset_mask.size() != environment_count_) {
        throw std::invalid_argument("reset_mask must contain environment_count entries");
    }
    AdvanceStopTimers(reset_mask);
    if (step_resampling_enabled_) {
        for (std::size_t environment_index = 0; environment_index < environment_count_; ++environment_index) {
            if (reset_mask.empty() || !reset_mask[environment_index]) {
                AdvanceStepAndResample(environment_index);
            }
        }
    } else {
        AdvanceTimersAndResample(reset_mask);
    }
    UpdateFrames(base_quaternions);
}

void LocomotionCommandRuntime::UpdateFrames(std::span<const float> base_quaternions) {
    if (!configured_) {
        return;
    }
    if (base_quaternions.size() != environment_count_ * kQuaternionDimension) {
        throw std::invalid_argument("base_quaternions must contain environment_count * 4 values");
    }
    for (std::size_t environment_index = 0; environment_index < environment_count_; ++environment_index) {
        UpdateEnvironmentFrame(environment_index, base_quaternions);
    }
}

void LocomotionCommandRuntime::RequireEnvironmentIndex(std::size_t environment_index) const {
    if (environment_index >= environment_count_) {
        throw std::out_of_range(fmt::format(
                "environment index {} is out of range for {} environments",
                environment_index,
                environment_count_));
    }
}

void LocomotionCommandRuntime::SeedEnvironmentGenerators(std::uint64_t seed) {
    environment_rngs_.resize(environment_count_);
    for (std::size_t environment_index = 0; environment_index < environment_count_; ++environment_index) {
        const std::uint64_t index = static_cast<std::uint64_t>(environment_index);
        std::seed_seq sequence{
                static_cast<std::uint32_t>(seed),
                static_cast<std::uint32_t>(seed >> 32U),
                static_cast<std::uint32_t>(index),
                static_cast<std::uint32_t>(index >> 32U),
                0x6c6f636fU};
        environment_rngs_[environment_index].seed(sequence);
    }
}

float LocomotionCommandRuntime::Uniform(std::size_t environment_index, float lower, float upper) {
    RequireEnvironmentIndex(environment_index);
    if (upper < lower) {
        std::swap(lower, upper);
    }
    if (std::abs(upper - lower) <= 1.0e-9f) {
        return lower;
    }
    std::uniform_real_distribution<float> distribution(lower, upper);
    return distribution(environment_rngs_[environment_index]);
}

void LocomotionCommandRuntime::SampleTurnInPlace(std::size_t environment_index) {
    const std::size_t offset = environment_index * kCommandDimension;
    const float pos_max = std::max(0.0f, ranges_[AngularVelocityZMax]);
    const float neg_max = std::max(0.0f, -ranges_[AngularVelocityZMin]);
    commands_[offset + 0] = 0.0f;
    commands_[offset + 1] = 0.0f;
    if (pos_max <= 0.0f && neg_max <= 0.0f) {
        commands_[offset + 2] = 0.0f;
    } else {
        float sign = 1.0f;
        float max_mag = pos_max;
        if (pos_max > 0.0f && neg_max > 0.0f) {
            sign = Uniform(environment_index, 0.0f, 1.0f) < 0.5f ? -1.0f : 1.0f;
            max_mag = sign > 0.0f ? pos_max : neg_max;
        } else if (neg_max > 0.0f) {
            sign = -1.0f;
            max_mag = neg_max;
        }
        const float min_mag = std::min(static_cast<float>(config_.turn_in_place_deadband), max_mag);
        commands_[offset + 2] = sign * Uniform(environment_index, min_mag, max_mag);
    }
    for (std::size_t axis = 0; axis < kCommandDimension; ++axis) {
        world_commands_[offset + axis] = commands_[offset + axis];
    }
    heading_environment_mask_[environment_index] = 0;
    world_environment_mask_[environment_index] = 0;
    forward_environment_mask_[environment_index] = 0;
    run_environment_mask_[environment_index] = 0;
    turn_in_place_environment_mask_[environment_index] = 1;
}

void LocomotionCommandRuntime::SampleLowSpeedStraight(std::size_t environment_index) {
    const std::size_t offset = environment_index * kCommandDimension;
    const float pos_max = std::max(0.0f, ranges_[LinearVelocityXMax]);
    const float neg_max = std::max(0.0f, -ranges_[LinearVelocityXMin]);
    const float speed_low = std::max(0.0f, static_cast<float>(config_.low_speed_straight_speed_range[0]));
    const float speed_high = std::max(speed_low, static_cast<float>(config_.low_speed_straight_speed_range[1]));
    commands_[offset + 1] = 0.0f;
    commands_[offset + 2] = 0.0f;
    if (pos_max <= 0.0f && neg_max <= 0.0f) {
        commands_[offset + 0] = 0.0f;
    } else {
        float sign = 1.0f;
        float avail_max = pos_max;
        if (pos_max > 0.0f && neg_max > 0.0f) {
            sign = Uniform(environment_index, 0.0f, 1.0f) < 0.5f ? -1.0f : 1.0f;
            avail_max = sign > 0.0f ? pos_max : neg_max;
        } else if (neg_max > 0.0f) {
            sign = -1.0f;
            avail_max = neg_max;
        }
        const float hi = std::min(avail_max, speed_high);
        const float lo = std::min(hi, speed_low);
        commands_[offset + 0] = sign * Uniform(environment_index, lo, hi);
    }
    for (std::size_t axis = 0; axis < kCommandDimension; ++axis) {
        world_commands_[offset + axis] = commands_[offset + axis];
    }
    heading_environment_mask_[environment_index] = 0;
    world_environment_mask_[environment_index] = 0;
    forward_environment_mask_[environment_index] = 0;
    run_environment_mask_[environment_index] = 0;
    turn_in_place_environment_mask_[environment_index] = 0;
}

void LocomotionCommandRuntime::SampleLowSpeedModes(std::size_t environment_index) {
    const std::size_t offset = environment_index * kCommandDimension;
    const float draw = Uniform(environment_index, 0.0f, 1.0f);
    std::size_t mode = 3;
    RealType cumulative = 0.0;
    for (std::size_t idx = 0; idx < 4; ++idx) {
        cumulative += config_.low_speed_mode_probabilities[idx];
        if (draw < cumulative) {
            mode = idx;
            break;
        }
    }
    commands_[offset + 0] = 0.0f;
    commands_[offset + 1] = 0.0f;
    commands_[offset + 2] = 0.0f;

    auto sample_signed_axis = [&](std::size_t axis,
                                  float axis_min,
                                  float axis_max,
                                  const std::array<RealType, 2>& mag_range,
                                  float negative_prob) {
        const float pos_max = std::max(0.0f, axis_max);
        const float neg_max = std::max(0.0f, -axis_min);
        const float speed_low = std::max(0.0f, static_cast<float>(mag_range[0]));
        const float speed_high = std::max(speed_low, static_cast<float>(mag_range[1]));
        if (pos_max <= 0.0f && neg_max <= 0.0f) {
            commands_[offset + axis] = 0.0f;
            return;
        }
        float sign = 1.0f;
        float avail_max = pos_max;
        if (pos_max > 0.0f && neg_max > 0.0f) {
            sign = Uniform(environment_index, 0.0f, 1.0f) < negative_prob ? -1.0f : 1.0f;
            avail_max = sign > 0.0f ? pos_max : neg_max;
        } else if (neg_max > 0.0f) {
            sign = -1.0f;
            avail_max = neg_max;
        }
        const float hi = std::min(avail_max, speed_high);
        const float lo = std::min(hi, speed_low);
        commands_[offset + axis] = sign * Uniform(environment_index, lo, hi);
    };

    if (mode == 0) {
        sample_signed_axis(
                0,
                ranges_[LinearVelocityXMin],
                ranges_[LinearVelocityXMax],
                config_.low_speed_straight_range,
                static_cast<float>(config_.low_speed_straight_backward_probability));
    } else if (mode == 1) {
        sample_signed_axis(
                2,
                ranges_[AngularVelocityZMin],
                ranges_[AngularVelocityZMax],
                config_.low_speed_turn_range,
                0.5f);
    } else if (mode == 2) {
        sample_signed_axis(
                1,
                ranges_[LinearVelocityYMin],
                ranges_[LinearVelocityYMax],
                config_.low_speed_lateral_range,
                0.5f);
    } else {
        auto clamp_range = [](const std::array<RealType, 2>& box, float rmin, float rmax) {
            float lo = std::max(rmin, static_cast<float>(box[0]));
            float hi = std::min(rmax, static_cast<float>(box[1]));
            if (lo > hi) {
                lo = std::clamp(0.0f, rmin, rmax);
                hi = lo;
            }
            return std::array<float, 2>{lo, hi};
        };
        const auto bx = clamp_range(
                config_.low_speed_mixed_linear_velocity_x,
                ranges_[LinearVelocityXMin],
                ranges_[LinearVelocityXMax]);
        const auto by = clamp_range(
                config_.low_speed_mixed_linear_velocity_y,
                ranges_[LinearVelocityYMin],
                ranges_[LinearVelocityYMax]);
        const auto bw = clamp_range(
                config_.low_speed_mixed_angular_velocity_z,
                ranges_[AngularVelocityZMin],
                ranges_[AngularVelocityZMax]);
        float vx = Uniform(environment_index, bx[0], bx[1]);
        float vy = Uniform(environment_index, by[0], by[1]);
        float wz = Uniform(environment_index, bw[0], bw[1]);
        const float floor = static_cast<float>(config_.low_speed_min_magnitude);
        if (floor > 0.0f) {
            float mag = std::hypot(vx, vy) + std::abs(wz);
            if (mag < 1.0e-6f) {
                if (bx[1] > 0.0f) {
                    vx = std::min(floor, bx[1]);
                } else if (bx[0] < 0.0f) {
                    vx = -std::min(floor, -bx[0]);
                }
            } else if (mag < floor) {
                const float scale = floor / mag;
                vx = std::clamp(vx * scale, ranges_[LinearVelocityXMin], ranges_[LinearVelocityXMax]);
                vy = std::clamp(vy * scale, ranges_[LinearVelocityYMin], ranges_[LinearVelocityYMax]);
                wz = std::clamp(wz * scale, ranges_[AngularVelocityZMin], ranges_[AngularVelocityZMax]);
            }
        }
        commands_[offset + 0] = vx;
        commands_[offset + 1] = vy;
        commands_[offset + 2] = wz;
    }

    for (std::size_t axis = 0; axis < kCommandDimension; ++axis) {
        world_commands_[offset + axis] = commands_[offset + axis];
    }
    heading_environment_mask_[environment_index] = 0;
    world_environment_mask_[environment_index] = 0;
    forward_environment_mask_[environment_index] = 0;
    run_environment_mask_[environment_index] = 0;
    turn_in_place_environment_mask_[environment_index] = (mode == 1) ? 1 : 0;
}

void LocomotionCommandRuntime::SampleStandExitRun(std::size_t environment_index) {
    const std::size_t offset = environment_index * kCommandDimension;
    const float max_x = std::max(0.0f, ranges_[LinearVelocityXMax]);
    const float lo = static_cast<float>(config_.stand_exit_run_velocity_x[0]);
    const float hi = std::min(static_cast<float>(config_.stand_exit_run_velocity_x[1]), max_x);
    if (hi < lo) {
        return;
    }
    commands_[offset + 0] = Uniform(environment_index, lo, hi);
    commands_[offset + 1] = 0.0f;
    commands_[offset + 2] = 0.0f;
    for (std::size_t axis = 0; axis < kCommandDimension; ++axis) {
        world_commands_[offset + axis] = commands_[offset + axis];
    }
    heading_environment_mask_[environment_index] = 0;
    world_environment_mask_[environment_index] = 0;
    forward_environment_mask_[environment_index] = 0;
    run_environment_mask_[environment_index] = 1;
    turn_in_place_environment_mask_[environment_index] = 0;
}

void LocomotionCommandRuntime::UpdateTransitionState(
        std::size_t environment_index,
        bool is_reset,
        bool previous_standing,
        const std::array<float, kCommandDimension>& previous_target,
        std::uint8_t previous_mode) {
    const std::size_t offset = environment_index * kCommandDimension;
    const bool now_standing = standing_environment_mask_[environment_index] != 0;
    if (is_reset) {
        stop_time_[environment_index] = 0.0f;
        for (std::size_t axis = 0; axis < kCommandDimension; ++axis) {
            pre_stop_commands_[offset + axis] = 0.0f;
        }
        pre_stop_modes_[environment_index] = 2;
        return;
    }
    if (!previous_standing && now_standing) {
        for (std::size_t axis = 0; axis < kCommandDimension; ++axis) {
            pre_stop_commands_[offset + axis] = previous_target[axis];
        }
        pre_stop_modes_[environment_index] = previous_mode;
        stop_time_[environment_index] = 0.0f;
    } else if (!now_standing) {
        stop_time_[environment_index] = 0.0f;
    }
}

void LocomotionCommandRuntime::AdvanceStopTimers(std::span<const std::uint8_t> reset_mask) {
    const float dt = static_cast<float>(config_.step_dt);
    for (std::size_t environment_index = 0; environment_index < environment_count_; ++environment_index) {
        if (!reset_mask.empty() && reset_mask[environment_index]) {
            continue;
        }
        if (standing_environment_mask_[environment_index] != 0) {
            stop_time_[environment_index] += dt;
        } else {
            stop_time_[environment_index] = 0.0f;
        }
    }
}

void LocomotionCommandRuntime::Resample(std::size_t environment_index, bool is_reset) {
    const std::size_t offset = environment_index * kCommandDimension;
    const bool previous_standing = standing_environment_mask_[environment_index] != 0;
    const std::array<float, kCommandDimension> previous_target{
            target_commands_[offset + 0],
            target_commands_[offset + 1],
            target_commands_[offset + 2]};
    const std::uint8_t previous_mode = command_modes_[environment_index];
    // An external command belongs to the caller and survives episode resets.
    if (config_.external_commands) {
        command_modes_[environment_index] = 7;
        heading_environment_mask_[environment_index] = 0;
        world_environment_mask_[environment_index] = 0;
        forward_environment_mask_[environment_index] = 0;
        run_environment_mask_[environment_index] = 0;
        const bool zero_xy =
                std::abs(commands_[offset]) <= 1.0e-6f &&
                std::abs(commands_[offset + 1]) <= 1.0e-6f;
        const bool zero_yaw = std::abs(commands_[offset + 2]) <= 1.0e-6f;
        standing_environment_mask_[environment_index] = (zero_xy && zero_yaw) ? 1 : 0;
        turn_in_place_environment_mask_[environment_index] = (zero_xy && !zero_yaw) ? 1 : 0;
        for (std::size_t axis = 0; axis < kCommandDimension; ++axis) {
            target_commands_[offset + axis] = commands_[offset + axis];
        }
        UpdateTransitionState(environment_index, is_reset, previous_standing, previous_target, previous_mode);
        return;
    }
    command_modes_[environment_index] = 6;
    turn_in_place_environment_mask_[environment_index] = 0;
    RealType total = 0;
    for (const auto weight : config_.mode_probabilities) total += weight;
    if (config_.external_commands || total > 0) {
        std::size_t mode = 7;
        if (!config_.external_commands) {
            const float draw = Uniform(environment_index, 0.0f, 1.0f);
            RealType cumulative = 0;
            for (mode = 0; mode < 5; ++mode) {
                cumulative += config_.mode_probabilities[mode];
                if (draw < cumulative) break;
            }
        }
        command_modes_[environment_index] = static_cast<std::uint8_t>(mode);
        heading_environment_mask_[environment_index] = 0;
        world_environment_mask_[environment_index] = 0;
        standing_environment_mask_[environment_index] = mode == 2 ? 1 : 0;
        forward_environment_mask_[environment_index] = mode == 0 ? 1 : 0;
        run_environment_mask_[environment_index] = mode == 5 ? 1 : 0;
        turn_in_place_environment_mask_[environment_index] = mode == 1 ? 1 : 0;
        for (std::size_t axis = 0; axis < 3; ++axis) commands_[offset + axis] = 0;
        const float minimum = static_cast<float>(config_.minimum_moving_velocity);
        if (mode == 0) {
            const float low = static_cast<float>(config_.minimum_forward_velocity);
            commands_[offset] = Uniform(environment_index, low, std::max(low, ranges_[LinearVelocityXMax]));
        } else if (mode == 1 || mode == 4) {
            const std::size_t axis = mode == 1 ? 2 : 1;
            const float maximum = mode == 1 ? std::max(std::abs(ranges_[AngularVelocityZMin]), std::abs(ranges_[AngularVelocityZMax]))
                                           : std::max(std::abs(ranges_[LinearVelocityYMin]), std::abs(ranges_[LinearVelocityYMax]));
            const float sign = Uniform(environment_index, 0.0f, 1.0f) < 0.5f ? -1.0f : 1.0f;
            commands_[offset + axis] = sign * Uniform(environment_index, minimum, std::max(minimum, maximum));
        } else if (mode == 3) {
            commands_[offset] = -Uniform(environment_index, minimum, std::max(minimum, -ranges_[LinearVelocityXMin]));
        } else if (mode == 5) {
            commands_[offset] = Uniform(environment_index, static_cast<float>(config_.run_velocity_x[0]), static_cast<float>(config_.run_velocity_x[1]));
        }
        for (std::size_t axis = 0; axis < 3; ++axis) {
            world_commands_[offset + axis] = commands_[offset + axis];
            target_commands_[offset + axis] = commands_[offset + axis];
        }
        heading_targets_[environment_index] = heading_errors_[environment_index] = 0;
        UpdateTransitionState(environment_index, is_reset, previous_standing, previous_target, previous_mode);
        return;
    }
    commands_[offset + 0] = Uniform(
            environment_index, ranges_[LinearVelocityXMin], ranges_[LinearVelocityXMax]);
    commands_[offset + 1] = Uniform(
            environment_index, ranges_[LinearVelocityYMin], ranges_[LinearVelocityYMax]);
    commands_[offset + 2] = Uniform(
            environment_index, ranges_[AngularVelocityZMin], ranges_[AngularVelocityZMax]);

    const float zero_threshold = static_cast<float>(config_.zero_small_xy_threshold);
    if (zero_threshold > 0.0f &&
        std::hypot(commands_[offset + 0], commands_[offset + 1]) <= zero_threshold) {
        commands_[offset + 0] = 0.0f;
        commands_[offset + 1] = 0.0f;
    }

    heading_targets_[environment_index] = Uniform(
            environment_index, ranges_[HeadingMin], ranges_[HeadingMax]);
    heading_environment_mask_[environment_index] =
            config_.heading_command &&
                    Uniform(environment_index, 0.0f, 1.0f) <=
                            static_cast<float>(config_.heading_environment_ratio)
            ? 1
            : 0;
    standing_environment_mask_[environment_index] =
            Uniform(environment_index, 0.0f, 1.0f) <=
                    static_cast<float>(config_.standing_environment_ratio)
            ? 1
            : 0;
    world_environment_mask_[environment_index] =
            Uniform(environment_index, 0.0f, 1.0f) <=
                    static_cast<float>(config_.world_environment_ratio)
            ? 1
            : 0;
    for (std::size_t axis = 0; axis < kCommandDimension; ++axis) {
        world_commands_[offset + axis] = commands_[offset + axis];
    }
    forward_environment_mask_[environment_index] =
            Uniform(environment_index, 0.0f, 1.0f) <=
                    static_cast<float>(config_.forward_environment_ratio)
            ? 1
            : 0;
    if (forward_environment_mask_[environment_index] != 0) {
        commands_[offset + 0] = std::max(std::abs(commands_[offset + 0]), 0.3f);
        commands_[offset + 1] = 0.0f;
        commands_[offset + 2] = 0.0f;
        heading_environment_mask_[environment_index] = 0;
        world_environment_mask_[environment_index] = 0;
    }
    run_environment_mask_[environment_index] =
            Uniform(environment_index, 0.0f, 1.0f) <=
                    static_cast<float>(config_.run_environment_ratio)
            ? 1
            : 0;
    if (run_environment_mask_[environment_index] != 0) {
        heading_environment_mask_[environment_index] = 0;
        world_environment_mask_[environment_index] = 0;
        commands_[offset + 0] = Uniform(
                environment_index,
                static_cast<float>(config_.run_velocity_x[0]),
                static_cast<float>(config_.run_velocity_x[1]));
        commands_[offset + 1] = 0.0f;
        commands_[offset + 2] = 0.0f;
        for (std::size_t axis = 0; axis < kCommandDimension; ++axis) {
            world_commands_[offset + axis] = commands_[offset + axis];
        }
    }
    if (config_.turn_in_place_environment_ratio > 0.0) {
        const bool turn_draw =
                Uniform(environment_index, 0.0f, 1.0f) <=
                static_cast<float>(config_.turn_in_place_environment_ratio);
        if (turn_draw && standing_environment_mask_[environment_index] == 0) {
            SampleTurnInPlace(environment_index);
        }
    }
    if (!is_reset &&
        config_.stand_exit_turn_in_place_probability > 0.0 &&
        previous_standing &&
        standing_environment_mask_[environment_index] == 0) {
        if (Uniform(environment_index, 0.0f, 1.0f) <=
            static_cast<float>(config_.stand_exit_turn_in_place_probability)) {
            SampleTurnInPlace(environment_index);
        }
    }
    if (!is_reset &&
        config_.stand_exit_run_probability > 0.0 &&
        previous_standing &&
        standing_environment_mask_[environment_index] == 0 &&
        turn_in_place_environment_mask_[environment_index] == 0 &&
        ranges_[LinearVelocityXMax] >= static_cast<float>(config_.stand_exit_run_velocity_x[0])) {
        if (Uniform(environment_index, 0.0f, 1.0f) <=
            static_cast<float>(config_.stand_exit_run_probability)) {
            SampleStandExitRun(environment_index);
        }
    }
    if (config_.low_speed_straight_environment_ratio > 0.0 &&
        standing_environment_mask_[environment_index] == 0 &&
        forward_environment_mask_[environment_index] == 0 &&
        run_environment_mask_[environment_index] == 0 &&
        turn_in_place_environment_mask_[environment_index] == 0) {
        if (Uniform(environment_index, 0.0f, 1.0f) <=
            static_cast<float>(config_.low_speed_straight_environment_ratio)) {
            SampleLowSpeedStraight(environment_index);
        }
    }
    if (config_.low_speed_environment_ratio > 0.0 &&
        standing_environment_mask_[environment_index] == 0 &&
        forward_environment_mask_[environment_index] == 0 &&
        run_environment_mask_[environment_index] == 0 &&
        turn_in_place_environment_mask_[environment_index] == 0) {
        if (Uniform(environment_index, 0.0f, 1.0f) <=
            static_cast<float>(config_.low_speed_environment_ratio)) {
            SampleLowSpeedModes(environment_index);
        }
    }
    if (standing_environment_mask_[environment_index] != 0) {
        commands_[offset + 0] = 0.0f;
        commands_[offset + 1] = 0.0f;
        commands_[offset + 2] = 0.0f;
        world_commands_[offset + 0] = 0.0f;
        world_commands_[offset + 1] = 0.0f;
        world_commands_[offset + 2] = 0.0f;
        run_environment_mask_[environment_index] = 0;
        turn_in_place_environment_mask_[environment_index] = 0;
    }
    for (std::size_t axis = 0; axis < kCommandDimension; ++axis) {
        target_commands_[offset + axis] = commands_[offset + axis];
    }
    heading_errors_[environment_index] = 0.0f;
    UpdateTransitionState(environment_index, is_reset, previous_standing, previous_target, previous_mode);
}

float LocomotionCommandRuntime::WrapToPi(float value) {
    constexpr float pi = 3.14159265358979323846f;
    constexpr float two_pi = 2.0f * pi;
    value = std::fmod(value + pi, two_pi);
    if (value < 0.0f) {
        value += two_pi;
    }
    return value - pi;
}

void LocomotionCommandRuntime::AdvanceTimersAndResample(std::span<const std::uint8_t> reset_mask) {
    if (config_.external_commands) return;
    for (std::size_t environment_index = 0; environment_index < environment_count_; ++environment_index) {
        if (!reset_mask.empty() && reset_mask[environment_index]) continue;
        time_left_[environment_index] -= static_cast<float>(config_.step_dt);
        if (time_left_[environment_index] <= 0.0f) {
            Resample(environment_index);
            time_left_[environment_index] = Uniform(
                    environment_index,
                    static_cast<float>(config_.resampling_time[0]),
                    static_cast<float>(config_.resampling_time[1]));
        }
    }
}

void LocomotionCommandRuntime::AdvanceStepAndResample(std::size_t environment_index) {
    const auto interval_steps = std::max<std::uint32_t>(
            static_cast<std::uint32_t>(std::max<RealType>(
                    1.0,
                    std::round(config_.resampling_time[0] /
                               std::max<RealType>(config_.step_dt, 1.0e-9)))),
            1);
    const std::uint32_t step = steps_[environment_index];
    if (step > 0 && step % interval_steps == 0) {
        Resample(environment_index);
    }
    steps_[environment_index] = step + 1;
}

void LocomotionCommandRuntime::UpdateEnvironmentFrame(
        std::size_t environment_index,
        std::span<const float> base_quaternions) {
    const std::size_t command_offset = environment_index * kCommandDimension;
    const std::size_t quaternion_offset = environment_index * kQuaternionDimension;
    const float w = base_quaternions[quaternion_offset + 0];
    const float x = base_quaternions[quaternion_offset + 1];
    const float y = base_quaternions[quaternion_offset + 2];
    const float z = base_quaternions[quaternion_offset + 3];
    const float heading = std::atan2(2.0f * (w * z + x * y),
                                     1.0f - 2.0f * (y * y + z * z));

    if (config_.heading_command && heading_environment_mask_[environment_index] != 0) {
        const float error = WrapToPi(heading_targets_[environment_index] - heading);
        heading_errors_[environment_index] = error;
        commands_[command_offset + 2] = std::clamp(
                static_cast<float>(config_.heading_control_stiffness) * error,
                ranges_[AngularVelocityZMin],
                ranges_[AngularVelocityZMax]);
    }

    if (world_environment_mask_[environment_index] != 0) {
        const float velocity_x_world = world_commands_[command_offset + 0];
        const float velocity_y_world = world_commands_[command_offset + 1];
        const float cosine = std::cos(heading);
        const float sine = std::sin(heading);
        commands_[command_offset + 0] = cosine * velocity_x_world + sine * velocity_y_world;
        commands_[command_offset + 1] = -sine * velocity_x_world + cosine * velocity_y_world;
    }

    if (standing_environment_mask_[environment_index] != 0) {
        for (std::size_t axis = 0; axis < kCommandDimension; ++axis) {
            commands_[command_offset + axis] = 0.0f;
            world_commands_[command_offset + axis] = 0.0f;
        }
    }
    for (std::size_t axis = 0; axis < kCommandDimension; ++axis) {
        target_commands_[command_offset + axis] = commands_[command_offset + axis];
    }
}

std::span<float> LocomotionCommandRuntime::Commands() { return commands_; }
std::span<const float> LocomotionCommandRuntime::Commands() const { return commands_; }
std::span<float> LocomotionCommandRuntime::TargetCommands() { return target_commands_; }
std::span<const float> LocomotionCommandRuntime::TargetCommands() const { return target_commands_; }
std::span<float> LocomotionCommandRuntime::WorldCommands() { return world_commands_; }
std::span<const float> LocomotionCommandRuntime::WorldCommands() const { return world_commands_; }
std::span<float> LocomotionCommandRuntime::StopTime() { return stop_time_; }
std::span<const float> LocomotionCommandRuntime::StopTime() const { return stop_time_; }
std::span<float> LocomotionCommandRuntime::PreStopCommands() { return pre_stop_commands_; }
std::span<const float> LocomotionCommandRuntime::PreStopCommands() const { return pre_stop_commands_; }
std::span<std::uint8_t> LocomotionCommandRuntime::PreStopModes() { return pre_stop_modes_; }
std::span<const std::uint8_t> LocomotionCommandRuntime::PreStopModes() const { return pre_stop_modes_; }
std::span<float> LocomotionCommandRuntime::HeadingTargets() { return heading_targets_; }
std::span<const float> LocomotionCommandRuntime::HeadingTargets() const { return heading_targets_; }
std::span<float> LocomotionCommandRuntime::HeadingErrors() { return heading_errors_; }
std::span<const float> LocomotionCommandRuntime::HeadingErrors() const { return heading_errors_; }
std::span<float> LocomotionCommandRuntime::TimeLeft() { return time_left_; }
std::span<const float> LocomotionCommandRuntime::TimeLeft() const { return time_left_; }
std::span<std::uint32_t> LocomotionCommandRuntime::Steps() { return steps_; }
std::span<const std::uint32_t> LocomotionCommandRuntime::Steps() const { return steps_; }
std::span<std::uint8_t> LocomotionCommandRuntime::HeadingEnvironmentMask() {
    return heading_environment_mask_;
}
std::span<const std::uint8_t> LocomotionCommandRuntime::HeadingEnvironmentMask() const {
    return heading_environment_mask_;
}
std::span<std::uint8_t> LocomotionCommandRuntime::StandingEnvironmentMask() {
    return standing_environment_mask_;
}
std::span<const std::uint8_t> LocomotionCommandRuntime::StandingEnvironmentMask() const {
    return standing_environment_mask_;
}
std::span<std::uint8_t> LocomotionCommandRuntime::WorldEnvironmentMask() {
    return world_environment_mask_;
}
std::span<const std::uint8_t> LocomotionCommandRuntime::WorldEnvironmentMask() const {
    return world_environment_mask_;
}
std::span<std::uint8_t> LocomotionCommandRuntime::ForwardEnvironmentMask() {
    return forward_environment_mask_;
}
std::span<const std::uint8_t> LocomotionCommandRuntime::ForwardEnvironmentMask() const {
    return forward_environment_mask_;
}
std::span<std::uint8_t> LocomotionCommandRuntime::RunEnvironmentMask() {
    return run_environment_mask_;
}
std::span<const std::uint8_t> LocomotionCommandRuntime::RunEnvironmentMask() const {
    return run_environment_mask_;
}
std::span<std::uint8_t> LocomotionCommandRuntime::TurnInPlaceEnvironmentMask() {
    return turn_in_place_environment_mask_;
}
std::span<const std::uint8_t> LocomotionCommandRuntime::TurnInPlaceEnvironmentMask() const {
    return turn_in_place_environment_mask_;
}
std::span<float> LocomotionCommandRuntime::Ranges() { return ranges_; }
std::span<const float> LocomotionCommandRuntime::Ranges() const { return ranges_; }

std::span<std::uint8_t> LocomotionCommandRuntime::CommandModes() { return command_modes_; }
std::span<const std::uint8_t> LocomotionCommandRuntime::CommandModes() const { return command_modes_; }

} // namespace gobot
