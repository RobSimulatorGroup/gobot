#include <array>
#include <cstddef>
#include <vector>

#include <gtest/gtest.h>

#include "gobot/simulation/locomotion_command_runtime.hpp"

namespace gobot {
namespace {

LocomotionCommandConfig DeterministicCommandConfig(std::uint64_t seed) {
    LocomotionCommandConfig config;
    config.seed = seed;
    config.resampling_time = {1.0, 2.0};
    config.linear_velocity_x = {-1.0, 1.0};
    config.linear_velocity_y = {-0.5, 0.5};
    config.angular_velocity_z = {-0.75, 0.75};
    config.heading = {-3.0, 3.0};
    config.standing_environment_ratio = 0.0;
    config.heading_environment_ratio = 0.0;
    config.world_environment_ratio = 0.0;
    config.forward_environment_ratio = 0.0;
    config.heading_command = false;
    return config;
}

std::array<float, 3> CommandForEnvironment(const LocomotionCommandRuntime& runtime,
                                           std::size_t environment_index) {
    const std::span<const float> commands = runtime.Commands();
    const std::size_t offset = environment_index * LocomotionCommandRuntime::kCommandDimension;
    return {commands[offset + 0], commands[offset + 1], commands[offset + 2]};
}

TEST(TestLocomotionCommandRuntime, FreshResetKeepsItsCommandTimer) {
    LocomotionCommandRuntime runtime(2);
    auto config = DeterministicCommandConfig(17);
    config.resampling_time = {1.0, 1.0};
    runtime.Configure(config);
    runtime.Reset(std::array<std::size_t, 2>{0, 1});
    const std::array<float, 8> rotations{1., 0., 0., 0., 1., 0., 0., 0.};
    runtime.Advance(rotations, std::array<std::uint8_t, 2>{1, 0});
    EXPECT_FLOAT_EQ(runtime.TimeLeft()[0], 1.0f);
    EXPECT_NEAR(runtime.TimeLeft()[1], 1.0 - config.step_dt, 1.e-6);
    runtime.Advance(rotations, std::array<std::uint8_t, 2>{0, 1});
    EXPECT_NEAR(runtime.TimeLeft()[0], 1.0 - config.step_dt, 1.e-6);
    EXPECT_NEAR(runtime.TimeLeft()[1], 1.0 - config.step_dt, 1.e-6);
    EXPECT_THROW(runtime.Advance(rotations, std::array<std::uint8_t, 1>{1}), std::invalid_argument);
}

TEST(TestLocomotionCommandRuntime, EnvZeroSequenceDoesNotDependOnBatchSize) {
    LocomotionCommandRuntime single_environment(1);
    LocomotionCommandRuntime batch(8);
    const LocomotionCommandConfig config = DeterministicCommandConfig(1234);
    single_environment.Configure(config);
    batch.Configure(config);

    const std::array<std::size_t, 1> env_zero{0};
    single_environment.Reset(env_zero);
    batch.Reset(env_zero);

    EXPECT_EQ(CommandForEnvironment(single_environment, 0), CommandForEnvironment(batch, 0));
    EXPECT_FLOAT_EQ(single_environment.HeadingTargets()[0], batch.HeadingTargets()[0]);
    EXPECT_FLOAT_EQ(single_environment.TimeLeft()[0], batch.TimeLeft()[0]);
}

TEST(TestLocomotionCommandRuntime, PartialResetsUseIndependentEnvironmentRandomStreams) {
    LocomotionCommandRuntime reference(2);
    LocomotionCommandRuntime interleaved(2);
    const LocomotionCommandConfig config = DeterministicCommandConfig(42);
    reference.Configure(config);
    interleaved.Configure(config);

    const std::array<std::size_t, 1> env_zero{0};
    const std::array<std::size_t, 1> env_one{1};
    reference.Reset(env_zero);
    interleaved.Reset(env_zero);
    for (int reset = 0; reset < 32; ++reset) {
        interleaved.Reset(env_one);
    }

    reference.Reset(env_zero);
    interleaved.Reset(env_zero);
    EXPECT_EQ(CommandForEnvironment(reference, 0), CommandForEnvironment(interleaved, 0));
    EXPECT_FLOAT_EQ(reference.HeadingTargets()[0], interleaved.HeadingTargets()[0]);
    EXPECT_FLOAT_EQ(reference.TimeLeft()[0], interleaved.TimeLeft()[0]);
}

TEST(TestLocomotionCommandRuntime, ConvertsWorldVelocityIntoBodyFrame) {
    LocomotionCommandRuntime runtime(1);
    LocomotionCommandConfig config;
    config.linear_velocity_x = {1.0, 1.0};
    config.linear_velocity_y = {0.0, 0.0};
    config.angular_velocity_z = {0.0, 0.0};
    config.heading_command = false;
    config.standing_environment_ratio = 0.0;
    config.heading_environment_ratio = 0.0;
    config.world_environment_ratio = 1.0;
    config.forward_environment_ratio = 0.0;
    runtime.Configure(config);
    runtime.Reset(std::array<std::size_t, 1>{0});

    constexpr float half_sqrt_two = 0.7071067811865475f;
    const std::array<float, 4> yaw_ninety_degrees{
            half_sqrt_two, 0.0f, 0.0f, half_sqrt_two};
    runtime.UpdateFrames(yaw_ninety_degrees);

    const auto command = CommandForEnvironment(runtime, 0);
    EXPECT_NEAR(command[0], 0.0f, 1.0e-6f);
    EXPECT_NEAR(command[1], -1.0f, 1.0e-6f);
    EXPECT_FLOAT_EQ(command[2], 0.0f);
}

TEST(TestLocomotionCommandRuntime, AppliesHeadingFeedbackWithinYawLimits) {
    LocomotionCommandRuntime runtime(1);
    LocomotionCommandConfig config;
    config.linear_velocity_x = {0.5, 0.5};
    config.linear_velocity_y = {0.0, 0.0};
    config.angular_velocity_z = {-0.6, 0.6};
    config.heading = {1.5707963267948966, 1.5707963267948966};
    config.heading_command = true;
    config.heading_control_stiffness = 1.0;
    config.standing_environment_ratio = 0.0;
    config.heading_environment_ratio = 1.0;
    config.world_environment_ratio = 0.0;
    config.forward_environment_ratio = 0.0;
    runtime.Configure(config);
    runtime.Reset(std::array<std::size_t, 1>{0});

    runtime.UpdateFrames(std::array<float, 4>{1.0f, 0.0f, 0.0f, 0.0f});

    const auto command = CommandForEnvironment(runtime, 0);
    EXPECT_FLOAT_EQ(command[2], 0.6f);
    EXPECT_NEAR(runtime.HeadingErrors()[0], 1.5707963f, 1.0e-6f);
}

TEST(TestLocomotionCommandRuntime, RunSamplingProducesPureForwardCommands) {
    LocomotionCommandRuntime runtime(64);
    LocomotionCommandConfig config = DeterministicCommandConfig(73);
    config.heading_environment_ratio = 1.0;
    config.world_environment_ratio = 1.0;
    config.forward_environment_ratio = 1.0;
    config.run_environment_ratio = 1.0;
    config.run_velocity_x = {1.8, 2.2};
    runtime.Configure(config);

    std::vector<std::size_t> env_ids(64);
    for (std::size_t index = 0; index < env_ids.size(); ++index) {
        env_ids[index] = index;
    }
    runtime.Reset(env_ids);
    std::vector<float> identity_quaternions(64 * 4, 0.0f);
    for (std::size_t index = 0; index < 64; ++index) {
        identity_quaternions[index * 4] = 1.0f;
    }
    runtime.UpdateFrames(identity_quaternions);

    for (std::size_t index = 0; index < 64; ++index) {
        const auto command = CommandForEnvironment(runtime, index);
        EXPECT_GE(command[0], 1.8f);
        EXPECT_LE(command[0], 2.2f);
        EXPECT_FLOAT_EQ(command[1], 0.0f);
        EXPECT_FLOAT_EQ(command[2], 0.0f);
        EXPECT_EQ(runtime.RunEnvironmentMask()[index], 1);
        EXPECT_EQ(runtime.HeadingEnvironmentMask()[index], 0);
        EXPECT_EQ(runtime.WorldEnvironmentMask()[index], 0);
    }
}

TEST(TestLocomotionCommandRuntime, PureForwardOverridesHeadingAndWorld) {
    LocomotionCommandRuntime runtime(1);
    auto config = DeterministicCommandConfig(42);
    config.forward_environment_ratio = 1.0;
    config.heading_environment_ratio = config.world_environment_ratio = 1.0;
    config.heading_command = true;
    config.heading = {1.0, 1.0};
    runtime.Configure(config);
    runtime.Reset(std::array<std::size_t, 1>{0});
    runtime.UpdateFrames(std::array<float, 4>{0.70710678f, 0.f, 0.f, 0.70710678f});
    auto command = CommandForEnvironment(runtime, 0);
    EXPECT_GE(command[0], 0.3f);
    EXPECT_EQ(command[1], 0.f); EXPECT_EQ(command[2], 0.f);
    EXPECT_EQ(runtime.HeadingEnvironmentMask()[0], 0);
    EXPECT_EQ(runtime.WorldEnvironmentMask()[0], 0);
}

TEST(TestLocomotionCommandRuntime, CategoricalCommandsAndExternalAuthority) {
    LocomotionCommandRuntime runtime(1);
    auto config = DeterministicCommandConfig(42);
    config.heading_command = true;
    config.mode_probabilities = {0., 0., 0., 1., 0., 0.};
    runtime.Configure(config); runtime.Reset(std::array<std::size_t, 1>{0});
    runtime.UpdateFrames(std::array<float, 4>{1., 0., 0., 0.});
    EXPECT_LT(runtime.Commands()[0], 0.f);
    EXPECT_EQ(runtime.Commands()[1], 0.f); EXPECT_EQ(runtime.Commands()[2], 0.f);
    EXPECT_EQ(runtime.CommandModes()[0], 3);
    config.external_commands = true; config.resampling_time = {0., 0.};
    runtime.Configure(config); runtime.Reset(std::array<std::size_t, 1>{0});
    runtime.SetCommands(std::array<std::size_t,1>{0}, std::array<float,3>{.2f,.1f,.3f},
                        std::array<float,1>{2.f}, std::array<float,1>{0.f});
    runtime.Advance(std::array<float,4>{1.,0.,0.,0.});
    EXPECT_EQ(CommandForEnvironment(runtime,0), (std::array<float,3>{.2f,.1f,.3f}));
    runtime.Reset(std::array<std::size_t, 1>{0});
    runtime.Advance(std::array<float,4>{0.70710678f,0.,0.,0.70710678f});
    EXPECT_EQ(CommandForEnvironment(runtime,0), (std::array<float,3>{.2f,.1f,.3f}));
    EXPECT_EQ(runtime.CommandModes()[0], 7);
    config.mode_probabilities = {1.,1.,0.,0.,0.,0.};
    EXPECT_THROW(runtime.Configure(config), std::invalid_argument);
}

TEST(TestLocomotionCommandRuntime, RandomStateRestoresNextCommands) {
    LocomotionCommandRuntime runtime(2);
    runtime.Configure(DeterministicCommandConfig(73));
    const std::array<std::size_t, 2> ids{0, 1};
    runtime.Reset(ids);
    const auto checkpoint = runtime.SaveRandomState();
    runtime.Reset(ids);
    const auto first = CommandForEnvironment(runtime, 0);
    const auto second = CommandForEnvironment(runtime, 1);
    runtime.RestoreRandomState(checkpoint);
    runtime.Reset(ids);
    EXPECT_EQ(CommandForEnvironment(runtime, 0), first);
    EXPECT_EQ(CommandForEnvironment(runtime, 1), second);
    EXPECT_THROW(runtime.RestoreRandomState({"broken", "broken"}), std::invalid_argument);
}

TEST(TestLocomotionCommandRuntime, StandExitPureTurnOnlyTriggersOnNonResetStandExit) {
    constexpr std::size_t kEnvs = 256;
    LocomotionCommandRuntime runtime(kEnvs);
    LocomotionCommandConfig config = DeterministicCommandConfig(101);
    config.step_dt = 0.02;
    config.resampling_time = {0.02, 0.02};
    config.standing_environment_ratio = 0.2;
    config.forward_environment_ratio = 0.2;
    config.heading_environment_ratio = 0.0;
    config.stand_exit_turn_in_place_probability = 1.0;
    config.turn_in_place_deadband = 0.25;
    config.angular_velocity_z = {-0.8, 0.8};
    runtime.Configure(config);

    std::vector<std::size_t> all_ids(kEnvs);
    std::vector<float> quats(kEnvs * 4, 0.0f);
    for (std::size_t i = 0; i < kEnvs; ++i) {
        all_ids[i] = i;
        quats[i * 4] = 1.0f;
    }

    // Episode resets must NOT trigger stand-exit pure turn-in-place.
    runtime.Reset(all_ids);
    for (std::size_t i = 0; i < kEnvs; ++i) {
        EXPECT_EQ(runtime.TurnInPlaceEnvironmentMask()[i], 0);
    }

    // Force all envs into standing via SetCommands, then let timer resample mid-episode.
    std::vector<float> zeros(kEnvs * 3, 0.0f);
    std::vector<float> zero_heading(kEnvs, 0.0f);
    std::vector<float> tiny_time(kEnvs, 0.01f);
    runtime.SetCommands(all_ids, zeros, zero_heading, tiny_time);
    runtime.Advance(quats);

    int left_turns = 0;
    int right_turns = 0;
    for (std::size_t i = 0; i < kEnvs; ++i) {
        if (runtime.StandingEnvironmentMask()[i] != 0) {
            EXPECT_EQ(runtime.TurnInPlaceEnvironmentMask()[i], 0);
            continue;
        }
        EXPECT_EQ(runtime.TurnInPlaceEnvironmentMask()[i], 1);
        const auto cmd = CommandForEnvironment(runtime, i);
        EXPECT_FLOAT_EQ(cmd[0], 0.0f);
        EXPECT_FLOAT_EQ(cmd[1], 0.0f);
        EXPECT_GE(std::abs(cmd[2]), 0.25f - 1.0e-5f);
        EXPECT_LE(std::abs(cmd[2]), 0.8f + 1.0e-5f);
        if (cmd[2] > 0.0f) {
            ++left_turns;
        } else {
            ++right_turns;
        }
    }
    EXPECT_GT(left_turns, 50);
    EXPECT_GT(right_turns, 50);

    // Subsequent resamples from moving envs preserve mixed curve turns.
    int curve_turns = 0;
    for (int step = 0; step < 5; ++step) {
        runtime.Advance(quats);
        for (std::size_t i = 0; i < kEnvs; ++i) {
            const auto cmd = CommandForEnvironment(runtime, i);
            if (std::hypot(cmd[0], cmd[1]) > 0.05f && std::abs(cmd[2]) > 0.05f) {
                ++curve_turns;
            }
        }
    }
    EXPECT_GT(curve_turns, 100);
}

TEST(TestLocomotionCommandRuntime, RepeatedSetCommandIsIdempotentAndPartialResetIsIsolated) {
    LocomotionCommandRuntime runtime(2);
    LocomotionCommandConfig config = DeterministicCommandConfig(55);
    config.external_commands = true;
    config.step_dt = 0.02;
    runtime.Configure(config);

    const std::array<std::size_t, 2> both{0, 1};
    const std::array<float, 8> quats{1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f};
    runtime.Reset(both);

    const std::array<float, 6> walk_cmds{0.6f, 0.0f, 0.1f, 0.4f, -0.2f, 0.0f};
    const std::array<float, 2> zero2{0.f, 0.f};
    runtime.SetCommands(both, walk_cmds, zero2, zero2);
    runtime.Advance(quats);
    EXPECT_FLOAT_EQ(runtime.StopTime()[0], 0.0f);
    EXPECT_FLOAT_EQ(runtime.StopTime()[1], 0.0f);

    // Transition both envs to zero command, then repeat SetCommands(zero) every step.
    const std::array<float, 6> zero_cmds{0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int step = 1; step <= 4; ++step) {
        runtime.SetCommands(both, zero_cmds, zero2, zero2);
        runtime.Advance(quats);
        EXPECT_NEAR(runtime.StopTime()[0], 0.02f * step, 1.0e-5f);
        EXPECT_NEAR(runtime.StopTime()[1], 0.02f * step, 1.0e-5f);
        EXPECT_FLOAT_EQ(runtime.PreStopCommands()[0], 0.6f);
        EXPECT_FLOAT_EQ(runtime.PreStopCommands()[2], 0.1f);
        EXPECT_FLOAT_EQ(runtime.PreStopCommands()[3], 0.4f);
        EXPECT_FLOAT_EQ(runtime.PreStopCommands()[4], -0.2f);
    }

    // Partial reset of env 0 clears env 0 stop state without disturbing env 1.
    runtime.Reset(std::array<std::size_t, 1>{0});
    EXPECT_FLOAT_EQ(runtime.StopTime()[0], 0.0f);
    EXPECT_FLOAT_EQ(runtime.PreStopCommands()[0], 0.0f);
    EXPECT_NEAR(runtime.StopTime()[1], 0.08f, 1.0e-5f);
    EXPECT_FLOAT_EQ(runtime.PreStopCommands()[3], 0.4f);
    EXPECT_FLOAT_EQ(runtime.PreStopCommands()[4], -0.2f);
}

} // namespace
} // namespace gobot
