#include <gtest/gtest.h>

#include <array>
#include <limits>

#include <gobot/physics/joint_controller.hpp>
#include <gobot/physics/physics_types.hpp>

TEST(TestJointController, position_control_computes_pd_effort) {
    gobot::JointController controller({10.0, 2.0, 0.0, 0.0});

    gobot::JointControllerState state;
    state.position = 0.25;
    state.velocity = 0.5;

    gobot::JointControllerCommand command;
    command.mode = gobot::PhysicsJointControlMode::Position;
    command.target_position = 1.0;

    gobot::JointControllerLimits limits;

    EXPECT_NEAR(controller.ComputeEffort(state, command, limits, 0.01), 6.5, CMP_EPSILON);
}

TEST(TestJointController, velocity_control_computes_damping_effort) {
    gobot::JointController controller({0.0, 4.0, 0.0, 0.0});

    gobot::JointControllerState state;
    state.velocity = -0.5;

    gobot::JointControllerCommand command;
    command.mode = gobot::PhysicsJointControlMode::Velocity;
    command.target_velocity = 1.5;

    EXPECT_NEAR(controller.ComputeEffort(state, command, {}, 0.01), 8.0, CMP_EPSILON);
}

TEST(TestJointController, effort_control_passes_through_target_effort) {
    gobot::JointController controller({100.0, 10.0, 5.0, 1.0});

    gobot::JointControllerState state;
    state.position = 100.0;
    state.velocity = 100.0;

    gobot::JointControllerCommand command;
    command.mode = gobot::PhysicsJointControlMode::Effort;
    command.target_position = -100.0;
    command.target_velocity = -100.0;
    command.target_effort = 2.5;

    EXPECT_DOUBLE_EQ(controller.ComputeEffort(state, command, {}, 0.01), 2.5);
}

TEST(TestJointController, passive_control_outputs_zero_effort) {
    gobot::JointController controller({100.0, 10.0, 5.0, 1.0});

    gobot::JointControllerCommand command;
    command.mode = gobot::PhysicsJointControlMode::Passive;
    command.target_effort = 10.0;

    EXPECT_DOUBLE_EQ(controller.ComputeEffort({}, command, {}, 0.01), 0.0);
}

TEST(TestJointController, effort_is_saturated_when_limit_is_positive) {
    gobot::JointController controller({100.0, 0.0, 0.0, 0.0});

    gobot::JointControllerCommand command;
    command.mode = gobot::PhysicsJointControlMode::Position;
    command.target_position = 10.0;

    gobot::JointControllerLimits limits;
    limits.effort_limit = 3.0;

    EXPECT_DOUBLE_EQ(controller.ComputeEffort({}, command, limits, 0.01), 3.0);

    command.target_position = -10.0;
    EXPECT_DOUBLE_EQ(controller.ComputeEffort({}, command, limits, 0.01), -3.0);
}

TEST(TestJointController, integral_error_is_clamped_and_resettable) {
    gobot::JointController controller({0.0, 0.0, 5.0, 0.2});

    gobot::JointControllerCommand command;
    command.mode = gobot::PhysicsJointControlMode::Position;
    command.target_position = 1.0;

    EXPECT_NEAR(controller.ComputeEffort({}, command, {}, 1.0), 1.0, CMP_EPSILON);
    EXPECT_NEAR(controller.GetIntegralError(), 0.2, CMP_EPSILON);

    EXPECT_NEAR(controller.ComputeEffort({}, command, {}, 1.0), 1.0, CMP_EPSILON);
    EXPECT_NEAR(controller.GetIntegralError(), 0.2, CMP_EPSILON);

    controller.Reset();
    EXPECT_DOUBLE_EQ(controller.GetIntegralError(), 0.0);
}

TEST(TestJointController, actuator_model_delays_and_filters_commands_with_telemetry) {
    gobot::JointController controller;
    gobot::JointActuatorModel model;
    model.command_delay_steps = 2;
    model.command_deadband = 0.2;
    model.command_slew_rate = 1.0;
    controller.SetActuatorModel(model);

    gobot::JointControllerState state;
    state.position = 0.1;
    gobot::JointControllerCommand command;
    command.mode = gobot::PhysicsJointControlMode::Position;
    command.target_position = 1.0;

    gobot::JointControllerCommand processed =
            controller.ProcessCommand(state, command, 0.1);
    EXPECT_DOUBLE_EQ(processed.target_position, state.position);
    EXPECT_TRUE(controller.GetTelemetry().delayed);

    command.target_position = 2.0;
    processed = controller.ProcessCommand(state, command, 0.1);
    EXPECT_DOUBLE_EQ(processed.target_position, state.position);

    command.target_position = 3.0;
    processed = controller.ProcessCommand(state, command, 0.1);
    EXPECT_NEAR(processed.target_position, 0.2, CMP_EPSILON);
    EXPECT_TRUE(controller.GetTelemetry().rate_limited);
    EXPECT_DOUBLE_EQ(controller.GetTelemetry().commanded_target, 3.0);
    EXPECT_NEAR(controller.GetTelemetry().applied_target, 0.2, CMP_EPSILON);

    controller.Reset();
    model.command_delay_steps = 0;
    model.command_slew_rate = 0.0;
    controller.SetActuatorModel(model);
    command.target_position = 0.15;
    processed = controller.ProcessCommand(state, command, 0.1);
    EXPECT_DOUBLE_EQ(processed.target_position, state.position);
    EXPECT_TRUE(controller.GetTelemetry().deadband_applied);
}

TEST(TestJointController, actuator_effort_envelope_and_runtime_state_are_replayable) {
    gobot::JointController controller;
    gobot::JointActuatorModel model;
    model.command_delay_steps = 1;
    model.strength_scale = 0.5;
    model.motor_velocity_limit = 10.0;
    model.motor_stall_effort = 8.0;
    controller.SetActuatorModel(model);

    gobot::JointControllerState state;
    state.velocity = 5.0;
    gobot::JointControllerLimits limits;
    limits.effort_limit = 100.0;
    EXPECT_DOUBLE_EQ(controller.ApplyEffortEnvelope(20.0, state, limits), 4.0);
    EXPECT_DOUBLE_EQ(controller.GetStrengthScaleAtVelocity(state.velocity), 0.25);
    EXPECT_TRUE(controller.GetTelemetry().effort_saturated);

    gobot::JointControllerCommand command;
    command.mode = gobot::PhysicsJointControlMode::Effort;
    command.target_effort = 3.0;
    controller.ProcessCommand({}, command, 0.01);
    const gobot::JointControllerRuntimeState checkpoint =
            controller.CaptureRuntimeState();

    gobot::JointController restored;
    restored.SetActuatorModel(model);
    restored.RestoreRuntimeState(checkpoint);
    const gobot::JointControllerCommand expected =
            controller.ProcessCommand({}, command, 0.01);
    const gobot::JointControllerCommand actual =
            restored.ProcessCommand({}, command, 0.01);
    EXPECT_DOUBLE_EQ(actual.target_effort, expected.target_effort);
    EXPECT_EQ(restored.GetTelemetry().delayed,
              controller.GetTelemetry().delayed);
}

TEST(TestJointController, normalized_action_maps_to_joint_limits) {
    gobot::JointControllerLimits limits;
    limits.has_position_limits = true;
    limits.lower_position_limit = -2.0;
    limits.upper_position_limit = 4.0;

    EXPECT_DOUBLE_EQ(gobot::JointController::MapNormalizedActionToTargetPosition(-1.0, limits), -2.0);
    EXPECT_DOUBLE_EQ(gobot::JointController::MapNormalizedActionToTargetPosition(0.0, limits), 1.0);
    EXPECT_DOUBLE_EQ(gobot::JointController::MapNormalizedActionToTargetPosition(1.0, limits), 4.0);
    EXPECT_DOUBLE_EQ(gobot::JointController::MapNormalizedActionToTargetPosition(2.0, limits), 4.0);
}

TEST(TestJointController, command_helpers_convert_physics_joint_state) {
    gobot::PhysicsJointState joint_state;
    joint_state.position = 0.25;
    joint_state.velocity = -0.5;
    joint_state.control_mode = gobot::PhysicsJointControlMode::Position;
    joint_state.target_position = 0.75;

    const gobot::JointControllerState state = gobot::MakeJointControllerState(joint_state);
    EXPECT_DOUBLE_EQ(state.position, 0.25);
    EXPECT_DOUBLE_EQ(state.velocity, -0.5);

    const gobot::JointControllerCommand command = gobot::MakeJointControllerCommand(joint_state);
    EXPECT_EQ(command.mode, gobot::PhysicsJointControlMode::Position);
    EXPECT_DOUBLE_EQ(command.target_position, 0.75);
    EXPECT_FALSE(command.compensate_bias);
}

TEST(TestJointController, composite_position_control_includes_velocity_effort_and_bias_with_single_clamp) {
    gobot::JointController controller({20.0, 3.0, 4.0, 0.5});

    gobot::JointControllerState state;
    state.position = 0.25;
    state.velocity = 0.5;

    gobot::JointControllerCommand command;
    command.mode = gobot::PhysicsJointControlMode::Position;
    command.target_position = 1.0;
    command.target_velocity = 1.5;
    command.target_effort = 2.5;
    command.compensate_bias = true;

    gobot::JointControllerLimits limits;
    // kp*(1.0-0.25) + kd*(1.5-0.5) + ki*(0.75*0.01) + tau_ff(2.5) + tau_bias(6.0)
    // = 15.0 + 3.0 + 0.03 + 2.5 + 6.0 = 26.53
    EXPECT_NEAR(controller.ComputeEffort(state, command, limits, 0.01, 6.0), 26.53, CMP_EPSILON);
    EXPECT_FALSE(controller.GetTelemetry().effort_saturated);

    // When compensate_bias is false, bias_compensation_effort must be ignored.
    controller.Reset();
    command.compensate_bias = false;
    EXPECT_NEAR(controller.ComputeEffort(state, command, limits, 0.01, 6.0), 20.53, CMP_EPSILON);

    // Total composite torque (including feedforward and bias) must be clamped by a single effort_limit.
    controller.Reset();
    command.compensate_bias = true;
    limits.effort_limit = 10.0;
    EXPECT_DOUBLE_EQ(controller.ComputeEffort(state, command, limits, 0.01, 6.0), 10.0);
    EXPECT_TRUE(controller.GetTelemetry().effort_saturated);
    EXPECT_DOUBLE_EQ(controller.GetTelemetry().applied_effort, 10.0);

    // MakeJointControllerCommand preserves compensate_bias.
    gobot::PhysicsJointState joint_state;
    joint_state.control_mode = gobot::PhysicsJointControlMode::Position;
    joint_state.target_position = 0.4;
    joint_state.target_velocity = -0.2;
    joint_state.target_effort = 1.1;
    joint_state.compensate_bias = true;
    const gobot::JointControllerCommand rebuilt = gobot::MakeJointControllerCommand(joint_state);
    EXPECT_EQ(rebuilt.mode, gobot::PhysicsJointControlMode::Position);
    EXPECT_NEAR(rebuilt.target_position, 0.4, CMP_EPSILON);
    EXPECT_NEAR(rebuilt.target_velocity, -0.2, CMP_EPSILON);
    EXPECT_NEAR(rebuilt.target_effort, 1.1, CMP_EPSILON);
    EXPECT_TRUE(rebuilt.compensate_bias);
}

TEST(TestJointController, velocity_effort_passive_modes_handle_feedforward_and_bias_cleanly) {
    gobot::JointController controller({10.0, 4.0, 0.0, 0.0});
    gobot::JointControllerState state{0.1, -0.5};
    gobot::JointControllerLimits limits;
    limits.effort_limit = 15.0;

    // Velocity mode with feedforward torque + bias compensation.
    gobot::JointControllerCommand vel_cmd;
    vel_cmd.mode = gobot::PhysicsJointControlMode::Velocity;
    vel_cmd.target_velocity = 1.5;   // kd * (1.5 - (-0.5)) = 8.0
    vel_cmd.target_effort = 2.0;
    vel_cmd.compensate_bias = true;  // + 3.0 = 13.0
    EXPECT_NEAR(controller.ComputeEffort(state, vel_cmd, limits, 0.01, 3.0), 13.0, CMP_EPSILON);
    // Clamped when exceeding effort_limit.
    EXPECT_DOUBLE_EQ(controller.ComputeEffort(state, vel_cmd, limits, 0.01, 10.0), 15.0);

    // Effort mode with bias compensation.
    gobot::JointControllerCommand eff_cmd;
    eff_cmd.mode = gobot::PhysicsJointControlMode::Effort;
    eff_cmd.target_effort = 2.5;
    eff_cmd.compensate_bias = true;
    EXPECT_NEAR(controller.ComputeEffort(state, eff_cmd, limits, 0.01, 4.5), 7.0, CMP_EPSILON);
    eff_cmd.compensate_bias = false;
    EXPECT_NEAR(controller.ComputeEffort(state, eff_cmd, limits, 0.01, 4.5), 2.5, CMP_EPSILON);

    // Passive mode outputs zero even when compensate_bias or target_effort is set.
    gobot::JointControllerCommand pass_cmd;
    pass_cmd.mode = gobot::PhysicsJointControlMode::Passive;
    pass_cmd.target_effort = 5.0;
    pass_cmd.compensate_bias = true;
    EXPECT_DOUBLE_EQ(controller.ComputeEffort(state, pass_cmd, limits, 0.01, 10.0), 0.0);
}

TEST(TestJointController, command_delay_does_not_leak_future_feedforward_or_bias) {
    gobot::JointController controller({10.0, 2.0, 0.0, 0.0});
    gobot::JointActuatorModel model;
    model.command_delay_steps = 1;
    controller.SetActuatorModel(model);

    gobot::JointControllerState state{0.3, 0.0};
    gobot::JointControllerCommand cmd;
    cmd.mode = gobot::PhysicsJointControlMode::Position;
    cmd.target_position = 1.3;
    cmd.target_velocity = 2.0;
    cmd.target_effort = 5.0;
    cmd.compensate_bias = true;

    // Step 0 (inside delay warm-up): holds current position with zero velocity/effort/bias leak.
    EXPECT_DOUBLE_EQ(controller.ComputeEffort(state, cmd, {}, 0.01, 7.0), 0.0);
    EXPECT_TRUE(controller.GetTelemetry().delayed);

    // Step 1 (delayed command emerges): applies full composite command + bias.
    // 10*(1.3-0.3) + 2*(2.0-0.0) + 5.0 + 7.0 = 26.0
    EXPECT_NEAR(controller.ComputeEffort(state, cmd, {}, 0.01, 7.0), 26.0, CMP_EPSILON);
}

TEST(TestJointController, validation_rejects_non_finite_and_negative_inputs) {
    std::string error;
    gobot::JointControllerCommand cmd;
    cmd.mode = gobot::PhysicsJointControlMode::Position;
    EXPECT_TRUE(gobot::ValidateJointControllerCommand(cmd, &error));

    cmd.target_velocity = std::numeric_limits<gobot::RealType>::quiet_NaN();
    EXPECT_FALSE(gobot::ValidateJointControllerCommand(cmd, &error));
    EXPECT_FALSE(error.empty());

    cmd.target_velocity = 0.0;
    cmd.target_effort = std::numeric_limits<gobot::RealType>::infinity();
    EXPECT_FALSE(gobot::ValidateJointControllerCommand(cmd, &error));

    cmd.target_effort = 0.0;
    cmd.mode = static_cast<gobot::PhysicsJointControlMode>(99);
    EXPECT_FALSE(gobot::ValidateJointControllerCommand(cmd, &error));

    gobot::JointControllerGains gains{100.0, 10.0, 1.0, 5.0};
    EXPECT_TRUE(gobot::ValidateJointControllerGains(gains, &error));

    gains.velocity_damping = -0.1;
    EXPECT_FALSE(gobot::ValidateJointControllerGains(gains, &error));
    EXPECT_FALSE(error.empty());

    gains.velocity_damping = 10.0;
    gains.position_stiffness = std::numeric_limits<gobot::RealType>::quiet_NaN();
    EXPECT_FALSE(gobot::ValidateJointControllerGains(gains, &error));
}

TEST(TestJointController, effort_envelope_clamps_to_zero_at_and_above_motor_velocity_limit) {
    gobot::JointController controller({0.0, 0.0, 0.0, 0.0});
    gobot::JointActuatorModel model;
    model.motor_stall_effort = 10.0;
    model.motor_velocity_limit = 5.0;
    controller.SetActuatorModel(model);

    gobot::JointControllerLimits limits;
    limits.effort_limit = 3.0;

    gobot::JointControllerCommand pos_cmd;
    pos_cmd.mode = gobot::PhysicsJointControlMode::Position;
    pos_cmd.target_effort = 10.0;
    pos_cmd.compensate_bias = true;

    // Below motor velocity limit (|v| = 4.9 -> motor_limit = 0.2 < effort_limit = 3.0), both signs.
    for (gobot::RealType v : {gobot::RealType{4.9}, gobot::RealType{-4.9}}) {
        gobot::JointControllerState state{0.0, v};
        EXPECT_NEAR(controller.ComputeEffort(state, pos_cmd, limits, 0.01, 4.0), 0.2, 1e-5);
        EXPECT_TRUE(controller.GetTelemetry().effort_saturated);
        EXPECT_NEAR(controller.GetTelemetry().applied_effort, 0.2, 1e-5);

        gobot::JointControllerCommand neg_cmd = pos_cmd;
        neg_cmd.target_effort = -10.0;
        EXPECT_NEAR(controller.ComputeEffort(state, neg_cmd, limits, 0.01, -4.0), -0.2, 1e-5);
        EXPECT_TRUE(controller.GetTelemetry().effort_saturated);
        EXPECT_NEAR(controller.GetTelemetry().applied_effort, -0.2, 1e-5);
    }

    // At and above motor velocity limit (|v| >= 5.0 -> dynamic motor_limit == 0.0):
    // must clamp strictly to 0.0 instead of falling back to unclamped effort (14.0).
    for (gobot::RealType v : {gobot::RealType{5.0}, gobot::RealType{-5.0},
                              gobot::RealType{6.0}, gobot::RealType{-6.0}}) {
        gobot::JointControllerState state{0.0, v};
        EXPECT_DOUBLE_EQ(controller.ComputeEffort(state, pos_cmd, limits, 0.01, 4.0), 0.0);
        EXPECT_TRUE(controller.GetTelemetry().effort_saturated);
        EXPECT_DOUBLE_EQ(controller.GetTelemetry().applied_effort, 0.0);

        gobot::JointControllerCommand neg_cmd = pos_cmd;
        neg_cmd.target_effort = -10.0;
        EXPECT_DOUBLE_EQ(controller.ComputeEffort(state, neg_cmd, limits, 0.01, -4.0), 0.0);
        EXPECT_TRUE(controller.GetTelemetry().effort_saturated);
        EXPECT_DOUBLE_EQ(controller.GetTelemetry().applied_effort, 0.0);

        // Zero requested effort at zero dynamic envelope is not saturated.
        gobot::JointControllerCommand zero_cmd = pos_cmd;
        zero_cmd.target_effort = 0.0;
        EXPECT_DOUBLE_EQ(controller.ComputeEffort(state, zero_cmd, limits, 0.01, 0.0), 0.0);
        EXPECT_FALSE(controller.GetTelemetry().effort_saturated);
        EXPECT_DOUBLE_EQ(controller.GetTelemetry().applied_effort, 0.0);
    }

    // Motor stall limit alone (limits.effort_limit == 0) still enforces zero limit at |v| >= v_max.
    gobot::JointControllerLimits no_static_limit;
    EXPECT_DOUBLE_EQ(controller.ComputeEffort({0.0, 5.0}, pos_cmd, no_static_limit, 0.01, 4.0), 0.0);
    EXPECT_TRUE(controller.GetTelemetry().effort_saturated);
    EXPECT_DOUBLE_EQ(controller.ComputeEffort({0.0, -6.0}, pos_cmd, no_static_limit, 0.01, 4.0), 0.0);
    EXPECT_TRUE(controller.GetTelemetry().effort_saturated);

    // Tighter static effort_limit still wins below motor velocity limit.
    gobot::JointControllerLimits tight_limit;
    tight_limit.effort_limit = 0.1;
    EXPECT_NEAR(controller.ComputeEffort({0.0, 4.9}, pos_cmd, tight_limit, 0.01, 4.0), 0.1, CMP_EPSILON);
    EXPECT_TRUE(controller.GetTelemetry().effort_saturated);

    // Unconfigured limits (both effort_limit == 0 and motor_stall_effort == 0) remain unlimited.
    gobot::JointController unlimited_controller({0.0, 0.0, 0.0, 0.0});
    EXPECT_NEAR(unlimited_controller.ComputeEffort({0.0, 6.0}, pos_cmd, no_static_limit, 0.01, 4.0),
                14.0,
                CMP_EPSILON);
    EXPECT_FALSE(unlimited_controller.GetTelemetry().effort_saturated);
}

TEST(TestJointController, process_command_and_compute_effort_from_processed_match_compute_effort) {
    gobot::JointController split_ctrl({20.0, 3.0, 5.0, 0.5});
    gobot::JointController direct_ctrl({20.0, 3.0, 5.0, 0.5});

    gobot::JointActuatorModel model;
    model.command_delay_steps = 2;
    model.command_slew_rate = 10.0;
    split_ctrl.SetActuatorModel(model);
    direct_ctrl.SetActuatorModel(model);

    gobot::JointControllerLimits limits;
    limits.effort_limit = 15.0;

    const std::array<gobot::JointControllerCommand, 4> sequence{{
            {gobot::PhysicsJointControlMode::Position, 0.5, 0.2, 2.0, true},
            {gobot::PhysicsJointControlMode::Position, 0.5, 0.0, 0.0, false},
            {gobot::PhysicsJointControlMode::Effort, 0.0, 0.0, 4.0, true},
            {gobot::PhysicsJointControlMode::Passive, 0.0, 0.0, 0.0, false},
    }};
    const gobot::JointControllerState state{0.1, -0.2};
    for (const auto& cmd : sequence) {
        const gobot::JointControllerCommand processed = split_ctrl.ProcessCommand(state, cmd, 0.01);
        const gobot::RealType split_effort =
                split_ctrl.ComputeEffortFromProcessedCommand(state, processed, limits, 0.01, 3.5);
        const gobot::RealType direct_effort =
                direct_ctrl.ComputeEffort(state, cmd, limits, 0.01, 3.5);
        EXPECT_FLOAT_EQ(split_effort, direct_effort);
        EXPECT_FLOAT_EQ(split_ctrl.GetIntegralError(), direct_ctrl.GetIntegralError());
        EXPECT_EQ(split_ctrl.GetTelemetry().delayed, direct_ctrl.GetTelemetry().delayed);
        EXPECT_EQ(split_ctrl.GetTelemetry().effort_saturated, direct_ctrl.GetTelemetry().effort_saturated);
    }
}
