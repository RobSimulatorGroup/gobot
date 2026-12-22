/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

#include <gobot/physics/ipc_batch_shard_coordinator.hpp>
#include <gobot/physics/ipc_batch_solver.hpp>
#include <gobot/physics/ipc_solver.hpp>

namespace {

constexpr std::array<double, 16> kIdentity{
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0};

gobot::IpcSceneArtifact MakeArtifact() {
    gobot::IpcSceneArtifact artifact;
    artifact.schema_version = 3;
    artifact.producer = "gobot-test";
    artifact.producer_version = "1";
    artifact.format = "gobot-ipc";
    artifact.manifest = R"({"couplings":[],"format":"gobot-ipc","schema_version":3})";
    artifact.manifest_sha256 = "test";
    return artifact;
}

gobot::IpcSolverDeviceBufferView MakeDeviceBuffer(
        double* data, std::initializer_list<std::size_t> shape) {
    gobot::IpcSolverDeviceBufferView result;
    result.data = data;
    result.device_index = 0;
    result.scalar_type = gobot::IpcSolverDeviceScalarType::Float64;
    result.rank = static_cast<std::uint32_t>(shape.size());
    std::size_t axis = 0;
    for (const std::size_t value : shape) {
        result.shape[axis++] = value;
    }
    std::size_t stride = 1;
    for (std::size_t index = shape.size(); index-- > 0;) {
        result.stride[index] = stride;
        stride *= result.shape[index];
    }
    return result;
}

} // namespace

TEST(TestIpcSolver, reports_missing_and_incompatible_modules) {
    std::string error;
    EXPECT_FALSE(gobot::IpcSolverSession::IsModuleAvailable(
            "/definitely/not/a/gobot/module.so", &error));
    EXPECT_NE(error.find("Cannot load IPC solver module"), std::string::npos);

    error.clear();
    EXPECT_FALSE(gobot::IpcSolverSession::IsModuleAvailable(
            GOBOT_TEST_IPC_SOLVER_BAD_ABI_PATH, &error));
    EXPECT_NE(error.find("ABI"), std::string::npos);
}

TEST(TestIpcSolver, owns_stable_state_and_forwards_session_operations) {
    std::string error;
    ASSERT_TRUE(gobot::IpcSolverSession::IsModuleAvailable(
            GOBOT_TEST_IPC_SOLVER_MODULE_PATH, &error)) << error;

    auto session = gobot::IpcSolverSession::Create(
            MakeArtifact(), gobot::IpcSolverConfig{},
            GOBOT_TEST_IPC_SOLVER_MODULE_PATH, &error);
    ASSERT_NE(session, nullptr) << error;
    ASSERT_EQ(session->GetDeformableBodies().size(), 1);
    ASSERT_EQ(session->GetAffineBodies().size(), 1);
    EXPECT_EQ(session->GetDeformableBodies()[0].path, "/World/Soft");
    EXPECT_EQ(session->GetDeformableBodies()[0].element_count, 2);
    EXPECT_EQ(session->GetAffineBodies()[0].path, "/World/Robot/Finger");
    EXPECT_EQ(session->GetDiagnostics().provider_name, "fake-ipc");
    EXPECT_TRUE(session->GetDiagnostics().valid);

    const double* positions_storage = session->GetDeformablePositions().data();
    const double* velocities_storage = session->GetDeformableVelocities().data();
    const double* contact_forces_storage =
            session->GetDeformableContactForces().data();
    const double* affine_storage = session->GetAffineTransforms().data();
    ASSERT_TRUE(session->Step(2)) << session->GetLastError();
    EXPECT_EQ(session->GetDiagnostics().frame, 2);
    EXPECT_DOUBLE_EQ(session->GetDeformablePositions()[0], 0.5);
    EXPECT_DOUBLE_EQ(session->GetDeformableVelocities()[0], 0.25);
    EXPECT_DOUBLE_EQ(session->GetDeformableContactForces()[2], 2.0);
    EXPECT_DOUBLE_EQ(session->GetDeformableContactForces()[5], 4.0);
    EXPECT_EQ(session->GetDeformablePositions().data(), positions_storage);
    EXPECT_EQ(session->GetDeformableVelocities().data(), velocities_storage);
    EXPECT_EQ(session->GetDeformableContactForces().data(),
              contact_forces_storage);
    EXPECT_EQ(session->GetAffineTransforms().data(), affine_storage);

    std::array<double, 16> target{
            1.0, 0.0, 0.0, 0.25,
            0.0, 1.0, 0.0, -0.5,
            0.0, 0.0, 1.0, 1.5,
            0.0, 0.0, 0.0, 1.0};
    ASSERT_TRUE(session->SetAffineTarget(
            "/World/Robot/Finger", target.data())) << session->GetLastError();
    ASSERT_TRUE(session->Step()) << session->GetLastError();
    EXPECT_DOUBLE_EQ(session->GetAffineTransforms()[3], 0.25);
    EXPECT_DOUBLE_EQ(session->GetAffineTransforms()[7], -0.5);
    EXPECT_DOUBLE_EQ(session->GetAffineTransforms()[11], 1.5);

    ASSERT_TRUE(session->SetJointTarget(
            "/World/Robot/FingerJoint", 0.75)) << session->GetLastError();
    ASSERT_TRUE(session->Step()) << session->GetLastError();
    EXPECT_DOUBLE_EQ(session->GetAffineTransforms()[3], 0.75);

    EXPECT_FALSE(session->SetAffineTarget("/unknown", target.data()));
    EXPECT_NE(session->GetLastError().find("unknown"), std::string::npos);
    EXPECT_FALSE(session->SetJointTarget("/unknown", 0.0));
    EXPECT_NE(session->GetLastError().find("invalid"), std::string::npos);
    EXPECT_FALSE(session->Step(0));
    EXPECT_NE(session->GetLastError().find("positive"), std::string::npos);

    ASSERT_TRUE(session->Reset()) << session->GetLastError();
    EXPECT_EQ(session->GetDiagnostics().frame, 0);
    EXPECT_DOUBLE_EQ(session->GetDeformablePositions()[0], 0.0);
    EXPECT_DOUBLE_EQ(session->GetDeformablePositions()[2], 1.0);
    EXPECT_DOUBLE_EQ(session->GetAffineTransforms()[3], 0.0);
    EXPECT_DOUBLE_EQ(session->GetDeformableContactForces()[2], 0.0);
    EXPECT_DOUBLE_EQ(session->GetDeformableContactForces()[5], 0.0);
    EXPECT_EQ(session->GetDeformablePositions().data(), positions_storage);
    EXPECT_EQ(session->GetAffineTransforms().data(), affine_storage);
    EXPECT_EQ(session->GetDeformableContactForces().data(),
              contact_forces_storage);
}

TEST(TestIpcSolver, forwards_and_validates_contact_activation_distance) {
    gobot::IpcSolverConfig config;
    EXPECT_DOUBLE_EQ(config.contact_activation_distance, 0.01);
    config.contact_activation_distance = 0.0005;

    std::string error;
    auto session = gobot::IpcSolverSession::Create(
            MakeArtifact(), config, GOBOT_TEST_IPC_SOLVER_MODULE_PATH, &error);
    ASSERT_NE(session, nullptr) << error;
    ASSERT_GE(session->GetDeformablePositions().size(), 2);
    EXPECT_DOUBLE_EQ(session->GetDeformablePositions()[1], 0.0005);

    for (double invalid : {0.0, -1.0, std::numeric_limits<double>::infinity(),
                           std::numeric_limits<double>::quiet_NaN()}) {
        config.contact_activation_distance = invalid;
        error.clear();
        EXPECT_EQ(gobot::IpcSolverSession::Create(
                          MakeArtifact(), config, GOBOT_TEST_IPC_SOLVER_MODULE_PATH, &error),
                  nullptr);
        EXPECT_NE(error.find("activation distance"), std::string::npos);
    }
}

TEST(TestIpcSolver, close_releases_runtime_and_preserves_retained_host_storage) {
    std::string error;
    auto session = gobot::IpcSolverSession::Create(
            MakeArtifact(), {}, GOBOT_TEST_IPC_SOLVER_MODULE_PATH, &error);
    ASSERT_NE(session, nullptr) << error;
    ASSERT_TRUE(session->Step(2));
    const auto* storage = session->GetDeformablePositions().data();
    const auto expected = session->GetDeformablePositions();
    session->Close();
    session->Close();
    EXPECT_EQ(session->GetDeformablePositions().data(), storage);
    EXPECT_EQ(session->GetDeformablePositions(), expected);
    EXPECT_FALSE(session->GetDiagnostics().valid);
    EXPECT_FALSE(session->Step());
    EXPECT_FALSE(session->Reset());
    EXPECT_FALSE(session->SetJointTarget("/World/Robot/FingerJoint", 0));
    EXPECT_FALSE(session->SetAffineTarget("/World/Robot/Finger", nullptr));
    EXPECT_NE(session->GetLastError().find("closed"), std::string::npos);
}

TEST(TestIpcBatchSolver, validates_extension_abi_and_owns_device_buffer_contract) {
    std::string error;
    EXPECT_FALSE(gobot::IpcBatchSolverSession::IsModuleAvailable(
            GOBOT_TEST_IPC_SOLVER_BAD_ABI_PATH, &error));
    EXPECT_NE(error.find("ABI"), std::string::npos);
    EXPECT_NE(error.find("v" + std::to_string(gobot::GOBOT_IPC_BATCH_SOLVER_MODULE_ABI_VERSION)), std::string::npos);

    error.clear();
    ASSERT_TRUE(gobot::IpcBatchSolverSession::IsModuleAvailable(
            GOBOT_TEST_IPC_SOLVER_MODULE_PATH, &error)) << error;

    gobot::IpcBatchSolverConfig config;
    config.environment_count = 4;
    config.environments_per_shard = 2;
    auto session = gobot::IpcBatchSolverSession::Create(
            MakeArtifact(), config, GOBOT_TEST_IPC_SOLVER_MODULE_PATH, &error);
    ASSERT_NE(session, nullptr) << error;
    ASSERT_EQ(session->GetDeformableBodies().size(), 1);
    ASSERT_EQ(session->GetAffineBodies().size(), 1);
    EXPECT_EQ(session->GetDiagnostics().provider_name, "fake-ipc-batch");
    EXPECT_EQ(session->GetDiagnostics().environment_count, 4);
    EXPECT_EQ(session->GetDiagnostics().shard_count, 2);
    EXPECT_FALSE(session->Step());
    EXPECT_NE(session->GetLastError().find("not bound"), std::string::npos);

    std::vector<double> positions(4 * 2 * 3);
    std::vector<double> velocities(4 * 2 * 3);
    std::vector<double> external_forces(4 * 2 * 3);
    std::vector<double> contact_forces(4 * 2 * 3);
    std::vector<double> targets(4 * 1 * 4 * 4);
    std::vector<double> target_twists(4 * 1 * 6);
    std::vector<double> transforms(4 * 1 * 4 * 4);
    std::vector<double> wrenches(4 * 1 * 6);
    for (std::size_t environment = 0; environment < 4; ++environment) {
        std::copy_n(kIdentity.begin(), 16,
                    targets.begin() + static_cast<std::ptrdiff_t>(environment * 16));
    }
    gobot::IpcBatchSolverModuleBuffers buffers{
            MakeDeviceBuffer(positions.data(), {4, 2, 3}),
            MakeDeviceBuffer(velocities.data(), {4, 2, 3}),
            MakeDeviceBuffer(external_forces.data(), {4, 2, 3}),
            MakeDeviceBuffer(contact_forces.data(), {4, 2, 3}),
            MakeDeviceBuffer(targets.data(), {4, 1, 4, 4}),
            MakeDeviceBuffer(target_twists.data(), {4, 1, 6}),
            MakeDeviceBuffer(transforms.data(), {4, 1, 4, 4}),
            MakeDeviceBuffer(wrenches.data(), {4, 1, 6})};
    ASSERT_TRUE(session->BindDeviceBuffers(buffers))
            << session->GetLastError();
    ASSERT_TRUE(session->SetExecutionContext(1234)) << session->GetLastError();
    const double* position_storage = positions.data();
    const double* wrench_storage = wrenches.data();
    ASSERT_TRUE(session->Step(2)) << session->GetLastError();
    EXPECT_EQ(session->GetDiagnostics().frame, 2);
    EXPECT_DOUBLE_EQ(positions[0], 0.5);
    EXPECT_DOUBLE_EQ(velocities[0], 0.25);
    EXPECT_DOUBLE_EQ(contact_forces[2], 2.0);
    EXPECT_DOUBLE_EQ(wrenches[2], 2.0);
    EXPECT_EQ(positions.data(), position_storage);
    EXPECT_EQ(wrenches.data(), wrench_storage);
    ASSERT_TRUE(session->Synchronize()) << session->GetLastError();
    EXPECT_EQ(session->GetDiagnostics().output_flags,
              gobot::IpcBatchSolverOutputAll);
    EXPECT_GT(session->GetDiagnostics().last_target_staging_latency_ms,
              0.0);
    EXPECT_EQ(session->GetDiagnostics().last_stage_profile_json, R"({"name":"test","duration":0.001})");
    EXPECT_TRUE(session->GetDiagnostics().device_native_coupling);
    EXPECT_TRUE(session->GetDiagnostics().cuda_stream_interop);
    EXPECT_EQ(session->GetDiagnostics().device_workspace_allocation_count, 3);
    EXPECT_EQ(session->GetDiagnostics().newton_iterations, 4);
    EXPECT_TRUE(session->GetDiagnostics().newton_converged);
    EXPECT_TRUE(session->SetRuntimeSolverOptions(
            gobot::IpcBatchSolverRuntimeOptions{32, 16, 2.5e-4, true}));
    EXPECT_TRUE(session->GetDiagnostics().strict_convergence);
    EXPECT_FALSE(session->SetRuntimeSolverOptions(
            gobot::IpcBatchSolverRuntimeOptions{0, 16, 2.5e-4, true}));
    EXPECT_TRUE(session->GetDiagnostics().valid);
    EXPECT_FALSE(session->Step(0));
    EXPECT_TRUE(session->GetDiagnostics().valid);
    EXPECT_FALSE(session->CommitCheckpoint());
    EXPECT_TRUE(session->GetDiagnostics().valid);

    const double previous_contact_force = contact_forces[2];
    const std::uint32_t lazy_outputs =
            gobot::IpcBatchSolverOutputAll &
            ~gobot::IpcBatchSolverOutputDeformableContactForces;
    ASSERT_TRUE(session->SetOutputFlags(lazy_outputs))
            << session->GetLastError();
    ASSERT_TRUE(session->Step()) << session->GetLastError();
    EXPECT_DOUBLE_EQ(contact_forces[2], previous_contact_force);
    EXPECT_DOUBLE_EQ(wrenches[2], 3.0);
    EXPECT_EQ(session->GetDiagnostics().deformable_contact_force_frame, 2);
    ASSERT_TRUE(session->RefreshOutputs(
            gobot::IpcBatchSolverOutputDeformableContactForces))
            << session->GetLastError();
    EXPECT_DOUBLE_EQ(contact_forces[2], 3.0);
    EXPECT_EQ(session->GetDiagnostics().deformable_contact_force_frame, 3);
    ASSERT_TRUE(session->SetOutputFlags(gobot::IpcBatchSolverOutputAll))
            << session->GetLastError();

    ASSERT_TRUE(session->CaptureCheckpoint()) << session->GetLastError();
    EXPECT_TRUE(session->GetDiagnostics().checkpoint_active);
    const std::vector<double> checkpoint_positions = positions;
    const std::vector<double> checkpoint_wrenches = wrenches;
    ASSERT_TRUE(session->Step()) << session->GetLastError();
    const std::vector<double> replay_positions = positions;
    const std::vector<double> replay_wrenches = wrenches;
    ASSERT_TRUE(session->RewindCheckpoint()) << session->GetLastError();
    EXPECT_EQ(positions, checkpoint_positions);
    EXPECT_EQ(wrenches, checkpoint_wrenches);
    EXPECT_EQ(session->GetDiagnostics().frame, 3);
    ASSERT_TRUE(session->Step()) << session->GetLastError();
    EXPECT_EQ(positions, replay_positions);
    EXPECT_EQ(wrenches, replay_wrenches);
    ASSERT_TRUE(session->CommitCheckpoint()) << session->GetLastError();
    EXPECT_FALSE(session->GetDiagnostics().checkpoint_active);

    targets[3] = 0.75;
    ASSERT_TRUE(session->Step()) << session->GetLastError();
    EXPECT_DOUBLE_EQ(transforms[3], 0.75);
    ASSERT_TRUE(session->ResetFull()) << session->GetLastError();
    EXPECT_EQ(session->GetDiagnostics().frame, 0);
    EXPECT_DOUBLE_EQ(positions[0], 0.0);
    EXPECT_DOUBLE_EQ(positions[2], 1.0);
    EXPECT_DOUBLE_EQ(wrenches[2], 0.0);

    auto invalid = buffers;
    invalid.affine_contact_wrenches.stride[1] = 7;
    EXPECT_FALSE(session->BindDeviceBuffers(invalid));
    EXPECT_NE(session->GetLastError().find("contiguous"), std::string::npos);
    EXPECT_TRUE(session->GetDiagnostics().valid);

    // ABI v8: partial shard reset, heterogeneous frames, and per-shard diagnostics.
    ASSERT_TRUE(session->Step(3)) << session->GetLastError();
    EXPECT_EQ(session->GetDiagnostics().frame, 3u);
    EXPECT_EQ(session->GetDiagnostics().failure_scope,
              gobot::IpcBatchFailureScope::None);
    const std::vector<double> shard0_positions_before(
            positions.begin(), positions.begin() + 2 * 2 * 3);
    ASSERT_TRUE(session->ResetShards({1})) << session->GetLastError();
    // Shard 0 rows stay untouched at frame 3; shard 1 rows return to frame 0.
    EXPECT_EQ(std::vector<double>(positions.begin(),
                                  positions.begin() + 2 * 2 * 3),
              shard0_positions_before);
    EXPECT_DOUBLE_EQ(positions[2 * 2 * 3], 0.0);
    EXPECT_DOUBLE_EQ(positions[2 * 2 * 3 + 2], 1.0);
    EXPECT_DOUBLE_EQ(wrenches[2 * 6 + 2], 0.0);
    EXPECT_EQ(session->GetDiagnostics().frame, 3u);
    EXPECT_EQ(session->GetDiagnostics().deformable_contact_force_frame, 0u);

    std::vector<gobot::IpcBatchSolverShardDiagnosticsInfo> shard_diags;
    std::string diag_error;
    ASSERT_TRUE(session->GetAllShardDiagnostics(&shard_diags, &diag_error))
            << diag_error;
    ASSERT_EQ(shard_diags.size(), 2u);
    EXPECT_EQ(shard_diags[0].frame, 3u);
    EXPECT_EQ(shard_diags[0].status, gobot::IpcBatchShardStatus::Healthy);
    EXPECT_TRUE(shard_diags[0].outputs_exported);
    EXPECT_TRUE(shard_diags[0].valid);
    EXPECT_EQ(shard_diags[1].frame, 0u);
    EXPECT_EQ(shard_diags[1].status, gobot::IpcBatchShardStatus::Healthy);
    EXPECT_TRUE(shard_diags[1].outputs_exported);
    EXPECT_TRUE(shard_diags[1].valid);

    // Heterogeneous checkpoint/rewind preserves [3, 0].
    ASSERT_TRUE(session->CaptureCheckpoint()) << session->GetLastError();
    EXPECT_FALSE(session->ResetShards({0}));
    EXPECT_NE(session->GetLastError().find("checkpoint"), std::string::npos);
    EXPECT_TRUE(session->GetDiagnostics().checkpoint_active);
    ASSERT_TRUE(session->Step(1)) << session->GetLastError();
    gobot::IpcBatchSolverShardDiagnosticsInfo s0_diag{};
    gobot::IpcBatchSolverShardDiagnosticsInfo s1_diag{};
    ASSERT_TRUE(session->GetShardDiagnostics(0, &s0_diag, &diag_error));
    ASSERT_TRUE(session->GetShardDiagnostics(1, &s1_diag, &diag_error));
    EXPECT_EQ(s0_diag.frame, 4u);
    EXPECT_EQ(s1_diag.frame, 1u);
    ASSERT_TRUE(session->RewindCheckpoint()) << session->GetLastError();
    ASSERT_TRUE(session->GetShardDiagnostics(0, &s0_diag, &diag_error));
    ASSERT_TRUE(session->GetShardDiagnostics(1, &s1_diag, &diag_error));
    EXPECT_EQ(s0_diag.frame, 3u);
    EXPECT_EQ(s1_diag.frame, 0u);
    ASSERT_TRUE(session->CommitCheckpoint()) << session->GetLastError();

    // Advance [3, 0] -> [4, 1], then reset shard 0 -> aggregate frame drops 4 -> 1.
    ASSERT_TRUE(session->Step(1)) << session->GetLastError();
    EXPECT_EQ(session->GetDiagnostics().frame, 4u);
    ASSERT_TRUE(session->ResetShards({0})) << session->GetLastError();
    EXPECT_EQ(session->GetDiagnostics().frame, 1u);

    // Invalid shard indices reject cleanly without invalidating session.
    EXPECT_FALSE(session->ResetShards({2}));
    EXPECT_TRUE(session->GetDiagnostics().valid);
    EXPECT_FALSE(session->ResetShards({0, 0}));
    EXPECT_TRUE(session->GetDiagnostics().valid);
    EXPECT_TRUE(session->ResetShards({}));
    EXPECT_EQ(session->GetDiagnostics().frame, 1u);
}

namespace {

class FaultInjectingShardEndpoint final : public gobot::IpcBatchShardEndpoint {
public:
    explicit FaultInjectingShardEndpoint(std::size_t id) : id_(id) {
        diagnostics_.newton_converged = true;
        diagnostics_.linear_system_converged = true;
        diagnostics_.strict_mode = true;
    }

    enum class StepFaultMode {
        None,
        ShardLocal,
        BatchGlobal,
        UnclassifiedStdException,
        UnknownNonStdException,
        SilentInvalidation,
        ShardLocalWithValidEndpoint,
        ShardLocalWithThrowingDiagnostics,
    };

    enum class ResetFaultMode {
        None,
        ShardLocal,
        BatchGlobal,
        UnclassifiedStdException,
        ConsumedCudaStdException,
        UnknownNonStdException,
        SilentInvalidation,
        ShardLocalWithGlobalMarker,
        ShardLocalWithThrowingDiagnostics,
        ThrowingDiagnosticsAfterReturn,
    };

    void StepDevice(std::uint32_t steps) override {
        ++step_calls;
        if (fail_step || step_fault_mode != StepFaultMode::None) {
            const StepFaultMode mode =
                    step_fault_mode != StepFaultMode::None
                            ? step_fault_mode
                            : StepFaultMode::ShardLocal;
            fail_step = false;
            step_fault_mode = StepFaultMode::None;
            diagnostics_.stage = injected_failure_stage;
            diagnostics_.failure_kind = injected_failure_kind;
            diagnostics_.newton_iterations = 48;
            diagnostics_.newton_converged = injected_newton_converged;
            diagnostics_.linear_system_converged =
                    injected_linear_system_converged;
            diagnostics_.recovered = false;
            diagnostics_.failure_message =
                    injected_failure_message.empty()
                            ? ("injected step failure on shard " +
                               std::to_string(id_))
                            : injected_failure_message;
            switch (mode) {
                case StepFaultMode::None:
                    break;
                case StepFaultMode::ShardLocal:
                    valid = false;
                    throw gobot::IpcBatchShardStepException(
                            gobot::IpcBatchFailureScope::ShardLocal,
                            diagnostics_.failure_message);
                case StepFaultMode::BatchGlobal:
                    valid = false;
                    throw gobot::IpcBatchShardStepException(
                            gobot::IpcBatchFailureScope::BatchGlobal,
                            diagnostics_.failure_message);
                case StepFaultMode::UnclassifiedStdException:
                    valid = false;
                    throw std::runtime_error(diagnostics_.failure_message);
                case StepFaultMode::UnknownNonStdException:
                    valid = false;
                    throw 42;
                case StepFaultMode::SilentInvalidation:
                    valid = false;
                    return;
                case StepFaultMode::ShardLocalWithValidEndpoint:
                    valid = true;
                    throw gobot::IpcBatchShardStepException(
                            gobot::IpcBatchFailureScope::ShardLocal,
                            diagnostics_.failure_message);
                case StepFaultMode::ShardLocalWithThrowingDiagnostics:
                    valid = false;
                    throw_on_diagnostics = true;
                    throw gobot::IpcBatchShardStepException(
                            gobot::IpcBatchFailureScope::ShardLocal,
                            diagnostics_.failure_message);
            }
        }
        frame += steps;
        diagnostics_.frame = frame;
        diagnostics_.stage = gobot::IpcSolverPipelineStage::None;
        diagnostics_.failure_kind = gobot::IpcSolverFailureKind::None;
        diagnostics_.failure_message.clear();
        diagnostics_.newton_iterations = 3;
        diagnostics_.newton_converged = true;
        diagnostics_.linear_system_converged = true;
        diagnostics_.recovered = false;
    }

    void ResetDevice() override {
        ++reset_calls;
        if (reset_fault_mode != ResetFaultMode::None) {
            const ResetFaultMode mode = reset_fault_mode;
            reset_fault_mode = ResetFaultMode::None;
            const std::string message =
                    injected_reset_message.empty()
                            ? ("injected reset failure on shard " +
                               std::to_string(id_))
                            : injected_reset_message;
            switch (mode) {
                case ResetFaultMode::None:
                    break;
                case ResetFaultMode::ShardLocal:
                    throw gobot::IpcBatchShardStepException(
                            gobot::IpcBatchFailureScope::ShardLocal, message);
                case ResetFaultMode::BatchGlobal:
                    valid = false;
                    throw gobot::IpcBatchShardStepException(
                            gobot::IpcBatchFailureScope::BatchGlobal, message);
                case ResetFaultMode::UnclassifiedStdException:
                    throw std::runtime_error(message);
                case ResetFaultMode::ConsumedCudaStdException:
                    // Simulates a lower-level CUDA wrapper that already read
                    // and cleared cudaGetLastError() before rethrowing a plain
                    // std::runtime_error without a "cuda" token in its message.
                    simulated_pending_cuda_error = 0;
                    throw std::runtime_error(
                            "backend recovery aborted after device copy error");
                case ResetFaultMode::UnknownNonStdException:
                    throw 42;
                case ResetFaultMode::SilentInvalidation:
                    valid = false;
                    return;
                case ResetFaultMode::ShardLocalWithGlobalMarker:
                    diagnostics_.failure_message = message;
                    throw gobot::IpcBatchShardStepException(
                            gobot::IpcBatchFailureScope::ShardLocal, message);
                case ResetFaultMode::ShardLocalWithThrowingDiagnostics:
                    throw_on_diagnostics = true;
                    throw gobot::IpcBatchShardStepException(
                            gobot::IpcBatchFailureScope::ShardLocal, message);
                case ResetFaultMode::ThrowingDiagnosticsAfterReturn:
                    frame = 0;
                    checkpoint_frame.reset();
                    valid = true;
                    throw_on_diagnostics = true;
                    return;
            }
        }
        if (fail_reset_global) {
            fail_reset_global = false;
            valid = false;
            throw gobot::IpcBatchShardStepException(
                    gobot::IpcBatchFailureScope::BatchGlobal,
                    "injected global CUDA reset failure on shard " +
                            std::to_string(id_));
        }
        if (fail_reset) {
            fail_reset = false;
            throw gobot::IpcBatchShardStepException(
                    gobot::IpcBatchFailureScope::ShardLocal,
                    "injected local reset failure on shard " +
                            std::to_string(id_));
        }
        frame = 0;
        checkpoint_frame.reset();
        valid = true;
        throw_on_diagnostics = false;
        diagnostics_ = {};
        diagnostics_.frame = 0;
        diagnostics_.newton_converged = true;
        diagnostics_.linear_system_converged = true;
        diagnostics_.strict_mode = runtime_options.strict_convergence;
        diagnostics_.recovered = true;
    }

    void CaptureDeviceCheckpoint() override {
        ++capture_calls;
        if (fail_capture) {
            fail_capture = false;
            if (invalidate_on_capture_failure) {
                valid = false;
            }
            throw std::runtime_error(
                    "injected capture failure on shard " + std::to_string(id_));
        }
        if (checkpoint_frame.has_value()) {
            throw std::runtime_error("shard checkpoint already active");
        }
        checkpoint_frame = frame;
    }

    void RewindDeviceCheckpoint() override {
        ++rewind_calls;
        if (fail_rewind) {
            fail_rewind = false;
            throw std::runtime_error(
                    "injected rewind failure on shard " + std::to_string(id_));
        }
        if (!checkpoint_frame.has_value()) {
            throw std::runtime_error("shard checkpoint not active");
        }
        frame = *checkpoint_frame;
        valid = true;
        diagnostics_ = {};
        diagnostics_.frame = frame;
        diagnostics_.newton_converged = true;
        diagnostics_.linear_system_converged = true;
        diagnostics_.strict_mode = runtime_options.strict_convergence;
        diagnostics_.recovered = true;
    }

    void CommitDeviceCheckpoint() override {
        ++commit_calls;
        if (fail_commit) {
            fail_commit = false;
            throw std::runtime_error(
                    "injected commit failure on shard " + std::to_string(id_));
        }
        if (!checkpoint_frame.has_value()) {
            throw std::runtime_error("shard checkpoint not active");
        }
        checkpoint_frame.reset();
    }

    void SetOutputFlags(std::uint32_t flags) override {
        ++set_output_flags_calls;
        if (fail_output_flags_remaining > 0) {
            --fail_output_flags_remaining;
            throw std::runtime_error(
                    "injected output_flags failure on shard " +
                    std::to_string(id_));
        }
        output_flags = flags;
    }

    void RefreshOutputs(std::uint32_t) override { ++refresh_calls; }

    void SetRuntimeOptions(
            const gobot::IpcBatchSolverRuntimeOptions& options) override {
        ++set_runtime_options_calls;
        if (fail_runtime_options_remaining > 0) {
            --fail_runtime_options_remaining;
            throw std::runtime_error(
                    "injected runtime_options failure on shard " +
                    std::to_string(id_));
        }
        runtime_options = options;
        diagnostics_.strict_mode = options.strict_convergence;
    }

    bool IsValid() const override { return valid; }

    gobot::IpcBatchShardDiagnostics GetSolverDiagnostics() const override {
        if (throw_on_diagnostics) {
            throw std::runtime_error("injected diagnostics read failure");
        }
        return diagnostics_;
    }

    std::size_t id_{0};
    std::uint64_t frame{0};
    std::optional<std::uint64_t> checkpoint_frame;
    bool valid{true};
    gobot::IpcBatchSolverRuntimeOptions runtime_options{16, 8, 1.0e-3, true};
    std::uint32_t output_flags{gobot::IpcBatchSolverOutputAll};
    gobot::IpcBatchShardDiagnostics diagnostics_{};

    bool fail_step{false};
    StepFaultMode step_fault_mode{StepFaultMode::None};
    gobot::IpcSolverPipelineStage injected_failure_stage{
            gobot::IpcSolverPipelineStage::LineSearch};
    gobot::IpcSolverFailureKind injected_failure_kind{
            gobot::IpcSolverFailureKind::NewtonLimit};
    bool injected_newton_converged{false};
    bool injected_linear_system_converged{true};
    std::string injected_failure_message;
    bool throw_on_diagnostics{false};
    bool fail_reset{false};
    bool fail_reset_global{false};
    ResetFaultMode reset_fault_mode{ResetFaultMode::None};
    std::string injected_reset_message;
    int simulated_pending_cuda_error{0};
    bool fail_capture{false};
    bool invalidate_on_capture_failure{false};
    bool fail_rewind{false};
    bool fail_commit{false};
    int fail_runtime_options_remaining{0};
    int fail_output_flags_remaining{0};

    int step_calls{0};
    int reset_calls{0};
    int capture_calls{0};
    int rewind_calls{0};
    int commit_calls{0};
    int set_runtime_options_calls{0};
    int set_output_flags_calls{0};
    int refresh_calls{0};
};

gobot::IpcBatchShardCoordinator MakeCoordinator(
        std::vector<FaultInjectingShardEndpoint>& shards) {
    std::vector<gobot::IpcBatchShardEndpoint*> ptrs;
    ptrs.reserve(shards.size());
    for (auto& shard : shards) {
        ptrs.push_back(&shard);
    }
    gobot::IpcBatchShardCoordinator coordinator;
    coordinator.Initialize(
            std::move(ptrs),
            gobot::IpcBatchSolverRuntimeOptions{16, 8, 1.0e-3, true},
            gobot::IpcBatchSolverOutputAll);
    return coordinator;
}

}  // namespace

TEST(TestIpcBatchShardCoordinator,
     step_failure_with_checkpoint_blocks_further_step_until_rewind) {
    std::vector<FaultInjectingShardEndpoint> shards;
    shards.emplace_back(0);
    shards.emplace_back(1);
    shards.emplace_back(2);
    auto coordinator = MakeCoordinator(shards);

    coordinator.Step(2);
    EXPECT_EQ(coordinator.Frame(), 2);
    coordinator.CaptureCheckpoint();
    EXPECT_TRUE(coordinator.CheckpointActive());

    shards[1].fail_step = true;
    EXPECT_THROW(coordinator.Step(1), std::runtime_error);
    EXPECT_FALSE(coordinator.IsValid());
    EXPECT_EQ(coordinator.TransactionState(),
              gobot::IpcBatchTransactionState::StepFailedRewindable);
    EXPECT_EQ(coordinator.FailingShardIndex(), 1u);
    EXPECT_EQ(coordinator.Frame(), 2u);
    EXPECT_EQ(coordinator.LastSolverDiagnostics().failure_kind,
              gobot::IpcSolverFailureKind::NewtonLimit);
    EXPECT_EQ(coordinator.FailureScope(),
              gobot::IpcBatchFailureScope::ShardLocal);
    EXPECT_EQ(shards[0].frame, 3u);
    EXPECT_EQ(shards[1].frame, 2u);
    EXPECT_EQ(shards[2].frame, 3u);
    EXPECT_TRUE(coordinator.ShardState(0).outputs_exported);
    EXPECT_FALSE(coordinator.ShardState(1).outputs_exported);
    EXPECT_TRUE(coordinator.ShardState(2).outputs_exported);

    const int shard0_steps_before = shards[0].step_calls;
    EXPECT_THROW(coordinator.Step(1), std::runtime_error);
    EXPECT_THROW(coordinator.CaptureCheckpoint(), std::runtime_error);
    EXPECT_THROW(coordinator.CommitCheckpoint(), std::runtime_error);
    EXPECT_THROW(coordinator.RefreshOutputs(gobot::IpcBatchSolverOutputAll),
                 std::runtime_error);
    EXPECT_EQ(shards[0].step_calls, shard0_steps_before);
    EXPECT_EQ(coordinator.FailingShardIndex(), 1u);

    coordinator.RewindCheckpoint();
    EXPECT_TRUE(coordinator.IsValid());
    EXPECT_EQ(coordinator.TransactionState(),
              gobot::IpcBatchTransactionState::Healthy);
    EXPECT_EQ(coordinator.FailingShardIndex(),
              gobot::IpcBatchShardCoordinator::kNoFailingShard);
    EXPECT_EQ(coordinator.Frame(), 2u);
    EXPECT_TRUE(coordinator.LastSolverDiagnostics().recovered);
    EXPECT_EQ(coordinator.LastSolverDiagnostics().failure_kind,
              gobot::IpcSolverFailureKind::None);
    EXPECT_EQ(shards[0].frame, 2u);
    EXPECT_EQ(shards[1].frame, 2u);
    EXPECT_EQ(shards[2].frame, 2u);

    coordinator.Step(1);
    coordinator.CommitCheckpoint();
    EXPECT_EQ(coordinator.Frame(), 3u);
    EXPECT_FALSE(coordinator.CheckpointActive());
    EXPECT_TRUE(coordinator.IsValid());
}

TEST(TestIpcBatchShardCoordinator,
     step_failure_without_checkpoint_latches_reset_only) {
    std::vector<FaultInjectingShardEndpoint> shards;
    shards.emplace_back(0);
    shards.emplace_back(1);
    auto coordinator = MakeCoordinator(shards);

    shards[1].fail_step = true;
    EXPECT_THROW(coordinator.Step(1), std::runtime_error);
    EXPECT_FALSE(coordinator.IsValid());
    EXPECT_EQ(coordinator.TransactionState(),
              gobot::IpcBatchTransactionState::StepFailedResetOnly);
    EXPECT_EQ(coordinator.FailingShardIndex(), 1u);

    const int shard0_steps = shards[0].step_calls;
    EXPECT_THROW(coordinator.Step(1), std::runtime_error);
    EXPECT_THROW(coordinator.CaptureCheckpoint(), std::runtime_error);
    EXPECT_THROW(coordinator.RewindCheckpoint(), std::runtime_error);
    EXPECT_EQ(shards[0].step_calls, shard0_steps);

    coordinator.Reset();
    EXPECT_TRUE(coordinator.IsValid());
    EXPECT_EQ(coordinator.TransactionState(),
              gobot::IpcBatchTransactionState::Healthy);
    EXPECT_EQ(coordinator.FailingShardIndex(),
              gobot::IpcBatchShardCoordinator::kNoFailingShard);
    EXPECT_EQ(coordinator.Frame(), 0u);
    coordinator.Step(1);
    EXPECT_EQ(coordinator.Frame(), 1u);
}

TEST(TestIpcBatchShardCoordinator,
     capture_failure_clean_unwind_allows_retry_and_secondary_failure_latches) {
    std::vector<FaultInjectingShardEndpoint> shards;
    shards.emplace_back(0);
    shards.emplace_back(1);
    shards.emplace_back(2);
    auto coordinator = MakeCoordinator(shards);

    // Clean unwind: shard 2 fails capture, shards 1 & 0 release cleanly.
    shards[2].fail_capture = true;
    EXPECT_THROW(coordinator.CaptureCheckpoint(), std::runtime_error);
    EXPECT_TRUE(coordinator.IsValid());
    EXPECT_EQ(coordinator.TransactionState(),
              gobot::IpcBatchTransactionState::Healthy);
    EXPECT_FALSE(coordinator.CheckpointActive());
    EXPECT_FALSE(shards[0].checkpoint_frame.has_value());
    EXPECT_FALSE(shards[1].checkpoint_frame.has_value());
    EXPECT_FALSE(shards[2].checkpoint_frame.has_value());

    // Retry capture succeeds immediately.
    coordinator.CaptureCheckpoint();
    EXPECT_TRUE(coordinator.CheckpointActive());
    coordinator.CommitCheckpoint();
    EXPECT_FALSE(coordinator.CheckpointActive());

    // Secondary cleanup failure: shard 2 fails capture AND shard 0 fails unwind
    // commit, while ALL underlying shards still report IsValid() == true!
    shards[2].fail_capture = true;
    shards[0].fail_commit = true;
    try {
        coordinator.CaptureCheckpoint();
        FAIL() << "Expected CaptureCheckpoint to throw";
    } catch (const std::runtime_error& error) {
        const std::string message = error.what();
        EXPECT_NE(message.find("injected capture failure on shard 2"),
                  std::string::npos);
        EXPECT_NE(message.find("cleanup also failed"), std::string::npos);
        EXPECT_NE(message.find("injected commit failure on shard 0"),
                  std::string::npos);
    }
    EXPECT_TRUE(shards[0].IsValid());
    EXPECT_TRUE(shards[1].IsValid());
    EXPECT_TRUE(shards[2].IsValid());
    EXPECT_FALSE(coordinator.IsValid());
    EXPECT_EQ(coordinator.TransactionState(),
              gobot::IpcBatchTransactionState::NeedsReset);
    EXPECT_THROW(coordinator.Step(1), std::runtime_error);
    EXPECT_THROW(coordinator.CaptureCheckpoint(), std::runtime_error);

    coordinator.Reset();
    EXPECT_TRUE(coordinator.IsValid());
    EXPECT_EQ(coordinator.TransactionState(),
              gobot::IpcBatchTransactionState::Healthy);
    coordinator.Step(1);
    EXPECT_EQ(coordinator.Frame(), 1u);
}

TEST(TestIpcBatchShardCoordinator,
     commit_and_rewind_partial_failures_latch_needs_reset_even_when_shards_valid) {
    std::vector<FaultInjectingShardEndpoint> shards;
    shards.emplace_back(0);
    shards.emplace_back(1);
    auto coordinator = MakeCoordinator(shards);

    coordinator.CaptureCheckpoint();
    coordinator.Step(1);
    shards[1].fail_commit = true;
    EXPECT_THROW(coordinator.CommitCheckpoint(), std::runtime_error);
    // Both underlying shards still report IsValid() == true, but checkpoint
    // state is split -> coordinator must reject further stepping until Reset.
    EXPECT_TRUE(shards[0].IsValid());
    EXPECT_TRUE(shards[1].IsValid());
    EXPECT_FALSE(coordinator.IsValid());
    EXPECT_EQ(coordinator.TransactionState(),
              gobot::IpcBatchTransactionState::NeedsReset);
    EXPECT_EQ(coordinator.FailingShardIndex(), 1u);
    EXPECT_EQ(coordinator.LastSolverDiagnostics().failure_kind,
              gobot::IpcSolverFailureKind::Unexpected);
    EXPECT_FALSE(coordinator.LastSolverDiagnostics().recovered);
    const int shard0_steps = shards[0].step_calls;
    EXPECT_THROW(coordinator.Step(1), std::runtime_error);
    EXPECT_THROW(coordinator.CaptureCheckpoint(), std::runtime_error);
    EXPECT_THROW(coordinator.RewindCheckpoint(), std::runtime_error);
    EXPECT_THROW(coordinator.CommitCheckpoint(), std::runtime_error);
    EXPECT_EQ(shards[0].step_calls, shard0_steps);

    coordinator.Reset();
    EXPECT_TRUE(coordinator.IsValid());

    // Partial Rewind failure: shard 0 rewinds, shard 1 fails -> NeedsReset.
    coordinator.CaptureCheckpoint();
    shards[1].fail_step = true;
    EXPECT_THROW(coordinator.Step(1), std::runtime_error);
    shards[1].fail_rewind = true;
    EXPECT_THROW(coordinator.RewindCheckpoint(), std::runtime_error);
    EXPECT_FALSE(coordinator.IsValid());
    EXPECT_EQ(coordinator.TransactionState(),
              gobot::IpcBatchTransactionState::NeedsReset);
    EXPECT_FALSE(coordinator.CheckpointActive());
    EXPECT_THROW(coordinator.Step(1), std::runtime_error);
    EXPECT_THROW(coordinator.RewindCheckpoint(), std::runtime_error);

    coordinator.Reset();
    EXPECT_TRUE(coordinator.IsValid());
    coordinator.Step(1);
    EXPECT_EQ(coordinator.Frame(), 1u);
}

TEST(TestIpcBatchShardCoordinator,
     runtime_options_and_output_flags_secondary_rollback_failure_requires_repair_then_reset) {
    std::vector<FaultInjectingShardEndpoint> shards;
    shards.emplace_back(0);
    shards.emplace_back(1);
    shards.emplace_back(2);
    auto coordinator = MakeCoordinator(shards);

    // Clean rollback on SetRuntimeOptions failure: stays Healthy.
    const gobot::IpcBatchSolverRuntimeOptions updated{32, 12, 5.0e-4, true};
    shards[2].fail_runtime_options_remaining = 1;
    EXPECT_THROW(coordinator.SetRuntimeOptions(updated), std::runtime_error);
    EXPECT_TRUE(coordinator.IsValid());
    EXPECT_EQ(coordinator.TransactionState(),
              gobot::IpcBatchTransactionState::Healthy);
    EXPECT_EQ(shards[0].runtime_options.newton_max_iterations, 16u);
    EXPECT_EQ(shards[1].runtime_options.newton_max_iterations, 16u);
    EXPECT_EQ(shards[2].runtime_options.newton_max_iterations, 16u);

    struct RollbackFailShard final : public gobot::IpcBatchShardEndpoint {
        bool valid{true};
        bool fail_next_options{false};
        bool fail_second_options{false};
        bool fail_second_flags{false};
        int opt_calls{0};
        int flag_calls{0};
        gobot::IpcBatchSolverRuntimeOptions options{16, 8, 1.0e-3, true};
        std::uint32_t flags{gobot::IpcBatchSolverOutputAll};
        void StepDevice(std::uint32_t) override {}
        void ResetDevice() override {}
        void CaptureDeviceCheckpoint() override {}
        void RewindDeviceCheckpoint() override {}
        void CommitDeviceCheckpoint() override {}
        void SetOutputFlags(std::uint32_t value) override {
            ++flag_calls;
            if (fail_second_flags && flag_calls == 2) {
                throw std::runtime_error("secondary output_flags rollback error");
            }
            flags = value;
        }
        void RefreshOutputs(std::uint32_t) override {}
        void SetRuntimeOptions(
                const gobot::IpcBatchSolverRuntimeOptions& value) override {
            ++opt_calls;
            if (fail_next_options) {
                fail_next_options = false;
                throw std::runtime_error("primary runtime_options error");
            }
            if (fail_second_options && opt_calls == 2) {
                throw std::runtime_error(
                        "secondary runtime_options rollback error");
            }
            options = value;
        }
        bool IsValid() const override { return valid; }
        gobot::IpcBatchShardDiagnostics GetSolverDiagnostics() const override {
            gobot::IpcBatchShardDiagnostics d;
            d.newton_converged = true;
            d.linear_system_converged = true;
            return d;
        }
    };

    RollbackFailShard s0;
    RollbackFailShard s1;
    s0.fail_second_options = true;
    s1.fail_next_options = true;
    gobot::IpcBatchShardCoordinator split_coord;
    split_coord.Initialize(
            {&s0, &s1},
            gobot::IpcBatchSolverRuntimeOptions{16, 8, 1.0e-3, true},
            gobot::IpcBatchSolverOutputAll);
    try {
        split_coord.SetRuntimeOptions(updated);
        FAIL() << "Expected SetRuntimeOptions to throw";
    } catch (const std::runtime_error& error) {
        const std::string message = error.what();
        EXPECT_NE(message.find("primary runtime_options error"),
                  std::string::npos);
        EXPECT_NE(message.find("secondary runtime_options rollback error"),
                  std::string::npos);
    }
    EXPECT_TRUE(s0.IsValid());
    EXPECT_TRUE(s1.IsValid());
    EXPECT_FALSE(split_coord.IsValid());
    EXPECT_TRUE(split_coord.RuntimeOptionsSplit());
    EXPECT_EQ(split_coord.TransactionState(),
              gobot::IpcBatchTransactionState::NeedsConfigRepair);
    EXPECT_THROW(split_coord.Step(1), std::runtime_error);
    EXPECT_THROW(split_coord.CaptureCheckpoint(), std::runtime_error);
    EXPECT_THROW(split_coord.Reset(), std::runtime_error);

    // Failed repair attempt leaves state in NeedsConfigRepair.
    s1.fail_next_options = true;
    EXPECT_THROW(split_coord.SetRuntimeOptions(updated), std::runtime_error);
    EXPECT_EQ(split_coord.TransactionState(),
              gobot::IpcBatchTransactionState::NeedsConfigRepair);
    EXPECT_THROW(split_coord.Reset(), std::runtime_error);

    // Successful uniform repair transitions NeedsConfigRepair -> NeedsReset.
    split_coord.SetRuntimeOptions(updated);
    EXPECT_FALSE(split_coord.RuntimeOptionsSplit());
    EXPECT_EQ(split_coord.TransactionState(),
              gobot::IpcBatchTransactionState::NeedsReset);
    EXPECT_FALSE(split_coord.IsValid());
    EXPECT_THROW(split_coord.Step(1), std::runtime_error);

    // Reset after uniform repair restores Healthy.
    split_coord.Reset();
    EXPECT_TRUE(split_coord.IsValid());
    EXPECT_EQ(split_coord.TransactionState(),
              gobot::IpcBatchTransactionState::Healthy);
    split_coord.Step(1);
    EXPECT_EQ(split_coord.Frame(), 1u);

    // OutputFlags secondary rollback failure follows the same contract.
    RollbackFailShard f0;
    FaultInjectingShardEndpoint f1(1);
    f0.fail_second_flags = true;
    f1.fail_output_flags_remaining = 1;
    gobot::IpcBatchShardCoordinator flag_coord;
    flag_coord.Initialize(
            {&f0, &f1},
            gobot::IpcBatchSolverRuntimeOptions{16, 8, 1.0e-3, true},
            gobot::IpcBatchSolverOutputAll);
    const std::uint32_t reduced =
            gobot::IpcBatchSolverOutputAll &
            ~gobot::IpcBatchSolverOutputDeformableContactForces;
    EXPECT_THROW(flag_coord.SetOutputFlags(reduced), std::runtime_error);
    EXPECT_TRUE(f0.IsValid());
    EXPECT_TRUE(f1.IsValid());
    EXPECT_FALSE(flag_coord.IsValid());
    EXPECT_TRUE(flag_coord.OutputFlagsSplit());
    EXPECT_EQ(flag_coord.TransactionState(),
              gobot::IpcBatchTransactionState::NeedsConfigRepair);
    EXPECT_THROW(flag_coord.Step(1), std::runtime_error);
    EXPECT_THROW(flag_coord.Reset(), std::runtime_error);
    flag_coord.SetOutputFlags(gobot::IpcBatchSolverOutputAll);
    EXPECT_EQ(flag_coord.TransactionState(),
              gobot::IpcBatchTransactionState::NeedsReset);
    flag_coord.Reset();
    EXPECT_TRUE(flag_coord.IsValid());
}

TEST(TestIpcBatchShardCoordinator,
     local_step_failure_without_checkpoint_isolates_and_selectively_recovers) {
    std::vector<FaultInjectingShardEndpoint> shards;
    shards.emplace_back(0);
    shards.emplace_back(1);
    shards.emplace_back(2);
    auto coordinator = MakeCoordinator(shards);

    coordinator.Step(2);
    shards[1].fail_step = true;
    EXPECT_THROW(coordinator.Step(1), std::runtime_error);
    EXPECT_FALSE(coordinator.IsValid());
    EXPECT_EQ(coordinator.TransactionState(),
              gobot::IpcBatchTransactionState::StepFailedResetOnly);
    EXPECT_EQ(coordinator.FailureScope(),
              gobot::IpcBatchFailureScope::ShardLocal);
    EXPECT_EQ(coordinator.FailingShardIndex(), 1u);
    EXPECT_EQ(coordinator.FailingShardIndices(),
              (std::vector<std::size_t>{1u}));

    // Healthy shards 0 and 2 completed stepping and exported outputs.
    EXPECT_EQ(coordinator.ShardState(0).frame, 3u);
    EXPECT_EQ(coordinator.ShardState(0).status,
              gobot::IpcBatchShardStatus::Healthy);
    EXPECT_TRUE(coordinator.ShardState(0).outputs_exported);
    EXPECT_TRUE(coordinator.IsShardValid(0));

    EXPECT_EQ(coordinator.ShardState(1).frame, 2u);
    EXPECT_EQ(coordinator.ShardState(1).status,
              gobot::IpcBatchShardStatus::StepFailedResetOnly);
    EXPECT_EQ(coordinator.ShardState(1).failure_scope,
              gobot::IpcBatchFailureScope::ShardLocal);
    EXPECT_FALSE(coordinator.ShardState(1).outputs_exported);
    EXPECT_FALSE(coordinator.IsShardValid(1));

    EXPECT_EQ(coordinator.ShardState(2).frame, 3u);
    EXPECT_EQ(coordinator.ShardState(2).status,
              gobot::IpcBatchShardStatus::Healthy);
    EXPECT_TRUE(coordinator.ShardState(2).outputs_exported);
    EXPECT_TRUE(coordinator.IsShardValid(2));

    // Empty reset and resetting only a healthy shard must NOT clear shard 1's fault.
    const std::vector<std::size_t> empty_indices{};
    coordinator.ResetShards(empty_indices);
    EXPECT_FALSE(coordinator.IsValid());
    EXPECT_EQ(coordinator.FailingShardIndex(), 1u);

    const std::vector<std::size_t> shard0_only{0u};
    coordinator.ResetShards(shard0_only);
    EXPECT_EQ(coordinator.ShardState(0).frame, 0u);
    EXPECT_FALSE(coordinator.IsValid());
    EXPECT_EQ(coordinator.FailingShardIndex(), 1u);
    EXPECT_EQ(coordinator.FailingShardIndices(),
              (std::vector<std::size_t>{1u}));
    const int shard2_steps_before = shards[2].step_calls;
    EXPECT_THROW(coordinator.Step(1), std::runtime_error);
    EXPECT_EQ(shards[2].step_calls, shard2_steps_before);

    // Resetting the faulted shard clears the batch fault latch while preserving
    // heterogeneous frames [0, 0, 3].
    const std::vector<std::size_t> shard1_only{1u};
    coordinator.ResetShards(shard1_only);
    EXPECT_TRUE(coordinator.IsValid());
    EXPECT_EQ(coordinator.TransactionState(),
              gobot::IpcBatchTransactionState::Healthy);
    EXPECT_EQ(coordinator.FailureScope(), gobot::IpcBatchFailureScope::None);
    EXPECT_EQ(coordinator.FailingShardIndex(),
              gobot::IpcBatchShardCoordinator::kNoFailingShard);
    EXPECT_EQ(coordinator.ShardState(0).frame, 0u);
    EXPECT_EQ(coordinator.ShardState(1).frame, 0u);
    EXPECT_EQ(coordinator.ShardState(2).frame, 3u);
    EXPECT_EQ(coordinator.Frame(), 3u);

    coordinator.Step(1);
    EXPECT_EQ(coordinator.ShardState(0).frame, 1u);
    EXPECT_EQ(coordinator.ShardState(1).frame, 1u);
    EXPECT_EQ(coordinator.ShardState(2).frame, 4u);
    EXPECT_EQ(coordinator.Frame(), 4u);
}

TEST(TestIpcBatchShardCoordinator,
     multi_shard_local_failures_report_all_and_rewind_heterogeneous_frames) {
    std::vector<FaultInjectingShardEndpoint> shards;
    shards.emplace_back(0);
    shards.emplace_back(1);
    shards.emplace_back(2);
    auto coordinator = MakeCoordinator(shards);

    // Produce heterogeneous shard frames [5, 0, 2].
    coordinator.Step(3);
    const std::vector<std::size_t> reset_2{2u};
    coordinator.ResetShards(reset_2);
    coordinator.Step(2);
    const std::vector<std::size_t> reset_1{1u};
    coordinator.ResetShards(reset_1);
    ASSERT_EQ(coordinator.ShardState(0).frame, 5u);
    ASSERT_EQ(coordinator.ShardState(1).frame, 0u);
    ASSERT_EQ(coordinator.ShardState(2).frame, 2u);
    ASSERT_EQ(coordinator.Frame(), 5u);

    coordinator.CaptureCheckpoint();
    shards[0].fail_step = true;
    shards[0].injected_failure_kind =
            gobot::IpcSolverFailureKind::LineSearchLimit;
    shards[2].fail_step = true;
    shards[2].injected_failure_kind =
            gobot::IpcSolverFailureKind::LinearSystemLimit;
    shards[2].injected_linear_system_converged = false;

    EXPECT_THROW(coordinator.Step(1), std::runtime_error);
    EXPECT_FALSE(coordinator.IsValid());
    EXPECT_EQ(coordinator.TransactionState(),
              gobot::IpcBatchTransactionState::StepFailedRewindable);
    EXPECT_EQ(coordinator.FailureScope(),
              gobot::IpcBatchFailureScope::ShardLocal);
    EXPECT_EQ(coordinator.FailingShardIndex(), 0u);
    EXPECT_EQ(coordinator.FailingShardIndices(),
              (std::vector<std::size_t>{0u, 2u}));
    EXPECT_EQ(coordinator.Frame(), 5u);
    EXPECT_FALSE(coordinator.ShardState(0).outputs_exported);
    EXPECT_TRUE(coordinator.ShardState(1).outputs_exported);
    EXPECT_EQ(coordinator.ShardState(1).frame, 1u);
    EXPECT_FALSE(coordinator.ShardState(2).outputs_exported);

    coordinator.RewindCheckpoint();
    EXPECT_TRUE(coordinator.IsValid());
    EXPECT_EQ(coordinator.FailureScope(), gobot::IpcBatchFailureScope::None);
    EXPECT_EQ(coordinator.ShardState(0).frame, 5u);
    EXPECT_EQ(coordinator.ShardState(1).frame, 0u);
    EXPECT_EQ(coordinator.ShardState(2).frame, 2u);
    EXPECT_TRUE(coordinator.ShardState(0).outputs_exported);
    EXPECT_TRUE(coordinator.ShardState(1).outputs_exported);
    EXPECT_TRUE(coordinator.ShardState(2).outputs_exported);
    coordinator.CommitCheckpoint();

    // Non-monotonic aggregate frame after resetting highest-frame shard.
    const std::vector<std::size_t> reset_0{0u};
    coordinator.ResetShards(reset_0);
    EXPECT_EQ(coordinator.ShardState(0).frame, 0u);
    EXPECT_EQ(coordinator.ShardState(2).frame, 2u);
    EXPECT_EQ(coordinator.Frame(), 2u);
}

TEST(TestIpcBatchShardCoordinator,
     global_and_unclassified_step_failures_stop_immediately_and_escalate_all) {
    auto verify_escalation = [](auto configure_shard1, bool with_checkpoint) {
        std::vector<FaultInjectingShardEndpoint> shards;
        shards.emplace_back(0);
        shards.emplace_back(1);
        shards.emplace_back(2);
        auto coordinator = MakeCoordinator(shards);
        coordinator.Step(1);
        if (with_checkpoint) {
            coordinator.CaptureCheckpoint();
        }
        const int shard2_steps_before = shards[2].step_calls;
        configure_shard1(shards[1]);

        EXPECT_ANY_THROW(coordinator.Step(1));
        // Must stop immediately after shard 1 without touching shard 2.
        EXPECT_EQ(shards[2].step_calls, shard2_steps_before);
        EXPECT_FALSE(coordinator.IsValid());
        EXPECT_FALSE(coordinator.CheckpointActive());
        EXPECT_EQ(coordinator.TransactionState(),
                  gobot::IpcBatchTransactionState::NeedsReset);
        EXPECT_EQ(coordinator.FailureScope(),
                  gobot::IpcBatchFailureScope::BatchGlobal);
        EXPECT_EQ(coordinator.FailingShardIndex(), 1u);
        EXPECT_EQ(coordinator.FailingShardIndices(),
                  (std::vector<std::size_t>{0u, 1u, 2u}));
        for (std::size_t i = 0; i < 3; ++i) {
            EXPECT_EQ(coordinator.ShardState(i).status,
                      gobot::IpcBatchShardStatus::NeedsReset);
            EXPECT_EQ(coordinator.ShardState(i).failure_scope,
                      gobot::IpcBatchFailureScope::BatchGlobal);
            EXPECT_FALSE(coordinator.ShardState(i).outputs_exported);
            EXPECT_FALSE(coordinator.IsShardValid(i));
        }

        // Resetting only shard 1 must NOT unlock the batch after global escalation.
        const std::vector<std::size_t> reset_1{1u};
        coordinator.ResetShards(reset_1);
        EXPECT_FALSE(coordinator.IsValid());
        EXPECT_EQ(coordinator.FailingShardIndices(),
                  (std::vector<std::size_t>{0u, 2u}));
        EXPECT_THROW(coordinator.Step(1), std::runtime_error);

        // Full reset (or resetting remaining shards) restores healthy operation.
        coordinator.Reset();
        EXPECT_TRUE(coordinator.IsValid());
        EXPECT_EQ(coordinator.FailureScope(),
                  gobot::IpcBatchFailureScope::None);
        coordinator.Step(1);
        EXPECT_EQ(coordinator.Frame(), 1u);
    };

    // 1. Explicit BatchGlobal (CUDA/device/sync/buffer error), with and without checkpoint.
    for (bool with_cp : {false, true}) {
        verify_escalation(
                [](FaultInjectingShardEndpoint& s) {
                    s.step_fault_mode =
                            FaultInjectingShardEndpoint::StepFaultMode::BatchGlobal;
                    s.injected_failure_message = "CUDA illegal memory access";
                },
                with_cp);
    }

    // 2. Plain std::runtime_error (unclassified), even with NewtonLimit diagnostics.
    verify_escalation(
            [](FaultInjectingShardEndpoint& s) {
                s.step_fault_mode = FaultInjectingShardEndpoint::StepFaultMode::
                        UnclassifiedStdException;
                s.injected_failure_kind =
                        gobot::IpcSolverFailureKind::NewtonLimit;
            },
            false);

    // 3. Unknown non-std::exception.
    verify_escalation(
            [](FaultInjectingShardEndpoint& s) {
                s.step_fault_mode = FaultInjectingShardEndpoint::StepFaultMode::
                        UnknownNonStdException;
            },
            false);

    // 4. Silent invalidation without exception.
    verify_escalation(
            [](FaultInjectingShardEndpoint& s) {
                s.step_fault_mode = FaultInjectingShardEndpoint::StepFaultMode::
                        SilentInvalidation;
            },
            false);

    // 5. Untrusted diagnostics: NonFinite / Unexpected / None / CUDA message marker /
    // contradictory valid endpoint / contradictory converged flags / throwing diagnostics.
    for (gobot::IpcSolverFailureKind non_isolable :
         {gobot::IpcSolverFailureKind::None,
          gobot::IpcSolverFailureKind::NonFinite,
          gobot::IpcSolverFailureKind::Unexpected}) {
        verify_escalation(
                [non_isolable](FaultInjectingShardEndpoint& s) {
                    s.step_fault_mode = FaultInjectingShardEndpoint::
                            StepFaultMode::ShardLocal;
                    s.injected_failure_kind = non_isolable;
                },
                false);
    }
    verify_escalation(
            [](FaultInjectingShardEndpoint& s) {
                s.step_fault_mode =
                        FaultInjectingShardEndpoint::StepFaultMode::ShardLocal;
                s.injected_failure_kind =
                        gobot::IpcSolverFailureKind::LinearSystemBreakdown;
                s.injected_linear_system_converged = false;
                s.injected_failure_message = "CUDA out of memory during PCG";
            },
            false);
    verify_escalation(
            [](FaultInjectingShardEndpoint& s) {
                s.step_fault_mode = FaultInjectingShardEndpoint::StepFaultMode::
                        ShardLocalWithValidEndpoint;
            },
            false);
    verify_escalation(
            [](FaultInjectingShardEndpoint& s) {
                s.step_fault_mode =
                        FaultInjectingShardEndpoint::StepFaultMode::ShardLocal;
                s.injected_newton_converged = true;
                s.injected_linear_system_converged = true;
            },
            false);
    verify_escalation(
            [](FaultInjectingShardEndpoint& s) {
                s.step_fault_mode = FaultInjectingShardEndpoint::StepFaultMode::
                        ShardLocalWithThrowingDiagnostics;
            },
            false);

    // 6. Mixed step: shard 0 fails ShardLocal, shard 1 fails BatchGlobal ->
    // stops before shard 2 and escalates ALL shards.
    {
        std::vector<FaultInjectingShardEndpoint> shards;
        shards.emplace_back(0);
        shards.emplace_back(1);
        shards.emplace_back(2);
        auto coordinator = MakeCoordinator(shards);
        shards[0].fail_step = true;
        shards[1].step_fault_mode =
                FaultInjectingShardEndpoint::StepFaultMode::BatchGlobal;
        shards[1].injected_failure_message = "CUDA sync error on shard 1";
        EXPECT_THROW(coordinator.Step(1), std::runtime_error);
        EXPECT_EQ(shards[2].step_calls, 0);
        EXPECT_EQ(coordinator.FailureScope(),
                  gobot::IpcBatchFailureScope::BatchGlobal);
        EXPECT_EQ(coordinator.FailingShardIndices(),
                  (std::vector<std::size_t>{0u, 1u, 2u}));
        for (std::size_t i = 0; i < 3; ++i) {
            EXPECT_FALSE(coordinator.ShardState(i).outputs_exported);
        }
    }
}

TEST(TestIpcBatchShardCoordinator,
     partial_reset_guards_and_mid_reset_failure_semantics) {
    std::vector<FaultInjectingShardEndpoint> shards;
    shards.emplace_back(0);
    shards.emplace_back(1);
    shards.emplace_back(2);
    auto coordinator = MakeCoordinator(shards);

    coordinator.Step(3);
    // Out-of-range and duplicate indices fail atomically with zero side effects.
    const std::vector<std::size_t> out_of_range{3u};
    const std::vector<std::size_t> duplicate{1u, 1u};
    EXPECT_THROW(coordinator.ResetShards(out_of_range), std::invalid_argument);
    EXPECT_THROW(coordinator.ResetShards(duplicate), std::invalid_argument);
    EXPECT_TRUE(coordinator.IsValid());
    EXPECT_EQ(shards[0].reset_calls, 0);
    EXPECT_EQ(shards[1].reset_calls, 0);
    EXPECT_EQ(shards[2].reset_calls, 0);

    // Active checkpoint rejects proper subset reset, allows full reset.
    coordinator.CaptureCheckpoint();
    const std::vector<std::size_t> subset{1u};
    EXPECT_THROW(coordinator.ResetShards(subset), std::runtime_error);
    EXPECT_TRUE(coordinator.CheckpointActive());
    EXPECT_TRUE(coordinator.IsValid());
    const std::vector<std::size_t> all_shards{0u, 1u, 2u};
    coordinator.ResetShards(all_shards);
    EXPECT_FALSE(coordinator.CheckpointActive());
    EXPECT_EQ(coordinator.Frame(), 0u);

    // Mid-reset local failure on {1, 2}: shard 0 untouched, shard 1 truthfully
    // reset to frame 0, shard 2 latched NeedsReset and blocks Step().
    coordinator.Step(4);
    shards[2].fail_reset = true;
    const std::vector<std::size_t> reset_1_2{1u, 2u};
    EXPECT_THROW(coordinator.ResetShards(reset_1_2), std::runtime_error);
    EXPECT_FALSE(coordinator.IsValid());
    EXPECT_EQ(coordinator.TransactionState(),
              gobot::IpcBatchTransactionState::NeedsReset);
    EXPECT_EQ(coordinator.FailureScope(),
              gobot::IpcBatchFailureScope::ShardLocal);
    EXPECT_EQ(coordinator.FailingShardIndex(), 2u);
    EXPECT_EQ(coordinator.FailingShardIndices(),
              (std::vector<std::size_t>{2u}));
    EXPECT_EQ(coordinator.ShardState(0).frame, 4u);
    EXPECT_EQ(coordinator.ShardState(0).status,
              gobot::IpcBatchShardStatus::Healthy);
    EXPECT_EQ(coordinator.ShardState(1).frame, 0u);
    EXPECT_EQ(coordinator.ShardState(1).status,
              gobot::IpcBatchShardStatus::Healthy);
    EXPECT_EQ(coordinator.ShardState(2).frame, 4u);
    EXPECT_EQ(coordinator.ShardState(2).status,
              gobot::IpcBatchShardStatus::NeedsReset);
    EXPECT_FALSE(coordinator.ShardState(2).outputs_exported);
    EXPECT_THROW(coordinator.Step(1), std::runtime_error);

    const std::vector<std::size_t> reset_2{2u};
    coordinator.ResetShards(reset_2);
    EXPECT_TRUE(coordinator.IsValid());
    EXPECT_EQ(coordinator.ShardState(0).frame, 4u);
    EXPECT_EQ(coordinator.ShardState(1).frame, 0u);
    EXPECT_EQ(coordinator.ShardState(2).frame, 0u);

    // Mid-reset BatchGlobal failure escalates ALL shards.
    shards[2].fail_reset_global = true;
    EXPECT_THROW(coordinator.ResetShards(reset_1_2), std::runtime_error);
    EXPECT_FALSE(coordinator.IsValid());
    EXPECT_EQ(coordinator.FailureScope(),
              gobot::IpcBatchFailureScope::BatchGlobal);
    EXPECT_EQ(coordinator.FailingShardIndices(),
              (std::vector<std::size_t>{0u, 1u, 2u}));
    for (std::size_t i = 0; i < 3; ++i) {
        EXPECT_EQ(coordinator.ShardState(i).status,
                  gobot::IpcBatchShardStatus::NeedsReset);
        EXPECT_FALSE(coordinator.ShardState(i).outputs_exported);
    }
    coordinator.Reset();
    EXPECT_TRUE(coordinator.IsValid());

    // Full reset failing mid-way while checkpoint active marks remaining
    // unvisited shards NeedsReset so no dangling checkpoint slot survives.
    coordinator.Step(2);
    coordinator.CaptureCheckpoint();
    shards[1].reset_fault_mode =
            FaultInjectingShardEndpoint::ResetFaultMode::ShardLocal;
    EXPECT_THROW(coordinator.Reset(), std::runtime_error);
    EXPECT_FALSE(coordinator.CheckpointActive());
    EXPECT_FALSE(coordinator.IsValid());
    EXPECT_EQ(coordinator.ShardState(0).status,
              gobot::IpcBatchShardStatus::Healthy);
    EXPECT_EQ(coordinator.ShardState(1).status,
              gobot::IpcBatchShardStatus::NeedsReset);
    EXPECT_EQ(coordinator.ShardState(2).status,
              gobot::IpcBatchShardStatus::NeedsReset);
    EXPECT_THROW(coordinator.CaptureCheckpoint(), std::runtime_error);
    coordinator.Reset();
    EXPECT_TRUE(coordinator.IsValid());
}

TEST(TestIpcBatchShardCoordinator,
     unclassified_and_consumed_cuda_reset_failures_escalate_batch_global) {
    auto verify_global_reset_escalation =
            [](auto configure_shard, bool full_reset, bool with_checkpoint) {
                std::vector<FaultInjectingShardEndpoint> shards;
                shards.emplace_back(0);
                shards.emplace_back(1);
                shards.emplace_back(2);
                auto coordinator = MakeCoordinator(shards);

                coordinator.Step(3);
                if (with_checkpoint) {
                    coordinator.CaptureCheckpoint();
                }
                const std::size_t target_shard = full_reset ? 1u : 2u;
                configure_shard(shards[target_shard]);

                if (full_reset) {
                    EXPECT_ANY_THROW(coordinator.Reset());
                } else {
                    const std::vector<std::size_t> subset{1u, 2u};
                    EXPECT_ANY_THROW(coordinator.ResetShards(subset));
                }

                EXPECT_FALSE(coordinator.IsValid());
                EXPECT_FALSE(coordinator.CheckpointActive());
                EXPECT_EQ(coordinator.TransactionState(),
                          gobot::IpcBatchTransactionState::NeedsReset);
                EXPECT_EQ(coordinator.FailureScope(),
                          gobot::IpcBatchFailureScope::BatchGlobal);
                EXPECT_EQ(coordinator.FailingShardIndex(), target_shard);
                EXPECT_EQ(coordinator.FailingShardIndices(),
                          (std::vector<std::size_t>{0u, 1u, 2u}));
                for (std::size_t i = 0; i < 3; ++i) {
                    EXPECT_EQ(coordinator.ShardState(i).status,
                              gobot::IpcBatchShardStatus::NeedsReset);
                    EXPECT_EQ(coordinator.ShardState(i).failure_scope,
                              gobot::IpcBatchFailureScope::BatchGlobal);
                    EXPECT_FALSE(coordinator.ShardState(i).outputs_exported);
                    EXPECT_FALSE(coordinator.IsShardValid(i));
                }

                // Resetting only the failing shard must NOT unlock the batch.
                const std::vector<std::size_t> only_target{target_shard};
                coordinator.ResetShards(only_target);
                EXPECT_FALSE(coordinator.IsValid());
                EXPECT_THROW(coordinator.Step(1), std::runtime_error);

                // Full reset restores healthy operation across all shards.
                coordinator.Reset();
                EXPECT_TRUE(coordinator.IsValid());
                EXPECT_EQ(coordinator.FailureScope(),
                          gobot::IpcBatchFailureScope::None);
                coordinator.Step(1);
                EXPECT_EQ(coordinator.Frame(), 1u);
            };

    const std::vector<std::pair<bool, bool>> paths{
            {false, false},  // ResetShards (no checkpoint)
            {true, false},   // full Reset (no checkpoint)
            {true, true},    // full Reset (active checkpoint)
    };
    for (const auto [full_reset, with_checkpoint] : paths) {
        // 1. Plain unclassified std::runtime_error.
        verify_global_reset_escalation(
                [](FaultInjectingShardEndpoint& s) {
                    s.reset_fault_mode = FaultInjectingShardEndpoint::
                            ResetFaultMode::UnclassifiedStdException;
                    s.injected_reset_message = "unclassified reset error";
                },
                full_reset, with_checkpoint);

        // 2. Consumed CUDA error state rethrown as plain std::runtime_error
        //    (cudaGetLastError() already cleared, no "cuda" token in message).
        verify_global_reset_escalation(
                [](FaultInjectingShardEndpoint& s) {
                    s.simulated_pending_cuda_error = 700;
                    s.reset_fault_mode = FaultInjectingShardEndpoint::
                            ResetFaultMode::ConsumedCudaStdException;
                },
                full_reset, with_checkpoint);

        // 3. Unknown non-std::exception.
        verify_global_reset_escalation(
                [](FaultInjectingShardEndpoint& s) {
                    s.reset_fault_mode = FaultInjectingShardEndpoint::
                            ResetFaultMode::UnknownNonStdException;
                },
                full_reset, with_checkpoint);

        // 4. Explicit BatchGlobal failure.
        verify_global_reset_escalation(
                [](FaultInjectingShardEndpoint& s) {
                    s.reset_fault_mode = FaultInjectingShardEndpoint::
                            ResetFaultMode::BatchGlobal;
                    s.injected_reset_message =
                            "CUDA sync failure during shard reset";
                },
                full_reset, with_checkpoint);

        // 5. Silent invalidation (returns normally while invalid).
        verify_global_reset_escalation(
                [](FaultInjectingShardEndpoint& s) {
                    s.reset_fault_mode = FaultInjectingShardEndpoint::
                            ResetFaultMode::SilentInvalidation;
                },
                full_reset, with_checkpoint);

        // 6. ShardLocal exception carrying a global device error marker.
        verify_global_reset_escalation(
                [](FaultInjectingShardEndpoint& s) {
                    s.reset_fault_mode = FaultInjectingShardEndpoint::
                            ResetFaultMode::ShardLocalWithGlobalMarker;
                    s.injected_reset_message =
                            "recover failed: CUDA out of memory";
                },
                full_reset, with_checkpoint);

        // 7. ShardLocal exception when endpoint diagnostics cannot be read.
        verify_global_reset_escalation(
                [](FaultInjectingShardEndpoint& s) {
                    s.reset_fault_mode = FaultInjectingShardEndpoint::
                            ResetFaultMode::ShardLocalWithThrowingDiagnostics;
                },
                full_reset, with_checkpoint);

        // 8. Normal return followed by unreadable diagnostics.
        verify_global_reset_escalation(
                [](FaultInjectingShardEndpoint& s) {
                    s.reset_fault_mode = FaultInjectingShardEndpoint::
                            ResetFaultMode::ThrowingDiagnosticsAfterReturn;
                },
                full_reset, with_checkpoint);
    }

    // Verified single-World ShardLocal failure during full Reset without
    // active checkpoint stays isolated to the failing shard.
    {
        std::vector<FaultInjectingShardEndpoint> shards;
        shards.emplace_back(0);
        shards.emplace_back(1);
        shards.emplace_back(2);
        auto coordinator = MakeCoordinator(shards);
        coordinator.Step(3);
        shards[1].reset_fault_mode =
                FaultInjectingShardEndpoint::ResetFaultMode::ShardLocal;
        shards[1].injected_reset_message =
                "shard 1 initial checkpoint dump missing";
        EXPECT_THROW(coordinator.Reset(), std::runtime_error);
        EXPECT_FALSE(coordinator.IsValid());
        EXPECT_EQ(coordinator.FailureScope(),
                  gobot::IpcBatchFailureScope::ShardLocal);
        EXPECT_EQ(coordinator.FailingShardIndices(),
                  (std::vector<std::size_t>{1u}));
        EXPECT_EQ(coordinator.ShardState(0).frame, 0u);
        EXPECT_EQ(coordinator.ShardState(0).status,
                  gobot::IpcBatchShardStatus::Healthy);
        EXPECT_EQ(coordinator.ShardState(1).status,
                  gobot::IpcBatchShardStatus::NeedsReset);
        EXPECT_EQ(coordinator.ShardState(2).frame, 3u);
        EXPECT_EQ(coordinator.ShardState(2).status,
                  gobot::IpcBatchShardStatus::Healthy);
    }
}
