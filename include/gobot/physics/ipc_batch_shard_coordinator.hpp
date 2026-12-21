/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "gobot/physics/ipc_batch_solver_module_api.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace gobot {

enum class IpcBatchTransactionState : std::uint8_t {
    Healthy = 0,
    StepFailedRewindable,
    StepFailedResetOnly,
    NeedsReset,
    NeedsConfigRepair,
};

struct IpcBatchShardDiagnostics {
    std::uint64_t frame{0};
    IpcSolverPipelineStage stage{IpcSolverPipelineStage::None};
    IpcSolverFailureKind failure_kind{IpcSolverFailureKind::None};
    std::uint32_t newton_iterations{0};
    std::uint32_t line_search_iterations_total{0};
    std::uint32_t line_search_iterations_max{0};
    std::uint32_t pcg_iterations_total{0};
    std::uint32_t pcg_iterations_max{0};
    std::uint32_t pcg_iterations_last{0};
    double pcg_relative_residual{0.0};
    double minimum_step_length{1.0};
    bool newton_converged{false};
    bool linear_system_converged{true};
    bool strict_mode{false};
    bool recovered{false};
    std::string failure_message;
};

class IpcBatchShardEndpoint {
public:
    virtual ~IpcBatchShardEndpoint() = default;

    virtual void StepDevice(std::uint32_t steps) = 0;
    virtual void ResetDevice() = 0;
    virtual void CaptureDeviceCheckpoint() = 0;
    virtual void RewindDeviceCheckpoint() = 0;
    virtual void CommitDeviceCheckpoint() = 0;
    virtual void SetOutputFlags(std::uint32_t output_flags) = 0;
    virtual void RefreshOutputs(std::uint32_t output_flags) = 0;
    virtual void SetRuntimeOptions(
            const IpcBatchSolverRuntimeOptions& options) = 0;
    virtual bool IsValid() const = 0;
    virtual IpcBatchShardDiagnostics GetSolverDiagnostics() const = 0;
};

class IpcBatchShardCoordinator final {
public:
    static constexpr std::size_t kNoFailingShard =
            static_cast<std::size_t>(-1);

    IpcBatchShardCoordinator() = default;

    void Initialize(std::vector<IpcBatchShardEndpoint*> shards,
                    const IpcBatchSolverRuntimeOptions& initial_options,
                    std::uint32_t initial_output_flags) {
        if (shards.empty()) {
            throw std::runtime_error(
                    "IPC batch shard coordinator requires at least one shard");
        }
        ValidateRuntimeOptions(initial_options);
        ValidateOutputFlags(initial_output_flags);
        shards_ = std::move(shards);
        runtime_options_ = initial_options;
        output_flags_ = initial_output_flags;
        frame_ = 0;
        checkpoint_frame_.reset();
        transaction_state_ = IpcBatchTransactionState::Healthy;
        runtime_options_split_ = false;
        output_flags_split_ = false;
        failing_shard_index_ = kNoFailingShard;
        last_transaction_error_.clear();
        if (!AllShardsValid()) {
            const std::size_t bad = FirstInvalidShardIndex();
            transaction_state_ = IpcBatchTransactionState::NeedsReset;
            failing_shard_index_ = bad;
            last_transaction_error_ =
                    "IPC batch shard initialized in an invalid state";
        }
        UpdateDiagnostics();
    }

    void Step(std::uint32_t steps) {
        if (steps == 0) {
            throw std::runtime_error("libuipc step count must be positive");
        }
        RequireHealthyFor("step");
        failing_shard_index_ = kNoFailingShard;
        last_transaction_error_.clear();
        for (std::size_t index = 0; index < shards_.size(); ++index) {
            try {
                shards_[index]->StepDevice(steps);
            } catch (const std::exception& error) {
                LatchStepFailure(index, error.what());
                throw;
            } catch (...) {
                LatchStepFailure(
                        index, "unknown libuipc batch shard step failure");
                throw;
            }
            if (!shards_[index]->IsValid()) {
                const std::string message =
                        "libuipc batch shard became invalid while stepping";
                LatchStepFailure(index, message);
                throw std::runtime_error(message);
            }
        }
        frame_ += steps;
        UpdateDiagnostics();
    }

    void CaptureCheckpoint() {
        RequireHealthyFor("capture checkpoint");
        if (checkpoint_frame_.has_value()) {
            throw std::runtime_error(
                    "libuipc batch checkpoint slot is already active");
        }
        for (std::size_t index = 0; index < shards_.size(); ++index) {
            try {
                shards_[index]->CaptureDeviceCheckpoint();
            } catch (const std::exception& error) {
                HandleCaptureFailure(index, error.what());
                throw;
            } catch (...) {
                HandleCaptureFailure(
                        index,
                        "unknown libuipc batch checkpoint capture failure");
                throw;
            }
        }
        checkpoint_frame_ = frame_;
        failing_shard_index_ = kNoFailingShard;
        last_transaction_error_.clear();
        UpdateDiagnostics();
    }

    void RewindCheckpoint() {
        if (transaction_state_ ==
            IpcBatchTransactionState::NeedsConfigRepair) {
            throw std::runtime_error(
                    "cannot rewind checkpoint while batch shard configuration "
                    "is split; restore uniform configuration and reset, or "
                    "rebuild the session");
        }
        if (transaction_state_ == IpcBatchTransactionState::NeedsReset ||
            transaction_state_ ==
                    IpcBatchTransactionState::StepFailedResetOnly) {
            throw std::runtime_error(
                    "cannot rewind checkpoint in faulted batch state; reset or "
                    "rebuild the session");
        }
        if (!checkpoint_frame_.has_value()) {
            throw std::runtime_error(
                    "libuipc batch checkpoint slot is not active");
        }
        for (std::size_t index = 0; index < shards_.size(); ++index) {
            try {
                shards_[index]->RewindDeviceCheckpoint();
            } catch (const std::exception& error) {
                LatchResetRequired(index, error.what());
                throw;
            } catch (...) {
                LatchResetRequired(
                        index,
                        "unknown libuipc batch checkpoint rewind failure");
                throw;
            }
            if (!shards_[index]->IsValid()) {
                const std::string message =
                        "libuipc batch shard remained invalid after checkpoint "
                        "rewind";
                LatchResetRequired(index, message);
                throw std::runtime_error(message);
            }
        }
        frame_ = *checkpoint_frame_;
        failing_shard_index_ = kNoFailingShard;
        transaction_state_ = IpcBatchTransactionState::Healthy;
        last_transaction_error_.clear();
        UpdateDiagnostics();
    }

    void CommitCheckpoint() {
        if (transaction_state_ ==
            IpcBatchTransactionState::StepFailedRewindable) {
            throw std::runtime_error(
                    "cannot commit checkpoint after a failed step; rewind "
                    "checkpoint or reset first");
        }
        RequireHealthyFor("commit checkpoint");
        if (!checkpoint_frame_.has_value()) {
            throw std::runtime_error(
                    "libuipc batch checkpoint slot is not active");
        }
        for (std::size_t index = 0; index < shards_.size(); ++index) {
            try {
                shards_[index]->CommitDeviceCheckpoint();
            } catch (const std::exception& error) {
                LatchResetRequired(index, error.what());
                throw;
            } catch (...) {
                LatchResetRequired(
                        index,
                        "unknown libuipc batch checkpoint commit failure");
                throw;
            }
        }
        checkpoint_frame_.reset();
        failing_shard_index_ = kNoFailingShard;
        last_transaction_error_.clear();
        UpdateDiagnostics();
    }

    void Reset() {
        if (transaction_state_ ==
                    IpcBatchTransactionState::NeedsConfigRepair ||
            runtime_options_split_ || output_flags_split_) {
            throw std::runtime_error(
                    "cannot reset batch session while shard configuration is "
                    "split; restore uniform configuration first or rebuild the "
                    "session");
        }
        for (std::size_t index = 0; index < shards_.size(); ++index) {
            try {
                shards_[index]->ResetDevice();
            } catch (const std::exception& error) {
                LatchResetRequired(index, error.what());
                throw;
            } catch (...) {
                LatchResetRequired(
                        index, "unknown libuipc batch shard reset failure");
                throw;
            }
            if (!shards_[index]->IsValid()) {
                const std::string message =
                        "libuipc batch shard remained invalid after reset";
                LatchResetRequired(index, message);
                throw std::runtime_error(message);
            }
        }
        frame_ = 0;
        checkpoint_frame_.reset();
        failing_shard_index_ = kNoFailingShard;
        transaction_state_ = IpcBatchTransactionState::Healthy;
        last_transaction_error_.clear();
        UpdateDiagnostics();
    }

    void SetRuntimeOptions(const IpcBatchSolverRuntimeOptions& options) {
        ValidateRuntimeOptions(options);
        const bool was_split = runtime_options_split_;
        const IpcBatchSolverRuntimeOptions previous = runtime_options_;
        for (std::size_t index = 0; index < shards_.size(); ++index) {
            try {
                shards_[index]->SetRuntimeOptions(options);
            } catch (const std::exception& error) {
                HandleRuntimeOptionsFailure(
                        index, error.what(), was_split, previous);
                throw;
            } catch (...) {
                HandleRuntimeOptionsFailure(
                        index,
                        "unknown libuipc runtime solver options failure",
                        was_split,
                        previous);
                throw;
            }
        }
        runtime_options_ = options;
        runtime_options_split_ = false;
        if (transaction_state_ ==
                    IpcBatchTransactionState::NeedsConfigRepair &&
            !output_flags_split_) {
            transaction_state_ = IpcBatchTransactionState::NeedsReset;
        }
        UpdateDiagnostics();
    }

    void SetOutputFlags(std::uint32_t output_flags) {
        ValidateOutputFlags(output_flags);
        const bool was_split = output_flags_split_;
        const std::uint32_t previous = output_flags_;
        for (std::size_t index = 0; index < shards_.size(); ++index) {
            try {
                shards_[index]->SetOutputFlags(output_flags);
            } catch (const std::exception& error) {
                HandleOutputFlagsFailure(
                        index, error.what(), was_split, previous);
                throw;
            } catch (...) {
                HandleOutputFlagsFailure(
                        index,
                        "unknown libuipc output flags failure",
                        was_split,
                        previous);
                throw;
            }
        }
        output_flags_ = output_flags;
        output_flags_split_ = false;
        if (transaction_state_ ==
                    IpcBatchTransactionState::NeedsConfigRepair &&
            !runtime_options_split_) {
            transaction_state_ = IpcBatchTransactionState::NeedsReset;
        }
        UpdateDiagnostics();
    }

    void RefreshOutputs(std::uint32_t output_flags) {
        ValidateOutputFlags(output_flags);
        if (output_flags == IpcBatchSolverOutputNone) {
            throw std::runtime_error(
                    "libuipc batch refresh output flags are empty");
        }
        RequireHealthyFor("refresh outputs");
        for (std::size_t index = 0; index < shards_.size(); ++index) {
            try {
                shards_[index]->RefreshOutputs(output_flags);
            } catch (const std::exception& error) {
                LatchResetRequired(index, error.what());
                throw;
            } catch (...) {
                LatchResetRequired(
                        index, "unknown libuipc refresh outputs failure");
                throw;
            }
        }
    }

    void UpdateDiagnostics() {
        if (shards_.empty()) {
            aggregated_diagnostics_ = {};
            return;
        }
        if (transaction_state_ != IpcBatchTransactionState::Healthy) {
            const std::size_t selected =
                    failing_shard_index_ < shards_.size()
                            ? failing_shard_index_
                            : 0;
            aggregated_diagnostics_ = shards_[selected]->GetSolverDiagnostics();
            if (aggregated_diagnostics_.failure_kind ==
                IpcSolverFailureKind::None) {
                aggregated_diagnostics_.failure_kind =
                        IpcSolverFailureKind::Unexpected;
            }
            if (aggregated_diagnostics_.failure_message.empty() &&
                !last_transaction_error_.empty()) {
                aggregated_diagnostics_.failure_message =
                        last_transaction_error_;
            }
            aggregated_diagnostics_.recovered = false;
            return;
        }
        aggregated_diagnostics_ = shards_[0]->GetSolverDiagnostics();
        for (std::size_t index = 1; index < shards_.size(); ++index) {
            const IpcBatchShardDiagnostics current =
                    shards_[index]->GetSolverDiagnostics();
            if (aggregated_diagnostics_.failure_kind ==
                        IpcSolverFailureKind::None &&
                current.failure_kind != IpcSolverFailureKind::None) {
                aggregated_diagnostics_.stage = current.stage;
                aggregated_diagnostics_.failure_kind = current.failure_kind;
                aggregated_diagnostics_.failure_message =
                        current.failure_message;
            }
            aggregated_diagnostics_.newton_iterations = std::max(
                    aggregated_diagnostics_.newton_iterations,
                    current.newton_iterations);
            aggregated_diagnostics_.line_search_iterations_total = std::max(
                    aggregated_diagnostics_.line_search_iterations_total,
                    current.line_search_iterations_total);
            aggregated_diagnostics_.line_search_iterations_max = std::max(
                    aggregated_diagnostics_.line_search_iterations_max,
                    current.line_search_iterations_max);
            aggregated_diagnostics_.pcg_iterations_total = std::max(
                    aggregated_diagnostics_.pcg_iterations_total,
                    current.pcg_iterations_total);
            aggregated_diagnostics_.pcg_iterations_max = std::max(
                    aggregated_diagnostics_.pcg_iterations_max,
                    current.pcg_iterations_max);
            aggregated_diagnostics_.pcg_iterations_last = std::max(
                    aggregated_diagnostics_.pcg_iterations_last,
                    current.pcg_iterations_last);
            aggregated_diagnostics_.pcg_relative_residual = std::max(
                    aggregated_diagnostics_.pcg_relative_residual,
                    current.pcg_relative_residual);
            aggregated_diagnostics_.minimum_step_length = std::min(
                    aggregated_diagnostics_.minimum_step_length,
                    current.minimum_step_length);
            aggregated_diagnostics_.newton_converged =
                    aggregated_diagnostics_.newton_converged &&
                    current.newton_converged;
            aggregated_diagnostics_.linear_system_converged =
                    aggregated_diagnostics_.linear_system_converged &&
                    current.linear_system_converged;
            aggregated_diagnostics_.strict_mode =
                    aggregated_diagnostics_.strict_mode && current.strict_mode;
            aggregated_diagnostics_.recovered =
                    aggregated_diagnostics_.recovered && current.recovered;
        }
    }

    std::size_t ShardCount() const { return shards_.size(); }
    std::uint64_t Frame() const { return frame_; }
    bool CheckpointActive() const { return checkpoint_frame_.has_value(); }
    std::uint32_t OutputFlags() const { return output_flags_; }
    const IpcBatchSolverRuntimeOptions& RuntimeOptions() const {
        return runtime_options_;
    }
    IpcBatchTransactionState TransactionState() const {
        return transaction_state_;
    }
    bool RuntimeOptionsSplit() const { return runtime_options_split_; }
    bool OutputFlagsSplit() const { return output_flags_split_; }
    std::size_t FailingShardIndex() const { return failing_shard_index_; }
    const std::string& LastTransactionError() const {
        return last_transaction_error_;
    }
    const IpcBatchShardDiagnostics& LastSolverDiagnostics() const {
        return aggregated_diagnostics_;
    }
    bool IsValid() const {
        return !shards_.empty() &&
               transaction_state_ == IpcBatchTransactionState::Healthy &&
               !runtime_options_split_ && !output_flags_split_ &&
               AllShardsValid();
    }

private:
    static void ValidateRuntimeOptions(
            const IpcBatchSolverRuntimeOptions& options) {
        if (options.newton_max_iterations == 0 ||
            options.line_search_max_iterations == 0 ||
            !std::isfinite(options.linear_system_tolerance_rate) ||
            options.linear_system_tolerance_rate <= 0.0) {
            throw std::runtime_error(
                    "libuipc runtime solver options are invalid");
        }
    }

    static void ValidateOutputFlags(std::uint32_t output_flags) {
        if ((output_flags & ~IpcBatchSolverOutputAll) != 0) {
            throw std::runtime_error(
                    "libuipc batch output flags contain unknown bits");
        }
    }

    bool AllShardsValid() const {
        return std::all_of(shards_.begin(), shards_.end(),
                           [](const IpcBatchShardEndpoint* shard) {
                               return shard != nullptr && shard->IsValid();
                           });
    }

    std::size_t FirstInvalidShardIndex() const {
        for (std::size_t index = 0; index < shards_.size(); ++index) {
            if (shards_[index] == nullptr || !shards_[index]->IsValid()) {
                return index;
            }
        }
        return kNoFailingShard;
    }

    void RequireHealthyFor(std::string_view operation) {
        switch (transaction_state_) {
            case IpcBatchTransactionState::Healthy:
                break;
            case IpcBatchTransactionState::StepFailedRewindable:
                throw std::runtime_error(
                        "libuipc batch session cannot " +
                        std::string(operation) +
                        " after a step failure; rewind checkpoint or reset "
                        "first");
            case IpcBatchTransactionState::StepFailedResetOnly:
                throw std::runtime_error(
                        "libuipc batch session cannot " +
                        std::string(operation) +
                        " after a step failure without checkpoint; reset or "
                        "rebuild the session");
            case IpcBatchTransactionState::NeedsReset:
                throw std::runtime_error(
                        "libuipc batch session transaction state is faulted "
                        "and cannot " +
                        std::string(operation) +
                        "; reset or rebuild the session");
            case IpcBatchTransactionState::NeedsConfigRepair:
                throw std::runtime_error(
                        "libuipc batch shard configuration is split and "
                        "cannot " +
                        std::string(operation) +
                        "; restore uniform configuration and reset, or rebuild "
                        "the session");
        }
        if (!AllShardsValid()) {
            const std::size_t bad = FirstInvalidShardIndex();
            failing_shard_index_ = bad;
            transaction_state_ = checkpoint_frame_.has_value()
                                         ? IpcBatchTransactionState::
                                                   StepFailedRewindable
                                         : IpcBatchTransactionState::NeedsReset;
            last_transaction_error_ =
                    "libuipc batch shard is invalid prior to " +
                    std::string(operation);
            UpdateDiagnostics();
            throw std::runtime_error(last_transaction_error_);
        }
    }

    void LatchStepFailure(std::size_t shard_index, std::string message) {
        failing_shard_index_ = shard_index;
        transaction_state_ = checkpoint_frame_.has_value()
                                     ? IpcBatchTransactionState::
                                               StepFailedRewindable
                                     : IpcBatchTransactionState::
                                               StepFailedResetOnly;
        last_transaction_error_ = std::move(message);
        UpdateDiagnostics();
    }

    void LatchResetRequired(std::size_t shard_index, std::string message) {
        failing_shard_index_ = shard_index;
        checkpoint_frame_.reset();
        transaction_state_ = IpcBatchTransactionState::NeedsReset;
        last_transaction_error_ = std::move(message);
        UpdateDiagnostics();
    }

    void HandleCaptureFailure(std::size_t failed_index,
                              const std::string& primary_message) {
        bool unwind_failed = false;
        std::string unwind_errors;
        for (std::size_t remaining = failed_index; remaining > 0; --remaining) {
            const std::size_t shard_index = remaining - 1;
            try {
                shards_[shard_index]->CommitDeviceCheckpoint();
            } catch (const std::exception& error) {
                unwind_failed = true;
                if (!unwind_errors.empty()) {
                    unwind_errors += "; ";
                }
                unwind_errors += "shard " + std::to_string(shard_index) + ": " +
                                 error.what();
            } catch (...) {
                unwind_failed = true;
                if (!unwind_errors.empty()) {
                    unwind_errors += "; ";
                }
                unwind_errors += "shard " + std::to_string(shard_index) +
                                 ": unknown cleanup failure";
            }
        }
        checkpoint_frame_.reset();
        if (unwind_failed || !AllShardsValid()) {
            std::string combined = primary_message;
            if (unwind_failed) {
                combined += "; checkpoint capture cleanup also failed (" +
                            unwind_errors + ")";
            }
            LatchResetRequired(failed_index, combined);
            throw std::runtime_error(combined);
        }
        transaction_state_ = IpcBatchTransactionState::Healthy;
        failing_shard_index_ = kNoFailingShard;
        last_transaction_error_.clear();
        UpdateDiagnostics();
    }

    void HandleRuntimeOptionsFailure(
            std::size_t failed_index,
            const std::string& primary_message,
            bool was_split,
            const IpcBatchSolverRuntimeOptions& previous) {
        if (!was_split) {
            bool rollback_failed = false;
            std::string rollback_errors;
            for (std::size_t remaining = failed_index; remaining > 0;
                 --remaining) {
                const std::size_t shard_index = remaining - 1;
                try {
                    shards_[shard_index]->SetRuntimeOptions(previous);
                } catch (const std::exception& error) {
                    rollback_failed = true;
                    if (!rollback_errors.empty()) {
                        rollback_errors += "; ";
                    }
                    rollback_errors += "shard " + std::to_string(shard_index) +
                                       ": " + error.what();
                } catch (...) {
                    rollback_failed = true;
                    if (!rollback_errors.empty()) {
                        rollback_errors += "; ";
                    }
                    rollback_errors += "shard " + std::to_string(shard_index) +
                                       ": unknown rollback failure";
                }
            }
            if (!rollback_failed) {
                if (transaction_state_ == IpcBatchTransactionState::Healthy &&
                    !AllShardsValid()) {
                    LatchResetRequired(failed_index, primary_message);
                } else {
                    UpdateDiagnostics();
                }
                return;
            }
            runtime_options_split_ = true;
            checkpoint_frame_.reset();
            failing_shard_index_ = failed_index;
            transaction_state_ = IpcBatchTransactionState::NeedsConfigRepair;
            std::string combined = primary_message +
                                   "; runtime options rollback also failed (" +
                                   rollback_errors + ")";
            last_transaction_error_ = combined;
            UpdateDiagnostics();
            throw std::runtime_error(combined);
        }
        runtime_options_split_ = true;
        checkpoint_frame_.reset();
        failing_shard_index_ = failed_index;
        transaction_state_ = IpcBatchTransactionState::NeedsConfigRepair;
        last_transaction_error_ = primary_message;
        UpdateDiagnostics();
    }

    void HandleOutputFlagsFailure(std::size_t failed_index,
                                  const std::string& primary_message,
                                  bool was_split,
                                  std::uint32_t previous) {
        if (!was_split) {
            bool rollback_failed = false;
            std::string rollback_errors;
            for (std::size_t remaining = failed_index; remaining > 0;
                 --remaining) {
                const std::size_t shard_index = remaining - 1;
                try {
                    shards_[shard_index]->SetOutputFlags(previous);
                } catch (const std::exception& error) {
                    rollback_failed = true;
                    if (!rollback_errors.empty()) {
                        rollback_errors += "; ";
                    }
                    rollback_errors += "shard " + std::to_string(shard_index) +
                                       ": " + error.what();
                } catch (...) {
                    rollback_failed = true;
                    if (!rollback_errors.empty()) {
                        rollback_errors += "; ";
                    }
                    rollback_errors += "shard " + std::to_string(shard_index) +
                                       ": unknown rollback failure";
                }
            }
            if (!rollback_failed) {
                if (transaction_state_ == IpcBatchTransactionState::Healthy &&
                    !AllShardsValid()) {
                    LatchResetRequired(failed_index, primary_message);
                } else {
                    UpdateDiagnostics();
                }
                return;
            }
            output_flags_split_ = true;
            checkpoint_frame_.reset();
            failing_shard_index_ = failed_index;
            transaction_state_ = IpcBatchTransactionState::NeedsConfigRepair;
            std::string combined = primary_message +
                                   "; output flags rollback also failed (" +
                                   rollback_errors + ")";
            last_transaction_error_ = combined;
            UpdateDiagnostics();
            throw std::runtime_error(combined);
        }
        output_flags_split_ = true;
        checkpoint_frame_.reset();
        failing_shard_index_ = failed_index;
        transaction_state_ = IpcBatchTransactionState::NeedsConfigRepair;
        last_transaction_error_ = primary_message;
        UpdateDiagnostics();
    }

    std::vector<IpcBatchShardEndpoint*> shards_;
    std::uint64_t frame_{0};
    std::optional<std::uint64_t> checkpoint_frame_;
    IpcBatchSolverRuntimeOptions runtime_options_{};
    std::uint32_t output_flags_{IpcBatchSolverOutputAll};
    IpcBatchTransactionState transaction_state_{
            IpcBatchTransactionState::Healthy};
    bool runtime_options_split_{false};
    bool output_flags_split_{false};
    std::size_t failing_shard_index_{kNoFailingShard};
    std::string last_transaction_error_;
    IpcBatchShardDiagnostics aggregated_diagnostics_{};
};

}  // namespace gobot
