/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "gobot/physics/ipc_batch_solver_module_api.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <optional>
#include <span>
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

class IpcBatchShardStepException : public std::runtime_error {
public:
    IpcBatchShardStepException(IpcBatchFailureScope scope,
                               const std::string& message)
        : std::runtime_error(message), scope_(scope) {}

    IpcBatchFailureScope Scope() const noexcept { return scope_; }

private:
    IpcBatchFailureScope scope_{IpcBatchFailureScope::BatchGlobal};
};

inline bool IsIsolableSolverFailureKind(IpcSolverFailureKind kind) noexcept {
    return kind == IpcSolverFailureKind::LineSearchLimit ||
           kind == IpcSolverFailureKind::NewtonLimit ||
           kind == IpcSolverFailureKind::LinearSystemLimit ||
           kind == IpcSolverFailureKind::LinearSystemBreakdown;
}

inline bool ContainsGlobalDeviceErrorMarker(std::string_view message) noexcept {
    if (message.empty()) {
        return false;
    }
    auto contains_icase = [message](std::string_view needle) noexcept -> bool {
        if (needle.empty() || needle.size() > message.size()) {
            return false;
        }
        for (std::size_t i = 0; i + needle.size() <= message.size(); ++i) {
            bool match = true;
            for (std::size_t j = 0; j < needle.size(); ++j) {
                const auto a = static_cast<unsigned char>(message[i + j]);
                const auto b = static_cast<unsigned char>(needle[j]);
                if (std::tolower(a) != std::tolower(b)) {
                    match = false;
                    break;
                }
            }
            if (match) {
                return true;
            }
        }
        return false;
    };
    return contains_icase("cuda") || contains_icase("out of memory") ||
           contains_icase("illegal") || contains_icase("device-side") ||
           contains_icase("invalid device") || contains_icase("misaligned") ||
           contains_icase("launch failure");
}

inline bool IsIsolableSolverFailure(IpcSolverFailureKind kind,
                                    std::string_view message) noexcept {
    return IsIsolableSolverFailureKind(kind) &&
           !ContainsGlobalDeviceErrorMarker(message);
}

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

    struct ShardRecord {
        IpcBatchShardEndpoint* endpoint{nullptr};
        std::uint64_t frame{0};
        std::optional<std::uint64_t> checkpoint_frame;
        IpcBatchShardStatus status{IpcBatchShardStatus::Healthy};
        IpcBatchFailureScope failure_scope{IpcBatchFailureScope::None};
        bool outputs_exported{false};
        std::string last_error;
        IpcBatchShardDiagnostics diagnostics{};
    };

    IpcBatchShardCoordinator() = default;

    void Initialize(std::vector<IpcBatchShardEndpoint*> shards,
                    const IpcBatchSolverRuntimeOptions& initial_options,
                    std::uint32_t initial_output_flags) {
        if (shards.empty()) {
            throw std::runtime_error(
                    "IPC batch shard coordinator requires at least one shard");
        }
        for (const IpcBatchShardEndpoint* shard : shards) {
            if (shard == nullptr) {
                throw std::runtime_error(
                        "IPC batch shard coordinator received a null shard");
            }
        }
        ValidateRuntimeOptions(initial_options);
        ValidateOutputFlags(initial_output_flags);
        shards_.clear();
        shards_.reserve(shards.size());
        for (IpcBatchShardEndpoint* endpoint : shards) {
            ShardRecord record;
            record.endpoint = endpoint;
            record.frame = 0;
            if (!endpoint->IsValid()) {
                record.status = IpcBatchShardStatus::NeedsReset;
                record.failure_scope = IpcBatchFailureScope::BatchGlobal;
                record.outputs_exported = false;
                record.last_error =
                        "IPC batch shard initialized in an invalid state";
            } else {
                record.status = IpcBatchShardStatus::Healthy;
                record.failure_scope = IpcBatchFailureScope::None;
                record.outputs_exported = true;
            }
            (void)RefreshShardDiagnostics(record);
            shards_.push_back(std::move(record));
        }
        runtime_options_ = initial_options;
        output_flags_ = initial_output_flags;
        checkpoint_active_ = false;
        runtime_options_split_ = false;
        output_flags_split_ = false;
        failing_shard_index_ = kNoFailingShard;
        failing_shard_indices_.clear();
        failure_scope_ = IpcBatchFailureScope::None;
        last_transaction_error_.clear();
        RecomputeAggregateState();
        if (transaction_state_ != IpcBatchTransactionState::Healthy &&
            last_transaction_error_.empty()) {
            last_transaction_error_ =
                    "IPC batch shard initialized in an invalid state";
        }
    }

    void Step(std::uint32_t steps) {
        if (steps == 0) {
            throw std::runtime_error("libuipc step count must be positive");
        }
        RequireHealthyFor("step");
        failing_shard_index_ = kNoFailingShard;
        failing_shard_indices_.clear();
        failure_scope_ = IpcBatchFailureScope::None;
        last_transaction_error_.clear();
        for (ShardRecord& record : shards_) {
            record.outputs_exported = false;
        }

        bool any_local_failure = false;
        std::size_t first_failed_index = kNoFailingShard;
        std::string first_error_message;

        for (std::size_t index = 0; index < shards_.size(); ++index) {
            ShardRecord& record = shards_[index];
            try {
                record.endpoint->StepDevice(steps);
            } catch (const IpcBatchShardStepException& error) {
                IpcBatchShardDiagnostics diag{};
                const bool diag_readable =
                        TryReadEndpointDiagnostics(record.endpoint, &diag);
                const bool endpoint_invalid = !record.endpoint->IsValid();
                const bool local_solver_failure =
                        error.Scope() == IpcBatchFailureScope::ShardLocal &&
                        diag_readable && endpoint_invalid &&
                        IsIsolableSolverFailure(diag.failure_kind,
                                                diag.failure_message) &&
                        (!diag.newton_converged ||
                         !diag.linear_system_converged);
                if (local_solver_failure) {
                    record.status =
                            checkpoint_active_
                                    ? IpcBatchShardStatus::StepFailedRewindable
                                    : IpcBatchShardStatus::StepFailedResetOnly;
                    record.failure_scope = IpcBatchFailureScope::ShardLocal;
                    record.outputs_exported = false;
                    record.last_error = error.what();
                    record.diagnostics = std::move(diag);
                    if (record.diagnostics.failure_message.empty()) {
                        record.diagnostics.failure_message = record.last_error;
                    }
                    record.diagnostics.recovered = false;
                    if (!any_local_failure) {
                        any_local_failure = true;
                        first_failed_index = index;
                        first_error_message = error.what();
                    }
                    continue;
                }
                EscalateGlobalStepFailure(index, error.what());
                throw;
            } catch (const std::exception& error) {
                EscalateGlobalStepFailure(index, error.what());
                throw;
            } catch (...) {
                EscalateGlobalStepFailure(
                        index, "unknown libuipc batch shard step failure");
                throw;
            }

            if (!record.endpoint->IsValid()) {
                const std::string message =
                        "libuipc batch shard became invalid while stepping";
                EscalateGlobalStepFailure(index, message);
                throw std::runtime_error(message);
            }

            IpcBatchShardDiagnostics diag{};
            if (!TryReadEndpointDiagnostics(record.endpoint, &diag)) {
                const std::string message =
                        "libuipc batch shard failed to report diagnostics "
                        "after stepping";
                EscalateGlobalStepFailure(index, message);
                throw std::runtime_error(message);
            }
            record.frame += steps;
            record.status = IpcBatchShardStatus::Healthy;
            record.failure_scope = IpcBatchFailureScope::None;
            record.outputs_exported = true;
            record.last_error.clear();
            record.diagnostics = std::move(diag);
        }

        if (any_local_failure) {
            last_transaction_error_ = first_error_message;
            RecomputeAggregateState(first_failed_index);
            throw std::runtime_error(first_error_message);
        }
        RecomputeAggregateState();
    }

    void CaptureCheckpoint() {
        RequireHealthyFor("capture checkpoint");
        if (checkpoint_active_) {
            throw std::runtime_error(
                    "libuipc batch checkpoint slot is already active");
        }
        for (std::size_t index = 0; index < shards_.size(); ++index) {
            try {
                shards_[index].endpoint->CaptureDeviceCheckpoint();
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
        checkpoint_active_ = true;
        for (ShardRecord& record : shards_) {
            record.checkpoint_frame = record.frame;
            (void)RefreshShardDiagnostics(record);
        }
        failing_shard_index_ = kNoFailingShard;
        failing_shard_indices_.clear();
        failure_scope_ = IpcBatchFailureScope::None;
        last_transaction_error_.clear();
        RecomputeAggregateState();
    }

    void RewindCheckpoint() {
        if (transaction_state_ ==
                    IpcBatchTransactionState::NeedsConfigRepair ||
            runtime_options_split_ || output_flags_split_) {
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
        if (!checkpoint_active_) {
            throw std::runtime_error(
                    "libuipc batch checkpoint slot is not active");
        }
        for (std::size_t index = 0; index < shards_.size(); ++index) {
            ShardRecord& record = shards_[index];
            try {
                record.endpoint->RewindDeviceCheckpoint();
            } catch (const std::exception& error) {
                LatchGlobalResetRequired(index, error.what());
                throw;
            } catch (...) {
                LatchGlobalResetRequired(
                        index,
                        "unknown libuipc batch checkpoint rewind failure");
                throw;
            }
            if (!record.endpoint->IsValid()) {
                const std::string message =
                        "libuipc batch shard remained invalid after checkpoint "
                        "rewind";
                LatchGlobalResetRequired(index, message);
                throw std::runtime_error(message);
            }
        }
        for (std::size_t index = 0; index < shards_.size(); ++index) {
            ShardRecord& record = shards_[index];
            if (!record.checkpoint_frame.has_value()) {
                const std::string message =
                        "libuipc batch shard lost checkpoint frame metadata "
                        "during rewind";
                LatchGlobalResetRequired(index, message);
                throw std::runtime_error(message);
            }
            IpcBatchShardDiagnostics diag{};
            if (!TryReadEndpointDiagnostics(record.endpoint, &diag)) {
                const std::string message =
                        "libuipc batch shard failed to report diagnostics "
                        "after checkpoint rewind";
                LatchGlobalResetRequired(index, message);
                throw std::runtime_error(message);
            }
            record.frame = *record.checkpoint_frame;
            record.status = IpcBatchShardStatus::Healthy;
            record.failure_scope = IpcBatchFailureScope::None;
            record.outputs_exported = true;
            record.last_error.clear();
            record.diagnostics = std::move(diag);
        }
        last_transaction_error_.clear();
        RecomputeAggregateState();
    }

    void CommitCheckpoint() {
        if (transaction_state_ ==
            IpcBatchTransactionState::StepFailedRewindable) {
            throw std::runtime_error(
                    "cannot commit checkpoint after a failed step; rewind "
                    "checkpoint or reset first");
        }
        RequireHealthyFor("commit checkpoint");
        if (!checkpoint_active_) {
            throw std::runtime_error(
                    "libuipc batch checkpoint slot is not active");
        }
        for (std::size_t index = 0; index < shards_.size(); ++index) {
            try {
                shards_[index].endpoint->CommitDeviceCheckpoint();
            } catch (const std::exception& error) {
                LatchGlobalResetRequired(index, error.what());
                throw;
            } catch (...) {
                LatchGlobalResetRequired(
                        index,
                        "unknown libuipc batch checkpoint commit failure");
                throw;
            }
        }
        checkpoint_active_ = false;
        for (ShardRecord& record : shards_) {
            record.checkpoint_frame.reset();
            (void)RefreshShardDiagnostics(record);
        }
        last_transaction_error_.clear();
        RecomputeAggregateState();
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
        const bool had_active_checkpoint = checkpoint_active_;
        for (std::size_t index = 0; index < shards_.size(); ++index) {
            ShardRecord& record = shards_[index];
            try {
                record.endpoint->ResetDevice();
            } catch (const IpcBatchShardStepException& error) {
                if (IsVerifiedLocalResetFailure(record, error)) {
                    HandleFullResetShardFailure(
                            index, error.what(), had_active_checkpoint);
                } else {
                    LatchGlobalResetRequired(index, error.what());
                }
                throw;
            } catch (const std::exception& error) {
                LatchGlobalResetRequired(index, error.what());
                throw;
            } catch (...) {
                LatchGlobalResetRequired(
                        index, "unknown libuipc batch shard reset failure");
                throw;
            }
            if (!record.endpoint->IsValid()) {
                const std::string message =
                        "libuipc batch shard remained invalid after reset";
                LatchGlobalResetRequired(index, message);
                throw std::runtime_error(message);
            }
            IpcBatchShardDiagnostics diag{};
            if (!TryReadEndpointDiagnostics(record.endpoint, &diag)) {
                const std::string message =
                        "libuipc batch shard failed to report diagnostics "
                        "after reset";
                LatchGlobalResetRequired(index, message);
                throw std::runtime_error(message);
            }
            record.frame = 0;
            record.checkpoint_frame.reset();
            record.status = IpcBatchShardStatus::Healthy;
            record.failure_scope = IpcBatchFailureScope::None;
            record.outputs_exported = true;
            record.last_error.clear();
            record.diagnostics = std::move(diag);
        }
        checkpoint_active_ = false;
        last_transaction_error_.clear();
        RecomputeAggregateState();
    }

    void ResetShards(std::span<const std::size_t> shard_indices) {
        std::vector<bool> seen(shards_.size(), false);
        for (const std::size_t shard_index : shard_indices) {
            if (shard_index >= shards_.size()) {
                throw std::invalid_argument(
                        "libuipc batch reset shard index is out of range");
            }
            if (seen[shard_index]) {
                throw std::invalid_argument(
                        "libuipc batch reset shard indices must be unique");
            }
            seen[shard_index] = true;
        }
        if (shard_indices.empty()) {
            return;
        }
        if (transaction_state_ ==
                    IpcBatchTransactionState::NeedsConfigRepair ||
            runtime_options_split_ || output_flags_split_) {
            throw std::runtime_error(
                    "cannot reset batch shards while shard configuration is "
                    "split; restore uniform configuration first or rebuild the "
                    "session");
        }
        if (shard_indices.size() == shards_.size()) {
            Reset();
            return;
        }
        if (checkpoint_active_) {
            throw std::runtime_error(
                    "cannot partially reset shards while a batch checkpoint is "
                    "active; rewind or commit checkpoint first, or perform a "
                    "full reset");
        }

        for (const std::size_t shard_index : shard_indices) {
            ShardRecord& record = shards_[shard_index];
            try {
                record.endpoint->ResetDevice();
            } catch (const IpcBatchShardStepException& error) {
                if (IsVerifiedLocalResetFailure(record, error)) {
                    LatchLocalShardResetFailure(shard_index, error.what());
                } else {
                    LatchGlobalResetRequired(shard_index, error.what());
                }
                throw;
            } catch (const std::exception& error) {
                LatchGlobalResetRequired(shard_index, error.what());
                throw;
            } catch (...) {
                LatchGlobalResetRequired(
                        shard_index,
                        "unknown libuipc batch shard reset failure");
                throw;
            }
            if (!record.endpoint->IsValid()) {
                const std::string message =
                        "libuipc batch shard remained invalid after reset";
                LatchGlobalResetRequired(shard_index, message);
                throw std::runtime_error(message);
            }
            IpcBatchShardDiagnostics diag{};
            if (!TryReadEndpointDiagnostics(record.endpoint, &diag)) {
                const std::string message =
                        "libuipc batch shard failed to report diagnostics "
                        "after reset";
                LatchGlobalResetRequired(shard_index, message);
                throw std::runtime_error(message);
            }
            record.frame = 0;
            record.checkpoint_frame.reset();
            record.status = IpcBatchShardStatus::Healthy;
            record.failure_scope = IpcBatchFailureScope::None;
            record.outputs_exported = true;
            record.last_error.clear();
            record.diagnostics = std::move(diag);
        }
        RecomputeAggregateState();
        if (transaction_state_ == IpcBatchTransactionState::Healthy) {
            last_transaction_error_.clear();
        }
    }

    void SetRuntimeOptions(const IpcBatchSolverRuntimeOptions& options) {
        ValidateRuntimeOptions(options);
        const bool was_split = runtime_options_split_;
        const IpcBatchSolverRuntimeOptions previous = runtime_options_;
        for (std::size_t index = 0; index < shards_.size(); ++index) {
            try {
                shards_[index].endpoint->SetRuntimeOptions(options);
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
            for (ShardRecord& record : shards_) {
                if (record.status == IpcBatchShardStatus::NeedsConfigRepair) {
                    record.status = IpcBatchShardStatus::NeedsReset;
                    record.failure_scope = IpcBatchFailureScope::BatchGlobal;
                }
            }
        }
        for (ShardRecord& record : shards_) {
            if (record.status == IpcBatchShardStatus::Healthy) {
                (void)RefreshShardDiagnostics(record);
            }
        }
        RecomputeAggregateState();
    }

    void SetOutputFlags(std::uint32_t output_flags) {
        ValidateOutputFlags(output_flags);
        const bool was_split = output_flags_split_;
        const std::uint32_t previous = output_flags_;
        for (std::size_t index = 0; index < shards_.size(); ++index) {
            try {
                shards_[index].endpoint->SetOutputFlags(output_flags);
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
            for (ShardRecord& record : shards_) {
                if (record.status == IpcBatchShardStatus::NeedsConfigRepair) {
                    record.status = IpcBatchShardStatus::NeedsReset;
                    record.failure_scope = IpcBatchFailureScope::BatchGlobal;
                }
            }
        }
        RecomputeAggregateState();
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
                shards_[index].endpoint->RefreshOutputs(output_flags);
            } catch (const std::exception& error) {
                LatchGlobalResetRequired(index, error.what());
                throw;
            } catch (...) {
                LatchGlobalResetRequired(
                        index, "unknown libuipc refresh outputs failure");
                throw;
            }
            shards_[index].outputs_exported = true;
        }
    }

    void UpdateDiagnostics() { RecomputeAggregateState(); }

    std::size_t ShardCount() const { return shards_.size(); }
    std::uint64_t Frame() const { return frame_; }
    bool CheckpointActive() const { return checkpoint_active_; }
    std::uint32_t OutputFlags() const { return output_flags_; }
    const IpcBatchSolverRuntimeOptions& RuntimeOptions() const {
        return runtime_options_;
    }
    IpcBatchTransactionState TransactionState() const {
        return transaction_state_;
    }
    IpcBatchFailureScope FailureScope() const { return failure_scope_; }
    bool RuntimeOptionsSplit() const { return runtime_options_split_; }
    bool OutputFlagsSplit() const { return output_flags_split_; }
    std::size_t FailingShardIndex() const { return failing_shard_index_; }
    const std::vector<std::size_t>& FailingShardIndices() const {
        return failing_shard_indices_;
    }
    const std::string& LastTransactionError() const {
        return last_transaction_error_;
    }
    const IpcBatchShardDiagnostics& LastSolverDiagnostics() const {
        return aggregated_diagnostics_;
    }

    const ShardRecord& ShardState(std::size_t shard_index) const {
        if (shard_index >= shards_.size()) {
            throw std::out_of_range("libuipc batch shard index is out of range");
        }
        return shards_[shard_index];
    }

    bool IsShardValid(std::size_t shard_index) const {
        const ShardRecord& record = ShardState(shard_index);
        return record.status == IpcBatchShardStatus::Healthy &&
               !runtime_options_split_ && !output_flags_split_ &&
               record.endpoint != nullptr && record.endpoint->IsValid();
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

    static bool TryReadEndpointDiagnostics(
            const IpcBatchShardEndpoint* endpoint,
            IpcBatchShardDiagnostics* out) {
        if (endpoint == nullptr || out == nullptr) {
            return false;
        }
        try {
            *out = endpoint->GetSolverDiagnostics();
            return true;
        } catch (...) {
            return false;
        }
    }

    static bool IsVerifiedLocalResetFailure(
            const ShardRecord& record,
            const IpcBatchShardStepException& error) {
        if (error.Scope() != IpcBatchFailureScope::ShardLocal ||
            ContainsGlobalDeviceErrorMarker(error.what())) {
            return false;
        }
        IpcBatchShardDiagnostics diag{};
        if (!TryReadEndpointDiagnostics(record.endpoint, &diag)) {
            return false;
        }
        if (ContainsGlobalDeviceErrorMarker(diag.failure_message)) {
            return false;
        }
        return true;
    }

    static bool RefreshShardDiagnostics(ShardRecord& record) {
        IpcBatchShardDiagnostics diag{};
        if (!TryReadEndpointDiagnostics(record.endpoint, &diag)) {
            return false;
        }
        record.diagnostics = std::move(diag);
        return true;
    }

    static void NormalizeFaultedShardDiagnostics(
            ShardRecord& record, const std::string& fallback_message) {
        if (record.diagnostics.failure_kind == IpcSolverFailureKind::None) {
            record.diagnostics.failure_kind = IpcSolverFailureKind::Unexpected;
        }
        if (record.diagnostics.failure_message.empty()) {
            if (!record.last_error.empty()) {
                record.diagnostics.failure_message = record.last_error;
            } else {
                record.diagnostics.failure_message = fallback_message;
            }
        }
        record.diagnostics.recovered = false;
    }

    bool AllShardsValid() const {
        return std::all_of(shards_.begin(), shards_.end(),
                           [](const ShardRecord& record) {
                               return record.endpoint != nullptr &&
                                      record.endpoint->IsValid();
                           });
    }

    std::size_t FirstInvalidShardIndex() const {
        for (std::size_t index = 0; index < shards_.size(); ++index) {
            if (shards_[index].endpoint == nullptr ||
                !shards_[index].endpoint->IsValid()) {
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
            const std::string message =
                    "libuipc batch shard is invalid prior to " +
                    std::string(operation);
            for (std::size_t index = 0; index < shards_.size(); ++index) {
                ShardRecord& record = shards_[index];
                if (record.endpoint == nullptr || !record.endpoint->IsValid()) {
                    record.status =
                            checkpoint_active_
                                    ? IpcBatchShardStatus::StepFailedRewindable
                                    : IpcBatchShardStatus::NeedsReset;
                    record.failure_scope = IpcBatchFailureScope::BatchGlobal;
                    record.outputs_exported = false;
                    record.last_error = message;
                    (void)RefreshShardDiagnostics(record);
                    NormalizeFaultedShardDiagnostics(record, message);
                }
            }
            last_transaction_error_ = message;
            RecomputeAggregateState(bad);
            throw std::runtime_error(last_transaction_error_);
        }
    }

    void EscalateGlobalStepFailure(std::size_t failed_index,
                                   const std::string& message) {
        checkpoint_active_ = false;
        last_transaction_error_ = message;
        const std::string escalated_message =
                "escalated to batch-global fault after shard " +
                std::to_string(failed_index) + " failure: " + message;
        for (std::size_t index = 0; index < shards_.size(); ++index) {
            ShardRecord& record = shards_[index];
            record.status = IpcBatchShardStatus::NeedsReset;
            record.failure_scope = IpcBatchFailureScope::BatchGlobal;
            record.outputs_exported = false;
            record.checkpoint_frame.reset();
            if (index == failed_index) {
                record.last_error = message;
                (void)RefreshShardDiagnostics(record);
                NormalizeFaultedShardDiagnostics(record, message);
            } else if (record.last_error.empty()) {
                record.last_error = escalated_message;
                (void)RefreshShardDiagnostics(record);
                NormalizeFaultedShardDiagnostics(record, escalated_message);
            } else {
                record.diagnostics.recovered = false;
            }
        }
        RecomputeAggregateState(failed_index);
    }

    void LatchGlobalResetRequired(std::size_t shard_index,
                                  const std::string& message) {
        checkpoint_active_ = false;
        last_transaction_error_ = message;
        for (std::size_t index = 0; index < shards_.size(); ++index) {
            ShardRecord& record = shards_[index];
            record.status = IpcBatchShardStatus::NeedsReset;
            record.failure_scope = IpcBatchFailureScope::BatchGlobal;
            record.outputs_exported = false;
            record.checkpoint_frame.reset();
            if (index == shard_index || record.last_error.empty()) {
                record.last_error = message;
            }
            (void)RefreshShardDiagnostics(record);
            NormalizeFaultedShardDiagnostics(record, message);
        }
        RecomputeAggregateState(shard_index);
    }

    void LatchLocalShardResetFailure(std::size_t shard_index,
                                     const std::string& message) {
        ShardRecord& record = shards_[shard_index];
        record.status = IpcBatchShardStatus::NeedsReset;
        record.failure_scope = IpcBatchFailureScope::ShardLocal;
        record.outputs_exported = false;
        record.last_error = message;
        (void)RefreshShardDiagnostics(record);
        NormalizeFaultedShardDiagnostics(record, message);
        last_transaction_error_ = message;
        RecomputeAggregateState(shard_index);
    }

    void HandleFullResetShardFailure(std::size_t failed_index,
                                     const std::string& message,
                                     bool had_active_checkpoint) {
        checkpoint_active_ = false;
        last_transaction_error_ = message;
        ShardRecord& failed_record = shards_[failed_index];
        failed_record.status = IpcBatchShardStatus::NeedsReset;
        failed_record.failure_scope = IpcBatchFailureScope::ShardLocal;
        failed_record.outputs_exported = false;
        failed_record.checkpoint_frame.reset();
        failed_record.last_error = message;
        (void)RefreshShardDiagnostics(failed_record);
        NormalizeFaultedShardDiagnostics(failed_record, message);

        // Remaining unvisited shards still have an active checkpoint slot if a
        // checkpoint was open prior to full reset; mark them NeedsReset so no
        // dangling checkpoint slot can survive.
        for (std::size_t index = failed_index + 1; index < shards_.size();
             ++index) {
            ShardRecord& record = shards_[index];
            record.checkpoint_frame.reset();
            if (had_active_checkpoint ||
                record.status != IpcBatchShardStatus::Healthy) {
                record.status = IpcBatchShardStatus::NeedsReset;
                record.failure_scope = had_active_checkpoint
                                               ? IpcBatchFailureScope::BatchGlobal
                                               : record.failure_scope;
                record.outputs_exported = false;
                if (record.last_error.empty()) {
                    record.last_error = message;
                }
                NormalizeFaultedShardDiagnostics(record, message);
            }
        }
        RecomputeAggregateState(failed_index);
    }

    void LatchConfigRepairRequired(std::size_t failed_index,
                                   const std::string& message) {
        checkpoint_active_ = false;
        last_transaction_error_ = message;
        for (std::size_t index = 0; index < shards_.size(); ++index) {
            ShardRecord& record = shards_[index];
            record.status = IpcBatchShardStatus::NeedsConfigRepair;
            record.failure_scope = IpcBatchFailureScope::BatchGlobal;
            record.outputs_exported = false;
            record.checkpoint_frame.reset();
            if (index == failed_index || record.last_error.empty()) {
                record.last_error = message;
            }
            (void)RefreshShardDiagnostics(record);
            NormalizeFaultedShardDiagnostics(record, message);
        }
        RecomputeAggregateState(failed_index);
    }

    void HandleCaptureFailure(std::size_t failed_index,
                              const std::string& primary_message) {
        bool unwind_failed = false;
        std::string unwind_errors;
        for (std::size_t remaining = failed_index; remaining > 0; --remaining) {
            const std::size_t shard_index = remaining - 1;
            try {
                shards_[shard_index].endpoint->CommitDeviceCheckpoint();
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
        checkpoint_active_ = false;
        for (ShardRecord& record : shards_) {
            record.checkpoint_frame.reset();
        }
        if (unwind_failed || !AllShardsValid()) {
            std::string combined = primary_message;
            if (unwind_failed) {
                combined += "; checkpoint capture cleanup also failed (" +
                            unwind_errors + ")";
            }
            LatchGlobalResetRequired(failed_index, combined);
            throw std::runtime_error(combined);
        }
        last_transaction_error_.clear();
        for (ShardRecord& record : shards_) {
            (void)RefreshShardDiagnostics(record);
        }
        RecomputeAggregateState();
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
                    shards_[shard_index].endpoint->SetRuntimeOptions(previous);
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
                    LatchGlobalResetRequired(failed_index, primary_message);
                } else {
                    RecomputeAggregateState();
                }
                return;
            }
            runtime_options_split_ = true;
            const std::string combined =
                    primary_message +
                    "; runtime options rollback also failed (" +
                    rollback_errors + ")";
            LatchConfigRepairRequired(failed_index, combined);
            throw std::runtime_error(combined);
        }
        runtime_options_split_ = true;
        LatchConfigRepairRequired(failed_index, primary_message);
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
                    shards_[shard_index].endpoint->SetOutputFlags(previous);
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
                    LatchGlobalResetRequired(failed_index, primary_message);
                } else {
                    RecomputeAggregateState();
                }
                return;
            }
            output_flags_split_ = true;
            const std::string combined =
                    primary_message + "; output flags rollback also failed (" +
                    rollback_errors + ")";
            LatchConfigRepairRequired(failed_index, combined);
            throw std::runtime_error(combined);
        }
        output_flags_split_ = true;
        LatchConfigRepairRequired(failed_index, primary_message);
    }

    void RecomputeAggregateState(
            std::optional<std::size_t> preferred_failing_shard = std::nullopt) {
        if (shards_.empty()) {
            frame_ = 0;
            transaction_state_ = IpcBatchTransactionState::Healthy;
            failure_scope_ = IpcBatchFailureScope::None;
            failing_shard_index_ = kNoFailingShard;
            failing_shard_indices_.clear();
            aggregated_diagnostics_ = {};
            return;
        }

        failing_shard_indices_.clear();
        bool has_config_repair =
                runtime_options_split_ || output_flags_split_;
        bool has_needs_reset = false;
        bool has_reset_only = false;
        bool has_rewindable = false;
        bool has_global_scope = has_config_repair;

        for (std::size_t index = 0; index < shards_.size(); ++index) {
            const ShardRecord& record = shards_[index];
            const bool endpoint_valid =
                    record.endpoint != nullptr && record.endpoint->IsValid();
            if (record.status != IpcBatchShardStatus::Healthy ||
                !endpoint_valid) {
                failing_shard_indices_.push_back(index);
            }
            switch (record.status) {
                case IpcBatchShardStatus::Healthy:
                    if (!endpoint_valid) {
                        if (checkpoint_active_) {
                            has_rewindable = true;
                        } else {
                            has_needs_reset = true;
                        }
                        has_global_scope = true;
                    }
                    break;
                case IpcBatchShardStatus::StepFailedRewindable:
                    has_rewindable = true;
                    break;
                case IpcBatchShardStatus::StepFailedResetOnly:
                    has_reset_only = true;
                    break;
                case IpcBatchShardStatus::NeedsReset:
                    has_needs_reset = true;
                    break;
                case IpcBatchShardStatus::NeedsConfigRepair:
                    has_config_repair = true;
                    break;
            }
            if (record.failure_scope == IpcBatchFailureScope::BatchGlobal) {
                has_global_scope = true;
            }
        }

        if (has_config_repair) {
            transaction_state_ = IpcBatchTransactionState::NeedsConfigRepair;
        } else if (has_needs_reset) {
            transaction_state_ = IpcBatchTransactionState::NeedsReset;
        } else if (has_reset_only) {
            transaction_state_ = IpcBatchTransactionState::StepFailedResetOnly;
        } else if (has_rewindable) {
            transaction_state_ = IpcBatchTransactionState::StepFailedRewindable;
        } else {
            transaction_state_ = IpcBatchTransactionState::Healthy;
        }

        if (failing_shard_indices_.empty()) {
            failing_shard_index_ = kNoFailingShard;
        } else if (preferred_failing_shard.has_value() &&
                   *preferred_failing_shard < shards_.size() &&
                   std::find(failing_shard_indices_.begin(),
                             failing_shard_indices_.end(),
                             *preferred_failing_shard) !=
                           failing_shard_indices_.end()) {
            failing_shard_index_ = *preferred_failing_shard;
        } else {
            failing_shard_index_ = failing_shard_indices_.front();
        }

        if (transaction_state_ == IpcBatchTransactionState::Healthy) {
            failure_scope_ = IpcBatchFailureScope::None;
        } else {
            failure_scope_ = has_global_scope
                                     ? IpcBatchFailureScope::BatchGlobal
                                     : IpcBatchFailureScope::ShardLocal;
        }

        // Aggregate frame: pre-step checkpoint frame while awaiting rewind,
        // otherwise max(shard_frames) across shards (note: non-monotonic after
        // partial shard reset).
        std::uint64_t computed_frame = 0;
        const bool use_checkpoint_frame =
                transaction_state_ ==
                        IpcBatchTransactionState::StepFailedRewindable &&
                checkpoint_active_ &&
                std::all_of(shards_.begin(), shards_.end(),
                            [](const ShardRecord& record) {
                                return record.checkpoint_frame.has_value();
                            });
        for (const ShardRecord& record : shards_) {
            const std::uint64_t value =
                    use_checkpoint_frame ? *record.checkpoint_frame
                                         : record.frame;
            computed_frame = std::max(computed_frame, value);
        }
        frame_ = computed_frame;

        if (transaction_state_ != IpcBatchTransactionState::Healthy) {
            const std::size_t selected =
                    failing_shard_index_ < shards_.size()
                            ? failing_shard_index_
                            : 0;
            aggregated_diagnostics_ = shards_[selected].diagnostics;
            if (aggregated_diagnostics_.failure_kind ==
                IpcSolverFailureKind::None) {
                aggregated_diagnostics_.failure_kind =
                        IpcSolverFailureKind::Unexpected;
            }
            if (aggregated_diagnostics_.failure_message.empty()) {
                if (!shards_[selected].last_error.empty()) {
                    aggregated_diagnostics_.failure_message =
                            shards_[selected].last_error;
                } else if (!last_transaction_error_.empty()) {
                    aggregated_diagnostics_.failure_message =
                            last_transaction_error_;
                }
            }
            aggregated_diagnostics_.recovered = false;
            return;
        }

        aggregated_diagnostics_ = shards_[0].diagnostics;
        for (std::size_t index = 1; index < shards_.size(); ++index) {
            const IpcBatchShardDiagnostics& current = shards_[index].diagnostics;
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

    std::vector<ShardRecord> shards_;
    std::uint64_t frame_{0};
    bool checkpoint_active_{false};
    IpcBatchSolverRuntimeOptions runtime_options_{};
    std::uint32_t output_flags_{IpcBatchSolverOutputAll};
    IpcBatchTransactionState transaction_state_{
            IpcBatchTransactionState::Healthy};
    IpcBatchFailureScope failure_scope_{IpcBatchFailureScope::None};
    bool runtime_options_split_{false};
    bool output_flags_split_{false};
    std::size_t failing_shard_index_{kNoFailingShard};
    std::vector<std::size_t> failing_shard_indices_;
    std::string last_transaction_error_;
    IpcBatchShardDiagnostics aggregated_diagnostics_{};
};

}  // namespace gobot
