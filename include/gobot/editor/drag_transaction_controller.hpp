/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "gobot/main/engine_context.hpp"
#include "gobot/scene/scene_command.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>

namespace gobot {

// Manages a single interactive drag gesture backed by SceneCommandStack transactions:
// - Begins a transaction lazily on the first actual scene mutation.
// - Cancels and rolls back immediately on Esc, latching gesture_cancelled_ so subsequent
//   frames while the mouse button remains held cannot re-apply the cancelled drag.
// - Commits cleanly on gesture release (or clears the cancel latch once released).
class EditorDragTransactionController {
public:
    [[nodiscard]] bool IsTransactionActive() const noexcept { return transaction_active_; }
    [[nodiscard]] bool IsGestureCancelled() const noexcept { return gesture_cancelled_; }

    // Drops this controller's local gesture state without touching any command stack.
    // Use when the owning context/stack is gone or replaced; calls against a different
    // stack never clear ownership on their own, so this is the explicit recovery path.
    void Abandon() noexcept {
        ClearTransactionOwnership();
        gesture_cancelled_ = false;
    }

    bool ExecuteMutation(EngineContext* context,
                         const std::string& transaction_name,
                         std::unique_ptr<SceneCommand> command) {
        if (context == nullptr || !command || gesture_cancelled_) {
            return false;
        }
        if (transaction_active_) {
            if (!MatchesOwnerStack(context)) {
                return false;
            }
            if (!OwnsActiveTransaction(context)) {
                ClearTransactionOwnership();
                return false;
            }
        } else {
            if (!context->BeginSceneTransaction(transaction_name)) {
                return false;
            }
            transaction_active_ = true;
            owner_stack_id_ = context->GetSceneCommandStackId();
            transaction_id_ = context->GetActiveSceneTransactionId();
        }
        return context->ExecuteSceneCommand(std::move(command));
    }

    bool ExecuteMutation(SceneCommandStack* stack,
                         const std::string& transaction_name,
                         std::unique_ptr<SceneCommand> command) {
        if (stack == nullptr || !command || gesture_cancelled_) {
            return false;
        }
        if (transaction_active_) {
            if (!MatchesOwnerStack(stack)) {
                return false;
            }
            if (!OwnsActiveTransaction(stack)) {
                ClearTransactionOwnership();
                return false;
            }
        } else {
            if (!stack->BeginTransaction(transaction_name)) {
                return false;
            }
            transaction_active_ = true;
            owner_stack_id_ = stack->GetStackId();
            transaction_id_ = stack->GetActiveTransactionId();
        }
        return stack->Execute(std::move(command));
    }

    bool CancelOnEscape(EngineContext* context) {
        if (!transaction_active_ || context == nullptr) {
            return false;
        }
        if (!MatchesOwnerStack(context)) {
            return false;
        }
        if (!OwnsActiveTransaction(context)) {
            ClearTransactionOwnership();
            gesture_cancelled_ = true;
            return false;
        }
        const bool ok = context->CancelSceneTransaction();
        const bool still_owned = !ok && OwnsActiveTransaction(context);
        if (!still_owned) {
            ClearTransactionOwnership();
        }
        gesture_cancelled_ = true;
        return ok;
    }

    bool CancelOnEscape(SceneCommandStack* stack) {
        if (!transaction_active_ || stack == nullptr) {
            return false;
        }
        if (!MatchesOwnerStack(stack)) {
            return false;
        }
        if (!OwnsActiveTransaction(stack)) {
            ClearTransactionOwnership();
            gesture_cancelled_ = true;
            return false;
        }
        const bool ok = stack->CancelTransaction();
        const bool still_owned = !ok && OwnsActiveTransaction(stack);
        if (!still_owned) {
            ClearTransactionOwnership();
        }
        gesture_cancelled_ = true;
        return ok;
    }

    bool CommitAndReset(EngineContext* context) {
        if (!transaction_active_) {
            ClearTransactionOwnership();
            gesture_cancelled_ = false;
            return true;
        }
        if (context == nullptr || !MatchesOwnerStack(context)) {
            return false;
        }
        if (!OwnsActiveTransaction(context)) {
            ClearTransactionOwnership();
            gesture_cancelled_ = false;
            return true;
        }
        if (gesture_cancelled_) {
            const bool ok = context->CancelSceneTransaction();
            const bool still_owned = !ok && OwnsActiveTransaction(context);
            if (!still_owned) {
                ClearTransactionOwnership();
            }
            gesture_cancelled_ = still_owned;
            return ok;
        }
        const bool ok = context->CommitSceneTransaction();
        const bool still_owned = !ok && OwnsActiveTransaction(context);
        if (!still_owned) {
            ClearTransactionOwnership();
        }
        gesture_cancelled_ = false;
        return ok;
    }

    bool CommitAndReset(SceneCommandStack* stack) {
        if (!transaction_active_) {
            ClearTransactionOwnership();
            gesture_cancelled_ = false;
            return true;
        }
        if (stack == nullptr || !MatchesOwnerStack(stack)) {
            return false;
        }
        if (!OwnsActiveTransaction(stack)) {
            ClearTransactionOwnership();
            gesture_cancelled_ = false;
            return true;
        }
        if (gesture_cancelled_) {
            const bool ok = stack->CancelTransaction();
            const bool still_owned = !ok && OwnsActiveTransaction(stack);
            if (!still_owned) {
                ClearTransactionOwnership();
            }
            gesture_cancelled_ = still_owned;
            return ok;
        }
        const bool ok = stack->CommitTransaction();
        const bool still_owned = !ok && OwnsActiveTransaction(stack);
        if (!still_owned) {
            ClearTransactionOwnership();
        }
        gesture_cancelled_ = false;
        return ok;
    }

private:
    void ClearTransactionOwnership() {
        transaction_active_ = false;
        owner_stack_id_ = 0;
        transaction_id_ = 0;
    }

    [[nodiscard]] bool MatchesOwnerStack(const EngineContext* context) const {
        return owner_stack_id_ != 0 &&
               context != nullptr &&
               context->GetSceneCommandStackId() == owner_stack_id_;
    }

    [[nodiscard]] bool MatchesOwnerStack(const SceneCommandStack* stack) const {
        return owner_stack_id_ != 0 &&
               stack != nullptr &&
               stack->GetStackId() == owner_stack_id_;
    }

    [[nodiscard]] bool OwnsActiveTransaction(const EngineContext* context) const {
        return transaction_active_ &&
               transaction_id_ != 0 &&
               MatchesOwnerStack(context) &&
               context->GetActiveSceneTransactionId() == transaction_id_;
    }

    [[nodiscard]] bool OwnsActiveTransaction(const SceneCommandStack* stack) const {
        return transaction_active_ &&
               transaction_id_ != 0 &&
               MatchesOwnerStack(stack) &&
               stack->GetActiveTransactionId() == transaction_id_;
    }

    bool transaction_active_{false};
    bool gesture_cancelled_{false};
    std::uint64_t owner_stack_id_{0};
    std::uint64_t transaction_id_{0};
};

} // namespace gobot
