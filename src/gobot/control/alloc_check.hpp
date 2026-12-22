/*
 * Internal opt-in C++ / Eigen allocation instrumentation hook (M1.3).
 *
 * When `GOBOT_CONTROL_ALLOC_CHECK` is defined (`GOB_CONTROL_ALLOC_CHECK=ON`):
 * - Must be included BEFORE `<Eigen/Core>` in every `gobot_core` TU that uses
 *   Eigen so compile-time `EIGEN_NO_MALLOC` routes every Eigen heap allocation
 *   to the shared single-owner thread-local + process-global atomic counters
 *   implemented in `alloc_check.cpp`.
 * - Non-allocation Eigen assertions preserve original `std::abort()` semantics.
 *
 * When `GOBOT_CONTROL_ALLOC_CHECK` is NOT defined (default production builds):
 * - Compiles away to a zero-overhead no-op; never overrides `eigen_assert` or
 *   global `::operator new` / `::operator delete`.
 *
 * Copyright (c) 2021-2026, RobSimulatorGroup.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef GOBOT_CONTROL_ALLOC_CHECK_HPP
#define GOBOT_CONTROL_ALLOC_CHECK_HPP

#if defined(GOBOT_CONTROL_ALLOC_CHECK) && defined(NDEBUG)
#error "GOBOT_CONTROL_ALLOC_CHECK requires NDEBUG to be unset so EIGEN_NO_MALLOC is enforced"
#endif

#if defined(GOBOT_CONTROL_ALLOC_CHECK) && defined(EIGEN_CORE_H)
#error "alloc_check.hpp must be included BEFORE <Eigen/Core> when GOBOT_CONTROL_ALLOC_CHECK is active"
#endif

namespace gobot::control::alloc_detail {

#if defined(GOBOT_CONTROL_ALLOC_CHECK)

bool EnterSolveAllocScope() noexcept;
void LeaveSolveAllocScope(bool prev_active) noexcept;
void HandleEigenAssertFailure(const char* expr, const char* file, int line) noexcept;

struct SolveAllocScope {
    bool prev_active;

    SolveAllocScope() noexcept : prev_active(EnterSolveAllocScope()) {}
    ~SolveAllocScope() noexcept { LeaveSolveAllocScope(prev_active); }

    SolveAllocScope(const SolveAllocScope&) = delete;
    SolveAllocScope& operator=(const SolveAllocScope&) = delete;
};

#ifdef eigen_assert
#undef eigen_assert
#endif
#define eigen_assert(x)                                                    \
    do {                                                                   \
        if (!(x)) {                                                        \
            ::gobot::control::alloc_detail::HandleEigenAssertFailure(      \
                #x, __FILE__, __LINE__);                                   \
        }                                                                  \
    } while (false)

#else

struct SolveAllocScope {
    SolveAllocScope() noexcept {}
    ~SolveAllocScope() noexcept {}

    SolveAllocScope(const SolveAllocScope&) = delete;
    SolveAllocScope& operator=(const SolveAllocScope&) = delete;
};

#endif

}  // namespace gobot::control::alloc_detail

#endif  // GOBOT_CONTROL_ALLOC_CHECK_HPP
