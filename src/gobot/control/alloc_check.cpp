/*
 * Gobot standalone control SDK opt-in allocation instrumentation (v1.1 / M1.3).
 *
 * Single-owner design:
 * - When `GOB_CONTROL_ALLOC_CHECK=OFF` (default production build): defines ZERO
 *   global `operator new`/`operator delete` overrides and exports fail-closed
 *   `GOBOT_STATUS_UNSUPPORTED` stubs for uniform C ABI symbol tables.
 * - When `GOB_CONTROL_ALLOC_CHECK=ON`: acts as the single authoritative global
 *   allocator owner for the entire Gobot control SDK (shared across SPD,
 *   ProxQP, and future M1.4 Coal modules). Overrides all C++17 `operator new`,
 *   `operator new[]`, `operator delete`, and `operator delete[]` forms (plain,
 *   array, nothrow, aligned, sized) and receives `EIGEN_NO_MALLOC` assertions
 *   via `HandleEigenAssertFailure`, while preserving `std::abort()` for every
 *   non-allocation Eigen assertion failure.
 *
 * Copyright (c) 2021-2026, RobSimulatorGroup.
 * SPDX-License-Identifier: Apache-2.0
 */

#if defined(__FAST_MATH__)
#error "Gobot control SDK must not be compiled with -ffast-math or -Ofast"
#endif
#if defined(__FINITE_MATH_ONLY__) && (__FINITE_MATH_ONLY__ != 0)
#error "Gobot control SDK requires strict IEEE-754 NaN/Inf semantics (-fno-finite-math-only)"
#endif

#include "alloc_check.hpp"
#include "gobot/control/c_api.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>

#if defined(GOBOT_CONTROL_ALLOC_CHECK)
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-anon-enum-enum-conversion"
#endif
#include <Eigen/Core>
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
#endif

namespace gobot::control::alloc_detail {

#if defined(GOBOT_CONTROL_ALLOC_CHECK)

namespace {

thread_local bool g_thread_counting = false;
thread_local std::uint64_t g_thread_cpp_new_count = 0ULL;
thread_local std::uint64_t g_thread_cpp_delete_count = 0ULL;
thread_local std::uint64_t g_thread_eigen_malloc_count = 0ULL;

std::atomic<bool> g_global_counting{false};
std::atomic<std::uint64_t> g_global_cpp_new_count{0ULL};
std::atomic<std::uint64_t> g_global_cpp_delete_count{0ULL};
std::atomic<std::uint64_t> g_global_eigen_malloc_count{0ULL};

inline void RecordCppNew() noexcept {
    if (g_thread_counting) {
        ++g_thread_cpp_new_count;
    }
    if (g_global_counting.load(std::memory_order_acquire)) {
        g_global_cpp_new_count.fetch_add(1ULL, std::memory_order_relaxed);
    }
}

inline void RecordCppDelete() noexcept {
    if (g_thread_counting) {
        ++g_thread_cpp_delete_count;
    }
    if (g_global_counting.load(std::memory_order_acquire)) {
        g_global_cpp_delete_count.fetch_add(1ULL, std::memory_order_relaxed);
    }
}

inline void* AllocUnalignedNoThrow(std::size_t size) noexcept {
    RecordCppNew();
    return std::malloc(size == 0U ? 1U : size);
}

inline void* AllocAlignedNoThrow(std::size_t size, std::size_t align) noexcept {
    RecordCppNew();
    std::size_t a = std::max(align, sizeof(void*));
    if ((a & (a - 1U)) != 0U) {
        return nullptr;
    }
    const std::size_t req = (size == 0U) ? a : size;
    if (req > static_cast<std::size_t>(-1) - (a - 1U)) {
        return nullptr;
    }
    const std::size_t padded = ((req + a - 1U) / a) * a;
#if defined(_WIN32)
    return _aligned_malloc(padded, a);
#else
    void* ptr = nullptr;
    if (posix_memalign(&ptr, a, padded) != 0) {
        return nullptr;
    }
    return ptr;
#endif
}

inline void FreeUnaligned(void* ptr) noexcept {
    if (ptr == nullptr) {
        return;
    }
    RecordCppDelete();
    std::free(ptr);
}

inline void FreeAligned(void* ptr) noexcept {
    if (ptr == nullptr) {
        return;
    }
    RecordCppDelete();
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

}  // namespace

bool EnterSolveAllocScope() noexcept {
    const bool prev = g_thread_counting;
    g_thread_counting = true;
    return prev;
}

void LeaveSolveAllocScope(bool prev_active) noexcept {
    g_thread_counting = prev_active;
}

void HandleEigenAssertFailure(const char* expr, const char* file, int line) noexcept {
    if (expr != nullptr && std::strstr(expr, "heap allocation is forbidden") != nullptr) {
        if (g_thread_counting) {
            ++g_thread_eigen_malloc_count;
        }
        if (g_global_counting.load(std::memory_order_acquire)) {
            g_global_eigen_malloc_count.fetch_add(1ULL, std::memory_order_relaxed);
        }
        return;
    }
    std::fprintf(stderr,
                 "gobot_control eigen_assert failed: %s (%s:%d)\n",
                 expr != nullptr ? expr : "<null>",
                 file != nullptr ? file : "<unknown>",
                 line);
    std::fflush(stderr);
    std::abort();
}

#endif  // GOBOT_CONTROL_ALLOC_CHECK

}  // namespace gobot::control::alloc_detail

#if defined(GOBOT_CONTROL_ALLOC_CHECK)

void* operator new(std::size_t size) {
    void* ptr = gobot::control::alloc_detail::AllocUnalignedNoThrow(size);
    if (ptr == nullptr) {
        throw std::bad_alloc();
    }
    return ptr;
}

void* operator new[](std::size_t size) {
    void* ptr = gobot::control::alloc_detail::AllocUnalignedNoThrow(size);
    if (ptr == nullptr) {
        throw std::bad_alloc();
    }
    return ptr;
}

void* operator new(std::size_t size, const std::nothrow_t&) noexcept {
    return gobot::control::alloc_detail::AllocUnalignedNoThrow(size);
}

void* operator new[](std::size_t size, const std::nothrow_t&) noexcept {
    return gobot::control::alloc_detail::AllocUnalignedNoThrow(size);
}

void* operator new(std::size_t size, std::align_val_t align) {
    void* ptr = gobot::control::alloc_detail::AllocAlignedNoThrow(
        size, static_cast<std::size_t>(align));
    if (ptr == nullptr) {
        throw std::bad_alloc();
    }
    return ptr;
}

void* operator new[](std::size_t size, std::align_val_t align) {
    void* ptr = gobot::control::alloc_detail::AllocAlignedNoThrow(
        size, static_cast<std::size_t>(align));
    if (ptr == nullptr) {
        throw std::bad_alloc();
    }
    return ptr;
}

void* operator new(std::size_t size, std::align_val_t align, const std::nothrow_t&) noexcept {
    return gobot::control::alloc_detail::AllocAlignedNoThrow(
        size, static_cast<std::size_t>(align));
}

void* operator new[](std::size_t size, std::align_val_t align, const std::nothrow_t&) noexcept {
    return gobot::control::alloc_detail::AllocAlignedNoThrow(
        size, static_cast<std::size_t>(align));
}

void operator delete(void* ptr) noexcept {
    gobot::control::alloc_detail::FreeUnaligned(ptr);
}

void operator delete[](void* ptr) noexcept {
    gobot::control::alloc_detail::FreeUnaligned(ptr);
}

void operator delete(void* ptr, std::size_t) noexcept {
    gobot::control::alloc_detail::FreeUnaligned(ptr);
}

void operator delete[](void* ptr, std::size_t) noexcept {
    gobot::control::alloc_detail::FreeUnaligned(ptr);
}

void operator delete(void* ptr, const std::nothrow_t&) noexcept {
    gobot::control::alloc_detail::FreeUnaligned(ptr);
}

void operator delete[](void* ptr, const std::nothrow_t&) noexcept {
    gobot::control::alloc_detail::FreeUnaligned(ptr);
}

void operator delete(void* ptr, std::align_val_t) noexcept {
    gobot::control::alloc_detail::FreeAligned(ptr);
}

void operator delete[](void* ptr, std::align_val_t) noexcept {
    gobot::control::alloc_detail::FreeAligned(ptr);
}

void operator delete(void* ptr, std::size_t, std::align_val_t) noexcept {
    gobot::control::alloc_detail::FreeAligned(ptr);
}

void operator delete[](void* ptr, std::size_t, std::align_val_t) noexcept {
    gobot::control::alloc_detail::FreeAligned(ptr);
}

void operator delete(void* ptr, std::align_val_t, const std::nothrow_t&) noexcept {
    gobot::control::alloc_detail::FreeAligned(ptr);
}

void operator delete[](void* ptr, std::align_val_t, const std::nothrow_t&) noexcept {
    gobot::control::alloc_detail::FreeAligned(ptr);
}

namespace {

/* Prevent C++14 N3664 allocation elision (e.g., GCC 13+ -O3) on deliberate
 * positive-control allocation probes by round-tripping pointers through a
 * thread-local volatile sink. */
thread_local void* volatile g_probe_escape = nullptr;

template <typename T>
T* EscapeProbePtr(T* ptr) noexcept {
    g_probe_escape = const_cast<void*>(static_cast<const volatile void*>(ptr));
    return static_cast<T*>(const_cast<void*>(g_probe_escape));
}

}  // namespace

#endif  // GOBOT_CONTROL_ALLOC_CHECK

extern "C" {

uint32_t gobot_alloc_check_is_enabled(void) {
#if defined(GOBOT_CONTROL_ALLOC_CHECK)
    return 1U;
#else
    return 0U;
#endif
}

gobot_status_t gobot_alloc_check_set_thread_enabled(uint32_t enabled) {
    if (enabled > 1U) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
#if defined(GOBOT_CONTROL_ALLOC_CHECK)
    gobot::control::alloc_detail::g_thread_counting = (enabled != 0U);
    return GOBOT_STATUS_OK;
#else
    return GOBOT_STATUS_UNSUPPORTED;
#endif
}

gobot_status_t gobot_alloc_check_reset_thread(void) {
#if defined(GOBOT_CONTROL_ALLOC_CHECK)
    gobot::control::alloc_detail::g_thread_cpp_new_count = 0ULL;
    gobot::control::alloc_detail::g_thread_cpp_delete_count = 0ULL;
    gobot::control::alloc_detail::g_thread_eigen_malloc_count = 0ULL;
    return GOBOT_STATUS_OK;
#else
    return GOBOT_STATUS_UNSUPPORTED;
#endif
}

gobot_status_t gobot_alloc_check_get_thread(gobot_alloc_counts_t* out_counts) {
    if (out_counts == nullptr) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    if (out_counts->struct_size != static_cast<std::uint32_t>(sizeof(gobot_alloc_counts_t))) {
        return GOBOT_STATUS_ABI_MISMATCH;
    }
#if defined(GOBOT_CONTROL_ALLOC_CHECK)
    out_counts->reserved0 = 0U;
    out_counts->cpp_new_count = gobot::control::alloc_detail::g_thread_cpp_new_count;
    out_counts->cpp_delete_count = gobot::control::alloc_detail::g_thread_cpp_delete_count;
    out_counts->eigen_malloc_count = gobot::control::alloc_detail::g_thread_eigen_malloc_count;
    return GOBOT_STATUS_OK;
#else
    return GOBOT_STATUS_UNSUPPORTED;
#endif
}

gobot_status_t gobot_alloc_check_set_global_enabled(uint32_t enabled) {
    if (enabled > 1U) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
#if defined(GOBOT_CONTROL_ALLOC_CHECK)
    gobot::control::alloc_detail::g_global_counting.store(
        enabled != 0U, std::memory_order_seq_cst);
    return GOBOT_STATUS_OK;
#else
    return GOBOT_STATUS_UNSUPPORTED;
#endif
}

gobot_status_t gobot_alloc_check_reset_global(void) {
#if defined(GOBOT_CONTROL_ALLOC_CHECK)
    gobot::control::alloc_detail::g_global_cpp_new_count.store(0ULL, std::memory_order_seq_cst);
    gobot::control::alloc_detail::g_global_cpp_delete_count.store(
        0ULL, std::memory_order_seq_cst);
    gobot::control::alloc_detail::g_global_eigen_malloc_count.store(
        0ULL, std::memory_order_seq_cst);
    return GOBOT_STATUS_OK;
#else
    return GOBOT_STATUS_UNSUPPORTED;
#endif
}

gobot_status_t gobot_alloc_check_get_global(gobot_alloc_counts_t* out_counts) {
    if (out_counts == nullptr) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    if (out_counts->struct_size != static_cast<std::uint32_t>(sizeof(gobot_alloc_counts_t))) {
        return GOBOT_STATUS_ABI_MISMATCH;
    }
#if defined(GOBOT_CONTROL_ALLOC_CHECK)
    out_counts->reserved0 = 0U;
    out_counts->cpp_new_count =
        gobot::control::alloc_detail::g_global_cpp_new_count.load(std::memory_order_seq_cst);
    out_counts->cpp_delete_count =
        gobot::control::alloc_detail::g_global_cpp_delete_count.load(std::memory_order_seq_cst);
    out_counts->eigen_malloc_count =
        gobot::control::alloc_detail::g_global_eigen_malloc_count.load(std::memory_order_seq_cst);
    return GOBOT_STATUS_OK;
#else
    return GOBOT_STATUS_UNSUPPORTED;
#endif
}

gobot_status_t gobot_alloc_check_probe_eigen(double* out_sum) {
    if (out_sum == nullptr) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
#if defined(GOBOT_CONTROL_ALLOC_CHECK)
    try {
        gobot::control::alloc_detail::SolveAllocScope scope;
        Eigen::VectorXd tmp(64);
        (void)EscapeProbePtr(tmp.data());
        tmp.setConstant(1.25);
        *out_sum = tmp.sum();
        return GOBOT_STATUS_OK;
    } catch (...) {
        return GOBOT_STATUS_INTERNAL_ERROR;
    }
#else
    return GOBOT_STATUS_UNSUPPORTED;
#endif
}

gobot_status_t gobot_alloc_check_probe_cpp_new(double* out_val) {
    if (out_val == nullptr) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
#if defined(GOBOT_CONTROL_ALLOC_CHECK)
    try {
        gobot::control::alloc_detail::SolveAllocScope scope;
        void* raw_scalar = EscapeProbePtr(::operator new(sizeof(double)));
        void* raw_arr = EscapeProbePtr(::operator new[](16U * sizeof(double)));
        auto* scalar = static_cast<volatile double*>(raw_scalar);
        auto* arr = static_cast<volatile double*>(raw_arr);
        *scalar = 1.25;
        arr[0] = 2.25;
        const double total = (*scalar) + arr[0];
        ::operator delete(raw_scalar);
        ::operator delete[](raw_arr);
        *out_val = total;
        return GOBOT_STATUS_OK;
    } catch (...) {
        return GOBOT_STATUS_INTERNAL_ERROR;
    }
#else
    return GOBOT_STATUS_UNSUPPORTED;
#endif
}

gobot_status_t gobot_alloc_check_probe_cpp_new_aligned(uint64_t align_bytes, double* out_val) {
    if (out_val == nullptr || align_bytes < static_cast<uint64_t>(sizeof(void*)) ||
        align_bytes > 4096ULL || (align_bytes & (align_bytes - 1ULL)) != 0ULL) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
#if defined(GOBOT_CONTROL_ALLOC_CHECK)
    try {
        gobot::control::alloc_detail::SolveAllocScope scope;
        const auto align = static_cast<std::align_val_t>(align_bytes);
        void* raw = EscapeProbePtr(::operator new(128U, align));
        if ((reinterpret_cast<std::uintptr_t>(raw) % static_cast<std::uintptr_t>(align_bytes)) !=
            0U) {
            ::operator delete(raw, align);
            return GOBOT_STATUS_INTERNAL_ERROR;
        }
        auto* p = static_cast<volatile double*>(raw);
        p[0] = 4.5;
        const double val = p[0];
        ::operator delete(raw, align);
        *out_val = val;
        return GOBOT_STATUS_OK;
    } catch (...) {
        return GOBOT_STATUS_INTERNAL_ERROR;
    }
#else
    return GOBOT_STATUS_UNSUPPORTED;
#endif
}

gobot_status_t gobot_alloc_check_probe_cpp_new_nothrow(double* out_val) {
    if (out_val == nullptr) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
#if defined(GOBOT_CONTROL_ALLOC_CHECK)
    gobot::control::alloc_detail::SolveAllocScope scope;
    void* raw_arr = EscapeProbePtr(::operator new[](16U * sizeof(double), std::nothrow));
    if (raw_arr == nullptr) {
        return GOBOT_STATUS_INTERNAL_ERROR;
    }
    auto* arr = static_cast<volatile double*>(raw_arr);
    arr[0] = 5.25;
    const double val = arr[0];
    ::operator delete[](raw_arr);
    *out_val = val;
    return GOBOT_STATUS_OK;
#else
    return GOBOT_STATUS_UNSUPPORTED;
#endif
}

}  // extern "C"
