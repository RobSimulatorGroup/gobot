/*
 * Companion C++ static library used to verify single-owner static `alloc-check`
 * linkage with `libgobot.a` (Constraint 2): performs plain, array, aligned, and
 * nothrow C++ allocations/deallocations WITHOUT defining `::operator new`.
 *
 * Copyright (c) 2021-2026, RobSimulatorGroup.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cstdint>
#include <new>

namespace {

/* Prevent C++14 N3664 allocation elision under GCC 13+ / Clang -O3. */
thread_local void* volatile g_companion_escape = nullptr;

template <typename T>
T* EscapeCompanionPtr(T* ptr) noexcept {
    g_companion_escape = const_cast<void*>(static_cast<const volatile void*>(ptr));
    return static_cast<T*>(const_cast<void*>(g_companion_escape));
}

}  // namespace

extern "C" double gobot_test_companion_lib_allocate_all_forms(void) {
    volatile double* scalar = EscapeCompanionPtr(new double(1.5));
    volatile double* arr = EscapeCompanionPtr(new double[8]);
    arr[0] = 2.5;
    volatile double* nt = EscapeCompanionPtr(new (std::nothrow) double[4]);
    if (nt == nullptr) {
        delete scalar;
        delete[] arr;
        return -1.0;
    }
    nt[0] = 3.5;

    constexpr std::align_val_t kAlign64{64U};
    void* raw64 = EscapeCompanionPtr(::operator new(128U, kAlign64));
    auto* aligned = static_cast<volatile double*>(raw64);
    aligned[0] = 4.5;

    const double sum = (*scalar) + arr[0] + nt[0] + aligned[0];

    ::operator delete(raw64, kAlign64);
    delete[] nt;
    delete[] arr;
    delete scalar;
    return sum;
}
