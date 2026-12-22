/*
 * C++ / Eigen zero-allocation verification test for Gobot control SDK hot paths.
 *
 * Compiled directly with `control_sdk.cpp` under `-DEIGEN_NO_MALLOC -UNDEBUG`
 * so any accidental Eigen heap allocation triggers `eigen_assert`, AND
 * overrides global `operator new` / `operator new[]` with a positive control to
 * prove zero C++ allocations during workspace init and hot-loop solves across
 * dimensions 1..=64.
 *
 * Copyright (c) 2021-2026, RobSimulatorGroup.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <new>

#include "gobot/control/c_api.h"

namespace {

std::atomic<bool> g_count_allocs{false};
std::atomic<std::uint64_t> g_alloc_count{0};

void* CountedAlloc(std::size_t size) {
    if (g_count_allocs.load(std::memory_order_relaxed)) {
        g_alloc_count.fetch_add(1, std::memory_order_relaxed);
    }
    const std::size_t actual = size == 0 ? 1 : size;
    void* ptr = std::malloc(actual);
    if (ptr == nullptr) {
        std::abort();
    }
    return ptr;
}

}  // namespace

void* operator new(std::size_t size) {
    return CountedAlloc(size);
}

void* operator new[](std::size_t size) {
    return CountedAlloc(size);
}

void* operator new(std::size_t size, const std::nothrow_t&) noexcept {
    if (g_count_allocs.load(std::memory_order_relaxed)) {
        g_alloc_count.fetch_add(1, std::memory_order_relaxed);
    }
    return std::malloc(size == 0 ? 1 : size);
}

void* operator new[](std::size_t size, const std::nothrow_t&) noexcept {
    if (g_count_allocs.load(std::memory_order_relaxed)) {
        g_alloc_count.fetch_add(1, std::memory_order_relaxed);
    }
    return std::malloc(size == 0 ? 1 : size);
}

void operator delete(void* ptr) noexcept {
    std::free(ptr);
}

void operator delete[](void* ptr) noexcept {
    std::free(ptr);
}

void operator delete(void* ptr, std::size_t) noexcept {
    std::free(ptr);
}

void operator delete[](void* ptr, std::size_t) noexcept {
    std::free(ptr);
}

#define CHECK(cond, msg)                                                            \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, (msg));  \
            return 1;                                                               \
        }                                                                           \
    } while (false)

int main() {
    /* Positive control: prove our global operator new hook actually counts heap allocs. */
    g_alloc_count.store(0, std::memory_order_relaxed);
    g_count_allocs.store(true, std::memory_order_relaxed);
    volatile int* probe = new int[16];
    probe[0] = 7;
    delete[] probe;
    g_count_allocs.store(false, std::memory_order_relaxed);
    CHECK(g_alloc_count.load(std::memory_order_relaxed) >= 1ULL,
          "positive control must trigger counted operator new");

    /* Pre-allocate static aligned buffers for max_dim = 64. */
    gobot_workspace_layout_t layout = GOBOT_WORKSPACE_LAYOUT_INIT;
    CHECK(gobot_spd_workspace_layout(GOBOT_CONTROL_MAX_SPD_DIM, &layout) == GOBOT_STATUS_OK,
          "layout(64) must succeed");

    alignas(64) static std::uint8_t ws_buf[65536];
    CHECK(sizeof(ws_buf) >= layout.size_bytes, "static workspace buffer must fit max_dim=64");

    static std::array<double, 64 * 64> a_mat{};
    static std::array<double, 64> b_vec{};
    static std::array<double, 64> x_true{};
    static std::array<double, 64> x_out{};

    const std::array<std::uint32_t, 5> dims = {1U, 3U, 15U, 32U, 64U};

    gobot_workspace_t ws = GOBOT_WORKSPACE_INIT;
    ws.data = ws_buf;
    ws.size_bytes = layout.size_bytes;

    /* Start zero-allocation gate covering init + handshake + fma_probe + solve loops. */
    g_alloc_count.store(0, std::memory_order_relaxed);
    g_count_allocs.store(true, std::memory_order_relaxed);

    CHECK(gobot_spd_workspace_init(GOBOT_CONTROL_MAX_SPD_DIM, ws) == GOBOT_STATUS_OK,
          "workspace init(64) must succeed with 0 allocs");

    const gobot_handshake_requirements_t req = GOBOT_HANDSHAKE_REQUIREMENTS_INIT;
    gobot_build_info_t info = GOBOT_BUILD_INFO_INIT;
    CHECK(gobot_verify_handshake(&req, &info) == GOBOT_STATUS_OK,
          "handshake must succeed with 0 allocs");

    CHECK(gobot_verify_fp_environment() == GOBOT_STATUS_OK,
          "gobot_verify_fp_environment must succeed with 0 allocs");

    const double a3[9] = {4.0, 1.0, 0.0, 1.0, 3.0, 1.0, 0.0, 1.0, 2.0};
    const double b3[3] = {4.0, -3.75, -0.5};
    double x3[3] = {0.0, 0.0, 0.0};
    CHECK(gobot_control_solve_spd_3x3(a3, b3, x3) == GOBOT_STATUS_OK,
          "gobot_control_solve_spd_3x3 must succeed with 0 allocs");

    double fma_out = 0.0;
    double sep_out = 0.0;
    CHECK(gobot_control_fma_probe(1.0 + std::ldexp(1.0, -27),
                                  1.0 - std::ldexp(1.0, -27),
                                  -1.0,
                                  &fma_out,
                                  &sep_out) == GOBOT_STATUS_OK,
          "fma probe must succeed with 0 allocs");

    for (const std::uint32_t dim : dims) {
        const std::size_t n = dim;
        for (std::size_t i = 0; i < n * n; ++i) {
            a_mat[i] = 0.0;
        }
        for (std::size_t i = 0; i < n; ++i) {
            x_true[i] = 0.1 * static_cast<double>(i + 1) - 1.0;
            a_mat[i * n + i] = 8.0 + 0.05 * static_cast<double>(i);
            if (i + 1 < n) {
                a_mat[(i + 1) * n + i] = -0.5;
                a_mat[i * n + (i + 1)] = -0.5;
            }
        }
        for (std::size_t r = 0; r < n; ++r) {
            double sum = 0.0;
            for (std::size_t c = 0; c < n; ++c) {
                sum += a_mat[c * n + r] * x_true[c];
            }
            b_vec[r] = sum;
        }

        gobot_spd_solve_desc_t desc = GOBOT_SPD_SOLVE_DESC_INIT;
        desc.dim = dim;
        desc.a_col_major = a_mat.data();
        desc.a_len = static_cast<std::uint64_t>(n * n);
        desc.b = b_vec.data();
        desc.b_len = static_cast<std::uint64_t>(n);
        desc.x_out = x_out.data();
        desc.x_len = static_cast<std::uint64_t>(n);

        gobot_spd_solve_metrics_t metrics = GOBOT_SPD_SOLVE_METRICS_INIT;
        for (int iter = 0; iter < 50; ++iter) {
            CHECK(gobot_spd_solve(&ws, &desc, &metrics) == GOBOT_STATUS_OK,
                  "hot-loop gobot_spd_solve must succeed");
        }
        CHECK(metrics.max_abs_residual < 1e-12, "hot-loop solve residual must be tight");
        for (std::size_t i = 0; i < n; ++i) {
            CHECK(std::abs(x_out[i] - x_true[i]) < 1e-12, "hot-loop solve accuracy");
        }
    }

    g_count_allocs.store(false, std::memory_order_relaxed);
    const std::uint64_t observed = g_alloc_count.load(std::memory_order_relaxed);
    CHECK(observed == 0ULL, "control SDK hot paths must perform 0 C++/Eigen heap allocations");

    std::printf("ControlSdk.ZeroAllocCore PASS: dims={1,3,15,32,64} x50, operator_new_allocs=0\n");
    return 0;
}
