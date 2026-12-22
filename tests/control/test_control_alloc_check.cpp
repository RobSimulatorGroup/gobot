/*
 * Verification suite for Gobot M1.3 opt-in `GOB_CONTROL_ALLOC_CHECK=ON`
 * instrumentation, single-owner static multi-library linkage, hot-loop
 * zero-allocation ProxQP solving, dual-thread isolation, and preservation of
 * non-allocation `eigen_assert` abort semantics.
 *
 * Copyright (c) 2021-2026, RobSimulatorGroup.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/wait.h>
#include <unistd.h>
#endif

#if defined(GOBOT_CONTROL_ALLOC_CHECK) && !defined(GOBOT_CONTROL_SHARED)
#include "gobot/control/alloc_check.hpp"
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-anon-enum-enum-conversion"
#endif
#include <Eigen/Core>
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
#endif

#include "gobot/control/sdk.hpp"

extern "C" double gobot_test_companion_lib_allocate_all_forms(void);

namespace {

#define CHECK(cond, msg)                                                            \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, (msg));  \
            return 1;                                                               \
        }                                                                           \
    } while (false)

#if defined(GOBOT_CONTROL_ALLOC_CHECK)
void BuildSynthetic15DofFrame(std::size_t frame_idx,
                              std::size_t m_eq,
                              std::size_t m_ineq,
                              std::array<double, 15 * 15>& h,
                              std::array<double, 15>& g,
                              std::array<double, 6 * 15>& a_eq,
                              std::array<double, 6>& b_eq,
                              std::array<double, 64 * 15>& a_ineq,
                              std::array<double, 64>& u_ineq,
                              std::array<double, 15>& lb,
                              std::array<double, 15>& ub) {
    constexpr std::size_t kN = 15U;
    h.fill(0.0);
    for (std::size_t i = 0; i < kN; ++i) {
        h[i * kN + i] = 4.0 + 0.1 * static_cast<double>(i);
        if (i + 1U < kN) {
            h[i * kN + (i + 1U)] = 0.15;
            h[(i + 1U) * kN + i] = 0.15;
        }
        g[i] = std::sin(0.17 * static_cast<double>(frame_idx + i + 1U)) * 1.2;
        lb[i] = -1.5;
        ub[i] = 1.5;
    }
    a_eq.fill(0.0);
    for (std::size_t r = 0; r < m_eq; ++r) {
        a_eq[r * kN + r] = 1.0;
        a_eq[r * kN + (r + 6U)] = 0.35;
        b_eq[r] = 0.1 * std::cos(0.11 * static_cast<double>(frame_idx + r));
    }
    a_ineq.fill(0.0);
    for (std::size_t r = 0; r < m_ineq; ++r) {
        const std::size_t c0 = r % kN;
        const std::size_t c1 = (r * 5U + 3U) % kN;
        const double sgn = (r % 2U == 0U) ? 1.0 : -1.0;
        a_ineq[r * kN + c0] = sgn * 0.8;
        if (c1 != c0) {
            a_ineq[r * kN + c1] = -0.25 * sgn;
        }
        u_ineq[r] = 0.9 + 0.02 * static_cast<double>(r);
    }
}
#endif

}  // namespace

int main() {
    using namespace gobot::control;

#if !defined(GOBOT_CONTROL_ALLOC_CHECK)
    CHECK(!AllocCheckIsEnabled(), "ALLOC_CHECK=OFF must report is_enabled == false");
    CHECK((BuildFeaturesMask() & kFeatureAllocCheck) == 0ULL,
          "ALLOC_CHECK=OFF must clear GOBOT_FEATURE_ALLOC_CHECK");
    AllocCounts c = GOBOT_ALLOC_COUNTS_INIT;
    CHECK(gobot_alloc_check_get_thread(&c) == GOBOT_STATUS_UNSUPPORTED,
          "OFF get_thread -> UNSUPPORTED");
    CHECK(gobot_alloc_check_get_global(&c) == GOBOT_STATUS_UNSUPPORTED,
          "OFF get_global -> UNSUPPORTED");
    double v = 0.0;
    CHECK(gobot_alloc_check_probe_eigen(&v) == GOBOT_STATUS_UNSUPPORTED,
          "OFF probe_eigen -> UNSUPPORTED");
    CHECK(gobot_alloc_check_probe_cpp_new(&v) == GOBOT_STATUS_UNSUPPORTED,
          "OFF probe_cpp_new -> UNSUPPORTED");
    CHECK(gobot_alloc_check_probe_cpp_new_aligned(64U, &v) == GOBOT_STATUS_UNSUPPORTED,
          "OFF probe_cpp_new_aligned -> UNSUPPORTED");
    CHECK(gobot_alloc_check_probe_cpp_new_nothrow(&v) == GOBOT_STATUS_UNSUPPORTED,
          "OFF probe_cpp_new_nothrow -> UNSUPPORTED");
    /* Companion static lib still runs cleanly with zero global allocator override. */
    CHECK(std::abs(gobot_test_companion_lib_allocate_all_forms() - 12.0) < 1e-12,
          "companion static lib runs under ALLOC_CHECK=OFF");
    std::printf("ControlSdk.AllocCheckAndMultiLib PASS (ALLOC_CHECK=OFF fail-closed)\n");
    return 0;
#else
    CHECK(AllocCheckIsEnabled(), "ALLOC_CHECK=ON must report is_enabled == true");
    CHECK((BuildFeaturesMask() & kFeatureAllocCheck) != 0ULL,
          "ALLOC_CHECK=ON must set GOBOT_FEATURE_ALLOC_CHECK");

    /* 1. Positive-control probes for Eigen + plain/array/aligned/nothrow new & delete. */
    AllocCounts counts = GOBOT_ALLOC_COUNTS_INIT;
    double probe_out = 0.0;

    CHECK(gobot_alloc_check_reset_thread() == GOBOT_STATUS_OK, "reset thread");
    CHECK(gobot_alloc_check_probe_eigen(&probe_out) == GOBOT_STATUS_OK, "probe_eigen");
    CHECK(std::abs(probe_out - 80.0) < 1e-12, "probe_eigen value");
    CHECK(gobot_alloc_check_get_thread(&counts) == GOBOT_STATUS_OK, "get_thread eigen");
    CHECK(counts.eigen_malloc_count >= 1ULL, "probe_eigen must trigger eigen_malloc_count");

    CHECK(gobot_alloc_check_reset_thread() == GOBOT_STATUS_OK, "reset thread new");
    CHECK(gobot_alloc_check_probe_cpp_new(&probe_out) == GOBOT_STATUS_OK, "probe_cpp_new");
    CHECK(std::abs(probe_out - 3.5) < 1e-12, "probe_cpp_new value");
    CHECK(gobot_alloc_check_get_thread(&counts) == GOBOT_STATUS_OK, "get_thread new");
    CHECK(counts.cpp_new_count >= 2ULL && counts.cpp_delete_count >= 2ULL,
          "probe_cpp_new must count scalar + array new and delete");

    CHECK(gobot_alloc_check_reset_thread() == GOBOT_STATUS_OK, "reset thread aligned");
    CHECK(gobot_alloc_check_probe_cpp_new_aligned(64U, &probe_out) == GOBOT_STATUS_OK,
          "probe_cpp_new_aligned(64)");
    CHECK(std::abs(probe_out - 4.5) < 1e-12, "probe_cpp_new_aligned value");
    CHECK(gobot_alloc_check_get_thread(&counts) == GOBOT_STATUS_OK, "get_thread aligned");
    CHECK(counts.cpp_new_count >= 1ULL && counts.cpp_delete_count >= 1ULL,
          "probe_cpp_new_aligned must count aligned new and delete");

    CHECK(gobot_alloc_check_reset_thread() == GOBOT_STATUS_OK, "reset thread nothrow");
    CHECK(gobot_alloc_check_probe_cpp_new_nothrow(&probe_out) == GOBOT_STATUS_OK,
          "probe_cpp_new_nothrow");
    CHECK(std::abs(probe_out - 5.25) < 1e-12, "probe_cpp_new_nothrow value");
    CHECK(gobot_alloc_check_get_thread(&counts) == GOBOT_STATUS_OK, "get_thread nothrow");
    CHECK(counts.cpp_new_count >= 1ULL && counts.cpp_delete_count >= 1ULL,
          "probe_cpp_new_nothrow must count nothrow new and delete");

    /* 2. Static multi-library single-owner check: companion static library linked
     *    alongside libgobot.a has all 4 C++ alloc/free forms intercepted cleanly. */
#if !defined(GOBOT_CONTROL_SHARED)
    CHECK(gobot_alloc_check_reset_thread() == GOBOT_STATUS_OK, "reset thread companion");
    CHECK(gobot_alloc_check_set_thread_enabled(1U) == GOBOT_STATUS_OK, "enable thread");
    const double comp_sum = gobot_test_companion_lib_allocate_all_forms();
    CHECK(gobot_alloc_check_set_thread_enabled(0U) == GOBOT_STATUS_OK, "disable thread");
    CHECK(std::abs(comp_sum - 12.0) < 1e-12, "companion sum");
    CHECK(gobot_alloc_check_get_thread(&counts) == GOBOT_STATUS_OK, "get_thread companion");
    CHECK(counts.cpp_new_count >= 4ULL && counts.cpp_delete_count >= 4ULL,
          "static single-owner alloc-check must capture all 4 alloc & delete forms from companion lib");
#endif

    /* 3. Hot-loop zero-allocation proof for 15-DOF ProxQP across normal, varying
     *    m_ineq (0..64), infeasible, MaxIter, and recovery solves. */
    ProxQpSolver solver;
    CHECK(ProxQpSolver::Create(15U, 6U, 64U, true, solver) == GOBOT_STATUS_OK,
          "create 15-DOF solver");
    std::array<double, 15 * 15> h{};
    std::array<double, 15> g{};
    std::array<double, 6 * 15> a_eq{};
    std::array<double, 6> b_eq{};
    std::array<double, 64 * 15> a_ineq{};
    std::array<double, 64> u_ineq{};
    std::array<double, 15> lb{};
    std::array<double, 15> ub{};
    const QpSettings settings = DefaultQpSettings();
    QpSolution sol = GOBOT_QP_SOLUTION_INIT;

    CHECK(gobot_alloc_check_reset_thread() == GOBOT_STATUS_OK, "reset before hot loop");
    CHECK(gobot_alloc_check_reset_global() == GOBOT_STATUS_OK, "reset global before hot loop");
    CHECK(gobot_alloc_check_set_global_enabled(1U) == GOBOT_STATUS_OK, "enable global");

    for (std::size_t frame = 0; frame < 60U; ++frame) {
        const std::size_t m_ineq = (frame % 4U == 0U) ? 0U : (16U * (frame % 4U));
        const std::size_t m_eq = (frame % 5U == 0U) ? 0U : 6U;
        BuildSynthetic15DofFrame(frame, m_eq, m_ineq, h, g, a_eq, b_eq, a_ineq, u_ineq, lb, ub);
        if (frame == 25U) {
            /* Inject trivial contradiction to verify infeasible + reset stays 0 allocs. */
            lb[0] = 2.0;
            ub[0] = -2.0;
        }
        QpProblem prob = GOBOT_QP_PROBLEM_INIT;
        prob.n = 15U;
        prob.m_eq = static_cast<std::uint32_t>(m_eq);
        prob.m_ineq = static_cast<std::uint32_t>(m_ineq);
        prob.h_row_major = h.data();
        prob.h_len = h.size();
        prob.g = g.data();
        prob.g_len = g.size();
        prob.a_eq_row_major = m_eq > 0U ? a_eq.data() : nullptr;
        prob.a_eq_len = m_eq * 15U;
        prob.b_eq = m_eq > 0U ? b_eq.data() : nullptr;
        prob.b_eq_len = m_eq;
        prob.a_ineq_row_major = m_ineq > 0U ? a_ineq.data() : nullptr;
        prob.a_ineq_len = m_ineq * 15U;
        prob.u_ineq = m_ineq > 0U ? u_ineq.data() : nullptr;
        prob.u_ineq_len = m_ineq;
        prob.lb = lb.data();
        prob.lb_len = 15U;
        prob.ub = ub.data();
        prob.ub_len = 15U;

        QpSettings s = settings;
        if (frame == 40U) {
            s.max_iter = 1U;
        }
        CHECK(solver.Solve(prob, s, sol) == GOBOT_STATUS_OK, "hot-loop solve ABI OK");
        if (frame == 25U) {
            CHECK(sol.qp_status == GOBOT_QP_STATUS_INFEASIBLE, "frame 25 infeasible");
        } else if (frame != 40U) {
            CHECK(sol.qp_status == GOBOT_QP_STATUS_OPTIMAL, "healthy frame OPTIMAL");
        }
    }

    CHECK(gobot_alloc_check_set_global_enabled(0U) == GOBOT_STATUS_OK, "disable global");
    AllocCounts global_counts = GOBOT_ALLOC_COUNTS_INIT;
    CHECK(gobot_alloc_check_get_thread(&counts) == GOBOT_STATUS_OK, "get_thread hot loop");
    CHECK(gobot_alloc_check_get_global(&global_counts) == GOBOT_STATUS_OK, "get_global hot loop");
    CHECK(counts.cpp_new_count == 0ULL && counts.cpp_delete_count == 0ULL &&
              counts.eigen_malloc_count == 0ULL,
          "15-DOF ProxQP hot loop must have 0 thread C++/Eigen allocs & frees");
    CHECK(global_counts.cpp_new_count == 0ULL && global_counts.cpp_delete_count == 0ULL &&
              global_counts.eigen_malloc_count == 0ULL,
          "15-DOF ProxQP hot loop must have 0 global C++/Eigen allocs & frees");

    /* 4. Concurrent dual-thread solver isolation (each owns independent ProxQpSolver). */
    int rc_a = 1;
    int rc_b = 1;
    auto run_worker = [](int seed, int& rc_out) {
        ProxQpSolver local_solver;
        if (ProxQpSolver::Create(15U, 6U, 32U, true, local_solver) != GOBOT_STATUS_OK) {
            rc_out = 20;
            return;
        }
        std::array<double, 15 * 15> lh{};
        std::array<double, 15> lg{};
        std::array<double, 6 * 15> la_eq{};
        std::array<double, 6> lb_eq{};
        std::array<double, 64 * 15> la_in{};
        std::array<double, 64> lu_in{};
        std::array<double, 15> llb{};
        std::array<double, 15> lub{};
        QpSolution lsol = GOBOT_QP_SOLUTION_INIT;
        const QpSettings ls = DefaultQpSettings();

        if (gobot_alloc_check_reset_thread() != GOBOT_STATUS_OK) {
            rc_out = 21;
            return;
        }
        for (std::size_t f = 0; f < 50U; ++f) {
            BuildSynthetic15DofFrame(
                f + static_cast<std::size_t>(seed) * 100U,
                6U,
                32U,
                lh,
                lg,
                la_eq,
                lb_eq,
                la_in,
                lu_in,
                llb,
                lub);
            QpProblem p = GOBOT_QP_PROBLEM_INIT;
            p.n = 15U;
            p.m_eq = 6U;
            p.m_ineq = 32U;
            p.h_row_major = lh.data();
            p.h_len = lh.size();
            p.g = lg.data();
            p.g_len = lg.size();
            p.a_eq_row_major = la_eq.data();
            p.a_eq_len = 6U * 15U;
            p.b_eq = lb_eq.data();
            p.b_eq_len = 6U;
            p.a_ineq_row_major = la_in.data();
            p.a_ineq_len = 32U * 15U;
            p.u_ineq = lu_in.data();
            p.u_ineq_len = 32U;
            p.lb = llb.data();
            p.lb_len = 15U;
            p.ub = lub.data();
            p.ub_len = 15U;
            if (local_solver.Solve(p, ls, lsol) != GOBOT_STATUS_OK ||
                lsol.qp_status != GOBOT_QP_STATUS_OPTIMAL) {
                rc_out = 22;
                return;
            }
        }
        AllocCounts lc = GOBOT_ALLOC_COUNTS_INIT;
        if (gobot_alloc_check_get_thread(&lc) != GOBOT_STATUS_OK ||
            lc.cpp_new_count != 0ULL || lc.cpp_delete_count != 0ULL ||
            lc.eigen_malloc_count != 0ULL) {
            rc_out = 23;
            return;
        }
        rc_out = 0;
    };
    std::thread t1(run_worker, 1, std::ref(rc_a));
    std::thread t2(run_worker, 2, std::ref(rc_b));
    t1.join();
    t2.join();
    CHECK(rc_a == 0 && rc_b == 0, "concurrent dual-thread zero-alloc isolation failed");

    /* 5. Non-allocation eigen_assert MUST preserve abort semantics (SIGABRT). */
#if (defined(__unix__) || defined(__APPLE__)) && !defined(GOBOT_CONTROL_SHARED)
    std::fflush(nullptr);
    const pid_t pid = fork();
    CHECK(pid >= 0, "fork for non-malloc eigen_assert check");
    if (pid == 0) {
        /* Silence stderr inside deliberate-abort child process. */
        (void)std::freopen("/dev/null", "w", stderr);
        Eigen::VectorXd a(2);
        Eigen::VectorXd b(3);
        a.setOnes();
        b.setOnes();
        volatile double bad = (a + b)(0);
        (void)bad;
        _exit(0);
    }
    int wstatus = 0;
    CHECK(waitpid(pid, &wstatus, 0) == pid, "waitpid child");
    CHECK(WIFSIGNALED(wstatus) && WTERMSIG(wstatus) == SIGABRT,
          "non-allocation eigen_assert must still abort with SIGABRT");
#endif

    std::printf("ControlSdk.AllocCheckAndMultiLib PASS (ALLOC_CHECK=ON, 0 hot-loop allocs/frees)\n");
    return 0;
#endif
}
