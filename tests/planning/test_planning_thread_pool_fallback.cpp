#include "planning_types.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef GOBOT_PLANNING_HAS_TBB
#error "test_planning_thread_pool_fallback must be compiled without GOBOT_PLANNING_HAS_TBB"
#endif

namespace gp = gobot::planning;

TEST(PlanningThreadPoolFallback, ParallelForNestedConcurrentAndExceptionRecovery) {
    auto& pool = gp::ThreadPool::instance();
    EXPECT_GE(pool.max_threads(), 1u);
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(&pool), gp::gobot_planning_thread_pool_address());

    // 1. Basic multi-chunk parallel_for covers every index exactly once.
    {
        constexpr int64_t kN = 1024;
        std::vector<int> hits(static_cast<size_t>(kN), 0);
        pool.parallel_for(kN, 8, [&](int64_t b, int64_t e) {
            for (int64_t i = b; i < e; ++i) {
                hits[static_cast<size_t>(i)] += 1;
            }
        });
        for (int64_t i = 0; i < kN; ++i) {
            EXPECT_EQ(hits[static_cast<size_t>(i)], 1) << "index=" << i;
        }
    }

    // 2. Nested parallel_for must not deadlock (fallback dispatch_mutex try_to_lock runs inner inline).
    {
        constexpr int64_t kOuter = 32;
        constexpr int64_t kInner = 64;
        std::vector<int64_t> row_sums(static_cast<size_t>(kOuter), 0);
        pool.parallel_for(kOuter, 1, [&](int64_t ob, int64_t oe) {
            for (int64_t r = ob; r < oe; ++r) {
                std::atomic<int64_t> sum{0};
                pool.parallel_for(kInner, 4, [&](int64_t ib, int64_t ie) {
                    int64_t local = 0;
                    for (int64_t c = ib; c < ie; ++c) {
                        local += r * kInner + c;
                    }
                    sum.fetch_add(local, std::memory_order_relaxed);
                });
                row_sums[static_cast<size_t>(r)] = sum.load(std::memory_order_relaxed);
            }
        });
        const int64_t total = std::accumulate(row_sums.begin(), row_sums.end(), int64_t{0});
        const int64_t n = kOuter * kInner;
        EXPECT_EQ(total, n * (n - 1) / 2);
    }

    // 3. Concurrent callers from multiple external threads.
    {
        constexpr int kThreads = 4;
        constexpr int kRounds = 12;
        constexpr int64_t kWork = 256;
        std::atomic<int> failures{0};
        std::vector<std::thread> callers;
        callers.reserve(kThreads);
        for (int t = 0; t < kThreads; ++t) {
            callers.emplace_back([&, t] {
                for (int round = 0; round < kRounds; ++round) {
                    std::vector<int> out(static_cast<size_t>(kWork), 0);
                    pool.parallel_for(kWork, 8, [&](int64_t b, int64_t e) {
                        for (int64_t i = b; i < e; ++i) {
                            out[static_cast<size_t>(i)] = static_cast<int>(i + t + round);
                        }
                    });
                    for (int64_t i = 0; i < kWork; ++i) {
                        if (out[static_cast<size_t>(i)] != static_cast<int>(i + t + round)) {
                            failures.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                }
            });
        }
        for (auto& th : callers) th.join();
        EXPECT_EQ(failures.load(), 0);
    }

    // 4. Exception thrown from a worker chunk (when > 1 thread) and from chunk 0 must rethrow cleanly
    //    and leave the worker pool usable for subsequent parallel_for calls.
    {
        if (pool.max_threads() > 1u) {
            EXPECT_THROW(
                pool.parallel_for(256, 8, [](int64_t b, int64_t e) {
                    if (b > 0 && b < e) {
                        throw std::runtime_error("worker chunk failure");
                    }
                }),
                std::runtime_error);
        }

        EXPECT_THROW(
            pool.parallel_for(256, 8, [](int64_t b, int64_t e) {
                if (b == 0 && e > 0) {
                    throw std::runtime_error("caller chunk failure");
                }
            }),
            std::runtime_error);

        std::atomic<int64_t> recovered_sum{0};
        pool.parallel_for(512, 8, [&](int64_t b, int64_t e) {
            int64_t local = 0;
            for (int64_t i = b; i < e; ++i) local += i;
            recovered_sum.fetch_add(local, std::memory_order_relaxed);
        });
        EXPECT_EQ(recovered_sum.load(), 512LL * 511LL / 2LL);
    }
}
