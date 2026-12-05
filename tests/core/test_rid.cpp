/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Zikun Yu, 23-3-20
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <atomic>
#include <mutex>
#include <thread>
#include <vector>

#include "gobot/core/rid.hpp"
#include "gobot/core/rid_owner.hpp"

TEST(TestRID, constructor) {
    gobot::RID rid;

    ASSERT_EQ(rid.GetID(), 0);
}

TEST(TestRID, factory) {
    auto rid = gobot::RID::FromUint64(1);

    ASSERT_EQ(rid.GetID(), 1);
}

TEST(TestRID, operators) {
    using namespace gobot;

    auto rid = RID::FromUint64(1);

    auto rid_zero = RID::FromUint64(0);
    auto rid_one = RID::FromUint64(1);
    auto rid_two = RID::FromUint64(2);

    ASSERT_FALSE(rid == rid_zero);
    ASSERT_TRUE(rid == rid_one);
    ASSERT_FALSE(rid == rid_two);

    ASSERT_FALSE(rid < rid_zero);
    ASSERT_FALSE(rid < rid_one);
    ASSERT_TRUE(rid < rid_two);

    ASSERT_FALSE(rid <= rid_zero);
    ASSERT_TRUE(rid <= rid_one);
    ASSERT_TRUE(rid <= rid_two);

    ASSERT_TRUE(rid > rid_zero);
    ASSERT_FALSE(rid > rid_one);
    ASSERT_FALSE(rid > rid_two);

    ASSERT_TRUE(rid >= rid_zero);
    ASSERT_TRUE(rid >= rid_one);
    ASSERT_FALSE(rid >= rid_two);

    ASSERT_TRUE(rid != rid_zero);
    ASSERT_FALSE(rid != rid_one);
    ASSERT_TRUE(rid != rid_two);
}

TEST(TestRID, methods) {
    using namespace gobot;

    auto rid_zero = RID::FromUint64(0);
    auto rid_one = RID::FromUint64(1);

    ASSERT_FALSE(rid_zero.IsValid());
    ASSERT_TRUE(rid_zero.IsNull());

    ASSERT_TRUE(rid_one.IsValid());
    ASSERT_FALSE(rid_one.IsNull());

    ASSERT_EQ(rid_one.GetLocalIndex(), 1);

    ASSERT_EQ(RID::FromUint64(4'294'967'295).GetLocalIndex(), 4'294'967'295);
    ASSERT_EQ(RID::FromUint64(4'294'967'297).GetLocalIndex(), 1);
}

TEST(TestRID, ThreadSafeAllocConcurrentGrowAndInvalidLookups) {
    using namespace gobot;

    // 1 element per chunk forces realloc on every new high-water allocation.
    RID_Alloc<int, true> alloc(sizeof(int));

    const RID uninitialized_rid = alloc.AllocateRID();
    EXPECT_EQ(alloc.GetOrNull(uninitialized_rid), nullptr);

    const RID freed_rid = alloc.MakeRID(77);
    ASSERT_NE(alloc.GetOrNull(freed_rid), nullptr);
    EXPECT_EQ(*alloc.GetOrNull(freed_rid), 77);
    alloc.Free(freed_rid);
    EXPECT_EQ(alloc.GetOrNull(freed_rid), nullptr);

    constexpr int kWriterThreads = 3;
    constexpr int kReaderThreads = 3;
    constexpr int kIterations = 200;

    std::atomic<bool> start{false};
    std::atomic<int> writers_done{0};
    std::mutex live_mutex;
    std::vector<std::pair<RID, int>> live_rids;

    std::vector<std::thread> threads;
    for (int t = 0; t < kWriterThreads; ++t) {
        threads.emplace_back([&, t]() {
            while (!start.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            for (int i = 0; i < kIterations; ++i) {
                const int expected = t * 10000 + i;
                const RID rid = alloc.MakeRID(expected);
                {
                    std::lock_guard<std::mutex> lock(live_mutex);
                    live_rids.emplace_back(rid, expected);
                }

                // Own RID remains alive until this thread frees it below.
                int* value = alloc.GetOrNull(rid);
                ASSERT_NE(value, nullptr);
                EXPECT_EQ(*value, expected);

                if (i % 2 == 0) {
                    std::lock_guard<std::mutex> lock(live_mutex);
                    for (auto it = live_rids.begin(); it != live_rids.end(); ++it) {
                        if (it->first == rid) {
                            live_rids.erase(it);
                            break;
                        }
                    }
                    alloc.Free(rid);
                }
            }
            writers_done.fetch_add(1, std::memory_order_release);
        });
    }

    for (int r = 0; r < kReaderThreads; ++r) {
        threads.emplace_back([&]() {
            while (!start.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            while (writers_done.load(std::memory_order_acquire) < kWriterThreads) {
                EXPECT_EQ(alloc.GetOrNull(uninitialized_rid), nullptr);
                EXPECT_EQ(alloc.GetOrNull(freed_rid), nullptr);
                {
                    // Hold live_mutex so concurrent writers cannot Free the RID
                    // while we dereference the returned pointer.
                    std::lock_guard<std::mutex> lock(live_mutex);
                    if (!live_rids.empty()) {
                        const auto [rid, expected] = live_rids.back();
                        int* ptr = alloc.GetOrNull(rid);
                        ASSERT_NE(ptr, nullptr);
                        EXPECT_EQ(*ptr, expected);
                    }
                }
            }
        });
    }

    start.store(true, std::memory_order_release);
    for (auto& thread : threads) {
        thread.join();
    }

    for (const auto& [rid, _] : live_rids) {
        alloc.Free(rid);
    }
    // Initialize then free uninitialized_rid so destructor sees zero leaks.
    alloc.InitializeRID(uninitialized_rid, 0);
    alloc.Free(uninitialized_rid);
    EXPECT_EQ(alloc.GetRidCount(), 0u);
}

