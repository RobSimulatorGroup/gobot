#include <gtest/gtest.h>

#include <atomic>
#include <thread>
#include <type_traits>
#include <vector>

#include <gobot/core/notification_enum.hpp>
#include <gobot/core/object.hpp>

namespace gobot {

class TestObject : public Object {
    GOBCLASS(TestObject, Object)
};

} // namespace gobot

TEST(TestObjectDB, ResolvesLiveObjectByGenerationalId) {
    auto* object = gobot::Object::New<gobot::TestObject>();
    const gobot::ObjectID id = object->GetInstanceId();

    EXPECT_EQ(gobot::ObjectDB::GetInstance(id), object);

    gobot::Object::Delete(object);
}

TEST(TestObjectDB, DeletedObjectIdDoesNotResolve) {
    auto* object = gobot::Object::New<gobot::TestObject>();
    const gobot::ObjectID id = object->GetInstanceId();

    gobot::Object::Delete(object);

    EXPECT_EQ(gobot::ObjectDB::GetInstance(id), nullptr);
}

TEST(TestObjectDB, ReusedSlotDoesNotResolveOldId) {
    auto* first = gobot::Object::New<gobot::TestObject>();
    const gobot::ObjectID first_id = first->GetInstanceId();
    gobot::Object::Delete(first);

    auto* second = gobot::Object::New<gobot::TestObject>();
    const gobot::ObjectID second_id = second->GetInstanceId();

    EXPECT_EQ(gobot::ObjectDB::GetInstance(first_id), nullptr);
    EXPECT_EQ(gobot::ObjectDB::GetInstance(second_id), second);
    EXPECT_NE(first_id, second_id);

    gobot::Object::Delete(second);
}

TEST(TestObjectDB, ObjectIsNonCopyableAndNonMovable) {
    EXPECT_FALSE(std::is_copy_constructible_v<gobot::Object>);
    EXPECT_FALSE(std::is_copy_assignable_v<gobot::Object>);
    EXPECT_FALSE(std::is_move_constructible_v<gobot::Object>);
    EXPECT_FALSE(std::is_move_assignable_v<gobot::Object>);
}

TEST(TestObjectDB, ConcurrentCreateLookupAndDeletePreservesOwnInstances) {
    constexpr int kThreadCount = 4;
    constexpr int kIterationsPerThread = 250;

    std::atomic<bool> start{false};
    std::vector<std::thread> threads;
    threads.reserve(kThreadCount);

    for (int t = 0; t < kThreadCount; ++t) {
        threads.emplace_back([&start]() {
            while (!start.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            for (int i = 0; i < kIterationsPerThread; ++i) {
                auto* obj = gobot::Object::New<gobot::TestObject>();
                const gobot::ObjectID id = obj->GetInstanceId();
                ASSERT_TRUE(id.IsValid());
                // Only inspect objects owned by this thread while they remain alive.
                EXPECT_EQ(gobot::ObjectDB::GetInstance(id), obj);
                gobot::Object::Delete(obj);
                EXPECT_EQ(gobot::ObjectDB::GetInstance(id), nullptr);
            }
        });
    }

    start.store(true, std::memory_order_release);
    for (auto& thread : threads) {
        thread.join();
    }
}
