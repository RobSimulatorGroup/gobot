#include <gtest/gtest.h>
#include "gobot/simulation/simulation_session.hpp"

namespace gobot {
namespace {
class FakeExecutor : public SimulationExecutor {
public:
    int calls{0};
    int fail_at{0};
    int closed{0};
    mutable int validate_reset_calls{0};
    bool poison{false};
    bool validate_reset_fails{false};
    bool reset_fails{false};
    bool reset_escalates_all{false};
    std::vector<std::size_t> reset_indices;
    std::vector<SimulationMicrostepResult> Advance(double dt) override {
        ++calls;
        if (poison) return {{true, dt}, {true, std::numeric_limits<double>::quiet_NaN()}};
        if (calls == fail_at) return {{.error = "rolled back", .requires_reset = false},
                                     {.error = "Newton limit", .failing_shard = 1}};
        return {{true, dt}, {true, dt}};
    }
    void ValidateReset(const std::vector<std::size_t>&) const override {
        ++validate_reset_calls;
        if (validate_reset_fails) {
            throw std::runtime_error("partial reset unsupported within a shard");
        }
    }
    std::vector<std::size_t> FaultedEnvironments() const override {
        if (reset_escalates_all) return {0, 1};
        return {};
    }
    void Reset(const std::vector<std::size_t>& indices) override {
        if (reset_fails) throw std::runtime_error("reset failure");
        reset_indices = indices;
    }
    void Close() override { ++closed; }
};
}

TEST(SimulationSessionContract, CountsMicrostepsAndPreservesCommittedTimeOnFailure) {
    auto executor = std::make_shared<FakeExecutor>();
    SimulationSession session(executor, 2, .002, 2);
    executor->fail_at = 4;
    auto result = session.Step({3});
    EXPECT_FALSE(result.Completed());
    EXPECT_EQ(result.environments[0].completed_microsteps, 3);
    EXPECT_EQ(result.environments[0].completed_ticks, 1);
    EXPECT_DOUBLE_EQ(result.environments[0].advanced_time, .006);
    EXPECT_DOUBLE_EQ(session.GetClocks()[0].time, .006);
    EXPECT_EQ(result.environments[1].failing_shard, 1);
    EXPECT_THROW(session.Step(), std::logic_error);
    EXPECT_EQ(executor->calls, 4);
    session.Reset();
    EXPECT_TRUE(session.Step().Completed());
    EXPECT_EQ(session.GetClocks()[0].episode, 1);
    EXPECT_EQ(session.GetClocks()[0].tick, 1);
}

TEST(SimulationSessionContract, InvalidBatchResultCannotPartiallyCommitClocks) {
    auto executor = std::make_shared<FakeExecutor>();
    SimulationSession session(executor, 2, .002);
    executor->poison = true;
    auto result = session.Step();
    for (const auto& env : result.environments) EXPECT_FALSE(env.state_valid);
    for (const auto& clock : session.GetClocks()) EXPECT_EQ(clock.time, 0);
}

TEST(SimulationSessionContract, ResetFailedEnvironmentPreservesHealthyMicrostepPhase) {
    auto executor = std::make_shared<FakeExecutor>();
    SimulationSession session(executor, 2, .002, 3);
    executor->fail_at = 5;
    const auto failed = session.Step({3});
    ASSERT_FALSE(failed.Completed());
    EXPECT_FALSE(failed.environments[0].requires_reset);
    EXPECT_TRUE(failed.environments[1].requires_reset);
    EXPECT_FALSE(session.GetClocks()[0].faulted);
    EXPECT_TRUE(session.GetClocks()[1].faulted);
    session.Reset({1});
    executor->fail_at = 8;
    const auto resumed = session.Step();
    EXPECT_EQ(resumed.environments[0].completed_ticks, 1);
    EXPECT_EQ(resumed.environments[1].completed_ticks, 0);
    EXPECT_EQ(session.GetClocks()[0].microstep, 6);
    EXPECT_EQ(session.GetClocks()[0].tick, 2);
    EXPECT_NEAR(session.GetClocks()[0].time, .012, 1e-14);
    EXPECT_EQ(session.GetClocks()[1].microstep, 2);
    EXPECT_EQ(session.GetClocks()[1].tick, 0);
    EXPECT_DOUBLE_EQ(session.GetClocks()[1].time, .004);
}

TEST(SimulationSessionContract, ResetPreservesUnselectedEnvironmentAndValidatesBeforeMutation) {
    auto executor = std::make_shared<FakeExecutor>();
    SimulationSession session(executor, 2, .002);
    ASSERT_TRUE(session.Step({3}).Completed());
    session.Reset({1});
    EXPECT_EQ(session.GetClocks()[0].tick, 3);
    EXPECT_DOUBLE_EQ(session.GetClocks()[0].time, .006);
    EXPECT_EQ(session.GetClocks()[1].tick, 0);
    EXPECT_EQ(session.GetClocks()[1].episode, 1);
    EXPECT_THROW(session.Reset({0, 0}), std::invalid_argument);
    EXPECT_THROW(session.Reset({2}), std::invalid_argument);
    EXPECT_EQ(executor->reset_indices, std::vector<std::size_t>{1});
    executor->reset_fails = true;
    EXPECT_THROW(session.Reset({0}), std::runtime_error);
    EXPECT_DOUBLE_EQ(session.GetClocks()[0].time, .006);
    EXPECT_TRUE(session.GetClocks()[0].faulted);
}

TEST(SimulationSessionContract, CloseIsIdempotentAndRequestsAreValidated) {
    auto executor = std::make_shared<FakeExecutor>();
    {
        SimulationSession session(executor, 2, .002);
        EXPECT_THROW(session.Step({0}), std::invalid_argument);
        session.Close();
        session.Close();
        EXPECT_THROW(session.Step(), std::logic_error);
    }
    EXPECT_EQ(executor->closed, 1);
    EXPECT_EQ(executor->calls, 0);
}

TEST(SimulationSessionContract, PreFlightValidateResetFailureHasZeroSideEffects) {
    auto executor = std::make_shared<FakeExecutor>();
    SimulationSession session(executor, 2, .002);
    ASSERT_TRUE(session.Step({3}).Completed());
    ASSERT_EQ(session.GetClocks()[0].tick, 3u);
    ASSERT_EQ(session.GetClocks()[1].tick, 3u);

    executor->validate_reset_fails = true;
    EXPECT_THROW(session.Reset({0}), std::runtime_error);
    EXPECT_EQ(executor->validate_reset_calls, 1);
    EXPECT_TRUE(executor->reset_indices.empty());
    EXPECT_FALSE(session.GetClocks()[0].faulted);
    EXPECT_FALSE(session.GetClocks()[1].faulted);
    EXPECT_EQ(session.GetClocks()[0].tick, 3u);
    EXPECT_EQ(session.GetClocks()[0].episode, 0u);
    EXPECT_DOUBLE_EQ(session.GetClocks()[0].time, .006);

    // Session stays completely healthy after pre-flight rejection.
    executor->validate_reset_fails = false;
    EXPECT_TRUE(session.Step({1}).Completed());
    EXPECT_EQ(session.GetClocks()[0].tick, 4u);
    EXPECT_EQ(session.GetClocks()[1].tick, 4u);

    // Execution-phase Reset failure after ValidateReset passes DOES latch fault.
    executor->reset_fails = true;
    EXPECT_THROW(session.Reset({0}), std::runtime_error);
    EXPECT_EQ(executor->validate_reset_calls, 2);
    EXPECT_TRUE(session.GetClocks()[0].faulted);
    EXPECT_FALSE(session.GetClocks()[1].faulted);

    // If Reset escalates globally (e.g. BatchGlobal CUDA fault), all faulted
    // environments reported by the executor are synchronized into clocks.
    executor->reset_escalates_all = true;
    EXPECT_THROW(session.Reset({0}), std::runtime_error);
    EXPECT_TRUE(session.GetClocks()[0].faulted);
    EXPECT_TRUE(session.GetClocks()[1].faulted);
}

TEST(SimulationSessionContract, ValidateAndSetRestoredClocksRejectsInvalidWithoutMutation) {
    auto executor = std::make_shared<FakeExecutor>();
    SimulationSession session(executor, 2, .002, 2);
    ASSERT_TRUE(session.Step({3}).Completed());
    ASSERT_EQ(session.GetClocks()[0].tick, 3u);
    ASSERT_EQ(session.GetClocks()[0].microstep, 6u);
    ASSERT_NEAR(session.GetClocks()[0].time, .012, 1e-14);

    const auto expect_rejected = [&](const std::vector<SimulationEnvironmentClock>& bad_clocks) {
        EXPECT_THROW(session.ValidateRestoredClocks(bad_clocks), std::invalid_argument);
        EXPECT_THROW(session.SetRestoredClocks(bad_clocks), std::invalid_argument);
        EXPECT_EQ(session.GetClocks()[0].tick, 3u);
        EXPECT_EQ(session.GetClocks()[0].microstep, 6u);
        EXPECT_NEAR(session.GetClocks()[0].time, .012, 1e-14);
        EXPECT_FALSE(session.GetClocks()[0].faulted);
        EXPECT_TRUE(session.IsEnvironmentStateValid(0));
    };

    // Wrong environment count
    expect_rejected({{.tick = 1, .microstep = 2, .time = .004}});
    // Negative time
    expect_rejected({{.tick = 1, .microstep = 2, .time = -1.0}, {.tick = 1, .microstep = 2, .time = .004}});
    // NaN time
    expect_rejected({{.tick = 1, .microstep = 2, .time = std::numeric_limits<double>::quiet_NaN()},
                     {.tick = 1, .microstep = 2, .time = .004}});
    // +Inf / -Inf time
    expect_rejected({{.tick = 1, .microstep = 2, .time = std::numeric_limits<double>::infinity()},
                     {.tick = 1, .microstep = 2, .time = .004}});
    expect_rejected({{.tick = 1, .microstep = 2, .time = -std::numeric_limits<double>::infinity()},
                     {.tick = 1, .microstep = 2, .time = .004}});
    // tick != microstep / substeps
    expect_rejected({{.tick = 2, .microstep = 2, .time = .004}, {.tick = 1, .microstep = 2, .time = .004}});

    // Valid restore (including mid-tick microstep consistent with tick = microstep / substeps)
    const std::vector<SimulationEnvironmentClock> good_clocks{
            {.episode = 2, .tick = 1, .microstep = 2, .time = .004, .faulted = false},
            {.episode = 1, .tick = 0, .microstep = 1, .time = .002, .faulted = false},
    };
    EXPECT_NO_THROW(session.ValidateRestoredClocks(good_clocks));
    EXPECT_NO_THROW(session.SetRestoredClocks(good_clocks));
    EXPECT_EQ(session.GetClocks()[0].episode, 2u);
    EXPECT_EQ(session.GetClocks()[0].tick, 1u);
    EXPECT_EQ(session.GetClocks()[1].microstep, 1u);
    EXPECT_DOUBLE_EQ(session.GetClocks()[1].time, .002);
}
} // namespace gobot
