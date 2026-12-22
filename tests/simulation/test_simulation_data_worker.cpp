#include <gtest/gtest.h>
#include <future>
#include "gobot/simulation/simulation_data_runtime.hpp"

namespace gobot {
namespace {
using Request = SimulationDataRuntime::Request;
using Operation = SimulationDataRuntime::Operation;

struct Probe {
    std::thread::id built, advanced, closed, destroyed;
    std::promise<void> entered;
    std::shared_future<void> release;
    bool block{false};
    bool malformed_snapshot{false};
};
class DataExecutor : public SimulationDataExecutor {
public:
    explicit DataExecutor(std::shared_ptr<Probe> probe) : probe_(std::move(probe)) {
        probe_->built = std::this_thread::get_id();
    }
    ~DataExecutor() override { probe_->destroyed = std::this_thread::get_id(); }
    std::vector<SimulationMicrostepResult> Advance(double dt) override {
        probe_->advanced = std::this_thread::get_id();
        if (probe_->block) {
            probe_->entered.set_value();
            probe_->release.wait();
            probe_->block = false;
        }
        ++value_;
        return {{true, dt}};
    }
    void Reset(const std::vector<std::size_t>&) override { value_ = 0; }
    void Close() override { probe_->closed = std::this_thread::get_id(); }
    void ApplyCommands(const std::vector<SimulationBuffer>&) override {}
    void CaptureSnapshot(const SimulationSubscription&, std::vector<SimulationBuffer>& buffers) override {
        buffers = {{"position", {1}, {double(value_)}}};
        if (probe_->malformed_snapshot) buffers.front().shape = {1, 2};
    }
private:
    std::shared_ptr<Probe> probe_;
    int value_{0};
};

Request Install(const std::shared_ptr<Probe>& probe) {
    Request request;
    request.operation = Operation::Install;
    request.epoch = 1;
    request.subscription.interval_seconds = 0;
    request.subscription.fields = {"position"};
    request.factory = [probe] { return SimulationExecutorInstallation{
            std::make_shared<DataExecutor>(probe), 1, .002, 1}; };
    return request;
}
SimulationDataRuntime::Completion Await(SimulationDataWorker& worker) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (std::chrono::steady_clock::now() < deadline) {
        if (auto result = worker.Poll()) return std::move(*result);
        std::this_thread::yield();
    }
    throw std::runtime_error("Worker completion timeout");
}
}

TEST(SimulationDataWorkerContract, LeasedFramesAreImmutableAndFullPoolOnlySkipsPresentation) {
    auto probe = std::make_shared<Probe>();
    SimulationDataWorker worker;
    ASSERT_TRUE(worker.Submit(Install(probe)));
    auto first = Await(worker).snapshot;
    ASSERT_TRUE(first);
    ASSERT_TRUE(worker.Submit({.epoch = 1}));
    auto second = Await(worker).snapshot;
    ASSERT_TRUE(worker.Submit({.epoch = 1}));
    auto third = Await(worker).snapshot;
    ASSERT_TRUE(worker.Submit({.epoch = 1}));
    auto full = Await(worker);
    EXPECT_TRUE(full.step.Completed());
    EXPECT_TRUE(full.snapshot_skipped);
    EXPECT_FALSE(full.snapshot);
    EXPECT_EQ(full.clocks[0].tick, 3);
    EXPECT_EQ(first->buffers[0].values[0], 0);
    EXPECT_EQ(second->buffers[0].values[0], 1);
    EXPECT_EQ(third->buffers[0].values[0], 2);
    second.reset();
    ASSERT_TRUE(worker.Submit({.epoch = 1}));
    const auto reused = Await(worker);
    ASSERT_TRUE(reused.snapshot);
    EXPECT_EQ(reused.snapshot->buffers[0].values[0], 4);
    worker.Shutdown();
    EXPECT_EQ(first->buffers[0].values[0], 0);
    EXPECT_EQ(probe->built, probe->advanced);
    EXPECT_EQ(probe->built, probe->closed);
    EXPECT_EQ(probe->built, probe->destroyed);
    EXPECT_NE(probe->built, std::this_thread::get_id());
}

TEST(SimulationDataWorkerContract, ResetDuringStepPublishesOnlyNewEpoch) {
    auto probe = std::make_shared<Probe>();
    std::promise<void> release;
    probe->release = release.get_future().share();
    probe->block = true;
    auto entered = probe->entered.get_future();
    SimulationDataWorker worker;
    ASSERT_TRUE(worker.Submit(Install(probe)));
    Await(worker);
    ASSERT_TRUE(worker.Submit({.epoch = 1}));
    const auto ready = entered.wait_for(std::chrono::seconds(3));
    // Always unblock before assertions that could unwind and join the worker.
    const bool accepted = worker.RequestControl({.operation = Operation::Reset, .epoch = 2});
    release.set_value();
    ASSERT_EQ(ready, std::future_status::ready);
    ASSERT_TRUE(accepted);
    auto reset = Await(worker);
    ASSERT_EQ(reset.operation, Operation::Reset);
    EXPECT_EQ(reset.epoch, 2);
    EXPECT_EQ(reset.clocks[0].tick, 0);
    EXPECT_EQ(reset.clocks[0].episode, 1);
    EXPECT_EQ(reset.snapshot->buffers[0].values[0], 0);
    EXPECT_TRUE(worker.CanSubmit());
}

TEST(SimulationDataWorkerContract, InvalidSnapshotDoesNotEraseCommittedPhysics) {
    auto probe = std::make_shared<Probe>();
    SimulationDataWorker worker;
    ASSERT_TRUE(worker.Submit(Install(probe)));
    const auto installed = Await(worker);
    EXPECT_EQ(installed.info.environment_count, 1);
    EXPECT_DOUBLE_EQ(installed.info.fixed_time_step, .002);
    probe->malformed_snapshot = true;
    ASSERT_TRUE(worker.Submit({.epoch = 1}));
    const auto result = Await(worker);
    EXPECT_TRUE(result.step.Completed());
    EXPECT_EQ(result.clocks[0].tick, 1);
    EXPECT_FALSE(result.clocks[0].faulted);
    EXPECT_FALSE(result.snapshot);
    EXPECT_NE(result.presentation_error.find("storage"), std::string::npos);
    worker.Shutdown();
}

TEST(SimulationDataWorkerContract, RetirementDiscardsBlockedStepWithoutJoiningCaller) {
    auto probe = std::make_shared<Probe>();
    std::promise<void> release;
    probe->release = release.get_future().share();
    probe->block = true;
    auto entered = probe->entered.get_future();
    SimulationDataWorker worker;
    ASSERT_TRUE(worker.Submit(Install(probe)));
    Await(worker);
    ASSERT_TRUE(worker.Submit({.epoch = 1}));
    const auto ready = entered.wait_for(std::chrono::seconds(3));
    worker.Retire();
    EXPECT_FALSE(worker.Poll());
    EXPECT_FALSE(worker.CanSubmit());
    release.set_value();
    ASSERT_EQ(ready, std::future_status::ready);
    worker.Shutdown();
    EXPECT_FALSE(worker.Poll());
    EXPECT_EQ(probe->built, probe->destroyed);
}

TEST(SimulationDataWorkerContract, InvalidEnvironmentsBlockSnapshotAcrossStepResetSubscribeAndContacts) {
    struct MultiProbe {
        enum class Mode { Healthy, S1Shard1, S2Shards12, S3AllInvalid };
        Mode mode{Mode::Healthy};
        bool fail_next_reset{false};
        int snapshot_calls{0};
        int contact_calls{0};
    };

    class MultiExecutor : public SimulationDataExecutor {
    public:
        explicit MultiExecutor(std::shared_ptr<MultiProbe> probe) : probe_(std::move(probe)) {}
        std::vector<SimulationMicrostepResult> Advance(double dt) override {
            std::vector<SimulationMicrostepResult> out(3);
            if (probe_->mode == MultiProbe::Mode::Healthy) {
                for (std::size_t i = 0; i < 3; ++i) {
                    values_[i] += 1.0;
                    out[i] = {.completed = true, .advanced_time = dt, .state_valid = true, .requires_reset = false};
                }
            } else if (probe_->mode == MultiProbe::Mode::S1Shard1) {
                out[0] = {.completed = false, .advanced_time = 0.0, .state_valid = true,
                          .error = "shard 1 rolled back", .failure_stage = "StepIpc", .requires_reset = false};
                out[1] = {.completed = false, .advanced_time = 0.0, .state_valid = true,
                          .error = "shard 1 rolled back", .failure_stage = "StepIpc", .failing_shard = 1, .requires_reset = true};
                out[2] = {.completed = false, .advanced_time = 0.0, .state_valid = true,
                          .error = "shard 1 rolled back", .failure_stage = "StepIpc", .requires_reset = false};
            } else if (probe_->mode == MultiProbe::Mode::S2Shards12) {
                values_[0] += 1.0;
                out[0] = {.completed = true, .advanced_time = dt, .state_valid = true, .requires_reset = false};
                out[1] = {.completed = false, .advanced_time = 0.0, .state_valid = false,
                          .error = "shard 1 failed", .failure_stage = "StepIpc", .failing_shard = 1, .requires_reset = true};
                out[2] = {.completed = false, .advanced_time = 0.0, .state_valid = false,
                          .error = "shard 2 failed", .failure_stage = "StepIpc", .failing_shard = 2, .requires_reset = true};
            } else {
                for (std::size_t i = 0; i < 3; ++i) {
                    out[i] = {.completed = false, .advanced_time = 0.0, .state_valid = false,
                              .error = "batch global failure", .failure_stage = "StepIpc", .requires_reset = true};
                }
            }
            return out;
        }
        void Reset(const std::vector<std::size_t>& envs) override {
            if (probe_->fail_next_reset) {
                probe_->fail_next_reset = false;
                throw std::runtime_error("mid-reset failure");
            }
            for (auto env : envs) values_[env] = 0.0;
        }
        void Close() override {}
        void ApplyCommands(const std::vector<SimulationBuffer>&) override {}
        void CaptureSnapshot(const SimulationSubscription& sub, std::vector<SimulationBuffer>& buffers) override {
            ++probe_->snapshot_calls;
            std::vector<double> data;
            data.reserve(sub.environments.size());
            for (auto env : sub.environments) data.push_back(values_[env]);
            buffers = {{"position", {sub.environments.size()}, std::move(data)}};
        }
        void CaptureContacts(const SimulationSubscription& sub, std::vector<SimulationContact>& contacts) override {
            ++probe_->contact_calls;
            for (auto env : sub.environments) {
                SimulationContact c;
                c.environment = env;
                c.body = {"robot", "foot", "sole"};
                c.other_body = {"", "ground", "floor"};
                c.normal = {0, 0, 1};
                c.force = {0, 0, 10.0 + double(env)};
                c.normal_impulse = 0.02;
                contacts.push_back(c);
            }
        }
    private:
        std::shared_ptr<MultiProbe> probe_;
        std::array<double, 3> values_{0.0, 0.0, 0.0};
    };

    auto probe = std::make_shared<MultiProbe>();
    SimulationDataWorker worker;
    Request install;
    install.operation = Operation::Install;
    install.epoch = 1;
    install.subscription = {{"position"}, {0, 1, 2}, 0.0};
    install.factory = [probe] {
        return SimulationExecutorInstallation{std::make_shared<MultiExecutor>(probe), 3, .002, 1};
    };
    ASSERT_TRUE(worker.Submit(std::move(install)));
    {
        auto res = Await(worker);
        ASSERT_TRUE(res.snapshot);
        EXPECT_EQ(res.snapshot->contacts.size(), 3u);
    }

    // 1. S3 full-batch invalidation: Step, Subscribe, and partial Reset must not publish invalid envs.
    probe->mode = MultiProbe::Mode::S3AllInvalid;
    const int snaps_before_s3 = probe->snapshot_calls;
    const int contacts_before_s3 = probe->contact_calls;
    ASSERT_TRUE(worker.Submit({.operation = Operation::Step, .epoch = 1}));
    {
        auto failed = Await(worker);
        EXPECT_FALSE(failed.step.Completed());
        EXPECT_FALSE(failed.snapshot);
        EXPECT_TRUE(failed.snapshot_skipped);
        EXPECT_NE(failed.presentation_error.find("[0, 1, 2]"), std::string::npos);
        EXPECT_EQ(probe->snapshot_calls, snaps_before_s3);
        EXPECT_EQ(probe->contact_calls, contacts_before_s3);
    }
    // Re-subscribing to invalid [0, 1, 2] must NOT publish snapshot or contacts.
    ASSERT_TRUE(worker.Submit({.operation = Operation::Subscribe, .epoch = 1,
                               .subscription = {{"position"}, {0, 1, 2}, 0.0}}));
    {
        auto sub = Await(worker);
        EXPECT_TRUE(sub.error.empty());
        EXPECT_FALSE(sub.snapshot);
        EXPECT_TRUE(sub.snapshot_skipped);
        EXPECT_NE(sub.presentation_error.find("[0, 1, 2]"), std::string::npos);
        EXPECT_EQ(probe->snapshot_calls, snaps_before_s3);
        EXPECT_EQ(probe->contact_calls, contacts_before_s3);
    }
    // Partial Reset([1]) while subscribed to [0, 1, 2] must stay blocked (0 and 2 still invalid).
    ASSERT_TRUE(worker.RequestControl({.operation = Operation::Reset, .epoch = 2, .reset_environments = {1}}));
    {
        auto partial = Await(worker);
        EXPECT_TRUE(partial.error.empty());
        EXPECT_TRUE(partial.clocks[0].faulted);
        EXPECT_FALSE(partial.clocks[1].faulted);
        EXPECT_TRUE(partial.clocks[2].faulted);
        EXPECT_FALSE(partial.snapshot);
        EXPECT_TRUE(partial.snapshot_skipped);
        EXPECT_NE(partial.presentation_error.find("[0, 2]"), std::string::npos);
        EXPECT_EQ(probe->snapshot_calls, snaps_before_s3);
        EXPECT_EQ(probe->contact_calls, contacts_before_s3);
    }
    // Subscribing ONLY to proven-valid reset env [1] must succeed.
    ASSERT_TRUE(worker.Submit({.operation = Operation::Subscribe, .epoch = 2,
                               .subscription = {{"position"}, {1}, 0.0}}));
    {
        auto sub1 = Await(worker);
        EXPECT_TRUE(sub1.error.empty());
        EXPECT_TRUE(sub1.presentation_error.empty());
        EXPECT_FALSE(sub1.snapshot_skipped);
        ASSERT_TRUE(sub1.snapshot);
        EXPECT_EQ(sub1.snapshot->environments, (std::vector<std::size_t>{1}));
        EXPECT_EQ(sub1.snapshot->contacts.size(), 1u);
        EXPECT_EQ(sub1.snapshot->contacts[0].environment, 1u);
    }
    // Subscribing to mix [0, 1] must still be blocked because env 0 is invalid.
    const int snaps_before_mix = probe->snapshot_calls;
    ASSERT_TRUE(worker.Submit({.operation = Operation::Subscribe, .epoch = 2,
                               .subscription = {{"position"}, {0, 1}, 0.0}}));
    {
        auto sub_mix = Await(worker);
        EXPECT_FALSE(sub_mix.snapshot);
        EXPECT_TRUE(sub_mix.snapshot_skipped);
        EXPECT_NE(sub_mix.presentation_error.find("[0]"), std::string::npos);
        EXPECT_EQ(probe->snapshot_calls, snaps_before_mix);
    }
    // Resetting remaining [0, 2] restores full validity and publishes cleanly.
    ASSERT_TRUE(worker.RequestControl({.operation = Operation::Reset, .epoch = 3, .reset_environments = {0, 2}}));
    {
        auto recovered = Await(worker);
        EXPECT_TRUE(recovered.error.empty());
        EXPECT_TRUE(recovered.presentation_error.empty());
        EXPECT_FALSE(recovered.snapshot_skipped);
        ASSERT_TRUE(recovered.snapshot);
        EXPECT_EQ(recovered.snapshot->environments, (std::vector<std::size_t>{0, 1}));
    }
    ASSERT_TRUE(worker.Submit({.operation = Operation::Subscribe, .epoch = 3,
                               .subscription = {{"position"}, {0, 1, 2}, 0.0}}));
    {
        auto sub_all = Await(worker);
        EXPECT_TRUE(sub_all.presentation_error.empty());
        ASSERT_TRUE(sub_all.snapshot);
        EXPECT_EQ(sub_all.snapshot->environments, (std::vector<std::size_t>{0, 1, 2}));
    }

    // 2. S2 partial failure (env 0 valid, envs 1 & 2 invalid): healthy env 0 remains subscribable.
    probe->mode = MultiProbe::Mode::S2Shards12;
    ASSERT_TRUE(worker.Submit({.operation = Operation::Step, .epoch = 3}));
    {
        auto s2 = Await(worker);
        EXPECT_FALSE(s2.clocks[0].faulted);
        EXPECT_TRUE(s2.clocks[1].faulted);
        EXPECT_TRUE(s2.clocks[2].faulted);
        EXPECT_FALSE(s2.snapshot);
        EXPECT_TRUE(s2.snapshot_skipped);
        EXPECT_NE(s2.presentation_error.find("[1, 2]"), std::string::npos);
    }
    // Stepping while faulted must reject without invalidating healthy env 0.
    ASSERT_TRUE(worker.Submit({.operation = Operation::Step, .epoch = 3}));
    {
        auto rejected = Await(worker);
        EXPECT_NE(rejected.error.find("Reset faulted"), std::string::npos);
        EXPECT_FALSE(rejected.clocks[0].faulted);
    }
    ASSERT_TRUE(worker.Submit({.operation = Operation::Subscribe, .epoch = 3,
                               .subscription = {{"position"}, {0}, 0.0}}));
    {
        auto sub0 = Await(worker);
        EXPECT_TRUE(sub0.presentation_error.empty());
        ASSERT_TRUE(sub0.snapshot);
        EXPECT_EQ(sub0.snapshot->environments, (std::vector<std::size_t>{0}));
        EXPECT_EQ(sub0.snapshot->buffers[0].values[0], 1.0);
    }
    // Full reset clears S2.
    ASSERT_TRUE(worker.RequestControl({.operation = Operation::Reset, .epoch = 4}));
    ASSERT_TRUE(Await(worker).snapshot);

    // 3. S1 rolled-back failure (state_valid=true, requires_reset=true on shard 1)
    //    must allow snapshot publication until S5 mid-reset corrupts shard 1.
    ASSERT_TRUE(worker.Submit({.operation = Operation::Subscribe, .epoch = 4,
                               .subscription = {{"position"}, {0, 1, 2}, 0.0}}));
    ASSERT_TRUE(Await(worker).snapshot);
    probe->mode = MultiProbe::Mode::S1Shard1;
    ASSERT_TRUE(worker.Submit({.operation = Operation::Step, .epoch = 4}));
    {
        auto s1 = Await(worker);
        EXPECT_FALSE(s1.clocks[0].faulted);
        EXPECT_TRUE(s1.clocks[1].faulted);
        EXPECT_FALSE(s1.clocks[2].faulted);
        EXPECT_TRUE(s1.presentation_error.empty());
        EXPECT_FALSE(s1.snapshot_skipped);
        ASSERT_TRUE(s1.snapshot);
    }
    ASSERT_TRUE(worker.Submit({.operation = Operation::Subscribe, .epoch = 4,
                               .subscription = {{"position"}, {0, 1, 2}, 0.0}}));
    {
        auto sub_s1 = Await(worker);
        EXPECT_TRUE(sub_s1.presentation_error.empty());
        ASSERT_TRUE(sub_s1.snapshot);
    }
    // S5 mid-reset failure on [1] invalidates env 1 while leaving [0, 2] valid.
    probe->fail_next_reset = true;
    ASSERT_TRUE(worker.RequestControl({.operation = Operation::Reset, .epoch = 5, .reset_environments = {1}}));
    {
        auto s5 = Await(worker);
        EXPECT_NE(s5.error.find("mid-reset failure"), std::string::npos);
        EXPECT_FALSE(s5.snapshot);
    }
    ASSERT_TRUE(worker.Submit({.operation = Operation::Subscribe, .epoch = 5,
                               .subscription = {{"position"}, {0, 1}, 0.0}}));
    {
        auto blocked = Await(worker);
        EXPECT_FALSE(blocked.snapshot);
        EXPECT_TRUE(blocked.snapshot_skipped);
        EXPECT_NE(blocked.presentation_error.find("[1]"), std::string::npos);
    }
    ASSERT_TRUE(worker.Submit({.operation = Operation::Subscribe, .epoch = 5,
                               .subscription = {{"position"}, {0, 2}, 0.0}}));
    {
        auto healthy_pair = Await(worker);
        EXPECT_TRUE(healthy_pair.presentation_error.empty());
        ASSERT_TRUE(healthy_pair.snapshot);
        EXPECT_EQ(healthy_pair.snapshot->environments, (std::vector<std::size_t>{0, 2}));
    }
    worker.Shutdown();
}
} // namespace gobot

namespace gobot {
TEST(SimulationContactContract, PairOrderPreservesRobotForceAndSelfContactHasBothReceivers) {
    std::vector<SimulationContactBody> geometry{{"", "ground", "floor"},
            {"robot", "left_foot", "left"}, {"robot", "right_foot", "right"}};
    SimulationContactPair pair;
    pair.geometry_a = 0; pair.geometry_b = 1;
    pair.position = {2, 3, 0}; pair.normal = {0, 0, 1}; pair.force_on_b = {2, -3, 120};
    auto first = MakeSimulationContacts(geometry, {pair}, .005);
    ASSERT_EQ(first.size(), 1);
    EXPECT_EQ(first[0].body.link_name, "left_foot");
    EXPECT_EQ(first[0].force, pair.force_on_b);
    EXPECT_NEAR(first[0].normal_impulse, .6, 1e-12);
    pair.geometry_a = 1; pair.geometry_b = 0;
    pair.normal = {0, 0, -1}; pair.force_on_b = {-2, 3, -120};
    auto swapped = MakeSimulationContacts(geometry, {pair}, .005);
    EXPECT_EQ(swapped[0].force, first[0].force);
    EXPECT_EQ(swapped[0].normal, first[0].normal);
    pair.geometry_b = 2;
    auto self = MakeSimulationContacts(geometry, {pair}, .005);
    ASSERT_EQ(self.size(), 2);
    for (int i = 0; i < 3; ++i) EXPECT_DOUBLE_EQ(self[0].force[i], -self[1].force[i]);
    pair.geometry_b = 9;
    EXPECT_THROW(MakeSimulationContacts(geometry, {pair}, .005), std::invalid_argument);
    pair.geometry_b = 2; pair.force_on_b[0] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(MakeSimulationContacts(geometry, {pair}, .005), std::invalid_argument);
}
} // namespace gobot
