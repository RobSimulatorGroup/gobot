#include <gtest/gtest.h>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <thread>
#include "gobot/python/python_script_runner.hpp"
#include "gobot/python/python_app_context.hpp"
#include "gobot/core/config/project_setting.hpp"
#include "gobot/main/engine_context.hpp"
#include "gobot/scene/node_3d.hpp"
#include "gobot/scene/scene_initializer.hpp"
#include "gobot/simulation/simulation_server.hpp"

namespace {
class PythonRuntimeShutdownEnvironment final : public ::testing::Environment {
public:
    void TearDown() override { gobot::python::PythonScriptRunner::Shutdown(); }
};
const ::testing::Environment* const kPythonRuntimeShutdownEnvironment =
        ::testing::AddGlobalTestEnvironment(new PythonRuntimeShutdownEnvironment());
} // namespace

TEST(PythonSimulationRuntime, WorkerRunsBetweenEditorCallsAndClosesBeforeInterpreterFinalization) {
    using Runner = gobot::python::PythonScriptRunner;
    setenv("GOBOT_PYTHON_EXECUTABLE", GOBOT_TEST_PYTHON_EXECUTABLE, 1);
    setenv("PYTHONPATH", GOBOT_TEST_PYTHON_PATH, 1);
    char directory_template[] = "/tmp/gobot-runtime-gil-XXXXXX";
    const char* directory = mkdtemp(directory_template);
    ASSERT_NE(directory, nullptr);
    const std::filesystem::path path(directory);
    const std::string source = std::string("runtime_test_directory = '") + directory + "'\n" + R"PY(
import sys, types
from gobot.sim import AsyncSimulationSession, SimulationRuntimeSpec
factory = types.ModuleType('gobot_runtime_gil_test')
sys.modules[factory.__name__] = factory
exec('''
import pathlib, time
class Provider:
    num_envs = 1
    fixed_time_step = .002
    def __init__(self, directory):
        self.path = pathlib.Path(directory)
        while not (self.path / 'go').exists():
            time.sleep(.001)
        (self.path / 'built').touch()
    def close(self):
        time.sleep(.02)
        (self.path / 'closed').touch()
def create(directory):
    return Provider(directory)
''', factory.__dict__)
runtime_session = AsyncSimulationSession(SimulationRuntimeSpec(
    'gobot_runtime_gil_test:create', {'directory': runtime_test_directory}))
)PY";
    const auto result = Runner::ExecuteString(source);
    std::ofstream(path / "go") << "go";
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (!std::filesystem::exists(path / "built") && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    const bool ran_between_calls = std::filesystem::exists(path / "built");
    Runner::Shutdown();
    EXPECT_TRUE(result.ok) << result.error;
    EXPECT_TRUE(ran_between_calls);
    EXPECT_TRUE(std::filesystem::exists(path / "closed"));
    std::filesystem::remove_all(path);
}

TEST(PythonSimulationRuntime, PlayBridgeCommitsCompletedClocksAndResetsThroughWorker) {
    using namespace gobot;
    using Runner = python::PythonScriptRunner;
    setenv("GOBOT_PYTHON_EXECUTABLE", GOBOT_TEST_PYTHON_EXECUTABLE, 1);
    setenv("PYTHONPATH", GOBOT_TEST_PYTHON_PATH, 1);
    ProjectSettings project(false);
    SimulationServer server;
    EngineContext context(&project, &server);
    python::RegisterExternalAppContext(&context);
    context.SetSceneRoot(Object::New<Node3D>(), true);
    const auto install = Runner::ExecuteString(R"PY(
import sys, types, threading
import gobot
factory = types.ModuleType('gobot_runtime_play_bridge')
sys.modules[factory.__name__] = factory
exec('''
import threading, time
events = []
fail_snapshot = False
class Provider:
    num_envs = 1
    fixed_time_step = .002
    def __init__(self):
        self.tick = 0
        events.append(('build', threading.get_ident()))
    def step(self, actions=None, *, nsteps=1):
        time.sleep(.01)
        self.tick += 1
        events.append(('step', threading.get_ident()))
    def reset(self, mask):
        self.tick = 0
        events.append(('reset', threading.get_ident()))
    def close(self):
        events.append(('close', threading.get_ident()))
    def contact_snapshot(self, environments):
        import numpy as np
        return {'geometries': [('', 'ground', 'floor'), ('robot', 'foot', 'sole')],
                'pairs': np.asarray([[0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 0, 100, 0, 0, 0, 0]]
                                    if self.tick else []).reshape(-1, 16), 'sample_dt': .002}
    def snapshot_arrays(self, fields, environments):
        if fail_snapshot:
            raise RuntimeError('injected snapshot failure')
        return {'positions': [[0., 0., 0.]]}
def create():
    return Provider()
''', factory.__dict__)
runtime = gobot.sim.AsyncSimulationSession(gobot.sim.SimulationRuntimeSpec(
    'gobot_runtime_play_bridge:create', {}), fields=('positions',), max_hz=1e9)
display_root = gobot.create_node('Node3D', 'display')
gobot.app.context().root.add_child(display_root)
display_root.position = (2, 3, 0)
play = gobot.sim.ProviderPlaySession(gobot.app.context(), runtime, fixed_dt=.002,
                                   contact_roots={0: display_root}).start()
)PY", &context);
    EXPECT_TRUE(install.ok) << install.error;
    EXPECT_TRUE(server.IsSessionAsynchronous());
    EXPECT_FALSE(server.IsSessionReady());
    const auto poll_until = [&](auto condition) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        while (!condition() && std::chrono::steady_clock::now() < deadline) {
            server.AdvanceRealtime(0);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return condition();
    };
    if (install.ok) {
        std::vector<std::shared_ptr<const SimulationStateFrame>> completed_frames;
        server.SetFixedStepCompletedCallback(
                [&](const std::shared_ptr<const SimulationStateFrame>& frame) {
                    completed_frames.push_back(frame);
                },
                false);
        EXPECT_TRUE(poll_until([&] { return !server.IsAsyncOperationPending(); }));
        EXPECT_EQ(server.GetFrameCount(), 0);
        EXPECT_TRUE(server.IsSessionReady());
        EXPECT_TRUE(completed_frames.empty());
        const std::uint64_t epoch_before_reset = server.GetSessionClockEpoch();
        EXPECT_TRUE(server.RequestStep());
        EXPECT_EQ(server.GetFrameCount(), 0);
        EXPECT_TRUE(poll_until([&] { return server.GetFrameCount() == 1; })) << server.GetLastError();
        EXPECT_NEAR(server.GetSimulationTime(), .002, 1e-8);
        ASSERT_EQ(completed_frames.size(), 1u);
        EXPECT_EQ(completed_frames[0]->epoch, epoch_before_reset);
        EXPECT_EQ(completed_frames[0]->tick, 1u);
        EXPECT_FALSE(completed_frames[0]->has_full_physics_state);
        EXPECT_TRUE(completed_frames[0]->has_contact_state);
        ASSERT_EQ(completed_frames[0]->state.contacts.size(), 1u);
        auto retained_contact_frame = server.CaptureStateFrame();
        ASSERT_TRUE(retained_contact_frame);
        EXPECT_EQ(retained_contact_frame->epoch, epoch_before_reset);
        ASSERT_EQ(retained_contact_frame->state.contacts.size(), 1);
        EXPECT_TRUE(retained_contact_frame->state.contacts[0].position.isApprox(Vector3(3, 3, 0)));
        EXPECT_TRUE(retained_contact_frame->state.contacts[0].force.isApprox(Vector3(0, 0, 100)));
        const auto state_read = Runner::ExecuteString(R"PY(
state = gobot.app.context().get_physics_state()
assert len(state['contacts']) == 1
view = gobot.app.context().get_physics_state_view()
assert view['tick'] == 1
)PY", &context);
        EXPECT_TRUE(state_read.ok) << state_read.error;
        EXPECT_TRUE(server.Reset()) << server.GetLastError();
        EXPECT_FALSE(server.CaptureStateFrame());
        EXPECT_FALSE(server.IsSessionReady());
        EXPECT_TRUE(poll_until([&] { return !server.IsAsyncOperationPending(); }));
        EXPECT_EQ(server.GetFrameCount(), 0);
        EXPECT_EQ(server.GetSimulationTime(), 0);
        const std::uint64_t epoch_after_reset = server.GetSessionClockEpoch();
        EXPECT_GT(epoch_after_reset, epoch_before_reset);
        ASSERT_TRUE(server.CaptureStateFrame());
        EXPECT_EQ(server.CaptureStateFrame()->epoch, epoch_after_reset);
        EXPECT_TRUE(server.CaptureStateFrame()->state.contacts.empty());
        EXPECT_EQ(retained_contact_frame->state.contacts.size(), 1);
        EXPECT_EQ(completed_frames.size(), 1u);

        // Post-reset step 1 delivers fresh contacts mapped to the new server clock epoch.
        EXPECT_TRUE(server.RequestStep());
        EXPECT_TRUE(poll_until([&] { return server.GetFrameCount() == 1; })) << server.GetLastError();
        ASSERT_EQ(completed_frames.size(), 2u);
        EXPECT_EQ(completed_frames[1]->epoch, epoch_after_reset);
        EXPECT_EQ(completed_frames[1]->tick, 1u);
        EXPECT_FALSE(completed_frames[1]->has_full_physics_state);
        EXPECT_TRUE(completed_frames[1]->has_contact_state);
        ASSERT_EQ(completed_frames[1]->state.contacts.size(), 1u);

        EXPECT_TRUE(server.Reset()) << server.GetLastError();
        EXPECT_TRUE(poll_until([&] { return !server.IsAsyncOperationPending(); }));
        const auto inject = Runner::ExecuteString("factory.fail_snapshot = True", &context);
        EXPECT_TRUE(inject.ok) << inject.error;
        EXPECT_TRUE(server.RequestStep());
        EXPECT_TRUE(poll_until([&] { return server.GetFrameCount() == 1; }));
        EXPECT_NEAR(server.GetSimulationTime(), .002, 1e-8);
        EXPECT_TRUE(server.IsPaused());
        EXPECT_EQ(server.GetLastStepCount(), 1);
        EXPECT_NE(server.GetLastError().find("injected snapshot failure"), std::string::npos);
        server.ClearFixedStepCompletedCallback();
        const auto close = Runner::ExecuteString(R"PY(
play.close()
runtime.shutdown()
assert {name for name, _ in factory.events} == {'build', 'step', 'reset', 'close'}
assert len({owner for _, owner in factory.events}) == 1
assert threading.get_ident() not in {owner for _, owner in factory.events}
)PY", &context);
        EXPECT_TRUE(close.ok) << close.error;
        EXPECT_FALSE(server.IsSessionReady());
        EXPECT_FALSE(server.IsSessionAsynchronous());
    }
    context.ClearWorld();
    python::UnregisterExternalAppContext(&context);
}

TEST(PythonSimulationRuntime, SynchronousPlayBridgePublishesContactsAndResetsCleanly) {
    using namespace gobot;
    using Runner = python::PythonScriptRunner;
    setenv("GOBOT_PYTHON_EXECUTABLE", GOBOT_TEST_PYTHON_EXECUTABLE, 1);
    setenv("PYTHONPATH", GOBOT_TEST_PYTHON_PATH, 1);
    ProjectSettings project(false);
    SimulationServer server;
    EngineContext context(&project, &server);
    python::RegisterExternalAppContext(&context);
    context.SetSceneRoot(Object::New<Node3D>(), true);
    const auto install = Runner::ExecuteString(R"PY(
from types import SimpleNamespace
import numpy as np
import gobot

class InnerProvider:
    def __init__(self):
        self.capabilities = SimpleNamespace(name='SyncWarp', device='cuda:0', graph_capture=True)
        self.num_envs = 1
        self.capacities = {'nconmax': 64}
        self.graph_captured = True
        self.controlled_joint_count = 29
        self.contacts_enabled = False
        self.tick = 0
        self.bad_contact = False

    def enable_contact_snapshots(self):
        self.contacts_enabled = True

    def contact_snapshot(self, environments):
        if not self.contacts_enabled:
            return None
        other = 99 if self.bad_contact else 1
        pairs = np.asarray(
            [[0, 0, other, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 100.0, 0.0, 0.0, 0.0, 0.0]]
            if self.tick else [],
            dtype=np.float64,
        ).reshape(-1, 16)
        return {
            'geometries': [('', 'ground', 'floor'), ('robot', 'foot', 'sole')],
            'pairs': pairs,
            'sample_dt': 0.005,
        }

class MinimalSyncWrapper:
    def __init__(self):
        self.inner = InnerProvider()
        self.env = SimpleNamespace(provider=self.inner)

    def step(self, *, nsteps=1):
        self.inner.tick += int(nsteps)

    def reset(self):
        self.inner.tick = 0

wrapper = MinimalSyncWrapper()
display_root = gobot.create_node('Node3D', 'display')
gobot.app.context().root.add_child(display_root)
display_root.position = (2.0, 3.0, 0.0)
play = gobot.sim.ProviderPlaySession(
    gobot.app.context(),
    wrapper,
    fixed_dt=0.02,
    reset=wrapper.reset,
    sync_scene=lambda: None,
    close_provider=False,
    contact_roots={0: display_root},
).start()
play.set_status('Running')
play.sync_scene()
assert wrapper.inner.contacts_enabled is True
)PY", &context);
    EXPECT_TRUE(install.ok) << install.error;
    EXPECT_FALSE(server.IsSessionAsynchronous());
    EXPECT_TRUE(server.IsSessionReady());
    if (install.ok) {
        std::vector<std::shared_ptr<const SimulationStateFrame>> completed_frames;
        server.SetFixedStepCompletedCallback(
                [&](const std::shared_ptr<const SimulationStateFrame>& frame) {
                    completed_frames.push_back(frame);
                },
                false);
        const auto& diag = server.GetExternalSessionDiagnostics();
        EXPECT_EQ(diag.provider_name, "SyncWarp");
        EXPECT_EQ(diag.device, "cuda:0");
        EXPECT_EQ(diag.environment_count, 1u);
        EXPECT_EQ(diag.controlled_joint_count, 29u);
        EXPECT_EQ(diag.capacities, "{\"nconmax\":64}");
        EXPECT_EQ(diag.graph_status, "Captured");
        EXPECT_EQ(diag.status, "Running");

        const std::uint64_t epoch_before_reset = server.GetSessionClockEpoch();
        ASSERT_TRUE(server.CaptureStateFrame());
        EXPECT_EQ(server.CaptureStateFrame()->epoch, epoch_before_reset);
        EXPECT_TRUE(server.CaptureStateFrame()->state.contacts.empty());

        ASSERT_TRUE(server.StepOnce()) << server.GetLastError();
        EXPECT_EQ(server.GetFrameCount(), 1u);
        EXPECT_NEAR(server.GetSimulationTime(), 0.02, 1e-8);
        ASSERT_EQ(completed_frames.size(), 1u);
        EXPECT_EQ(completed_frames[0]->epoch, epoch_before_reset);
        EXPECT_EQ(completed_frames[0]->tick, 1u);
        EXPECT_FALSE(completed_frames[0]->has_full_physics_state);
        EXPECT_TRUE(completed_frames[0]->has_contact_state);
        ASSERT_EQ(completed_frames[0]->state.contacts.size(), 1u);
        auto retained = server.CaptureStateFrame();
        ASSERT_TRUE(retained);
        EXPECT_EQ(retained->epoch, epoch_before_reset);
        EXPECT_EQ(retained->tick, 1u);
        EXPECT_NEAR(retained->simulation_time, 0.02, 1e-8);
        ASSERT_EQ(retained->state.contacts.size(), 1u);
        EXPECT_TRUE(retained->state.contacts[0].position.isApprox(Vector3(3.0, 3.0, 0.0)));
        EXPECT_TRUE(retained->state.contacts[0].force.isApprox(Vector3(0.0, 0.0, 100.0)));

        const auto state_read = Runner::ExecuteString(R"PY(
state = gobot.app.context().get_physics_state()
assert len(state['contacts']) == 1
view = gobot.app.context().get_physics_state_view()
assert view['tick'] == 1
)PY", &context);
        EXPECT_TRUE(state_read.ok) << state_read.error;

        ASSERT_TRUE(server.Reset()) << server.GetLastError();
        EXPECT_EQ(server.GetFrameCount(), 0u);
        const std::uint64_t epoch_after_reset = server.GetSessionClockEpoch();
        EXPECT_GT(epoch_after_reset, epoch_before_reset);
        ASSERT_TRUE(server.CaptureStateFrame());
        EXPECT_EQ(server.CaptureStateFrame()->epoch, epoch_after_reset);
        EXPECT_TRUE(server.CaptureStateFrame()->state.contacts.empty());
        EXPECT_EQ(retained->state.contacts.size(), 1u);

        // Post-reset step 1 delivers fresh contacts stamped with the post-reset server clock epoch.
        ASSERT_TRUE(server.StepOnce()) << server.GetLastError();
        ASSERT_EQ(completed_frames.size(), 2u);
        EXPECT_EQ(completed_frames[1]->epoch, epoch_after_reset);
        EXPECT_EQ(completed_frames[1]->tick, 1u);
        EXPECT_FALSE(completed_frames[1]->has_full_physics_state);
        EXPECT_TRUE(completed_frames[1]->has_contact_state);
        ASSERT_EQ(completed_frames[1]->state.contacts.size(), 1u);

        ASSERT_TRUE(server.Reset()) << server.GetLastError();
        const auto inject = Runner::ExecuteString("wrapper.inner.bad_contact = True", &context);
        EXPECT_TRUE(inject.ok) << inject.error;
        EXPECT_FALSE(server.StepOnce());
        EXPECT_FALSE(server.CaptureStateFrame());
        EXPECT_NE(server.GetLastError().find("geometry index"), std::string::npos);
        server.ClearFixedStepCompletedCallback();

        const auto close = Runner::ExecuteString("play.close()", &context);
        EXPECT_TRUE(close.ok) << close.error;
        EXPECT_FALSE(server.HasActiveSession());
        EXPECT_FALSE(server.CaptureStateFrame());
    }
    context.ClearWorld();
    python::UnregisterExternalAppContext(&context);
}

TEST(PythonSimulationRuntime, OwnedAppContextWorkersAndHostTeardownAreUafSafe) {
    using namespace gobot;
    using Runner = python::PythonScriptRunner;
    setenv("GOBOT_PYTHON_EXECUTABLE", GOBOT_TEST_PYTHON_EXECUTABLE, 1);
    setenv("PYTHONPATH", GOBOT_TEST_PYTHON_PATH, 1);

    // Repeat full host singleton creation -> concurrent worker create_context() +
    // host app.context() access -> worker shutdown -> host singleton destruction
    // across multiple cycles to catch any borrowed GobotRuntime use-after-free or
    // unguarded AppContexts / SceneInitializer thread races.
    for (int cycle = 0; cycle < 2; ++cycle) {
        SCOPED_TRACE(cycle);
        SceneInitializer::Init();
        auto* host_project = Object::New<ProjectSettings>(true);
        auto* host_server = Object::New<SimulationServer>(PhysicsBackendType::Null, true);
        auto host_context = std::make_unique<EngineContext>(host_project, host_server);
        python::RegisterExternalAppContext(host_context.get());
        host_context->SetSceneRoot(Object::New<Node3D>(), true);

        const auto run = Runner::ExecuteString(R"PY(
import os, sys, tempfile, time, types
from pathlib import Path
import gobot
from gobot.sim import AsyncSimulationSession, SimulationRuntimeSpec

_MOD = '_gobot_runtime_lifecycle_uaf_factory'
if _MOD not in sys.modules:
    mod = types.ModuleType(_MOD)
    sys.modules[_MOD] = mod
    exec('''
import gobot

class ContextWorkerProvider:
    num_envs = 1
    fixed_time_step = 0.02

    def __init__(self, worker_id, project_dir):
        self.worker_id = int(worker_id)
        self.ctx = gobot.app.create_context()
        self.ctx.set_project_path(project_dir)
        loaded = self.ctx.load_scene('res://worker.jscn')
        assert loaded is not None and loaded.name == 'WorkerRoot'
        snapshot = self.ctx.compile_physics_scene_snapshot()
        assert snapshot is not None
        self.tick = 0

    def step(self, actions=None, *, nsteps=1):
        self.tick += int(nsteps)

    def reset(self, mask):
        self.tick = 0

    def close(self):
        if self.ctx is not None:
            self.ctx.clear_world()
            self.ctx.clear_scene()
            self.ctx = None

def create(worker_id, project_dir):
    return ContextWorkerProvider(worker_id, project_dir)
''', mod.__dict__)

# Exercise GobotRuntime lazily borrowing host singletons when no active thread-local context is set.
global_ctx = gobot.app.context()
assert global_ctx is not None

with tempfile.TemporaryDirectory(prefix='gobot_uaf_worker_') as tmp_dir:
    scene_file = Path(tmp_dir) / 'worker.jscn'
    gobot.save_scene(gobot.create_node('Node3D', 'WorkerRoot'), str(scene_file))

    # Spawn two concurrent worker sessions that construct/load/destroy independent OwnedAppContext instances.
    sessions = [
        AsyncSimulationSession(
            SimulationRuntimeSpec(f'{_MOD}:create', {'worker_id': idx, 'project_dir': tmp_dir}),
            fields=(),
            environments=(0,),
        )
        for idx in range(2)
    ]
    deadline = time.monotonic() + 10.0
    ready_count = 0
    while ready_count < len(sessions) and time.monotonic() < deadline:
        ready_count = 0
        for session in sessions:
            completion = session.poll()
            if completion is not None and completion.error:
                raise RuntimeError(completion.error)
            if session.ready:
                ready_count += 1
        if ready_count < len(sessions):
            time.sleep(0.005)
    assert ready_count == len(sessions), 'Timed out waiting for worker contexts'

    for session in sessions:
        assert session.submit()
    deadline = time.monotonic() + 10.0
    done = [False] * len(sessions)
    while not all(done) and time.monotonic() < deadline:
        for idx, session in enumerate(sessions):
            if done[idx]:
                continue
            completion = session.poll()
            if completion is not None:
                assert not completion.error, completion.error
                done[idx] = True
        if not all(done):
            time.sleep(0.005)
    assert all(done), 'Timed out waiting for worker steps'

    # Exercise concurrent main-thread OwnedAppContext creation alongside active workers.
    main_owned = gobot.app.create_context()
    main_owned.set_project_path(tmp_dir)
    assert main_owned.load_scene('res://worker.jscn').name == 'WorkerRoot'
    main_owned.clear_scene()
    del main_owned

    for session in sessions:
        session.shutdown()
    sessions.clear()
del global_ctx
)PY");
        EXPECT_TRUE(run.ok) << run.error;

        // Destroy the host context and its singletons BEFORE process exit.
        // Without the UnregisterExternalAppContext / CreateAppContext decoupling fix,
        // ~GobotRuntime() later dereferences freed host_project / host_server.
        host_context->ClearWorld();
        host_context->ClearScene();
        python::UnregisterExternalAppContext(host_context.get());
        host_context.reset();
        Object::Delete(host_server);
        Object::Delete(host_project);
        SceneInitializer::Destroy();
    }
}
