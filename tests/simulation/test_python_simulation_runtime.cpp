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
        EXPECT_TRUE(poll_until([&] { return !server.IsAsyncOperationPending(); }));
        EXPECT_EQ(server.GetFrameCount(), 0);
        EXPECT_TRUE(server.IsSessionReady());
        EXPECT_TRUE(server.RequestStep());
        EXPECT_EQ(server.GetFrameCount(), 0);
        EXPECT_TRUE(poll_until([&] { return server.GetFrameCount() == 1; })) << server.GetLastError();
        EXPECT_NEAR(server.GetSimulationTime(), .002, 1e-8);
        auto retained_contact_frame = server.CaptureStateFrame();
        ASSERT_TRUE(retained_contact_frame);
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
        ASSERT_TRUE(server.CaptureStateFrame());
        EXPECT_TRUE(server.CaptureStateFrame()->state.contacts.empty());
        EXPECT_EQ(retained_contact_frame->state.contacts.size(), 1);
        const auto inject = Runner::ExecuteString("factory.fail_snapshot = True", &context);
        EXPECT_TRUE(inject.ok) << inject.error;
        EXPECT_TRUE(server.RequestStep());
        EXPECT_TRUE(poll_until([&] { return server.GetFrameCount() == 1; }));
        EXPECT_NEAR(server.GetSimulationTime(), .002, 1e-8);
        EXPECT_TRUE(server.IsPaused());
        EXPECT_EQ(server.GetLastStepCount(), 1);
        EXPECT_NE(server.GetLastError().find("injected snapshot failure"), std::string::npos);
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
        const auto& diag = server.GetExternalSessionDiagnostics();
        EXPECT_EQ(diag.provider_name, "SyncWarp");
        EXPECT_EQ(diag.device, "cuda:0");
        EXPECT_EQ(diag.environment_count, 1u);
        EXPECT_EQ(diag.controlled_joint_count, 29u);
        EXPECT_EQ(diag.capacities, "{\"nconmax\":64}");
        EXPECT_EQ(diag.graph_status, "Captured");
        EXPECT_EQ(diag.status, "Running");

        ASSERT_TRUE(server.CaptureStateFrame());
        EXPECT_TRUE(server.CaptureStateFrame()->state.contacts.empty());

        ASSERT_TRUE(server.StepOnce()) << server.GetLastError();
        EXPECT_EQ(server.GetFrameCount(), 1u);
        EXPECT_NEAR(server.GetSimulationTime(), 0.02, 1e-8);
        auto retained = server.CaptureStateFrame();
        ASSERT_TRUE(retained);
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
        ASSERT_TRUE(server.CaptureStateFrame());
        EXPECT_TRUE(server.CaptureStateFrame()->state.contacts.empty());
        EXPECT_EQ(retained->state.contacts.size(), 1u);

        const auto inject = Runner::ExecuteString("wrapper.inner.bad_contact = True", &context);
        EXPECT_TRUE(inject.ok) << inject.error;
        EXPECT_FALSE(server.StepOnce());
        EXPECT_FALSE(server.CaptureStateFrame());
        EXPECT_NE(server.GetLastError().find("geometry index"), std::string::npos);

        const auto close = Runner::ExecuteString("play.close()", &context);
        EXPECT_TRUE(close.ok) << close.error;
        EXPECT_FALSE(server.HasActiveSession());
        EXPECT_FALSE(server.CaptureStateFrame());
    }
    context.ClearWorld();
    python::UnregisterExternalAppContext(&context);
}
