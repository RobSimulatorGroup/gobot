#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <gobot/core/config/project_setting.hpp>
#include <gobot/core/io/python_script.hpp>
#include <gobot/editor/scene_play_session.hpp>
#include <gobot/main/engine_context.hpp>
#include <gobot/python/python_app_context.hpp>
#include <gobot/python/python_script_runner.hpp>
#include <gobot/scene/joint_3d.hpp>
#include <gobot/scene/link_3d.hpp>
#include <gobot/scene/node.hpp>
#include <gobot/scene/node_3d.hpp>
#include <gobot/scene/resources/packed_scene.hpp>
#include <gobot/scene/robot_3d.hpp>
#include <gobot/scene/scene_initializer.hpp>
#include <gobot/scene/scene_tree.hpp>
#include <gobot/simulation/simulation_server.hpp>

namespace {

class PlayE2EPythonShutdownEnvironment final : public ::testing::Environment {
public:
    void TearDown() override {
        // Join background simulation workers cleanly without calling Py_FinalizeEx(),
        // which is unsafe once PyTorch/Warp CUDA extensions are loaded in-process.
        gobot::python::PythonScriptRunner::ShutdownSimulationWorkers();
    }
};

const ::testing::Environment* const kPlayE2EPythonShutdownEnvironment =
        ::testing::AddGlobalTestEnvironment(new PlayE2EPythonShutdownEnvironment());

struct NodeAuthoringSnapshot {
    gobot::ObjectID id{};
    std::string path;
    std::string name;
    std::string type_name;
    const gobot::PackedScene* scene_instance{nullptr};
    std::size_t override_count{0};
    std::size_t unresolved_attachment_count{0};
    bool is_node3d{false};
    gobot::Affine3 transform{gobot::Affine3::Identity()};
    bool is_robot3d{false};
    gobot::RobotMode robot_mode{gobot::RobotMode::Assembly};
    bool is_joint3d{false};
    gobot::RealType joint_position{0.0};
    gobot::RealType initial_position{0.0};
    gobot::RealType drive_stiffness{0.0};
    gobot::RealType drive_damping{0.0};
};

struct EditedSceneSnapshot {
    bool dirty{false};
    std::string scene_path;
    std::string project_path;
    std::size_t parent_child_count{0};
    std::vector<NodeAuthoringSnapshot> nodes;

    static void CollectNode(const gobot::Node* node,
                            const std::string& parent_path,
                            std::vector<NodeAuthoringSnapshot>* out) {
        if (node == nullptr) {
            return;
        }
        NodeAuthoringSnapshot snap;
        snap.id = node->GetInstanceId();
        snap.name = node->GetName();
        snap.path = parent_path.empty() ? snap.name : (parent_path + "/" + snap.name);
        snap.type_name = gobot::Object::GetDerivedTypeByInstance(gobot::Instance(const_cast<gobot::Node*>(node)))
                                 .get_name()
                                 .to_string();
        snap.scene_instance = node->GetSceneInstance().Get();
        snap.override_count = node->GetPropertyOverrides().size();
        snap.unresolved_attachment_count = node->GetUnresolvedInstanceAttachments().size();
        if (const auto* n3d = gobot::Object::PointerCastTo<const gobot::Node3D>(node)) {
            snap.is_node3d = true;
            snap.transform = n3d->GetTransform();
        }
        if (const auto* robot = gobot::Object::PointerCastTo<const gobot::Robot3D>(node)) {
            snap.is_robot3d = true;
            snap.robot_mode = robot->GetMode();
        }
        if (const auto* joint = gobot::Object::PointerCastTo<const gobot::Joint3D>(node)) {
            snap.is_joint3d = true;
            snap.joint_position = joint->GetJointPosition();
            snap.initial_position = joint->GetInitialPosition();
            snap.drive_stiffness = joint->GetDriveStiffness();
            snap.drive_damping = joint->GetDriveDamping();
        }
        const std::string current_path = snap.path;
        out->push_back(std::move(snap));
        for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
            CollectNode(node->GetChild(static_cast<int>(i)), current_path, out);
        }
    }

    static EditedSceneSnapshot Capture(const gobot::Node* edited_root,
                                       const gobot::EngineContext* context) {
        EditedSceneSnapshot snap;
        snap.dirty = context->IsSceneDirty();
        snap.scene_path = context->GetScenePath();
        snap.project_path = context->GetProjectPath();
        if (edited_root != nullptr && edited_root->GetParent() != nullptr) {
            snap.parent_child_count = edited_root->GetParent()->GetChildCount();
        }
        CollectNode(edited_root, "", &snap.nodes);
        return snap;
    }

    void ExpectUnchanged(const gobot::Node* edited_root,
                         const gobot::EngineContext* context) const {
        ASSERT_NE(edited_root, nullptr);
        EXPECT_EQ(context->IsSceneDirty(), dirty);
        EXPECT_EQ(context->GetScenePath(), scene_path);
        EXPECT_EQ(context->GetProjectPath(), project_path);
        if (edited_root->GetParent() != nullptr) {
            EXPECT_EQ(edited_root->GetParent()->GetChildCount(), parent_child_count)
                    << "Runtime play holder leaked into edited scene parent";
        }
        std::vector<NodeAuthoringSnapshot> current;
        CollectNode(edited_root, "", &current);
        ASSERT_EQ(current.size(), nodes.size()) << "Edited scene node count changed across Play";
        for (std::size_t i = 0; i < nodes.size(); ++i) {
            const auto& before = nodes[i];
            const auto& after = current[i];
            SCOPED_TRACE(before.path);
            EXPECT_EQ(after.id, before.id);
            EXPECT_EQ(after.path, before.path);
            EXPECT_EQ(after.type_name, before.type_name);
            EXPECT_EQ(after.scene_instance, before.scene_instance);
            EXPECT_EQ(after.override_count, before.override_count);
            EXPECT_EQ(after.unresolved_attachment_count, before.unresolved_attachment_count);
            if (before.is_node3d) {
                EXPECT_TRUE(after.transform.matrix().isApprox(before.transform.matrix(), 1e-6))
                        << "Edited Node3D transform mutated by Play";
            }
            if (before.is_robot3d) {
                EXPECT_EQ(after.robot_mode, before.robot_mode);
            }
            if (before.is_joint3d) {
                EXPECT_NEAR(after.joint_position, before.joint_position, 1e-6);
                EXPECT_NEAR(after.initial_position, before.initial_position, 1e-6);
                EXPECT_NEAR(after.drive_stiffness, before.drive_stiffness, 1e-6);
                EXPECT_NEAR(after.drive_damping, before.drive_damping, 1e-6);
            }
        }
    }
};

struct ContactAuditSummary {
    std::size_t total_contacts_seen{0};
    std::size_t frames_with_contacts{0};
    gobot::RealType max_normal_force{0.0};
};

void ValidateContactFrame(const gobot::SimulationStateFrame& frame, ContactAuditSummary* summary) {
    if (!frame.state.contacts.empty()) {
        ++summary->frames_with_contacts;
    }
    for (const gobot::PhysicsContactState& contact : frame.state.contacts) {
        ++summary->total_contacts_seen;
        EXPECT_TRUE(contact.position.allFinite());
        EXPECT_TRUE(contact.normal.allFinite());
        EXPECT_TRUE(contact.force.allFinite());
        EXPECT_TRUE(contact.tangent_force.allFinite());
        EXPECT_TRUE(contact.torque.allFinite());
        EXPECT_TRUE(std::isfinite(contact.normal_force));
        EXPECT_TRUE(std::isfinite(contact.normal_impulse));
        EXPECT_TRUE(std::isfinite(contact.distance));
        const gobot::RealType normal_len = contact.normal.norm();
        EXPECT_NEAR(normal_len, 1.0, 0.05) << "Contact normal must be approximately unit length";
        EXPECT_LT(contact.force.norm(), 1e6) << "Contact force magnitude is non-physical";
        const bool has_identity = !contact.robot_name.empty() || !contact.link_name.empty() ||
                                  !contact.shape_name.empty() || !contact.other_link_name.empty() ||
                                  !contact.other_shape_name.empty();
        EXPECT_TRUE(has_identity) << "Contact entry is missing link/shape identity";
        summary->max_normal_force = std::max(summary->max_normal_force, std::abs(contact.normal_force));
    }
}

void ExpectRuntimeLinksFinite(const gobot::Node* node) {
    if (node == nullptr) {
        return;
    }
    if (const auto* link = gobot::Object::PointerCastTo<const gobot::Link3D>(node)) {
        EXPECT_TRUE(link->GetGlobalTransform().matrix().allFinite())
                << "Non-finite runtime transform on Link3D '" << link->GetName() << "'";
    }
    for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
        ExpectRuntimeLinksFinite(node->GetChild(static_cast<int>(i)));
    }
}

} // namespace

class TestScenePlaySessionE2E : public testing::Test {
protected:
    void SetUp() override {
        project_settings = gobot::Object::New<gobot::ProjectSettings>();
        simulation_server = gobot::Object::New<gobot::SimulationServer>();
        context = std::make_unique<gobot::EngineContext>(project_settings, simulation_server);
        gobot::python::RegisterExternalAppContext(context.get());
        setenv("PYTHONNOUSERSITE", "1", 1);
        setenv("GOBOT_PYTHON_EXECUTABLE", GOBOT_TEST_PYTHON_EXECUTABLE, 1);
        setenv("PYTHONPATH", GOBOT_TEST_PYTHON_PATH, 1);
        setenv("HOME", "/tmp/gobot-test-home", 1);
        const auto* test_info = testing::UnitTest::GetInstance()->current_test_info();
        ASSERT_NE(test_info, nullptr);
        temp_project_path = std::filesystem::temp_directory_path() /
                            (std::string{"gobot_play_e2e_"} + test_info->name());
        std::filesystem::remove_all(temp_project_path);
        std::filesystem::create_directories(temp_project_path);
        ASSERT_TRUE(project_settings->SetProjectPath(temp_project_path.string()));
        tree = gobot::SceneTree::New<gobot::SceneTree>();
        tree->Initialize();
        gobot::SceneInitializer::Init();
    }

    void TearDown() override {
        StopPlayCycleIfRunning();
        DrainAsyncWorkers();
        if (context != nullptr) {
            context->ClearWorld();
            context->ClearScene();
        }
        gobot::python::UnregisterExternalAppContext(context.get());
        context.reset();
        gobot::SceneInitializer::Destroy();
        if (tree != nullptr) {
            tree->Finalize();
            gobot::SceneTree::Delete(tree);
            tree = nullptr;
        }
        gobot::Object::Delete(simulation_server);
        gobot::Object::Delete(project_settings);
        std::error_code ec;
        std::filesystem::remove_all(temp_project_path, ec);
    }

    void DrainAsyncWorkers() {
        const auto drain = gobot::python::PythonScriptRunner::ExecuteString(
                "import sys\n"
                "mod = sys.modules.get('gobot.sim.runtime')\n"
                "if mod is not None:\n"
                "    mod._shutdown_all()\n",
                context.get());
        EXPECT_TRUE(drain.ok) << drain.error;
    }

    bool CheckCudaWarpAvailable(std::string* reason) {
        const auto probe = gobot::python::PythonScriptRunner::ExecuteString(
                "import torch, mujoco_warp\n"
                "if not torch.cuda.is_available():\n"
                "    raise RuntimeError('CUDA device not available')\n",
                context.get());
        if (!probe.ok && reason != nullptr) {
            *reason = probe.error;
        }
        return probe.ok;
    }

    gobot::Ref<gobot::PythonScript> MakeTempScript(const std::string& rel_path,
                                                   const std::string& source) {
        const std::filesystem::path full_path = temp_project_path / rel_path;
        std::filesystem::create_directories(full_path.parent_path());
        std::ofstream stream(full_path, std::ios::out | std::ios::trunc);
        stream << source;
        stream.close();
        auto script = gobot::MakeRef<gobot::PythonScript>();
        script->SetPath("res://" + rel_path, false);
        script->SetSourceCode(source);
        return script;
    }

    // Mirrors Editor::PlayScene() start sequence.
    void StartPlayCycle(gobot::Node* edited_root) {
        ASSERT_NE(edited_root, nullptr);
        ASSERT_TRUE(session.Start(edited_root, context.get())) << session.GetLastError();
        ASSERT_TRUE(session.IsRunning());
        ASSERT_TRUE(session.GetLastError().empty()) << session.GetLastError();
        ASSERT_TRUE(context->IsScenePlayActive());
        ASSERT_NE(session.GetRuntimeRoot(), nullptr);
        ASSERT_NE(session.GetRuntimeRoot(), edited_root);
        ASSERT_NE(session.GetRuntimeTree(), nullptr);
        ASSERT_NE(session.GetRuntimeTree(), tree);
        EXPECT_EQ(session.GetRuntimeRoot()->GetTreeOrNull(), session.GetRuntimeTree());
        EXPECT_EQ(session.GetRuntimeRoot()->GetParent(), session.GetRuntimeTree()->GetRoot());
        EXPECT_EQ(static_cast<std::string>(session.GetRuntimeRoot()->GetPath()),
                  "/root/" + edited_root->GetName());
        last_runtime_tree_id = session.GetRuntimeTree()->GetInstanceId();
        last_runtime_root_id = session.GetRuntimeRoot()->GetInstanceId();

        // Play lock must block context-level mutations while active.
        EXPECT_FALSE(context->SetProjectPath(temp_project_path.string()));
        EXPECT_FALSE(context->SetBackendType(gobot::PhysicsBackendType::Null));

        gobot::Node* play_root = session.GetRuntimeRoot();
        if (simulation_server->HasExternalSession()) {
            ASSERT_EQ(simulation_server->GetSceneRoot(), play_root);
            simulation_server->SetSyncSceneOnFixedStep(false);
        } else {
            simulation_server->ClearWorld();
            simulation_server->SetSyncSceneOnFixedStep(false);
            ASSERT_TRUE(simulation_server->BuildWorldFromScene(play_root))
                    << simulation_server->GetLastError();
        }
        simulation_server->SetPaused(false);
        if (!simulation_server->IsSessionAsynchronous()) {
            ASSERT_TRUE(simulation_server->SyncSceneFromWorld())
                    << simulation_server->GetLastError();
        }
    }

    // Mirrors Editor::StopScene() teardown sequence.
    void StopPlayCycle() {
        simulation_server->SetPaused(true);
        simulation_server->SetSyncSceneOnFixedStep(true);
        simulation_server->ClearWorld();
        session.Stop();
        EXPECT_FALSE(session.IsRunning());
        EXPECT_EQ(session.GetRuntimeTree(), nullptr);
        EXPECT_EQ(session.GetRuntimeRoot(), nullptr);
        if (last_runtime_tree_id.IsValid()) {
            EXPECT_EQ(gobot::ObjectDB::GetInstance(last_runtime_tree_id), nullptr);
            last_runtime_tree_id = gobot::ObjectID{};
        }
        if (last_runtime_root_id.IsValid()) {
            EXPECT_EQ(gobot::ObjectDB::GetInstance(last_runtime_root_id), nullptr);
            last_runtime_root_id = gobot::ObjectID{};
        }
        EXPECT_FALSE(context->IsScenePlayActive());
        EXPECT_FALSE(simulation_server->HasActiveSession());
        EXPECT_FALSE(simulation_server->CaptureStateFrame());
        EXPECT_TRUE(session.GetLastError().empty()) << session.GetLastError();
    }

    void StopPlayCycleIfRunning() {
        if (simulation_server != nullptr) {
            simulation_server->SetPaused(true);
            simulation_server->SetSyncSceneOnFixedStep(true);
            simulation_server->ClearWorld();
        }
        session.Stop();
    }

    // Mirrors Editor::ResetScenePlaySession() full-session reset.
    void ResetFullPlaySession(gobot::Node* edited_root) {
        const gobot::ObjectID prev_tree_id = last_runtime_tree_id;
        const gobot::ObjectID prev_root_id = last_runtime_root_id;
        ASSERT_TRUE(session.Reset(edited_root, context.get())) << session.GetLastError();
        ASSERT_TRUE(session.IsRunning());
        ASSERT_TRUE(session.GetLastError().empty()) << session.GetLastError();
        if (prev_tree_id.IsValid()) {
            EXPECT_EQ(gobot::ObjectDB::GetInstance(prev_tree_id), nullptr);
        }
        if (prev_root_id.IsValid()) {
            EXPECT_EQ(gobot::ObjectDB::GetInstance(prev_root_id), nullptr);
        }
        gobot::Node* play_root = session.GetRuntimeRoot();
        ASSERT_NE(play_root, nullptr);
        ASSERT_NE(session.GetRuntimeTree(), nullptr);
        ASSERT_NE(session.GetRuntimeTree(), tree);
        EXPECT_NE(session.GetRuntimeTree()->GetInstanceId(), prev_tree_id);
        EXPECT_EQ(play_root->GetTreeOrNull(), session.GetRuntimeTree());
        last_runtime_tree_id = session.GetRuntimeTree()->GetInstanceId();
        last_runtime_root_id = play_root->GetInstanceId();
        if (simulation_server->HasExternalSession()) {
            ASSERT_EQ(simulation_server->GetSceneRoot(), play_root);
            simulation_server->SetSyncSceneOnFixedStep(false);
        } else {
            simulation_server->ClearWorld();
            simulation_server->SetSyncSceneOnFixedStep(false);
            ASSERT_TRUE(simulation_server->BuildWorldFromScene(play_root))
                    << simulation_server->GetLastError();
        }
        simulation_server->SetPaused(false);
        if (!simulation_server->IsSessionAsynchronous()) {
            ASSERT_TRUE(simulation_server->SyncSceneFromWorld())
                    << simulation_server->GetLastError();
        }
    }

    bool WaitUntilAsyncReady(std::chrono::seconds timeout) {
        const auto deadline = std::chrono::steady_clock::now() + timeout;
        while (std::chrono::steady_clock::now() < deadline) {
            simulation_server->AdvanceRealtime(0.0, [this](gobot::RealType dt) {
                session.NotifyPhysicsProcess(static_cast<double>(dt));
            });
            if (simulation_server->IsFaulted()) {
                ADD_FAILURE() << "SimulationServer faulted while waiting for async ready: "
                              << simulation_server->GetLastError();
                return false;
            }
            if (!session.GetLastError().empty()) {
                ADD_FAILURE() << "ScenePlaySession error while waiting for async ready: "
                              << session.GetLastError();
                return false;
            }
            if (simulation_server->IsSessionReady()) {
                return true;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        ADD_FAILURE() << "Timed out waiting for async Play session to become ready";
        return false;
    }

    void StepSyncTicks(int ticks, ContactAuditSummary* contacts) {
        const gobot::RealType dt = simulation_server->GetFixedTimeStep();
        ASSERT_GT(dt, 0.0);
        const std::uint64_t start_frame = simulation_server->GetFrameCount();
        for (int i = 0; i < ticks; ++i) {
            ASSERT_TRUE(simulation_server->StepOnce([this](gobot::RealType fixed_dt) {
                session.NotifyPhysicsProcess(static_cast<double>(fixed_dt));
            })) << "StepOnce failed at tick " << i
                << "; sim_error=" << simulation_server->GetLastError()
                << "; play_error=" << session.GetLastError();
            ASSERT_FALSE(simulation_server->IsFaulted()) << simulation_server->GetLastError();
            ASSERT_TRUE(session.GetLastError().empty()) << session.GetLastError();
            ASSERT_TRUE(simulation_server->SyncSceneFromWorld())
                    << "SyncSceneFromWorld failed at tick " << i << ": "
                    << simulation_server->GetLastError();
            session.NotifyProcess(static_cast<double>(dt));
            ASSERT_TRUE(session.GetLastError().empty()) << session.GetLastError();
            if (auto frame = simulation_server->CaptureStateFrame()) {
                ValidateContactFrame(*frame, contacts);
            }
        }
        EXPECT_EQ(simulation_server->GetFrameCount(), start_frame + static_cast<std::uint64_t>(ticks));
        ExpectRuntimeLinksFinite(session.GetRuntimeRoot());
    }

    void StepAsyncCompletedTicks(int target_ticks,
                                 std::chrono::seconds per_tick_timeout,
                                 ContactAuditSummary* contacts) {
        ASSERT_TRUE(WaitUntilAsyncReady(std::chrono::seconds(60)));
        const gobot::RealType dt = simulation_server->GetFixedTimeStep();
        ASSERT_GT(dt, 0.0);
        const std::uint64_t start_frame = simulation_server->GetFrameCount();
        std::uint64_t last_seen_frame = start_frame;

        for (int completed = 0; completed < target_ticks; ++completed) {
            const auto deadline = std::chrono::steady_clock::now() + per_tick_timeout;
            bool submitted = false;
            bool tick_done = false;
            while (std::chrono::steady_clock::now() < deadline) {
                const gobot::RealType feed_dt = submitted ? 0.0 : dt;
                const int advanced = simulation_server->AdvanceRealtime(
                        feed_dt, [this](gobot::RealType fixed_dt) {
                            session.NotifyPhysicsProcess(static_cast<double>(fixed_dt));
                        });
                submitted = true;
                ASSERT_FALSE(simulation_server->IsFaulted())
                        << "Async simulation faulted: " << simulation_server->GetLastError();
                ASSERT_TRUE(session.GetLastError().empty()) << session.GetLastError();
                if (advanced > 0 || simulation_server->GetFrameCount() > last_seen_frame) {
                    last_seen_frame = simulation_server->GetFrameCount();
                    ASSERT_TRUE(simulation_server->SyncSceneFromWorld())
                            << simulation_server->GetLastError();
                    session.NotifyProcess(static_cast<double>(dt));
                    ASSERT_TRUE(session.GetLastError().empty()) << session.GetLastError();
                    if (auto frame = simulation_server->CaptureStateFrame()) {
                        ValidateContactFrame(*frame, contacts);
                    }
                    tick_done = true;
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            ASSERT_TRUE(tick_done) << "Timed out waiting for async tick " << completed;
        }
        EXPECT_GE(simulation_server->GetFrameCount(),
                  start_frame + static_cast<std::uint64_t>(target_ticks));
        ExpectRuntimeLinksFinite(session.GetRuntimeRoot());
    }

    gobot::ProjectSettings* project_settings{nullptr};
    gobot::SimulationServer* simulation_server{nullptr};
    std::unique_ptr<gobot::EngineContext> context;
    gobot::SceneTree* tree{nullptr};
    gobot::ScenePlaySession session;
    gobot::ObjectID last_runtime_tree_id{};
    gobot::ObjectID last_runtime_root_id{};
    std::filesystem::path temp_project_path;
};

// 1. Native C++ MuJoCoCpu path: real examples/go1/go1_scene.jscn (always runs in CPU CI).
TEST_F(TestScenePlaySessionE2E, go1_real_scene_play_lifecycle_contacts_reset_and_repeat) {
#ifndef GOBOT_HAS_MUJOCO
    GTEST_SKIP() << "MuJoCo backend is not built";
#else
    const std::filesystem::path example_dir =
            std::filesystem::path(GOBOT_ROOT_DIR) / "examples" / "go1";
    ASSERT_TRUE(std::filesystem::exists(example_dir / "go1_scene.jscn"));
    ASSERT_TRUE(std::filesystem::exists(example_dir / "policies" / "go1_velocity.onnx"));

    ASSERT_TRUE(context->SetProjectPath(example_dir.string())) << context->GetLastError();
    ASSERT_TRUE(context->LoadScene("res://go1_scene.jscn")) << context->GetLastError();
    ASSERT_TRUE(context->SetBackendType(gobot::PhysicsBackendType::MuJoCoCpu))
            << context->GetLastError();
    context->MarkSceneClean();

    gobot::Node* edited_root = context->GetSceneRoot();
    ASSERT_NE(edited_root, nullptr);
    const EditedSceneSnapshot baseline = EditedSceneSnapshot::Capture(edited_root, context.get());

    // Cycle 1: Start -> continuous stepping -> contacts -> in-session Reset -> session Reset -> Stop.
    StartPlayCycle(edited_root);
    EXPECT_FALSE(simulation_server->HasExternalSession());
    EXPECT_TRUE(simulation_server->HasWorld());

    ContactAuditSummary cycle1_contacts;
    StepSyncTicks(24, &cycle1_contacts);
    EXPECT_GT(cycle1_contacts.frames_with_contacts, 0u)
            << "Go1 native Play should observe valid ground contacts while standing/stepping";

    ASSERT_TRUE(simulation_server->Reset()) << simulation_server->GetLastError();
    EXPECT_EQ(simulation_server->GetFrameCount(), 0u);
    ContactAuditSummary after_sim_reset_contacts;
    StepSyncTicks(12, &after_sim_reset_contacts);
    EXPECT_GT(after_sim_reset_contacts.frames_with_contacts, 0u);

    ResetFullPlaySession(edited_root);
    ContactAuditSummary after_session_reset_contacts;
    StepSyncTicks(12, &after_session_reset_contacts);
    EXPECT_GT(after_session_reset_contacts.frames_with_contacts, 0u);

    StopPlayCycle();
    baseline.ExpectUnchanged(edited_root, context.get());

    // Cycle 2: Repeat Play immediately after Stop.
    StartPlayCycle(edited_root);
    ContactAuditSummary cycle2_contacts;
    StepSyncTicks(16, &cycle2_contacts);
    EXPECT_GT(cycle2_contacts.frames_with_contacts, 0u);
    StopPlayCycle();
    baseline.ExpectUnchanged(edited_root, context.get());
#endif
}

// 2. Async Worker Provider path: real AsyncSimulationSession + ProviderPlaySession + contact_roots
// with zero external asset downloads (always runs in CPU CI).
TEST_F(TestScenePlaySessionE2E, async_provider_play_lifecycle_contacts_reset_and_repeat) {
    auto script = MakeTempScript("scripts/async_e2e_provider.py", R"PY(
import sys
import types
import numpy as np
import gobot

_MOD_NAME = "_gobot_e2e_async_provider_factory"
if _MOD_NAME not in sys.modules:
    mod = types.ModuleType(_MOD_NAME)
    sys.modules[_MOD_NAME] = mod
    exec(
        """
import numpy as np
from gobot.sim import ProviderCapabilities

class SyntheticAsyncProvider:
    num_envs = 1
    fixed_time_step = 0.02

    def __init__(self):
        self.tick = 0
        self.contacts_enabled = False
        self.closed = False
        self._last_robot_view_joint_count = 4
        self._update_arrays()

    @property
    def capabilities(self):
        return ProviderCapabilities(
            name="SyntheticAsyncPlay",
            device="cpu",
            device_native=False,
            graph_capture=False,
            masked_reset=True,
            fixed_capacity=True,
        )

    @property
    def capacities(self):
        return {"nconmax": 16}

    def enable_contact_snapshots(self):
        self.contacts_enabled = True

    def _update_arrays(self):
        z = 0.5 + 0.01 * self.tick
        self.arrays = {
            "policy": np.array([[[0.0, 0.0, z, 0.0, 0.0, 0.0, 1.0]]], dtype=np.float64),
            "status": np.array([[self.tick]], dtype=np.float64),
        }

    def step(self, actions=None, *, nsteps=1):
        self.tick += int(nsteps)
        self._update_arrays()

    def reset(self, mask):
        if any(mask):
            self.tick = 0
            self._update_arrays()

    def contact_snapshot(self, environments):
        if not self.contacts_enabled:
            return None
        if self.tick <= 0:
            pairs = np.zeros((0, 16), dtype=np.float64)
        else:
            pairs = np.array(
                [[0, 0, 1, 0.1, -0.2, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 180.0 + self.tick, 0.0, 0.0, 0.0, 0.0]],
                dtype=np.float64,
            )
        return {
            "geometries": [("", "terrain", "ground"), ("Policy", "foot", "sole")],
            "pairs": pairs,
            "sample_dt": self.fixed_time_step,
        }

    def close(self):
        self.closed = True

def create():
    return SyntheticAsyncProvider()
""",
        mod.__dict__,
    )

class Script(gobot.NodeScript):
    def _ready(self):
        self.session = None
        self.runtime = None
        self.policy_root = self.get_root().find("Policy")
        self.foot_link = self.policy_root.find("foot")
        spec = gobot.sim.SimulationRuntimeSpec(f"{_MOD_NAME}:create", {})
        self.runtime = gobot.sim.AsyncSimulationSession(
            spec,
            fields=("policy", "status"),
            environments=(0,),
            max_hz=1000.0,
        )
        self.session = gobot.sim.ProviderPlaySession(
            self.context,
            self.runtime,
            fixed_dt=0.02,
            max_sub_steps=1,
            sync_scene=self._sync,
            contact_roots={0: self.policy_root},
        ).start()
        self.session.set_status("Loading synthetic async provider")

    def _sync(self, snapshot):
        if "policy" not in snapshot.fields:
            return
        pose = np.asarray(snapshot.buffer("policy"))[0, 0]
        self.policy_root.position = [1.5, -0.5, 0.0]
        self.foot_link.position = [float(pose[0]), float(pose[1]), float(pose[2])]

    def _exit_tree(self):
        if self.session is not None:
            self.session.close()
        elif self.runtime is not None:
            self.runtime.close()
        self.session = None
        self.runtime = None
)PY");

    auto* edited_root = gobot::Object::New<gobot::Node3D>();
    edited_root->SetName("AsyncWorld");
    auto* policy_root = gobot::Object::New<gobot::Robot3D>();
    policy_root->SetName("Policy");
    policy_root->SetPosition(gobot::Vector3(0.0, 0.0, 0.0));
    auto* foot_link = gobot::Object::New<gobot::Link3D>();
    foot_link->SetName("foot");
    policy_root->AddChild(foot_link);
    edited_root->AddChild(policy_root);
    edited_root->SetScript(script);
    tree->GetRoot()->AddChild(edited_root);
    context->SetSceneRoot(edited_root, false, "res://async_world.jscn");
    context->MarkSceneClean();

    const EditedSceneSnapshot baseline = EditedSceneSnapshot::Capture(edited_root, context.get());

    // Cycle 1: Start -> async ready -> step -> contacts (transformed by contact_roots) -> Reset -> Stop.
    StartPlayCycle(edited_root);
    EXPECT_TRUE(simulation_server->HasExternalSession());
    EXPECT_TRUE(simulation_server->IsSessionAsynchronous());

    ContactAuditSummary cycle1_contacts;
    StepAsyncCompletedTicks(6, std::chrono::seconds(10), &cycle1_contacts);
    EXPECT_GT(cycle1_contacts.frames_with_contacts, 0u);
    const auto& diag = simulation_server->GetExternalSessionDiagnostics();
    EXPECT_EQ(diag.provider_name, "SyntheticAsyncPlay");
    EXPECT_EQ(diag.device, "cpu");
    EXPECT_EQ(diag.environment_count, 1u);
    EXPECT_EQ(diag.status, "Running");

    auto stepped_frame = simulation_server->CaptureStateFrame();
    ASSERT_TRUE(stepped_frame);
    ASSERT_EQ(stepped_frame->state.contacts.size(), 1u);
    // contact_roots offset (+1.5, -0.5, 0.0) applied to local contact (0.1, -0.2, 0.0).
    EXPECT_TRUE(stepped_frame->state.contacts[0].position.isApprox(gobot::Vector3(1.6, -0.7, 0.0), 1e-5));

    ASSERT_TRUE(simulation_server->Reset()) << simulation_server->GetLastError();
    ASSERT_TRUE(WaitUntilAsyncReady(std::chrono::seconds(10)));
    EXPECT_EQ(simulation_server->GetFrameCount(), 0u);
    if (auto reset_frame = simulation_server->CaptureStateFrame()) {
        EXPECT_TRUE(reset_frame->state.contacts.empty());
    }

    ContactAuditSummary after_reset_contacts;
    StepAsyncCompletedTicks(4, std::chrono::seconds(10), &after_reset_contacts);
    EXPECT_GT(after_reset_contacts.frames_with_contacts, 0u);

    ResetFullPlaySession(edited_root);
    ContactAuditSummary after_session_reset_contacts;
    StepAsyncCompletedTicks(4, std::chrono::seconds(10), &after_session_reset_contacts);
    EXPECT_GT(after_session_reset_contacts.frames_with_contacts, 0u);

    StopPlayCycle();
    baseline.ExpectUnchanged(edited_root, context.get());

    // Cycle 2: Immediate Repeat Play without blocking on previous worker retirement.
    StartPlayCycle(edited_root);
    ContactAuditSummary cycle2_contacts;
    StepAsyncCompletedTicks(5, std::chrono::seconds(10), &cycle2_contacts);
    EXPECT_GT(cycle2_contacts.frames_with_contacts, 0u);
    StopPlayCycle();
    baseline.ExpectUnchanged(edited_root, context.get());
}

// 3. Synchronous External Provider path: real examples/g1_velocity/g1_velocity_scene.jscn (CUDA Warp).
TEST_F(TestScenePlaySessionE2E, g1_velocity_real_scene_play_lifecycle_contacts_reset_and_repeat) {
    const std::filesystem::path example_dir =
            std::filesystem::path(GOBOT_ROOT_DIR) / "examples" / "g1_velocity";
    ASSERT_TRUE(std::filesystem::exists(example_dir / "g1_velocity_scene.jscn"));
    ASSERT_TRUE(std::filesystem::exists(example_dir / "policies" / "g1_velocity.onnx"));

    std::string skip_reason;
    if (!CheckCudaWarpAvailable(&skip_reason)) {
        const char* require_cuda = std::getenv("GOBOT_REQUIRE_CUDA_PLAY_E2E");
        if (require_cuda != nullptr && std::string(require_cuda) == "1") {
            FAIL() << "GOBOT_REQUIRE_CUDA_PLAY_E2E=1 but CUDA/MuJoCoWarp unavailable: " << skip_reason;
        }
        GTEST_SKIP() << "Skipping CUDA g1_velocity Play E2E test: " << skip_reason;
    }

    ASSERT_TRUE(context->SetProjectPath(example_dir.string())) << context->GetLastError();
    ASSERT_TRUE(context->LoadScene("res://g1_velocity_scene.jscn")) << context->GetLastError();
    context->MarkSceneClean();

    gobot::Node* edited_root = context->GetSceneRoot();
    ASSERT_NE(edited_root, nullptr);
    const EditedSceneSnapshot baseline = EditedSceneSnapshot::Capture(edited_root, context.get());

    // Cycle 1: Start -> 120 continuous steps (covering the historical 65-75 rough-terrain
    // degenerate contact window) -> contacts -> in-session Reset -> session Reset -> Stop.
    StartPlayCycle(edited_root);
    EXPECT_TRUE(simulation_server->HasExternalSession());
    EXPECT_FALSE(simulation_server->IsSessionAsynchronous());
    const auto& diag = simulation_server->GetExternalSessionDiagnostics();
    EXPECT_EQ(diag.provider_name, "MuJoCoWarp");
    EXPECT_EQ(diag.device, "cuda:0");
    EXPECT_EQ(diag.environment_count, 1u);
    EXPECT_EQ(diag.controlled_joint_count, 29u);
    EXPECT_EQ(diag.status, "Running");

    ContactAuditSummary cycle1_contacts;
    StepSyncTicks(120, &cycle1_contacts);
    EXPECT_GT(cycle1_contacts.frames_with_contacts, 0u)
            << "g1_velocity Play should publish valid terrain contacts";

    ASSERT_TRUE(simulation_server->Reset()) << simulation_server->GetLastError();
    EXPECT_EQ(simulation_server->GetFrameCount(), 0u);
    ContactAuditSummary after_sim_reset_contacts;
    StepSyncTicks(12, &after_sim_reset_contacts);
    EXPECT_GT(after_sim_reset_contacts.frames_with_contacts, 0u);

    ResetFullPlaySession(edited_root);
    ContactAuditSummary after_session_reset_contacts;
    StepSyncTicks(12, &after_session_reset_contacts);
    EXPECT_GT(after_session_reset_contacts.frames_with_contacts, 0u);

    StopPlayCycle();
    baseline.ExpectUnchanged(edited_root, context.get());

    // Cycle 2: Repeat Play immediately after Stop.
    StartPlayCycle(edited_root);
    ContactAuditSummary cycle2_contacts;
    StepSyncTicks(15, &cycle2_contacts);
    EXPECT_GT(cycle2_contacts.frames_with_contacts, 0u);
    StopPlayCycle();
    baseline.ExpectUnchanged(edited_root, context.get());
}

// 4. Async External Provider path (CUDA): real examples/g1_track/world.jscn.
TEST_F(TestScenePlaySessionE2E, g1_track_real_scene_play_lifecycle_contacts_reset_and_repeat) {
    const std::filesystem::path example_dir =
            std::filesystem::path(GOBOT_ROOT_DIR) / "examples" / "g1_track";
    const std::filesystem::path policy_path = example_dir / "assets" / "policy" / "policy.pt";
    const std::filesystem::path project_scene = example_dir / "assets" / "project" / "world.jscn";
    if (!std::filesystem::exists(policy_path) || !std::filesystem::exists(project_scene)) {
        GTEST_SKIP() << "Skipping optional g1_track Play E2E test: missing downloaded assets ("
                     << policy_path.string() << ")";
    }
    {
        std::ifstream scene_in(project_scene);
        const std::string scene_text((std::istreambuf_iterator<char>(scene_in)),
                                     std::istreambuf_iterator<char>());
        if (scene_text.find("\"__VERSION__\": 1") == std::string::npos &&
            scene_text.find("\"__VERSION__\":1") == std::string::npos) {
            GTEST_SKIP() << "Skipping optional g1_track Play E2E test: downloaded assets at "
                         << project_scene.string()
                         << " are not canonical v1 (re-run examples/g1_track/prepare.py --force)";
        }
    }
    std::string skip_reason;
    if (!CheckCudaWarpAvailable(&skip_reason)) {
        GTEST_SKIP() << "Skipping CUDA g1_track Play E2E test: " << skip_reason;
    }

    ASSERT_TRUE(context->SetProjectPath(example_dir.string())) << context->GetLastError();
    ASSERT_TRUE(context->LoadScene("res://world.jscn")) << context->GetLastError();
    context->MarkSceneClean();

    gobot::Node* edited_root = context->GetSceneRoot();
    ASSERT_NE(edited_root, nullptr);
    const EditedSceneSnapshot baseline = EditedSceneSnapshot::Capture(edited_root, context.get());

    // Cycle 1: Start -> wait ready -> step -> contacts -> Reset -> Stop.
    StartPlayCycle(edited_root);
    EXPECT_TRUE(simulation_server->HasExternalSession());
    EXPECT_TRUE(simulation_server->IsSessionAsynchronous());

    ContactAuditSummary cycle1_contacts;
    StepAsyncCompletedTicks(12, std::chrono::seconds(15), &cycle1_contacts);
    EXPECT_GT(cycle1_contacts.frames_with_contacts, 0u)
            << "g1_track Play should publish valid Policy robot contacts";
    const auto& diag = simulation_server->GetExternalSessionDiagnostics();
    EXPECT_EQ(diag.provider_name, "Tracking PPO");
    EXPECT_EQ(diag.environment_count, 1u);
    EXPECT_EQ(diag.controlled_joint_count, 29u);

    ASSERT_TRUE(simulation_server->Reset()) << simulation_server->GetLastError();
    ASSERT_TRUE(WaitUntilAsyncReady(std::chrono::seconds(30)));
    EXPECT_EQ(simulation_server->GetFrameCount(), 0u);
    ContactAuditSummary after_reset_contacts;
    StepAsyncCompletedTicks(6, std::chrono::seconds(15), &after_reset_contacts);
    EXPECT_GT(after_reset_contacts.frames_with_contacts, 0u);

    StopPlayCycle();
    baseline.ExpectUnchanged(edited_root, context.get());

    // Cycle 2: Repeat Play immediately after Stop.
    StartPlayCycle(edited_root);
    ContactAuditSummary cycle2_contacts;
    StepAsyncCompletedTicks(8, std::chrono::seconds(15), &cycle2_contacts);
    EXPECT_GT(cycle2_contacts.frames_with_contacts, 0u);
    StopPlayCycle();
    baseline.ExpectUnchanged(edited_root, context.get());
}

// 5. Async External Provider path (CPU auto): real examples/g1_supermimic/world.jscn.
TEST_F(TestScenePlaySessionE2E, g1_supermimic_real_scene_play_lifecycle_contacts_reset_and_repeat) {
    const std::filesystem::path example_dir =
            std::filesystem::path(GOBOT_ROOT_DIR) / "examples" / "g1_supermimic";
    const std::filesystem::path policy_path = example_dir / "assets" / "supermimic" / "policy.pt";
    const std::filesystem::path motions_dir =
            example_dir / "assets" / "supermimic" / "demo_motions";
    if (!std::filesystem::exists(policy_path) || !std::filesystem::exists(motions_dir)) {
        GTEST_SKIP() << "Skipping optional g1_supermimic Play E2E test: missing downloaded assets ("
                     << policy_path.string() << ")";
    }

    ASSERT_TRUE(context->SetProjectPath(example_dir.string())) << context->GetLastError();
    ASSERT_TRUE(context->LoadScene("res://world.jscn")) << context->GetLastError();
    context->MarkSceneClean();

    gobot::Node* edited_root = context->GetSceneRoot();
    ASSERT_NE(edited_root, nullptr);
    const EditedSceneSnapshot baseline = EditedSceneSnapshot::Capture(edited_root, context.get());

    // Cycle 1: Start -> wait ready -> step -> contacts -> Reset -> Stop.
    StartPlayCycle(edited_root);
    EXPECT_TRUE(simulation_server->HasExternalSession());
    EXPECT_TRUE(simulation_server->IsSessionAsynchronous());

    ContactAuditSummary cycle1_contacts;
    StepAsyncCompletedTicks(12, std::chrono::seconds(15), &cycle1_contacts);
    EXPECT_GT(cycle1_contacts.frames_with_contacts, 0u)
            << "g1_supermimic Play should publish valid Policy robot contacts";
    const auto& diag = simulation_server->GetExternalSessionDiagnostics();
    EXPECT_EQ(diag.provider_name, "SuperMimic Showcase");
    EXPECT_EQ(diag.environment_count, 1u);
    EXPECT_EQ(diag.controlled_joint_count, 29u);

    ASSERT_TRUE(simulation_server->Reset()) << simulation_server->GetLastError();
    ASSERT_TRUE(WaitUntilAsyncReady(std::chrono::seconds(30)));
    EXPECT_EQ(simulation_server->GetFrameCount(), 0u);
    ContactAuditSummary after_reset_contacts;
    StepAsyncCompletedTicks(6, std::chrono::seconds(15), &after_reset_contacts);
    EXPECT_GT(after_reset_contacts.frames_with_contacts, 0u);

    StopPlayCycle();
    baseline.ExpectUnchanged(edited_root, context.get());

    // Cycle 2: Repeat Play immediately after Stop.
    StartPlayCycle(edited_root);
    ContactAuditSummary cycle2_contacts;
    StepAsyncCompletedTicks(8, std::chrono::seconds(15), &cycle2_contacts);
    EXPECT_GT(cycle2_contacts.frames_with_contacts, 0u);
    StopPlayCycle();
    baseline.ExpectUnchanged(edited_root, context.get());
}
