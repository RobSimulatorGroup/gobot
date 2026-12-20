#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <cstdlib>
#include <stdexcept>
#include <vector>

#include <gobot/core/config/project_setting.hpp>
#include <gobot/core/io/python_script.hpp>
#include <gobot/core/io/resource_saver.hpp>
#include <gobot/editor/python_script_sync.hpp>
#include <gobot/editor/scene_play_session.hpp>
#include <gobot/main/engine_context.hpp>
#include <gobot/python/python_app_context.hpp>
#include <gobot/scene/camera_3d.hpp>
#include <gobot/scene/collision_shape_3d.hpp>
#include <gobot/scene/joint_3d.hpp>
#include <gobot/scene/link_3d.hpp>
#include <gobot/scene/mesh_instance_3d.hpp>
#include <gobot/scene/node_3d.hpp>
#include <gobot/scene/node.hpp>
#include <gobot/scene/robot_3d.hpp>
#include <gobot/scene/resources/array_mesh.hpp>
#include <gobot/scene/resources/convex_mesh_shape_3d.hpp>
#include <gobot/scene/resources/joint_actuator_config.hpp>
#include <gobot/scene/resources/material.hpp>
#include <gobot/scene/resources/packed_scene.hpp>
#include <gobot/scene/resources/primitive_mesh.hpp>
#include <gobot/scene/resources/texture.hpp>
#include <gobot/scene/resources/triangle_mesh_shape_3d.hpp>
#include <gobot/scene/scene_initializer.hpp>
#include <gobot/scene/scene_tree.hpp>
#include <gobot/simulation/simulation_server.hpp>

class TestScenePlaySession : public testing::Test {
protected:
    void SetUp() override {
        project_settings = gobot::Object::New<gobot::ProjectSettings>();
        simulation_server = gobot::Object::New<gobot::SimulationServer>();
        context = std::make_unique<gobot::EngineContext>(project_settings,
                                                         simulation_server);
        gobot::python::RegisterExternalAppContext(context.get());
        setenv("PYTHONNOUSERSITE", "1", 1);
        setenv("GOBOT_PYTHON_EXECUTABLE", GOBOT_TEST_PYTHON_EXECUTABLE, 1);
        setenv("PYTHONPATH", GOBOT_TEST_PYTHON_PATH, 1);
        setenv("HOME", "/tmp/gobot-test-home", 1);
        const auto* test_info = testing::UnitTest::GetInstance()->current_test_info();
        ASSERT_NE(test_info, nullptr);
        project_path = std::filesystem::temp_directory_path() /
                       (std::string{"gobot_scene_play_session_test_"} + test_info->name());
        std::filesystem::create_directories(project_path);
        std::ofstream(project_path / "gobot.py")
                << "raise RuntimeError('project gobot.py must not shadow the engine package')\n";
        ASSERT_TRUE(project_settings->SetProjectPath(project_path.string()));
        tree = gobot::SceneTree::New<gobot::SceneTree>();
        tree->Initialize();
        root = gobot::Object::New<gobot::Node3D>();
        root->SetName("EditedRoot");
        tree->GetRoot()->AddChild(root);
        context->SetSceneRoot(root, false, "res://scene.jscn");
        gobot::SceneInitializer::Init();
    }

    void TearDown() override {
        session.Stop();
        gobot::python::UnregisterExternalAppContext(context.get());
        context.reset();
        gobot::SceneInitializer::Destroy();
        if (tree != nullptr) {
            tree->Finalize();
            gobot::SceneTree::Delete(tree);
        }
        gobot::Object::Delete(simulation_server);
        gobot::Object::Delete(project_settings);
        std::filesystem::remove_all(project_path);
    }

    gobot::Ref<gobot::PythonScript> MakeScript(const std::string& path, const std::string& source) {
        const std::filesystem::path global_path = project_path / path;
        std::filesystem::create_directories(global_path.parent_path());
        std::ofstream stream(global_path, std::ios::out | std::ios::trunc);
        stream << source;
        stream.close();

        auto script = gobot::MakeRef<gobot::PythonScript>();
        script->SetPath("res://" + path, false);
        script->SetSourceCode(source);
        return script;
    }

    std::string ReadText(const std::string& filename) const {
        std::ifstream stream(project_path / filename);
        return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
    }

    gobot::ProjectSettings* project_settings{nullptr};
    gobot::SimulationServer* simulation_server{nullptr};
    std::unique_ptr<gobot::EngineContext> context;
    gobot::SceneTree* tree{nullptr};
    gobot::Node3D* root{nullptr};
    gobot::ScenePlaySession session;
    std::filesystem::path project_path;
};

TEST_F(TestScenePlaySession, node_script_can_load_a_sibling_file) {
    auto script = MakeScript("scripts/play.py", R"PY(
from pathlib import Path
import runpy
import gobot

name = runpy.run_path(str(Path(__file__).with_name("plan.py")))["name"]

class Script(gobot.NodeScript):
    def _ready(self):
        self.node.name = name
)PY");
    std::ofstream(project_path / "scripts/plan.py") << "name = 'SiblingLoaded'\n";
    root->SetScript(script);
    ASSERT_TRUE(session.Start(root, context.get())) << session.GetLastError();
    EXPECT_EQ(session.GetRuntimeRoot()->GetName(), "SiblingLoaded");
}

TEST_F(TestScenePlaySession, node_scripts_run_only_inside_play_session) {
    auto script = MakeScript("scripts/session_counter.py", R"PY(
import gobot
import pathlib

class Script(gobot.NodeScript):
    def _counts_path(self):
        return pathlib.Path(self.context.project_path) / "scripts" / "counts.txt"

    def _read(self):
        path = self._counts_path()
        if not path.exists():
            return [0, 0, 0, 0]
        return [int(item) for item in path.read_text().strip().split(",")]

    def _write(self, values):
        self._counts_path().write_text(",".join(str(item) for item in values))

    def _ready(self):
        values = self._read()
        values[0] += 1
        self._write(values)

    def _process(self, delta):
        values = self._read()
        values[1] += 1
        self._write(values)

    def _physics_process(self, delta):
        values = self._read()
        values[2] += 1
        self._write(values)

    def _exit_tree(self):
        values = self._read()
        values[3] += 1
        self._write(values)
)PY");

    auto* child = gobot::Object::New<gobot::Node>();
    child->SetName("scripted");
    child->SetScript(script);
    root->AddChild(child);

    tree->Process(0.016);
    tree->PhysicsProcess(0.004);
    EXPECT_FALSE(std::filesystem::exists(project_path / "scripts/counts.txt"));

    ASSERT_TRUE(session.Start(root, context.get()));
    EXPECT_TRUE(session.IsRunning());
    EXPECT_EQ(session.GetActiveScriptCount(), 1);
    ASSERT_NE(session.GetRuntimeRoot(), nullptr);
    EXPECT_NE(session.GetRuntimeRoot(), root);
    EXPECT_TRUE(session.GetRuntimeRoot()->IsInsideTree());
    EXPECT_EQ(session.GetRuntimeRoot()->GetName(), "EditedRoot");
    EXPECT_EQ(ReadText("scripts/counts.txt"), "1,0,0,0");

    session.NotifyProcess(0.016);
    EXPECT_EQ(ReadText("scripts/counts.txt"), "1,1,0,0");

    session.NotifyPhysicsProcess(0.004);
    EXPECT_EQ(ReadText("scripts/counts.txt"), "1,1,1,0");

    session.Stop();
    EXPECT_FALSE(session.IsRunning());
    EXPECT_EQ(session.GetRuntimeRoot(), nullptr);
    EXPECT_EQ(ReadText("scripts/counts.txt"), "1,1,1,1");
}

TEST_F(TestScenePlaySession, failing_node_script_receives_exit_before_detach) {
    auto script = MakeScript("scripts/failure_cleanup.py", R"PY(
import pathlib

import gobot

class Script(gobot.NodeScript):
    def _result(self):
        return pathlib.Path(self.context.project_path) / "scripts" / "failure_cleanup.txt"

    def _process(self, delta):
        del delta
        self._result().write_text("process")
        raise RuntimeError("process failed")

    def _exit_tree(self):
        result = self._result()
        result.write_text(result.read_text() + ",exit")
)PY");
    root->SetScript(script);

    ASSERT_TRUE(session.Start(root, context.get())) << session.GetLastError();
    ASSERT_EQ(session.GetActiveScriptCount(), 1);

    session.NotifyProcess(0.016);

    EXPECT_EQ(session.GetActiveScriptCount(), 0);
    EXPECT_EQ(ReadText("scripts/failure_cleanup.txt"), "process,exit");
    EXPECT_NE(session.GetLastError().find("process failed"), std::string::npos);

    session.Stop();
    EXPECT_EQ(ReadText("scripts/failure_cleanup.txt"), "process,exit");
}

TEST_F(TestScenePlaySession, external_provider_exception_is_reported_without_outer_python_gil) {
    auto script = MakeScript("scripts/failing_provider.py", R"PY(
import gobot

class Provider:
    def step(self, *, nsteps=1):
        del nsteps
        raise RuntimeError("external provider exploded")

    def close(self):
        pass

class Script(gobot.NodeScript):
    def _ready(self):
        self.session = gobot.sim.ProviderPlaySession(
            self.context,
            Provider(),
            fixed_dt=0.005,
            sync_scene=lambda: None,
        ).start()

    def _exit_tree(self):
        self.session.close()
)PY");
    root->SetScript(script);

    ASSERT_TRUE(session.Start(root, context.get())) << session.GetLastError();
    ASSERT_TRUE(simulation_server->HasExternalSession());

    EXPECT_FALSE(simulation_server->StepOnce([&](gobot::RealType fixed_delta) {
        session.NotifyPhysicsProcess(fixed_delta);
    }));
    EXPECT_NE(simulation_server->GetLastError().find("external provider exploded"),
              std::string::npos);

    session.Stop();
    EXPECT_FALSE(simulation_server->HasActiveSession());
}

TEST_F(TestScenePlaySession, external_provider_sync_resolves_runtime_link_handles) {
    auto* parent_link = gobot::Object::New<gobot::Link3D>();
    parent_link->SetName("parent_link");
    auto* child_link = gobot::Object::New<gobot::Link3D>();
    child_link->SetName("child_link");
    parent_link->AddChild(child_link);
    root->AddChild(parent_link);
    auto script = MakeScript("scripts/provider_sync.py", R"PY(
import gobot
import numpy as np

class Provider:
    def step(self, *, nsteps=1):
        del nsteps

    def close(self):
        pass

class Script(gobot.NodeScript):
    def _ready(self):
        self.parent_link = self.get_root().child(0)
        self.child_link = self.parent_link.child(0)
        self.session = gobot.sim.ProviderPlaySession(
            self.context,
            Provider(),
            fixed_dt=0.005,
            sync_scene=self._sync,
        ).start()

    def _sync(self):
        original_parent = self.parent_link.position.copy()
        invalid = np.asarray([
            [9.0, 9.0, 9.0, 0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ], dtype=np.float32)
        try:
            self.context._apply_link_pose_batch(
                (self.parent_link, self.child_link), invalid
            )
            raise AssertionError("invalid quaternion should reject the whole batch")
        except ValueError:
            pass
        assert np.allclose(self.parent_link.position, original_parent)

        non_finite = np.asarray(
            [[np.nan, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32
        )
        try:
            self.context._apply_link_pose_batch((self.parent_link,), non_finite)
            raise AssertionError("non-finite positions must be rejected")
        except ValueError:
            pass

        poses = np.asarray([
            [4.0, 5.0, 6.0, 0.0, 0.0, 0.0, 1.0],
            [1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0],
        ], dtype=np.float32)
        self.context._apply_link_pose_batch(
            (self.child_link, self.parent_link), poses
        )

    def _exit_tree(self):
        self.session.close()
)PY");
    root->SetScript(script);

    ASSERT_TRUE(session.Start(root, context.get())) << session.GetLastError();
    ASSERT_TRUE(simulation_server->HasExternalSession());
    ASSERT_TRUE(simulation_server->StepOnce([&](gobot::RealType fixed_delta) {
        session.NotifyPhysicsProcess(fixed_delta);
    })) << simulation_server->GetLastError();

    auto* runtime_parent = gobot::Object::PointerCastTo<gobot::Link3D>(
            session.GetRuntimeRoot()->GetChild(0));
    ASSERT_NE(runtime_parent, nullptr);
    auto* runtime_child = gobot::Object::PointerCastTo<gobot::Link3D>(
            runtime_parent->GetChild(0));
    ASSERT_NE(runtime_child, nullptr);
    EXPECT_TRUE(runtime_parent->GetGlobalPosition().isApprox(
            gobot::Vector3{1.0, 2.0, 3.0}, CMP_EPSILON));
    EXPECT_TRUE(runtime_child->GetGlobalPosition().isApprox(
            gobot::Vector3{4.0, 5.0, 6.0}, CMP_EPSILON));

    session.Stop();
    EXPECT_FALSE(simulation_server->HasActiveSession());
}

TEST_F(TestScenePlaySession, external_sync_provider_publishes_contacts_and_diagnostics_under_play_lock) {
    auto script = MakeScript("scripts/sync_provider_contacts.py", R"PY(
from types import SimpleNamespace
import numpy as np
import gobot
from gobot.rl.common.scene_utils import prepare_robot_scene

class InnerProvider:
    def __init__(self):
        self.capabilities = SimpleNamespace(name="MuJoCoWarp", device="cuda:0", graph_capture=True)
        self.num_envs = 1
        self.capacities = {"nconmax": 128}
        self.graph_captured = True
        self.controlled_joint_count = 2
        self.contacts_enabled = False
        self.step_count = 0

    def enable_contact_snapshots(self):
        self.contacts_enabled = True

    def contact_snapshot(self, environments):
        if not self.contacts_enabled:
            return None
        pairs = np.asarray(
            [[0, 0, 1, 0.2, -0.1, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 250.0, 0.0, 0.0, 0.0, 0.0]]
            if self.step_count > 0 else [],
            dtype=np.float64,
        ).reshape(-1, 16)
        return {
            "geometries": [("", "terrain", "ground"), ("G1", "left_ankle", "sole")],
            "pairs": pairs,
            "sample_dt": 0.005,
        }

class PlaybackWrapper:
    def __init__(self):
        self.env = SimpleNamespace(provider=InnerProvider())

    def step(self, *, nsteps=1):
        self.env.provider.step_count += int(nsteps)

    def reset(self):
        self.env.provider.step_count = 0

class Script(gobot.NodeScript):
    def _ready(self):
        # Verify Play Mode locks set_project_path while prepare_robot_scene(..., load_scene=False) succeeds.
        try:
            self.context.set_project_path(".")
            raise AssertionError("set_project_path must be locked during Play")
        except RuntimeError as err:
            assert "scene play session is active" in str(err)
        prepare_robot_scene(
            project_path=".",
            scene_path="res://ignored.jscn",
            robot_name="G1",
            physics_dt=0.005,
            joint_names=(),
            kp=(),
            kd=(),
            effort_limit=(),
            armature=(),
            velocity_limit=(),
            context=self.context,
            load_scene=False,
        )
        self.wrapper = PlaybackWrapper()
        self.session = gobot.sim.ProviderPlaySession(
            self.context,
            self.wrapper,
            fixed_dt=0.02,
            reset=self.wrapper.reset,
            sync_scene=lambda: None,
            close_provider=False,
        ).start()
        self.session.set_status("Running")
        self.session.sync_scene()

    def _exit_tree(self):
        self.session.close()
)PY");
    auto* robot = gobot::Object::New<gobot::Robot3D>();
    robot->SetName("G1");
    root->AddChild(robot);
    root->SetScript(script);

    ASSERT_TRUE(session.Start(root, context.get())) << session.GetLastError();
    ASSERT_TRUE(simulation_server->HasExternalSession());
    const auto& diag = simulation_server->GetExternalSessionDiagnostics();
    EXPECT_EQ(diag.provider_name, "MuJoCoWarp");
    EXPECT_EQ(diag.device, "cuda:0");
    EXPECT_EQ(diag.environment_count, 1u);
    EXPECT_EQ(diag.controlled_joint_count, 2u);
    EXPECT_EQ(diag.capacities, "{\"nconmax\":128}");
    EXPECT_EQ(diag.graph_status, "Captured");
    EXPECT_EQ(diag.status, "Running");

    auto initial_frame = simulation_server->CaptureStateFrame();
    ASSERT_TRUE(initial_frame);
    EXPECT_TRUE(initial_frame->state.contacts.empty());

    ASSERT_TRUE(simulation_server->StepOnce([&](gobot::RealType fixed_delta) {
        session.NotifyPhysicsProcess(fixed_delta);
    })) << simulation_server->GetLastError();

    auto stepped_frame = simulation_server->CaptureStateFrame();
    ASSERT_TRUE(stepped_frame);
    ASSERT_EQ(stepped_frame->state.contacts.size(), 1u);
    EXPECT_EQ(stepped_frame->state.contacts[0].robot_name, "G1");
    EXPECT_EQ(stepped_frame->state.contacts[0].link_name, "left_ankle");
    EXPECT_TRUE(stepped_frame->state.contacts[0].force.isApprox(gobot::Vector3(0.0, 0.0, 250.0)));

    ASSERT_TRUE(simulation_server->Reset()) << simulation_server->GetLastError();
    auto reset_frame = simulation_server->CaptureStateFrame();
    ASSERT_TRUE(reset_frame);
    EXPECT_TRUE(reset_frame->state.contacts.empty());

    session.Stop();
    EXPECT_FALSE(simulation_server->HasActiveSession());
    EXPECT_FALSE(simulation_server->CaptureStateFrame());
}

TEST_F(TestScenePlaySession, stop_after_scene_tree_finalize_does_not_touch_deleted_runtime_scene) {
    auto script = MakeScript("scripts/lifecycle.py", R"PY(
import gobot

class Script(gobot.NodeScript):
    def _ready(self):
        pass

    def _exit_tree(self):
        pass
)PY");
    root->SetScript(script);

    ASSERT_TRUE(session.Start(root, context.get()));
    ASSERT_NE(session.GetRuntimeTree(), nullptr);
    ASSERT_NE(session.GetRuntimeRoot(), nullptr);
    const gobot::ObjectID runtime_tree_id = session.GetRuntimeTree()->GetInstanceId();
    const gobot::ObjectID runtime_root_id = session.GetRuntimeRoot()->GetInstanceId();

    // Finalizing the editor SceneTree must leave the independent runtime SceneTree intact,
    // and stopping the session afterward must cleanly destroy the runtime tree without
    // touching the already-deleted edited scene.
    tree->Finalize();
    EXPECT_NE(session.GetRuntimeTree(), nullptr);
    EXPECT_NE(session.GetRuntimeRoot(), nullptr);

    session.Stop();
    EXPECT_FALSE(session.IsRunning());
    EXPECT_EQ(session.GetRuntimeTree(), nullptr);
    EXPECT_EQ(session.GetRuntimeRoot(), nullptr);
    EXPECT_EQ(gobot::ObjectDB::GetInstance(runtime_tree_id), nullptr);
    EXPECT_EQ(gobot::ObjectDB::GetInstance(runtime_root_id), nullptr);

    gobot::SceneTree::Delete(tree);
    tree = nullptr;
    root = nullptr;
}

TEST_F(TestScenePlaySession, node_scripts_mutate_runtime_clone_without_dirtying_edited_scene) {
    auto script = MakeScript("scripts/runtime_clone.py", R"PY(
import gobot

class Script(gobot.NodeScript):
    def _ready(self):
        self.node.name = "runtime_scripted"
        self.context.root.name = "runtime_root"
)PY");

    auto* child = gobot::Object::New<gobot::Node>();
    child->SetName("edited_scripted");
    child->SetScript(script);
    root->AddChild(child);
    const std::size_t command_version = context->GetSceneCommandVersion();

    ASSERT_TRUE(session.Start(root, context.get()));
    ASSERT_TRUE(session.IsRunning());
    ASSERT_NE(session.GetRuntimeRoot(), nullptr);
    EXPECT_NE(session.GetRuntimeRoot(), root);
    EXPECT_EQ(session.GetRuntimeRoot()->GetName(), "runtime_root");
    ASSERT_EQ(session.GetRuntimeRoot()->GetChildCount(), root->GetChildCount());
    EXPECT_EQ(session.GetRuntimeRoot()->GetChild(0)->GetName(), "runtime_scripted");

    EXPECT_EQ(root->GetName(), "EditedRoot");
    EXPECT_EQ(child->GetName(), "edited_scripted");
    EXPECT_FALSE(context->IsSceneDirty());
    EXPECT_EQ(context->GetSceneCommandVersion(), command_version);

    session.Stop();
    EXPECT_EQ(session.GetRuntimeRoot(), nullptr);
}

TEST_F(TestScenePlaySession, node_script_artifact_compile_uses_runtime_clone) {
#ifndef GOBOT_HAS_MUJOCO
    GTEST_SKIP() << "MuJoCo support is not enabled.";
#else
    auto* robot = gobot::Object::New<gobot::Robot3D>();
    robot->SetName("edited_robot");
    auto* base = gobot::Object::New<gobot::Link3D>();
    base->SetName("base");
    base->SetMass(1.0);
    base->SetInertiaDiagonal({0.01, 0.01, 0.01});
    robot->AddChild(base);
    root->AddChild(robot);

    auto script = MakeScript("scripts/runtime_artifact.py", R"PY(
import gobot

class Script(gobot.NodeScript):
    def _ready(self):
        robot = self.context.root.find("edited_robot")
        robot.name = "runtime_robot"
        artifact = self.context.compile_scene_artifact(
            gobot.PhysicsBackendType.MuJoCoCpu
        )
        result = self.context.project_path + "/scripts/runtime_artifact.txt"
        with open(result, "w", encoding="utf-8") as stream:
            stream.write(",".join(artifact["robot_names"]))
)PY");
    root->SetScript(script);

    ASSERT_TRUE(session.Start(root, context.get())) << session.GetLastError();
    EXPECT_EQ(ReadText("scripts/runtime_artifact.txt"), "runtime_robot");
    EXPECT_EQ(robot->GetName(), "edited_robot");

    gobot::PhysicsSceneArtifact edited_artifact;
    ASSERT_TRUE(context->CompileSceneArtifact(gobot::PhysicsBackendType::MuJoCoCpu,
                                              &edited_artifact))
            << context->GetLastError();
    EXPECT_EQ(edited_artifact.robot_names,
              std::vector<std::string>{"edited_robot"});
#endif
}

TEST_F(TestScenePlaySession, node_script_root_handle_uses_live_external_context) {
    auto script = MakeScript("scripts/root_lookup.py", R"PY(
import gobot
import pathlib

class Script(gobot.NodeScript):
    def _ready(self):
        root = self.get_root()
        robot = root.find("robot")
        result = pathlib.Path(self.context.project_path) / "scripts" / "root_lookup.txt"
        result.write_text(f"{root.name}:{robot.name}")
)PY");

    auto* robot = gobot::Object::New<gobot::Node>();
    robot->SetName("robot");
    root->AddChild(robot);
    root->SetScript(script);

    ASSERT_TRUE(session.Start(root, context.get())) << session.GetLastError();
    EXPECT_EQ(ReadText("scripts/root_lookup.txt"), "EditedRoot:robot");
}

TEST_F(TestScenePlaySession, node_script_debug_arrows_are_context_runtime_data) {
    auto script = MakeScript("scripts/debug_arrows.py", R"PY(
import gobot

class Script(gobot.NodeScript):
    def _ready(self):
        gobot.render.set_debug_arrows([
            gobot.render.DebugArrow(
                start=(1.0, 2.0, 3.0),
                vector=(0.5, 0.0, 0.0),
                color=(0.1, 0.2, 0.3, 1.0),
                scale=2.0,
                label="test_arrow",
            ),
            gobot.render.DebugArrow((0, 0, 0), (1, 0, 0), show_head=False),
        ])

    def _exit_tree(self):
        gobot.render.clear_debug_arrows()
)PY");

    root->SetScript(script);

    ASSERT_TRUE(session.Start(root, context.get())) << session.GetLastError();
    ASSERT_EQ(context->GetDebugArrows().size(), 2);
    EXPECT_TRUE(context->GetDebugArrows()[0].show_head);
    EXPECT_FALSE(context->GetDebugArrows()[1].show_head);
    EXPECT_EQ(context->GetDebugArrows()[0].label, "test_arrow");
    EXPECT_TRUE(context->GetDebugArrows()[0].start.isApprox(gobot::Vector3(1.0, 2.0, 3.0)));
    EXPECT_TRUE(context->GetDebugArrows()[0].vector.isApprox(gobot::Vector3(0.5, 0.0, 0.0)));
    EXPECT_FLOAT_EQ(context->GetDebugArrows()[0].color.red(), 0.1f);
    EXPECT_DOUBLE_EQ(context->GetDebugArrows()[0].scale, 2.0);

    session.Stop();
    EXPECT_TRUE(context->GetDebugArrows().empty());
    EXPECT_FALSE(context->IsSceneDirty());
}

TEST_F(TestScenePlaySession, runtime_clone_expands_scene_instance_children_for_playback) {
    auto* prefab_root = gobot::Object::New<gobot::Node3D>();
    prefab_root->SetName("RobotPrefab");
    auto* prefab_link = gobot::Object::New<gobot::Node>();
    prefab_link->SetName("RobotLink");
    prefab_root->AddChild(prefab_link);

    gobot::Ref<gobot::PackedScene> prefab = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(prefab->Pack(prefab_root));
    gobot::Object::Delete(prefab_root);

    gobot::Node* robot_instance = prefab->Instantiate();
    ASSERT_NE(robot_instance, nullptr);
    robot_instance->SetName("RobotInstance");
    robot_instance->SetSceneInstance(prefab);
    ASSERT_EQ(robot_instance->GetChildCount(), 1);
    root->AddChild(robot_instance);

    ASSERT_TRUE(session.Start(root, context.get()));
    ASSERT_NE(session.GetRuntimeRoot(), nullptr);
    ASSERT_EQ(session.GetRuntimeRoot()->GetChildCount(), 1);

    gobot::Node* runtime_robot = session.GetRuntimeRoot()->GetChild(0);
    ASSERT_NE(runtime_robot, nullptr);
    EXPECT_EQ(runtime_robot->GetName(), "RobotInstance");
    ASSERT_EQ(runtime_robot->GetChildCount(), 1);
    EXPECT_EQ(runtime_robot->GetChild(0)->GetName(), "RobotLink");
    EXPECT_FALSE(runtime_robot->GetSceneInstance().IsValid());
    EXPECT_TRUE(robot_instance->GetSceneInstance().IsValid());
}

TEST_F(TestScenePlaySession, runtime_clone_preserves_live_descendant_edits_inside_nested_instances) {
    auto* hand_prefab_root = gobot::Object::New<gobot::Node3D>();
    hand_prefab_root->SetName("HandPrefab");
    auto* finger_prefab = gobot::Object::New<gobot::Node3D>();
    finger_prefab->SetName("Finger");
    finger_prefab->SetPosition({0.0, 0.0, 0.0});
    hand_prefab_root->AddChild(finger_prefab);
    gobot::Ref<gobot::PackedScene> hand_prefab = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(hand_prefab->Pack(hand_prefab_root));
    gobot::Object::Delete(hand_prefab_root);

    auto* robot_prefab_root = gobot::Object::New<gobot::Node3D>();
    robot_prefab_root->SetName("RobotPrefab");
    gobot::Node* hand_node = hand_prefab->Instantiate();
    ASSERT_NE(hand_node, nullptr);
    hand_node->SetSceneInstance(hand_prefab);
    robot_prefab_root->AddChild(hand_node);
    gobot::Ref<gobot::PackedScene> robot_prefab = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(robot_prefab->Pack(robot_prefab_root));
    gobot::Object::Delete(robot_prefab_root);

    gobot::Node* robot_instance = robot_prefab->Instantiate();
    ASSERT_NE(robot_instance, nullptr);
    robot_instance->SetName("RobotInstance");
    robot_instance->SetSceneInstance(robot_prefab);
    root->AddChild(robot_instance);

    ASSERT_EQ(robot_instance->GetChildCount(), 1);
    gobot::Node* edited_hand = robot_instance->GetChild(0);
    ASSERT_NE(edited_hand, nullptr);
    ASSERT_EQ(edited_hand->GetChildCount(), 1);
    auto* edited_finger = gobot::Object::PointerCastTo<gobot::Node3D>(edited_hand->GetChild(0));
    ASSERT_NE(edited_finger, nullptr);
    edited_finger->SetPosition({2.0, -1.0, 0.5});

    ASSERT_TRUE(session.Start(root, context.get()));
    ASSERT_NE(session.GetRuntimeRoot(), nullptr);
    ASSERT_EQ(session.GetRuntimeRoot()->GetChildCount(), 1);

    gobot::Node* runtime_robot = session.GetRuntimeRoot()->GetChild(0);
    ASSERT_NE(runtime_robot, nullptr);
    ASSERT_EQ(runtime_robot->GetChildCount(), 1);
    gobot::Node* runtime_hand = runtime_robot->GetChild(0);
    ASSERT_NE(runtime_hand, nullptr);
    ASSERT_EQ(runtime_hand->GetChildCount(), 1);
    auto* runtime_finger = gobot::Object::PointerCastTo<gobot::Node3D>(runtime_hand->GetChild(0));
    ASSERT_NE(runtime_finger, nullptr);
    EXPECT_TRUE(runtime_finger->GetPosition().isApprox(gobot::Vector3(2.0, -1.0, 0.5), CMP_EPSILON));
    EXPECT_FALSE(runtime_robot->GetSceneInstance().IsValid());
    EXPECT_FALSE(runtime_hand->GetSceneInstance().IsValid());

    session.Stop();
    EXPECT_EQ(robot_instance->GetSceneInstance().Get(), robot_prefab.Get());
    EXPECT_EQ(edited_hand->GetSceneInstance().Get(), hand_prefab.Get());
}

TEST_F(TestScenePlaySession, runtime_clone_preserves_motion_robot_joint_positions) {
    auto* robot = gobot::Object::New<gobot::Robot3D>();
    robot->SetName("cartpole");
    auto* rail = gobot::Object::New<gobot::Link3D>();
    rail->SetName("rail");
    rail->SetRole(gobot::LinkRole::VirtualRoot);
    auto* slider = gobot::Object::New<gobot::Joint3D>();
    slider->SetName("slider");
    slider->SetJointType(gobot::JointType::Prismatic);
    slider->SetParentLink("rail");
    slider->SetChildLink("cart");
    slider->SetLowerLimit(-2.4);
    slider->SetUpperLimit(2.4);
    slider->SetJointPosition(0.75);

    auto* cart = gobot::Object::New<gobot::Link3D>();
    cart->SetName("cart");

    root->AddChild(robot);
    robot->AddChild(rail);
    rail->AddChild(slider);
    slider->AddChild(cart);
    robot->SetMode(gobot::RobotMode::Motion);

    ASSERT_TRUE(session.Start(root, context.get()));
    ASSERT_NE(session.GetRuntimeRoot(), nullptr);
    auto* runtime_robot = gobot::Object::PointerCastTo<gobot::Robot3D>(
            session.GetRuntimeRoot()->GetChild(0));
    ASSERT_NE(runtime_robot, nullptr);
    ASSERT_EQ(runtime_robot->GetChildCount(), 1);
    auto* runtime_rail = runtime_robot->GetChild(0);
    ASSERT_NE(runtime_rail, nullptr);
    ASSERT_EQ(runtime_rail->GetChildCount(), 1);
    auto* runtime_slider = gobot::Object::PointerCastTo<gobot::Joint3D>(
            runtime_rail->GetChild(0));
    ASSERT_NE(runtime_slider, nullptr);
    EXPECT_DOUBLE_EQ(runtime_slider->GetJointPosition(), 0.75);
}

TEST_F(TestScenePlaySession, python_script_sync_refreshes_attached_script_source) {
    auto script = MakeScript("scripts/reload.py", R"PY(
import gobot

class Script(gobot.NodeScript):
    def _ready(self):
        self.node.name = "old"
)PY");
    root->SetScript(script);

    const std::string updated_source = R"PY(
import gobot

class Script(gobot.NodeScript):
    def _ready(self):
        self.node.name = "new"
)PY";
    {
        std::ofstream stream(project_path / "scripts" / "reload.py", std::ios::out | std::ios::trunc);
        stream << updated_source;
    }

    gobot::SyncPythonScriptResourceSource("res://scripts/reload.py", updated_source, root);
    EXPECT_EQ(script->GetSourceCode(), updated_source);
}

TEST_F(TestScenePlaySession, node_script_stdout_is_returned_from_notifications) {
    auto script = MakeScript("scripts/prints.py", R"PY(
import gobot

class Script(gobot.NodeScript):
    def _ready(self):
        print("_ready")

    def _process(self, delta):
        print("_process")
)PY");

    auto* child = gobot::Object::New<gobot::Node>();
    child->SetName("scripted");
    root->AddChild(child);

    gobot::python::PythonScriptRunner::SetSceneScriptContext(context.get());
    gobot::python::PythonScriptRunner::SetSceneScriptRoot(root, context->GetSceneEpoch());
    gobot::python::PythonExecutionResult attach =
            gobot::python::PythonScriptRunner::AttachSceneScript(child, script);
    ASSERT_TRUE(attach.ok) << attach.error;

    std::vector<std::string> streamed_output;
    gobot::python::PythonExecutionResult ready =
            gobot::python::PythonScriptRunner::NotifySceneScript(child,
                                                                 gobot::NotificationType::Ready,
                                                                 0.0,
                                                                 [&](const std::string& message,
                                                                     bool is_stderr) {
                                                                     EXPECT_FALSE(is_stderr);
                                                                     streamed_output.push_back(message);
                                                                 });
    EXPECT_TRUE(ready.ok) << ready.error;
    EXPECT_NE(ready.output.find("_ready"), std::string::npos);
    ASSERT_EQ(streamed_output.size(), 1);
    EXPECT_NE(streamed_output[0].find("_ready"), std::string::npos);

    gobot::python::PythonExecutionResult process =
            gobot::python::PythonScriptRunner::NotifySceneScript(
                    child,
                    gobot::NotificationType::Process,
                    0.0,
                    [](const std::string&, bool) { throw std::runtime_error("callback failed"); });
    EXPECT_TRUE(process.ok) << process.error;
    EXPECT_NE(process.output.find("_process"), std::string::npos);

    gobot::python::PythonScriptRunner::DetachSceneScript(child);
}

TEST_F(TestScenePlaySession, node_script_output_streams_through_session_callback) {
    auto script = MakeScript("scripts/streamed_output.py", R"PY(
import sys

import gobot

class Script(gobot.NodeScript):
    def _ready(self):
        print("initializing provider", flush=True)
        print("diagnostic warning", file=sys.stderr, flush=True)
)PY");
    root->SetScript(script);

    std::vector<std::pair<std::string, bool>> messages;
    session.SetScriptOutputCallback(
            [&](const std::string& message, bool is_stderr, const std::string&) {
                messages.emplace_back(message, is_stderr);
            });

    ASSERT_TRUE(session.Start(root, context.get())) << session.GetLastError();
    ASSERT_EQ(messages.size(), 2);
    EXPECT_NE(messages[0].first.find("initializing provider"), std::string::npos);
    EXPECT_FALSE(messages[0].second);
    EXPECT_NE(messages[1].first.find("diagnostic warning"), std::string::npos);
    EXPECT_TRUE(messages[1].second);
}

TEST_F(TestScenePlaySession, p12_play_session_applies_authored_overrides_without_mutating_edited_instance) {
    using namespace gobot;

    auto* robot_src = Object::New<Robot3D>();
    robot_src->SetName("G1");
    auto* pelvis = Object::New<Node3D>();
    pelvis->SetName("pelvis");
    robot_src->AddChild(pelvis);
    auto* knee_src = Object::New<Joint3D>();
    knee_src->SetName("left_knee_joint");
    knee_src->SetJointType(JointType::Revolute);
    knee_src->SetLowerLimit(-2.0);
    knee_src->SetUpperLimit(2.0);
    knee_src->SetJointPosition(0.0);
    knee_src->SetDriveStiffness(100.0);
    pelvis->AddChild(knee_src);

    auto robot_asset = MakeRef<PackedScene>();
    ASSERT_TRUE(robot_asset->Pack(robot_src));
    Object::Delete(robot_src);

    Node* edited_robot = robot_asset->Instantiate();
    ASSERT_NE(edited_robot, nullptr);
    edited_robot->SetName("Robot_A");
    edited_robot->SetSceneInstance(robot_asset);
    root->AddChild(edited_robot);

    const NodePath knee_path("pelvis/left_knee_joint");
    ASSERT_TRUE(edited_robot->SetPropertyOverride(NodePath("."), "position", Vector3(2.0, 0.0, 0.0)));
    ASSERT_TRUE(edited_robot->SetPropertyOverride(knee_path, "drive_stiffness", 80.0));
    ASSERT_TRUE(edited_robot->SetPropertyOverride(knee_path, "joint_position", 0.5));
    context->MarkSceneClean();
    ASSERT_FALSE(context->IsSceneDirty());

    ASSERT_TRUE(session.Start(root, context.get())) << session.GetLastError();
    Node* runtime_root = session.GetRuntimeRoot();
    ASSERT_NE(runtime_root, nullptr);
    ASSERT_NE(runtime_root, root);

    auto* runtime_robot = Object::PointerCastTo<Node3D>(runtime_root->GetNodeOrNull(NodePath("Robot_A")));
    ASSERT_NE(runtime_robot, nullptr);
    EXPECT_FALSE(runtime_robot->GetSceneInstance().IsValid());
    EXPECT_TRUE(runtime_robot->GetPosition().isApprox(Vector3(2.0, 0.0, 0.0), CMP_EPSILON));

    auto* runtime_knee = Object::PointerCastTo<Joint3D>(runtime_robot->GetNodeOrNull(knee_path));
    ASSERT_NE(runtime_knee, nullptr);
    EXPECT_DOUBLE_EQ(runtime_knee->GetDriveStiffness(), 80.0);
    EXPECT_DOUBLE_EQ(runtime_knee->GetJointPosition(), 0.5);

    // Mutate runtime clone during Play Mode.
    runtime_knee->SetDriveStiffness(12.0);
    runtime_knee->SetJointPosition(-0.25);

    session.Stop();

    // Edited scene preserves its scene_instance, authored overrides, values, and clean dirty state.
    EXPECT_EQ(edited_robot->GetSceneInstance().Get(), robot_asset.Get());
    EXPECT_EQ(edited_robot->GetPropertyOverrides().size(), 3u);
    EXPECT_TRUE(edited_robot->HasPropertyOverride(NodePath("."), "position"));
    EXPECT_TRUE(edited_robot->HasPropertyOverride(knee_path, "drive_stiffness"));
    EXPECT_TRUE(edited_robot->HasPropertyOverride(knee_path, "joint_position"));
    auto* edited_knee = Object::PointerCastTo<Joint3D>(edited_robot->GetNodeOrNull(knee_path));
    ASSERT_NE(edited_knee, nullptr);
    EXPECT_DOUBLE_EQ(edited_knee->GetDriveStiffness(), 80.0);
    EXPECT_DOUBLE_EQ(edited_knee->GetJointPosition(), 0.5);
    EXPECT_FALSE(context->IsSceneDirty());
}

TEST_F(TestScenePlaySession, p12f_play_mode_script_transforms_and_motion_mode_clone_fidelity) {
    using namespace gobot;

    auto script = MakeScript("scripts/move_runtime_transform.py", R"PY(
import gobot

class Script(gobot.NodeScript):
    def _ready(self):
        self.node.set_transform([4.0, 5.0, 6.0], [1.0, 0.0, 0.0, 0.0])
        child = self.node.find("MoverChild")
        if child is not None:
            child.set_global_transform([10.0, 5.0, 6.0], [1.0, 0.0, 0.0, 0.0])
)PY");

    auto* mover = Object::New<Node3D>();
    mover->SetName("Mover");
    mover->SetScript(script);
    auto* mover_child = Object::New<Node3D>();
    mover_child->SetName("MoverChild");
    mover->AddChild(mover_child);
    root->AddChild(mover);

    // Motion-mode robot instance with overridden joint_position.
    auto* bot_src = Object::New<Robot3D>();
    bot_src->SetName("SliderBot");
    auto* slider_src = Object::New<Joint3D>();
    slider_src->SetName("Slider");
    slider_src->SetJointType(JointType::Prismatic);
    slider_src->SetAxis(Vector3(1.0, 0.0, 0.0));
    slider_src->SetLowerLimit(0.0);
    slider_src->SetUpperLimit(10.0);
    bot_src->AddChild(slider_src);
    auto* link_src = Object::New<Node3D>();
    link_src->SetName("Link");
    slider_src->AddChild(link_src);
    auto bot_asset = MakeRef<PackedScene>();
    ASSERT_TRUE(bot_asset->Pack(bot_src));
    Object::Delete(bot_src);

    Node* edited_bot = bot_asset->Instantiate();
    ASSERT_NE(edited_bot, nullptr);
    edited_bot->SetSceneInstance(bot_asset);
    root->AddChild(edited_bot);
    ASSERT_TRUE(edited_bot->SetPropertyOverride(NodePath("."), "mode", RobotMode::Motion));
    ASSERT_TRUE(edited_bot->SetPropertyOverride(NodePath("Slider"), "joint_position", 2.0));

    context->MarkSceneClean();
    ASSERT_FALSE(context->IsSceneDirty());
    ASSERT_FALSE(context->CanUndoSceneCommand());

    ASSERT_TRUE(session.Start(root, context.get())) << session.GetLastError();
    Node* runtime_root = session.GetRuntimeRoot();
    ASSERT_NE(runtime_root, nullptr);

    auto* runtime_mover = Object::PointerCastTo<Node3D>(runtime_root->GetNodeOrNull(NodePath("Mover")));
    auto* runtime_child = Object::PointerCastTo<Node3D>(runtime_root->GetNodeOrNull(NodePath("Mover/MoverChild")));
    ASSERT_NE(runtime_mover, nullptr);
    ASSERT_NE(runtime_child, nullptr);
    EXPECT_TRUE(runtime_mover->GetPosition().isApprox(Vector3(4.0, 5.0, 6.0), 1.0e-5));
    EXPECT_TRUE(runtime_child->GetPosition().isApprox(Vector3(6.0, 0.0, 0.0), 1.0e-5));

    auto* runtime_link = Object::PointerCastTo<Node3D>(runtime_root->GetNodeOrNull(NodePath("SliderBot/Slider/Link")));
    ASSERT_NE(runtime_link, nullptr);
    EXPECT_NEAR(runtime_link->GetPosition().x(), 2.0, 1.0e-5);

    session.Stop();

    // Edited scene transforms and undo stack must be untouched by Play Mode script calls.
    EXPECT_TRUE(mover->GetPosition().isApprox(Vector3::Zero(), 1.0e-6));
    EXPECT_TRUE(mover_child->GetPosition().isApprox(Vector3::Zero(), 1.0e-6));
    EXPECT_FALSE(context->IsSceneDirty());
    EXPECT_FALSE(context->CanUndoSceneCommand());
}

TEST_F(TestScenePlaySession, p13c_play_mode_isolates_mutable_resources_and_preserves_shared_multisurface_mesh) {
    using namespace gobot;

    // Shared multi-surface ArrayMesh with two distinct per-surface materials.
    auto shared_tex = MakeRef<Texture2D>();
    auto mat_red = MakeRef<PBRMaterial3D>();
    mat_red->SetAlbedo(Color(1.0f, 0.0f, 0.0f, 1.0f));
    mat_red->SetAlbedoTexture(shared_tex);
    auto mat_blue = MakeRef<PBRMaterial3D>();
    mat_blue->SetAlbedo(Color(0.0f, 0.0f, 1.0f, 1.0f));

    auto shared_multi_mesh = MakeRef<ArrayMesh>();
    MeshSurfaceData surface0;
    surface0.vertices = {{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}};
    surface0.indices = {0, 1, 2};
    surface0.material = mat_red;
    MeshSurfaceData surface1;
    surface1.vertices = {{0.0, 0.0, 1.0}, {1.0, 0.0, 1.0}, {0.0, 1.0, 1.0}};
    surface1.indices = {0, 1, 2};
    surface1.material = mat_blue;
    shared_multi_mesh->SetSurfaces({surface0, surface1});

    // Geometry-only mesh (no initial materials) must still isolate runtime mesh wrapper while sharing CPU/GPU storage.
    auto shared_geom_only = MakeRef<ArrayMesh>();
    MeshSurfaceData geom_surface;
    geom_surface.vertices = {{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}};
    geom_surface.indices = {0, 1, 2};
    shared_geom_only->SetSurfaces({geom_surface});

    // Material-less PrimitiveMesh must also isolate runtime wrapper while sharing CPU/GPU storage.
    auto shared_plain_box = MakeRef<BoxMesh>();

    // Shared PrimitiveMesh with a mutable mesh material.
    auto shared_box = MakeRef<BoxMesh>();
    auto box_mat = MakeRef<PBRMaterial3D>();
    box_mat->SetAlbedo(Color(0.8f, 0.2f, 0.1f, 1.0f));
    shared_box->SetMaterial(box_mat);

    // Shared ConvexMeshShape3D and TriangleMeshShape3D wrapping a shared collision ArrayMesh.
    auto shared_collider_mesh = MakeRef<ArrayMesh>();
    MeshSurfaceData collider_surface;
    collider_surface.vertices = {{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
    collider_surface.indices = {0, 1, 2, 0, 1, 3, 1, 2, 3, 2, 0, 3};
    shared_collider_mesh->SetSurfaces({collider_surface});
    auto shared_convex_shape = MakeRef<ConvexMeshShape3D>();
    shared_convex_shape->SetMesh(shared_collider_mesh);
    auto shared_tri_shape = MakeRef<TriangleMeshShape3D>();
    shared_tri_shape->SetMesh(shared_collider_mesh);

    // Shared node-level material and shared JointActuatorConfig.
    auto shared_override_mat = MakeRef<PBRMaterial3D>();
    shared_override_mat->SetAlbedo(Color(0.5f, 0.5f, 0.5f, 1.0f));
    auto shared_actuator = MakeRef<JointActuatorConfig>();
    shared_actuator->SetStrengthScale(1.0);
    shared_actuator->SetCommandDelaySteps(2);

    auto* src_robot = Object::New<Robot3D>();
    src_robot->SetName("Bot");
    auto* src_knee = Object::New<Joint3D>();
    src_knee->SetName("Knee");
    src_knee->SetActuatorConfig(shared_actuator);
    src_robot->AddChild(src_knee);

    auto* src_multi_visual = Object::New<MeshInstance3D>();
    src_multi_visual->SetName("MultiSurfaceVisual");
    src_multi_visual->SetMesh(shared_multi_mesh);
    // Deliberately leave node-level material null so per-surface red/blue materials are active.
    src_robot->AddChild(src_multi_visual);

    auto* src_geom_visual = Object::New<MeshInstance3D>();
    src_geom_visual->SetName("GeomOnlyVisual");
    src_geom_visual->SetMesh(shared_geom_only);
    src_robot->AddChild(src_geom_visual);

    auto* src_plain_box_visual = Object::New<MeshInstance3D>();
    src_plain_box_visual->SetName("PlainBoxVisual");
    src_plain_box_visual->SetMesh(shared_plain_box);
    src_robot->AddChild(src_plain_box_visual);

    auto* src_box_visual = Object::New<MeshInstance3D>();
    src_box_visual->SetName("BoxVisual");
    src_box_visual->SetMesh(shared_box);
    src_robot->AddChild(src_box_visual);

    auto* src_shared_mat_visual = Object::New<MeshInstance3D>();
    src_shared_mat_visual->SetName("SharedMatVisual");
    src_shared_mat_visual->SetMesh(shared_multi_mesh);
    src_shared_mat_visual->SetMaterial(shared_override_mat);
    src_robot->AddChild(src_shared_mat_visual);

    auto* src_convex_col = Object::New<CollisionShape3D>();
    src_convex_col->SetName("ConvexCollider");
    src_convex_col->SetShape(shared_convex_shape);
    src_robot->AddChild(src_convex_col);

    auto* src_tri_col = Object::New<CollisionShape3D>();
    src_tri_col->SetName("TriCollider");
    src_tri_col->SetShape(shared_tri_shape);
    src_robot->AddChild(src_tri_col);

    auto robot_asset = MakeRef<PackedScene>();
    ASSERT_TRUE(robot_asset->Pack(src_robot));
    Object::Delete(src_robot);

    // Instantiate two robots sharing the exact same multi-surface mesh, node material, and actuator config.
    Node* edited_a = robot_asset->Instantiate();
    Node* edited_b = robot_asset->Instantiate();
    ASSERT_NE(edited_a, nullptr);
    ASSERT_NE(edited_b, nullptr);
    edited_a->SetName("Robot_A");
    edited_b->SetName("Robot_B");
    edited_a->SetSceneInstance(robot_asset);
    edited_b->SetSceneInstance(robot_asset);
    root->AddChild(edited_a);
    root->AddChild(edited_b);

    context->MarkSceneClean();
    ASSERT_FALSE(context->IsSceneDirty());

    ASSERT_TRUE(session.Start(root, context.get())) << session.GetLastError();
    Node* runtime_root = session.GetRuntimeRoot();
    ASSERT_NE(runtime_root, nullptr);

    auto* rt_a_multi = Object::PointerCastTo<MeshInstance3D>(
            runtime_root->GetNodeOrNull(NodePath("Robot_A/MultiSurfaceVisual")));
    auto* rt_b_multi = Object::PointerCastTo<MeshInstance3D>(
            runtime_root->GetNodeOrNull(NodePath("Robot_B/MultiSurfaceVisual")));
    auto* rt_a_geom = Object::PointerCastTo<MeshInstance3D>(
            runtime_root->GetNodeOrNull(NodePath("Robot_A/GeomOnlyVisual")));
    auto* rt_b_geom = Object::PointerCastTo<MeshInstance3D>(
            runtime_root->GetNodeOrNull(NodePath("Robot_B/GeomOnlyVisual")));
    auto* rt_a_plain_box = Object::PointerCastTo<MeshInstance3D>(
            runtime_root->GetNodeOrNull(NodePath("Robot_A/PlainBoxVisual")));
    auto* rt_b_plain_box = Object::PointerCastTo<MeshInstance3D>(
            runtime_root->GetNodeOrNull(NodePath("Robot_B/PlainBoxVisual")));
    auto* rt_a_box = Object::PointerCastTo<MeshInstance3D>(
            runtime_root->GetNodeOrNull(NodePath("Robot_A/BoxVisual")));
    auto* rt_b_box = Object::PointerCastTo<MeshInstance3D>(
            runtime_root->GetNodeOrNull(NodePath("Robot_B/BoxVisual")));
    auto* rt_a_shared = Object::PointerCastTo<MeshInstance3D>(
            runtime_root->GetNodeOrNull(NodePath("Robot_A/SharedMatVisual")));
    auto* rt_b_shared = Object::PointerCastTo<MeshInstance3D>(
            runtime_root->GetNodeOrNull(NodePath("Robot_B/SharedMatVisual")));
    auto* rt_a_knee = Object::PointerCastTo<Joint3D>(
            runtime_root->GetNodeOrNull(NodePath("Robot_A/Knee")));
    auto* rt_b_knee = Object::PointerCastTo<Joint3D>(
            runtime_root->GetNodeOrNull(NodePath("Robot_B/Knee")));
    auto* rt_a_convex_col = Object::PointerCastTo<CollisionShape3D>(
            runtime_root->GetNodeOrNull(NodePath("Robot_A/ConvexCollider")));
    auto* rt_b_convex_col = Object::PointerCastTo<CollisionShape3D>(
            runtime_root->GetNodeOrNull(NodePath("Robot_B/ConvexCollider")));
    auto* rt_a_tri_col = Object::PointerCastTo<CollisionShape3D>(
            runtime_root->GetNodeOrNull(NodePath("Robot_A/TriCollider")));
    auto* rt_b_tri_col = Object::PointerCastTo<CollisionShape3D>(
            runtime_root->GetNodeOrNull(NodePath("Robot_B/TriCollider")));
    ASSERT_NE(rt_a_multi, nullptr);
    ASSERT_NE(rt_b_multi, nullptr);
    ASSERT_NE(rt_a_geom, nullptr);
    ASSERT_NE(rt_b_geom, nullptr);
    ASSERT_NE(rt_a_plain_box, nullptr);
    ASSERT_NE(rt_b_plain_box, nullptr);
    ASSERT_NE(rt_a_box, nullptr);
    ASSERT_NE(rt_b_box, nullptr);
    ASSERT_NE(rt_a_shared, nullptr);
    ASSERT_NE(rt_b_shared, nullptr);
    ASSERT_NE(rt_a_knee, nullptr);
    ASSERT_NE(rt_b_knee, nullptr);
    ASSERT_NE(rt_a_convex_col, nullptr);
    ASSERT_NE(rt_b_convex_col, nullptr);
    ASSERT_NE(rt_a_tri_col, nullptr);
    ASSERT_NE(rt_b_tri_col, nullptr);

    // Initially material-less ArrayMesh and PrimitiveMesh get lightweight isolated wrappers
    // sharing immutable MeshGeometry (single shared_ptr) and GPU cache IDs.
    EXPECT_NE(rt_a_geom->GetMesh().Get(), shared_geom_only.Get());
    EXPECT_NE(rt_b_geom->GetMesh().Get(), shared_geom_only.Get());
    EXPECT_NE(rt_a_geom->GetMesh().Get(), rt_b_geom->GetMesh().Get());
    EXPECT_EQ(rt_a_geom->GetMesh()->GetGeometryCacheId(), shared_geom_only->GetGeometryCacheId());
    EXPECT_EQ(rt_b_geom->GetMesh()->GetGeometryCacheId(), shared_geom_only->GetGeometryCacheId());
    EXPECT_EQ(rt_a_geom->GetMesh()->GetGeometry(), shared_geom_only->GetGeometry());
    EXPECT_EQ(rt_b_geom->GetMesh()->GetGeometry(), shared_geom_only->GetGeometry());

    // Assigning mesh_material on runtime Robot_A must not leak to Robot_B or the edited asset,
    // and must keep immutable MeshGeometry and GPU cache ID shared.
    auto rt_assigned_mat = MakeRef<PBRMaterial3D>();
    rt_assigned_mat->SetAlbedo(Color(0.2f, 0.9f, 0.3f, 1.0f));
    rt_a_geom->SetMeshMaterial(rt_assigned_mat);
    EXPECT_EQ(rt_a_geom->GetMeshMaterial().Get(), rt_assigned_mat.Get());
    EXPECT_FALSE(rt_b_geom->GetMeshMaterial().IsValid());
    EXPECT_FALSE(shared_geom_only->GetMaterial().IsValid());
    EXPECT_EQ(rt_a_geom->GetMesh()->GetGeometryCacheId(), shared_geom_only->GetGeometryCacheId());
    EXPECT_EQ(rt_a_geom->GetMesh()->GetGeometry(), shared_geom_only->GetGeometry());

    EXPECT_NE(rt_a_plain_box->GetMesh().Get(), shared_plain_box.Get());
    EXPECT_NE(rt_a_plain_box->GetMesh().Get(), rt_b_plain_box->GetMesh().Get());
    EXPECT_EQ(rt_a_plain_box->GetMesh()->GetGeometryCacheId(), shared_plain_box->GetGeometryCacheId());
    EXPECT_EQ(rt_a_plain_box->GetMesh()->GetGeometry(), shared_plain_box->GetGeometry());
    rt_a_plain_box->SetMeshMaterial(rt_assigned_mat);
    EXPECT_EQ(rt_a_plain_box->GetMeshMaterial().Get(), rt_assigned_mat.Get());
    EXPECT_FALSE(rt_b_plain_box->GetMeshMaterial().IsValid());
    EXPECT_FALSE(shared_plain_box->GetMaterial().IsValid());
    EXPECT_EQ(rt_a_plain_box->GetMesh()->GetGeometry(), shared_plain_box->GetGeometry());

    // Multi-surface mesh shares both GPU cache ID and immutable MeshGeometry while isolating
    // mutable per-surface materials and keeping heavy textures shared.
    EXPECT_EQ(rt_a_multi->GetMesh()->GetGeometryCacheId(), shared_multi_mesh->GetGeometryCacheId());
    EXPECT_EQ(rt_b_multi->GetMesh()->GetGeometryCacheId(), shared_multi_mesh->GetGeometryCacheId());
    const auto rt_a_geom_snap = rt_a_multi->GetMesh()->GetGeometry();
    const auto rt_b_geom_snap = rt_b_multi->GetMesh()->GetGeometry();
    const auto shared_multi_geom_snap = shared_multi_mesh->GetGeometry();
    ASSERT_NE(rt_a_geom_snap, nullptr);
    ASSERT_NE(rt_b_geom_snap, nullptr);
    ASSERT_NE(shared_multi_geom_snap, nullptr);
    EXPECT_EQ(rt_a_geom_snap, shared_multi_geom_snap);
    EXPECT_EQ(rt_b_geom_snap, shared_multi_geom_snap);
    ASSERT_EQ(rt_a_geom_snap->surfaces.size(), 2u);
    ASSERT_EQ(rt_b_geom_snap->surfaces.size(), 2u);
    auto rt_a_surf0 = dynamic_pointer_cast<PBRMaterial3D>(rt_a_multi->GetMesh()->GetSurfaceMaterial(0));
    auto rt_a_surf1 = dynamic_pointer_cast<PBRMaterial3D>(rt_a_multi->GetMesh()->GetSurfaceMaterial(1));
    auto rt_b_surf0 = dynamic_pointer_cast<PBRMaterial3D>(rt_b_multi->GetMesh()->GetSurfaceMaterial(0));
    auto rt_b_surf1 = dynamic_pointer_cast<PBRMaterial3D>(rt_b_multi->GetMesh()->GetSurfaceMaterial(1));
    ASSERT_TRUE(rt_a_surf0.IsValid() && rt_a_surf1.IsValid());
    ASSERT_TRUE(rt_b_surf0.IsValid() && rt_b_surf1.IsValid());
    EXPECT_NE(rt_a_surf0.Get(), mat_red.Get());
    EXPECT_NE(rt_a_surf0.Get(), rt_b_surf0.Get());
    EXPECT_NE(rt_a_surf0.Get(), rt_a_surf1.Get());
    EXPECT_EQ(rt_a_surf0->GetAlbedoTexture().Get(), shared_tex.Get());
    EXPECT_FLOAT_EQ(rt_a_surf0->GetAlbedo().red(), 1.0f);
    EXPECT_FLOAT_EQ(rt_a_surf1->GetAlbedo().blue(), 1.0f);

    // Mutate Robot_A's surface[0] PBRMaterial3D IN PLACE during Play Mode.
    rt_a_surf0->SetAlbedo(Color(0.0f, 1.0f, 0.0f, 1.0f));
    EXPECT_FLOAT_EQ(rt_a_surf1->GetAlbedo().blue(), 1.0f);
    EXPECT_FLOAT_EQ(rt_b_surf0->GetAlbedo().red(), 1.0f);
    EXPECT_FLOAT_EQ(rt_b_surf1->GetAlbedo().blue(), 1.0f);
    EXPECT_FLOAT_EQ(mat_red->GetAlbedo().red(), 1.0f);

    // PrimitiveMesh (BoxMesh) shares GPU geometry cache ID while isolating in-place material mutation.
    EXPECT_EQ(rt_a_box->GetMesh()->GetGeometryCacheId(), shared_box->GetGeometryCacheId());
    EXPECT_EQ(rt_b_box->GetMesh()->GetGeometryCacheId(), shared_box->GetGeometryCacheId());
    EXPECT_EQ(rt_a_box->GetMesh()->GetGeometry(), shared_box->GetGeometry());
    auto rt_a_box_mat = dynamic_pointer_cast<PBRMaterial3D>(rt_a_box->GetMesh()->GetSurfaceMaterial(0));
    auto rt_b_box_mat = dynamic_pointer_cast<PBRMaterial3D>(rt_b_box->GetMesh()->GetSurfaceMaterial(0));
    ASSERT_TRUE(rt_a_box_mat.IsValid() && rt_b_box_mat.IsValid());
    EXPECT_NE(rt_a_box_mat.Get(), box_mat.Get());
    EXPECT_NE(rt_a_box_mat.Get(), rt_b_box_mat.Get());
    rt_a_box_mat->SetAlbedo(Color(0.0f, 0.0f, 1.0f, 1.0f));
    EXPECT_FLOAT_EQ(rt_b_box_mat->GetAlbedo().red(), 0.8f);
    EXPECT_FLOAT_EQ(box_mat->GetAlbedo().red(), 0.8f);

    // Mutable node-level resources are cloned per runtime node (isolated from sibling and edited scene).
    ASSERT_TRUE(rt_a_shared->GetMaterial().IsValid());
    ASSERT_TRUE(rt_b_shared->GetMaterial().IsValid());
    EXPECT_NE(rt_a_shared->GetMaterial().Get(), shared_override_mat.Get());
    EXPECT_NE(rt_b_shared->GetMaterial().Get(), shared_override_mat.Get());
    EXPECT_NE(rt_a_shared->GetMaterial().Get(), rt_b_shared->GetMaterial().Get());

    ASSERT_TRUE(rt_a_knee->GetActuatorConfig().IsValid());
    ASSERT_TRUE(rt_b_knee->GetActuatorConfig().IsValid());
    EXPECT_NE(rt_a_knee->GetActuatorConfig().Get(), shared_actuator.Get());
    EXPECT_NE(rt_b_knee->GetActuatorConfig().Get(), shared_actuator.Get());
    EXPECT_NE(rt_a_knee->GetActuatorConfig().Get(), rt_b_knee->GetActuatorConfig().Get());

    // Also verify replacing node-level material and mutating shared override material & actuator config.
    auto rt_green = MakeRef<PBRMaterial3D>();
    rt_green->SetAlbedo(Color(0.0f, 1.0f, 0.0f, 1.0f));
    rt_a_multi->SetMaterial(rt_green);

    auto rt_a_shared_pbr = dynamic_pointer_cast<PBRMaterial3D>(rt_a_shared->GetMaterial());
    ASSERT_TRUE(rt_a_shared_pbr.IsValid());
    rt_a_shared_pbr->SetAlbedo(Color(1.0f, 1.0f, 0.0f, 1.0f));
    rt_a_knee->GetActuatorConfig()->SetStrengthScale(0.25);

    // Collision mesh shapes (ConvexMeshShape3D & TriangleMeshShape3D) isolate both shape and nested Mesh
    // while sharing COW CPU vertices/indices until geometry mutates.
    auto rt_a_convex_shape = dynamic_pointer_cast<ConvexMeshShape3D>(rt_a_convex_col->GetShape());
    auto rt_b_convex_shape = dynamic_pointer_cast<ConvexMeshShape3D>(rt_b_convex_col->GetShape());
    auto rt_a_tri_shape = dynamic_pointer_cast<TriangleMeshShape3D>(rt_a_tri_col->GetShape());
    auto rt_b_tri_shape = dynamic_pointer_cast<TriangleMeshShape3D>(rt_b_tri_col->GetShape());
    ASSERT_TRUE(rt_a_convex_shape.IsValid() && rt_b_convex_shape.IsValid());
    ASSERT_TRUE(rt_a_tri_shape.IsValid() && rt_b_tri_shape.IsValid());
    EXPECT_NE(rt_a_convex_shape.Get(), shared_convex_shape.Get());
    EXPECT_NE(rt_a_convex_shape.Get(), rt_b_convex_shape.Get());
    EXPECT_NE(rt_a_tri_shape.Get(), shared_tri_shape.Get());
    auto rt_a_convex_mesh = dynamic_pointer_cast<ArrayMesh>(rt_a_convex_shape->GetMesh());
    auto rt_b_convex_mesh = dynamic_pointer_cast<ArrayMesh>(rt_b_convex_shape->GetMesh());
    auto rt_a_tri_mesh = dynamic_pointer_cast<ArrayMesh>(rt_a_tri_shape->GetMesh());
    auto rt_b_tri_mesh = dynamic_pointer_cast<ArrayMesh>(rt_b_tri_shape->GetMesh());
    ASSERT_TRUE(rt_a_convex_mesh.IsValid() && rt_b_convex_mesh.IsValid());
    ASSERT_TRUE(rt_a_tri_mesh.IsValid() && rt_b_tri_mesh.IsValid());
    EXPECT_NE(rt_a_convex_mesh.Get(), shared_collider_mesh.Get());
    EXPECT_NE(rt_a_convex_mesh.Get(), rt_b_convex_mesh.Get());
    EXPECT_NE(rt_a_tri_mesh.Get(), shared_collider_mesh.Get());
    EXPECT_EQ(rt_a_convex_mesh->GetGeometry(), shared_collider_mesh->GetGeometry());
    EXPECT_EQ(rt_a_tri_mesh->GetGeometry(), shared_collider_mesh->GetGeometry());
    EXPECT_TRUE(session.OwnsRuntimeResource(rt_a_convex_shape.Get()));
    EXPECT_TRUE(session.OwnsRuntimeResource(rt_a_convex_mesh.Get()));
    EXPECT_TRUE(session.OwnsRuntimeResource(rt_a_tri_shape.Get()));
    EXPECT_TRUE(session.OwnsRuntimeResource(rt_a_tri_mesh.Get()));

    // Mutating Robot_A's runtime collision meshes via SetSurfaces() must not leak to Robot_B or edited assets.
    MeshSurfaceData mutated_col_surface;
    mutated_col_surface.vertices = {{9.0, 9.0, 9.0}, {10.0, 9.0, 9.0}, {9.0, 10.0, 9.0}};
    mutated_col_surface.indices = {0, 1, 2};
    rt_a_convex_mesh->SetSurfaces({mutated_col_surface});
    rt_a_tri_mesh->SetSurfaces({mutated_col_surface});
    EXPECT_TRUE(rt_a_convex_mesh->GetGeometry()->surfaces.front().vertices[0].isApprox(
            Vector3{9.0, 9.0, 9.0}, 1.0e-5));
    EXPECT_TRUE(rt_b_convex_mesh->GetGeometry()->surfaces.front().vertices[0].isApprox(Vector3::Zero(), 1.0e-5));
    EXPECT_TRUE(rt_b_tri_mesh->GetGeometry()->surfaces.front().vertices[0].isApprox(Vector3::Zero(), 1.0e-5));
    EXPECT_TRUE(shared_collider_mesh->GetGeometry()->surfaces.front().vertices[0].isApprox(
            Vector3::Zero(), 1.0e-5));
    EXPECT_EQ(shared_collider_mesh->GetGeometry()->surfaces.front().vertices.size(), 4u);

    // Runtime Robot_B must retain its original materials, distinct multi-surface materials, and actuator config.
    EXPECT_FALSE(rt_b_multi->GetMaterial().IsValid());
    ASSERT_EQ(rt_b_multi->GetMesh()->GetSurfaceCount(), 2u);
    EXPECT_FLOAT_EQ(
            dynamic_pointer_cast<PBRMaterial3D>(rt_b_multi->GetMesh()->GetSurfaceMaterial(0))->GetAlbedo().red(),
            1.0f);
    EXPECT_FLOAT_EQ(
            dynamic_pointer_cast<PBRMaterial3D>(rt_b_multi->GetMesh()->GetSurfaceMaterial(1))->GetAlbedo().blue(),
            1.0f);

    auto rt_b_shared_pbr = dynamic_pointer_cast<PBRMaterial3D>(rt_b_shared->GetMaterial());
    ASSERT_TRUE(rt_b_shared_pbr.IsValid());
    EXPECT_FLOAT_EQ(rt_b_shared_pbr->GetAlbedo().red(), 0.5f);
    EXPECT_FLOAT_EQ(rt_b_shared_pbr->GetAlbedo().green(), 0.5f);
    EXPECT_DOUBLE_EQ(rt_b_knee->GetActuatorConfig()->GetStrengthScale(), 1.0);

    session.Stop();

    // After Stop, edited scene and shared multi-surface mesh must retain exact original materials and per-surface differences.
    auto* ed_a_multi = Object::PointerCastTo<MeshInstance3D>(edited_a->GetNodeOrNull(NodePath("MultiSurfaceVisual")));
    auto* ed_b_multi = Object::PointerCastTo<MeshInstance3D>(edited_b->GetNodeOrNull(NodePath("MultiSurfaceVisual")));
    auto* ed_a_shared = Object::PointerCastTo<MeshInstance3D>(edited_a->GetNodeOrNull(NodePath("SharedMatVisual")));
    auto* ed_a_knee = Object::PointerCastTo<Joint3D>(edited_a->GetNodeOrNull(NodePath("Knee")));
    ASSERT_NE(ed_a_multi, nullptr);
    ASSERT_NE(ed_b_multi, nullptr);
    ASSERT_NE(ed_a_shared, nullptr);
    ASSERT_NE(ed_a_knee, nullptr);

    EXPECT_FALSE(ed_a_multi->GetMaterial().IsValid());
    EXPECT_FALSE(ed_b_multi->GetMaterial().IsValid());
    const auto edited_surfaces = shared_multi_mesh->GetSurfaces();
    ASSERT_EQ(edited_surfaces.size(), 2u);
    EXPECT_EQ(edited_surfaces[0].material.Get(), mat_red.Get());
    EXPECT_EQ(edited_surfaces[1].material.Get(), mat_blue.Get());
    EXPECT_FLOAT_EQ(mat_red->GetAlbedo().red(), 1.0f);
    EXPECT_FLOAT_EQ(mat_blue->GetAlbedo().blue(), 1.0f);
    EXPECT_FLOAT_EQ(box_mat->GetAlbedo().red(), 0.8f);
    EXPECT_FALSE(shared_geom_only->GetMaterial().IsValid());
    EXPECT_FALSE(shared_geom_only->GetSurfaceMaterial(0).IsValid());
    EXPECT_EQ(shared_convex_shape->GetMesh().Get(), shared_collider_mesh.Get());
    EXPECT_EQ(shared_tri_shape->GetMesh().Get(), shared_collider_mesh.Get());
    EXPECT_EQ(shared_collider_mesh->GetGeometry()->surfaces.front().vertices.size(), 4u);
    EXPECT_TRUE(shared_collider_mesh->GetGeometry()->surfaces.front().vertices[0].isApprox(
            Vector3::Zero(), 1.0e-5));
    EXPECT_FALSE(shared_plain_box->GetMaterial().IsValid());
    EXPECT_FALSE(shared_plain_box->GetSurfaceMaterial(0).IsValid());

    EXPECT_EQ(ed_a_shared->GetMaterial().Get(), shared_override_mat.Get());
    EXPECT_FLOAT_EQ(shared_override_mat->GetAlbedo().red(), 0.5f);
    EXPECT_FLOAT_EQ(shared_override_mat->GetAlbedo().green(), 0.5f);

    EXPECT_EQ(ed_a_knee->GetActuatorConfig().Get(), shared_actuator.Get());
    EXPECT_DOUBLE_EQ(shared_actuator->GetStrengthScale(), 1.0);
    EXPECT_FALSE(context->IsSceneDirty());
}

TEST_F(TestScenePlaySession, p13c_play_script_cannot_undo_redo_or_mutate_edited_scene_context) {
    using namespace gobot;

    auto* target = Object::New<Node3D>();
    target->SetName("Target");
    root->AddChild(target);

    ASSERT_TRUE(context->ExecuteSceneCommand(
            std::make_unique<SetNodePropertyCommand>(
                    target->GetInstanceId(), "position", Vector3(5.0, 0.0, 0.0))));
    context->MarkSceneClean();
    ASSERT_FALSE(context->IsSceneDirty());
    ASSERT_TRUE(context->CanUndoSceneCommand());
    ASSERT_NEAR(target->GetPosition().x(), 5.0, 1.0e-6);
    const std::size_t command_version_before = context->GetSceneCommandVersion();

    auto script = MakeScript("scripts/try_undo_in_play.py", R"PY(
import gobot

class Script(gobot.NodeScript):
    def _check_blocked(self):
        assert gobot.undo() is False
        assert gobot.redo() is False
        assert self.context.can_undo is False
        assert self.context.can_redo is False
        assert self.context.undo() is False
        assert self.context.redo() is False
        for fn in (
            lambda: self.context.begin_transaction("blocked"),
            lambda: self.context.clear_scene(),
            lambda: self.context.load_scene("res://scene.jscn"),
            lambda: self.context.mark_scene_clean(),
        ):
            threw = False
            try:
                fn()
            except RuntimeError:
                threw = True
            assert threw, "expected RuntimeError during Play Mode"
        threw_tx = False
        try:
            with gobot.transaction("blocked"):
                pass
        except RuntimeError:
            threw_tx = True
        assert threw_tx, "expected RuntimeError from gobot.transaction during Play Mode"

    def _ready(self):
        self._check_blocked()

    def _process(self, dt):
        self._check_blocked()

    def _exit_tree(self):
        self._check_blocked()
)PY");
    target->SetScript(script);

    ASSERT_TRUE(session.Start(root, context.get())) << session.GetLastError();
    EXPECT_TRUE(context->IsScenePlayActive());
    EXPECT_FALSE(context->CanUndoSceneCommand());
    EXPECT_FALSE(context->UndoSceneCommand());
    EXPECT_FALSE(context->RedoSceneCommand());
    EXPECT_FALSE(context->BeginSceneTransaction("cpp_blocked"));
    EXPECT_FALSE(context->IsSceneDirty());
    EXPECT_NEAR(target->GetPosition().x(), 5.0, 1.0e-6);
    EXPECT_EQ(context->GetSceneCommandVersion(), command_version_before);

    session.NotifyProcess(0.016);
    EXPECT_TRUE(session.GetLastError().empty()) << session.GetLastError();
    EXPECT_FALSE(context->IsSceneDirty());
    EXPECT_NEAR(target->GetPosition().x(), 5.0, 1.0e-6);
    EXPECT_EQ(context->GetSceneCommandVersion(), command_version_before);

    session.Stop();
    EXPECT_TRUE(session.GetLastError().empty()) << session.GetLastError();
    EXPECT_FALSE(context->IsScenePlayActive());
    EXPECT_FALSE(context->IsSceneDirty());
    EXPECT_NEAR(target->GetPosition().x(), 5.0, 1.0e-6);
    EXPECT_EQ(context->GetSceneCommandVersion(), command_version_before);

    // Once Play stops, normal Undo works again and restores the edited node position.
    EXPECT_TRUE(context->CanUndoSceneCommand());
    ASSERT_TRUE(context->UndoSceneCommand());
    EXPECT_NEAR(target->GetPosition().x(), 0.0, 1.0e-6);
}

TEST_F(TestScenePlaySession, p13c_play_script_cannot_escape_runtime_tree_or_build_edited_world) {
    using namespace gobot;

    auto* editor_only = Object::New<Node3D>();
    editor_only->SetName("EditorOnly");
    tree->GetRoot()->AddChild(editor_only);

    auto* target = Object::New<Node3D>();
    target->SetName("Target");
    target->SetPosition({5.0, 0.0, 0.0});
    root->AddChild(target);

    auto* sibling = Object::New<Node3D>();
    sibling->SetName("Sibling");
    sibling->SetPosition({2.0, 0.0, 0.0});
    root->AddChild(sibling);

    const std::uint64_t edited_target_id = static_cast<std::uint64_t>(target->GetInstanceId());
    const std::uint64_t editor_only_id = static_cast<std::uint64_t>(editor_only->GetInstanceId());
    const std::string script_source =
            "import gobot\n"
            "\n"
            "EDITED_TARGET_ID = " + std::to_string(edited_target_id) + "\n"
            "EDITOR_ONLY_ID = " + std::to_string(editor_only_id) + "\n"
            "\n"
            "class Script(gobot.NodeScript):\n"
            "    def _assert_sealed(self):\n"
            "        assert self.get_root().parent is None\n"
            "        for bad_path in (\n"
            "            '../..',\n"
            "            '../../..',\n"
            "            '../../EditorOnly',\n"
            "            '/root/EditorOnly',\n"
            "            '/root',\n"
            "        ):\n"
            "            assert self.node.find(bad_path) is None, bad_path\n"
            "        for bad_root_path in (\n"
            "            '..',\n"
            "            '../..',\n"
            "            '../EditorOnly',\n"
            "            '/root/EditorOnly',\n"
            "            '/root',\n"
            "        ):\n"
            "            assert self.get_root().find(bad_root_path) is None, bad_root_path\n"
            "        # Absolute path /root/EditedRoot/Target now resolves strictly inside the isolated\n"
            "        # runtime SceneTree (never to the edited scene's Target).\n"
            "        rt_abs = self.node.find('/root/EditedRoot/Target')\n"
            "        assert rt_abs is not None and rt_abs.id != EDITED_TARGET_ID\n"
            "        rt_root_abs = self.get_root().find('/root/EditedRoot/Target')\n"
            "        assert rt_root_abs is not None and rt_root_abs.id == rt_abs.id\n"
            "        assert self.get_node('/../../EditorOnly') is None\n"
            "        assert gobot._node_from_id(EDITED_TARGET_ID) is None\n"
            "        assert gobot._node_from_id(EDITOR_ONLY_ID) is None\n"
            "        removed_root = False\n"
            "        try:\n"
            "            self.get_root().remove(delete=True)\n"
            "        except ValueError:\n"
            "            removed_root = True\n"
            "        assert removed_root, 'must not remove play runtime root'\n"
            "        prev_backend = self.context.backend_type\n"
            "        for fn in (\n"
            "            lambda: self.context.build_world(gobot.PhysicsBackendType.MuJoCoCpu),\n"
            "            lambda: self.context.rebuild_world(),\n"
            "            lambda: self.context.clear_world(),\n"
            "            lambda: self.context.set_project_path('/tmp'),\n"
            "            lambda: self.context.configure_batch_world(2),\n"
            "        ):\n"
            "            threw = False\n"
            "            try:\n"
            "                fn()\n"
            "            except RuntimeError:\n"
            "                threw = True\n"
            "            assert threw, 'expected RuntimeError for world/context mutation during Play'\n"
            "        assert self.context.backend_type == prev_backend\n"
            "\n"
            "    def _ready(self):\n"
            "        self._assert_sealed()\n"
            "        runtime_sibling = self.node.find('../Sibling')\n"
            "        assert runtime_sibling is not None\n"
            "        runtime_sibling.position = (99.0, 0.0, 0.0)\n"
            "\n"
            "    def _process(self, dt):\n"
            "        del dt\n"
            "        self._assert_sealed()\n"
            "\n"
            "    def _exit_tree(self):\n"
            "        self._assert_sealed()\n";

    auto script = MakeScript("scripts/escape_probe.py", script_source);
    target->SetScript(script);

    ASSERT_TRUE(session.Start(root, context.get())) << session.GetLastError();
    EXPECT_TRUE(session.GetLastError().empty()) << session.GetLastError();
    EXPECT_FALSE(context->BuildWorld());
    EXPECT_FALSE(context->RebuildWorld());
    EXPECT_FALSE(simulation_server->HasWorld());
    EXPECT_EQ(simulation_server->GetSceneRoot(), nullptr);

    // Runtime clone sibling was updated, edited scene remains completely untouched.
    auto* runtime_sibling = Object::PointerCastTo<Node3D>(
            session.GetRuntimeRoot()->GetNodeOrNull(NodePath("Sibling")));
    ASSERT_NE(runtime_sibling, nullptr);
    EXPECT_NEAR(runtime_sibling->GetPosition().x(), 99.0, 1.0e-6);
    EXPECT_NEAR(sibling->GetPosition().x(), 2.0, 1.0e-6);
    EXPECT_NEAR(target->GetPosition().x(), 5.0, 1.0e-6);

    session.NotifyProcess(0.016);
    EXPECT_TRUE(session.GetLastError().empty()) << session.GetLastError();

    session.Stop();
    EXPECT_TRUE(session.GetLastError().empty()) << session.GetLastError();
    EXPECT_FALSE(context->IsScenePlayActive());
    EXPECT_FALSE(context->IsSceneDirty());
    EXPECT_FALSE(simulation_server->HasWorld());
    EXPECT_EQ(simulation_server->GetSceneRoot(), nullptr);
    EXPECT_NEAR(target->GetPosition().x(), 5.0, 1.0e-6);
    EXPECT_NEAR(sibling->GetPosition().x(), 2.0, 1.0e-6);
}

TEST_F(TestScenePlaySession, p13c_play_lock_blocks_backend_type_switch_and_preserves_existing_world) {
    using namespace gobot;

    auto* target = Object::New<Node3D>();
    target->SetName("Target");
    root->AddChild(target);

    // Build an existing physics world on the edited context before starting Play.
    ASSERT_TRUE(context->SetBackendType(PhysicsBackendType::Null));
    ASSERT_TRUE(context->BuildWorld());
    ASSERT_TRUE(context->HasWorld());
    ASSERT_EQ(context->GetBackendType(), PhysicsBackendType::Null);

    const std::string script_source =
            "import gobot\n"
            "\n"
            "class Script(gobot.NodeScript):\n"
            "    def _assert_backend_locked(self):\n"
            "        assert self.context.backend_type == gobot.PhysicsBackendType.Null\n"
            "        assert self.context.has_world is True\n"
            "        threw = False\n"
            "        try:\n"
            "            self.context.backend_type = gobot.PhysicsBackendType.MuJoCoCpu\n"
            "        except RuntimeError:\n"
            "            threw = True\n"
            "        assert threw, 'expected RuntimeError when switching backend_type during Play'\n"
            "        assert self.context.backend_type == gobot.PhysicsBackendType.Null\n"
            "        assert self.context.has_world is True\n"
            "\n"
            "    def _ready(self):\n"
            "        self._assert_backend_locked()\n"
            "\n"
            "    def _process(self, dt):\n"
            "        del dt\n"
            "        self._assert_backend_locked()\n"
            "\n"
            "    def _exit_tree(self):\n"
            "        self._assert_backend_locked()\n";

    target->SetScript(MakeScript("scripts/backend_lock_probe.py", script_source));

    ASSERT_TRUE(session.Start(root, context.get())) << session.GetLastError();
    EXPECT_TRUE(session.GetLastError().empty()) << session.GetLastError();
    EXPECT_TRUE(context->IsScenePlayActive());
    EXPECT_EQ(context->GetBackendType(), PhysicsBackendType::Null);
    EXPECT_TRUE(context->HasWorld());

    // C++ EngineContext::SetBackendType must also refuse switching while Play lock is active
    // and must NOT clear the existing physics world.
    EXPECT_FALSE(context->SetBackendType(PhysicsBackendType::MuJoCoCpu));
    EXPECT_EQ(context->GetBackendType(), PhysicsBackendType::Null);
    EXPECT_TRUE(context->HasWorld());

    session.NotifyProcess(0.016);
    EXPECT_TRUE(session.GetLastError().empty()) << session.GetLastError();
    EXPECT_EQ(context->GetBackendType(), PhysicsBackendType::Null);
    EXPECT_TRUE(context->HasWorld());

    session.Stop();
    EXPECT_TRUE(session.GetLastError().empty()) << session.GetLastError();
    EXPECT_FALSE(context->IsScenePlayActive());
    EXPECT_EQ(context->GetBackendType(), PhysicsBackendType::Null);
    EXPECT_TRUE(context->HasWorld());

    // Once Play stops, backend switching works again normally.
    EXPECT_TRUE(context->SetBackendType(PhysicsBackendType::MuJoCoCpu));
    EXPECT_EQ(context->GetBackendType(), PhysicsBackendType::MuJoCoCpu);
    EXPECT_FALSE(context->HasWorld());
}

TEST_F(TestScenePlaySession, p13c_declared_play_backend_applies_before_ready_restores_on_stop_and_keeps_lock) {
    using namespace gobot;

    // 1. A script declaring play_backend = Null runs with Null backend during Play while keeping
    //    runtime backend_type switching locked, and restores the prior backend on Stop.
    auto* target = Object::New<Node3D>();
    target->SetName("DeclarativeTarget");
    root->AddChild(target);

    const std::string ok_script = R"PY(
import gobot

class Script(gobot.NodeScript):
    play_backend = gobot.PhysicsBackendType.Null

    def _assert_declared_and_locked(self):
        assert self.context.backend_type == gobot.PhysicsBackendType.Null
        threw = False
        try:
            self.context.backend_type = gobot.PhysicsBackendType.MuJoCoCpu
        except RuntimeError:
            threw = True
        assert threw, "expected RuntimeError when switching backend_type during Play"
        assert self.context.backend_type == gobot.PhysicsBackendType.Null

    def _ready(self):
        self._assert_declared_and_locked()

    def _process(self, dt):
        del dt
        self._assert_declared_and_locked()

    def _exit_tree(self):
        self._assert_declared_and_locked()
)PY";
    target->SetScript(MakeScript("scripts/declared_null_backend.py", ok_script));

    ASSERT_TRUE(context->SetBackendType(PhysicsBackendType::MuJoCoCpu));
    ASSERT_TRUE(session.Start(root, context.get())) << session.GetLastError();
    EXPECT_TRUE(session.GetLastError().empty()) << session.GetLastError();
    EXPECT_TRUE(context->IsScenePlayActive());
    EXPECT_EQ(context->GetBackendType(), PhysicsBackendType::Null);
    EXPECT_FALSE(context->SetBackendType(PhysicsBackendType::MuJoCoCpu));
    EXPECT_EQ(context->GetBackendType(), PhysicsBackendType::Null);

    session.NotifyProcess(0.016);
    EXPECT_TRUE(session.GetLastError().empty()) << session.GetLastError();

    session.Stop();
    EXPECT_FALSE(context->IsScenePlayActive());
    EXPECT_EQ(context->GetBackendType(), PhysicsBackendType::MuJoCoCpu);

    // 2. If _ready() fails after applying a declared backend, Stop/cleanup restores the previous backend.
    const std::string fail_ready_script = R"PY(
import gobot

class Script(gobot.NodeScript):
    play_backend = gobot.PhysicsBackendType.Null

    def _ready(self):
        assert self.context.backend_type == gobot.PhysicsBackendType.Null
        raise RuntimeError("ready failed after declared backend")
)PY";
    target->SetScript(MakeScript("scripts/declared_fail_ready.py", fail_ready_script));
    EXPECT_FALSE(session.Start(root, context.get()));
    EXPECT_FALSE(context->IsScenePlayActive());
    EXPECT_EQ(context->GetBackendType(), PhysicsBackendType::MuJoCoCpu);

    // 3. Invalid play_backend attribute fails Start cleanly without changing backend or leaking lock.
    const std::string bad_attr_script = R"PY(
import gobot

class Script(gobot.NodeScript):
    play_backend = "Null"
)PY";
    target->SetScript(MakeScript("scripts/declared_bad_attr.py", bad_attr_script));
    EXPECT_FALSE(session.Start(root, context.get()));
    EXPECT_NE(session.GetLastError().find("play_backend"), std::string::npos);
    EXPECT_FALSE(context->IsScenePlayActive());
    EXPECT_EQ(context->GetBackendType(), PhysicsBackendType::MuJoCoCpu);

    // 4. Conflicting play_backend declarations across sibling scripts fail Start cleanly.
    auto* conflict = Object::New<Node3D>();
    conflict->SetName("ConflictTarget");
    root->AddChild(conflict);
    target->SetScript(MakeScript("scripts/declared_conflict_a.py", R"PY(
import gobot

class Script(gobot.NodeScript):
    play_backend = gobot.PhysicsBackendType.Null
)PY"));
    conflict->SetScript(MakeScript("scripts/declared_conflict_b.py", R"PY(
import gobot

class Script(gobot.NodeScript):
    play_backend = gobot.PhysicsBackendType.MuJoCoCpu
)PY"));
    EXPECT_FALSE(session.Start(root, context.get()));
    EXPECT_NE(session.GetLastError().find("Conflicting"), std::string::npos);
    EXPECT_FALSE(context->IsScenePlayActive());
    EXPECT_EQ(context->GetBackendType(), PhysicsBackendType::MuJoCoCpu);

    // 5. Coal-free on-disk .jscn + external .py fixture always verifies declared play_backend
    //    across LoadScene -> Start -> NotifyProcess -> Stop regardless of GOB_BUILD_COAL.
    conflict->SetScript(Ref<PythonScript>{});
    target->SetScript(MakeScript("scripts/declared_disk_fixture.py", R"PY(
import gobot

class Script(gobot.NodeScript):
    play_backend = gobot.PhysicsBackendType.Null

    def _ready(self):
        assert self.context.backend_type == gobot.PhysicsBackendType.Null
        self.steps = 0

    def _process(self, dt):
        del dt
        assert self.context.backend_type == gobot.PhysicsBackendType.Null
        self.steps += 1
)PY"));
    auto packed_world = MakeRef<PackedScene>();
    ASSERT_TRUE(packed_world->Pack(root));
    ASSERT_TRUE(ResourceSaver::Save(packed_world, "res://declared_world.jscn"));
    ASSERT_TRUE(context->LoadScene("res://declared_world.jscn")) << context->GetLastError();
    root = Object::PointerCastTo<Node3D>(context->GetSceneRoot());
    ASSERT_NE(root, nullptr);
    ASSERT_TRUE(context->SetBackendType(PhysicsBackendType::MuJoCoCpu)) << context->GetLastError();

    ASSERT_TRUE(session.Start(root, context.get())) << session.GetLastError();
    EXPECT_TRUE(context->IsScenePlayActive());
    EXPECT_EQ(context->GetBackendType(), PhysicsBackendType::Null);
    EXPECT_FALSE(context->SetBackendType(PhysicsBackendType::MuJoCoCpu));
    session.NotifyProcess(0.016);
    EXPECT_TRUE(session.GetLastError().empty()) << session.GetLastError();
    session.Stop();
    EXPECT_FALSE(context->IsScenePlayActive());
    EXPECT_EQ(context->GetBackendType(), PhysicsBackendType::MuJoCoCpu);
}

TEST_F(TestScenePlaySession, p13c_tracked_planning_examples_start_step_and_stop_in_play_session) {
#ifndef GOBOT_HAS_COAL
    GTEST_SKIP() << "Skipping planning examples Play integration test: Coal support is not enabled (GOB_BUILD_COAL=OFF).";
#else
    using namespace gobot;

    const std::filesystem::path examples_root = std::filesystem::path(GOBOT_ROOT_DIR) / "examples";
    const std::vector<std::string> example_names = {
            "panda_trajopt",
            "container_unloading",
            "reactive_replanning",
    };

    for (const std::string& example_name : example_names) {
        SCOPED_TRACE(example_name);
        const std::filesystem::path example_dir = examples_root / example_name;
        ASSERT_TRUE(std::filesystem::exists(example_dir / "world.jscn"))
                << "Missing tracked example scene: " << (example_dir / "world.jscn").string();

        ASSERT_TRUE(context->SetProjectPath(example_dir.string())) << context->GetLastError();
        ASSERT_TRUE(context->LoadScene("res://world.jscn")) << context->GetLastError();
        ASSERT_NE(context->GetSceneRoot(), nullptr);
        ASSERT_TRUE(context->SetBackendType(PhysicsBackendType::MuJoCoCpu)) << context->GetLastError();

        ASSERT_TRUE(session.Start(context->GetSceneRoot(), context.get()))
                << "Example '" << example_name << "' failed to start Play: " << session.GetLastError();
        EXPECT_TRUE(session.GetLastError().empty()) << session.GetLastError();
        EXPECT_TRUE(context->IsScenePlayActive());
        EXPECT_EQ(context->GetBackendType(), PhysicsBackendType::Null);
        EXPECT_FALSE(context->SetBackendType(PhysicsBackendType::MuJoCoCpu));

        session.NotifyProcess(0.016);
        EXPECT_TRUE(session.GetLastError().empty())
                << "Example '" << example_name << "' failed during _process: " << session.GetLastError();

        session.Stop();
        EXPECT_FALSE(context->IsScenePlayActive());
        EXPECT_EQ(context->GetBackendType(), PhysicsBackendType::MuJoCoCpu);
        context->ClearScene();
    }

    // Drain background planning threads spawned by the example scripts before process exit
    // runs C++ static destructors.
    const python::PythonExecutionResult drain = python::PythonScriptRunner::ExecuteString(
            "import threading\n"
            "for thread in list(threading.enumerate()):\n"
            "    if thread is not threading.main_thread():\n"
            "        thread.join(timeout=15.0)\n",
            context.get());
    EXPECT_TRUE(drain.ok) << drain.error;

    // Restore fixture state for TearDown.
    ASSERT_TRUE(project_settings->SetProjectPath(project_path.string()));
    root = Object::New<Node3D>();
    root->SetName("EditedRoot");
    tree->GetRoot()->AddChild(root);
    context->SetSceneRoot(root, false, "res://scene.jscn");
#endif
}

TEST_F(TestScenePlaySession, p13c_pr2_planning_example_start_step_and_stop_in_play_session) {
    using namespace gobot;

    const std::filesystem::path example_dir =
            std::filesystem::path(GOBOT_ROOT_DIR) / "examples" / "tesseract_pr2_table";
    const std::filesystem::path pr2_urdf = example_dir / "generated" / "pr2.urdf";
    const std::filesystem::path replay_npz = example_dir / "generated" / "replay.npz";
    if (!std::filesystem::exists(pr2_urdf) || !std::filesystem::exists(replay_npz)) {
        GTEST_SKIP() << "Skipping optional tesseract_pr2_table integration test: missing generated assets ("
                     << pr2_urdf.string() << " / " << replay_npz.string() << ").";
    }

    ASSERT_TRUE(std::filesystem::exists(example_dir / "world.jscn"))
            << "Missing PR2 example scene: " << (example_dir / "world.jscn").string();
    ASSERT_TRUE(context->SetProjectPath(example_dir.string())) << context->GetLastError();
    ASSERT_TRUE(context->LoadScene("res://world.jscn")) << context->GetLastError();
    ASSERT_NE(context->GetSceneRoot(), nullptr);
    ASSERT_TRUE(context->SetBackendType(PhysicsBackendType::MuJoCoCpu)) << context->GetLastError();

    ASSERT_TRUE(session.Start(context->GetSceneRoot(), context.get()))
            << "PR2 example failed to start Play: " << session.GetLastError();
    EXPECT_TRUE(session.GetLastError().empty()) << session.GetLastError();
    EXPECT_TRUE(context->IsScenePlayActive());
    EXPECT_EQ(context->GetBackendType(), PhysicsBackendType::Null);
    EXPECT_FALSE(context->SetBackendType(PhysicsBackendType::MuJoCoCpu));

    session.NotifyProcess(0.016);
    EXPECT_TRUE(session.GetLastError().empty())
            << "PR2 example failed during _process: " << session.GetLastError();

    session.Stop();
    EXPECT_FALSE(context->IsScenePlayActive());
    EXPECT_EQ(context->GetBackendType(), PhysicsBackendType::MuJoCoCpu);
    context->ClearScene();

    // Restore fixture state for TearDown.
    ASSERT_TRUE(project_settings->SetProjectPath(project_path.string()));
    root = Object::New<Node3D>();
    root->SetName("EditedRoot");
    tree->GetRoot()->AddChild(root);
    context->SetSceneRoot(root, false, "res://scene.jscn");
}

TEST_F(TestScenePlaySession, p21a3_play_mode_expands_local_children_and_nested_instance_excluding_unresolved_attachments) {
    using namespace gobot;

    auto robot_scene = MakeRef<PackedScene>();
    {
        auto* robot = Object::New<Node3D>();
        robot->SetName("Robot");
        auto* wrist = Object::New<Node3D>();
        wrist->SetName("Wrist");
        robot->AddChild(wrist);
        ASSERT_TRUE(robot_scene->Pack(robot));
        Object::Delete(robot);
    }

    auto gripper_scene = MakeRef<PackedScene>();
    {
        auto* gripper = Object::New<Node3D>();
        gripper->SetName("Gripper");
        auto* finger = Object::New<Node3D>();
        finger->SetName("Finger");
        finger->SetPosition(Vector3(0.0, 0.0, 0.0));
        gripper->AddChild(finger);
        ASSERT_TRUE(gripper_scene->Pack(gripper));
        Object::Delete(gripper);
    }

    Node* edited_robot = robot_scene->Instantiate();
    ASSERT_NE(edited_robot, nullptr);
    edited_robot->SetSceneInstance(robot_scene);
    root->AddChild(edited_robot);

    Node* edited_wrist = edited_robot->GetNodeOrNull(NodePath("Wrist"));
    ASSERT_NE(edited_wrist, nullptr);
    auto* local_cam = Object::New<Camera3D>();
    local_cam->SetName("WristCam");
    local_cam->SetFovy(static_cast<RealType>(66.0));
    edited_wrist->AddChild(local_cam);

    Node* edited_gripper = gripper_scene->Instantiate();
    ASSERT_NE(edited_gripper, nullptr);
    edited_gripper->SetSceneInstance(gripper_scene);
    ASSERT_TRUE(edited_gripper->SetPropertyOverride(
            NodePath("Finger"), "position", Variant(Vector3(0.3, 0.0, 0.0))));
    edited_wrist->AddChild(edited_gripper);

    // Attach an unresolved attachment that must stay out of Play Mode runtime clone.
    auto ghost_scene = MakeRef<PackedScene>();
    {
        auto* ghost = Object::New<Node3D>();
        ghost->SetName("GhostMount");
        ASSERT_TRUE(ghost_scene->Pack(ghost));
        Object::Delete(ghost);
    }
    UnresolvedInstanceAttachment unresolved;
    unresolved.parent_subpath = NodePath("DeletedWrist");
    unresolved.node_name = "GhostMount";
    unresolved.node_type = "Node3D";
    unresolved.reason = UnresolvedAttachmentReason::MissingParent;
    unresolved.subtree = ghost_scene;
    edited_robot->AddUnresolvedInstanceAttachment(std::move(unresolved));

    context->MarkSceneClean();
    ASSERT_FALSE(context->IsSceneDirty());

    ASSERT_TRUE(session.Start(root, context.get())) << session.GetLastError();
    Node* runtime_root = session.GetRuntimeRoot();
    ASSERT_NE(runtime_root, nullptr);

    auto* runtime_cam = Object::PointerCastTo<Camera3D>(
            runtime_root->GetNodeOrNull(NodePath("Robot/Wrist/WristCam")));
    auto* runtime_finger = Object::PointerCastTo<Node3D>(
            runtime_root->GetNodeOrNull(NodePath("Robot/Wrist/Gripper/Finger")));
    ASSERT_NE(runtime_cam, nullptr);
    ASSERT_NE(runtime_finger, nullptr);
    EXPECT_NEAR(runtime_cam->GetFovy(), static_cast<RealType>(66.0), CMP_EPSILON);
    EXPECT_TRUE(runtime_finger->GetPosition().isApprox(Vector3(0.3, 0.0, 0.0), 1.0e-5));
    EXPECT_EQ(runtime_root->GetNodeOrNull(NodePath("Robot/GhostMount")), nullptr);
    EXPECT_EQ(runtime_root->GetNodeOrNull(NodePath("Robot/DeletedWrist/GhostMount")), nullptr);

    // Mutate runtime clone and stop Play Mode.
    runtime_cam->SetFovy(static_cast<RealType>(12.0));
    session.Stop();

    // Edited scene preserves instance bindings, local children, overrides, and unresolved attachment.
    EXPECT_EQ(edited_robot->GetSceneInstance().Get(), robot_scene.Get());
    EXPECT_EQ(edited_gripper->GetSceneInstance().Get(), gripper_scene.Get());
    EXPECT_TRUE(edited_gripper->HasPropertyOverride(NodePath("Finger"), "position"));
    EXPECT_NEAR(local_cam->GetFovy(), static_cast<RealType>(66.0), CMP_EPSILON);
    EXPECT_EQ(edited_robot->GetUnresolvedInstanceAttachments().size(), 1u);
    EXPECT_FALSE(context->IsSceneDirty());
}

TEST_F(TestScenePlaySession, p21b3_play_mode_rejects_python_add_scene_instance_and_unresolved_attachment_mutations) {
    using namespace gobot;

    auto script = MakeScript("scripts/p21b3_reject_play_mutations.py", R"PY(
import gobot

class Script(gobot.NodeScript):
    def _ready(self):
        blocked = 0
        for fn in (
            lambda: self.node.add_scene_instance("res://any.jscn"),
            lambda: self.node.delete_unresolved_attachment(1),
            lambda: self.node.reattach_unresolved_attachment(1, "."),
        ):
            try:
                fn()
            except RuntimeError:
                blocked += 1
        self.node.semantic_label = f"blocked_{blocked}"
)PY");

    auto* runner = Object::New<Node3D>();
    runner->SetName("Runner");
    runner->SetScript(script);
    root->AddChild(runner);

    ASSERT_TRUE(session.Start(root, context.get())) << session.GetLastError();
    Node* runtime_root = session.GetRuntimeRoot();
    ASSERT_NE(runtime_root, nullptr);
    Node* runtime_runner = runtime_root->GetNodeOrNull(NodePath("Runner"));
    ASSERT_NE(runtime_runner, nullptr);
    EXPECT_EQ(runtime_runner->GetSemanticLabel(), "blocked_3");
    session.Stop();
    EXPECT_TRUE(runner->GetSemanticLabel().empty());
}

TEST_F(TestScenePlaySession, p23_4_play_mode_rejects_python_override_repair_mutations_and_inspect_is_safe) {
    using namespace gobot;

    auto script = MakeScript("scripts/p23_4_reject_play_repair_mutations.py", R"PY(
import gobot

class Script(gobot.NodeScript):
    def _ready(self):
        info = self.node.inspect_override_repair()
        assert info["valid"] is False
        assert info["safe_count"] == 0
        blocked = 0
        for fn in (
            lambda: self.node.apply_safe_override_repairs(),
            lambda: self.node.rebind_property_override("Arm/Wrist", "drive_stiffness", "Arm/Mid/Wrist"),
            lambda: self.node.delete_property_override("Arm/Wrist", "drive_stiffness"),
            lambda: self.node.flatten_scene_instance(),
        ):
            try:
                fn()
            except RuntimeError:
                blocked += 1
        self.node.semantic_label = f"repair_blocked_{blocked}"
)PY");

    auto* runner = Object::New<Node3D>();
    runner->SetName("RepairRunner");
    runner->SetScript(script);
    root->AddChild(runner);

    ASSERT_TRUE(session.Start(root, context.get())) << session.GetLastError();
    Node* runtime_root = session.GetRuntimeRoot();
    ASSERT_NE(runtime_root, nullptr);
    Node* runtime_runner = runtime_root->GetNodeOrNull(NodePath("RepairRunner"));
    ASSERT_NE(runtime_runner, nullptr);
    EXPECT_EQ(runtime_runner->GetSemanticLabel(), "repair_blocked_4");
    session.Stop();
    EXPECT_TRUE(runner->GetSemanticLabel().empty());
}

namespace gobot {
namespace {

class RuntimeNotificationProbeNode : public Node {
    GOBCLASS(RuntimeNotificationProbeNode, Node)
public:
    int process_count{0};
    int physics_count{0};
    int exit_tree_count{0};
    double last_process_dt{0.0};
    double last_physics_dt{0.0};
    std::function<void()> on_process;
    std::function<void()> on_physics;

    void NotificationCallBack(NotificationType notification) {
        if (notification == NotificationType::Process) {
            ++process_count;
            last_process_dt = GetProcessDeltaTime();
            if (on_process) {
                auto cb = on_process;
                cb();
            }
        } else if (notification == NotificationType::PhysicsProcess) {
            ++physics_count;
            last_physics_dt = GetPhysicsProcessDeltaTime();
            if (on_physics) {
                auto cb = on_physics;
                cb();
            }
        } else if (notification == NotificationType::ExitTree) {
            ++exit_tree_count;
        }
    }
};

} // namespace
} // namespace gobot

TEST_F(TestScenePlaySession, p31b1_independent_runtime_tree_ownership_path_isolation_and_detached_start) {
    using namespace gobot;

    auto* edited_child = Object::New<Node3D>();
    edited_child->SetName("Child");
    root->AddChild(edited_child);

    auto* edited_probe = Object::New<RuntimeNotificationProbeNode>();
    edited_probe->SetName("EditedProbe");
    tree->GetRoot()->AddChild(edited_probe);

    const std::size_t editor_root_children_before = tree->GetRoot()->GetChildCount();
    const int editor_node_count_before = tree->GetNodeCount();

    ASSERT_TRUE(session.Start(root, context.get())) << session.GetLastError();
    ASSERT_TRUE(session.IsRunning());

    SceneTree* runtime_tree = session.GetRuntimeTree();
    Node* runtime_root = session.GetRuntimeRoot();
    ASSERT_NE(runtime_tree, nullptr);
    ASSERT_NE(runtime_root, nullptr);
    EXPECT_NE(runtime_tree, tree);
    EXPECT_NE(runtime_root, root);
    EXPECT_TRUE(runtime_root->IsInsideTree());
    EXPECT_EQ(runtime_root->GetTreeOrNull(), runtime_tree);
    EXPECT_EQ(runtime_root->GetParent(), runtime_tree->GetRoot());
    EXPECT_EQ(static_cast<std::string>(runtime_root->GetPath()), "/root/EditedRoot");

    Node* runtime_child = runtime_root->GetNodeOrNull(NodePath("Child"));
    ASSERT_NE(runtime_child, nullptr);
    EXPECT_EQ(runtime_child->GetTreeOrNull(), runtime_tree);
    EXPECT_EQ(static_cast<std::string>(runtime_child->GetPath()), "/root/EditedRoot/Child");
    EXPECT_EQ(runtime_root->GetNodeOrNull(NodePath("/root/EditedRoot/Child")), runtime_child);

    // Editor SceneTree hierarchy & node count must be completely untouched by Play Mode.
    EXPECT_EQ(tree->GetRoot()->GetChildCount(), editor_root_children_before);
    EXPECT_EQ(tree->GetNodeCount(), editor_node_count_before);
    EXPECT_EQ(root->GetTreeOrNull(), tree);

    // Attach a C++ probe directly to runtime_root to verify Process / PhysicsProcess tree isolation.
    auto* runtime_probe = Object::New<RuntimeNotificationProbeNode>();
    runtime_probe->SetName("RuntimeProbe");
    runtime_root->AddChild(runtime_probe);

    // Driving editor tree must NEVER notify runtime_tree nodes.
    tree->Process(0.016);
    tree->PhysicsProcess(0.008);
    EXPECT_EQ(edited_probe->process_count, 1);
    EXPECT_EQ(edited_probe->physics_count, 1);
    EXPECT_EQ(runtime_probe->process_count, 0);
    EXPECT_EQ(runtime_probe->physics_count, 0);

    // Driving session notifications must notify runtime_tree nodes ONCE without touching edited tree.
    session.NotifyProcess(0.025);
    session.NotifyPhysicsProcess(0.005);
    EXPECT_EQ(runtime_probe->process_count, 1);
    EXPECT_DOUBLE_EQ(runtime_probe->last_process_dt, 0.025);
    EXPECT_EQ(runtime_probe->physics_count, 1);
    EXPECT_DOUBLE_EQ(runtime_probe->last_physics_dt, 0.005);
    EXPECT_EQ(edited_probe->process_count, 1);
    EXPECT_EQ(edited_probe->physics_count, 1);

    const ObjectID tree1_id = runtime_tree->GetInstanceId();
    const ObjectID root1_id = runtime_root->GetInstanceId();
    const ObjectID child1_id = runtime_child->GetInstanceId();
    const ObjectID probe1_id = runtime_probe->GetInstanceId();
    const std::uint64_t epoch1 = session.GetRuntimeSceneEpoch();

    // Reset must completely destroy the old runtime tree & nodes and create a fresh independent tree.
    ASSERT_TRUE(session.Reset(root, context.get())) << session.GetLastError();
    EXPECT_EQ(ObjectDB::GetInstance(tree1_id), nullptr);
    EXPECT_EQ(ObjectDB::GetInstance(root1_id), nullptr);
    EXPECT_EQ(ObjectDB::GetInstance(child1_id), nullptr);
    EXPECT_EQ(ObjectDB::GetInstance(probe1_id), nullptr);
    EXPECT_EQ(tree->GetRoot()->GetChildCount(), editor_root_children_before);
    EXPECT_EQ(tree->GetNodeCount(), editor_node_count_before);

    SceneTree* runtime_tree2 = session.GetRuntimeTree();
    Node* runtime_root2 = session.GetRuntimeRoot();
    ASSERT_NE(runtime_tree2, nullptr);
    ASSERT_NE(runtime_root2, nullptr);
    EXPECT_NE(runtime_tree2, tree);
    EXPECT_GT(session.GetRuntimeSceneEpoch(), epoch1);
    EXPECT_EQ(static_cast<std::string>(runtime_root2->GetPath()), "/root/EditedRoot");
    const ObjectID tree2_id = runtime_tree2->GetInstanceId();
    const ObjectID root2_id = runtime_root2->GetInstanceId();

    session.Stop();
    EXPECT_FALSE(session.IsRunning());
    EXPECT_EQ(session.GetRuntimeTree(), nullptr);
    EXPECT_EQ(session.GetRuntimeRoot(), nullptr);
    EXPECT_EQ(ObjectDB::GetInstance(tree2_id), nullptr);
    EXPECT_EQ(ObjectDB::GetInstance(root2_id), nullptr);
    EXPECT_EQ(tree->GetRoot()->GetChildCount(), editor_root_children_before);
    EXPECT_EQ(tree->GetNodeCount(), editor_node_count_before);

    // Detached edited root (not inside any SceneTree) must still get an initialized runtime SceneTree.
    auto* detached_root = Object::New<Node>();
    detached_root->SetName("DetachedRoot");
    auto* detached_child = Object::New<Node>();
    detached_child->SetName("DetachedChild");
    detached_root->AddChild(detached_child);

    ASSERT_TRUE(session.Start(detached_root, context.get())) << session.GetLastError();
    ASSERT_NE(session.GetRuntimeTree(), nullptr);
    ASSERT_NE(session.GetRuntimeRoot(), nullptr);
    EXPECT_TRUE(session.GetRuntimeRoot()->IsInsideTree());
    EXPECT_EQ(session.GetRuntimeRoot()->GetTreeOrNull(), session.GetRuntimeTree());
    EXPECT_EQ(static_cast<std::string>(session.GetRuntimeRoot()->GetPath()), "/root/DetachedRoot");
    EXPECT_NE(session.GetRuntimeRoot()->GetNodeOrNull(NodePath("/root/DetachedRoot/DetachedChild")), nullptr);
    EXPECT_FALSE(detached_root->IsInsideTree());

    const ObjectID det_tree_id = session.GetRuntimeTree()->GetInstanceId();
    const ObjectID det_root_id = session.GetRuntimeRoot()->GetInstanceId();
    session.Stop();
    EXPECT_EQ(ObjectDB::GetInstance(det_tree_id), nullptr);
    EXPECT_EQ(ObjectDB::GetInstance(det_root_id), nullptr);
    Object::Delete(detached_root);
}

TEST_F(TestScenePlaySession, p31b1_start_failure_rollback_destroys_runtime_tree_completely) {
    using namespace gobot;

    const int editor_node_count_before = tree->GetNodeCount();

    // 1. Script attach failure rolls back runtime SceneTree and play lock.
    auto bad_syntax = MakeScript("scripts/p31b1_syntax_err.py", "def broken(:\n");
    root->SetScript(bad_syntax);
    EXPECT_FALSE(session.Start(root, context.get()));
    EXPECT_FALSE(session.IsRunning());
    EXPECT_EQ(session.GetRuntimeTree(), nullptr);
    EXPECT_EQ(session.GetRuntimeRoot(), nullptr);
    EXPECT_FALSE(context->IsScenePlayActive());
    EXPECT_EQ(tree->GetNodeCount(), editor_node_count_before);

    // 2. Failing _ready() rolls back runtime SceneTree, runs _exit_tree, and releases play lock.
    auto bad_ready = MakeScript("scripts/p31b1_ready_err.py", R"PY(
import pathlib
import gobot

class Script(gobot.NodeScript):
    def _ready(self):
        (pathlib.Path(self.context.project_path) / "scripts" / "ready_err.txt").write_text("ready")
        raise RuntimeError("ready boom")

    def _exit_tree(self):
        p = pathlib.Path(self.context.project_path) / "scripts" / "ready_err.txt"
        p.write_text(p.read_text() + ",exit")
)PY");
    root->SetScript(bad_ready);
    EXPECT_FALSE(session.Start(root, context.get()));
    EXPECT_FALSE(session.IsRunning());
    EXPECT_EQ(session.GetRuntimeTree(), nullptr);
    EXPECT_EQ(session.GetRuntimeRoot(), nullptr);
    EXPECT_FALSE(context->IsScenePlayActive());
    EXPECT_EQ(ReadText("scripts/ready_err.txt"), "ready,exit");

    // 3. Reentrant Stop() invoked during _ready() defers safely and rolls back Start() cleanly.
    ObjectID seen_tree_id{};
    ObjectID seen_root_id{};
    auto stop_in_ready = MakeScript("scripts/p31b1_stop_in_ready.py", R"PY(
import pathlib
import gobot

class Script(gobot.NodeScript):
    def _ready(self):
        print("TRIGGER_STOP_IN_READY", flush=True)
        (pathlib.Path(self.context.project_path) / "scripts" / "stop_ready.txt").write_text("ready")

    def _exit_tree(self):
        p = pathlib.Path(self.context.project_path) / "scripts" / "stop_ready.txt"
        p.write_text(p.read_text() + ",exit")
)PY");
    root->SetScript(stop_in_ready);
    session.SetScriptOutputCallback([&](const std::string& msg, bool, const std::string&) {
        if (msg.find("TRIGGER_STOP_IN_READY") != std::string::npos) {
            if (session.GetRuntimeTree() != nullptr) {
                seen_tree_id = session.GetRuntimeTree()->GetInstanceId();
            }
            if (session.GetRuntimeRoot() != nullptr) {
                seen_root_id = session.GetRuntimeRoot()->GetInstanceId();
            }
            session.Stop();
        }
    });

    EXPECT_FALSE(session.Start(root, context.get()));
    EXPECT_FALSE(session.IsRunning());
    EXPECT_EQ(session.GetRuntimeTree(), nullptr);
    EXPECT_EQ(session.GetRuntimeRoot(), nullptr);
    EXPECT_FALSE(context->IsScenePlayActive());
    EXPECT_NE(seen_tree_id, ObjectID{});
    EXPECT_NE(seen_root_id, ObjectID{});
    EXPECT_EQ(ObjectDB::GetInstance(seen_tree_id), nullptr);
    EXPECT_EQ(ObjectDB::GetInstance(seen_root_id), nullptr);
    EXPECT_EQ(ReadText("scripts/stop_ready.txt"), "ready,exit");
    session.SetScriptOutputCallback({});
}

TEST_F(TestScenePlaySession, p31b1_reentrant_stop_reset_and_node_detach_during_callbacks_are_safe) {
    using namespace gobot;

    // 1. C++ node calling session.Stop() during runtime_tree_->Process() and PhysicsProcess().
    for (const bool stop_in_physics : {false, true}) {
        ASSERT_TRUE(session.Start(root, context.get())) << session.GetLastError();
        Node* runtime_root = session.GetRuntimeRoot();
        SceneTree* runtime_tree = session.GetRuntimeTree();
        ASSERT_NE(runtime_root, nullptr);
        ASSERT_NE(runtime_tree, nullptr);
        const ObjectID tree_id = runtime_tree->GetInstanceId();
        const ObjectID root_id = runtime_root->GetInstanceId();

        auto* probe = Object::New<RuntimeNotificationProbeNode>();
        probe->SetName("StopProbe");
        const ObjectID probe_id = probe->GetInstanceId();
        if (stop_in_physics) {
            probe->on_physics = [&]() { session.Stop(); };
        } else {
            probe->on_process = [&]() { session.Stop(); };
        }
        runtime_root->AddChild(probe);

        if (stop_in_physics) {
            session.NotifyPhysicsProcess(0.005);
        } else {
            session.NotifyProcess(0.016);
        }
        EXPECT_FALSE(session.IsRunning());
        EXPECT_EQ(session.GetRuntimeTree(), nullptr);
        EXPECT_EQ(session.GetRuntimeRoot(), nullptr);
        EXPECT_EQ(ObjectDB::GetInstance(tree_id), nullptr);
        EXPECT_EQ(ObjectDB::GetInstance(root_id), nullptr);
        EXPECT_EQ(ObjectDB::GetInstance(probe_id), nullptr);
    }

    // 2. Python script triggering Stop() during _process() and reentrant Stop() inside _exit_tree().
    auto reentrant_stop_script = MakeScript("scripts/p31b1_reentrant_stop.py", R"PY(
import pathlib
import gobot

class Script(gobot.NodeScript):
    def _file(self):
        return pathlib.Path(self.context.project_path) / "scripts" / "reentrant_stop.txt"

    def _ready(self):
        self._file().write_text("ready")

    def _process(self, delta):
        del delta
        self._file().write_text(self._file().read_text() + ",process")
        print("DO_REENTRANT_STOP", flush=True)

    def _exit_tree(self):
        self._file().write_text(self._file().read_text() + ",exit")
        print("DO_STOP_IN_EXIT", flush=True)
)PY");
    root->SetScript(reentrant_stop_script);
    session.SetScriptOutputCallback([&](const std::string& msg, bool, const std::string&) {
        if (msg.find("DO_REENTRANT_STOP") != std::string::npos ||
            msg.find("DO_STOP_IN_EXIT") != std::string::npos) {
            session.Stop();
        }
    });

    ASSERT_TRUE(session.Start(root, context.get())) << session.GetLastError();
    const ObjectID stop_tree_id = session.GetRuntimeTree()->GetInstanceId();
    const ObjectID stop_root_id = session.GetRuntimeRoot()->GetInstanceId();
    session.NotifyProcess(0.016);
    EXPECT_FALSE(session.IsRunning());
    EXPECT_EQ(session.GetRuntimeTree(), nullptr);
    EXPECT_EQ(session.GetRuntimeRoot(), nullptr);
    EXPECT_EQ(ObjectDB::GetInstance(stop_tree_id), nullptr);
    EXPECT_EQ(ObjectDB::GetInstance(stop_root_id), nullptr);
    EXPECT_EQ(ReadText("scripts/reentrant_stop.txt"), "ready,process,exit");

    // 3. Python script triggering Reset() during _physics_process() replaces runtime tree cleanly.
    auto reentrant_reset_script = MakeScript("scripts/p31b1_reentrant_reset.py", R"PY(
import pathlib
import gobot

class Script(gobot.NodeScript):
    def _file(self):
        return pathlib.Path(self.context.project_path) / "scripts" / "reentrant_reset.txt"

    def _ready(self):
        p = self._file()
        prev = p.read_text() if p.exists() else ""
        p.write_text((prev + "," if prev else "") + "ready")

    def _physics_process(self, delta):
        del delta
        p = self._file()
        p.write_text(p.read_text() + ",phys")
        print("DO_REENTRANT_RESET", flush=True)

    def _exit_tree(self):
        p = self._file()
        p.write_text(p.read_text() + ",exit")
)PY");
    root->SetScript(reentrant_reset_script);
    bool reset_triggered = false;
    session.SetScriptOutputCallback([&](const std::string& msg, bool, const std::string&) {
        if (!reset_triggered && msg.find("DO_REENTRANT_RESET") != std::string::npos) {
            reset_triggered = true;
            EXPECT_EQ(session.ResetWithStatus(root, context.get()), ScenePlayResetResult::Deferred);
        }
    });

    ASSERT_TRUE(session.Start(root, context.get())) << session.GetLastError();
    const ObjectID old_tree_id = session.GetRuntimeTree()->GetInstanceId();
    const ObjectID old_root_id = session.GetRuntimeRoot()->GetInstanceId();
    const std::uint64_t old_epoch = session.GetRuntimeSceneEpoch();

    session.NotifyPhysicsProcess(0.005);
    EXPECT_TRUE(reset_triggered);
    EXPECT_TRUE(session.IsRunning());
    EXPECT_EQ(ObjectDB::GetInstance(old_tree_id), nullptr);
    EXPECT_EQ(ObjectDB::GetInstance(old_root_id), nullptr);
    ASSERT_NE(session.GetRuntimeTree(), nullptr);
    ASSERT_NE(session.GetRuntimeRoot(), nullptr);
    EXPECT_GT(session.GetRuntimeSceneEpoch(), old_epoch);
    EXPECT_EQ(ReadText("scripts/reentrant_reset.txt"), "ready,phys,exit,ready");

    session.SetScriptOutputCallback({});
    session.Stop();
    EXPECT_EQ(ReadText("scripts/reentrant_reset.txt"), "ready,phys,exit,ready,exit");

    // 4. Detaching scripted nodes from runtime_tree_ during _process():
    //    (a) Kept detached sibling exits cleanly once, stops ticking, and leaks nothing on Stop().
    //    (b) Immediately dropped sibling (deleted mid-loop) is detached safely without crashing.
    //    (c) Self-detached script exits cleanly once and stops ticking.
    //    (d) Pure C++ detached clone node (no Python handle ownership) is reclaimed by DestroyRuntimeScene().
    root->SetScript(Ref<PythonScript>());
    auto sibling_script = MakeScript("scripts/p31b1_detach_sibling.py", R"PY(
import pathlib
import gobot

class Script(gobot.NodeScript):
    def _file(self):
        return pathlib.Path(self.context.project_path) / "scripts" / "detach_sibling.txt"

    def _ready(self):
        self._file().write_text("ready")

    def _process(self, delta):
        del delta
        p = self._file()
        p.write_text(p.read_text() + ",proc")

    def _exit_tree(self):
        p = self._file()
        p.write_text(p.read_text() + ",exit")
)PY");
    auto deleted_sibling_script = MakeScript("scripts/p31b1_deleted_sibling.py", R"PY(
import pathlib
import gobot

class Script(gobot.NodeScript):
    def _file(self):
        return pathlib.Path(self.context.project_path) / "scripts" / "deleted_sibling.txt"

    def _ready(self):
        self._file().write_text("ready")

    def _process(self, delta):
        del delta
        p = self._file()
        p.write_text(p.read_text() + ",proc")
)PY");
    auto detacher_script = MakeScript("scripts/p31b1_detacher.py", R"PY(
import pathlib
import gobot

_KEPT_DETACHED = []

class Script(gobot.NodeScript):
    def _file(self):
        return pathlib.Path(self.context.project_path) / "scripts" / "detacher.txt"

    def _ready(self):
        self._file().write_text("ready")

    def _process(self, delta):
        del delta
        p = self._file()
        p.write_text(p.read_text() + ",proc")
        parent = self.node.parent
        sibling = parent.find("Sibling")
        if sibling is not None:
            # Keep handle alive across the loop so Sibling stays alive while detached from runtime_tree_.
            _KEPT_DETACHED.append(parent.remove_child(sibling))
        doomed = parent.find("DoomedSibling")
        if doomed is not None:
            # Drop return handle immediately so DoomedSibling is deleted mid-loop before its turn.
            parent.remove_child(doomed, delete=True)
        parent.remove_child(self.node)

    def _exit_tree(self):
        p = self._file()
        p.write_text(p.read_text() + ",exit")
)PY");

    auto* detacher = Object::New<Node>();
    detacher->SetName("Detacher");
    detacher->SetScript(detacher_script);
    root->AddChild(detacher);

    auto* sibling = Object::New<Node>();
    sibling->SetName("Sibling");
    sibling->SetScript(sibling_script);
    root->AddChild(sibling);

    auto* doomed_sibling = Object::New<Node>();
    doomed_sibling->SetName("DoomedSibling");
    doomed_sibling->SetScript(deleted_sibling_script);
    root->AddChild(doomed_sibling);

    auto* cpp_orphan_src = Object::New<Node>();
    cpp_orphan_src->SetName("CppOrphan");
    root->AddChild(cpp_orphan_src);

    ASSERT_TRUE(session.Start(root, context.get())) << session.GetLastError();
    Node* rt_root = session.GetRuntimeRoot();
    ASSERT_NE(rt_root, nullptr);
    Node* rt_detacher = rt_root->GetNodeOrNull(NodePath("Detacher"));
    Node* rt_sibling = rt_root->GetNodeOrNull(NodePath("Sibling"));
    Node* rt_doomed = rt_root->GetNodeOrNull(NodePath("DoomedSibling"));
    Node* rt_cpp_orphan = rt_root->GetNodeOrNull(NodePath("CppOrphan"));
    ASSERT_NE(rt_detacher, nullptr);
    ASSERT_NE(rt_sibling, nullptr);
    ASSERT_NE(rt_doomed, nullptr);
    ASSERT_NE(rt_cpp_orphan, nullptr);
    const ObjectID rt_detacher_id = rt_detacher->GetInstanceId();
    const ObjectID rt_sibling_id = rt_sibling->GetInstanceId();
    const ObjectID rt_doomed_id = rt_doomed->GetInstanceId();
    const ObjectID rt_cpp_orphan_id = rt_cpp_orphan->GetInstanceId();

    // Detach CppOrphan purely in C++ without deleting it; DestroyRuntimeScene() must reclaim it on Stop().
    rt_root->RemoveChild(rt_cpp_orphan);
    EXPECT_FALSE(rt_cpp_orphan->IsInsideTree());

    session.NotifyProcess(0.016);
    EXPECT_EQ(session.GetActiveScriptCount(), 0u);
    EXPECT_EQ(ReadText("scripts/detacher.txt"), "ready,proc,exit");
    EXPECT_EQ(ReadText("scripts/detach_sibling.txt"), "ready,exit");
    EXPECT_EQ(ReadText("scripts/deleted_sibling.txt"), "ready");
    EXPECT_EQ(ObjectDB::GetInstance(rt_doomed_id), nullptr);

    // Subsequent ticks must not deliver callbacks to detached nodes.
    session.NotifyProcess(0.016);
    session.NotifyPhysicsProcess(0.005);
    EXPECT_EQ(ReadText("scripts/detacher.txt"), "ready,proc,exit");
    EXPECT_EQ(ReadText("scripts/detach_sibling.txt"), "ready,exit");
    EXPECT_EQ(ReadText("scripts/deleted_sibling.txt"), "ready");

    // Stop() must reclaim all detached cloned nodes (including both Python-kept and pure C++ orphans).
    session.Stop();
    EXPECT_EQ(ObjectDB::GetInstance(rt_detacher_id), nullptr);
    EXPECT_EQ(ObjectDB::GetInstance(rt_sibling_id), nullptr);
    EXPECT_EQ(ObjectDB::GetInstance(rt_cpp_orphan_id), nullptr);

    // 5. External runtime_tree->Finalize() before Stop() remains safe.
    ASSERT_TRUE(session.Start(root, context.get())) << session.GetLastError();
    ASSERT_NE(session.GetRuntimeTree(), nullptr);
    const ObjectID ext_tree_id = session.GetRuntimeTree()->GetInstanceId();
    session.GetRuntimeTree()->Finalize();
    EXPECT_EQ(session.GetRuntimeRoot(), nullptr);
    session.Stop();
    EXPECT_FALSE(session.IsRunning());
    EXPECT_EQ(session.GetRuntimeTree(), nullptr);
    EXPECT_EQ(ObjectDB::GetInstance(ext_tree_id), nullptr);
}

TEST_F(TestScenePlaySession, b3a_start_options_isolate_scripts_override_backend_and_persist_across_resets) {
    using namespace gobot;

    auto script = MakeScript("scripts/b3a_play_options_marker.py", R"PY(
import pathlib
import gobot

class Script(gobot.NodeScript):
    def _file(self):
        return pathlib.Path(self.context.project_path) / "scripts" / "b3a_marker.txt"

    def _ready(self):
        p = self._file()
        prev = p.read_text() if p.exists() else ""
        p.write_text((prev + "," if prev else "") + "ready")

    def _process(self, delta):
        del delta
        p = self._file()
        p.write_text(p.read_text() + ",proc")

    def _physics_process(self, delta):
        del delta
        p = self._file()
        p.write_text(p.read_text() + ",phys")

    def _exit_tree(self):
        p = self._file()
        p.write_text(p.read_text() + ",exit")
)PY");
    root->SetScript(script);

    const auto marker_path = project_path / "scripts" / "b3a_marker.txt";
    ASSERT_FALSE(std::filesystem::exists(marker_path));

    // 1. run_node_scripts=false prevents script attach/ready/process/physics/exit while preserving
    //    independent runtime tree and C++ notifications.
    ScenePlayStartOptions options;
    options.run_node_scripts = false;
    const bool has_mujoco = PhysicsServer::IsBackendAvailable(PhysicsBackendType::MuJoCoCpu);
    const PhysicsBackendType initial_backend = context->GetSimulationServer()->GetBackendType();
    if (has_mujoco && initial_backend != PhysicsBackendType::MuJoCoCpu) {
        options.override_backend = PhysicsBackendType::MuJoCoCpu;
    }

    ASSERT_TRUE(session.Start(root, context.get(), options)) << session.GetLastError();
    EXPECT_EQ(session.GetActiveScriptCount(), 0u);
    EXPECT_FALSE(session.GetStartOptions().run_node_scripts);
    EXPECT_EQ(session.GetStartOptions().override_backend, options.override_backend);
    if (options.override_backend.has_value()) {
        EXPECT_EQ(context->GetSimulationServer()->GetBackendType(), *options.override_backend);
    }
    EXPECT_FALSE(std::filesystem::exists(marker_path));

    int cpp_proc_count = 0;
    int cpp_phys_count = 0;
    auto* probe1 = Object::New<RuntimeNotificationProbeNode>();
    probe1->SetName("CppProbe1");
    probe1->on_process = [&]() { ++cpp_proc_count; };
    probe1->on_physics = [&]() { ++cpp_phys_count; };
    session.GetRuntimeRoot()->AddChild(probe1);

    session.NotifyProcess(0.016);
    session.NotifyPhysicsProcess(0.005);
    EXPECT_EQ(cpp_proc_count, 1);
    EXPECT_EQ(cpp_phys_count, 1);
    EXPECT_FALSE(std::filesystem::exists(marker_path));

    // 2. Ordinary ResetWithStatus preserves run_node_scripts=false and override_backend.
    EXPECT_EQ(session.ResetWithStatus(root, context.get()), ScenePlayResetResult::Completed);
    EXPECT_TRUE(session.IsRunning());
    EXPECT_EQ(session.GetActiveScriptCount(), 0u);
    EXPECT_FALSE(session.GetStartOptions().run_node_scripts);
    EXPECT_EQ(session.GetStartOptions().override_backend, options.override_backend);
    if (options.override_backend.has_value()) {
        EXPECT_EQ(context->GetSimulationServer()->GetBackendType(), *options.override_backend);
    }
    session.NotifyProcess(0.016);
    session.NotifyPhysicsProcess(0.005);
    EXPECT_FALSE(std::filesystem::exists(marker_path));

    // 3. Deferred ResetWithStatus inside C++ PhysicsProcess preserves ScenePlayStartOptions.
    const ObjectID before_deferred_root_id = session.GetRuntimeRoot()->GetInstanceId();
    bool deferred_triggered = false;
    auto* probe2 = Object::New<RuntimeNotificationProbeNode>();
    probe2->SetName("DeferredResetProbe");
    probe2->on_physics = [&]() {
        deferred_triggered = true;
        EXPECT_EQ(session.ResetWithStatus(root, context.get()), ScenePlayResetResult::Deferred);
    };
    session.GetRuntimeRoot()->AddChild(probe2);

    session.NotifyPhysicsProcess(0.005);
    EXPECT_TRUE(deferred_triggered);
    EXPECT_TRUE(session.IsRunning());
    EXPECT_EQ(ObjectDB::GetInstance(before_deferred_root_id), nullptr);
    EXPECT_EQ(session.GetActiveScriptCount(), 0u);
    EXPECT_FALSE(session.GetStartOptions().run_node_scripts);
    EXPECT_EQ(session.GetStartOptions().override_backend, options.override_backend);
    if (options.override_backend.has_value()) {
        EXPECT_EQ(context->GetSimulationServer()->GetBackendType(), *options.override_backend);
    }
    EXPECT_FALSE(std::filesystem::exists(marker_path));

    // 4. Stop() restores the original backend and clears active_start_options_.
    session.Stop();
    EXPECT_FALSE(session.IsRunning());
    EXPECT_EQ(context->GetSimulationServer()->GetBackendType(), initial_backend);
    EXPECT_TRUE(session.GetStartOptions().run_node_scripts);
    EXPECT_FALSE(session.GetStartOptions().override_backend.has_value());
    EXPECT_FALSE(std::filesystem::exists(marker_path));

    // 5. Ordinary Play (default options) still attaches and executes the Python script as before.
    ASSERT_TRUE(session.Start(root, context.get())) << session.GetLastError();
    EXPECT_EQ(session.GetActiveScriptCount(), 1u);
    session.NotifyProcess(0.016);
    session.NotifyPhysicsProcess(0.005);
    session.Stop();
    EXPECT_EQ(ReadText("scripts/b3a_marker.txt"), "ready,proc,phys,exit");
}

TEST_F(TestScenePlaySession, p3_2b_play_mode_clones_persistent_groups_only_and_isolates_runtime_groups_on_reset_stop) {
    using namespace gobot;

    // 1. Build a scene instance prefab with persistent groups on Root & Arm.
    auto* prefab_src = Object::New<Robot3D>();
    prefab_src->SetName("Bot");
    ASSERT_TRUE(prefab_src->AddToGroup("robots", true));
    auto* prefab_arm = Object::New<Link3D>();
    prefab_arm->SetName("Arm");
    ASSERT_TRUE(prefab_arm->AddToGroup("manipulator", true));
    prefab_src->AddChild(prefab_arm);
    auto bot_prefab = MakeRef<PackedScene>();
    ASSERT_TRUE(bot_prefab->Pack(prefab_src));
    Object::Delete(prefab_src);

    // 2. Populate edited scene inside `tree` with both persistent and editor-side runtime groups.
    auto* actor = Object::New<Node3D>();
    actor->SetName("Actor");
    ASSERT_TRUE(actor->AddToGroup("actors", true));
    ASSERT_TRUE(actor->AddToGroup("editor_only_runtime", false));
    root->AddChild(actor);

    Node* bot_inst = bot_prefab->Instantiate();
    ASSERT_NE(bot_inst, nullptr);
    bot_inst->SetName("BotInst");
    bot_inst->SetSceneInstance(bot_prefab);
    root->AddChild(bot_inst);
    ASSERT_TRUE(bot_inst->AddToGroup("editor_bot_runtime", false));
    // Explicit empty override clears inherited "manipulator" on Arm.
    ASSERT_TRUE(bot_inst->SetPropertyOverride(NodePath("Arm"), "groups", Variant(std::vector<std::string>{})));

    // Confirm edited tree state before Play.
    ASSERT_EQ(tree->GetNodesInGroup("actors"), (std::vector<Node*>{actor}));
    ASSERT_EQ(tree->GetNodesInGroup("editor_only_runtime"), (std::vector<Node*>{actor}));
    ASSERT_EQ(tree->GetNodesInGroup("robots"), (std::vector<Node*>{bot_inst}));
    ASSERT_FALSE(tree->HasGroup("manipulator"));

    // 3. Start Play Mode: runtime clone inherits ONLY effective persistent groups; zero edited runtime leakage.
    ScenePlayStartOptions options;
    options.run_node_scripts = false;
    ASSERT_TRUE(session.Start(root, context.get(), options)) << session.GetLastError();
    SceneTree* runtime_tree = session.GetRuntimeTree();
    Node* runtime_root = session.GetRuntimeRoot();
    ASSERT_NE(runtime_tree, nullptr);
    ASSERT_NE(runtime_root, nullptr);
    ASSERT_NE(runtime_tree, tree);

    Node* rt_actor = runtime_root->GetNodeOrNull(NodePath("Actor"));
    Node* rt_bot = runtime_root->GetNodeOrNull(NodePath("BotInst"));
    Node* rt_arm = runtime_root->GetNodeOrNull(NodePath("BotInst/Arm"));
    ASSERT_NE(rt_actor, nullptr);
    ASSERT_NE(rt_bot, nullptr);
    ASSERT_NE(rt_arm, nullptr);

    EXPECT_EQ(rt_actor->GetPersistentGroups(), (std::vector<std::string>{"actors"}));
    EXPECT_EQ(rt_actor->GetGroups(), (std::vector<std::string>{"actors"}));
    EXPECT_EQ(rt_bot->GetPersistentGroups(), (std::vector<std::string>{"robots"}));
    EXPECT_EQ(rt_bot->GetGroups(), (std::vector<std::string>{"robots"}));
    EXPECT_TRUE(rt_arm->GetGroups().empty());

    EXPECT_EQ(runtime_tree->GetNodesInGroup("actors"), (std::vector<Node*>{rt_actor}));
    EXPECT_EQ(runtime_tree->GetNodesInGroup("robots"), (std::vector<Node*>{rt_bot}));
    EXPECT_FALSE(runtime_tree->HasGroup("manipulator"));
    EXPECT_FALSE(runtime_tree->HasGroup("editor_only_runtime"));
    EXPECT_FALSE(runtime_tree->HasGroup("editor_bot_runtime"));

    // Edited tree remains isolated with only edited nodes.
    EXPECT_EQ(tree->GetNodesInGroup("actors"), (std::vector<Node*>{actor}));
    EXPECT_EQ(tree->GetNodesInGroup("editor_only_runtime"), (std::vector<Node*>{actor}));

    // 4. Add runtime & persistent groups inside Play Mode: strictly isolated to runtime_tree.
    ASSERT_TRUE(rt_actor->AddToGroup("play_runtime_only", false));
    ASSERT_TRUE(rt_actor->AddToGroup("play_persistent", true));
    ASSERT_TRUE(rt_bot->AddToGroup("play_bot_tag", false));
    EXPECT_EQ(runtime_tree->GetNodesInGroup("play_runtime_only"), (std::vector<Node*>{rt_actor}));
    EXPECT_EQ(runtime_tree->GetNodesInGroup("play_persistent"), (std::vector<Node*>{rt_actor}));
    EXPECT_EQ(runtime_tree->GetNodesInGroup("play_bot_tag"), (std::vector<Node*>{rt_bot}));
    EXPECT_FALSE(tree->HasGroup("play_runtime_only"));
    EXPECT_FALSE(tree->HasGroup("play_persistent"));
    EXPECT_FALSE(tree->HasGroup("play_bot_tag"));

    // 5. Reset clears all Play-time runtime & persistent mutations and restores clean clone.
    EXPECT_EQ(session.ResetWithStatus(root, context.get()), ScenePlayResetResult::Completed);
    SceneTree* reset_tree = session.GetRuntimeTree();
    Node* reset_root = session.GetRuntimeRoot();
    ASSERT_NE(reset_tree, nullptr);
    ASSERT_NE(reset_root, nullptr);

    Node* reset_actor = reset_root->GetNodeOrNull(NodePath("Actor"));
    Node* reset_bot = reset_root->GetNodeOrNull(NodePath("BotInst"));
    Node* reset_arm = reset_root->GetNodeOrNull(NodePath("BotInst/Arm"));
    ASSERT_NE(reset_actor, nullptr);
    ASSERT_NE(reset_bot, nullptr);
    ASSERT_NE(reset_arm, nullptr);

    EXPECT_EQ(reset_tree->GetNodesInGroup("actors"), (std::vector<Node*>{reset_actor}));
    EXPECT_EQ(reset_tree->GetNodesInGroup("robots"), (std::vector<Node*>{reset_bot}));
    EXPECT_TRUE(reset_arm->GetGroups().empty());
    EXPECT_FALSE(reset_tree->HasGroup("play_runtime_only"));
    EXPECT_FALSE(reset_tree->HasGroup("play_persistent"));
    EXPECT_FALSE(reset_tree->HasGroup("play_bot_tag"));
    EXPECT_FALSE(reset_tree->HasGroup("editor_only_runtime"));
    EXPECT_FALSE(reset_tree->HasGroup("editor_bot_runtime"));

    // 6. Stop destroys runtime tree with zero edited-scene contamination.
    session.Stop();
    EXPECT_EQ(actor->GetPersistentGroups(), (std::vector<std::string>{"actors"}));
    EXPECT_TRUE(actor->IsInRuntimeGroup("editor_only_runtime"));
    EXPECT_EQ(bot_inst->GetPersistentGroups(), (std::vector<std::string>{"robots"}));
    EXPECT_TRUE(bot_inst->IsInRuntimeGroup("editor_bot_runtime"));
    EXPECT_TRUE(bot_inst->HasPropertyOverride(NodePath("Arm"), "groups"));
    EXPECT_FALSE(tree->HasGroup("play_runtime_only"));
    EXPECT_FALSE(tree->HasGroup("play_persistent"));
    EXPECT_FALSE(tree->HasGroup("play_bot_tag"));
    EXPECT_EQ(tree->GetNodesInGroup("actors"), (std::vector<Node*>{actor}));
}

TEST_F(TestScenePlaySession, p3_2c_play_script_groups_queries_and_invalid_set_rejection) {
    using namespace gobot;

    auto script = MakeScript("scripts/p3_2c_groups_play.py", R"PY(
from pathlib import Path
import gobot


class Script(gobot.NodeScript):
    def _ready(self):
        ctx = self.context
        root = self.root
        node = self.node
        assert ctx is not None and root is not None and node is not None

        # 1. Runtime tree inherits ONLY persistent groups; edited-tree runtime groups do not leak.
        assert node.groups == ["actors"]
        assert node.persistent_groups == ["actors"]
        assert ctx.has_group("actors") is True
        assert ctx.has_group("editor_only_rt") is False
        assert ctx.groups() == ["actors", "robots"]
        assert [n.name for n in ctx.nodes_in_group("actors")] == ["Actor"]
        assert [n.name for n in ctx.nodes_in_group("robots")] == ["Bot"]
        assert [n.name for n in ctx.nodes_by_type("Node3D", include_derived=True)] == ["EditedRoot", "Actor", "Bot"]
        assert [n.name for n in ctx.nodes_by_type("Node3D", include_derived=False)] == ["EditedRoot", "Actor"]
        assert [n.name for n in root.find_nodes_in_group("robots")] == ["Bot"]
        assert [n.name for n in root.find_nodes_by_type("Robot3D")] == ["Bot"]

        # 2. Invalid group inputs & str/bytes sequence guards must fail cleanly in Play Mode.
        for bad_val, exc_type in [
            ("robots", ValueError),
            (b"robots", ValueError),
            (["ok", " bad"], RuntimeError),
            ([""], RuntimeError),
        ]:
            raised = False
            try:
                node.set("groups", bad_val)
            except exc_type:
                raised = True
            assert raised, f"expected {exc_type.__name__} for {bad_val!r}"
        assert node.persistent_groups == ["actors"]

        # 3. Runtime & persistent mutations stay inside the independent runtime tree.
        node.add_to_group("play_rt", persistent=False)
        assert node.is_in_group("play_rt") is True
        assert "play_rt" in ctx.groups()
        node.set("groups", ["zeta", "alpha", "alpha"])
        assert node.persistent_groups == ["alpha", "zeta"]
        assert node.groups == ["alpha", "play_rt", "zeta"]
        assert node.remove_from_group("play_rt") is True
        assert node.is_in_group("play_rt") is False
        assert node.remove_from_group("missing") is False

        out = Path(ctx.project_path) / "scripts" / "p3_2c_ok.txt"
        out.write_text(",".join(ctx.groups()), encoding="utf-8")
)PY");

    auto* actor = Object::New<Node3D>();
    actor->SetName("Actor");
    ASSERT_TRUE(actor->AddToGroup("actors", true));
    ASSERT_TRUE(actor->AddToGroup("editor_only_rt", false));
    actor->SetScript(script);
    root->AddChild(actor);

    auto* bot = Object::New<Robot3D>();
    bot->SetName("Bot");
    ASSERT_TRUE(bot->AddToGroup("robots", true));
    root->AddChild(bot);

    ASSERT_TRUE(session.Start(root, context.get())) << session.GetLastError();
    EXPECT_EQ(session.GetActiveScriptCount(), 1u);
    EXPECT_EQ(ReadText("scripts/p3_2c_ok.txt"), "alpha,robots,zeta");

    // Edited scene and edited tree remain completely unaffected by Play script mutations.
    EXPECT_EQ(actor->GetPersistentGroups(), (std::vector<std::string>{"actors"}));
    EXPECT_TRUE(actor->IsInRuntimeGroup("editor_only_rt"));
    EXPECT_FALSE(tree->HasGroup("alpha"));
    EXPECT_FALSE(tree->HasGroup("zeta"));
    EXPECT_FALSE(tree->HasGroup("play_rt"));

    session.Stop();
    EXPECT_EQ(actor->GetPersistentGroups(), (std::vector<std::string>{"actors"}));
    EXPECT_TRUE(actor->IsInRuntimeGroup("editor_only_rt"));
}
