#include <gtest/gtest.h>

#include <Python.h>

#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <thread>

#include "gobot/core/config/project_setting.hpp"
#include "gobot/core/io/python_script.hpp"
#include "gobot/core/notification_enum.hpp"
#include "gobot/main/engine_context.hpp"
#include "gobot/python/python_app_context.hpp"
#include "gobot/python/python_script_runner.hpp"
#include "gobot/scene/node.hpp"
#include "gobot/simulation/simulation_server.hpp"

namespace {

using gobot::EngineContext;
using gobot::MakeRef;
using gobot::Node;
using gobot::NotificationType;
using gobot::Object;
using gobot::ProjectSettings;
using gobot::PythonScript;
using gobot::Ref;
using gobot::SimulationServer;
using gobot::python::PythonScriptRunner;

void ConfigureTestPythonEnvironment() {
    setenv("PYTHONNOUSERSITE", "1", 1);
    setenv("GOBOT_PYTHON_EXECUTABLE", GOBOT_TEST_PYTHON_EXECUTABLE, 1);
    setenv("PYTHONPATH", GOBOT_TEST_PYTHON_PATH, 1);
}

Ref<PythonScript> MakeInlineScript(const std::string& path, const std::string& source) {
    auto script = MakeRef<PythonScript>();
    script->SetPath(path, false);
    script->SetSourceCode(source);
    return script;
}

class PythonScriptRunnerFixture : public testing::Test {
protected:
    void SetUp() override {
        ConfigureTestPythonEnvironment();
        project_settings = Object::New<ProjectSettings>();
        simulation_server = Object::New<SimulationServer>();
        context = std::make_unique<EngineContext>(project_settings, simulation_server);
        gobot::python::RegisterExternalAppContext(context.get());

        const auto* test_info = testing::UnitTest::GetInstance()->current_test_info();
        ASSERT_NE(test_info, nullptr);
        project_path = std::filesystem::temp_directory_path() /
                       (std::string{"gobot_python_script_runner_test_"} + test_info->name());
        std::filesystem::create_directories(project_path);
        ASSERT_TRUE(project_settings->SetProjectPath(project_path.string()));

        root = Object::New<Node>();
        root->SetName("ScriptRunnerRoot");
        context->SetSceneRoot(root, false, "res://scene.jscn");
        PythonScriptRunner::SetSceneScriptContext(context.get());
        PythonScriptRunner::SetSceneScriptRoot(root, 1);
    }

    void TearDown() override {
        if (root != nullptr) {
            PythonScriptRunner::DetachSceneScript(root);
        }
        PythonScriptRunner::ClearSceneScriptContext(context.get());
        gobot::python::UnregisterExternalAppContext(context.get());
        context.reset();
        if (root != nullptr) {
            Object::Delete(root);
            root = nullptr;
        }
        Object::Delete(simulation_server);
        Object::Delete(project_settings);
        std::filesystem::remove_all(project_path);
    }

    ProjectSettings* project_settings{nullptr};
    SimulationServer* simulation_server{nullptr};
    std::unique_ptr<EngineContext> context;
    Node* root{nullptr};
    std::filesystem::path project_path;
};

} // namespace

// Runs first (and in its own process under CTest gtest_discover_tests) before
// any Python execution initializes the embedded interpreter.
TEST(PythonScriptRunnerUninitialized, FastPathsDoNotInitializeInterpreter) {
    ASSERT_EQ(Py_IsInitialized(), 0);

    Node* node = Object::New<Node>();
    node->SetName("UninitNode");

    EXPECT_FALSE(PythonScriptRunner::HasSceneScriptInstance(node));
    const auto notify_result =
            PythonScriptRunner::NotifySceneScript(node, NotificationType::Process, 0.016);
    EXPECT_TRUE(notify_result.ok);
    EXPECT_TRUE(notify_result.output.empty());
    EXPECT_TRUE(notify_result.error.empty());
    PythonScriptRunner::DetachSceneScript(node);

    EXPECT_EQ(Py_IsInitialized(), 0);
    Object::Delete(node);
}

TEST_F(PythonScriptRunnerFixture, ExecuteStringPreservesStdoutStderrAndUnflushedLinesOnException) {
    const auto result = PythonScriptRunner::ExecuteString(R"PY(
import sys
print("exec-line")
print("exec-no-newline", end="")
sys.stderr.write("exec-stderr-no-newline")
raise RuntimeError("exec-boom")
)PY", context.get(), "res://exec_fail.py");

    EXPECT_FALSE(result.ok);
    EXPECT_NE(result.output.find("exec-line"), std::string::npos) << result.output;
    EXPECT_NE(result.output.find("exec-no-newline"), std::string::npos) << result.output;
    EXPECT_NE(result.error.find("exec-stderr-no-newline"), std::string::npos) << result.error;
    EXPECT_NE(result.error.find("exec-boom"), std::string::npos) << result.error;
}

TEST_F(PythonScriptRunnerFixture, AttachSceneScriptPreservesOutputOnException) {
    auto script = MakeInlineScript("res://attach_fail.py", R"PY(
import sys
print("attach-stdout-no-newline", end="")
sys.stderr.write("attach-stderr-no-newline")
raise ValueError("attach-boom")
)PY");

    const auto result = PythonScriptRunner::AttachSceneScript(root, script);

    EXPECT_FALSE(result.ok);
    EXPECT_FALSE(PythonScriptRunner::HasSceneScriptInstance(root));
    EXPECT_NE(result.output.find("attach-stdout-no-newline"), std::string::npos) << result.output;
    EXPECT_NE(result.error.find("attach-stderr-no-newline"), std::string::npos) << result.error;
    EXPECT_NE(result.error.find("attach-boom"), std::string::npos) << result.error;
}

TEST_F(PythonScriptRunnerFixture, NotifySceneScriptPreservesOutputDisablesProcessAndRunsExitTree) {
    auto script = MakeInlineScript("res://notify_fail.py", R"PY(
import sys
import gobot

class Script(gobot.NodeScript):
    def _process(self, delta):
        del delta
        print("proc-stdout-no-newline", end="")
        sys.stderr.write("proc-stderr-no-newline")
        raise RuntimeError("proc-boom")

    def _exit_tree(self):
        print("exit-tree-ran", end="")
)PY");

    const auto attach_result = PythonScriptRunner::AttachSceneScript(root, script);
    ASSERT_TRUE(attach_result.ok) << attach_result.error;
    ASSERT_TRUE(PythonScriptRunner::HasSceneScriptInstance(root));

    const auto first_process =
            PythonScriptRunner::NotifySceneScript(root, NotificationType::Process, 0.016);
    EXPECT_FALSE(first_process.ok);
    EXPECT_NE(first_process.output.find("proc-stdout-no-newline"), std::string::npos)
            << first_process.output;
    EXPECT_NE(first_process.error.find("proc-stderr-no-newline"), std::string::npos)
            << first_process.error;
    EXPECT_NE(first_process.error.find("proc-boom"), std::string::npos) << first_process.error;

    const auto second_process =
            PythonScriptRunner::NotifySceneScript(root, NotificationType::Process, 0.016);
    EXPECT_TRUE(second_process.ok) << second_process.error;
    EXPECT_TRUE(second_process.output.empty()) << second_process.output;

    const auto exit_result =
            PythonScriptRunner::NotifySceneScript(root, NotificationType::ExitTree, 0.0);
    EXPECT_TRUE(exit_result.ok) << exit_result.error;
    EXPECT_NE(exit_result.output.find("exit-tree-ran"), std::string::npos) << exit_result.output;
}

TEST_F(PythonScriptRunnerFixture, ReentrantReplacementDuringOutputCallbackIsNotDisabledByOldException) {
    auto old_script = MakeInlineScript("res://reentrant_old.py", R"PY(
import sys
import gobot

class Script(gobot.NodeScript):
    def _process(self, delta):
        del delta
        print("replace-now")
        print("old-trailing", end="")
        sys.stderr.write("old-stderr")
        raise RuntimeError("old-script-boom")
)PY");

    auto replacement_script = MakeInlineScript("res://reentrant_new.py", R"PY(
import gobot

class Script(gobot.NodeScript):
    def _process(self, delta):
        del delta
        print("new-script-alive", end="")
)PY");

    const auto attach_old = PythonScriptRunner::AttachSceneScript(root, old_script);
    ASSERT_TRUE(attach_old.ok) << attach_old.error;

    bool replaced = false;
    const auto first_process = PythonScriptRunner::NotifySceneScript(
            root,
            NotificationType::Process,
            0.016,
            [&](const std::string& message, bool is_error) {
                if (!is_error && !replaced && message.find("replace-now") != std::string::npos) {
                    replaced = true;
                    const auto attach_new =
                            PythonScriptRunner::AttachSceneScript(root, replacement_script);
                    EXPECT_TRUE(attach_new.ok) << attach_new.error;
                }
            });

    ASSERT_TRUE(replaced);
    EXPECT_FALSE(first_process.ok);
    EXPECT_NE(first_process.output.find("replace-now"), std::string::npos) << first_process.output;
    EXPECT_NE(first_process.output.find("old-trailing"), std::string::npos) << first_process.output;
    EXPECT_NE(first_process.error.find("old-stderr"), std::string::npos) << first_process.error;
    EXPECT_NE(first_process.error.find("old-script-boom"), std::string::npos)
            << first_process.error;

    // The replacement instance must remain enabled and execute normally.
    const auto second_process =
            PythonScriptRunner::NotifySceneScript(root, NotificationType::Process, 0.016);
    EXPECT_TRUE(second_process.ok) << second_process.error;
    EXPECT_NE(second_process.output.find("new-script-alive"), std::string::npos)
            << second_process.output;
}

TEST_F(PythonScriptRunnerFixture, ReentrantAttachDuringAttachOutputCallbackIsNotOverwritten) {
    auto outer_script = MakeInlineScript("res://reentrant_attach_outer.py", R"PY(
import gobot

print("replace-during-attach")

class Script(gobot.NodeScript):
    def _process(self, delta):
        del delta
        print("outer-script-ran", end="")
)PY");

    auto inner_script = MakeInlineScript("res://reentrant_attach_inner.py", R"PY(
import gobot

class Script(gobot.NodeScript):
    def _process(self, delta):
        del delta
        print("inner-script-ran", end="")
)PY");

    bool replaced = false;
    const auto attach_outer = PythonScriptRunner::AttachSceneScript(
            root,
            outer_script,
            [&](const std::string& message, bool is_error) {
                if (!is_error && !replaced &&
                    message.find("replace-during-attach") != std::string::npos) {
                    replaced = true;
                    const auto attach_inner =
                            PythonScriptRunner::AttachSceneScript(root, inner_script);
                    EXPECT_TRUE(attach_inner.ok) << attach_inner.error;
                }
            });

    ASSERT_TRUE(replaced);
    EXPECT_TRUE(attach_outer.ok) << attach_outer.error;
    ASSERT_TRUE(PythonScriptRunner::HasSceneScriptInstance(root));

    const auto process_result =
            PythonScriptRunner::NotifySceneScript(root, NotificationType::Process, 0.016);
    EXPECT_TRUE(process_result.ok) << process_result.error;
    EXPECT_NE(process_result.output.find("inner-script-ran"), std::string::npos)
            << process_result.output;
    EXPECT_EQ(process_result.output.find("outer-script-ran"), std::string::npos)
            << process_result.output;
}

TEST_F(PythonScriptRunnerFixture, ReentrantDetachDuringAttachOutputCallbackPreventsStaleAttach) {
    auto outer_script = MakeInlineScript("res://reentrant_detach_outer.py", R"PY(
import gobot

print("detach-during-attach")

class Script(gobot.NodeScript):
    def _process(self, delta):
        del delta
        print("stale-outer-ran", end="")
)PY");

    bool detached = false;
    const auto attach_outer = PythonScriptRunner::AttachSceneScript(
            root,
            outer_script,
            [&](const std::string& message, bool is_error) {
                if (!is_error && !detached &&
                    message.find("detach-during-attach") != std::string::npos) {
                    detached = true;
                    PythonScriptRunner::DetachSceneScript(root);
                }
            });

    ASSERT_TRUE(detached);
    EXPECT_TRUE(attach_outer.ok) << attach_outer.error;
    EXPECT_FALSE(PythonScriptRunner::HasSceneScriptInstance(root));
}

TEST_F(PythonScriptRunnerFixture, ReentrantAttachDuringOldInstanceDestructionIsNotOverwritten) {
    auto old_script = MakeInlineScript("res://reentrant_dtor_old.py", R"PY(
import gobot

class Script(gobot.NodeScript):
    def __del__(self):
        print("replace-during-old-dtor")
)PY");

    auto outer_script = MakeInlineScript("res://reentrant_dtor_outer.py", R"PY(
import gobot

print("outer-script-body-ran")

class Script(gobot.NodeScript):
    def _process(self, delta):
        del delta
        print("outer-script-ran", end="")
)PY");

    auto inner_script = MakeInlineScript("res://reentrant_dtor_inner.py", R"PY(
import gobot

class Script(gobot.NodeScript):
    def _process(self, delta):
        del delta
        print("inner-script-ran", end="")
)PY");

    ASSERT_TRUE(PythonScriptRunner::AttachSceneScript(root, old_script).ok);

    bool replaced = false;
    const auto attach_outer = PythonScriptRunner::AttachSceneScript(
            root,
            outer_script,
            [&](const std::string& message, bool is_error) {
                if (!is_error && !replaced &&
                    message.find("replace-during-old-dtor") != std::string::npos) {
                    replaced = true;
                    const auto attach_inner =
                            PythonScriptRunner::AttachSceneScript(root, inner_script);
                    EXPECT_TRUE(attach_inner.ok) << attach_inner.error;
                }
            });

    ASSERT_TRUE(replaced);
    EXPECT_TRUE(attach_outer.ok) << attach_outer.error;
    EXPECT_EQ(attach_outer.output.find("outer-script-body-ran"), std::string::npos)
            << attach_outer.output;
    ASSERT_TRUE(PythonScriptRunner::HasSceneScriptInstance(root));

    const auto process_result =
            PythonScriptRunner::NotifySceneScript(root, NotificationType::Process, 0.016);
    EXPECT_TRUE(process_result.ok) << process_result.error;
    EXPECT_NE(process_result.output.find("inner-script-ran"), std::string::npos)
            << process_result.output;
    EXPECT_EQ(process_result.output.find("outer-script-ran"), std::string::npos)
            << process_result.output;
}

TEST_F(PythonScriptRunnerFixture, ReentrantDetachDuringOldInstanceDestructionPreventsStaleAttach) {
    auto old_script = MakeInlineScript("res://reentrant_dtor_detach_old.py", R"PY(
import gobot

class Script(gobot.NodeScript):
    def __del__(self):
        print("detach-during-old-dtor")
)PY");

    auto outer_script = MakeInlineScript("res://reentrant_dtor_detach_outer.py", R"PY(
import gobot

print("outer-detach-body-ran")

class Script(gobot.NodeScript):
    def _process(self, delta):
        del delta
        print("stale-outer-ran", end="")
)PY");

    ASSERT_TRUE(PythonScriptRunner::AttachSceneScript(root, old_script).ok);

    bool detached = false;
    const auto attach_outer = PythonScriptRunner::AttachSceneScript(
            root,
            outer_script,
            [&](const std::string& message, bool is_error) {
                if (!is_error && !detached &&
                    message.find("detach-during-old-dtor") != std::string::npos) {
                    detached = true;
                    PythonScriptRunner::DetachSceneScript(root);
                }
            });

    ASSERT_TRUE(detached);
    EXPECT_TRUE(attach_outer.ok) << attach_outer.error;
    EXPECT_EQ(attach_outer.output.find("outer-detach-body-ran"), std::string::npos)
            << attach_outer.output;
    EXPECT_FALSE(PythonScriptRunner::HasSceneScriptInstance(root));
}

TEST_F(PythonScriptRunnerFixture, ConcurrentHasSceneScriptInstanceWithoutOuterGil) {
    auto script = MakeInlineScript("res://concurrent_script.py", R"PY(
import gobot

class Script(gobot.NodeScript):
    def _process(self, delta):
        del delta
)PY");

    ASSERT_TRUE(PythonScriptRunner::AttachSceneScript(root, script).ok);

    std::atomic<bool> done{false};
    std::thread reader([&]() {
        while (!done.load(std::memory_order_acquire)) {
            (void)PythonScriptRunner::HasSceneScriptInstance(root);
        }
    });

    for (int i = 0; i < 40; ++i) {
        ASSERT_TRUE(PythonScriptRunner::AttachSceneScript(root, script).ok);
        ASSERT_TRUE(PythonScriptRunner::NotifySceneScript(root, NotificationType::Process, 0.016).ok);
        PythonScriptRunner::DetachSceneScript(root);
    }

    done.store(true, std::memory_order_release);
    reader.join();
}
