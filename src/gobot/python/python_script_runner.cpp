#include "gobot/python/python_script_runner.hpp"

#include <cstdlib>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <sstream>
#include <unordered_map>
#include <utility>

#include <pybind11/embed.h>

#include "gobot/core/config/project_setting.hpp"
#include "gobot/core/io/python_script.hpp"
#include "gobot/core/object.hpp"
#include "gobot/main/engine_context.hpp"
#include "gobot/python/python_app_context.hpp"
#include "gobot/python/python_binding_registry.hpp"
#include "gobot/scene/node.hpp"

namespace gobot::python {
namespace {

namespace py = pybind11;

py::object MakeContextHandle();

class SourceLocationWriter {
public:
    using FlushCallback = std::function<void(const std::string&)>;

    explicit SourceLocationWriter(std::string default_filename,
                                  FlushCallback flush_callback = {}) :
            default_filename_(std::move(default_filename)),
            flush_callback_(std::move(flush_callback)) {}

    void Write(const std::string& text) {
        for (char character : text) {
            pending_line_.push_back(character);
            if (character == '\n') {
                FlushPendingLine();
            }
        }
    }

    void Flush() {
        FlushPendingLine();
    }

    std::string GetValue() const {
        return buffer_.str();
    }

private:
    std::pair<std::string, int> CurrentSourceLocation() const {
        PyFrameObject* frame = PyEval_GetFrame();
        if (frame == nullptr) {
            return {default_filename_, 0};
        }

        PyCodeObject* code = PyFrame_GetCode(frame);
        if (code == nullptr) {
            return {default_filename_, PyFrame_GetLineNumber(frame)};
        }

        py::object filename_object = py::reinterpret_borrow<py::object>(code->co_filename);
        std::string filename = py::cast<std::string>(filename_object);
        Py_DECREF(code);
        if (filename.empty()) {
            filename = default_filename_;
        }

        return {filename, PyFrame_GetLineNumber(frame)};
    }

    void FlushPendingLine() {
        if (pending_line_.empty()) {
            return;
        }

        std::stringstream formatted_line;
        const bool only_newline = pending_line_ == "\n";
        if (!only_newline) {
            auto [filename, line] = CurrentSourceLocation();
            formatted_line << "[" << filename;
            if (line > 0) {
                formatted_line << ":" << line;
            }
            formatted_line << "] ";
        }
        formatted_line << pending_line_;
        std::string text = formatted_line.str();
        buffer_ << text;
        if (flush_callback_) {
            try {
                flush_callback_(text);
            } catch (...) {
                // Diagnostic output must not change script execution behavior.
            }
        }
        pending_line_.clear();
    }

    std::string default_filename_;
    std::string pending_line_;
    std::stringstream buffer_;
    FlushCallback flush_callback_;
};

py::object MakeWriterObject(const std::shared_ptr<SourceLocationWriter>& writer) {
    py::object object = py::module_::import("types").attr("SimpleNamespace")();
    object.attr("write") = py::cpp_function([writer](const std::string& text) {
        writer->Write(text);
    });
    object.attr("flush") = py::cpp_function([writer]() {
        writer->Flush();
    });
    return object;
}

class ScopedPythonOutputCapture {
public:
    explicit ScopedPythonOutputCapture(
            const std::string& filename,
            const PythonScriptRunner::OutputCallback& output_callback = {}) :
            stdout_writer_(std::make_shared<SourceLocationWriter>(
                    filename,
                    [output_callback](const std::string& message) {
                        if (output_callback) {
                            output_callback(message, false);
                        }
                    })),
            stderr_writer_(std::make_shared<SourceLocationWriter>(
                    filename,
                    [output_callback](const std::string& message) {
                        if (output_callback) {
                            output_callback(message, true);
                        }
                    })) {
        py::module_ contextlib = py::module_::import("contextlib");
        stdout_buffer_ = MakeWriterObject(stdout_writer_);
        stderr_buffer_ = MakeWriterObject(stderr_writer_);
        stdout_redirect_ = contextlib.attr("redirect_stdout")(stdout_buffer_);
        stderr_redirect_ = contextlib.attr("redirect_stderr")(stderr_buffer_);
        stdout_redirect_.attr("__enter__")();
        stderr_redirect_.attr("__enter__")();
        active_ = true;
    }

    ~ScopedPythonOutputCapture() {
        try {
            Close();
        } catch (...) {
        }
    }

    void Close() {
        if (!active_) {
            return;
        }
        active_ = false;
        try {
            stderr_redirect_.attr("__exit__")(py::none(), py::none(), py::none());
        } catch (...) {
        }
        try {
            stdout_redirect_.attr("__exit__")(py::none(), py::none(), py::none());
        } catch (...) {
        }
        stdout_writer_->Flush();
        stderr_writer_->Flush();
    }

    std::string GetOutput() const {
        return stdout_writer_->GetValue();
    }

    std::string GetError() const {
        return stderr_writer_->GetValue();
    }

private:
    std::shared_ptr<SourceLocationWriter> stdout_writer_;
    std::shared_ptr<SourceLocationWriter> stderr_writer_;
    py::object stdout_buffer_;
    py::object stderr_buffer_;
    py::object stdout_redirect_;
    py::object stderr_redirect_;
    bool active_{false};
};

bool& InterpreterStartedByRunner() {
    static bool started = false;
    return started;
}

PyThreadState*& RunnerThreadState() {
    static PyThreadState* state = nullptr;
    return state;
}

EngineContext*& SceneScriptContext() {
    static thread_local EngineContext* context = nullptr;
    return context;
}

Node*& SceneScriptRoot() {
    static thread_local Node* root = nullptr;
    return root;
}

std::uint64_t& SceneScriptEpoch() {
    static thread_local std::uint64_t epoch = 0;
    return epoch;
}

bool& ExecutingSceneScript() {
    static thread_local bool executing = false;
    return executing;
}

class ScopedSceneScriptExecution {
public:
    ScopedSceneScriptExecution() {
        previous_ = ExecutingSceneScript();
        ExecutingSceneScript() = true;
    }

    ~ScopedSceneScriptExecution() {
        ExecutingSceneScript() = previous_;
    }

private:
    bool previous_{false};
};

class ScopedSceneScriptCallbackContext {
public:
    ScopedSceneScriptCallbackContext(EngineContext* context,
                                     Node* root,
                                     std::uint64_t scene_epoch)
        : previous_script_context_(SceneScriptContext()),
          previous_script_root_(SceneScriptRoot()),
          previous_script_epoch_(SceneScriptEpoch()),
          previous_active_context_(GetActiveAppContextOrNull()),
          project_scope_(context == nullptr ? nullptr : context->GetProjectSettings()) {
        SceneScriptContext() = context;
        SceneScriptRoot() = root;
        SceneScriptEpoch() = scene_epoch;
        SetActiveAppContext(context);
    }

    ~ScopedSceneScriptCallbackContext() {
        SetActiveAppContext(previous_active_context_);
        SceneScriptContext() = previous_script_context_;
        SceneScriptRoot() = previous_script_root_;
        SceneScriptEpoch() = previous_script_epoch_;
    }

private:
    EngineContext* previous_script_context_{nullptr};
    Node* previous_script_root_{nullptr};
    std::uint64_t previous_script_epoch_{0};
    EngineContext* previous_active_context_{nullptr};
    ProjectSettings::Scope project_scope_;
};

struct SceneScriptInstance {
    py::object instance;
    std::string path;
    bool disabled{false};
};

std::unordered_map<ObjectID, SceneScriptInstance>& SceneScriptInstances() {
    static auto* instances = new std::unordered_map<ObjectID, SceneScriptInstance>();
    return *instances;
}

std::unordered_map<ObjectID, std::uint64_t>& ActiveSceneScriptAttachTokens() {
    static auto* tokens = new std::unordered_map<ObjectID, std::uint64_t>();
    return *tokens;
}

class ScopedSceneScriptAttachToken {
public:
    explicit ScopedSceneScriptAttachToken(ObjectID node_id) : node_id_(node_id) {
        static std::uint64_t next_token = 0;
        token_ = ++next_token;
        ActiveSceneScriptAttachTokens()[node_id_] = token_;
    }

    ~ScopedSceneScriptAttachToken() {
        auto& tokens = ActiveSceneScriptAttachTokens();
        auto iter = tokens.find(node_id_);
        if (iter != tokens.end() && iter->second == token_) {
            tokens.erase(iter);
        }
    }

    bool IsCurrent() const {
        const auto& tokens = ActiveSceneScriptAttachTokens();
        const auto iter = tokens.find(node_id_);
        return iter != tokens.end() && iter->second == token_;
    }

private:
    ObjectID node_id_;
    std::uint64_t token_{0};
};

py::dict& ScriptGlobals() {
    static auto* globals = new py::dict();
    return *globals;
}

void EnsureInterpreter() {
    if (Py_IsInitialized()) {
        return;
    }

    setenv("PYTHONNOUSERSITE", "1", 1);
#if PY_VERSION_HEX >= PYBIND11_PYCONFIG_SUPPORT_PY_VERSION_HEX
    PyConfig config;
    PyConfig_InitPythonConfig(&config);
    config.parse_argv = 0;
    config.install_signal_handlers = 1;
    config.user_site_directory = 0;

    if (const char* python_executable = std::getenv("GOBOT_PYTHON_EXECUTABLE");
        python_executable != nullptr && python_executable[0] != '\0') {
        PyStatus status = PyConfig_SetBytesString(&config, &config.program_name, python_executable);
        if (PyStatus_Exception(status)) {
            PyConfig_Clear(&config);
            throw std::runtime_error("Failed to configure embedded Python program_name");
        }

        status = PyConfig_SetBytesString(&config, &config.executable, python_executable);
        if (PyStatus_Exception(status)) {
            PyConfig_Clear(&config);
            throw std::runtime_error("Failed to configure embedded Python executable");
        }
    }

    if (const char* python_home = std::getenv("GOBOT_PYTHON_HOME");
        python_home != nullptr && python_home[0] != '\0') {
        PyStatus status = PyConfig_SetBytesString(&config, &config.home, python_home);
        if (PyStatus_Exception(status)) {
            PyConfig_Clear(&config);
            throw std::runtime_error("Failed to configure embedded Python home");
        }
    }

    py::initialize_interpreter(&config);
#else
    Py_NoUserSiteDirectory = 1;
    py::initialize_interpreter();
#endif
    InterpreterStartedByRunner() = true;
    // Initialization acquires the GIL. Holding that initial acquisition across
    // editor frames would prevent any provider worker from entering Python.
    RunnerThreadState() = PyEval_SaveThread();
}

void AddProjectPathToSysPath(EngineContext* context) {
    if (context == nullptr || context->GetProjectPath().empty()) {
        return;
    }

    py::module_ sys = py::module_::import("sys");
    py::list path = sys.attr("path");
    const std::string project_path = context->GetProjectPath();
    for (const py::handle item : path) {
        if (py::cast<std::string>(item) == project_path) {
            return;
        }
    }
    path.insert(0, project_path);
}

std::string SanitizeModuleName(std::string value) {
    for (char& character : value) {
        const bool valid =
                (character >= 'a' && character <= 'z') ||
                (character >= 'A' && character <= 'Z') ||
                (character >= '0' && character <= '9') ||
                character == '_';
        if (!valid) {
            character = '_';
        }
    }
    if (value.empty() || (value[0] >= '0' && value[0] <= '9')) {
        value.insert(value.begin(), '_');
    }
    return value;
}

std::string ModuleNameForScript(const PythonScript& script) {
    const std::string path = script.GetPath();
    if (!path.empty()) {
        return "__gobot_script_" + SanitizeModuleName(path);
    }
    return "__gobot_script_builtin_" +
           std::to_string(static_cast<std::uint64_t>(script.GetInstanceId()));
}

Node* FindRoot(Node* node) {
    if (SceneScriptRoot() != nullptr) {
        return SceneScriptRoot();
    }
    if (SceneScriptContext() != nullptr && SceneScriptContext()->GetSceneRoot() != nullptr) {
        return SceneScriptContext()->GetSceneRoot();
    }
    Node* root = node;
    while (root != nullptr && root->GetParent() != nullptr) {
        root = root->GetParent();
    }
    return root;
}

py::object MakeNodeHandle(Node* node) {
    py::module_ gobot = py::module_::import("gobot");
    py::object context = MakeContextHandle();
    return gobot.attr("_node_from_id")(static_cast<std::uint64_t>(node->GetInstanceId()), context);
}

py::object MakeContextHandle() {
    py::module_ gobot = py::module_::import("gobot");
    return gobot.attr("app").attr("context")();
}

py::object CreateNodeScriptInstance(Node* node, const Ref<PythonScript>& script) {
    const std::string filename = script->GetPath().empty() ? "<gobot-node-script>" : script->GetPath();
    const std::string module_name = ModuleNameForScript(*script.Get());
    py::module_ sys = py::module_::import("sys");
    py::dict modules = sys.attr("modules");
    modules.attr("pop")(module_name.c_str(), py::none());

    py::module_ module = py::module_::import("types").attr("ModuleType")(module_name);
    const auto* settings = ProjectSettings::GetInstance();
    module.attr("__file__") = settings ? settings->GlobalizePath(filename) : filename;
    modules[module_name.c_str()] = module;

    py::module_ builtins = py::module_::import("builtins");
    py::object code = builtins.attr("compile")(script->GetSourceCode(), filename, "exec");
    builtins.attr("exec")(code, module.attr("__dict__"));

    if (!py::hasattr(module, "Script")) {
        throw std::runtime_error("Python node script '" + filename + "' must define class Script");
    }

    py::object instance = module.attr("Script")();
    if (!py::hasattr(instance, "_attach")) {
        throw std::runtime_error("Python node script '" + filename +
                                 "' Script class must inherit gobot.NodeScript");
    }

    Node* root = FindRoot(node);
    py::object root_object = root != nullptr ? MakeNodeHandle(root) : py::none();
    instance.attr("_attach")(MakeNodeHandle(node), root_object, MakeContextHandle());
    return instance;
}

bool HasCallable(const py::object& object, const char* name) {
    if (!py::hasattr(object, name)) {
        return false;
    }
    return py::isinstance<py::function>(object.attr(name)) ||
           py::hasattr(object.attr(name), "__call__");
}

class ScopedActiveAppContext {
public:
    explicit ScopedActiveAppContext(EngineContext* context)
        : previous_(GetActiveAppContextOrNull()) {
        SetActiveAppContext(context);
    }

    ~ScopedActiveAppContext() {
        SetActiveAppContext(previous_);
    }

private:
    EngineContext* previous_{nullptr};
};

std::string CombineErrorOutput(const std::string& captured_error,
                               const std::string& exception_message) {
    if (captured_error.empty()) {
        return exception_message;
    }
    if (exception_message.empty()) {
        return captured_error;
    }
    if (captured_error.back() == '\n') {
        return captured_error + exception_message;
    }
    return captured_error + "\n" + exception_message;
}

PythonExecutionResult ExecuteCompiledCode(const std::string& source,
                                          EngineContext* context,
                                          const std::string& filename) {
    PythonExecutionResult result;
    ProjectSettings::Scope project_scope(context == nullptr ? nullptr : context->GetProjectSettings());

    try {
        EnsureInterpreter();
    } catch (const std::exception& error) {
        result.ok = false;
        result.error = error.what();
        return result;
    }

    py::gil_scoped_acquire gil;
    ScopedActiveAppContext active_context_scope(context);

    try {
        py::module_::import("gobot");
        AddProjectPathToSysPath(context);

        py::dict& globals = ScriptGlobals();
        globals["__name__"] = "__main__";
        globals["__file__"] = filename;

        ScopedPythonOutputCapture output_capture(filename);
        try {
            py::module_ builtins = py::module_::import("builtins");
            py::object code = builtins.attr("compile")(source, filename, "exec");
            builtins.attr("exec")(code, globals);
            output_capture.Close();
            result.output = output_capture.GetOutput();
            result.error = output_capture.GetError();
            result.ok = true;
        } catch (const py::error_already_set& error) {
            output_capture.Close();
            result.ok = false;
            result.output = output_capture.GetOutput();
            result.error = CombineErrorOutput(output_capture.GetError(), error.what());
        } catch (const std::exception& error) {
            output_capture.Close();
            result.ok = false;
            result.output = output_capture.GetOutput();
            result.error = CombineErrorOutput(output_capture.GetError(), error.what());
        }
    } catch (const py::error_already_set& error) {
        result.ok = false;
        result.error = error.what();
    } catch (const std::exception& error) {
        result.ok = false;
        result.error = error.what();
    }

    return result;
}

} // namespace

bool PythonScriptRunner::IsAvailable() {
    return true;
}

PythonExecutionResult PythonScriptRunner::ExecuteString(const std::string& source,
                                                        EngineContext* context,
                                                        const std::string& filename) {
    return ExecuteCompiledCode(source, context, filename);
}

PythonExecutionResult PythonScriptRunner::ExecuteFile(const std::string& path,
                                                      EngineContext* context) {
    std::ifstream stream(path);
    if (!stream) {
        return {false, "", "Cannot open Python script: " + path};
    }

    std::stringstream buffer;
    buffer << stream.rdbuf();
    return ExecuteString(buffer.str(), context, path);
}

void PythonScriptRunner::SetSceneScriptContext(EngineContext* context) {
    SceneScriptContext() = context;
}

void PythonScriptRunner::SetSceneScriptRoot(Node* root, std::uint64_t scene_epoch) {
    SceneScriptRoot() = root;
    SceneScriptEpoch() = scene_epoch;
}

void PythonScriptRunner::ClearSceneScriptContext(EngineContext* context) {
    if (SceneScriptContext() == context) {
        SceneScriptContext() = nullptr;
        SceneScriptRoot() = nullptr;
        SceneScriptEpoch() = 0;
    }
}

bool PythonScriptRunner::IsExecutingSceneScript() {
    return ExecutingSceneScript();
}

Node* PythonScriptRunner::GetExecutingSceneScriptRoot() {
    return IsExecutingSceneScript() ? SceneScriptRoot() : nullptr;
}

std::uint64_t PythonScriptRunner::GetExecutingSceneScriptEpoch() {
    return IsExecutingSceneScript() ? SceneScriptEpoch() : 0;
}

void PythonScriptRunner::ExecuteInSceneScriptContext(
        EngineContext* context,
        Node* root,
        std::uint64_t scene_epoch,
        const std::function<void()>& callback) {
    if (!callback) {
        return;
    }
    ScopedSceneScriptCallbackContext callback_context(context, root, scene_epoch);
    ScopedSceneScriptExecution scoped_execution;
    callback();
}

bool PythonScriptRunner::HasSceneScriptInstance(Node* node) {
    if (node == nullptr || !Py_IsInitialized()) {
        return false;
    }
    py::gil_scoped_acquire gil;
    return SceneScriptInstances().find(node->GetInstanceId()) != SceneScriptInstances().end();
}

PythonExecutionResult PythonScriptRunner::GetSceneScriptPlayBackend(
        Node* node,
        std::optional<PhysicsBackendType>* out_backend) {
    PythonExecutionResult result;
    if (out_backend != nullptr) {
        out_backend->reset();
    }
    if (node == nullptr || !Py_IsInitialized()) {
        result.ok = true;
        return result;
    }

    py::gil_scoped_acquire gil;
    const auto instance_iter = SceneScriptInstances().find(node->GetInstanceId());
    if (instance_iter == SceneScriptInstances().end()) {
        result.ok = true;
        return result;
    }

    ScopedActiveAppContext active_context_scope(SceneScriptContext());
    ProjectSettings::Scope project_scope(SceneScriptContext() == nullptr ? nullptr :
                                         SceneScriptContext()->GetProjectSettings());
    try {
        ScopedSceneScriptExecution scoped_execution;
        py::object instance = instance_iter->second.instance;
        if (!py::hasattr(instance, "play_backend")) {
            result.ok = true;
            return result;
        }
        py::object declared = instance.attr("play_backend");
        if (declared.is_none()) {
            result.ok = true;
            return result;
        }
        if (!py::isinstance<PhysicsBackendType>(declared)) {
            result.ok = false;
            result.error = "Script attribute 'play_backend' must be None or gobot.PhysicsBackendType.";
            return result;
        }
        if (out_backend != nullptr) {
            *out_backend = declared.cast<PhysicsBackendType>();
        }
        result.ok = true;
    } catch (const py::error_already_set& error) {
        result.ok = false;
        result.error = error.what();
    } catch (const std::exception& error) {
        result.ok = false;
        result.error = error.what();
    }
    return result;
}

PythonExecutionResult PythonScriptRunner::AttachSceneScript(Node* node,
                                                            const Ref<PythonScript>& script) {
    return AttachSceneScript(node, script, {});
}

PythonExecutionResult PythonScriptRunner::AttachSceneScript(Node* node,
                                                            const Ref<PythonScript>& script,
                                                            OutputCallback output_callback) {
    PythonExecutionResult result;

    if (node == nullptr || !script.IsValid()) {
        result.ok = true;
        return result;
    }

    try {
        EnsureInterpreter();
    } catch (const std::exception& error) {
        result.ok = false;
        result.error = error.what();
        return result;
    }

    py::gil_scoped_acquire gil;
    ScopedActiveAppContext active_context_scope(SceneScriptContext());
    ProjectSettings::Scope project_scope(SceneScriptContext() == nullptr ? nullptr :
                                         SceneScriptContext()->GetProjectSettings());

    try {
        py::module_::import("gobot");
        AddProjectPathToSysPath(SceneScriptContext());

        const ObjectID node_id = node->GetInstanceId();
        ScopedPythonOutputCapture output_capture(
                script->GetPath().empty() ? "<gobot-node-script>" : script->GetPath(),
                output_callback);
        try {
            ScopedSceneScriptAttachToken attach_token(node_id);
            ScopedSceneScriptExecution scoped_execution;
            {
                // Extract the previous instance before releasing it so any reentrant
                // AttachSceneScript/DetachSceneScript from __del__ observes a valid map
                // and invalidates attach_token.
                py::object previous_instance;
                auto& instances = SceneScriptInstances();
                if (auto iter = instances.find(node_id); iter != instances.end()) {
                    previous_instance = std::move(iter->second.instance);
                    instances.erase(iter);
                }
            }
            if (attach_token.IsCurrent()) {
                py::object instance = CreateNodeScriptInstance(node, script);
                if (attach_token.IsCurrent()) {
                    SceneScriptInstances()[node_id] =
                            SceneScriptInstance{std::move(instance), script->GetPath(), false};
                }
            }
            output_capture.Close();
            result.output = output_capture.GetOutput();
            result.error = output_capture.GetError();
            result.ok = true;
        } catch (const py::error_already_set& error) {
            output_capture.Close();
            result.ok = false;
            result.output = output_capture.GetOutput();
            result.error = CombineErrorOutput(output_capture.GetError(), error.what());
        } catch (const std::exception& error) {
            output_capture.Close();
            result.ok = false;
            result.output = output_capture.GetOutput();
            result.error = CombineErrorOutput(output_capture.GetError(), error.what());
        }
    } catch (const py::error_already_set& error) {
        result.ok = false;
        result.error = error.what();
    } catch (const std::exception& error) {
        result.ok = false;
        result.error = error.what();
    }

    return result;
}

void PythonScriptRunner::DetachSceneScript(Node* node) {
    if (node == nullptr) {
        return;
    }
    DetachSceneScript(node->GetInstanceId());
}

void PythonScriptRunner::DetachSceneScript(ObjectID node_id) {
    if (!node_id.IsValid() || !Py_IsInitialized()) {
        return;
    }
    py::gil_scoped_acquire gil;
    ActiveSceneScriptAttachTokens().erase(node_id);
    py::object previous_instance;
    auto& instances = SceneScriptInstances();
    if (auto iter = instances.find(node_id); iter != instances.end()) {
        previous_instance = std::move(iter->second.instance);
        instances.erase(iter);
    }
}

PythonExecutionResult PythonScriptRunner::NotifySceneScript(Node* node,
                                                            NotificationType notification,
                                                            double delta_time) {
    return NotifySceneScript(node, notification, delta_time, {});
}

PythonExecutionResult PythonScriptRunner::NotifySceneScript(Node* node,
                                                            NotificationType notification,
                                                            double delta_time,
                                                            OutputCallback output_callback) {
    PythonExecutionResult result;
    if (node == nullptr || !Py_IsInitialized()) {
        result.ok = true;
        return result;
    }

    const ObjectID node_id = node->GetInstanceId();
    py::gil_scoped_acquire gil;

    auto instance_iter = SceneScriptInstances().find(node_id);
    if (instance_iter == SceneScriptInstances().end() ||
        (instance_iter->second.disabled && notification != NotificationType::ExitTree)) {
        result.ok = true;
        return result;
    }

    // Copy instance handle and metadata by value so reentrant output callbacks or
    // script actions that detach/replace the node's script cannot invalidate references.
    py::object instance = instance_iter->second.instance;
    const std::string script_path = instance_iter->second.path.empty()
            ? "<gobot-node-script>"
            : instance_iter->second.path;

    ScopedActiveAppContext active_context_scope(SceneScriptContext());
    ProjectSettings::Scope project_scope(SceneScriptContext() == nullptr ? nullptr :
                                         SceneScriptContext()->GetProjectSettings());

    auto disable_matching_instance = [&]() {
        auto current_iter = SceneScriptInstances().find(node_id);
        if (current_iter != SceneScriptInstances().end() &&
            current_iter->second.instance.is(instance)) {
            current_iter->second.disabled = true;
        }
    };

    try {
        AddProjectPathToSysPath(SceneScriptContext());
        ScopedPythonOutputCapture output_capture(script_path, output_callback);
        try {
            ScopedSceneScriptExecution scoped_execution;
            switch (notification) {
                case NotificationType::Ready:
                    if (HasCallable(instance, "_ready")) {
                        instance.attr("_ready")();
                    }
                    break;
                case NotificationType::Process:
                    if (HasCallable(instance, "_process")) {
                        instance.attr("_process")(delta_time);
                    }
                    break;
                case NotificationType::PhysicsProcess:
                    if (HasCallable(instance, "_physics_process")) {
                        instance.attr("_physics_process")(delta_time);
                    }
                    break;
                case NotificationType::ExitTree:
                    if (HasCallable(instance, "_exit_tree")) {
                        instance.attr("_exit_tree")();
                    }
                    break;
                default:
                    break;
            }
            output_capture.Close();
            result.output = output_capture.GetOutput();
            result.error = output_capture.GetError();
            result.ok = true;
        } catch (const py::error_already_set& error) {
            output_capture.Close();
            disable_matching_instance();
            result.ok = false;
            result.output = output_capture.GetOutput();
            result.error = CombineErrorOutput(output_capture.GetError(), error.what());
        } catch (const std::exception& error) {
            output_capture.Close();
            disable_matching_instance();
            result.ok = false;
            result.output = output_capture.GetOutput();
            result.error = CombineErrorOutput(output_capture.GetError(), error.what());
        }
    } catch (const py::error_already_set& error) {
        disable_matching_instance();
        result.ok = false;
        result.error = error.what();
    } catch (const std::exception& error) {
        disable_matching_instance();
        result.ok = false;
        result.error = error.what();
    }

    return result;
}

void PythonScriptRunner::ShutdownSimulationWorkers() {
    if (!Py_IsInitialized()) return;
    py::gil_scoped_acquire gil;
    py::dict modules = py::module_::import("sys").attr("modules");
    if (modules.contains("gobot.sim.runtime"))
        modules["gobot.sim.runtime"].attr("_shutdown_all")();
}

void PythonScriptRunner::Shutdown() {
    if (InterpreterStartedByRunner() && Py_IsInitialized()) {
        PyEval_RestoreThread(RunnerThreadState());
        RunnerThreadState() = nullptr;
        {
            // Workers must finish Python callbacks and release their SDKs while
            // the interpreter is still running, before Python starts finalizing.
            ShutdownSimulationWorkers();
            ActiveSceneScriptAttachTokens().clear();
            SceneScriptInstances().clear();
            ScriptGlobals().clear();
            SetActiveAppContext(nullptr);
            ShutdownAppRuntime();
        }
        py::finalize_interpreter();
        InterpreterStartedByRunner() = false;
    }
}

} // namespace gobot::python
