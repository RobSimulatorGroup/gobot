#include "gobot/python/python_app_context.hpp"

#include <algorithm>
#include <memory>
#include <mutex>
#include <vector>

#include "gobot/core/config/project_setting.hpp"
#include "gobot/main/engine_context.hpp"
#include "gobot/rendering/headless_render_context.hpp"
#include "gobot/scene/node.hpp"
#include "gobot/scene/scene_initializer.hpp"
#include "gobot/simulation/simulation_server.hpp"
#include "gobot/python/python_script_runner.hpp"

namespace gobot::python {
namespace {

thread_local EngineContext* s_active_app_context = nullptr;
std::mutex& AppContextsMutex() {
    static auto* mutex = new std::mutex();
    return *mutex;
}
std::vector<EngineContext*>& AppContexts() {
    static auto* contexts = new std::vector<EngineContext*>();
    return *contexts;
}

void RegisterAppContext(EngineContext* context) {
    if (context == nullptr) {
        return;
    }
    bool added = false;
    {
        std::lock_guard<std::mutex> lock(AppContextsMutex());
        auto& contexts = AppContexts();
        if (std::find(contexts.begin(), contexts.end(), context) == contexts.end()) {
            contexts.push_back(context);
            added = true;
        }
    }
    if (added) {
        context->SetSceneBindingCallback([context](Node* root, std::uint64_t epoch) {
            if (root != nullptr) {
                PythonScriptRunner::SetSceneScriptContext(context);
                PythonScriptRunner::SetSceneScriptRoot(root, epoch);
            } else {
                PythonScriptRunner::ClearSceneScriptContext(context);
            }
        });
    }
}

void UnregisterAppContext(EngineContext* context) {
    if (context != nullptr) {
        PythonScriptRunner::ClearSceneScriptContext(context);
        context->SetSceneBindingCallback({});
    }
    if (s_active_app_context == context) {
        s_active_app_context = nullptr;
    }
    std::lock_guard<std::mutex> lock(AppContextsMutex());
    auto& contexts = AppContexts();
    contexts.erase(std::remove(contexts.begin(), contexts.end(), context), contexts.end());
}

const Node* RootForNode(const Node* node) {
    const Node* root = node;
    while (root != nullptr && root->GetParent() != nullptr) {
        root = root->GetParent();
    }
    return root;
}

struct OwnedAppContext {
    ProjectSettings* project_settings{nullptr};
    SimulationServer* simulation_server{nullptr};
    std::unique_ptr<EngineContext> context;

    OwnedAppContext() {
        SceneInitializer::Init();
        project_settings = Object::New<ProjectSettings>(false);
        simulation_server = Object::New<SimulationServer>(PhysicsBackendType::Null, false);
        context = std::make_unique<EngineContext>(project_settings, simulation_server);
        RegisterAppContext(context.get());
    }

    ~OwnedAppContext() {
        if (s_active_app_context == context.get()) {
            s_active_app_context = nullptr;
        }
        UnregisterAppContext(context.get());
        context.reset();
        if (simulation_server != nullptr) {
            Object::Delete(simulation_server);
            simulation_server = nullptr;
        }
        Object::Delete(project_settings);
        SceneInitializer::Destroy();
    }
};

struct GobotRuntime {
    ProjectSettings* project_settings{nullptr};
    SimulationServer* app_simulation_server{nullptr};
    std::unique_ptr<EngineContext> app_context;
    std::unique_ptr<HeadlessRenderContext> headless_render_context;
    bool owns_project_settings{false};
    bool owns_simulation_server{false};
    bool scene_initializer_ready{false};

    GobotRuntime() {
        if (ProjectSettings::HasInstance()) {
            project_settings = ProjectSettings::GetInstance();
        } else {
            project_settings = Object::New<ProjectSettings>();
            owns_project_settings = true;
        }
        if (SimulationServer::HasInstance()) {
            app_simulation_server = SimulationServer::GetInstance();
        } else {
            app_simulation_server = Object::New<SimulationServer>(PhysicsBackendType::Null, true);
            owns_simulation_server = true;
        }
        app_context = std::make_unique<EngineContext>(project_settings,
                                                      app_simulation_server);
        RegisterAppContext(app_context.get());
        SceneInitializer::Init();
        scene_initializer_ready = true;
    }

    ~GobotRuntime() {
        UnregisterAppContext(app_context.get());
        app_context.reset();
        headless_render_context.reset();
        if (owns_simulation_server && app_simulation_server != nullptr) {
            Object::Delete(app_simulation_server);
            app_simulation_server = nullptr;
        }
        if (scene_initializer_ready) {
            SceneInitializer::Destroy();
            scene_initializer_ready = false;
        }
        if (owns_project_settings && project_settings != nullptr) {
            Object::Delete(project_settings);
            project_settings = nullptr;
        }
    }

    EngineContext& GetAppContext() {
        return *app_context;
    }

    HeadlessRenderContext& EnsureHeadlessRenderContext() {
        if (!headless_render_context) {
            headless_render_context = std::make_unique<HeadlessRenderContext>();
        }
        return *headless_render_context;
    }

    void ShutdownHeadlessRenderContext() {
        headless_render_context.reset();
    }
};

std::mutex& RuntimeMutex() {
    static auto* mutex = new std::mutex();
    return *mutex;
}

std::unique_ptr<GobotRuntime>& RuntimeStorage() {
    static std::unique_ptr<GobotRuntime> runtime;
    return runtime;
}

GobotRuntime& Runtime() {
    std::lock_guard<std::mutex> lock(RuntimeMutex());
    auto& runtime = RuntimeStorage();
    if (!runtime) runtime = std::make_unique<GobotRuntime>();
    return *runtime;
}

} // namespace

void SetActiveAppContext(EngineContext* context) {
    s_active_app_context = context;
}

void RegisterExternalAppContext(EngineContext* context) {
    RegisterAppContext(context);
}

void UnregisterExternalAppContext(EngineContext* context) {
    if (context != nullptr) {
        std::unique_ptr<GobotRuntime> release_runtime;
        {
            std::lock_guard<std::mutex> lock(RuntimeMutex());
            auto& runtime = RuntimeStorage();
            if (runtime &&
                ((!runtime->owns_project_settings &&
                  runtime->project_settings == context->GetProjectSettings()) ||
                 (!runtime->owns_simulation_server &&
                  runtime->app_simulation_server == context->GetSimulationServer()))) {
                release_runtime = std::move(runtime);
            }
        }
        release_runtime.reset();
    }
    UnregisterAppContext(context);
}

EngineContext& GetActiveAppContext() {
    if (s_active_app_context != nullptr) {
        return *s_active_app_context;
    }
    return Runtime().GetAppContext();
}

EngineContext* GetActiveAppContextOrNull() {
    return s_active_app_context;
}

bool IsAppContextLive(const EngineContext* context) {
    if (context == nullptr) {
        return false;
    }
    std::lock_guard<std::mutex> lock(AppContextsMutex());
    const auto& contexts = AppContexts();
    return std::find(contexts.begin(), contexts.end(), context) != contexts.end();
}

EngineContext* FindAppContextForSceneRoot(const Node* scene_node) {
    const Node* root = RootForNode(scene_node);
    if (root == nullptr) {
        return nullptr;
    }

    std::lock_guard<std::mutex> lock(AppContextsMutex());
    for (EngineContext* context : AppContexts()) {
        if (context != nullptr && RootForNode(context->GetSceneRoot()) == root) {
            return context;
        }
    }
    return nullptr;
}

std::shared_ptr<EngineContext> CreateAppContext() {
    auto owner = std::make_shared<OwnedAppContext>();
    return std::shared_ptr<EngineContext>(owner, owner->context.get());
}

HeadlessRenderContext& EnsureHeadlessRenderContext() {
    return Runtime().EnsureHeadlessRenderContext();
}

void ShutdownHeadlessRenderContext() {
    std::lock_guard<std::mutex> lock(RuntimeMutex());
    auto& runtime = RuntimeStorage();
    if (runtime) {
        runtime->ShutdownHeadlessRenderContext();
    }
}

void ShutdownAppRuntime() {
    std::unique_ptr<GobotRuntime> release_runtime;
    {
        std::lock_guard<std::mutex> lock(RuntimeMutex());
        release_runtime = std::move(RuntimeStorage());
    }
    release_runtime.reset();
}

} // namespace gobot::python
