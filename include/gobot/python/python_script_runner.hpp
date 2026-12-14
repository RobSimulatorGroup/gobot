#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string>

#include "gobot_export.h"
#include "gobot/core/notification_enum.hpp"
#include "gobot/core/object_id.hpp"
#include "gobot/core/ref_counted.hpp"
#include "gobot/physics/physics_types.hpp"

namespace gobot {

class EngineContext;
class Node;
class PythonScript;

namespace python {

struct GOBOT_EXPORT PythonExecutionResult {
    bool ok{false};
    std::string output;
    std::string error;
};

class GOBOT_EXPORT PythonScriptRunner {
public:
    using OutputCallback = std::function<void(const std::string& message, bool is_stderr)>;

    static bool IsAvailable();

    static PythonExecutionResult ExecuteString(const std::string& source,
                                               EngineContext* context = nullptr,
                                               const std::string& filename = "<gobot>");

    static PythonExecutionResult ExecuteFile(const std::string& path,
                                             EngineContext* context = nullptr);

    static void SetSceneScriptContext(EngineContext* context);

    static void SetSceneScriptRoot(Node* root, std::uint64_t scene_epoch = 0);

    static void ClearSceneScriptContext(EngineContext* context);

    static bool IsExecutingSceneScript();

    static Node* GetExecutingSceneScriptRoot();

    static std::uint64_t GetExecutingSceneScriptEpoch();

    static void ExecuteInSceneScriptContext(EngineContext* context,
                                            Node* root,
                                            std::uint64_t scene_epoch,
                                            const std::function<void()>& callback);

    static bool HasSceneScriptInstance(Node* node);

    static PythonExecutionResult GetSceneScriptPlayBackend(
            Node* node,
            std::optional<PhysicsBackendType>* out_backend);

    static PythonExecutionResult AttachSceneScript(Node* node,
                                                   const Ref<PythonScript>& script);

    static PythonExecutionResult AttachSceneScript(Node* node,
                                                   const Ref<PythonScript>& script,
                                                   OutputCallback output_callback);

    static void DetachSceneScript(Node* node);

    static void DetachSceneScript(ObjectID node_id);

    static PythonExecutionResult NotifySceneScript(Node* node,
                                                   NotificationType notification,
                                                   double delta_time);

    static PythonExecutionResult NotifySceneScript(Node* node,
                                                   NotificationType notification,
                                                   double delta_time,
                                                   OutputCallback output_callback);

    // Drain background simulation while scene/render services are still alive.
    static void ShutdownSimulationWorkers();

    static void Shutdown();
};

} // namespace python
} // namespace gobot
