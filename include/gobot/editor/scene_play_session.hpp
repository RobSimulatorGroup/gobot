#pragma once

#include <functional>
#include <optional>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "gobot/core/object_id.hpp"
#include "gobot/core/ref_counted.hpp"
#include "gobot/physics/physics_types.hpp"
#include "gobot/python/python_script_runner.hpp"

namespace gobot {

class EngineContext;
class Node;
class PythonScript;
class Resource;
class SceneTree;

enum class ScenePlayResetResult {
    Failed = 0,
    Completed = 1,
    Deferred = 2,
};

struct ScenePlayStartOptions {
    bool run_node_scripts{true};
    std::optional<PhysicsBackendType> override_backend{std::nullopt};
};

class GOBOT_EXPORT ScenePlaySession {
public:
    using ScriptOutputCallback = std::function<void(const std::string& message,
                                                    bool is_stderr,
                                                    const std::string& source)>;
    using BeforeRuntimeDestroyCallback = std::function<void()>;

    ScenePlaySession() = default;

    ~ScenePlaySession();

    [[nodiscard]] bool IsRunning() const { return running_; }

    [[nodiscard]] bool IsStarting() const { return starting_; }

    [[nodiscard]] bool IsStopping() const { return stopping_; }

    [[nodiscard]] bool IsDispatching() const { return dispatch_depth_ > 0; }

    [[nodiscard]] std::size_t GetActiveScriptCount() const { return script_nodes_.size(); }

    [[nodiscard]] const std::string& GetLastError() const { return last_error_; }

    [[nodiscard]] Node* GetRuntimeRoot() const;

    [[nodiscard]] SceneTree* GetRuntimeTree() const;

    [[nodiscard]] bool OwnsRuntimeResource(const Resource* resource) const;

    void RegisterRuntimeResource(const Resource* resource);

    [[nodiscard]] std::uint64_t GetRuntimeSceneEpoch() const { return runtime_scene_epoch_; }

    [[nodiscard]] const ScenePlayStartOptions& GetStartOptions() const { return active_start_options_; }

    bool Start(Node* edited_scene_root,
               EngineContext* context,
               ScenePlayStartOptions options = {});

    void Stop();

    ScenePlayResetResult ResetWithStatus(Node* edited_scene_root, EngineContext* context);

    bool Reset(Node* edited_scene_root, EngineContext* context);

    void NotifyProcess(double delta_time);

    void NotifyPhysicsProcess(double delta_time);

    void SetScriptOutputCallback(ScriptOutputCallback callback) {
        script_output_callback_ = std::move(callback);
    }

    void SetBeforeRuntimeDestroyCallback(BeforeRuntimeDestroyCallback callback) {
        before_runtime_destroy_callback_ = std::move(callback);
    }

private:
    bool CreateRuntimeScene(Node* edited_scene_root);

    bool AttachRuntimeSceneToTree();

    void DestroyRuntimeScene();

    void TeardownSession(bool call_exit_tree);

    void FlushPendingLifecycleAction();

    bool AttachNodeScript(Node* node);

    bool AttachNodeScriptsRecursive(Node* node);

    bool NotifyScripts(NotificationType notification, double delta_time);

    void ClearAttachedScripts(bool call_exit_tree);

    void AcquireContextPlayLock();

    void ReleaseContextPlayLock();

    bool ApplyDeclaredPlayBackend();

    void RestoreDeclaredPlayBackend();

private:
    bool running_{false};
    bool starting_{false};
    bool stopping_{false};
    int dispatch_depth_{0};
    bool pending_stop_{false};
    bool pending_reset_{false};
    ObjectID pending_reset_edited_root_id_{};
    EngineContext* pending_reset_context_{nullptr};
    ScenePlayStartOptions active_start_options_{};
    ScenePlayStartOptions pending_reset_options_{};
    std::uint64_t session_generation_{0};
    bool context_play_locked_{false};
    std::optional<PhysicsBackendType> restored_backend_type_;
    bool saved_physics_settings_state_{false};
    PhysicsWorldSettings saved_imperative_physics_settings_;
    PhysicsWorldSettingsOverrideMask saved_imperative_override_mask_;
    Node* edited_scene_root_{nullptr};
    Node* runtime_root_{nullptr};
    SceneTree* runtime_tree_{nullptr};
    ObjectID runtime_root_id_{};
    ObjectID runtime_tree_id_{};
    std::vector<ObjectID> owned_runtime_node_ids_;
    EngineContext* context_{nullptr};
    std::uint64_t runtime_scene_epoch_{0};
    std::unordered_set<ObjectID> runtime_resource_ids_;
    std::vector<ObjectID> script_nodes_;
    std::string last_error_;
    ScriptOutputCallback script_output_callback_;
    BeforeRuntimeDestroyCallback before_runtime_destroy_callback_;
};

} // namespace gobot
