#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <unordered_map>
#include <string>
#include <vector>

#include "gobot/core/object.hpp"
#include "gobot/physics/ipc_scene_artifact.hpp"
#include "gobot/physics/physics_types.hpp"
#include "gobot/rendering/renderer_debug_draw.hpp"
#include "gobot/scene/scene_command.hpp"

namespace gobot {

class Node;
class Node3D;
class ProjectSettings;
class RuntimeSceneOwner;
class SimulationServer;

class GOBOT_EXPORT EngineContext {
public:
    using SceneChangedCallback = std::function<void()>;
    using LoadSceneCallback = std::function<bool(const std::string& path)>;
    using SceneBindingCallback = std::function<void(Node* root, std::uint64_t epoch)>;
    using ResourcePathMovedCallback = std::function<void(
            const std::string& from_path, const std::string& to_path, bool is_directory)>;

    EngineContext(ProjectSettings* project_settings,
                  SimulationServer* simulation_server);

    ~EngineContext();

    EngineContext(const EngineContext&) = delete;
    EngineContext& operator=(const EngineContext&) = delete;

    bool SetProjectPath(const std::string& project_path);
    const std::string& GetProjectPath() const;
    ProjectSettings* GetProjectSettings() const { return project_settings_; }

    bool LoadScene(const std::string& scene_path);
    void SetSceneRoot(Node* scene_root,
                      bool take_ownership = false,
                      const std::string& scene_path = "");
    Node* GetSceneRoot() const;
    const std::string& GetScenePath() const;
    const std::string& GetSceneSourcePath() const;
    void SetScenePath(const std::string& scene_path);
    bool SyncMovedScenePath(const std::string& from_path,
                            const std::string& to_path,
                            bool is_directory);
    std::uint64_t GetSceneEpoch() const;
    bool HasScene() const;
    void ClearScene();

    PhysicsBackendType GetBackendType() const;
    bool SetBackendType(PhysicsBackendType backend_type);

    bool BuildWorld();
    bool RebuildWorld(bool preserve_state = true);
    // Capture engine physics data without constructing a backend world.
    bool CompilePhysicsSceneSnapshot(const Node* scene_root, PhysicsSceneSnapshot* snapshot);
    bool CompileSceneArtifact(PhysicsBackendType backend_type,
                              PhysicsSceneArtifact* artifact);
    bool CompileSceneArtifact(const Node* scene_root,
                              PhysicsBackendType backend_type,
                              PhysicsSceneArtifact* artifact);
    bool CompileSceneArtifacts(PhysicsBackendType backend_type,
                               PhysicsSceneArtifact* physics,
                               IpcSceneArtifact* ipc = nullptr);
    bool CompileSceneArtifacts(const Node* scene_root,
                               PhysicsBackendType backend_type,
                               PhysicsSceneArtifact* physics,
                               IpcSceneArtifact* ipc = nullptr);
    bool CompileIpcSceneArtifact(IpcSceneArtifact* artifact);
    bool CompileIpcSceneArtifact(const Node* scene_root,
                                 IpcSceneArtifact* artifact);
    void ClearWorld();
    bool HasWorld() const;

    bool ResetSimulation();
    bool StepOnce();
    bool StepTicks(std::uint64_t ticks);
    RealType GetFixedTimeStep() const;
    bool SetFixedTimeStep(RealType fixed_time_step);
    int GetMaxSubSteps() const;
    bool SetMaxSubSteps(int max_sub_steps);

    RealType GetSimulationTime() const;
    std::uint64_t GetFrameCount() const;
    Vector3 GetGravity() const;
    bool SetGravity(const Vector3& gravity);
    PhysicsWorldSettings GetEffectivePhysicsSettings() const;
    void ClearPhysicsSettingsOverrides();

    SimulationServer* GetSimulationServer() const;
    const std::string& GetLastError() const;

    // Owner-thread control targets. Updating a target never edits scene transforms
    // or enters the authoring undo stack; a runtime controller consumes it.
    bool RegisterRuntimePoseTarget(Node3D* node, const Vector3& lower, const Vector3& upper);
    bool HasRuntimePoseTarget(ObjectID node) const;
    std::optional<Affine3> GetRuntimePoseTarget(ObjectID node) const;
    bool SetRuntimePoseTarget(ObjectID node, const Affine3& transform);
    void ClearRuntimePoseTarget(ObjectID node);
    void ClearRuntimePoseTargets();

    void SetDebugArrows(std::vector<DebugArrow> arrows);
    const std::vector<DebugArrow>& GetDebugArrows() const;
    void ClearDebugArrows();

    void SetSceneChangedCallback(SceneChangedCallback callback);
    void SetLoadSceneCallback(LoadSceneCallback callback);
    // App-layer services observe replacement/clear without becoming an engine dependency.
    void SetSceneBindingCallback(SceneBindingCallback callback);
    void SetResourcePathMovedCallback(ResourcePathMovedCallback callback);
    void NotifySceneChanged();
    void NotifySceneMutated();
    bool ExecuteSceneCommand(std::unique_ptr<SceneCommand> command);
    bool UndoSceneCommand();
    bool RedoSceneCommand();
    bool BeginSceneTransaction(const std::string& name);
    bool CommitSceneTransaction(bool allow_merge = false, std::uint64_t merge_group_id = 0);
    bool CancelSceneTransaction();
    bool AbortSceneTransaction();
    bool IsInSceneTransaction() const;
    std::uint64_t GetSceneCommandStackId() const;
    std::uint64_t GetActiveSceneTransactionId() const;
    void SetSceneCommandHistoryLimit(std::size_t max_history_size);
    std::size_t GetSceneCommandHistoryLimit() const;
    bool CanUndoSceneCommand() const;
    bool CanRedoSceneCommand() const;
    bool IsSceneDirty() const;
    std::size_t GetSceneCommandVersion() const;
    std::string GetUndoSceneCommandName() const;
    std::string GetRedoSceneCommandName() const;
    void CollectCommandReferencedPackedScenes(std::vector<Ref<PackedScene>>* out_scenes) const;
    void MarkSceneClean();
    void MarkSceneDirtyBaseline();
    void AcquireScenePlayLock();
    void ReleaseScenePlayLock();
    bool IsScenePlayActive() const;

private:
    bool CompileSnapshotArtifacts(const Node* scene_root,
                                  PhysicsBackendType backend_type,
                                  PhysicsSceneArtifact* physics,
                                  IpcSceneArtifact* ipc);
    void ClearOwnedScene();
    void AttachOwnedSceneToRuntimeTree();
    void AdvanceSceneEpoch();
    std::string ResolveSceneSourcePath(const std::string& scene_path) const;
    void SetLastError(std::string error);

    ProjectSettings* project_settings_{nullptr};
    SimulationServer* simulation_server_{nullptr};
    Node* scene_root_{nullptr};
    bool owns_scene_root_{false};
    std::unique_ptr<RuntimeSceneOwner> runtime_scene_owner_;
    // Monotonically changes when the active scene root is replaced or cleared.
    // Python node handles capture this value so handles from an old scene fail
    // with ReferenceError instead of accidentally resolving into a new scene.
    std::uint64_t scene_epoch_{1};
    std::string scene_path_;
    std::string scene_source_path_;
    std::string last_error_;
    std::vector<DebugArrow> debug_arrows_;
    SceneChangedCallback scene_changed_callback_;
    LoadSceneCallback load_scene_callback_;
    SceneBindingCallback scene_binding_callback_;
    ResourcePathMovedCallback resource_path_moved_callback_;
    SceneCommandStack scene_command_stack_;
    std::size_t scene_play_lock_count_{0};
    struct RuntimePoseTarget {
        Vector3 lower, upper;
        std::optional<Affine3> transform;
    };
    std::unordered_map<ObjectID, RuntimePoseTarget> runtime_pose_targets_;
};

} // namespace gobot
