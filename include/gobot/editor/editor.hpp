/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 23-2-28
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <array>
#include <chrono>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>

#include "gobot/core/math/geometry.hpp"
#include "gobot/editor/imgui/editor_layout_types.hpp"
#include "gobot/editor/scene_authoring.hpp"
#include "gobot/editor/scene_bundle_async_worker.hpp"
#include "gobot/editor/scene_play_session.hpp"
#include "gobot/scene/node.hpp"
#include "gobot/scene/node_path.hpp"
#include "gobot/scene/imgui_node.hpp"
#include "gobot/scene/scene_command.hpp"

namespace ImGui {
class FileBrowser;
}

namespace gobot {

class Node3DEditor;
class ImGuiManager;
class EditorWorkspaceManager;
class Node3D;
class EditedScene;
class EngineContext;
class InspectorPanel;
class ResourcePanel;
class AssetBrowserPanel;
class PythonPanel;
class SceneBundlePanel;
class SceneEditorPanel;
class ProjectHookRunner;
class SceneTree;
class PlanningSceneBridge;
class InteractiveIKGhostSession;
class MotionPlanningSession;
class TrajectoryExecutionSession;
enum class RobotMode;
class Robot3D;
class WindowInterface;
struct FlattenedExportReport;

class GOBOT_EXPORT Editor : public ImGuiNode {
    GOBCLASS(Editor, Node)
public:
    explicit Editor(WindowInterface* host_window = nullptr);

    ~Editor() override;

    void NotificationCallBack(NotificationType notification);

    static Editor* GetInstance();

    static Editor* GetInstanceOrNull() { return s_singleton; }

    FORCE_INLINE Node3DEditor* GetNode3dEditor() { return node3d_editor_; }

    FORCE_INLINE ImGuiManager* GetImGuiManager() const { return imgui_manager_; }

    FORCE_INLINE InspectorPanel* GetInspectorPanel() const { return inspector_panel_; }

    FORCE_INLINE SceneEditorPanel* GetSceneEditorPanel() const { return scene_editor_panel_; }

    FORCE_INLINE SceneBundlePanel* GetSceneBundlePanel() const { return scene_bundle_panel_; }

    FORCE_INLINE AssetBrowserPanel* GetAssetBrowserPanel() const { return asset_browser_panel_; }

    FORCE_INLINE ImGui::FileBrowser* GetFileBrowser() { return file_browser_; }

    bool Begin() override;

    void End() override;

    void OnImGuiContent() override;

    Node* GetSelected() const;

    std::vector<Node*> GetSelectedNodes() const;

    [[nodiscard]] const std::vector<ObjectID>& GetSelectedIds() const { return selected_ids_; }

    [[nodiscard]] std::size_t GetSelectionCount() const;

    [[nodiscard]] bool IsSelected(const Node* node) const;

    void SetSelected(Node* selected);

    void SetSelectedNodes(const std::vector<Node*>& nodes, Node* primary = nullptr);

    void AddToSelection(Node* node);

    void RemoveFromSelection(Node* node);

    void ToggleSelection(Node* node);

    void ClearSelection();

    static Node* ResolveViewportPickSelection(Node* picked,
                                              Node* current_selected,
                                              const Node* scene_root);

    static Node* ResolveViewportToggleSelection(Node* picked,
                                                const std::vector<Node*>& selected_nodes,
                                                Node* current_selected,
                                                const Node* scene_root);

    FORCE_INLINE EditedScene* GetEditedScene() const { return edited_scene_; }

    Node3D* GetEditedSceneRoot() const;

    Node* GetActiveSceneRoot() const;

    Node* GetSceneTreeRoot() const;

    [[nodiscard]] bool IsRuntimeNode(const Node* node) const;

    [[nodiscard]] bool IsRuntimeObject(const Object* object) const;

    void RegisterRuntimeResource(const Resource* resource);

    [[nodiscard]] bool IsSceneTreeReadOnly() const;

    bool SyncRuntimeSceneFromSimulation();

    EngineContext* GetEngineContext() const { return engine_context_; }

    PlanningSceneBridge* GetPlanningSceneBridge() const { return planning_scene_bridge_.get(); }

    InteractiveIKGhostSession* GetIKGhostSession() const { return ik_ghost_session_.get(); }

    MotionPlanningSession* GetMotionPlanningSession() const { return motion_planning_session_.get(); }

    TrajectoryExecutionSession* GetTrajectoryExecutionSession() const {
        return trajectory_execution_session_.get();
    }

    bool StartTrajectoryExecution();

    Robot3D* ResolvePlanningRobot(Node* scene_root) const;

    void UpdatePlanningSessions(double dt_seconds);

    bool SaveEditedScene(const std::string& path) const;

    bool ExportFlattenedSnapshot(const std::string& path, FlattenedExportReport* out_report = nullptr);

    bool SaveCurrentScene();

    bool LoadEditedScene(const std::string& path);

    bool OpenSceneFromPath(const std::string& path);

    void RequestOpenSceneFromPath(const std::string& path);

    bool NewEditedScene();

    void RequestNewEditedScene();

    void RequestImportSceneFromPath(const std::string& path);

    bool AddSceneToEditedScene(const std::string& path,
                               Node* parent = nullptr,
                               std::string* out_error = nullptr);

    bool AddSceneToEditedSceneAtTransform(const std::string& path,
                                          Node* parent,
                                          const Affine3& world_transform,
                                          bool apply_world_transform,
                                          std::string* out_error = nullptr);

    // S2.4.6d: Undoable Asset Browser drag-and-drop & insert commands for meshes, materials, and URDF/MJCF.
    bool AddMeshToEditedSceneAtTransform(const std::string& mesh_path,
                                         Node* parent,
                                         const Affine3& world_transform,
                                         bool apply_world_transform,
                                         std::string* out_error = nullptr);

    bool ApplyMaterialToNode(Node* target_node,
                             const std::string& material_path,
                             std::string* out_error = nullptr);

    bool ImportRobotModelToEditedSceneAtTransform(const std::string& model_path,
                                                  Node* parent,
                                                  const Affine3& world_transform,
                                                  bool apply_world_transform,
                                                  std::string* out_error = nullptr);

    // Authoring transaction helper for persisted Robot3D::mode (routes through SceneCommandStack).
    bool SetRobotMode(Robot3D* robot, RobotMode mode);

    bool ReplaceSceneInstance(Node* instance_root,
                              const std::string& new_scene_path,
                              ReplaceSceneInstanceReport* out_report = nullptr,
                              std::string* out_error = nullptr);

    // Extract a non-root editable branch into an independent reusable .jscn scene asset with
    // preflight reference/cycle checks, staged atomic disk publish, failure rollback,
    // identity continuity preservation, and optional in-place linked-instance replacement (Undo/Redo).
    bool SaveBranchAsScene(Node* branch_root,
                           const std::string& target_scene_path,
                           const SaveBranchAsSceneOptions& options = {},
                           SaveBranchAsSceneReport* out_report = nullptr,
                           std::string* out_error = nullptr);

    struct SaveBranchTestHooksForTesting {
        std::function<void(const std::string& stage_global_path, const std::string& target_global_path)>
                before_target_publish;
        std::function<void(const std::string& target_global_path)> after_target_saved;
        std::function<void(const std::string& stage_global_path, const std::string& parent_global_path)>
                before_parent_publish;
        std::function<void(const std::string& parent_global_path)> after_parent_saved;
        std::function<std::string()> inject_post_parent_save_failure;
        std::function<std::string(const std::string& file_global_path)> inject_rollback_failure;
        // Optional POSIX errno overrides for testing exclusive publish boundaries (0 = execute real syscall).
        std::function<int(const std::string& stage_global_path, const std::string& target_global_path)>
                inject_exclusive_rename_errno;
        std::function<int(const std::string& stage_global_path, const std::string& target_global_path)>
                inject_exclusive_link_errno;
    };
    static void SetSaveBranchTestHooksForTesting(SaveBranchTestHooksForTesting hooks);

    // Non-destructively assign deterministic stable_id slugs to physical/semantic entities missing
    // a stable_id under scope_root (defaults to edited scene root), wrapped in a single Undo command.
    bool AssignMissingStableIds(Node* scope_root = nullptr,
                                std::size_t* out_assigned_count = nullptr,
                                std::string* out_error = nullptr,
                                bool include_attached_collision_shapes = false);

    void RequestShowSceneReferences(const std::string& scene_path);

    [[nodiscard]] bool IsSceneReferencesDialogOpen() const {
        return scene_references_dialog_open_ || open_scene_references_dialog_;
    }

    [[nodiscard]] const SceneReferencesReport& GetLastSceneReferencesReport() const {
        return scene_references_report_;
    }

    // Unified UI entry point for replacing a scene instance (from Inspector drag-drop, Inspector modal,
    // or SceneTree context modal): executes immediately when lossless, or queues an explicit confirmation
    // modal when incompatible overrides or local children would be dropped/detached.
    bool RequestReplaceSceneInstance(Node* instance_root,
                                     const std::string& new_scene_path,
                                     bool* out_awaiting_confirmation = nullptr,
                                     std::string* out_error = nullptr);

    [[nodiscard]] bool HasPendingLossyReplaceConfirmation() const {
        return pending_lossy_replace_node_id_.IsValid() && !pending_lossy_replace_path_.empty();
    }

    [[nodiscard]] const ReplaceSceneInstancePreview& GetPendingLossyReplacePreview() const {
        return pending_lossy_replace_preview_;
    }

    bool ConfirmPendingLossyReplace(ReplaceSceneInstanceReport* out_report = nullptr,
                                    std::string* out_error = nullptr);

    void CancelPendingLossyReplace();

    struct AuthoringStatusNotice {
        bool active{false};
        bool is_error{false};
        std::string message;
        std::chrono::steady_clock::time_point timestamp{};
    };

    void SetAuthoringStatusNotice(bool is_error, std::string message);
    void ClearAuthoringStatusNotice();
    [[nodiscard]] const AuthoringStatusNotice& GetAuthoringStatusNotice() const {
        return authoring_status_notice_;
    }

    bool AddGroundToEditedScene();

    bool OpenProjectMainScene();

    void RequestOpenProject(const std::string& path);

    void RefreshResourcePanel();

    bool OpenPythonScriptFromPath(const std::string& path);

    void FocusSceneViewerPanel();

    void FocusPythonPanel();

    void FocusSceneBundlePanel();

    void FocusAssetBrowserPanel();

    // S2.4.7a/b: Workspace presets, structured persistence, switcher, and dock layout recovery controls.
    [[nodiscard]] EditorWorkspacePreset GetActiveWorkspacePreset() const {
        return active_workspace_preset_;
    }

    [[nodiscard]] const std::string& GetActiveWorkspaceId() const {
        return active_workspace_id_;
    }

    [[nodiscard]] std::string GetActiveWorkspaceDisplayName() const;

    [[nodiscard]] bool IsActiveWorkspaceCustom() const;

    [[nodiscard]] bool IsActiveWorkspaceModified() const;

    void RequestInitialWorkspace(std::string_view workspace_id_or_name);

    bool SwitchWorkspace(std::string_view workspace_id_or_name);

    void ApplyWorkspacePreset(EditorWorkspacePreset preset);

    void ResetCurrentLayout();

    void RestoreFactoryLayout();

    bool SaveCurrentLayoutAs(std::string_view display_name,
                             std::string* out_workspace_id = nullptr,
                             std::string* out_error = nullptr);

    bool RenameCustomWorkspace(std::string_view workspace_id,
                               std::string_view new_display_name,
                               std::string* out_error = nullptr);

    bool DeleteCustomWorkspace(std::string_view workspace_id,
                               std::string* out_error = nullptr);

    bool ReloadWorkspacesFromDisk(std::string* out_error = nullptr);

    bool ForceSaveActiveWorkspace(std::string* out_error = nullptr);

    // Conflict resolution actions (P1-1): bound strictly to the conflicting workspace ID and
    // observed disk snapshot, supporting Reload, Save As New Preset, Explicit Overwrite, and Cancel.
    [[nodiscard]] bool HasPendingWorkspaceConflict() const;

    [[nodiscard]] const std::string& GetPendingConflictSwitchTargetId() const {
        return pending_conflict_switch_target_id_;
    }

    [[nodiscard]] EditorWorkspaceConflictInfo GetActiveWorkspaceConflict() const;

    bool ResolveWorkspaceConflictReload(std::string* out_error = nullptr);

    bool ResolveWorkspaceConflictSaveAs(std::string_view display_name,
                                        std::string* out_workspace_id = nullptr,
                                        std::string* out_error = nullptr);

    bool ResolveWorkspaceConflictOverwrite(std::string* out_error = nullptr);

    void ResolveWorkspaceConflictCancel();

    // Non-conflict workspace save failure recovery during workspace switch (P1):
    // pauses the switch to preserve unsaved layout changes and offers Retry, Discard, or Cancel.
    [[nodiscard]] bool HasPendingWorkspaceSaveError() const {
        return !pending_save_error_switch_target_id_.empty();
    }

    [[nodiscard]] const std::string& GetPendingSaveErrorSwitchTargetId() const {
        return pending_save_error_switch_target_id_;
    }

    [[nodiscard]] const std::string& GetWorkspaceSaveErrorMessage() const {
        return workspace_save_error_message_;
    }

    bool ResolveWorkspaceSaveErrorRetry(std::string* out_error = nullptr);

    bool ResolveWorkspaceSaveErrorDiscardAndSwitch();

    void ResolveWorkspaceSaveErrorCancel();

    bool FlushWorkspacePersistenceNow(
            EditorWorkspaceSaveReason reason = EditorWorkspaceSaveReason::ExplicitUserSave);

    // Explicit test hooks for enabling/disabling structured workspace persistence in headless tests.
    bool EnableWorkspacePersistenceForTesting(const std::filesystem::path& config_dir);
    void DisableWorkspacePersistenceForTesting();

    [[nodiscard]] bool IsWorkspacePersistenceEnabled() const {
        return workspace_persistence_enabled_;
    }

    [[nodiscard]] const EditorWorkspaceManager* GetWorkspaceManager() const {
        return workspace_manager_.get();
    }

    [[nodiscard]] const EditorWorkspaceTopBarMetrics& GetLastTopBarMetrics() const {
        return last_topbar_metrics_;
    }

    [[nodiscard]] const EditorStatusBarMetrics& GetLastStatusBarMetrics() const {
        return last_status_bar_metrics_;
    }

    [[nodiscard]] const EditorDockRescaleReport& GetLastDockRescaleReport() const {
        return last_dock_rescale_report_;
    }

    // S2.4.7c transient layout modes (never persisted or destructive to workspace files).
    bool ToggleMaximizePanel(std::string_view panel_id = {});
    bool ToggleMaximizeViewport();
    bool ExitMaximizePanel();
    [[nodiscard]] bool IsPanelMaximized() const { return !maximized_panel_id_.empty(); }
    [[nodiscard]] const std::string& GetMaximizedPanelId() const { return maximized_panel_id_; }

    bool ToggleBottomDrawer();
    bool SetBottomDrawerCollapsed(bool collapsed);
    [[nodiscard]] bool IsBottomDrawerCollapsed() const { return bottom_drawer_collapsed_; }

    void SetUIScaleOverrideForTesting(float scale);
    [[nodiscard]] float GetEffectiveUIScale() const;

    [[nodiscard]] bool IsDockLayoutLocked() const { return dock_layout_locked_; }

    void SetDockLayoutLocked(bool locked);

    [[nodiscard]] bool IsOsFloatingViewportsEnabled() const;

    void SetOsFloatingViewportsEnabled(bool enabled);

    [[nodiscard]] EditorDockSanitizeMode GetDockSanitizeMode() const { return dock_sanitize_mode_; }

    void SetDockSanitizeMode(EditorDockSanitizeMode mode) { dock_sanitize_mode_ = mode; }

    [[nodiscard]] const EditorDockSanitizeReport& GetLastDockSanitizeReport() const {
        return last_dock_sanitize_report_;
    }

    ImGuiNode* FindEditorPanelNodeById(std::string_view canonical_id) const;

    [[nodiscard]] bool IsEditorPanelOpen(std::string_view canonical_id) const;

    [[nodiscard]] bool IsEditorPanelClosable(std::string_view canonical_id) const;

    bool SetEditorPanelOpen(std::string_view canonical_id, bool open);

    // S4.4d Unified Scene Bundle Preflight, Production Export, Verification & Diff APIs
    // (Single authoritative C++ pipeline delegated to SceneBundleWorkflow & ReadOnlySceneExtractor).
    static Node* ResolveNodeByScenePath(Node* scene_root, const std::string& scene_path);

    static void SetDirtyAssetProvider(EditorDirtyAssetProvider provider);

    [[nodiscard]] EditorExportDirtyState InspectExportDirtyDependencies() const;

    bool SaveDirtyExportDependencies(std::string* out_error = nullptr);

    [[nodiscard]] EditorSceneValidationResult ValidateEditedScene(
            const EditorSceneValidationOptions& options = {}) const;

    bool ExtractCandidateDescriptorSnapshot(
            SceneBundleValidationSource preferred_source,
            const ReadOnlySceneExportOptions& options,
            SceneBundleDescriptorSnapshot* out_snapshot,
            SceneBundleValidationSource* out_actual_source = nullptr,
            std::string* out_error = nullptr) const;

    [[nodiscard]] EditorPreOverwriteDiffResult PreviewOverwriteSceneBundleDiff(
            const std::string& target_bundle_dir,
            const ReadOnlySceneExportOptions& export_options = {},
            bool allow_f32_existing_bundle = false) const;

    // Main-thread preflight + SceneTree-safe extraction preparing a pure disk export job for
    // asynchronous off-UI-thread execution via SceneBundleAsyncWorker.
    bool PrepareSceneBundleDiskExportJob(
            const EditorSceneBundleExportOptions& options,
            SceneBundleExportDiskJob* out_job,
            EditorSceneBundleExportResult* out_early_failure);

    // Main-thread post-export UI/cache synchronization after disk export completes.
    void FinalizeBundleExportMainThread(const EditorSceneBundleExportResult& result);

    EditorSceneBundleExportResult ExportEditedSceneBundle(
            const EditorSceneBundleExportOptions& options);

    [[nodiscard]] SceneBundleVerifyReport VerifySceneBundleAtPath(
            const std::string& bundle_dir,
            bool require_double_precision = true,
            bool against_current_project = true) const;

    [[nodiscard]] SceneBundleDiffReport DiffSceneBundlesAtPath(
            const std::string& before_dir,
            const std::string& after_dir,
            bool require_double_precision = true) const;

    [[nodiscard]] std::string FormatCliExportCommand(
            const std::string& output_dir,
            const ReadOnlySceneExportOptions& export_options,
            const ReadOnlySceneBundleWriteOptions& write_options,
            bool force_production_f64 = true) const;

    void OpenExportSceneBundleDirDialog();
    void OpenVerifySceneBundleDirDialog();
    void OpenDiffBaselineBundleDirDialog();
    void OpenDiffTargetBundleDirDialog();

    void MarkSceneDirty();

    void ClearSceneDirty();

    [[nodiscard]] bool IsSceneDirty() const;

    [[nodiscard]] std::uint64_t GetSceneChangeVersion() const;

    [[nodiscard]] bool HasCurrentScenePath() const { return !current_scene_path_.empty(); }

    [[nodiscard]] const std::string& GetCurrentScenePath() const { return current_scene_path_; }

    [[nodiscard]] std::string GetSceneDisplayName() const;

    [[nodiscard]] std::string GetSceneViewTitle() const;

    bool StartScenePlaySession(ScenePlayStartOptions options = {});

    bool PlayScene(ScenePlayStartOptions options = {});

    [[nodiscard]] const ScenePlayStartOptions& GetActivePlayStartOptions() const {
        return active_play_start_options_;
    }

    bool PauseScene();

    bool StopScene();

    bool StepScene();

    bool ResetScene();

    int AdvancePlayPhysics(double delta_time);

    [[nodiscard]] SceneTree* GetRuntimeSceneTree() const;

    void StopScenePlaySession();

    ScenePlayResetResult ResetScenePlaySessionWithStatus();

    bool ResetScenePlaySession();

    struct PlayToolbarState {
        bool can_play{false};
        bool can_pause{false};
        bool can_stop{false};
        bool can_step{false};
        bool can_reset{false};
    };

    [[nodiscard]] bool HasPendingDeferredPlayReset() const { return pending_deferred_play_reset_; }

    [[nodiscard]] bool IsTrajectoryExecutionRestartPending() const;

    // True strictly when a live Play Mode runtime SceneTree exists right now.
    [[nodiscard]] bool IsScenePlaySessionRunning() const;

    // True throughout the entire Play lifecycle, including while an asynchronous Reset or
    // TrajectoryExecutionSession Restart is waiting for a retiring physics worker to finish
    // before recreating the runtime tree.
    // Use this for edit locks, planning suspension, and UI Stop/mutation guards.
    [[nodiscard]] bool IsPlayActiveOrResetPending() const {
        return IsScenePlaySessionRunning() || pending_deferred_play_reset_ ||
               IsTrajectoryExecutionRestartPending();
    }

    [[nodiscard]] PlayToolbarState GetPlayToolbarState() const;

    [[nodiscard]] std::size_t GetActiveSceneScriptCount() const;

    [[nodiscard]] std::string GetScenePlaySessionLastError() const;

    void OpenExportTrajectoryDialog();

    void OpenImportTrajectoryDialog();

    static Node* ResolveSelectionAfterCommand(Node* edited_scene_root, ObjectID previous_selected_id);

private:
    enum class SceneFileDialogMode {
        None,
        Load,
        Import,
        AddScene,
        SaveAs,
        ExportFlattened,
        ExportTrajectory,
        ImportTrajectory,
        ExportSceneBundleDir,
        VerifySceneBundleDir,
        DiffBaselineBundleDir,
        DiffTargetBundleDir,
    };

    void DrawMenuBar();

    void DrawPlayToolbar();

    void DrawWorkspaceSwitcherAndPlayToolbar(float left_menu_end_x);

    void DrawWorkspacePopupMenuItems();

    void DrawSaveLayoutAsDialog();

    void DrawManageLayoutsDialog();

    void DrawWorkspaceConflictDialog();

    void DrawWorkspaceSaveErrorDialog();

    bool SelectRuntimePoseControl();

    void DrawViewMenu();

    void DrawPanelViewMenuItems(Node* node);

    void ApplyWorkspacePresetPanelVisibility(EditorWorkspacePreset preset);

    void ApplyPanelOpenMap(const std::map<std::string, bool>& panel_open);

    [[nodiscard]] std::map<std::string, bool> CaptureCurrentPanelOpenMap() const;

    [[nodiscard]] std::string CaptureCurrentSanitizedIni() const;

    void ProcessPendingWorkspaceActionBeforeFrame();

    EditorWorkspaceSaveResult PersistActiveWorkspace(EditorWorkspaceSaveReason reason);

    void MaybeAutoSaveWorkspace(float dt_seconds);

    void CaptureFactoryBaselineIfPending();

    void EnsurePanelDockedForOpen(std::string_view canonical_id);

    void HandleGlobalShortcuts();

    void UndoSceneCommand();

    void RedoSceneCommand();

    void DrawUnsavedSceneDialog();

    void DrawPlayErrorDialog();

    void DrawExportNoticeDialog();

    void DrawProjectLoadDialog();

    void DrawLossyReplaceConfirmDialog();

    void DrawSceneReferencesDialog();

    bool OpenProjectFromPath(const std::string& path);

    void BeginCurrentProjectLoad();

    bool StartCurrentProjectHook();

    void UpdateProjectLoadHook();

    void RequestPlayError(std::string message);

    void RequestExportNotice(std::string title, std::string message);

    void HandleQuitRequest();

    void NotifyScenePlaySessionProcess();

    void NotifyScenePlaySessionPhysicsProcess(double fixed_delta);

    void ClearPanelNodeReferences();

    void HandleRuntimeSceneWillDestroy();

    void SanitizeSelectionForEditedScene();

    void SyncSelectionAfterCallbackLifecycleChange(ObjectID before_runtime_root_id);

    bool FlushPendingPlayReset();

    bool CompletePostResetSetup(const std::vector<std::optional<NodePath>>& previous_relative_paths,
                                bool restore_paused);

    void RestoreSelectionAfterResetFailure(
            const std::vector<std::optional<NodePath>>& previous_relative_paths);

    void AcquirePendingResetPlayLock();

    void ReleasePendingResetPlayLock();

    void RequestSceneSwitch(std::function<void()> action);

    void ContinuePendingSceneSwitch();

    void OpenSceneFileDialog(SceneFileDialogMode mode);

    void HandleSceneFileDialogSelection();

    void ResetFileDialogDefaults();

    void BindEngineContextToEditedScene();

    void SaveCurrentSceneViewState(bool persist_to_project = false) const;

    void RestoreCurrentSceneViewState();

    void UpdatePythonPanelFromSceneRootScript();

    void RecordLoadedDependencyDiskState();

    static bool IsNativeScenePath(const std::string& path);

    void BeginDockSpace();

    void EndDockSpace();

    void DrawStatusBar();

    [[nodiscard]] float GetStatusBarHeight() const;

    void ProcessPendingTransientLayoutActionBeforeFrame();

    void ClearTransientLayoutStateForWorkspaceTransition();

    void UpdateLastFocusedEditorPanel();

    [[nodiscard]] std::string CaptureBaseSanitizedIniForPersistence() const;

    void EnsureTransientStateAllowsPanel(std::string_view canonical_id);

private:
    static Editor* s_singleton;

    Node3DEditor* node3d_editor_{nullptr};
    ImGuiManager* imgui_manager_{nullptr};
    ImGui::FileBrowser* file_browser_{nullptr};
    EditedScene* edited_scene_{nullptr};
    EngineContext* engine_context_{nullptr};
    SceneEditorPanel* scene_editor_panel_{nullptr};
    InspectorPanel* inspector_panel_{nullptr};
    ResourcePanel* resource_panel_{nullptr};
    AssetBrowserPanel* asset_browser_panel_{nullptr};
    PythonPanel* python_panel_{nullptr};
    SceneBundlePanel* scene_bundle_panel_{nullptr};
    std::unique_ptr<ScenePlaySession> scene_play_session_;
    std::unique_ptr<PlanningSceneBridge> planning_scene_bridge_;
    std::unique_ptr<InteractiveIKGhostSession> ik_ghost_session_;
    std::unique_ptr<MotionPlanningSession> motion_planning_session_;
    std::unique_ptr<TrajectoryExecutionSession> trajectory_execution_session_;
    std::unique_ptr<ProjectHookRunner> project_hook_runner_;
    std::unique_ptr<EditorWorkspaceManager> workspace_manager_;

    enum class PendingWorkspaceAction {
        None,
        LoadStartup,
        SwitchWorkspace,
        ResetCurrent,
        RestoreFactory,
        ReloadFromDisk,
    };

    enum class PendingTransientLayoutAction {
        None,
        EnterMaximize,
        ExitMaximize,
        CollapseBottomDrawer,
        RestoreBottomDrawer,
    };

    SceneFileDialogMode scene_file_dialog_mode_{SceneFileDialogMode::None};
    std::string current_scene_path_;
    bool scene_dirty_{false};
    bool reset_layout_requested_{false};
    bool initial_dock_layout_sanitized_{false};
    bool defer_viewport_focus_after_layout_build_{false};
    bool dock_layout_locked_{false};
    bool workspace_persistence_enabled_{false};
    bool has_rendered_dock_frame_{false};
    bool shutdown_workspace_persisted_{false};
    bool loaded_persisted_ini_this_workspace_{false};
    int factory_baseline_capture_countdown_{0};
    std::string factory_baseline_ini_sha256_;
    std::map<std::string, bool> last_live_panel_open_;
    std::string active_workspace_id_{"default"};
    std::string initial_workspace_override_;
    PendingWorkspaceAction pending_workspace_action_{PendingWorkspaceAction::None};
    std::string pending_workspace_target_id_;
    bool skip_outgoing_save_on_next_switch_{false};
    bool open_workspace_conflict_modal_{false};
    bool save_layout_as_for_conflict_resolution_{false};
    std::string pending_conflict_switch_target_id_;
    EditorWorkspaceConflictInfo active_workspace_conflict_{};
    std::string workspace_conflict_error_;
    bool open_workspace_save_error_modal_{false};
    std::string pending_save_error_switch_target_id_;
    std::string workspace_save_error_message_;
    float last_dockspace_width_{0.0f};
    float last_dockspace_height_{0.0f};
    float dock_rescale_ref_width_{0.0f};
    float dock_rescale_ref_height_{0.0f};
    float dock_rescale_ref_scale_{1.0f};
    float ui_scale_override_for_testing_{0.0f};
    float workspace_autosave_timer_seconds_{0.0f};
    EditorWorkspaceTopBarMetrics last_topbar_metrics_{};
    EditorStatusBarMetrics last_status_bar_metrics_{};
    EditorDockRescaleReport last_dock_rescale_report_{};
    PendingTransientLayoutAction pending_transient_layout_action_{PendingTransientLayoutAction::None};
    std::string pending_maximize_target_id_;
    std::string maximized_panel_id_;
    std::string last_focused_editor_panel_id_{"###scene_view3d"};
    bool maximize_rebuild_requested_{false};
    bool bottom_drawer_collapsed_{false};
    bool restore_bottom_collapsed_after_maximize_{false};
    std::vector<std::string> collapsed_bottom_panel_ids_;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> pre_maximize_selected_tabs_;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> pre_collapse_bottom_selected_tabs_;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> pending_restore_selected_tabs_;
    int pending_restore_selected_tabs_frames_{0};
    std::string pre_transient_layout_ini_;
    bool maximize_shortcut_down_{false};
    bool bottom_drawer_shortcut_down_{false};
    bool open_save_layout_as_modal_{false};
    std::array<char, 128> save_layout_name_buf_{};
    std::string save_layout_error_;
    bool open_manage_layouts_modal_{false};
    std::string manage_layouts_rename_id_;
    std::array<char, 128> manage_layouts_rename_buf_{};
    std::string manage_layouts_error_;
    std::array<bool, 5> workspace_shortcut_down_{false, false, false, false, false};
    EditorWorkspacePreset active_workspace_preset_{EditorWorkspacePreset::Default};
    EditorDockSanitizeMode dock_sanitize_mode_{EditorDockSanitizeMode::Default};
    EditorDockSanitizeReport last_dock_sanitize_report_{};
    std::uint64_t scene_change_version_{0};
    bool save_shortcut_down_{false};
    bool undo_shortcut_down_{false};
    bool redo_shortcut_down_{false};
    bool redo_shift_z_shortcut_down_{false};
    bool z_shortcut_consumed_by_undo_{false};
    bool z_shortcut_consumed_by_redo_{false};
    bool request_unsaved_scene_dialog_{false};
    bool request_play_error_dialog_{false};
    bool request_export_notice_dialog_{false};
    bool request_project_load_dialog_{false};
    bool project_load_completion_handled_{false};
    bool project_load_succeeded_{false};
    bool project_hook_start_pending_{false};
    bool handling_play_transition_{false};
    int physics_dispatch_depth_{0};
    bool pending_deferred_play_reset_{false};
    bool pending_reset_play_lock_{false};
    bool pending_reset_was_paused_{false};
    std::vector<std::optional<NodePath>> pending_reset_selection_paths_;
    ScenePlayStartOptions active_play_start_options_{};
    ScenePlayStartOptions pending_reset_start_options_{};
    bool pending_quit_request_{false};
    bool request_scene_viewer_focus_{true};
    bool request_python_panel_focus_{false};
    bool request_scene_bundle_panel_focus_{false};
    bool request_asset_browser_panel_focus_{false};
    std::function<void()> pending_scene_switch_action_;
    std::string play_error_dialog_message_;
    std::string export_notice_dialog_title_;
    std::string export_notice_dialog_message_;
    std::string active_project_hook_path_;
    std::string active_project_hook_global_path_;
    std::string active_project_hook_python_;
    std::string active_project_hook_working_directory_;
    std::string project_load_error_;

    std::vector<ObjectID> selected_ids_;
    AuthoringStatusNotice authoring_status_notice_;

    bool request_lossy_replace_confirm_dialog_{false};
    ObjectID pending_lossy_replace_node_id_{};
    std::string pending_lossy_replace_path_;
    ReplaceSceneInstancePreview pending_lossy_replace_preview_;

    bool open_scene_references_dialog_{false};
    bool scene_references_dialog_open_{false};
    std::string scene_references_target_path_;
    SceneReferencesReport scene_references_report_;

    struct LoadedDependencyDiskFingerprint {
        std::string normalized_path;
        std::uintmax_t file_size{0};
        std::filesystem::file_time_type last_write_time{};
    };
    std::unordered_map<std::string, LoadedDependencyDiskFingerprint> loaded_dependency_disk_state_;

};


}
