/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "gobot/core/object.hpp"
#include "gobot/physics/physics_server.hpp"
#include "gobot/physics/physics_scene_compiler.hpp"
#include "gobot/physics/physics_world.hpp"
#include "gobot/simulation/external_simulation_driver.hpp"
#include "gobot/simulation/simulation_scene.hpp"
#include "gobot/simulation/simulation_state_frame.hpp"
#include "gobot/simulation/simulation_worker.hpp"

namespace gobot {

class Node;
class Node3D;
class SimulationSession;
class PhysicsWorldExecutor;

struct GOBOT_EXPORT SimulationPoseSnapshot {
    const Node* scene_root{nullptr};
    std::unordered_map<const Node3D*, Affine3> world_transform_overrides;
    std::shared_ptr<const PhysicsSceneState> physics_state;
    double simulation_time{0.0};
    std::uint64_t simulation_tick{0};
    std::uint64_t simulation_epoch{0};
    std::uint64_t environment_epoch{0};
    std::uint32_t environment_id{0};
    bool has_simulation_state{false};
};

struct GOBOT_EXPORT ExternalSessionDiagnostics {
    std::string provider_name;
    std::string device;
    std::string capacities;
    std::string graph_status;
    std::string status;
    std::size_t environment_count{0};
    std::size_t controlled_joint_count{0};
    double last_step_latency_ms{0.0};
    double average_step_latency_ms{0.0};
};

class GOBOT_EXPORT SimulationServer : public Object {
    GOBCLASS(SimulationServer, Object)

public:
    using FixedStepCallback = std::function<void(RealType fixed_delta)>;
    using FixedStepCompletedCallback =
            std::function<void(const std::shared_ptr<const SimulationStateFrame>& frame)>;
    using FixedStepCompletedCallbackId = std::uint64_t;

    explicit SimulationServer(PhysicsBackendType backend_type = PhysicsBackendType::Null,
                              bool register_singleton = true);

    ~SimulationServer() override;

    static SimulationServer* GetInstance();

    static bool HasInstance();

    PhysicsBackendType GetBackendType() const;

    void SetBackendType(PhysicsBackendType backend_type);

    const PhysicsWorldSettings& GetPhysicsWorldSettings() const;

    const PhysicsWorldSettings& GetEffectivePhysicsSettings() const;

    // Next-build resolved settings (includes any build-time settings modified after BuildWorldFromScene).
    const PhysicsWorldSettings& GetConfiguredPhysicsSettings() const;

    [[nodiscard]] bool HasPendingBuildTimePhysicsSettings() const;

    [[nodiscard]] const std::vector<std::string>& GetPendingBuildTimePhysicsSettingNames() const;

    bool HasSceneAuthoredPhysicsSettings() const;

    const std::string& GetSceneAuthoredPhysicsSettingsPath() const;

    const PhysicsWorldSettings& GetImperativePhysicsWorldSettings() const;

    const PhysicsWorldSettingsOverrideMask& GetPhysicsSettingsOverrideMask() const;

    void RestoreImperativePhysicsSettingsState(
            const PhysicsWorldSettings& imperative_settings,
            const PhysicsWorldSettingsOverrideMask& override_mask);

    PhysicsWorldSettings ResolveEffectiveSettingsForSnapshot(
            const PhysicsSceneSnapshot& snapshot) const;

    void SetPhysicsWorldSettings(const PhysicsWorldSettings& settings);

    void SetDebugVisualizationSettings(bool draw_contacts,
                                       bool draw_contact_forces,
                                       RealType contact_force_scale,
                                       RealType contact_force_max_length);

    void SetGravity(const Vector3& gravity);

    void SetMuJoCoSolverSettings(const MuJoCoSolverSettings& settings);

    void SetMuJoCoSolverSettingsMasked(
            const MuJoCoSolverSettings& settings,
            const PhysicsWorldSettingsOverrideMask& mask);

    void SetDynamicAttachmentPoolSettings(const DynamicAttachmentPoolSettings& pool);

    void ClearPhysicsWorldSettingsOverrides();

    const JointControllerGains& GetDefaultJointGains() const;

    void SetDefaultJointGains(const JointControllerGains& gains);

    RealType GetFixedTimeStep() const;

    void SetFixedTimeStep(RealType fixed_time_step);

    RealType GetTimeScale() const;

    void SetTimeScale(RealType time_scale);

    int GetMaxSubSteps() const;

    void SetMaxSubSteps(int max_sub_steps);

    bool IsPaused() const;

    void SetPaused(bool paused);

    bool IsFaulted() const;

    bool ShouldSyncSceneOnFixedStep() const;

    void SetSyncSceneOnFixedStep(bool sync_scene_on_fixed_step);

    bool BuildWorldFromScene(const Node* scene_root);

    bool RebuildWorldFromScene(const Node* scene_root, bool preserve_state = true);

    const Node* GetSceneRoot() const;

    void ClearWorld();

    bool HasWorld() const;

    bool IsWorldReady() const;
    bool IsSessionReady() const;
    bool IsSessionAsynchronous() const;

    bool HasExternalSession() const;

    bool HasActiveSession() const;

    std::uint64_t BeginExternalSession(Ref<ExternalSimulationDriver> driver,
                                       const Node* scene_root,
                                       RealType fixed_time_step,
                                       int max_sub_steps = 8);

    bool EndExternalSession(std::uint64_t session_token);

    bool ResetExternalSession(std::uint64_t session_token);

    bool SyncExternalSession(std::uint64_t session_token);

    bool SetExternalSessionDiagnostics(std::uint64_t session_token,
                                       ExternalSessionDiagnostics diagnostics);

    const ExternalSessionDiagnostics& GetExternalSessionDiagnostics() const;

    Ref<PhysicsWorld> GetWorld() const;

    [[nodiscard]] std::shared_ptr<const SimulationStateFrame> CaptureStateFrame() const;

    // Captures a non-mutating, physics-decoupled pose snapshot for the requested environment
    // (env 0 reads the latest immutable SimulationStateFrame without blocking async workers;
    // env > 0 reads that environment's PhysicsSceneState without mutating the env 0 scene tree).
    [[nodiscard]] bool CaptureSimulationPoseSnapshot(
            std::size_t environment_index,
            SimulationPoseSnapshot* out_snapshot,
            std::string* out_error = nullptr) const;

    SimulationScene* GetRuntimeScene();

    const SimulationScene* GetRuntimeScene() const;

    bool Reset();

    bool StepOnce();

    bool StepOnce(const FixedStepCallback& fixed_step_callback);

    // Cancels the in-progress fixed step when invoked from inside a pre-step FixedStepCallback
    // (sync StepOnce/Step or async RequestStep/AdvanceRealtime), including paused single-step calls.
    // Has no effect when called outside a pre-step callback.
    void CancelCurrentFixedStep();

    // Owner-thread post-step notification invoked once after every completed physics
    // fixed step (sync StepOnce/Step, async PollWorker/PollExternalWorker) after the
    // state frame is published and before any next step is submitted.
    // Returns a non-zero registration ID (or 0 when clearing with an empty callback).
    // When bind_to_current_epoch is true, the registration automatically expires and
    // is released once session_clock_epoch_ advances (ClearWorld/Reset/Build/Rebuild).
    FixedStepCompletedCallbackId SetFixedStepCompletedCallback(
            FixedStepCompletedCallback callback,
            bool bind_to_current_epoch = false);
    [[nodiscard]] bool IsFixedStepCompletedCallbackActive(FixedStepCompletedCallbackId callback_id) const;
    bool ClearFixedStepCompletedCallback(FixedStepCompletedCallbackId callback_id);
    void ClearFixedStepCompletedCallback();
    [[nodiscard]] std::uint64_t GetSessionClockEpoch() const { return session_clock_epoch_; }
    [[nodiscard]] std::uint64_t GetEnvironmentEpoch(std::size_t environment_index = 0) const;
    [[nodiscard]] std::uint64_t GetEpisodeId(std::size_t environment_index = 0) const;

    // Editor scheduling. All calls and callbacks stay on the owner thread.
    bool SetAsyncSteppingEnabled(bool enabled);
    bool IsAsyncSteppingEnabled() const { return async_stepping_enabled_; }
    bool IsWorkerRetiring() const;
    bool IsAsyncOperationPending() const;
    int AdvanceRealtime(RealType delta_time, const FixedStepCallback& callback = {});
    bool RequestStep(const FixedStepCallback& callback = {});
    bool RequestCheckpoint();
    const SimulationCheckpoint& GetCompletedCheckpoint() const { return completed_checkpoint_; }
    bool RequestRestoreCheckpoint(const SimulationCheckpoint& checkpoint);

    int Step(RealType delta_time);

    int Step(RealType delta_time, const FixedStepCallback& fixed_step_callback);

    bool ConfigureEnvironmentBatch(std::size_t environment_count);

    std::size_t GetEnvironmentCount() const;

    const PhysicsSceneState* GetEnvironmentState(std::size_t environment_index) const;

    bool ResetEnvironment(std::size_t environment_index);

    bool StepEnvironment(std::size_t environment_index, std::uint64_t ticks);

    bool StepEnvironmentBatch(std::uint64_t ticks, std::size_t worker_count = 0);

    std::size_t ResolveEnvironmentBatchWorkerCount(std::size_t worker_count = 0) const;

    bool SyncSceneFromWorld();

    RealType GetSimulationTime() const;

    std::uint64_t GetFrameCount() const;

    RealType GetAccumulator() const;

    int GetLastStepCount() const;

    const std::string& GetLastError() const;

    const PhysicsStepResult& GetLastPhysicsStepResult() const { return last_physics_step_result_; }

private:
    struct FixedStepResult {
        bool succeeded{false};
        bool advanced{false};
        bool cancelled{false};
        bool session_changed{false};
        bool post_step_session_changed{false};
    };

    bool EnsureWorldReady();

    // Scene-facing paths (scene sync, applying world state) require the compiled authoring
    // root to be alive; pure world stepping and checkpoints do not.
    bool EnsureCompiledSceneRootLive();

    // True when the compiled scene root still exists in ObjectDB but is currently tombstoned
    // on an undo stack (so a later Undo can revive the same ObjectID).
    bool IsCompiledSceneRootTombstoned() const;

    bool EnsureActiveSessionReady();

    bool IsExternalSessionCurrent(const Ref<ExternalSimulationDriver>& driver,
                                  std::uint64_t session_token) const;

    void ClearExternalSession();

    FixedStepResult StepFixed(const FixedStepCallback* fixed_step_callback = nullptr);

    bool HasActiveFixedStepCompletedCallback() const;

    void NotifyFixedStepCompleted(const std::shared_ptr<const SimulationStateFrame>& frame);

    std::shared_ptr<const SimulationStateFrame> CaptureCompletedExternalStateFrame(
            const Ref<ExternalSimulationDriver>& driver,
            std::uint64_t expected_epoch,
            std::uint64_t expected_tick,
            RealType expected_time,
            const PhysicsStepResult& step_result) const;

    bool ApplyWorldStateToScene();

    bool AttachWorker();
    int PollWorker();
    int PollExternalWorker();

    void RecomputeEffectivePhysicsWorldSettings();

    void ResetClock(bool preserve_episodes = false);

    std::uint64_t AllocateNextEnvironmentEpoch(std::size_t environment_index);
    void EnsureEnvironmentClocks(std::size_t environment_count);

    void LatchFailure(const char* operation);

    void SetLastError(std::string error);

    static SimulationServer* s_singleton;

    std::shared_ptr<PhysicsWorldExecutor> native_executor_;
    std::shared_ptr<SimulationSession> native_session_;

    PhysicsBackendType backend_type_{PhysicsBackendType::Null};
    bool registered_singleton_{false};
    PhysicsWorldSettings imperative_world_settings_;
    PhysicsWorldSettingsOverrideMask imperative_override_mask_;
    std::optional<PhysicsWorldSettings> scene_authored_world_settings_;
    std::string scene_authored_world_settings_path_;
    PhysicsWorldSettings configured_physics_world_settings_;
    PhysicsWorldSettings physics_world_settings_;
    std::optional<int> built_memory_size_mb_;
    std::optional<DynamicAttachmentPoolSettings> built_dynamic_attachment_pool_;
    std::vector<std::string> pending_rebuild_fields_;
    Ref<PhysicsWorld> world_;
    Ref<ExternalSimulationDriver> external_driver_;
    ObjectID external_scene_root_id_{};
    std::uint64_t external_session_token_{0};
    bool external_session_ready_{false};
    bool external_reset_pending_{false};
    std::uint64_t next_session_token_{1};
    bool external_session_transitioning_{false};
    RealType saved_fixed_time_step_{1.0 / 60.0};
    int saved_max_sub_steps_{8};
    bool external_timing_saved_{false};
    std::optional<RealType> external_fixed_time_step_;
    ExternalSessionDiagnostics external_diagnostics_;
    double external_step_latency_sum_ms_{0.0};
    std::uint64_t external_step_latency_count_{0};
    PhysicsSceneBindings scene_bindings_;
    SimulationScene runtime_scene_;
    bool paused_{true};
    bool faulted_{false};
    bool sync_scene_on_fixed_step_{true};
    RealType time_scale_{1.0};
    int max_sub_steps_{8};
    int last_step_count_{0};
    RealType accumulator_{0.0};
    RealType simulation_time_{0.0};
    std::uint64_t frame_count_{0};
    std::uint64_t episode_id_{0};
    std::uint64_t session_clock_epoch_{1};
    struct EnvironmentClock {
        double simulation_time{0.0};
        std::uint64_t tick{0};
        std::uint64_t epoch{1};
        std::uint64_t episode{0};
    };
    std::vector<EnvironmentClock> environment_clocks_;
    std::vector<std::uint64_t> environment_epoch_watermarks_;
    std::string last_error_;
    PhysicsStepResult last_physics_step_result_;
    bool async_stepping_enabled_{false};
    std::unique_ptr<SimulationWorker> worker_;
    SimulationCheckpoint completed_checkpoint_;
    std::weak_ptr<const SimulationStateFrame> last_applied_frame_;
    bool deferred_scene_sync_pending_{false};
    std::shared_ptr<FixedStepCompletedCallback> fixed_step_completed_callback_;
    FixedStepCompletedCallbackId fixed_step_completed_callback_id_{0};
    FixedStepCompletedCallbackId next_fixed_step_completed_callback_id_{1};
    std::optional<std::uint64_t> fixed_step_completed_bound_epoch_;
    int pre_step_callback_dispatch_depth_{0};
    bool cancel_pending_fixed_step_{false};
    int completed_callback_dispatch_depth_{0};
};

} // namespace gobot
