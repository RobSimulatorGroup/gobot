/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "gobot/core/color.hpp"
#include "gobot/core/math/geometry.hpp"
#include "gobot/core/object_id.hpp"
#include "gobot/editor/trajectory_json_io.hpp"
#include "gobot/physics/joint_controller.hpp"
#include "gobot/rendering/scene_render_items.hpp"
#include "gobot/simulation/simulation_server.hpp"
#include "gobot_export.h"

#if defined(GOBOT_HAS_PLANNING)
#include "planning_planner.hpp"
#include "planning_retime.hpp"
#endif

#include <Eigen/Core>

#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace gobot {

class Editor;
class EngineContext;
class MotionPlanningSession;
class Node;
class Robot3D;
struct SimulationStateFrame;

enum class TrajectoryExecutionState {
    Idle = 0,
    Initializing = 1,
    Executing = 2,
    HoldingGoal = 3,
    Aborted = 4,
    Faulted = 5,
};

enum class TrajectoryExecutionAbortReason {
    None = 0,
    UnexpectedContact = 1,
    JointTrackingErrorExceeded = 2,
    NonFiniteState = 3,
    CommandRejected = 4,
    SimulationFaulted = 5,
    StartAlignmentFailed = 6,
    ExternalSessionInterrupted = 7,
};

enum class TrajectoryGainPreset {
    Default = 0,
    Soft = 1,
    Stiff = 2,
    Custom = 3,
};

struct TrajectoryExecutionConfig {
    double fixed_time_step = 0.002;
    bool reset_robot_to_start = true;
    double start_alignment_tolerance_rad = 0.05;
    bool start_paused = false;

    TrajectoryGainPreset gain_preset = TrajectoryGainPreset::Default;
    JointControllerGains custom_gains{200.0, 12.0, 0.0, 0.0};
    std::unordered_map<std::string, JointControllerGains> per_joint_gains;
    bool compensate_bias = true;

    bool abort_on_unexpected_contact = true;
    double unexpected_contact_force_threshold_n = 1.0;
    double max_joint_error_abort_rad = 0.25;  // <= 0 disables error-threshold abort

    double settling_window_s = 0.2;
    double telemetry_sample_interval_s = 0.01;
    std::size_t max_telemetry_samples = 2000;
    double ee_trail_min_step_m = 0.002;
    std::size_t max_ee_trail_points = 4000;

    bool show_reference_ee_path = true;
    bool show_actual_ee_trail = true;
    bool show_reference_ghost = true;
};

struct TrajectoryExecutionTelemetrySample {
    double time_s = 0.0;
    double max_joint_error_rad = 0.0;
    double ee_error_m = 0.0;
    double max_abs_effort = 0.0;
    bool any_effort_saturated = false;
    bool unexpected_contact = false;
    Eigen::VectorXd q_ref;
    Eigen::VectorXd q_meas;
    Eigen::VectorXd effort_meas;
};

struct TrajectoryExecutionStats {
    std::uint64_t executed_steps = 0;
    std::uint64_t last_completed_tick = 0;
    double current_time_s = 0.0;
    double commanded_time_s = 0.0;
    double trajectory_duration_s = 0.0;

    double start_position_error_rad = 0.0;
    double peak_joint_error_rad = 0.0;
    double peak_joint_error_time_s = 0.0;
    std::string peak_joint_error_joint_name;
    double rms_joint_error_rad = 0.0;

    double peak_ee_error_m = 0.0;
    double peak_ee_error_time_s = 0.0;
    double rms_ee_error_m = 0.0;

    bool goal_reached = false;
    double goal_reached_time_s = 0.0;
    bool settling_window_completed = false;
    double settling_ee_error_m = 0.0;
    double settling_joint_error_rad = 0.0;
    double max_settled_ee_error_m = 0.0;
    double max_settled_joint_error_rad = 0.0;

    std::uint64_t effort_saturation_steps = 0;
    std::uint64_t effort_saturation_joint_events = 0;
    std::vector<double> per_joint_peak_error_rad;
    std::vector<double> per_joint_peak_abs_effort;
    std::vector<double> per_joint_last_error_rad;
    std::vector<double> per_joint_last_effort;

    std::uint64_t unexpected_contact_steps = 0;
    std::uint64_t unexpected_contact_count = 0;
    double peak_unexpected_contact_force_n = 0.0;
    std::string last_unexpected_contact_pair;
    double abort_time_s = 0.0;
};

struct TrajectoryExecutionDiagnostics {
    TrajectoryExecutionState state = TrajectoryExecutionState::Idle;
    TrajectoryExecutionAbortReason abort_reason = TrajectoryExecutionAbortReason::None;
    std::string robot_name;
    std::string ee_link_name;
    std::string status_message;
    std::string last_error;
    bool is_asynchronous = false;
    bool restart_pending = false;
    std::uint64_t bound_session_epoch = 0;
    TrajectoryExecutionStats stats;
};

class GOBOT_EXPORT TrajectoryExecutionSession {
public:
    TrajectoryExecutionSession() = default;
    ~TrajectoryExecutionSession();

    TrajectoryExecutionSession(const TrajectoryExecutionSession&) = delete;
    TrajectoryExecutionSession& operator=(const TrajectoryExecutionSession&) = delete;

    [[nodiscard]] static bool IsAvailable() noexcept;

    void SetConfig(const TrajectoryExecutionConfig& config);
    [[nodiscard]] const TrajectoryExecutionConfig& GetConfig() const noexcept { return config_; }
    [[nodiscard]] const TrajectoryExecutionConfig& GetActiveConfig() const noexcept {
        return IsActive() ? active_config_ : config_;
    }
    void SetVisualOverlayOptions(bool show_reference_ee_path,
                                 bool show_actual_ee_trail,
                                 bool show_reference_ghost);

    // Pre-execution 6-gate certification + zero-shock start alignment + MuJoCo closed-loop startup.
    // Launches Play Mode with run_node_scripts=false and override_backend=MuJoCoCpu without mutating
    // the edited SceneTree. Returns false and leaves the editor cleanly stopped if any check fails.
    bool Start(Editor* editor, MotionPlanningSession* planning_session);

    // Stops the active trajectory execution and tears down Play Mode cleanly.
    bool Stop();

    // Stops (if active) and re-starts execution from the current ready MotionPlanningSession.
    // In asynchronous mode, if stopping triggers background worker retirement, retains a pending
    // restart request (holding Edit Mode locked and allowing Stop() to cancel) and completes
    // re-certification + startup non-blockingly via PollInitialization()/PollPendingRestart().
    bool Restart(Editor* editor, MotionPlanningSession* planning_session);

    // Owner-thread hooks invoked by Editor during Play Mode lifecycle & physics stepping.
    // PollPendingRestart() advances a deferred async Restart once worker retirement finishes.
    // PollInitialization() advances pending restart or async Initializing -> Executing.
    bool PollPendingRestart();
    bool PollInitialization();
    // Verifies world/epoch/callback ownership/fixed_dt invariants before submitting any physics step.
    // Transitions immediately to Faulted and pauses simulation if any invariant was violated externally.
    bool ValidateRuntimeIntegrity();
    void OnFixedStepPre(double fixed_delta);
    void SyncPostTickState();
    void OnPlaySessionStopped();

    [[nodiscard]] TrajectoryExecutionState GetState() const noexcept { return state_; }
    [[nodiscard]] TrajectoryExecutionAbortReason GetAbortReason() const noexcept { return abort_reason_; }
    [[nodiscard]] bool IsActive() const noexcept {
        return state_ == TrajectoryExecutionState::Initializing ||
               state_ == TrajectoryExecutionState::Executing ||
               state_ == TrajectoryExecutionState::HoldingGoal ||
               state_ == TrajectoryExecutionState::Aborted ||
               state_ == TrajectoryExecutionState::Faulted;
    }
    [[nodiscard]] bool IsInitializing() const noexcept {
        return state_ == TrajectoryExecutionState::Initializing;
    }
    [[nodiscard]] bool IsRestartPending() const noexcept {
        return pending_restart_;
    }
    [[nodiscard]] bool IsRunningControl() const noexcept {
        return state_ == TrajectoryExecutionState::Executing ||
               state_ == TrajectoryExecutionState::HoldingGoal;
    }
    [[nodiscard]] bool HasRegisteredCompletedCallback() const;

    [[nodiscard]] const std::string& GetLastError() const noexcept { return last_error_; }
    [[nodiscard]] const std::string& GetStatusMessage() const noexcept { return status_message_; }
    [[nodiscard]] const TrajectoryExecutionStats& GetStats() const noexcept { return stats_; }
    [[nodiscard]] TrajectoryExecutionDiagnostics GetDiagnostics() const;
    [[nodiscard]] const std::vector<std::string>& GetJointNames() const noexcept { return joint_names_; }
    [[nodiscard]] const std::deque<TrajectoryExecutionTelemetrySample>& GetTelemetrySamples() const noexcept {
        return telemetry_samples_;
    }
    [[nodiscard]] const std::vector<Vector3>& GetActualEndEffectorPathPoints() const noexcept {
        return actual_ee_path_points_;
    }
    [[nodiscard]] const std::vector<Vector3>& GetReferenceEndEffectorPathPoints() const noexcept {
        return reference_ee_path_points_;
    }
    [[nodiscard]] const Eigen::VectorXd& GetLastReferenceJointPositions() const noexcept {
        return last_reference_q_;
    }
    [[nodiscard]] const Eigen::VectorXd& GetLastMeasuredJointPositions() const noexcept {
        return last_measured_q_;
    }

    // Build translucent Reference Ghost meshes at the current execution time without mutating SceneTree.
    [[nodiscard]] std::vector<VisualMeshRenderItem> BuildReferenceGhostOverlayMeshes(
            const MotionPlanningSession* planning_session,
            const Color& tint_color = Color(0.18f, 0.84f, 0.98f, 0.35f),
            const Color& emissive_color = Color(0.05f, 0.28f, 0.38f, 1.0f)) const;

    [[nodiscard]] static JointControllerGains ResolveJointGainsForConfig(
            const TrajectoryExecutionConfig& config,
            const std::string& joint_name,
            double joint_effort_limit,
            double effective_inertia = 0.0);

private:
    struct ExtraLockedJoint {
        std::string name;
        double position = 0.0;
        double effort_limit = 0.0;
        double effective_inertia = 0.0;
    };

    bool ValidateConfig(std::string* out_error) const;
    bool ValidateRuntimeIntegrity(SimulationServer* simulation);
    void ResetRunData();
    void DetachCompletedCallback(SimulationServer* simulation);
    void RestoreSavedFixedTimeStep(SimulationServer* simulation);
    void AcquirePendingRestartPlayLock(EngineContext* context);
    void ReleasePendingRestartPlayLock();
    void CancelPendingRestart(bool clear_status_to_cancelled);
    void CleanupFailedStart(Editor* editor, SimulationServer* simulation, std::string error);

    bool VerifyStartAlignmentAndCollectExtraJoints(
            const SimulationStateFrame& frame,
            double* out_max_error,
            std::string* out_error);
    bool InstallInitialGainsAndHoldCommands(SimulationServer* simulation, std::string* out_error);
    bool SubmitTrackingCommands(SimulationServer* simulation,
                                const Eigen::VectorXd& q_d,
                                const Eigen::VectorXd& dq_d,
                                std::string* out_error);
    bool SubmitSafeHoldCommands(SimulationServer* simulation,
                                const Eigen::VectorXd& hold_q,
                                std::string* out_error);

    void OnFixedStepCompleted(const std::shared_ptr<const SimulationStateFrame>& frame);
    void TriggerSafetyAbort(SimulationServer* simulation,
                            TrajectoryExecutionAbortReason reason,
                            std::string message,
                            const Eigen::VectorXd& hold_q,
                            double event_time_s);
    void TransitionToFaulted(SimulationServer* simulation,
                             TrajectoryExecutionAbortReason reason,
                             std::string message);

    bool EvaluateReferenceAtTime(double t_rel,
                                 Eigen::VectorXd* out_q,
                                 Eigen::VectorXd* out_dq) const;
    bool ComputeFkEndEffectorPosition(const Eigen::VectorXd& q, Vector3* out_pos) const;
    bool ExtractMeasuredEndEffectorPosition(const PhysicsRobotState& robot_state,
                                            const Eigen::VectorXd& q_meas,
                                            Vector3* out_pos) const;
    void RecordActualEePoint(const Vector3& pt, bool force);

    TrajectoryExecutionConfig config_;
    TrajectoryExecutionConfig active_config_;
    Editor* editor_ = nullptr;

    TrajectoryExecutionState state_ = TrajectoryExecutionState::Idle;
    TrajectoryExecutionAbortReason abort_reason_ = TrajectoryExecutionAbortReason::None;
    std::string status_message_;
    std::string last_error_;

    std::string robot_name_;
    std::string base_link_name_;
    std::string ee_link_name_;
    int ee_link_id_ = -1;
    std::vector<std::string> joint_names_;
    std::vector<std::uint8_t> active_mask_;
    std::vector<double> joint_effort_limits_;
    std::vector<double> joint_effective_inertias_;
    std::unordered_map<std::string, double> runtime_joint_effective_inertias_;
    std::vector<ExtraLockedJoint> extra_locked_joints_;
    std::unordered_set<std::string> static_base_links_;
    std::vector<std::size_t> cached_joint_state_indices_;

    Eigen::VectorXd q_start_;
    Eigen::VectorXd q_goal_;
    Eigen::VectorXd q_init_;
    Eigen::VectorXd last_reference_q_;
    Eigen::VectorXd last_measured_q_;
    Eigen::VectorXd abort_hold_q_;

    double t0_ = 0.0;
    double duration_ = 0.0;
    double commanded_time_s_ = 0.0;
    double holding_goal_enter_time_s_ = 0.0;
    double last_telemetry_sample_time_s_ = -std::numeric_limits<double>::infinity();
    bool prev_step_effort_saturated_ = false;
    bool prev_step_unexpected_contact_ = false;
    bool telemetry_window_any_saturated_ = false;
    bool telemetry_window_unexpected_contact_ = false;
    bool start_paused_after_init_ = false;
    bool is_asynchronous_ = false;
    bool pending_restart_ = false;
    Editor* pending_restart_editor_ = nullptr;
    MotionPlanningSession* pending_restart_planning_session_ = nullptr;
    EngineContext* pending_restart_lock_context_ = nullptr;

    double sum_sq_joint_err_ = 0.0;
    std::uint64_t total_joint_samples_ = 0;
    double sum_sq_ee_err_ = 0.0;
    std::uint64_t total_ee_samples_ = 0;

    std::optional<RealType> saved_fixed_time_step_;
    RealType bound_fixed_time_step_ = 0.0;
    SimulationServer::FixedStepCompletedCallbackId completed_callback_id_ = 0;
    std::uint64_t bound_session_epoch_ = 0;

    TrajectoryExecutionStats stats_;
    std::deque<TrajectoryExecutionTelemetrySample> telemetry_samples_;
    std::vector<Vector3> actual_ee_path_points_;
    std::vector<Vector3> reference_ee_path_points_;

#if defined(GOBOT_HAS_PLANNING)
    planning::TrajectoryNative trajectory_;
    std::shared_ptr<const planning::WorldSnapshot> planned_snapshot_;
    mutable std::vector<planning::Vec3> fk_bpos_scratch_;
    mutable std::vector<planning::Mat3> fk_brot_scratch_;
#endif
};

} // namespace gobot
