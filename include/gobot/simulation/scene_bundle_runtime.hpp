/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "gobot/physics/joint_controller.hpp"
#include "gobot/physics/physics_types.hpp"
#include "gobot/physics/physics_world.hpp"
#include "gobot/scene/scene_bundle_reader.hpp"
#include "gobot/simulation/physics_world_executor.hpp"
#include "gobot/simulation/simulation_session.hpp"
#include "gobot_export.h"

namespace gobot {

struct SceneBundleRuntimeLoadOptions {
    // Strict production default: reject f32 preview bundles unless explicitly opted in.
    bool allow_f32_preview{false};
    // Override for model/keyframe cross-check tolerance; <= 0 selects contract default
    // (1e-12 for f64 bundles, 1e-5 for f32 preview bundles).
    double keyframe_tolerance{0.0};
    // Initial pause state after Load() (default true: Ready/Paused at t=0).
    bool start_paused{true};
    // Default cap for real-time Advance(dt_s) calls when max_sub_steps == 0.
    int default_max_sub_steps{8};
    // Optional progress & cancellation hooks.
    SceneBundleProgressCallback progress_callback;
    SceneBundleCancelCheck is_cancelled;
    // Strict closed-loop sensor gate: when true, Load() fails closed if any enabled sensor
    // in a legacy v1 bundle lacks unrecoverable noise_model, contact, or raycast parameters.
    bool require_complete_sensor_descriptors{false};
};

struct SceneBundleRuntimeLoadResult {
    bool ok{false};
    SceneBundleLoadErrorCode error_code{SceneBundleLoadErrorCode::Ok};
    std::string error;
};

struct BundleRuntimeStepResult {
    bool ok{false};
    std::uint64_t ticks_executed{0};
    double advanced_time_s{0.0};
    bool paused{false};
    bool faulted{false};
    bool state_valid{true};
    std::string error;
};

struct BundleRuntimeLinkObservation {
    std::string name;
    std::uint64_t stable_id{0};
    std::string stable_key;
    std::string scene_path;
    std::string role; // "physical" | "virtual_root"
    std::array<double, 3> position_m{0.0, 0.0, 0.0};
    std::array<double, 4> quaternion_wxyz{1.0, 0.0, 0.0, 0.0};
    std::array<double, 3> linear_velocity_world_mps{0.0, 0.0, 0.0};
    std::array<double, 3> angular_velocity_world_radps{0.0, 0.0, 0.0};
};

struct BundleRuntimeJointObservation {
    std::string name;
    std::uint64_t stable_id{0};
    std::string stable_key;
    std::string scene_path;
    std::string joint_type;
    double position{0.0};
    double velocity{0.0};
    double effort{0.0};
    double applied_effort{0.0};
    PhysicsJointControlMode control_mode{PhysicsJointControlMode::Passive};
    double target_position{0.0};
    double target_velocity{0.0};
    double target_effort{0.0};
    bool compensate_bias{false};
    double commanded_target{0.0};
    double applied_target{0.0};
    double tracking_error{0.0};
    bool command_delayed{false};
    bool command_deadband_applied{false};
    bool command_rate_limited{false};
    bool effort_saturated{false};
};

struct BundleRuntimeRaycastHitObservation {
    bool hit{false};
    std::array<double, 3> origin_m{0.0, 0.0, 0.0};
    std::array<double, 3> point_m{0.0, 0.0, 0.0};
    std::array<double, 3> normal{0.0, 0.0, 1.0};
    double distance_m{0.0};
    std::string terrain_name;
};

struct BundleRuntimeSensorObservation {
    std::string name;
    std::string link_name;
    std::uint64_t stable_id{0};
    std::string stable_key;
    std::string scene_path;
    std::string type;
    bool enabled{true};
    double timestamp_s{0.0};
    std::uint64_t sample_count{0};
    std::vector<double> values;

    // Extended sensor fidelity & timing metadata (appended at tail).
    bool valid{false};
    bool descriptor_incomplete{false};
    std::string diagnostic;
    std::vector<std::string> channel_names;
    std::uint64_t sample_tick{0};
    PhysicsSensorTimingDomain timing_domain{PhysicsSensorTimingDomain::CurrentState};
    double state_time_s{0.0};
    double dynamics_interval_start_time_s{0.0};
    double dynamics_interval_end_time_s{0.0};
    std::vector<BundleRuntimeRaycastHitObservation> hits;
};

struct BundleRuntimeRobotObservation {
    std::string name;
    std::uint64_t stable_id{0};
    std::string stable_key;
    std::string scene_path;
    bool standalone_rigid_body{false};
    std::vector<BundleRuntimeLinkObservation> links;
    std::vector<BundleRuntimeJointObservation> joints;
    std::vector<BundleRuntimeSensorObservation> sensors;
};

struct BundleRuntimeContactObservation {
    std::string robot_name;
    std::string link_name;
    std::string other_robot_name;
    std::string other_link_name;
    std::string shape_name;
    std::string shape_path;
    std::uint64_t shape_stable_id{0};
    std::string other_shape_name;
    std::string other_shape_path;
    std::uint64_t other_shape_stable_id{0};
    std::array<double, 3> position_m{0.0, 0.0, 0.0};
    std::array<double, 3> normal{0.0, 0.0, 1.0};
    std::array<double, 3> force_n{0.0, 0.0, 0.0};
    std::array<double, 3> tangent_force_n{0.0, 0.0, 0.0};
    std::array<double, 3> torque_nm{0.0, 0.0, 0.0};
    double normal_force_n{0.0};
    double normal_impulse_ns{0.0};
    double distance_m{0.0};
};

struct BundleRuntimeAttachmentPadObservation {
    std::string robot_name;
    std::string pad_name;
    std::string host_link_name;
    std::uint64_t stable_id{0};
    std::string stable_key;
    std::string scene_path;
    AttachmentPadMechanism mechanism{AttachmentPadMechanism::Vacuum};
    DynamicAttachmentType constraint_type{DynamicAttachmentType::Weld};
    bool enabled{true};
    bool attached{false};
    DynamicAttachmentHandle active_handle;
    DynamicAttachmentBodyRef attached_body;
    double attached_at_time_s{0.0};
    AttachmentPadWrench wrench;
    AttachmentPadOverloadState overload;
};

// Uniform double-precision structured runtime observation independent of build RealType.
struct BundleRuntimeObservation {
    bool loaded{false};
    std::uint64_t episode{0};
    std::uint64_t tick{0};
    double sim_time_s{0.0};
    double fixed_time_step_s{0.0};
    bool paused{true};
    bool faulted{false};
    bool state_valid{false};
    bool preview_f32{false};
    std::string bundle_digest;
    std::string descriptor_sha256;
    std::string compiled_xml_sha256;
    std::vector<BundleRuntimeRobotObservation> robots;
    std::vector<BundleRuntimeContactObservation> contacts;
    std::vector<DynamicAttachmentState> dynamic_attachments;
    std::vector<BundleRuntimeAttachmentPadObservation> attachment_pads;
    std::vector<BundleRuntimeSensorObservation> loose_sensors;
    std::vector<std::string> sensor_diagnostics;
};

struct BundleRuntimeCheckpoint {
    Ref<PhysicsRuntimeCheckpoint> physics_checkpoint;
    SimulationEnvironmentClock clock;
    double accumulator_s{0.0};
    bool paused{true};
    std::string bundle_digest;

    [[nodiscard]] bool IsValid() const noexcept {
        return physics_checkpoint.IsValid() && !bundle_digest.empty();
    }
};

// Standalone headless runtime for verified Gobot Scene Bundle v1 artifacts.
// Deliberately independent of Node, SceneTree, RenderServer, Editor, SDL, OpenGL, and display servers.
class GOBOT_EXPORT SceneBundleRuntime {
public:
    SceneBundleRuntime() = default;
    ~SceneBundleRuntime();

    SceneBundleRuntime(const SceneBundleRuntime&) = delete;
    SceneBundleRuntime& operator=(const SceneBundleRuntime&) = delete;

    // Verifies the bundle on disk in a single pass, loads the verified compiled physics XML
    // strictly from memory via mjVFS (zero mj_compile()), restores authoritative t=0 state
    // without mutating qpos0, and initializes the fixed-step simulation session.
    SceneBundleRuntimeLoadResult Load(
            const std::string& bundle_dir,
            const SceneBundleRuntimeLoadOptions& options = {});

    void Unload();

    [[nodiscard]] bool IsLoaded() const noexcept;
    [[nodiscard]] const VerifiedSceneBundle* GetBundle() const noexcept;
    [[nodiscard]] const ReadOnlySceneDescriptor* GetDescriptor() const noexcept;
    [[nodiscard]] const std::string& GetLastError() const noexcept;

    // Playback / pause state control. Setting paused=true immediately clears the sub-step accumulator.
    bool SetPaused(bool paused);
    bool Play();
    bool Pause();
    [[nodiscard]] bool IsPaused() const noexcept;

    // Exact fixed-step progression regardless of paused state; always clears the sub-step accumulator.
    BundleRuntimeStepResult Step(std::uint64_t ticks = 1);

    // Real-time accumulator stepping capped at max_sub_steps (0 uses default_max_sub_steps).
    // Executes 0 ticks when paused or dt_s == 0.0.
    BundleRuntimeStepResult Advance(double dt_s, int max_sub_steps = 0);

    // Full deterministic t=0 reset: restores authoritative qpos/qvel/ctrl (preserving qpos0),
    // clears MuJoCo internal buffers (act/qacc_warmstart/qfrc_applied/xfrc_applied/dynamic eq_active),
    // resets joint controllers, baseline gains, dynamic attachments, attachment pads (with
    // monotonic generation barrier), external forces, faults, accumulator, and increments episode.
    bool Reset();

    // Clock & status queries.
    [[nodiscard]] std::uint64_t GetEpisode() const noexcept;
    [[nodiscard]] std::uint64_t GetTick() const noexcept;
    [[nodiscard]] double GetSimTime() const noexcept;
    [[nodiscard]] double GetFixedTimeStep() const noexcept;
    [[nodiscard]] double GetAccumulator() const noexcept;
    [[nodiscard]] bool IsFaulted() const noexcept;
    [[nodiscard]] bool IsStateValid() const noexcept;

    // Joint control & external forces (all fail closed if unloaded, faulted, or given non-finite inputs).
    bool SetJointControl(const std::string& robot_name,
                         const std::string& joint_name,
                         PhysicsJointControlMode control_mode,
                         double target);

    bool SetJointCommand(const std::string& robot_name,
                         const std::string& joint_name,
                         const JointControllerCommand& command);

    bool SetJointGains(const std::string& robot_name,
                       const std::string& joint_name,
                       const JointControllerGains& gains);

    bool ClearJointGains(const std::string& robot_name,
                         const std::string& joint_name);

    bool SetLinkExternalForce(const std::string& robot_name,
                              const std::string& link_name,
                              const std::array<double, 3>& point_world_m,
                              const std::array<double, 3>& force_world_n);

    bool SetLinkSpringForce(const std::string& robot_name,
                            const std::string& link_name,
                            const std::array<double, 3>& local_point_m,
                            const std::array<double, 3>& target_point_world_m,
                            const std::array<double, 3>& force_hint_n);

    void ClearExternalForces();

    // Dynamic attachments & attachment pads.
    DynamicAttachmentPoolCapacity GetDynamicAttachmentPoolCapacity() const;

    DynamicAttachmentHandle CreateDynamicAttachment(
            const DynamicAttachmentSpec& spec,
            std::string* out_error = nullptr);

    bool ReleaseDynamicAttachment(
            DynamicAttachmentHandle handle,
            std::string* out_error = nullptr);

    void ClearDynamicAttachments();

    AttachmentPadEngagementResult QueryAttachmentPadEngagement(
            const AttachmentPadRef& pad,
            const AttachmentPadContactOptions& options = {}) const;

    DynamicAttachmentHandle AttachAttachmentPad(
            const AttachmentPadRef& pad,
            const AttachmentPadContactOptions& options = {},
            AttachmentPadEngagementResult* out_engagement = nullptr,
            std::string* out_error = nullptr);

    bool ReleaseAttachmentPad(
            const AttachmentPadRef& pad,
            std::string* out_error = nullptr);

    AttachmentPadWrench QueryAttachmentPadWrench(
            const AttachmentPadRef& pad,
            const std::optional<Vector3d>& reference_point_world = std::nullopt) const;

    bool SetAttachmentPadObservationFault(
            const AttachmentPadRef& pad,
            bool faulted,
            AttachmentWrenchInvalidReason reason = AttachmentWrenchInvalidReason::MissingEqualityRows,
            std::string* out_error = nullptr);

    // Structured uniform-double observation & backend-neutral generalized coordinate snapshot.
    [[nodiscard]] BundleRuntimeObservation GetObservation() const;
    bool QueryGeneralizedState(PhysicsGeneralizedState* out_state) const;

    // Legacy v1 sensor completeness queries & strict closed-loop controller dependency gate.
    [[nodiscard]] bool HasIncompleteSensors() const noexcept;
    [[nodiscard]] const std::vector<std::string>& GetSensorDiagnostics() const noexcept;
    bool ValidateRequiredSensorsForClosedLoop(
            const std::vector<std::string>& sensor_refs,
            std::string* out_error = nullptr) const;

    // Checkpointing (capturing and restoring full physics + clock + pause/accumulator state).
    bool CaptureCheckpoint(BundleRuntimeCheckpoint* out_checkpoint) const;
    bool RestoreCheckpoint(const BundleRuntimeCheckpoint& checkpoint);

    // Canonical JSON serialization shared by C++ tooling, CLI reports, and parity harnesses.
    static Json ToJson(const SceneBundleRuntimeLoadResult& result);
    static Json ToJson(const BundleRuntimeStepResult& result);
    static Json ToJson(const BundleRuntimeObservation& observation);
    static Json ToJson(const PhysicsGeneralizedState& state);

private:
    struct PadIdentityMeta {
        std::string robot_name;
        std::string pad_name;
        std::uint64_t stable_id{0};
        std::string stable_key;
        std::string scene_path;
    };

    struct SensorCompletenessMeta {
        bool is_loose{false};
        std::size_t robot_index{0};
        std::size_t sensor_index{0};
        bool incomplete{false};
        std::string diagnostic;
    };

    const SensorCompletenessMeta* FindSensorCompleteness(
            bool is_loose, std::size_t robot_index, std::size_t sensor_index) const noexcept;

    bool EnsureReadyForMutation(const char* operation_name);
    SimulationEnvironmentClock CurrentClock() const noexcept;

    std::optional<VerifiedSceneBundle> bundle_;
    Ref<PhysicsWorld> world_;
    std::shared_ptr<PhysicsWorldExecutor> executor_;
    std::unique_ptr<SimulationSession> session_;
    std::vector<PadIdentityMeta> pad_identities_;
    std::vector<SensorCompletenessMeta> sensor_completeness_;
    std::vector<std::string> sensor_diagnostics_;

    double fixed_time_step_s_{0.0};
    double accumulator_s_{0.0};
    int default_max_sub_steps_{8};
    bool paused_{true};
    std::string last_error_;
};

} // namespace gobot
