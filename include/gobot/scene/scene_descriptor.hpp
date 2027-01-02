/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include "gobot/core/camera_types.hpp"
#include "gobot/core/types.hpp"
#include "gobot/physics/physics_scene_compiler.hpp"
#include "gobot/physics/physics_types.hpp"
#include "gobot/scene/scene_identity.hpp"
#include "gobot_export.h"

namespace gobot {

class Node;

inline constexpr std::uint32_t kReadOnlySceneDescriptorSchemaVersion = 1;

enum class ReadOnlySceneExportErrorCode : std::uint8_t {
    Ok = 0,
    InvalidArgument = 1,
    PrecisionMismatch = 2,
    MissingDependency = 3,
    CyclicDependency = 4,
    SceneLoadFailed = 5,
    UnresolvedSceneOverride = 6,
    PhysicsCompileFailed = 7,
    NonFiniteOrInvalidGeometry = 8,
    DuplicateStableIdentity = 9,
    ArtifactCompileFailed = 10,
    IoError = 11,
    UnsupportedJointType = 12,
    PathFallbackIdentityNotAllowed = 13,
    Cancelled = 14,
    InitialSelfContactDetected = 15,
};

struct SceneBundleProgressInfo {
    std::string stage;
    std::uint64_t completed{0};
    std::uint64_t total{0};
    std::string current_path;
};

using SceneBundleProgressCallback = std::function<void(const SceneBundleProgressInfo&)>;
using SceneBundleCancelCheck = std::function<bool()>;

GOBOT_EXPORT const char* ToString(ReadOnlySceneExportErrorCode code) noexcept;

struct PoseDescriptor {
    std::array<double, 3> position_m{0.0, 0.0, 0.0};
    std::array<double, 4> quaternion_wxyz{1.0, 0.0, 0.0, 0.0};
};

struct EntityIdentityDescriptor {
    std::uint64_t stable_id{0};
    std::string stable_key;
    StableIdentitySource stable_id_source{StableIdentitySource::PathFallback};
    std::string name;
    std::string scene_path;
    std::string semantic_label;
    std::vector<std::string> persistent_groups;
};

struct PhysicsMaterialDescriptor {
    double sliding_friction{1.0};
    double torsional_friction{0.005};
    double rolling_friction{0.0001};
    double restitution{0.0};
    double contact_compliance{0.0};
    double contact_damping{1.0};
    std::string contact_friction_mode{"auto"};
    int contact_priority{0};
    std::array<double, 5> contact_impedance{0.9, 0.95, 0.001, 0.5, 2.0};
};

struct CollisionShapeDescriptor {
    EntityIdentityDescriptor identity;
    std::string type; // "box" | "sphere" | "cylinder" | "capsule" | "mesh" | "plane"
    bool convex{true};
    bool disabled{false};
    PoseDescriptor local_pose;
    PoseDescriptor world_pose;
    std::array<double, 3> box_size_m{1.0, 1.0, 1.0};
    double radius_m{0.0};
    double height_m{0.0};
    std::string mesh_asset_relpath;
    std::string mesh_asset_sha256;
    std::uint64_t mesh_vertex_count{0};
    std::uint64_t mesh_index_count{0};
    std::uint32_t collision_layer{1};
    std::uint32_t collision_mask{1};
    double contact_offset_m{0.0};
    double rest_offset_m{0.0};
    PhysicsMaterialDescriptor material;
};

struct InertialDescriptor {
    bool has_inertial{false};
    double mass_kg{0.0};
    std::array<double, 3> com_m{0.0, 0.0, 0.0};
    std::array<double, 4> inertia_quat_wxyz{1.0, 0.0, 0.0, 0.0};
    std::array<double, 3> diagonal{0.0, 0.0, 0.0};
    std::array<double, 3> off_diagonal{0.0, 0.0, 0.0};
    double gravity_compensation{0.0};
};

struct LinkDescriptor {
    EntityIdentityDescriptor identity;
    std::string role; // "physical" | "virtual_root"
    PoseDescriptor local_pose;
    PoseDescriptor world_pose;
    InertialDescriptor inertial;
    std::array<double, 3> initial_linear_velocity_world_mps{0.0, 0.0, 0.0};
    std::array<double, 3> initial_angular_velocity_world_radps{0.0, 0.0, 0.0};
    std::vector<CollisionShapeDescriptor> collision_shapes;
};

struct JointLimitsDescriptor {
    double lower{0.0};
    double upper{0.0};
    double effort{0.0};
    double velocity{0.0};
    double stiffness{0.0};
    double damping{0.0};
    double compliance{0.0};
    double damping_ratio{1.0};
    std::array<double, 5> impedance{0.9, 0.95, 0.001, 0.5, 2.0};
};

struct JointDynamicsDescriptor {
    double damping{0.0};
    double armature{0.0};
    double friction_loss{0.0};
};

struct JointStateSeparationDescriptor {
    double reference_position{0.0};
    double initial_position{0.0};
    double authored_initial_position{0.0};
    bool has_authored_initial_position{false};
    double initial_velocity{0.0};
};

struct JointActuatorDescriptor {
    std::string drive_mode; // "passive" | "position" | "velocity" | "effort"
    double initial_target_position{0.0};
    double initial_target_velocity{0.0};
    double initial_target_effort{0.0};
    double stiffness{0.0};
    double damping{0.0};
    double control_lower_limit{0.0};
    double control_upper_limit{0.0};
    double force_lower_limit{0.0};
    double force_upper_limit{0.0};
    std::array<double, 6> gear{1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    bool affine_enabled{false};
    double affine_control_gain{0.0};
    double affine_force_offset{0.0};
    double affine_position_gain{0.0};
    double affine_velocity_gain{0.0};
    double affine_inherit_range{0.0};
    int command_delay_steps{0};
    double command_deadband{0.0};
    double command_slew_rate{0.0};
    double strength_scale{1.0};
    double motor_velocity_limit{0.0};
    double motor_stall_effort{0.0};
};

struct JointMimicDescriptor {
    std::string mimic_joint;
    double multiplier{1.0};
    double offset{0.0};
    double stiffness{0.0};
    double damping{0.0};
    double compliance{0.0};
    double damping_ratio{1.0};
    std::array<double, 5> impedance{0.9, 0.95, 0.001, 0.5, 2.0};
};

struct JointDescriptor {
    EntityIdentityDescriptor identity;
    std::string joint_type; // v1 supported: "fixed" | "revolute" | "continuous" | "prismatic" | "floating"
    std::string parent_link;
    std::string child_link;
    std::array<double, 3> axis{1.0, 0.0, 0.0};
    PoseDescriptor local_pose;
    PoseDescriptor world_pose;
    JointLimitsDescriptor limits;
    JointDynamicsDescriptor dynamics;
    JointStateSeparationDescriptor state_separation;
    JointActuatorDescriptor actuator;
    std::optional<JointMimicDescriptor> mimic;
};

struct AttachmentPadOverloadLimitsDescriptor {
    double max_normal_tension_n{80.0};
    double max_tangential_shear_n{40.0};
    double max_peel_moment_nm{4.0};
    double max_twist_moment_nm{4.0};
    double overload_break_time_s{0.05};

    // Appended at tail to preserve legacy 5-argument C++ positional aggregate initialization.
    double max_total_force_n{0.0};
    double max_total_torque_nm{0.0};
};

struct AttachmentPadComplianceDescriptor {
    std::array<double, 2> solref{0.004, 1.0};
    std::array<double, 5> solimp{0.95, 0.99, 0.001, 0.5, 2.0};
    double torquescale{1.0};
};

struct AttachmentPadDescriptor {
    EntityIdentityDescriptor identity;
    std::string host_link_name;
    bool enabled{true};
    PoseDescriptor local_pose;
    PoseDescriptor world_pose;
    std::string mechanism;       // "vacuum" | "magnetic"
    std::string constraint_type; // "weld" | "connect"
    std::array<double, 3> pad_normal_local{0.0, 0.0, 1.0};
    double pad_radius_m{0.025};
    std::vector<std::array<double, 3>> contact_point_offsets_m;
    double engagement_distance_m{0.015};
    double max_alignment_angle_deg{25.0};
    std::uint32_t min_engaged_points{1};
    AttachmentPadOverloadLimitsDescriptor overload_limits;
    AttachmentPadComplianceDescriptor compliance;
};

struct SensorNoiseModelDescriptor {
    double white_noise_stddev{0.0};
    double bias_mean{0.0};
    double bias_stddev{0.0};
    double random_walk_stddev{0.0};
    double quantization_step{0.0};
    std::optional<double> clip_min;
    std::optional<double> clip_max;
    std::uint32_t seed_offset{0};
};

struct ContactSensorDescriptor {
    double radius_m{0.02};
    double min_threshold_n{0.0};
    double max_threshold_n{0.0};
};

struct RaycastSensorDescriptor {
    std::vector<std::array<double, 3>> sample_offsets_m;
    std::array<double, 3> ray_direction{0.0, 0.0, -1.0};
    bool ray_direction_world_space{true};
    double max_distance_m{3.0};
    std::string reduction_mode{"none"}; // "none" | "min" | "max" | "mean"
    std::string pattern_mode{"custom"}; // "custom" | "grid"
    std::array<double, 2> grid_size_m{1.0, 1.0};
    double grid_resolution_m{0.1};
    std::string ray_alignment{"world"}; // "world" | "base" | "yaw"
};

struct SensorDescriptor {
    EntityIdentityDescriptor identity;
    std::string type;
    std::string link_name;
    PoseDescriptor local_pose;
    PoseDescriptor world_pose;
    bool enabled{true};
    double sensor_period_s{0.0};
    double noise_stddev{0.0};
    bool has_noise_model{false};

    // Optional SceneBundle v1 sensor fidelity extensions (appended at tail for compatibility).
    std::vector<std::string> channel_names;
    std::optional<SensorNoiseModelDescriptor> noise_model;
    std::optional<ContactSensorDescriptor> contact;
    std::optional<RaycastSensorDescriptor> raycast;
};

struct RobotDescriptor {
    EntityIdentityDescriptor identity;
    bool standalone_rigid_body{false};
    std::string source_scene_path;
    PoseDescriptor world_pose;
    std::vector<LinkDescriptor> links;
    std::vector<JointDescriptor> joints;
    std::vector<AttachmentPadDescriptor> attachment_pads;
    std::vector<SensorDescriptor> sensors;
    std::vector<std::array<std::string, 2>> collision_exclusions;
};

struct CameraIntrinsicsDescriptor {
    int width{640};
    int height{480};
    double fx{0.0};
    double fy{0.0};
    double cx{0.0};
    double cy{0.0};
    double z_near{0.05};
    double z_far{4000.0};
    double fov_y_deg{75.0};
    std::string optical_frame;   // "opengl" | "opencv"
    std::string intrinsics_mode; // "field_of_view" | "pinhole"
};

struct CameraExtrinsicsDescriptor {
    std::string optical_frame; // "opengl" | "opencv"
    std::array<double, 3> world_position_m{0.0, 0.0, 0.0};
    // Row-major 4x4 homogeneous transforms in strict f64.
    std::array<double, 16> world_from_camera_gl{};
    std::array<double, 16> world_from_optical{};
    std::array<double, 16> world_from_opencv{};
};

struct CameraDescriptor {
    EntityIdentityDescriptor identity;
    std::string frame_id;
    std::string parent_robot_name;
    std::string parent_link_name;
    std::optional<PoseDescriptor> local_pose_in_parent_link;
    PoseDescriptor world_pose;
    CameraIntrinsicsDescriptor intrinsics;
    CameraExtrinsicsDescriptor extrinsics;
    double stereo_baseline_m{0.0};
};

struct TerrainBoxDescriptor {
    PoseDescriptor world_pose;
    std::array<double, 3> size_m{1.0, 1.0, 1.0};
};

struct TerrainDescriptor {
    EntityIdentityDescriptor identity;
    std::uint32_t collision_layer{1};
    std::uint32_t collision_mask{1};
    double contact_offset_m{0.0};
    double rest_offset_m{0.0};
    PhysicsMaterialDescriptor material;
    std::vector<TerrainBoxDescriptor> boxes;
    std::uint64_t heightfield_count{0};
    std::uint64_t mesh_patch_count{0};
};

struct PhysicsSettingsDescriptor {
    bool has_scene_authored_settings{false};
    std::string source_scene_path;
    std::array<double, 3> gravity_mps2{0.0, 0.0, -9.81};
    double fixed_time_step_s{0.002};
    double default_joint_stiffness{100.0};
    double default_joint_damping{10.0};
    double default_joint_effort_limit{0.0};
    double default_joint_velocity_limit{0.0};
    std::string solver{"newton"};
    std::string integrator{"implicitfast"};
    std::string cone{"pyramidal"};
    std::string jacobian{"auto"};
    int iterations{100};
    int line_search_iterations{50};
    int no_slip_iterations{0};
    int convex_collision_iterations{50};
    double tolerance{1e-8};
    double line_search_tolerance{0.01};
    double no_slip_tolerance{1e-6};
    double convex_collision_tolerance{1e-6};
    double impedance_ratio{1.0};
    bool enable_multiccd{false};
    bool disable_nativeccd{false};
    bool disable_gravity{false};
    bool enable_sleep{false};
    bool enable_contact_override{false};
    double override_margin{0.0};
    std::array<double, 2> override_solref{0.02, 1.0};
    std::array<double, 5> override_solimp{0.9, 0.95, 0.001, 0.5, 2.0};
    std::array<double, 5> override_friction{1.0, 1.0, 0.005, 0.0001, 0.0001};
    int memory_size_mb{0};
    std::string dynamic_attachment_pool_mode{"auto"};
    std::uint64_t dynamic_attachment_weld_slot_capacity{0};
    std::uint64_t dynamic_attachment_connect_slot_capacity{0};
    std::uint64_t resolved_dynamic_weld_slots{0};
    std::uint64_t resolved_dynamic_connect_slots{0};
};

struct InitialFloatingBaseStateDescriptor {
    std::string robot_name;
    std::string link_name;
    std::string joint_name;
    std::string runtime_joint_name;
    bool standalone_rigid_body{false};
    std::uint64_t stable_id{0};
    std::array<double, 3> position_m{0.0, 0.0, 0.0};
    std::array<double, 4> quaternion_wxyz{1.0, 0.0, 0.0, 0.0};
    std::array<double, 3> linear_velocity_world_mps{0.0, 0.0, 0.0};
    std::array<double, 3> angular_velocity_world_radps{0.0, 0.0, 0.0};
};

struct InitialJointStateDescriptor {
    std::string robot_name;
    std::string joint_name;
    std::string runtime_joint_name;
    std::uint64_t stable_id{0};
    std::string joint_type;
    double reference_position{0.0}; // qpos0 (model rest pose; never mutated to initial pose)
    double initial_position{0.0};   // write to runtime qpos
    double initial_velocity{0.0};   // write to runtime qvel
    std::string drive_mode;
    double initial_target_position{0.0};
    double initial_target_velocity{0.0};
    double initial_target_effort{0.0};
};

struct InitialActuatorStateDescriptor {
    std::int32_t control_index{-1};
    std::string actuator_name;
    std::string robot_name;
    std::string joint_name;
    std::string mode;
    double initial_ctrl{0.0};
};

struct SceneInitialStateDescriptor {
    std::string first_step_control_contract{"sync_before_first_step"};
    std::vector<InitialFloatingBaseStateDescriptor> floating_bases;
    std::vector<InitialJointStateDescriptor> joints;
    std::vector<InitialActuatorStateDescriptor> actuators;
};

struct CompiledPhysicsArtifactDescriptor {
    std::string backend;
    std::uint32_t schema_version{0};
    std::string xml_relpath;
    std::string xml_sha256;
    std::string content_digest;
    std::uint64_t nq{0};
    std::uint64_t nv{0};
    std::uint64_t nu{0};
    std::uint64_t nbody{0};
    std::uint64_t njoint{0};
    std::uint64_t ngeom{0};
    std::uint64_t nsensor{0};
    std::uint64_t nhfield{0};
    std::uint64_t dynamic_weld_slot_count{0};
    std::uint64_t dynamic_connect_slot_count{0};
    std::vector<PhysicsArtifactRobotTopology> robots;
    std::vector<PhysicsArtifactControlTopology> controls;
};

struct ReferencedSceneProvenance {
    std::string path;
    std::string sha256;
};

struct ReferencedResourceProvenance {
    std::string path;
    std::string sha256;
    std::string type;
    std::uint64_t bytes{0};
};

struct SceneInstanceProvenance {
    std::uint64_t stable_id{0};
    std::string stable_key;
    StableIdentitySource stable_id_source{StableIdentitySource::PathFallback};
    std::string name;
    std::string scene_path;
    std::string parent_scene_path;
    std::string source_scene_path;
};

struct SceneDependencyClosure {
    std::vector<ReferencedSceneProvenance> referenced_scenes;
    std::vector<ReferencedResourceProvenance> referenced_resources;
};

struct StagedAssetProvenance {
    std::string relpath;
    std::string sha256;
    std::uint64_t bytes{0};
};

struct SceneProvenanceDescriptor {
    std::uint32_t schema_version{kReadOnlySceneDescriptorSchemaVersion};
    std::string gobot_version;
    std::string gobot_commit;
    std::string build_real_precision; // "f64" | "f32"
    bool allow_f32_preview{false};
    std::string source_scene_path;
    std::vector<ReferencedSceneProvenance> referenced_scenes;
    std::vector<ReferencedResourceProvenance> referenced_resources;
    std::vector<SceneInstanceProvenance> scene_instances;
    std::vector<StagedAssetProvenance> staged_assets;
    // Optional SceneBundle v1 forward-compatibility feature gate (sorted unique tokens).
    std::vector<std::string> required_features;
};

struct SceneConventionsDescriptor {
    std::string units{"si_metric"};
    std::string up_axis{"z"};
    std::string quaternion_order{"wxyz"};
    std::string first_step_control_contract{"sync_before_first_step"};
};

struct ReadOnlySceneDescriptor {
    std::uint32_t schema_version{kReadOnlySceneDescriptorSchemaVersion};
    SceneProvenanceDescriptor provenance;
    SceneConventionsDescriptor conventions;
    PhysicsSettingsDescriptor physics_settings;
    std::vector<RobotDescriptor> robots;
    std::vector<CameraDescriptor> cameras;
    std::vector<TerrainDescriptor> terrains;
    std::vector<CollisionShapeDescriptor> loose_collision_shapes;
    SceneInitialStateDescriptor initial_state;
    std::vector<PhysicsSceneCompileDiagnostic> diagnostics;
    std::optional<CompiledPhysicsArtifactDescriptor> compiled_physics_artifact;
    // Optional SceneBundle v1 loose (world-attached) sensors (appended at tail).
    std::vector<SensorDescriptor> loose_sensors;
};

struct ReadOnlySceneExportOptions {
    // Enforce double-precision RealType builds by default (fail-closed on f32 unless explicitly relaxed).
    bool require_double_precision{true};
    // Reject scenes with any unresolved/rejected property overrides or unresolved local attachments.
    bool fail_on_unresolved_overrides{true};
    // Opt-in Stage A MJCF bridge: compile self-contained compiled_model.xml + topology + actuator ctrl map.
    bool include_compiled_mujoco_artifact{false};
    // Stage Mesh collision shapes into content-addressed bundle assets/.
    bool stage_external_mesh_assets{true};
    // Treat non-fatal compiler warnings as hard errors.
    bool fail_on_compile_warnings{false};
    // Optional strict gate: reject scenes containing any exported entity with PathFallback identity.
    bool require_authored_stable_ids{false};
    // Run t=0 robot internal self-contact preflight via forward kinematics (without advancing
    // simulation time) after applying the complete authored initial state.
    bool check_initial_self_contacts{true};
    // Penetration depth threshold in meters above which robot internal self-contacts are reported (default 1 mm).
    double initial_self_contact_penetration_threshold_m{0.001};
    // Strict production gate: promote exceeding initial robot self-contacts from Warning to hard Error.
    bool fail_on_initial_self_contact{false};
};

struct InitialSelfContactJointInfo {
    std::string joint_name;
    std::uint64_t stable_id{0};
    std::string stable_key;
    std::string scene_path;
    std::string joint_type;
    double initial_position{0.0};
    double reference_position{0.0};
};

struct InitialSelfContactPair {
    std::string robot_name;
    std::uint64_t robot_stable_id{0};
    std::string robot_stable_key;
    std::string robot_scene_path;
    std::string link_a_name;
    std::uint64_t link_a_stable_id{0};
    std::string link_a_stable_key;
    std::string link_a_scene_path;
    std::string shape_a_name;
    std::uint64_t shape_a_stable_id{0};
    std::string shape_a_stable_key;
    std::string shape_a_scene_path;
    std::string link_b_name;
    std::uint64_t link_b_stable_id{0};
    std::string link_b_stable_key;
    std::string link_b_scene_path;
    std::string shape_b_name;
    std::uint64_t shape_b_stable_id{0};
    std::string shape_b_stable_key;
    std::string shape_b_scene_path;
    double max_penetration_m{0.0};
    std::uint64_t contact_point_count{0};
    std::array<double, 3> contact_position_m{0.0, 0.0, 0.0};
    std::vector<InitialSelfContactJointInfo> relevant_joints;
};

struct InitialSelfContactCheckReport {
    bool enabled{true};
    bool executed{false};
    // "passed" | "warning" | "failed" | "disabled" | "skipped_backend_unavailable" | "error"
    std::string status{"disabled"};
    std::string backend;
    std::string reason;
    double penetration_threshold_m{0.001};
    std::uint64_t checked_robot_count{0};
    std::uint64_t total_self_contact_points{0};
    double max_penetration_m{0.0};
    std::vector<InitialSelfContactPair> pairs;
};

enum class SceneBundleTargetStateKind : std::uint8_t {
    NotFound = 0,
    ExistingEmptyDir = 1,
    ExistingVerifiedBundle = 2,
};

struct SceneBundleTargetPreflightSnapshot {
    SceneBundleTargetStateKind kind{SceneBundleTargetStateKind::NotFound};
    // Populated only when kind == ExistingVerifiedBundle:
    std::string source_scene_path;
    std::string descriptor_sha256;
    std::string manifest_sha256_file_hash;
    std::map<std::string, std::string> file_sha256;
    std::set<std::string> allowed_dirs;

    bool operator==(const SceneBundleTargetPreflightSnapshot& other) const {
        return kind == other.kind &&
               source_scene_path == other.source_scene_path &&
               descriptor_sha256 == other.descriptor_sha256 &&
               manifest_sha256_file_hash == other.manifest_sha256_file_hash &&
               file_sha256 == other.file_sha256 &&
               allowed_dirs == other.allowed_dirs;
    }

    bool operator!=(const SceneBundleTargetPreflightSnapshot& other) const {
        return !(*this == other);
    }
};

struct ReadOnlySceneBundleWriteOptions {
    // By default, WriteBundle refuses to write into any non-empty output directory to prevent
    // accidentally clobbering user assets. When explicitly enabled, WriteBundle still permits
    // replacing only an empty directory or an existing verified Gobot scene bundle directory
    // (with no untracked files), staging into a sibling temporary directory, verifying SHA-256
    // integrity on disk, and swapping safely with rollback.
    bool overwrite_existing{false};
    // Optional preflight target snapshot bound to this export transaction. When present,
    // WriteBundle enforces that output_dir still matches this exact state (NotFound,
    // ExistingEmptyDir, or the exact ExistingVerifiedBundle manifest/file digest and source
    // scene identity) both before staging AND during atomic target publication; any discrepancy
    // fails closed with out_error_code="target_changed_since_preflight" without mutating output_dir.
    std::optional<SceneBundleTargetPreflightSnapshot> expected_target_snapshot;
    // Optional background progress, cancellation, and atomic publish critical-section hooks.
    // Cancellation is honored during pre-stage verification, staging writes, and staged SHA-256
    // verification, and is deferred once atomic target publication begins so an existing bundle
    // directory is never left half-replaced.
    SceneBundleProgressCallback progress_callback;
    SceneBundleCancelCheck is_cancelled;
    std::function<void(bool)> on_publish_phase_changed;
};

struct ReadOnlySceneExportResult {
    bool ok{false};
    ReadOnlySceneExportErrorCode error_code{ReadOnlySceneExportErrorCode::Ok};
    std::string error;
    ReadOnlySceneDescriptor descriptor;
    std::optional<PhysicsSceneArtifact> mujoco_artifact;
    // Relative path inside bundle -> exact serialized file bytes (e.g. "assets/meshes/<sha256>.json").
    std::map<std::string, std::string> staged_asset_payloads;
    std::vector<PhysicsSceneCompileDiagnostic> diagnostics;
    InitialSelfContactCheckReport initial_self_contact_check;
};

class GOBOT_EXPORT ReadOnlySceneExtractor {
public:
    [[nodiscard]] static bool IsDoublePrecisionBuild() noexcept;
    [[nodiscard]] static const char* GetBuildRealPrecision() noexcept;
    [[nodiscard]] static bool IsMuJoCoArtifactSupported() noexcept;
    [[nodiscard]] static bool IsSupportedBundleV1Feature(std::string_view feature) noexcept;
    [[nodiscard]] static std::string ComputeSha256Hex(std::string_view data);

    // Extracts an immutable strict-f64 descriptor from a loaded scene tree without stepping physics.
    static ReadOnlySceneExportResult Extract(
            const Node* scene_root,
            const std::string& source_scene_path = {},
            const ReadOnlySceneExportOptions& options = {});

    // Loads a .jscn file in read-only mode, verifies its recursive dependency closure and acyclicity,
    // instantiates it without mutating source files, and extracts the strict-f64 descriptor.
    static ReadOnlySceneExportResult LoadAndExtractFromPath(
            const std::string& scene_path,
            const ReadOnlySceneExportOptions& options = {});

    // Main-thread scene loading and descriptor extraction WITHOUT hashing transitive external
    // dependencies (allows off-UI-thread workers to execute CollectSceneDependencyClosureWithProgress
    // separately with live progress and cancellation).
    static ReadOnlySceneExportResult LoadAndExtractFromPathCore(
            const std::string& scene_path,
            const ReadOnlySceneExportOptions& options = {});

    // Audits the complete transitive dependency closure of a .jscn scene on disk:
    //   - all referenced .jscn sub-scenes (with cycle detection)
    //   - all external non-scene resources (meshes: STL/OBJ/PLY/GLB/GLTF/DAE/FBX, materials/textures,
    //     external .jres resources and their nested __EXT_RESOURCES__, .obj mtllib/.mtl textures,
    //     and .gltf external buffers/images).
    // Fails closed on missing dependencies or cycles without mutating any project files.
    static bool CollectSceneDependencyClosure(
            const std::string& scene_path,
            SceneDependencyClosure* out_closure,
            ReadOnlySceneExportErrorCode* out_error_code = nullptr,
            std::string* out_error = nullptr,
            std::string* out_offending_path = nullptr,
            bool* out_offending_is_scene = nullptr);

    static bool CollectSceneDependencyClosureWithProgress(
            const std::string& scene_path,
            SceneDependencyClosure* out_closure,
            const SceneBundleProgressCallback& progress_callback,
            const SceneBundleCancelCheck& is_cancelled,
            ReadOnlySceneExportErrorCode* out_error_code = nullptr,
            std::string* out_error = nullptr,
            std::string* out_offending_path = nullptr,
            bool* out_offending_is_scene = nullptr);

    // Populates descriptor.provenance.referenced_scenes and referenced_resources from an on-disk
    // scene path using CollectSceneDependencyClosure (shared by CLI, Python, and Editor).
    static bool PopulateOnDiskDependencyProvenance(
            const std::string& scene_path,
            ReadOnlySceneExportResult* io_result);

    // Verifies on-disk cryptographic integrity and strict file inventory of an existing bundle
    // directory (no symlinks, no untracked files/dirs, exact manifest.json + manifest.sha256 match).
    static bool VerifyBundleDirectoryIntegrity(
            const std::string& bundle_dir,
            std::string* out_error = nullptr);

    static bool VerifyBundleDirectoryIntegrityWithProgress(
            const std::string& bundle_dir,
            const SceneBundleProgressCallback& progress_callback,
            const SceneBundleCancelCheck& is_cancelled,
            bool* out_cancelled = nullptr,
            std::string* out_error = nullptr);

    // Captures the preflight target directory state (NotFound, ExistingEmptyDir, or a verified
    // Gobot bundle snapshot with full cryptographic file digests and source_scene_path) so callers
    // can bind preflight cross-source and overwrite decisions directly into WriteBundle().
    static bool CaptureTargetPreflightSnapshot(
            const std::string& output_dir,
            SceneBundleTargetPreflightSnapshot* out_snapshot,
            std::string* out_error = nullptr,
            const SceneBundleProgressCallback& progress_callback = {},
            const SceneBundleCancelCheck& is_cancelled = {},
            bool* out_cancelled = nullptr);

    // Converts a ReadOnlySceneDescriptor to canonical deterministic JSON.
    static Json ToJson(const ReadOnlySceneDescriptor& descriptor);

    // Parses canonical v1 ReadOnlySceneDescriptor JSON back into a strongly-typed struct.
    // Fails closed on unsupported schema version, malformed types, non-finite values, non-unit
    // quaternions, invalid SO(3) extrinsics, unsupported v1 joint types, or duplicate identities.
    // Historical v1 note: physics_settings.default_joint_effort_limit / default_joint_velocity_limit
    // are preserved verbatim for round-trip compatibility and must not be interpreted as actuator clamps.
    static bool FromJson(const Json& json,
                         ReadOnlySceneDescriptor* out_descriptor,
                         std::string* out_error = nullptr);

    // Converts an InitialSelfContactCheckReport to canonical deterministic JSON.
    static Json ToJson(const InitialSelfContactCheckReport& report);

    // Serializes an extracted scene result to a self-contained content-addressed bundle directory:
    //   - scene_descriptor.v1.json
    //   - assets/... (when mesh assets exist)
    //   - compiled_model.xml (optional, when include_compiled_mujoco_artifact=true)
    //   - manifest.json
    //   - manifest.sha256
    // Refuses non-empty output directories by default unless write_options.overwrite_existing is
    // explicitly enabled on an existing verified Gobot bundle directory.
    static bool WriteBundle(
            const ReadOnlySceneExportResult& extracted,
            const std::string& output_dir,
            std::string* out_error = nullptr,
            const ReadOnlySceneBundleWriteOptions& write_options = {},
            bool* out_cancelled = nullptr,
            std::string* out_error_code = nullptr);

    // Internal test-only mutex-protected hook invoked after staging verification succeeds and
    // immediately before publishing/swapping into output_dir (for deterministic TOCTOU tests).
    using WriteBundleStageHook =
            std::function<void(const std::string& stage_dir, const std::string& target_dir)>;
    static void SetWriteBundlePrePublishHookForTesting(WriteBundleStageHook hook);

    // Internal test-only mutex-protected hook invoked strictly inside the non-cancellable atomic
    // publish critical section (for deterministic async publish-stage protection tests).
    using WriteBundleInPublishHook = std::function<void(const std::string& target_dir)>;
    static void SetWriteBundleInPublishHookForTesting(WriteBundleInPublishHook hook);
};

} // namespace gobot
