//! Strongly typed read-only DTOs for Gobot SceneDescriptor v1 bundles (strict `f64`).

use std::fmt;

pub const SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SceneManifestError {
    Io(String),
    MissingFile(String),
    InvalidPath(String),
    JsonParse(String),
    UnsupportedSchemaVersion { found: u64, expected: u32 },
    PrecisionMismatch(String),
    IntegrityMismatch(String),
    ValidationError(String),
}

impl fmt::Display for SceneManifestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SceneManifestError::Io(m) => write!(f, "scene manifest I/O error: {}", m),
            SceneManifestError::MissingFile(m) => write!(f, "scene bundle missing file: {}", m),
            SceneManifestError::InvalidPath(m) => write!(f, "invalid relative bundle path: {}", m),
            SceneManifestError::JsonParse(m) => write!(f, "scene manifest JSON parse error: {}", m),
            SceneManifestError::UnsupportedSchemaVersion { found, expected } => write!(
                f,
                "unsupported scene descriptor schema_version {} (expected {})",
                found, expected
            ),
            SceneManifestError::PrecisionMismatch(m) => {
                write!(f, "scene bundle precision mismatch: {}", m)
            }
            SceneManifestError::IntegrityMismatch(m) => {
                write!(f, "scene bundle SHA-256 integrity mismatch: {}", m)
            }
            SceneManifestError::ValidationError(m) => {
                write!(f, "scene descriptor validation error: {}", m)
            }
        }
    }
}

impl std::error::Error for SceneManifestError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VerifyOptions {
    /// Reject bundles exported from f32 builds (`build_real_precision != "f64"` or
    /// `allow_f32_preview == true`). Enabled by default for production consumption.
    pub require_double_precision: bool,
    /// Verify `manifest.sha256` and `manifest.json` SHA-256 digests against actual files on disk.
    pub verify_sha256: bool,
}

impl Default for VerifyOptions {
    fn default() -> Self {
        Self {
            require_double_precision: true,
            verify_sha256: true,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StableIdentitySource {
    PathFallback,
    Authored,
    InstanceScoped,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Pose {
    pub position_m: [f64; 3],
    pub quaternion_wxyz: [f64; 4],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EntityKind {
    Robot,
    Link,
    Joint,
    LinkCollisionShape,
    AttachmentPad,
    Sensor,
    Camera,
    Terrain,
    LooseCollisionShape,
}

impl EntityKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            EntityKind::Robot => "robot",
            EntityKind::Link => "link",
            EntityKind::Joint => "joint",
            EntityKind::LinkCollisionShape => "link_collision_shape",
            EntityKind::AttachmentPad => "attachment_pad",
            EntityKind::Sensor => "sensor",
            EntityKind::Camera => "camera",
            EntityKind::Terrain => "terrain",
            EntityKind::LooseCollisionShape => "loose_collision_shape",
        }
    }
}

impl fmt::Display for EntityKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Lightweight borrowed reference to any typed scene entity inside a [`SceneDescriptor`].
#[derive(Debug, Clone, Copy)]
pub enum EntityRef<'a> {
    Robot(&'a RobotDescriptor),
    Link {
        robot: &'a RobotDescriptor,
        link: &'a LinkDescriptor,
    },
    Joint {
        robot: &'a RobotDescriptor,
        joint: &'a JointDescriptor,
    },
    LinkCollisionShape {
        robot: &'a RobotDescriptor,
        link: &'a LinkDescriptor,
        shape: &'a CollisionShape,
    },
    AttachmentPad {
        robot: &'a RobotDescriptor,
        pad: &'a AttachmentPadDescriptor,
    },
    Sensor {
        robot: &'a RobotDescriptor,
        sensor: &'a SensorDescriptor,
    },
    Camera(&'a CameraDescriptor),
    Terrain(&'a TerrainDescriptor),
    LooseCollisionShape(&'a CollisionShape),
}

impl<'a> EntityRef<'a> {
    pub fn kind(&self) -> EntityKind {
        match self {
            EntityRef::Robot(_) => EntityKind::Robot,
            EntityRef::Link { .. } => EntityKind::Link,
            EntityRef::Joint { .. } => EntityKind::Joint,
            EntityRef::LinkCollisionShape { .. } => EntityKind::LinkCollisionShape,
            EntityRef::AttachmentPad { .. } => EntityKind::AttachmentPad,
            EntityRef::Sensor { .. } => EntityKind::Sensor,
            EntityRef::Camera(_) => EntityKind::Camera,
            EntityRef::Terrain(_) => EntityKind::Terrain,
            EntityRef::LooseCollisionShape(_) => EntityKind::LooseCollisionShape,
        }
    }

    pub fn identity(&self) -> &'a EntityIdentity {
        match self {
            EntityRef::Robot(r) => &r.identity,
            EntityRef::Link { link, .. } => &link.identity,
            EntityRef::Joint { joint, .. } => &joint.identity,
            EntityRef::LinkCollisionShape { shape, .. } => &shape.identity,
            EntityRef::AttachmentPad { pad, .. } => &pad.identity,
            EntityRef::Sensor { sensor, .. } => &sensor.identity,
            EntityRef::Camera(c) => &c.identity,
            EntityRef::Terrain(t) => &t.identity,
            EntityRef::LooseCollisionShape(s) => &s.identity,
        }
    }

    pub fn stable_id(&self) -> u64 {
        self.identity().stable_id
    }

    pub fn stable_key(&self) -> &'a str {
        &self.identity().stable_key
    }

    pub fn name(&self) -> &'a str {
        &self.identity().name
    }

    pub fn scene_path(&self) -> &'a str {
        &self.identity().scene_path
    }

    pub fn semantic_label(&self) -> &'a str {
        &self.identity().semantic_label
    }

    pub fn persistent_groups(&self) -> &'a [String] {
        &self.identity().persistent_groups
    }

    pub fn owning_robot(&self) -> Option<&'a RobotDescriptor> {
        match self {
            EntityRef::Robot(r) => Some(r),
            EntityRef::Link { robot, .. }
            | EntityRef::Joint { robot, .. }
            | EntityRef::LinkCollisionShape { robot, .. }
            | EntityRef::AttachmentPad { robot, .. }
            | EntityRef::Sensor { robot, .. } => Some(robot),
            EntityRef::Camera(_)
            | EntityRef::Terrain(_)
            | EntityRef::LooseCollisionShape(_) => None,
        }
    }

    pub fn as_robot(&self) -> Option<&'a RobotDescriptor> {
        match self {
            EntityRef::Robot(r) => Some(r),
            _ => None,
        }
    }

    pub fn as_link(&self) -> Option<(&'a RobotDescriptor, &'a LinkDescriptor)> {
        match self {
            EntityRef::Link { robot, link } => Some((robot, link)),
            _ => None,
        }
    }

    pub fn as_joint(&self) -> Option<(&'a RobotDescriptor, &'a JointDescriptor)> {
        match self {
            EntityRef::Joint { robot, joint } => Some((robot, joint)),
            _ => None,
        }
    }

    pub fn as_attachment_pad(&self) -> Option<(&'a RobotDescriptor, &'a AttachmentPadDescriptor)> {
        match self {
            EntityRef::AttachmentPad { robot, pad } => Some((robot, pad)),
            _ => None,
        }
    }

    pub fn as_sensor(&self) -> Option<(&'a RobotDescriptor, &'a SensorDescriptor)> {
        match self {
            EntityRef::Sensor { robot, sensor } => Some((robot, sensor)),
            _ => None,
        }
    }

    pub fn as_camera(&self) -> Option<&'a CameraDescriptor> {
        match self {
            EntityRef::Camera(c) => Some(c),
            _ => None,
        }
    }

    pub fn as_terrain(&self) -> Option<&'a TerrainDescriptor> {
        match self {
            EntityRef::Terrain(t) => Some(t),
            _ => None,
        }
    }

    pub fn as_loose_collision_shape(&self) -> Option<&'a CollisionShape> {
        match self {
            EntityRef::LooseCollisionShape(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_collision_shape(&self) -> Option<&'a CollisionShape> {
        match self {
            EntityRef::LinkCollisionShape { shape, .. }
            | EntityRef::LooseCollisionShape(shape) => Some(shape),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EntityIdentity {
    pub stable_id: u64,
    pub stable_key: String,
    pub stable_id_source: StableIdentitySource,
    pub name: String,
    pub scene_path: String,
    pub semantic_label: String,
    pub persistent_groups: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PhysicsMaterial {
    pub sliding_friction: f64,
    pub torsional_friction: f64,
    pub rolling_friction: f64,
    pub restitution: f64,
    pub contact_compliance: f64,
    pub contact_damping: f64,
    pub contact_friction_mode: String,
    pub contact_priority: i64,
    pub contact_impedance: [f64; 5],
}

#[derive(Debug, Clone, PartialEq)]
pub struct CollisionShape {
    pub identity: EntityIdentity,
    pub shape_type: String,
    pub convex: bool,
    pub disabled: bool,
    pub local_pose: Pose,
    pub world_pose: Pose,
    pub box_size_m: [f64; 3],
    pub radius_m: f64,
    pub height_m: f64,
    pub mesh_asset_relpath: String,
    pub mesh_asset_sha256: String,
    pub mesh_vertex_count: u64,
    pub mesh_index_count: u64,
    pub collision_layer: u32,
    pub collision_mask: u32,
    pub contact_offset_m: f64,
    pub rest_offset_m: f64,
    pub material: PhysicsMaterial,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Inertial {
    pub has_inertial: bool,
    pub mass_kg: f64,
    pub com_m: [f64; 3],
    pub inertia_quat_wxyz: [f64; 4],
    pub diagonal: [f64; 3],
    pub off_diagonal: [f64; 3],
    pub gravity_compensation: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LinkDescriptor {
    pub identity: EntityIdentity,
    pub role: String,
    pub local_pose: Pose,
    pub world_pose: Pose,
    pub inertial: Inertial,
    pub initial_linear_velocity_world_mps: [f64; 3],
    pub initial_angular_velocity_world_radps: [f64; 3],
    pub collision_shapes: Vec<CollisionShape>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct JointLimits {
    pub lower: f64,
    pub upper: f64,
    pub effort: f64,
    pub velocity: f64,
    pub stiffness: f64,
    pub damping: f64,
    pub compliance: f64,
    pub damping_ratio: f64,
    pub impedance: [f64; 5],
}

#[derive(Debug, Clone, PartialEq)]
pub struct JointDynamics {
    pub damping: f64,
    pub armature: f64,
    pub friction_loss: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct JointStateSeparation {
    pub reference_position: f64,
    pub initial_position: f64,
    pub authored_initial_position: f64,
    pub has_authored_initial_position: bool,
    pub initial_velocity: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct JointActuator {
    pub drive_mode: String,
    pub initial_target_position: f64,
    pub initial_target_velocity: f64,
    pub initial_target_effort: f64,
    pub stiffness: f64,
    pub damping: f64,
    pub control_lower_limit: f64,
    pub control_upper_limit: f64,
    pub force_lower_limit: f64,
    pub force_upper_limit: f64,
    pub gear: [f64; 6],
    pub affine_enabled: bool,
    pub affine_control_gain: f64,
    pub affine_force_offset: f64,
    pub affine_position_gain: f64,
    pub affine_velocity_gain: f64,
    pub affine_inherit_range: f64,
    pub command_delay_steps: i64,
    pub command_deadband: f64,
    pub command_slew_rate: f64,
    pub strength_scale: f64,
    pub motor_velocity_limit: f64,
    pub motor_stall_effort: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct JointMimic {
    pub mimic_joint: String,
    pub multiplier: f64,
    pub offset: f64,
    pub stiffness: f64,
    pub damping: f64,
    pub compliance: f64,
    pub damping_ratio: f64,
    pub impedance: [f64; 5],
}

#[derive(Debug, Clone, PartialEq)]
pub struct JointDescriptor {
    pub identity: EntityIdentity,
    pub joint_type: String,
    pub parent_link: String,
    pub child_link: String,
    pub axis: [f64; 3],
    pub local_pose: Pose,
    pub world_pose: Pose,
    pub limits: JointLimits,
    pub dynamics: JointDynamics,
    pub state_separation: JointStateSeparation,
    pub actuator: JointActuator,
    pub mimic: Option<JointMimic>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AttachmentPadOverloadLimits {
    pub max_normal_tension_n: f64,
    pub max_tangential_shear_n: f64,
    pub max_peel_moment_nm: f64,
    pub max_twist_moment_nm: f64,
    pub overload_break_time_s: f64,
    pub max_total_force_n: f64,
    pub max_total_torque_nm: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AttachmentPadCompliance {
    pub solref: [f64; 2],
    pub solimp: [f64; 5],
    pub torquescale: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AttachmentPadDescriptor {
    pub identity: EntityIdentity,
    pub host_link_name: String,
    pub enabled: bool,
    pub local_pose: Pose,
    pub world_pose: Pose,
    pub mechanism: String,
    pub constraint_type: String,
    pub pad_normal_local: [f64; 3],
    pub pad_radius_m: f64,
    pub contact_point_offsets_m: Vec<[f64; 3]>,
    pub engagement_distance_m: f64,
    pub max_alignment_angle_deg: f64,
    pub min_engaged_points: u32,
    pub overload_limits: AttachmentPadOverloadLimits,
    pub compliance: AttachmentPadCompliance,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SensorNoiseModel {
    pub white_noise_stddev: f64,
    pub bias_mean: f64,
    pub bias_stddev: f64,
    pub random_walk_stddev: f64,
    pub quantization_step: f64,
    pub clip_min: Option<f64>,
    pub clip_max: Option<f64>,
    pub seed_offset: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ContactSensorParams {
    pub radius_m: f64,
    pub min_threshold_n: f64,
    pub max_threshold_n: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RaycastSensorParams {
    pub sample_offsets_m: Vec<[f64; 3]>,
    pub ray_direction: [f64; 3],
    pub ray_direction_world_space: bool,
    pub max_distance_m: f64,
    pub reduction_mode: String,
    pub pattern_mode: String,
    pub grid_size_m: [f64; 2],
    pub grid_resolution_m: f64,
    pub ray_alignment: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SensorDescriptor {
    pub identity: EntityIdentity,
    pub sensor_type: String,
    pub link_name: String,
    pub local_pose: Pose,
    pub world_pose: Pose,
    pub enabled: bool,
    pub sensor_period_s: f64,
    pub noise_stddev: f64,
    pub has_noise_model: bool,
    pub channel_names: Vec<String>,
    pub noise_model: Option<SensorNoiseModel>,
    pub contact: Option<ContactSensorParams>,
    pub raycast: Option<RaycastSensorParams>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RobotDescriptor {
    pub identity: EntityIdentity,
    pub standalone_rigid_body: bool,
    pub source_scene_path: String,
    pub world_pose: Pose,
    pub links: Vec<LinkDescriptor>,
    pub joints: Vec<JointDescriptor>,
    pub attachment_pads: Vec<AttachmentPadDescriptor>,
    pub sensors: Vec<SensorDescriptor>,
    pub collision_exclusions: Vec<[String; 2]>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CameraIntrinsics {
    pub width: i64,
    pub height: i64,
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
    pub z_near: f64,
    pub z_far: f64,
    pub fov_y_deg: f64,
    pub optical_frame: String,
    pub intrinsics_mode: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CameraExtrinsics {
    pub optical_frame: String,
    pub world_position_m: [f64; 3],
    pub world_from_camera_gl: [f64; 16],
    pub world_from_optical: [f64; 16],
    pub world_from_opencv: [f64; 16],
}

#[derive(Debug, Clone, PartialEq)]
pub struct CameraDescriptor {
    pub identity: EntityIdentity,
    pub frame_id: String,
    pub parent_robot_name: String,
    pub parent_link_name: String,
    pub local_pose_in_parent_link: Option<Pose>,
    pub world_pose: Pose,
    pub intrinsics: CameraIntrinsics,
    pub extrinsics: CameraExtrinsics,
    pub stereo_baseline_m: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TerrainBox {
    pub world_pose: Pose,
    pub size_m: [f64; 3],
}

#[derive(Debug, Clone, PartialEq)]
pub struct TerrainDescriptor {
    pub identity: EntityIdentity,
    pub collision_layer: u32,
    pub collision_mask: u32,
    pub contact_offset_m: f64,
    pub rest_offset_m: f64,
    pub material: PhysicsMaterial,
    pub boxes: Vec<TerrainBox>,
    pub heightfield_count: u64,
    pub mesh_patch_count: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PhysicsSettingsDescriptor {
    pub has_scene_authored_settings: bool,
    pub source_scene_path: String,
    pub gravity_mps2: [f64; 3],
    pub fixed_time_step_s: f64,
    pub solver: String,
    pub integrator: String,
    pub cone: String,
    pub jacobian: String,
    pub iterations: i64,
    pub line_search_iterations: i64,
    pub no_slip_iterations: i64,
    pub convex_collision_iterations: i64,
    pub tolerance: f64,
    pub line_search_tolerance: f64,
    pub no_slip_tolerance: f64,
    pub convex_collision_tolerance: f64,
    pub impedance_ratio: f64,
    pub enable_multiccd: bool,
    pub disable_nativeccd: bool,
    pub disable_gravity: bool,
    pub enable_sleep: bool,
    pub enable_contact_override: bool,
    pub override_margin: f64,
    pub override_solref: [f64; 2],
    pub override_solimp: [f64; 5],
    pub override_friction: [f64; 5],
    pub memory_size_mb: i64,
    pub dynamic_attachment_pool_mode: String,
    pub dynamic_attachment_weld_slot_capacity: u64,
    pub dynamic_attachment_connect_slot_capacity: u64,
    pub resolved_dynamic_weld_slots: u64,
    pub resolved_dynamic_connect_slots: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct InitialFloatingBaseState {
    pub robot_name: String,
    pub link_name: String,
    pub joint_name: String,
    pub runtime_joint_name: String,
    pub standalone_rigid_body: bool,
    pub stable_id: u64,
    pub position_m: [f64; 3],
    pub quaternion_wxyz: [f64; 4],
    pub linear_velocity_world_mps: [f64; 3],
    pub angular_velocity_world_radps: [f64; 3],
}

#[derive(Debug, Clone, PartialEq)]
pub struct InitialJointState {
    pub robot_name: String,
    pub joint_name: String,
    pub runtime_joint_name: String,
    pub stable_id: u64,
    pub joint_type: String,
    pub reference_position: f64,
    pub initial_position: f64,
    pub initial_velocity: f64,
    pub drive_mode: String,
    pub initial_target_position: f64,
    pub initial_target_velocity: f64,
    pub initial_target_effort: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct InitialActuatorState {
    pub control_index: i32,
    pub actuator_name: String,
    pub robot_name: String,
    pub joint_name: String,
    pub mode: String,
    pub initial_ctrl: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SceneInitialState {
    pub first_step_control_contract: String,
    pub floating_bases: Vec<InitialFloatingBaseState>,
    pub joints: Vec<InitialJointState>,
    pub actuators: Vec<InitialActuatorState>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArtifactRobotTopology {
    pub name: String,
    pub runtime_prefix: String,
    pub body_names: Vec<String>,
    pub joint_names: Vec<String>,
    pub control_indices: Vec<i32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArtifactControlTopology {
    pub index: i32,
    pub name: String,
    pub robot: String,
    pub joint: String,
    pub mode: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompiledPhysicsArtifact {
    pub backend: String,
    pub schema_version: u32,
    pub xml_relpath: String,
    pub xml_sha256: String,
    pub content_digest: String,
    pub nq: u64,
    pub nv: u64,
    pub nu: u64,
    pub nbody: u64,
    pub njoint: u64,
    pub ngeom: u64,
    pub nsensor: u64,
    pub nhfield: u64,
    pub dynamic_weld_slot_count: u64,
    pub dynamic_connect_slot_count: u64,
    pub robots: Vec<ArtifactRobotTopology>,
    pub controls: Vec<ArtifactControlTopology>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReferencedSceneProvenance {
    pub path: String,
    pub sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StagedAssetProvenance {
    pub relpath: String,
    pub sha256: String,
    pub bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReferencedResourceProvenance {
    pub path: String,
    pub resource_type: String,
    pub sha256: String,
    pub bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SceneInstanceProvenance {
    pub name: String,
    pub scene_path: String,
    pub parent_scene_path: String,
    pub source_scene_path: String,
    pub stable_id: u64,
    pub stable_key: String,
    pub stable_id_source: StableIdentitySource,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SceneProvenance {
    pub schema_version: u32,
    pub gobot_version: String,
    pub gobot_commit: String,
    pub build_real_precision: String,
    pub allow_f32_preview: bool,
    pub source_scene_path: String,
    pub referenced_scenes: Vec<ReferencedSceneProvenance>,
    pub referenced_resources: Vec<ReferencedResourceProvenance>,
    pub scene_instances: Vec<SceneInstanceProvenance>,
    pub staged_assets: Vec<StagedAssetProvenance>,
    pub required_features: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SceneConventions {
    pub units: String,
    pub up_axis: String,
    pub quaternion_order: String,
    pub first_step_control_contract: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SceneDiagnostic {
    pub severity: String,
    pub path: String,
    pub message: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SceneDescriptor {
    pub schema_version: u32,
    pub provenance: SceneProvenance,
    pub conventions: SceneConventions,
    pub physics_settings: PhysicsSettingsDescriptor,
    pub robots: Vec<RobotDescriptor>,
    pub cameras: Vec<CameraDescriptor>,
    pub terrains: Vec<TerrainDescriptor>,
    pub loose_collision_shapes: Vec<CollisionShape>,
    pub initial_state: SceneInitialState,
    pub diagnostics: Vec<SceneDiagnostic>,
    pub compiled_physics_artifact: Option<CompiledPhysicsArtifact>,
    pub loose_sensors: Vec<SensorDescriptor>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ManifestFileEntry {
    pub relpath: String,
    pub sha256: String,
    pub bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BundleManifest {
    pub schema_version: u32,
    pub gobot_version: String,
    pub gobot_commit: String,
    pub build_real_precision: String,
    pub allow_f32_preview: bool,
    pub source_scene_path: String,
    pub descriptor_relpath: String,
    pub descriptor_sha256: String,
    pub compiled_mujoco_xml_relpath: String,
    pub compiled_mujoco_xml_sha256: String,
    pub files: Vec<ManifestFileEntry>,
    pub required_features: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct StagedMeshAsset {
    pub schema_version: u32,
    pub vertices_m: Vec<[f64; 3]>,
    pub indices: Vec<u32>,
}
