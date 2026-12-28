//! Generic, domain-neutral declarative startup contract verification for Gobot
//! `SceneDescriptor v1` bundles.
//!
//! Downstream applications define their own role bindings, physics constraints,
//! and expected entity/group/label cardinality in a [`SceneContract`] and run
//! [`SceneBundle::verify_contract`] (or [`SceneBundle::check_contract`]) once at
//! initialization time. Evaluation is non-short-circuiting and returns every
//! violation in deterministic order.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use crate::scene_manifest::{
    AttachmentPadDescriptor, CameraDescriptor, EntityKind, EntityRef, JointDescriptor,
    RobotDescriptor, SceneBundle, StableIdentitySource,
};

/// Inclusive finite `f64` scalar bounds for declarative contract checks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScalarBounds {
    pub min: Option<f64>,
    pub max: Option<f64>,
}

impl ScalarBounds {
    /// Requires `|value - target| <= tolerance`.
    pub fn exact(target: f64, tolerance: f64) -> Self {
        Self {
            min: Some(target - tolerance),
            max: Some(target + tolerance),
        }
    }

    /// Requires `min <= value <= max`.
    pub fn range(min: f64, max: f64) -> Self {
        Self {
            min: Some(min),
            max: Some(max),
        }
    }

    /// Requires `value >= min`.
    pub fn at_least(min: f64) -> Self {
        Self {
            min: Some(min),
            max: None,
        }
    }

    /// Requires `value <= max`.
    pub fn at_most(max: f64) -> Self {
        Self {
            min: None,
            max: Some(max),
        }
    }

    /// Validates that configured bounds are finite and well-ordered (`min <= max`).
    pub fn validate(&self) -> Result<(), String> {
        if let Some(lo) = self.min {
            if !lo.is_finite() {
                return Err(format!("lower bound {} is not finite", lo));
            }
        }
        if let Some(hi) = self.max {
            if !hi.is_finite() {
                return Err(format!("upper bound {} is not finite", hi));
            }
        }
        if let (Some(lo), Some(hi)) = (self.min, self.max) {
            if lo > hi {
                return Err(format!("lower bound {} exceeds upper bound {}", lo, hi));
            }
        }
        Ok(())
    }

    pub fn contains(&self, value: f64) -> bool {
        if !value.is_finite() {
            return false;
        }
        if let Some(lo) = self.min {
            if value < lo {
                return false;
            }
        }
        if let Some(hi) = self.max {
            if value > hi {
                return false;
            }
        }
        true
    }
}

/// Generic selector identifying a scene entity without coupling to any downstream
/// naming convention.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EntitySelector {
    StableKey(String),
    StableId(u64),
    /// Unqualified entity name (or camera `scene_path` / `stable_key` for camera queries).
    /// Fails closed if ambiguous across multiple entities.
    Name(String),
    /// Entity scoped under a specific owning robot (`robot_name` + local entity `name`).
    RobotScopedName { robot: String, name: String },
}

impl EntitySelector {
    pub fn describe(&self) -> String {
        match self {
            EntitySelector::StableKey(k) => format!("stable_key='{}'", k),
            EntitySelector::StableId(id) => format!("stable_id={}", id),
            EntitySelector::Name(n) => format!("name='{}'", n),
            EntitySelector::RobotScopedName { robot, name } => {
                format!("robot='{}', name='{}'", robot, name)
            }
        }
    }

    fn validate(&self) -> Result<(), String> {
        match self {
            EntitySelector::StableKey(k) if k.trim().is_empty() => {
                Err("stable_key selector must not be empty".to_string())
            }
            EntitySelector::StableId(0) => {
                Err("stable_id selector must be non-zero".to_string())
            }
            EntitySelector::Name(n) if n.trim().is_empty() => {
                Err("name selector must not be empty".to_string())
            }
            EntitySelector::RobotScopedName { robot, name }
                if robot.trim().is_empty() || name.trim().is_empty() =>
            {
                Err("robot-scoped selector requires non-empty robot and name".to_string())
            }
            _ => Ok(()),
        }
    }
}

/// Generic requirement on any scene entity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EntityRequirement {
    pub role_tag: Option<String>,
    pub selector: EntitySelector,
    pub expected_kind: Option<EntityKind>,
    pub required_groups: Vec<String>,
    pub expected_semantic_label: Option<String>,
    pub require_non_fallback_identity: bool,
}

impl EntityRequirement {
    pub fn by_stable_key(key: impl Into<String>) -> Self {
        Self::new(EntitySelector::StableKey(key.into()))
    }

    pub fn by_stable_id(id: u64) -> Self {
        Self::new(EntitySelector::StableId(id))
    }

    pub fn by_name(name: impl Into<String>) -> Self {
        Self::new(EntitySelector::Name(name.into()))
    }

    pub fn by_robot_scoped_name(robot: impl Into<String>, name: impl Into<String>) -> Self {
        Self::new(EntitySelector::RobotScopedName {
            robot: robot.into(),
            name: name.into(),
        })
    }

    pub fn new(selector: EntitySelector) -> Self {
        Self {
            role_tag: None,
            selector,
            expected_kind: None,
            required_groups: Vec::new(),
            expected_semantic_label: None,
            require_non_fallback_identity: false,
        }
    }

    pub fn with_role(mut self, role: impl Into<String>) -> Self {
        self.role_tag = Some(role.into());
        self
    }

    pub fn with_kind(mut self, kind: EntityKind) -> Self {
        self.expected_kind = Some(kind);
        self
    }

    pub fn with_group(mut self, group: impl Into<String>) -> Self {
        self.required_groups.push(group.into());
        self
    }

    pub fn with_groups<I, S>(mut self, groups: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.required_groups
            .extend(groups.into_iter().map(Into::into));
        self
    }

    pub fn with_semantic_label(mut self, label: impl Into<String>) -> Self {
        self.expected_semantic_label = Some(label.into());
        self
    }

    pub fn require_non_fallback_identity(mut self, require: bool) -> Self {
        self.require_non_fallback_identity = require;
        self
    }
}

/// Requirement targeting a robot (articulated `Robot3D` or standalone `RigidBody3D`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RobotRequirement {
    pub role_tag: Option<String>,
    pub selector: EntitySelector,
    pub standalone_rigid_body: Option<bool>,
    pub min_links: Option<usize>,
    pub min_joints: Option<usize>,
    pub required_link_names: Vec<String>,
    pub required_joint_names: Vec<String>,
    pub required_groups: Vec<String>,
    pub expected_semantic_label: Option<String>,
    pub require_non_fallback_identity: bool,
}

impl RobotRequirement {
    pub fn by_stable_key(key: impl Into<String>) -> Self {
        Self::new(EntitySelector::StableKey(key.into()))
    }

    pub fn by_stable_id(id: u64) -> Self {
        Self::new(EntitySelector::StableId(id))
    }

    pub fn by_name(name: impl Into<String>) -> Self {
        Self::new(EntitySelector::Name(name.into()))
    }

    pub fn new(selector: EntitySelector) -> Self {
        Self {
            role_tag: None,
            selector,
            standalone_rigid_body: None,
            min_links: None,
            min_joints: None,
            required_link_names: Vec::new(),
            required_joint_names: Vec::new(),
            required_groups: Vec::new(),
            expected_semantic_label: None,
            require_non_fallback_identity: false,
        }
    }

    pub fn with_role(mut self, role: impl Into<String>) -> Self {
        self.role_tag = Some(role.into());
        self
    }

    pub fn standalone_rigid_body(mut self, standalone: bool) -> Self {
        self.standalone_rigid_body = Some(standalone);
        self
    }

    pub fn min_links(mut self, count: usize) -> Self {
        self.min_links = Some(count);
        self
    }

    pub fn min_joints(mut self, count: usize) -> Self {
        self.min_joints = Some(count);
        self
    }

    pub fn require_link(mut self, link_name: impl Into<String>) -> Self {
        self.required_link_names.push(link_name.into());
        self
    }

    pub fn require_joint(mut self, joint_name: impl Into<String>) -> Self {
        self.required_joint_names.push(joint_name.into());
        self
    }

    pub fn with_group(mut self, group: impl Into<String>) -> Self {
        self.required_groups.push(group.into());
        self
    }

    pub fn with_semantic_label(mut self, label: impl Into<String>) -> Self {
        self.expected_semantic_label = Some(label.into());
        self
    }

    pub fn require_non_fallback_identity(mut self, require: bool) -> Self {
        self.require_non_fallback_identity = require;
        self
    }
}

/// Requirement targeting a joint inside a robot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JointRequirement {
    pub role_tag: Option<String>,
    pub selector: EntitySelector,
    pub allowed_joint_types: Vec<String>,
    pub allowed_drive_modes: Vec<String>,
    pub require_initial_state: bool,
    pub require_actuator_in_initial_state: bool,
    pub required_groups: Vec<String>,
    pub expected_semantic_label: Option<String>,
    pub require_non_fallback_identity: bool,
}

impl JointRequirement {
    pub fn by_stable_key(key: impl Into<String>) -> Self {
        Self::new(EntitySelector::StableKey(key.into()))
    }

    pub fn by_stable_id(id: u64) -> Self {
        Self::new(EntitySelector::StableId(id))
    }

    pub fn by_robot_scoped_name(robot: impl Into<String>, joint: impl Into<String>) -> Self {
        Self::new(EntitySelector::RobotScopedName {
            robot: robot.into(),
            name: joint.into(),
        })
    }

    /// Selects a joint by unqualified name (fails closed with
    /// [`ContractViolationKind::AmbiguousEntitySelector`] if multiple robots share the name).
    pub fn by_name(joint: impl Into<String>) -> Self {
        Self::new(EntitySelector::Name(joint.into()))
    }

    pub fn new(selector: EntitySelector) -> Self {
        Self {
            role_tag: None,
            selector,
            allowed_joint_types: Vec::new(),
            allowed_drive_modes: Vec::new(),
            require_initial_state: false,
            require_actuator_in_initial_state: false,
            required_groups: Vec::new(),
            expected_semantic_label: None,
            require_non_fallback_identity: false,
        }
    }

    pub fn with_role(mut self, role: impl Into<String>) -> Self {
        self.role_tag = Some(role.into());
        self
    }

    pub fn allow_joint_type(mut self, joint_type: impl Into<String>) -> Self {
        self.allowed_joint_types.push(joint_type.into());
        self
    }

    pub fn allow_joint_types<I, S>(mut self, types: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.allowed_joint_types
            .extend(types.into_iter().map(Into::into));
        self
    }

    pub fn allow_drive_mode(mut self, drive_mode: impl Into<String>) -> Self {
        self.allowed_drive_modes.push(drive_mode.into());
        self
    }

    pub fn require_initial_state(mut self, require: bool) -> Self {
        self.require_initial_state = require;
        self
    }

    pub fn require_actuator_in_initial_state(mut self, require: bool) -> Self {
        self.require_actuator_in_initial_state = require;
        self
    }

    pub fn with_group(mut self, group: impl Into<String>) -> Self {
        self.required_groups.push(group.into());
        self
    }

    pub fn with_semantic_label(mut self, label: impl Into<String>) -> Self {
        self.expected_semantic_label = Some(label.into());
        self
    }

    pub fn require_non_fallback_identity(mut self, require: bool) -> Self {
        self.require_non_fallback_identity = require;
        self
    }
}

/// Requirement targeting an `AttachmentPad3D` descriptor.
#[derive(Debug, Clone, PartialEq)]
pub struct AttachmentPadRequirement {
    pub role_tag: Option<String>,
    pub selector: EntitySelector,
    pub require_enabled: Option<bool>,
    pub expected_mechanism: Option<String>,
    pub expected_constraint_type: Option<String>,
    pub min_contact_points: Option<usize>,
    pub max_normal_tension_n: Option<ScalarBounds>,
    pub max_tangential_shear_n: Option<ScalarBounds>,
    pub max_total_force_n: Option<ScalarBounds>,
    pub max_peel_moment_nm: Option<ScalarBounds>,
    pub max_twist_moment_nm: Option<ScalarBounds>,
    pub max_total_torque_nm: Option<ScalarBounds>,
    pub overload_break_time_s: Option<ScalarBounds>,
    pub required_groups: Vec<String>,
    pub expected_semantic_label: Option<String>,
    pub require_non_fallback_identity: bool,
}

impl AttachmentPadRequirement {
    pub fn by_stable_key(key: impl Into<String>) -> Self {
        Self::new(EntitySelector::StableKey(key.into()))
    }

    pub fn by_stable_id(id: u64) -> Self {
        Self::new(EntitySelector::StableId(id))
    }

    pub fn by_robot_scoped_name(robot: impl Into<String>, pad: impl Into<String>) -> Self {
        Self::new(EntitySelector::RobotScopedName {
            robot: robot.into(),
            name: pad.into(),
        })
    }

    /// Selects an attachment pad by unqualified name (fails closed with
    /// [`ContractViolationKind::AmbiguousEntitySelector`] if multiple robots share the name).
    pub fn by_name(pad: impl Into<String>) -> Self {
        Self::new(EntitySelector::Name(pad.into()))
    }

    pub fn new(selector: EntitySelector) -> Self {
        Self {
            role_tag: None,
            selector,
            require_enabled: None,
            expected_mechanism: None,
            expected_constraint_type: None,
            min_contact_points: None,
            max_normal_tension_n: None,
            max_tangential_shear_n: None,
            max_total_force_n: None,
            max_peel_moment_nm: None,
            max_twist_moment_nm: None,
            max_total_torque_nm: None,
            overload_break_time_s: None,
            required_groups: Vec::new(),
            expected_semantic_label: None,
            require_non_fallback_identity: false,
        }
    }

    pub fn with_role(mut self, role: impl Into<String>) -> Self {
        self.role_tag = Some(role.into());
        self
    }

    pub fn require_enabled(mut self, enabled: bool) -> Self {
        self.require_enabled = Some(enabled);
        self
    }

    pub fn with_mechanism(mut self, mechanism: impl Into<String>) -> Self {
        self.expected_mechanism = Some(mechanism.into());
        self
    }

    pub fn with_constraint_type(mut self, constraint_type: impl Into<String>) -> Self {
        self.expected_constraint_type = Some(constraint_type.into());
        self
    }

    pub fn min_contact_points(mut self, count: usize) -> Self {
        self.min_contact_points = Some(count);
        self
    }

    pub fn with_max_normal_tension_n(mut self, bounds: ScalarBounds) -> Self {
        self.max_normal_tension_n = Some(bounds);
        self
    }

    pub fn with_max_tangential_shear_n(mut self, bounds: ScalarBounds) -> Self {
        self.max_tangential_shear_n = Some(bounds);
        self
    }

    pub fn with_max_total_force_n(mut self, bounds: ScalarBounds) -> Self {
        self.max_total_force_n = Some(bounds);
        self
    }

    pub fn with_max_peel_moment_nm(mut self, bounds: ScalarBounds) -> Self {
        self.max_peel_moment_nm = Some(bounds);
        self
    }

    pub fn with_max_twist_moment_nm(mut self, bounds: ScalarBounds) -> Self {
        self.max_twist_moment_nm = Some(bounds);
        self
    }

    pub fn with_max_total_torque_nm(mut self, bounds: ScalarBounds) -> Self {
        self.max_total_torque_nm = Some(bounds);
        self
    }

    pub fn with_overload_break_time_s(mut self, bounds: ScalarBounds) -> Self {
        self.overload_break_time_s = Some(bounds);
        self
    }

    pub fn with_group(mut self, group: impl Into<String>) -> Self {
        self.required_groups.push(group.into());
        self
    }

    pub fn with_semantic_label(mut self, label: impl Into<String>) -> Self {
        self.expected_semantic_label = Some(label.into());
        self
    }

    pub fn require_non_fallback_identity(mut self, require: bool) -> Self {
        self.require_non_fallback_identity = require;
        self
    }
}

/// Requirement targeting a calibrated `Camera3D` descriptor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CameraRequirement {
    pub role_tag: Option<String>,
    pub selector: EntitySelector,
    pub expected_optical_frame: Option<String>,
    pub min_width: Option<i64>,
    pub min_height: Option<i64>,
    pub require_stereo: bool,
    pub expected_parent_robot: Option<String>,
    pub expected_parent_link: Option<String>,
    pub required_groups: Vec<String>,
    pub expected_semantic_label: Option<String>,
    pub require_non_fallback_identity: bool,
}

impl CameraRequirement {
    pub fn by_stable_key(key: impl Into<String>) -> Self {
        Self::new(EntitySelector::StableKey(key.into()))
    }

    pub fn by_stable_id(id: u64) -> Self {
        Self::new(EntitySelector::StableId(id))
    }

    pub fn by_name(name: impl Into<String>) -> Self {
        Self::new(EntitySelector::Name(name.into()))
    }

    pub fn new(selector: EntitySelector) -> Self {
        Self {
            role_tag: None,
            selector,
            expected_optical_frame: None,
            min_width: None,
            min_height: None,
            require_stereo: false,
            expected_parent_robot: None,
            expected_parent_link: None,
            required_groups: Vec::new(),
            expected_semantic_label: None,
            require_non_fallback_identity: false,
        }
    }

    pub fn with_role(mut self, role: impl Into<String>) -> Self {
        self.role_tag = Some(role.into());
        self
    }

    pub fn with_optical_frame(mut self, frame: impl Into<String>) -> Self {
        self.expected_optical_frame = Some(frame.into());
        self
    }

    pub fn min_resolution(mut self, width: i64, height: i64) -> Self {
        self.min_width = Some(width);
        self.min_height = Some(height);
        self
    }

    pub fn require_stereo(mut self, stereo: bool) -> Self {
        self.require_stereo = stereo;
        self
    }

    pub fn with_parent_robot(mut self, robot: impl Into<String>) -> Self {
        self.expected_parent_robot = Some(robot.into());
        self
    }

    pub fn with_parent_link(mut self, link: impl Into<String>) -> Self {
        self.expected_parent_link = Some(link.into());
        self
    }

    pub fn with_group(mut self, group: impl Into<String>) -> Self {
        self.required_groups.push(group.into());
        self
    }

    pub fn with_semantic_label(mut self, label: impl Into<String>) -> Self {
        self.expected_semantic_label = Some(label.into());
        self
    }

    pub fn require_non_fallback_identity(mut self, require: bool) -> Self {
        self.require_non_fallback_identity = require;
        self
    }
}

/// Cardinality and identity constraint over entities belonging to a persistent group.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroupRequirement {
    pub group: String,
    pub expected_kind: Option<EntityKind>,
    pub min_members: usize,
    pub max_members: Option<usize>,
    pub require_non_fallback_identities: bool,
}

impl GroupRequirement {
    pub fn at_least(group: impl Into<String>, min_members: usize) -> Self {
        Self {
            group: group.into(),
            expected_kind: None,
            min_members,
            max_members: None,
            require_non_fallback_identities: false,
        }
    }

    pub fn exact(group: impl Into<String>, count: usize) -> Self {
        Self {
            group: group.into(),
            expected_kind: None,
            min_members: count,
            max_members: Some(count),
            require_non_fallback_identities: false,
        }
    }

    pub fn between(group: impl Into<String>, min_members: usize, max_members: usize) -> Self {
        Self {
            group: group.into(),
            expected_kind: None,
            min_members,
            max_members: Some(max_members),
            require_non_fallback_identities: false,
        }
    }

    pub fn with_kind(mut self, kind: EntityKind) -> Self {
        self.expected_kind = Some(kind);
        self
    }

    pub fn require_non_fallback_identities(mut self, require: bool) -> Self {
        self.require_non_fallback_identities = require;
        self
    }
}

/// Cardinality and identity constraint over entities carrying a given `semantic_label`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SemanticLabelRequirement {
    pub label: String,
    pub expected_kind: Option<EntityKind>,
    pub min_members: usize,
    pub max_members: Option<usize>,
    pub require_non_fallback_identities: bool,
}

impl SemanticLabelRequirement {
    pub fn at_least(label: impl Into<String>, min_members: usize) -> Self {
        Self {
            label: label.into(),
            expected_kind: None,
            min_members,
            max_members: None,
            require_non_fallback_identities: false,
        }
    }

    pub fn exact(label: impl Into<String>, count: usize) -> Self {
        Self {
            label: label.into(),
            expected_kind: None,
            min_members: count,
            max_members: Some(count),
            require_non_fallback_identities: false,
        }
    }

    pub fn between(label: impl Into<String>, min_members: usize, max_members: usize) -> Self {
        Self {
            label: label.into(),
            expected_kind: None,
            min_members,
            max_members: Some(max_members),
            require_non_fallback_identities: false,
        }
    }

    pub fn with_kind(mut self, kind: EntityKind) -> Self {
        self.expected_kind = Some(kind);
        self
    }

    pub fn require_non_fallback_identities(mut self, require: bool) -> Self {
        self.require_non_fallback_identities = require;
        self
    }
}

/// Declarative startup contract verified against a loaded [`SceneBundle`].
#[derive(Debug, Clone, PartialEq)]
pub struct SceneContract {
    pub require_double_precision: bool,
    pub require_compiled_mujoco_artifact: bool,
    pub verify_compiled_mujoco_artifact_on_disk: bool,
    pub require_authored_physics_settings: bool,
    pub require_referenced_resources_provenance: bool,
    pub forbid_path_fallback_identities: bool,
    pub forbid_all_path_fallback_identities: bool,
    pub fixed_time_step_s: Option<ScalarBounds>,
    pub min_resolved_weld_slots: Option<u64>,
    pub min_resolved_connect_slots: Option<u64>,
    pub required_entities: Vec<EntityRequirement>,
    pub required_robots: Vec<RobotRequirement>,
    pub required_joints: Vec<JointRequirement>,
    pub required_attachment_pads: Vec<AttachmentPadRequirement>,
    pub required_cameras: Vec<CameraRequirement>,
    pub required_groups: Vec<GroupRequirement>,
    pub required_semantic_labels: Vec<SemanticLabelRequirement>,
}

impl Default for SceneContract {
    fn default() -> Self {
        Self {
            require_double_precision: true,
            require_compiled_mujoco_artifact: false,
            verify_compiled_mujoco_artifact_on_disk: false,
            require_authored_physics_settings: false,
            require_referenced_resources_provenance: false,
            forbid_path_fallback_identities: false,
            forbid_all_path_fallback_identities: false,
            fixed_time_step_s: None,
            min_resolved_weld_slots: None,
            min_resolved_connect_slots: None,
            required_entities: Vec::new(),
            required_robots: Vec::new(),
            required_joints: Vec::new(),
            required_attachment_pads: Vec::new(),
            required_cameras: Vec::new(),
            required_groups: Vec::new(),
            required_semantic_labels: Vec::new(),
        }
    }
}

impl SceneContract {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn require_double_precision(mut self, require: bool) -> Self {
        self.require_double_precision = require;
        self
    }

    pub fn require_compiled_mujoco_artifact(mut self, require: bool) -> Self {
        self.require_compiled_mujoco_artifact = require;
        self
    }

    pub fn verify_compiled_mujoco_artifact_on_disk(mut self, verify: bool) -> Self {
        self.verify_compiled_mujoco_artifact_on_disk = verify;
        self
    }

    pub fn require_authored_physics_settings(mut self, require: bool) -> Self {
        self.require_authored_physics_settings = require;
        self
    }

    pub fn require_referenced_resources_provenance(mut self, require: bool) -> Self {
        self.require_referenced_resources_provenance = require;
        self
    }

    pub fn forbid_path_fallback_identities(mut self, forbid: bool) -> Self {
        self.forbid_path_fallback_identities = forbid;
        self
    }

    pub fn forbid_all_path_fallback_identities(mut self, forbid: bool) -> Self {
        self.forbid_all_path_fallback_identities = forbid;
        self
    }

    pub fn with_fixed_time_step(mut self, bounds: ScalarBounds) -> Self {
        self.fixed_time_step_s = Some(bounds);
        self
    }

    pub fn with_fixed_time_step_exact(mut self, dt_s: f64, tolerance_s: f64) -> Self {
        self.fixed_time_step_s = Some(ScalarBounds::exact(dt_s, tolerance_s));
        self
    }

    pub fn with_min_resolved_weld_slots(mut self, slots: u64) -> Self {
        self.min_resolved_weld_slots = Some(slots);
        self
    }

    pub fn with_min_resolved_connect_slots(mut self, slots: u64) -> Self {
        self.min_resolved_connect_slots = Some(slots);
        self
    }

    pub fn require_entity(mut self, req: EntityRequirement) -> Self {
        self.required_entities.push(req);
        self
    }

    pub fn require_robot(mut self, req: RobotRequirement) -> Self {
        self.required_robots.push(req);
        self
    }

    pub fn require_joint(mut self, req: JointRequirement) -> Self {
        self.required_joints.push(req);
        self
    }

    pub fn require_attachment_pad(mut self, req: AttachmentPadRequirement) -> Self {
        self.required_attachment_pads.push(req);
        self
    }

    pub fn require_camera(mut self, req: CameraRequirement) -> Self {
        self.required_cameras.push(req);
        self
    }

    pub fn require_group(mut self, req: GroupRequirement) -> Self {
        self.required_groups.push(req);
        self
    }

    pub fn require_semantic_label(mut self, req: SemanticLabelRequirement) -> Self {
        self.required_semantic_labels.push(req);
        self
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ContractViolationKind {
    InvalidContractRequirement,
    PrecisionMismatch,
    MissingCompiledArtifact,
    ArtifactIntegrityError,
    MissingAuthoredPhysicsSettings,
    MissingProvenanceMetadata,
    TimeStepOutOfBounds,
    InsufficientDynamicAttachmentSlots,
    MissingEntity,
    AmbiguousEntitySelector,
    EntityKindMismatch,
    IdentityFallbackForbidden,
    MissingGroupMembership,
    SemanticLabelMismatch,
    RobotConstraintMismatch,
    JointConstraintMismatch,
    AttachmentPadConstraintMismatch,
    CameraConstraintMismatch,
    GroupCardinalityMismatch,
    SemanticLabelCardinalityMismatch,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContractViolation {
    pub kind: ContractViolationKind,
    pub subject: String,
    pub message: String,
}

impl fmt::Display for ContractViolation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{:?}] {}: {}", self.kind, self.subject, self.message)
    }
}

/// Verified binding from a caller-provided `role_tag` to its resolved scene entity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedRoleBinding {
    pub role: String,
    pub kind: EntityKind,
    pub stable_id: u64,
    pub stable_key: String,
    pub name: String,
    pub scene_path: String,
}

/// Complete, non-short-circuiting outcome of evaluating a [`SceneContract`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContractReport {
    pub resolved_roles: BTreeMap<String, ResolvedRoleBinding>,
    pub violations: Vec<ContractViolation>,
}

impl ContractReport {
    pub fn is_ok(&self) -> bool {
        self.violations.is_empty()
    }

    pub fn role(&self, role_tag: &str) -> Option<&ResolvedRoleBinding> {
        self.resolved_roles.get(role_tag)
    }
}

/// Error returned by [`SceneBundle::verify_contract`] containing every violation
/// discovered during startup contract verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContractError {
    pub violations: Vec<ContractViolation>,
}

impl ContractError {
    pub fn violations(&self) -> &[ContractViolation] {
        &self.violations
    }
}

impl fmt::Display for ContractError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "scene contract verification failed with {} violation(s):",
            self.violations.len()
        )?;
        for (idx, v) in self.violations.iter().enumerate() {
            writeln!(f, "  {}. {}", idx + 1, v)?;
        }
        Ok(())
    }
}

impl std::error::Error for ContractError {}

pub(crate) fn evaluate_contract(bundle: &SceneBundle, contract: &SceneContract) -> ContractReport {
    let mut violations = Vec::new();
    let mut resolved_roles = BTreeMap::new();
    let mut declared_roles = BTreeSet::new();

    let desc = bundle.descriptor();

    let mut register_role = |role_tag: &Option<String>,
                             kind: EntityKind,
                             id: &crate::scene_manifest::EntityIdentity,
                             violations: &mut Vec<ContractViolation>| {
        if let Some(tag) = role_tag {
            if tag.trim().is_empty() {
                violations.push(ContractViolation {
                    kind: ContractViolationKind::InvalidContractRequirement,
                    subject: "<empty_role_tag>".to_string(),
                    message: "role_tag must not be empty or whitespace".to_string(),
                });
                return;
            }
            if !declared_roles.insert(tag.clone()) {
                violations.push(ContractViolation {
                    kind: ContractViolationKind::InvalidContractRequirement,
                    subject: tag.clone(),
                    message: format!("duplicate role_tag '{}' in SceneContract", tag),
                });
                return;
            }
            resolved_roles.insert(
                tag.clone(),
                ResolvedRoleBinding {
                    role: tag.clone(),
                    kind,
                    stable_id: id.stable_id,
                    stable_key: id.stable_key.clone(),
                    name: id.name.clone(),
                    scene_path: id.scene_path.clone(),
                },
            );
        }
    };

    // 1. Precision & provenance requirements.
    if contract.require_double_precision
        && (desc.provenance.build_real_precision != "f64" || desc.provenance.allow_f32_preview)
    {
        violations.push(ContractViolation {
            kind: ContractViolationKind::PrecisionMismatch,
            subject: "provenance".to_string(),
            message: format!(
                "contract requires f64 production bundle, found build_real_precision='{}' (allow_f32_preview={})",
                desc.provenance.build_real_precision, desc.provenance.allow_f32_preview
            ),
        });
    }

    if contract.require_referenced_resources_provenance
        && desc.provenance.referenced_resources.is_empty()
        && desc.provenance.scene_instances.is_empty()
        && desc.provenance.referenced_scenes.is_empty()
    {
        violations.push(ContractViolation {
            kind: ContractViolationKind::MissingProvenanceMetadata,
            subject: "provenance.referenced_resources".to_string(),
            message: "contract requires non-empty dependency provenance metadata".to_string(),
        });
    }

    // 2. Compiled MuJoCo artifact presence & optional on-disk SHA-256 re-verification.
    if contract.require_compiled_mujoco_artifact && desc.compiled_physics_artifact.is_none() {
        violations.push(ContractViolation {
            kind: ContractViolationKind::MissingCompiledArtifact,
            subject: "compiled_physics_artifact".to_string(),
            message: "bundle does not contain a compiled MuJoCo artifact".to_string(),
        });
    }
    if contract.verify_compiled_mujoco_artifact_on_disk {
        match bundle.compiled_mujoco_xml_path() {
            Ok(Some(_)) => {}
            Ok(None) => {
                if !contract.require_compiled_mujoco_artifact {
                    violations.push(ContractViolation {
                        kind: ContractViolationKind::MissingCompiledArtifact,
                        subject: "compiled_physics_artifact".to_string(),
                        message: "verify_compiled_mujoco_artifact_on_disk requested but bundle has no compiled artifact".to_string(),
                    });
                }
            }
            Err(err) => {
                violations.push(ContractViolation {
                    kind: ContractViolationKind::ArtifactIntegrityError,
                    subject: "compiled_physics_artifact".to_string(),
                    message: err.to_string(),
                });
            }
        }
    }

    // 3. Physics settings & dynamic attachment pool requirements.
    if contract.require_authored_physics_settings
        && !desc.physics_settings.has_scene_authored_settings
    {
        violations.push(ContractViolation {
            kind: ContractViolationKind::MissingAuthoredPhysicsSettings,
            subject: "physics_settings".to_string(),
            message: "scene does not contain an authored PhysicsSettings node".to_string(),
        });
    }
    if let Some(bounds) = contract.fixed_time_step_s {
        if let Err(err) = bounds.validate() {
            violations.push(ContractViolation {
                kind: ContractViolationKind::InvalidContractRequirement,
                subject: "physics_settings.fixed_time_step_s".to_string(),
                message: format!("invalid fixed_time_step_s bounds: {}", err),
            });
        } else if !bounds.contains(desc.physics_settings.fixed_time_step_s) {
            violations.push(ContractViolation {
                kind: ContractViolationKind::TimeStepOutOfBounds,
                subject: "physics_settings.fixed_time_step_s".to_string(),
                message: format!(
                    "fixed_time_step_s={} outside contract bounds [{:?}, {:?}]",
                    desc.physics_settings.fixed_time_step_s, bounds.min, bounds.max
                ),
            });
        }
    }
    if let Some(min_weld) = contract.min_resolved_weld_slots {
        if desc.physics_settings.resolved_dynamic_weld_slots < min_weld {
            violations.push(ContractViolation {
                kind: ContractViolationKind::InsufficientDynamicAttachmentSlots,
                subject: "physics_settings.resolved_dynamic_weld_slots".to_string(),
                message: format!(
                    "resolved_dynamic_weld_slots={} < required minimum {}",
                    desc.physics_settings.resolved_dynamic_weld_slots, min_weld
                ),
            });
        }
    }
    if let Some(min_connect) = contract.min_resolved_connect_slots {
        if desc.physics_settings.resolved_dynamic_connect_slots < min_connect {
            violations.push(ContractViolation {
                kind: ContractViolationKind::InsufficientDynamicAttachmentSlots,
                subject: "physics_settings.resolved_dynamic_connect_slots".to_string(),
                message: format!(
                    "resolved_dynamic_connect_slots={} < required minimum {}",
                    desc.physics_settings.resolved_dynamic_connect_slots, min_connect
                ),
            });
        }
    }

    // 4. Optional whole-scene PathFallback prohibition.
    if contract.forbid_all_path_fallback_identities {
        for entity in bundle.all_entities() {
            if entity.identity().stable_id_source == StableIdentitySource::PathFallback {
                violations.push(ContractViolation {
                    kind: ContractViolationKind::IdentityFallbackForbidden,
                    subject: entity.scene_path().to_string(),
                    message: format!(
                        "{} '{}' uses path_fallback identity ('{}')",
                        entity.kind(),
                        entity.name(),
                        entity.stable_key()
                    ),
                });
            }
        }
    }

    // 5. Generic entity requirements.
    for req in &contract.required_entities {
        let subject = req
            .role_tag
            .clone()
            .unwrap_or_else(|| req.selector.describe());
        if let Err(err) = req.selector.validate() {
            violations.push(ContractViolation {
                kind: ContractViolationKind::InvalidContractRequirement,
                subject,
                message: err,
            });
            continue;
        }
        match resolve_entity_for_contract(bundle, &req.selector, req.expected_kind) {
            ResolveOutcome::Found(entity) => {
                if let Some(expected_kind) = req.expected_kind {
                    if entity.kind() != expected_kind {
                        violations.push(ContractViolation {
                            kind: ContractViolationKind::EntityKindMismatch,
                            subject: subject.clone(),
                            message: format!(
                                "selector {} resolved to kind {}, expected {}",
                                req.selector.describe(),
                                entity.kind(),
                                expected_kind
                            ),
                        });
                    }
                }
                check_identity_constraints(
                    &subject,
                    entity.identity(),
                    &req.required_groups,
                    &req.expected_semantic_label,
                    req.require_non_fallback_identity || contract.forbid_path_fallback_identities,
                    &mut violations,
                );
                register_role(&req.role_tag, entity.kind(), entity.identity(), &mut violations);
            }
            ResolveOutcome::Missing => {
                violations.push(ContractViolation {
                    kind: ContractViolationKind::MissingEntity,
                    subject,
                    message: format!(
                        "required entity ({}) not found in scene bundle",
                        req.selector.describe()
                    ),
                });
            }
            ResolveOutcome::Ambiguous(count) => {
                violations.push(ContractViolation {
                    kind: ContractViolationKind::AmbiguousEntitySelector,
                    subject,
                    message: format!(
                        "selector {} matched {} entities; disambiguate with StableKey, StableId, or RobotScopedName",
                        req.selector.describe(),
                        count
                    ),
                });
            }
        }
    }

    // 6. Robot requirements.
    for req in &contract.required_robots {
        let subject = req
            .role_tag
            .clone()
            .unwrap_or_else(|| format!("robot({})", req.selector.describe()));
        if let Err(err) = req.selector.validate() {
            violations.push(ContractViolation {
                kind: ContractViolationKind::InvalidContractRequirement,
                subject,
                message: err,
            });
            continue;
        }
        let robot = match resolve_robot_for_contract(bundle, &req.selector) {
            TypedResolveOutcome::Found(r) => r,
            TypedResolveOutcome::Missing => {
                violations.push(ContractViolation {
                    kind: ContractViolationKind::MissingEntity,
                    subject,
                    message: format!("required robot ({}) not found", req.selector.describe()),
                });
                continue;
            }
            TypedResolveOutcome::WrongKind(actual) => {
                violations.push(ContractViolation {
                    kind: ContractViolationKind::EntityKindMismatch,
                    subject,
                    message: format!(
                        "robot selector {} resolved to {}, expected robot",
                        req.selector.describe(),
                        actual
                    ),
                });
                continue;
            }
            TypedResolveOutcome::Ambiguous(count) => {
                violations.push(ContractViolation {
                    kind: ContractViolationKind::AmbiguousEntitySelector,
                    subject,
                    message: format!(
                        "robot selector {} matched {} robots; disambiguate with StableKey or StableId",
                        req.selector.describe(),
                        count
                    ),
                });
                continue;
            }
            TypedResolveOutcome::Invalid(msg) => {
                violations.push(ContractViolation {
                    kind: ContractViolationKind::InvalidContractRequirement,
                    subject,
                    message: msg,
                });
                continue;
            }
        };
        if let Some(expected_standalone) = req.standalone_rigid_body {
            if robot.standalone_rigid_body != expected_standalone {
                violations.push(ContractViolation {
                    kind: ContractViolationKind::RobotConstraintMismatch,
                    subject: subject.clone(),
                    message: format!(
                        "robot '{}' has standalone_rigid_body={}, expected {}",
                        robot.identity.name, robot.standalone_rigid_body, expected_standalone
                    ),
                });
            }
        }
        if let Some(min_links) = req.min_links {
            if robot.links.len() < min_links {
                violations.push(ContractViolation {
                    kind: ContractViolationKind::RobotConstraintMismatch,
                    subject: subject.clone(),
                    message: format!(
                        "robot '{}' has {} links, expected at least {}",
                        robot.identity.name,
                        robot.links.len(),
                        min_links
                    ),
                });
            }
        }
        if let Some(min_joints) = req.min_joints {
            if robot.joints.len() < min_joints {
                violations.push(ContractViolation {
                    kind: ContractViolationKind::RobotConstraintMismatch,
                    subject: subject.clone(),
                    message: format!(
                        "robot '{}' has {} joints, expected at least {}",
                        robot.identity.name,
                        robot.joints.len(),
                        min_joints
                    ),
                });
            }
        }
        for link_name in &req.required_link_names {
            if !robot.links.iter().any(|l| &l.identity.name == link_name) {
                violations.push(ContractViolation {
                    kind: ContractViolationKind::RobotConstraintMismatch,
                    subject: subject.clone(),
                    message: format!(
                        "robot '{}' is missing required link '{}'",
                        robot.identity.name, link_name
                    ),
                });
            }
        }
        for joint_name in &req.required_joint_names {
            if !robot.joints.iter().any(|j| &j.identity.name == joint_name) {
                violations.push(ContractViolation {
                    kind: ContractViolationKind::RobotConstraintMismatch,
                    subject: subject.clone(),
                    message: format!(
                        "robot '{}' is missing required joint '{}'",
                        robot.identity.name, joint_name
                    ),
                });
            }
        }
        check_identity_constraints(
            &subject,
            &robot.identity,
            &req.required_groups,
            &req.expected_semantic_label,
            req.require_non_fallback_identity || contract.forbid_path_fallback_identities,
            &mut violations,
        );
        register_role(&req.role_tag, EntityKind::Robot, &robot.identity, &mut violations);
    }

    // 7. Joint requirements.
    for req in &contract.required_joints {
        let subject = req
            .role_tag
            .clone()
            .unwrap_or_else(|| format!("joint({})", req.selector.describe()));
        if let Err(err) = req.selector.validate() {
            violations.push(ContractViolation {
                kind: ContractViolationKind::InvalidContractRequirement,
                subject,
                message: err,
            });
            continue;
        }
        let (robot, joint) = match resolve_joint_for_contract(bundle, &req.selector) {
            TypedResolveOutcome::Found(pair) => pair,
            TypedResolveOutcome::Missing => {
                violations.push(ContractViolation {
                    kind: ContractViolationKind::MissingEntity,
                    subject,
                    message: format!("required joint ({}) not found", req.selector.describe()),
                });
                continue;
            }
            TypedResolveOutcome::WrongKind(actual) => {
                violations.push(ContractViolation {
                    kind: ContractViolationKind::EntityKindMismatch,
                    subject,
                    message: format!(
                        "joint selector {} resolved to {}, expected joint",
                        req.selector.describe(),
                        actual
                    ),
                });
                continue;
            }
            TypedResolveOutcome::Ambiguous(count) => {
                violations.push(ContractViolation {
                    kind: ContractViolationKind::AmbiguousEntitySelector,
                    subject,
                    message: format!(
                        "joint selector {} matched {} joints; disambiguate with StableKey, StableId, or RobotScopedName",
                        req.selector.describe(),
                        count
                    ),
                });
                continue;
            }
            TypedResolveOutcome::Invalid(msg) => {
                violations.push(ContractViolation {
                    kind: ContractViolationKind::InvalidContractRequirement,
                    subject,
                    message: msg,
                });
                continue;
            }
        };
        if !req.allowed_joint_types.is_empty()
            && !req.allowed_joint_types.iter().any(|t| t == &joint.joint_type)
        {
            violations.push(ContractViolation {
                kind: ContractViolationKind::JointConstraintMismatch,
                subject: subject.clone(),
                message: format!(
                    "joint '{}::{}' has joint_type='{}', expected one of {:?}",
                    robot.identity.name, joint.identity.name, joint.joint_type, req.allowed_joint_types
                ),
            });
        }
        if !req.allowed_drive_modes.is_empty()
            && !req
                .allowed_drive_modes
                .iter()
                .any(|m| m == &joint.actuator.drive_mode)
        {
            violations.push(ContractViolation {
                kind: ContractViolationKind::JointConstraintMismatch,
                subject: subject.clone(),
                message: format!(
                    "joint '{}::{}' has drive_mode='{}', expected one of {:?}",
                    robot.identity.name,
                    joint.identity.name,
                    joint.actuator.drive_mode,
                    req.allowed_drive_modes
                ),
            });
        }
        if req.require_initial_state
            && bundle
                .initial_joint_state(&robot.identity.name, &joint.identity.name)
                .is_none()
        {
            violations.push(ContractViolation {
                kind: ContractViolationKind::JointConstraintMismatch,
                subject: subject.clone(),
                message: format!(
                    "joint '{}::{}' has no entry in initial_state.joints",
                    robot.identity.name, joint.identity.name
                ),
            });
        }
        if req.require_actuator_in_initial_state
            && bundle
                .initial_actuator_state(&robot.identity.name, &joint.identity.name)
                .is_none()
        {
            violations.push(ContractViolation {
                kind: ContractViolationKind::JointConstraintMismatch,
                subject: subject.clone(),
                message: format!(
                    "joint '{}::{}' has no actuator entry in initial_state.actuators",
                    robot.identity.name, joint.identity.name
                ),
            });
        }
        check_identity_constraints(
            &subject,
            &joint.identity,
            &req.required_groups,
            &req.expected_semantic_label,
            req.require_non_fallback_identity || contract.forbid_path_fallback_identities,
            &mut violations,
        );
        register_role(&req.role_tag, EntityKind::Joint, &joint.identity, &mut violations);
    }

    // 8. Attachment pad requirements.
    for req in &contract.required_attachment_pads {
        let subject = req
            .role_tag
            .clone()
            .unwrap_or_else(|| format!("attachment_pad({})", req.selector.describe()));
        if let Err(err) = req.selector.validate() {
            violations.push(ContractViolation {
                kind: ContractViolationKind::InvalidContractRequirement,
                subject,
                message: err,
            });
            continue;
        }
        let (robot, pad) = match resolve_pad_for_contract(bundle, &req.selector) {
            TypedResolveOutcome::Found(pair) => pair,
            TypedResolveOutcome::Missing => {
                violations.push(ContractViolation {
                    kind: ContractViolationKind::MissingEntity,
                    subject,
                    message: format!(
                        "required attachment pad ({}) not found",
                        req.selector.describe()
                    ),
                });
                continue;
            }
            TypedResolveOutcome::WrongKind(actual) => {
                violations.push(ContractViolation {
                    kind: ContractViolationKind::EntityKindMismatch,
                    subject,
                    message: format!(
                        "attachment pad selector {} resolved to {}, expected attachment_pad",
                        req.selector.describe(),
                        actual
                    ),
                });
                continue;
            }
            TypedResolveOutcome::Ambiguous(count) => {
                violations.push(ContractViolation {
                    kind: ContractViolationKind::AmbiguousEntitySelector,
                    subject,
                    message: format!(
                        "attachment pad selector {} matched {} pads; disambiguate with StableKey, StableId, or RobotScopedName",
                        req.selector.describe(),
                        count
                    ),
                });
                continue;
            }
            TypedResolveOutcome::Invalid(msg) => {
                violations.push(ContractViolation {
                    kind: ContractViolationKind::InvalidContractRequirement,
                    subject,
                    message: msg,
                });
                continue;
            }
        };
        if let Some(expected_enabled) = req.require_enabled {
            if pad.enabled != expected_enabled {
                violations.push(ContractViolation {
                    kind: ContractViolationKind::AttachmentPadConstraintMismatch,
                    subject: subject.clone(),
                    message: format!(
                        "pad '{}::{}' enabled={}, expected {}",
                        robot.identity.name, pad.identity.name, pad.enabled, expected_enabled
                    ),
                });
            }
        }
        if let Some(ref mech) = req.expected_mechanism {
            if &pad.mechanism != mech {
                violations.push(ContractViolation {
                    kind: ContractViolationKind::AttachmentPadConstraintMismatch,
                    subject: subject.clone(),
                    message: format!(
                        "pad '{}::{}' mechanism='{}', expected '{}'",
                        robot.identity.name, pad.identity.name, pad.mechanism, mech
                    ),
                });
            }
        }
        if let Some(ref ctype) = req.expected_constraint_type {
            if &pad.constraint_type != ctype {
                violations.push(ContractViolation {
                    kind: ContractViolationKind::AttachmentPadConstraintMismatch,
                    subject: subject.clone(),
                    message: format!(
                        "pad '{}::{}' constraint_type='{}', expected '{}'",
                        robot.identity.name, pad.identity.name, pad.constraint_type, ctype
                    ),
                });
            }
        }
        if let Some(min_pts) = req.min_contact_points {
            if pad.contact_point_offsets_m.len() < min_pts {
                violations.push(ContractViolation {
                    kind: ContractViolationKind::AttachmentPadConstraintMismatch,
                    subject: subject.clone(),
                    message: format!(
                        "pad '{}::{}' has {} contact points, expected at least {}",
                        robot.identity.name,
                        pad.identity.name,
                        pad.contact_point_offsets_m.len(),
                        min_pts
                    ),
                });
            }
        }
        check_pad_scalar_bound(
            &subject,
            "max_normal_tension_n",
            pad.overload_limits.max_normal_tension_n,
            req.max_normal_tension_n,
            &mut violations,
        );
        check_pad_scalar_bound(
            &subject,
            "max_tangential_shear_n",
            pad.overload_limits.max_tangential_shear_n,
            req.max_tangential_shear_n,
            &mut violations,
        );
        check_pad_scalar_bound(
            &subject,
            "max_total_force_n",
            pad.overload_limits.max_total_force_n,
            req.max_total_force_n,
            &mut violations,
        );
        check_pad_scalar_bound(
            &subject,
            "max_peel_moment_nm",
            pad.overload_limits.max_peel_moment_nm,
            req.max_peel_moment_nm,
            &mut violations,
        );
        check_pad_scalar_bound(
            &subject,
            "max_twist_moment_nm",
            pad.overload_limits.max_twist_moment_nm,
            req.max_twist_moment_nm,
            &mut violations,
        );
        check_pad_scalar_bound(
            &subject,
            "max_total_torque_nm",
            pad.overload_limits.max_total_torque_nm,
            req.max_total_torque_nm,
            &mut violations,
        );
        check_pad_scalar_bound(
            &subject,
            "overload_break_time_s",
            pad.overload_limits.overload_break_time_s,
            req.overload_break_time_s,
            &mut violations,
        );
        check_identity_constraints(
            &subject,
            &pad.identity,
            &req.required_groups,
            &req.expected_semantic_label,
            req.require_non_fallback_identity || contract.forbid_path_fallback_identities,
            &mut violations,
        );
        register_role(
            &req.role_tag,
            EntityKind::AttachmentPad,
            &pad.identity,
            &mut violations,
        );
    }

    // 9. Camera requirements.
    for req in &contract.required_cameras {
        let subject = req
            .role_tag
            .clone()
            .unwrap_or_else(|| format!("camera({})", req.selector.describe()));
        if let Err(err) = req.selector.validate() {
            violations.push(ContractViolation {
                kind: ContractViolationKind::InvalidContractRequirement,
                subject,
                message: err,
            });
            continue;
        }
        let cam = match resolve_camera_for_contract(bundle, &req.selector) {
            TypedResolveOutcome::Found(c) => c,
            TypedResolveOutcome::Missing => {
                violations.push(ContractViolation {
                    kind: ContractViolationKind::MissingEntity,
                    subject,
                    message: format!("required camera ({}) not found", req.selector.describe()),
                });
                continue;
            }
            TypedResolveOutcome::WrongKind(actual) => {
                violations.push(ContractViolation {
                    kind: ContractViolationKind::EntityKindMismatch,
                    subject,
                    message: format!(
                        "camera selector {} resolved to {}, expected camera",
                        req.selector.describe(),
                        actual
                    ),
                });
                continue;
            }
            TypedResolveOutcome::Ambiguous(count) => {
                violations.push(ContractViolation {
                    kind: ContractViolationKind::AmbiguousEntitySelector,
                    subject,
                    message: format!(
                        "camera selector {} matched {} cameras; disambiguate with StableKey or StableId",
                        req.selector.describe(),
                        count
                    ),
                });
                continue;
            }
            TypedResolveOutcome::Invalid(msg) => {
                violations.push(ContractViolation {
                    kind: ContractViolationKind::InvalidContractRequirement,
                    subject,
                    message: msg,
                });
                continue;
            }
        };
        if let Some(ref expected_frame) = req.expected_optical_frame {
            if &cam.intrinsics.optical_frame != expected_frame {
                violations.push(ContractViolation {
                    kind: ContractViolationKind::CameraConstraintMismatch,
                    subject: subject.clone(),
                    message: format!(
                        "camera '{}' optical_frame='{}', expected '{}'",
                        cam.identity.name, cam.intrinsics.optical_frame, expected_frame
                    ),
                });
            }
        }
        if let Some(min_w) = req.min_width {
            if cam.intrinsics.width < min_w {
                violations.push(ContractViolation {
                    kind: ContractViolationKind::CameraConstraintMismatch,
                    subject: subject.clone(),
                    message: format!(
                        "camera '{}' width={} < required minimum {}",
                        cam.identity.name, cam.intrinsics.width, min_w
                    ),
                });
            }
        }
        if let Some(min_h) = req.min_height {
            if cam.intrinsics.height < min_h {
                violations.push(ContractViolation {
                    kind: ContractViolationKind::CameraConstraintMismatch,
                    subject: subject.clone(),
                    message: format!(
                        "camera '{}' height={} < required minimum {}",
                        cam.identity.name, cam.intrinsics.height, min_h
                    ),
                });
            }
        }
        if req.require_stereo && cam.stereo_baseline_m <= 0.0 {
            violations.push(ContractViolation {
                kind: ContractViolationKind::CameraConstraintMismatch,
                subject: subject.clone(),
                message: format!(
                    "camera '{}' has stereo_baseline_m={}, expected > 0 for stereo camera",
                    cam.identity.name, cam.stereo_baseline_m
                ),
            });
        }
        if let Some(ref parent_robot) = req.expected_parent_robot {
            if &cam.parent_robot_name != parent_robot {
                violations.push(ContractViolation {
                    kind: ContractViolationKind::CameraConstraintMismatch,
                    subject: subject.clone(),
                    message: format!(
                        "camera '{}' parent_robot_name='{}', expected '{}'",
                        cam.identity.name, cam.parent_robot_name, parent_robot
                    ),
                });
            }
        }
        if let Some(ref parent_link) = req.expected_parent_link {
            if &cam.parent_link_name != parent_link {
                violations.push(ContractViolation {
                    kind: ContractViolationKind::CameraConstraintMismatch,
                    subject: subject.clone(),
                    message: format!(
                        "camera '{}' parent_link_name='{}', expected '{}'",
                        cam.identity.name, cam.parent_link_name, parent_link
                    ),
                });
            }
        }
        check_identity_constraints(
            &subject,
            &cam.identity,
            &req.required_groups,
            &req.expected_semantic_label,
            req.require_non_fallback_identity || contract.forbid_path_fallback_identities,
            &mut violations,
        );
        register_role(&req.role_tag, EntityKind::Camera, &cam.identity, &mut violations);
    }

    // 10. Group cardinality requirements.
    for req in &contract.required_groups {
        let subject = format!("group('{}')", req.group);
        if req.group.trim().is_empty() {
            violations.push(ContractViolation {
                kind: ContractViolationKind::InvalidContractRequirement,
                subject,
                message: "group name must not be empty".to_string(),
            });
            continue;
        }
        if let Some(max_m) = req.max_members {
            if req.min_members > max_m {
                violations.push(ContractViolation {
                    kind: ContractViolationKind::InvalidContractRequirement,
                    subject,
                    message: format!(
                        "invalid group cardinality bounds: min_members={} > max_members={}",
                        req.min_members, max_m
                    ),
                });
                continue;
            }
        }
        let members = match req.expected_kind {
            Some(kind) => bundle.members_of_group_with_kind(&req.group, kind),
            None => bundle.members_of_group(&req.group),
        };
        if members.len() < req.min_members
            || req.max_members.map_or(false, |max_m| members.len() > max_m)
        {
            violations.push(ContractViolation {
                kind: ContractViolationKind::GroupCardinalityMismatch,
                subject: subject.clone(),
                message: format!(
                    "group '{}' (kind={:?}) has {} member(s), expected min={}, max={:?}",
                    req.group,
                    req.expected_kind,
                    members.len(),
                    req.min_members,
                    req.max_members
                ),
            });
        }
        if req.require_non_fallback_identities || contract.forbid_path_fallback_identities {
            for m in &members {
                if m.identity().stable_id_source == StableIdentitySource::PathFallback {
                    violations.push(ContractViolation {
                        kind: ContractViolationKind::IdentityFallbackForbidden,
                        subject: format!("{}::{}", subject, m.scene_path()),
                        message: format!(
                            "group '{}' member '{}' uses path_fallback identity",
                            req.group,
                            m.name()
                        ),
                    });
                }
            }
        }
    }

    // 11. Semantic label cardinality requirements.
    for req in &contract.required_semantic_labels {
        let subject = format!("semantic_label('{}')", req.label);
        if req.label.trim().is_empty() {
            violations.push(ContractViolation {
                kind: ContractViolationKind::InvalidContractRequirement,
                subject,
                message: "semantic_label must not be empty".to_string(),
            });
            continue;
        }
        if let Some(max_m) = req.max_members {
            if req.min_members > max_m {
                violations.push(ContractViolation {
                    kind: ContractViolationKind::InvalidContractRequirement,
                    subject,
                    message: format!(
                        "invalid semantic_label cardinality bounds: min_members={} > max_members={}",
                        req.min_members, max_m
                    ),
                });
                continue;
            }
        }
        let members = match req.expected_kind {
            Some(kind) => bundle.entities_by_semantic_label_with_kind(&req.label, kind),
            None => bundle.entities_by_semantic_label(&req.label),
        };
        if members.len() < req.min_members
            || req.max_members.map_or(false, |max_m| members.len() > max_m)
        {
            violations.push(ContractViolation {
                kind: ContractViolationKind::SemanticLabelCardinalityMismatch,
                subject: subject.clone(),
                message: format!(
                    "semantic_label '{}' (kind={:?}) has {} entity(s), expected min={}, max={:?}",
                    req.label,
                    req.expected_kind,
                    members.len(),
                    req.min_members,
                    req.max_members
                ),
            });
        }
        if req.require_non_fallback_identities || contract.forbid_path_fallback_identities {
            for m in &members {
                if m.identity().stable_id_source == StableIdentitySource::PathFallback {
                    violations.push(ContractViolation {
                        kind: ContractViolationKind::IdentityFallbackForbidden,
                        subject: format!("{}::{}", subject, m.scene_path()),
                        message: format!(
                            "semantic_label '{}' member '{}' uses path_fallback identity",
                            req.label,
                            m.name()
                        ),
                    });
                }
            }
        }
    }

    ContractReport {
        resolved_roles,
        violations,
    }
}

enum ResolveOutcome<T> {
    Found(T),
    Missing,
    Ambiguous(usize),
}

enum TypedResolveOutcome<T> {
    Found(T),
    Missing,
    WrongKind(EntityKind),
    Ambiguous(usize),
    Invalid(String),
}

fn check_identity_constraints(
    subject: &str,
    id: &crate::scene_manifest::EntityIdentity,
    required_groups: &[String],
    expected_semantic_label: &Option<String>,
    forbid_fallback: bool,
    violations: &mut Vec<ContractViolation>,
) {
    if forbid_fallback && id.stable_id_source == StableIdentitySource::PathFallback {
        violations.push(ContractViolation {
            kind: ContractViolationKind::IdentityFallbackForbidden,
            subject: subject.to_string(),
            message: format!(
                "entity '{}' ('{}') uses path_fallback identity; authored or instance_scoped stable_id required",
                id.name, id.scene_path
            ),
        });
    }
    for grp in required_groups {
        if !id.persistent_groups.iter().any(|g| g == grp) {
            violations.push(ContractViolation {
                kind: ContractViolationKind::MissingGroupMembership,
                subject: subject.to_string(),
                message: format!(
                    "entity '{}' is missing required persistent_group '{}'",
                    id.name, grp
                ),
            });
        }
    }
    if let Some(ref expected_label) = expected_semantic_label {
        if &id.semantic_label != expected_label {
            violations.push(ContractViolation {
                kind: ContractViolationKind::SemanticLabelMismatch,
                subject: subject.to_string(),
                message: format!(
                    "entity '{}' has semantic_label='{}', expected '{}'",
                    id.name, id.semantic_label, expected_label
                ),
            });
        }
    }
}

fn check_pad_scalar_bound(
    subject: &str,
    field: &str,
    actual: f64,
    bounds: Option<ScalarBounds>,
    violations: &mut Vec<ContractViolation>,
) {
    let Some(b) = bounds else {
        return;
    };
    if let Err(err) = b.validate() {
        violations.push(ContractViolation {
            kind: ContractViolationKind::InvalidContractRequirement,
            subject: format!("{}.{}", subject, field),
            message: format!("invalid scalar bounds: {}", err),
        });
    } else if !b.contains(actual) {
        violations.push(ContractViolation {
            kind: ContractViolationKind::AttachmentPadConstraintMismatch,
            subject: format!("{}.{}", subject, field),
            message: format!(
                "{}={} outside contract bounds [{:?}, {:?}]",
                field, actual, b.min, b.max
            ),
        });
    }
}

fn resolve_entity_for_contract<'a>(
    bundle: &'a SceneBundle,
    selector: &EntitySelector,
    expected_kind: Option<EntityKind>,
) -> ResolveOutcome<EntityRef<'a>> {
    match selector {
        EntitySelector::StableKey(key) => {
            if let Some(kind) = expected_kind {
                if let Some(e) = resolve_typed_by_stable_key(bundle, key, kind) {
                    return ResolveOutcome::Found(e);
                }
            }
            match bundle.resolve_stable_key(key) {
                Some(e) => ResolveOutcome::Found(e),
                None => ResolveOutcome::Missing,
            }
        }
        EntitySelector::StableId(id) => {
            if let Some(kind) = expected_kind {
                if let Some(e) = resolve_typed_by_stable_id(bundle, *id, kind) {
                    return ResolveOutcome::Found(e);
                }
            }
            match bundle.resolve_stable_id(*id) {
                Some(e) => ResolveOutcome::Found(e),
                None => ResolveOutcome::Missing,
            }
        }
        EntitySelector::RobotScopedName { robot, name } => {
            if let Some(kind) = expected_kind {
                return match kind {
                    EntityKind::Link => bundle
                        .link(robot, name)
                        .map(|(r, l)| EntityRef::Link { robot: r, link: l })
                        .map_or(ResolveOutcome::Missing, ResolveOutcome::Found),
                    EntityKind::Joint => bundle
                        .joint(robot, name)
                        .map(|(r, j)| EntityRef::Joint { robot: r, joint: j })
                        .map_or(ResolveOutcome::Missing, ResolveOutcome::Found),
                    EntityKind::AttachmentPad => bundle
                        .find_robot(robot)
                        .and_then(|r| {
                            r.attachment_pads
                                .iter()
                                .find(|p| p.identity.name == *name)
                                .map(|p| EntityRef::AttachmentPad { robot: r, pad: p })
                        })
                        .map_or(ResolveOutcome::Missing, ResolveOutcome::Found),
                    EntityKind::Sensor => bundle
                        .find_robot(robot)
                        .and_then(|r| {
                            r.sensors
                                .iter()
                                .find(|s| s.identity.name == *name)
                                .map(|s| EntityRef::Sensor { robot: r, sensor: s })
                        })
                        .map_or(ResolveOutcome::Missing, ResolveOutcome::Found),
                    EntityKind::Camera => {
                        let matches: Vec<_> = bundle
                            .cameras_for_robot(robot)
                            .into_iter()
                            .filter(|c| c.identity.name == *name)
                            .collect();
                        match matches.len() {
                            0 => ResolveOutcome::Missing,
                            1 => ResolveOutcome::Found(EntityRef::Camera(matches[0])),
                            n => ResolveOutcome::Ambiguous(n),
                        }
                    }
                    EntityKind::LinkCollisionShape => {
                        let mut matches = Vec::new();
                        if let Some(r) = bundle.find_robot(robot) {
                            for l in &r.links {
                                for s in &l.collision_shapes {
                                    if s.identity.name == *name {
                                        matches.push(EntityRef::LinkCollisionShape {
                                            robot: r,
                                            link: l,
                                            shape: s,
                                        });
                                    }
                                }
                            }
                        }
                        match matches.len() {
                            0 => ResolveOutcome::Missing,
                            1 => ResolveOutcome::Found(matches[0]),
                            n => ResolveOutcome::Ambiguous(n),
                        }
                    }
                    _ => ResolveOutcome::Missing,
                };
            }
            // No expected_kind: search scoped entities within `robot`.
            let mut matches = Vec::new();
            if let Some(r) = bundle.find_robot(robot) {
                for l in &r.links {
                    if l.identity.name == *name {
                        matches.push(EntityRef::Link { robot: r, link: l });
                    }
                    for s in &l.collision_shapes {
                        if s.identity.name == *name {
                            matches.push(EntityRef::LinkCollisionShape {
                                robot: r,
                                link: l,
                                shape: s,
                            });
                        }
                    }
                }
                for j in &r.joints {
                    if j.identity.name == *name {
                        matches.push(EntityRef::Joint { robot: r, joint: j });
                    }
                }
                for p in &r.attachment_pads {
                    if p.identity.name == *name {
                        matches.push(EntityRef::AttachmentPad { robot: r, pad: p });
                    }
                }
                for s in &r.sensors {
                    if s.identity.name == *name {
                        matches.push(EntityRef::Sensor { robot: r, sensor: s });
                    }
                }
            }
            for c in bundle.cameras_for_robot(robot) {
                if c.identity.name == *name {
                    matches.push(EntityRef::Camera(c));
                }
            }
            match matches.len() {
                0 => ResolveOutcome::Missing,
                1 => ResolveOutcome::Found(matches[0]),
                n => ResolveOutcome::Ambiguous(n),
            }
        }
        EntitySelector::Name(name) => {
            if let Some(kind) = expected_kind {
                let matches = find_all_by_name_and_kind(bundle, name, kind);
                return match matches.len() {
                    0 => ResolveOutcome::Missing,
                    1 => ResolveOutcome::Found(matches[0]),
                    n => ResolveOutcome::Ambiguous(n),
                };
            }
            let matches: Vec<_> = bundle
                .all_entities()
                .into_iter()
                .filter(|e| e.name() == name)
                .collect();
            match matches.len() {
                0 => ResolveOutcome::Missing,
                1 => ResolveOutcome::Found(matches[0]),
                n => ResolveOutcome::Ambiguous(n),
            }
        }
    }
}

fn resolve_typed_by_stable_key<'a>(
    bundle: &'a SceneBundle,
    key: &str,
    kind: EntityKind,
) -> Option<EntityRef<'a>> {
    match kind {
        EntityKind::Robot => bundle.robot_by_stable_key(key).map(EntityRef::Robot),
        EntityKind::Link => bundle
            .link_by_stable_key(key)
            .map(|(robot, link)| EntityRef::Link { robot, link }),
        EntityKind::Joint => bundle
            .joint_by_stable_key(key)
            .map(|(robot, joint)| EntityRef::Joint { robot, joint }),
        EntityKind::AttachmentPad => bundle
            .attachment_pad_by_stable_key(key)
            .map(|(robot, pad)| EntityRef::AttachmentPad { robot, pad }),
        EntityKind::Sensor => bundle
            .sensor_by_stable_key(key)
            .map(|(robot, sensor)| EntityRef::Sensor { robot, sensor }),
        EntityKind::Camera => bundle.camera_by_stable_key(key).map(EntityRef::Camera),
        EntityKind::Terrain => bundle.terrain_by_stable_key(key).map(EntityRef::Terrain),
        EntityKind::LooseCollisionShape => bundle
            .find_loose_collision_shape_by_stable_key(key)
            .map(EntityRef::LooseCollisionShape),
        EntityKind::LinkCollisionShape => {
            for r in bundle.robots() {
                for l in &r.links {
                    for s in &l.collision_shapes {
                        if s.identity.stable_key == key {
                            return Some(EntityRef::LinkCollisionShape {
                                robot: r,
                                link: l,
                                shape: s,
                            });
                        }
                    }
                }
            }
            None
        }
    }
}

fn resolve_typed_by_stable_id<'a>(
    bundle: &'a SceneBundle,
    id: u64,
    kind: EntityKind,
) -> Option<EntityRef<'a>> {
    match kind {
        EntityKind::Robot => bundle.robot_by_stable_id(id).map(EntityRef::Robot),
        EntityKind::Link => bundle
            .link_by_stable_id(id)
            .map(|(robot, link)| EntityRef::Link { robot, link }),
        EntityKind::Joint => bundle
            .joint_by_stable_id(id)
            .map(|(robot, joint)| EntityRef::Joint { robot, joint }),
        EntityKind::AttachmentPad => bundle
            .attachment_pad_by_stable_id(id)
            .map(|(robot, pad)| EntityRef::AttachmentPad { robot, pad }),
        EntityKind::Sensor => bundle
            .sensor_by_stable_id(id)
            .map(|(robot, sensor)| EntityRef::Sensor { robot, sensor }),
        EntityKind::Camera => bundle.camera_by_stable_id(id).map(EntityRef::Camera),
        EntityKind::Terrain => bundle.terrain_by_stable_id(id).map(EntityRef::Terrain),
        EntityKind::LooseCollisionShape => bundle
            .find_loose_collision_shape_by_stable_id(id)
            .map(EntityRef::LooseCollisionShape),
        EntityKind::LinkCollisionShape => {
            for r in bundle.robots() {
                for l in &r.links {
                    for s in &l.collision_shapes {
                        if s.identity.stable_id == id {
                            return Some(EntityRef::LinkCollisionShape {
                                robot: r,
                                link: l,
                                shape: s,
                            });
                        }
                    }
                }
            }
            None
        }
    }
}

fn find_all_by_name_and_kind<'a>(
    bundle: &'a SceneBundle,
    name: &str,
    kind: EntityKind,
) -> Vec<EntityRef<'a>> {
    let mut out = Vec::new();
    match kind {
        EntityKind::Robot => {
            for r in bundle.robots() {
                if r.identity.name == name {
                    out.push(EntityRef::Robot(r));
                }
            }
        }
        EntityKind::Link => {
            for r in bundle.robots() {
                for l in &r.links {
                    if l.identity.name == name {
                        out.push(EntityRef::Link { robot: r, link: l });
                    }
                }
            }
        }
        EntityKind::Joint => {
            for r in bundle.robots() {
                for j in &r.joints {
                    if j.identity.name == name {
                        out.push(EntityRef::Joint { robot: r, joint: j });
                    }
                }
            }
        }
        EntityKind::LinkCollisionShape => {
            for r in bundle.robots() {
                for l in &r.links {
                    for s in &l.collision_shapes {
                        if s.identity.name == name {
                            out.push(EntityRef::LinkCollisionShape {
                                robot: r,
                                link: l,
                                shape: s,
                            });
                        }
                    }
                }
            }
        }
        EntityKind::AttachmentPad => {
            for r in bundle.robots() {
                for p in &r.attachment_pads {
                    if p.identity.name == name {
                        out.push(EntityRef::AttachmentPad { robot: r, pad: p });
                    }
                }
            }
        }
        EntityKind::Sensor => {
            for r in bundle.robots() {
                for s in &r.sensors {
                    if s.identity.name == name {
                        out.push(EntityRef::Sensor {
                            robot: r,
                            sensor: s,
                        });
                    }
                }
            }
        }
        EntityKind::Camera => {
            for c in bundle.cameras() {
                if c.identity.name == name {
                    out.push(EntityRef::Camera(c));
                }
            }
        }
        EntityKind::Terrain => {
            for t in bundle.terrains() {
                if t.identity.name == name {
                    out.push(EntityRef::Terrain(t));
                }
            }
        }
        EntityKind::LooseCollisionShape => {
            for s in bundle.loose_collision_shapes() {
                if s.identity.name == name {
                    out.push(EntityRef::LooseCollisionShape(s));
                }
            }
        }
    }
    out
}

fn resolve_robot_for_contract<'a>(
    bundle: &'a SceneBundle,
    selector: &EntitySelector,
) -> TypedResolveOutcome<&'a RobotDescriptor> {
    match selector {
        EntitySelector::StableKey(k) => match bundle.robot_by_stable_key(k) {
            Some(r) => TypedResolveOutcome::Found(r),
            None => match bundle.resolve_stable_key(k) {
                Some(other) => TypedResolveOutcome::WrongKind(other.kind()),
                None => TypedResolveOutcome::Missing,
            },
        },
        EntitySelector::StableId(id) => match bundle.robot_by_stable_id(*id) {
            Some(r) => TypedResolveOutcome::Found(r),
            None => match bundle.resolve_stable_id(*id) {
                Some(other) => TypedResolveOutcome::WrongKind(other.kind()),
                None => TypedResolveOutcome::Missing,
            },
        },
        EntitySelector::Name(n) => {
            let matches: Vec<_> = bundle
                .robots()
                .iter()
                .filter(|r| r.identity.name == *n)
                .collect();
            match matches.len() {
                0 => TypedResolveOutcome::Missing,
                1 => TypedResolveOutcome::Found(matches[0]),
                c => TypedResolveOutcome::Ambiguous(c),
            }
        }
        EntitySelector::RobotScopedName { .. } => TypedResolveOutcome::Invalid(
            "RobotRequirement does not accept RobotScopedName; use Name, StableKey, or StableId"
                .to_string(),
        ),
    }
}

fn resolve_joint_for_contract<'a>(
    bundle: &'a SceneBundle,
    selector: &EntitySelector,
) -> TypedResolveOutcome<(&'a RobotDescriptor, &'a JointDescriptor)> {
    match selector {
        EntitySelector::StableKey(k) => match bundle.joint_by_stable_key(k) {
            Some(pair) => TypedResolveOutcome::Found(pair),
            None => match bundle.resolve_stable_key(k) {
                Some(other) => TypedResolveOutcome::WrongKind(other.kind()),
                None => TypedResolveOutcome::Missing,
            },
        },
        EntitySelector::StableId(id) => match bundle.joint_by_stable_id(*id) {
            Some(pair) => TypedResolveOutcome::Found(pair),
            None => match bundle.resolve_stable_id(*id) {
                Some(other) => TypedResolveOutcome::WrongKind(other.kind()),
                None => TypedResolveOutcome::Missing,
            },
        },
        EntitySelector::RobotScopedName { robot, name } => bundle
            .joint(robot, name)
            .map_or(TypedResolveOutcome::Missing, TypedResolveOutcome::Found),
        EntitySelector::Name(name) => {
            let mut matches = Vec::new();
            for r in bundle.robots() {
                for j in &r.joints {
                    if j.identity.name == *name {
                        matches.push((r, j));
                    }
                }
            }
            match matches.len() {
                0 => TypedResolveOutcome::Missing,
                1 => TypedResolveOutcome::Found(matches[0]),
                n => TypedResolveOutcome::Ambiguous(n),
            }
        }
    }
}

fn resolve_pad_for_contract<'a>(
    bundle: &'a SceneBundle,
    selector: &EntitySelector,
) -> TypedResolveOutcome<(&'a RobotDescriptor, &'a AttachmentPadDescriptor)> {
    match selector {
        EntitySelector::StableKey(k) => match bundle.attachment_pad_by_stable_key(k) {
            Some(pair) => TypedResolveOutcome::Found(pair),
            None => match bundle.resolve_stable_key(k) {
                Some(other) => TypedResolveOutcome::WrongKind(other.kind()),
                None => TypedResolveOutcome::Missing,
            },
        },
        EntitySelector::StableId(id) => match bundle.attachment_pad_by_stable_id(*id) {
            Some(pair) => TypedResolveOutcome::Found(pair),
            None => match bundle.resolve_stable_id(*id) {
                Some(other) => TypedResolveOutcome::WrongKind(other.kind()),
                None => TypedResolveOutcome::Missing,
            },
        },
        EntitySelector::RobotScopedName { robot, name } => bundle
            .find_robot(robot)
            .and_then(|r| {
                r.attachment_pads
                    .iter()
                    .find(|p| p.identity.name == *name)
                    .map(|p| (r, p))
            })
            .map_or(TypedResolveOutcome::Missing, TypedResolveOutcome::Found),
        EntitySelector::Name(name) => {
            let mut matches = Vec::new();
            for r in bundle.robots() {
                for p in &r.attachment_pads {
                    if p.identity.name == *name {
                        matches.push((r, p));
                    }
                }
            }
            match matches.len() {
                0 => TypedResolveOutcome::Missing,
                1 => TypedResolveOutcome::Found(matches[0]),
                n => TypedResolveOutcome::Ambiguous(n),
            }
        }
    }
}

fn resolve_camera_for_contract<'a>(
    bundle: &'a SceneBundle,
    selector: &EntitySelector,
) -> TypedResolveOutcome<&'a CameraDescriptor> {
    match selector {
        EntitySelector::StableKey(k) => match bundle.camera_by_stable_key(k) {
            Some(c) => TypedResolveOutcome::Found(c),
            None => match bundle.resolve_stable_key(k) {
                Some(other) => TypedResolveOutcome::WrongKind(other.kind()),
                None => TypedResolveOutcome::Missing,
            },
        },
        EntitySelector::StableId(id) => match bundle.camera_by_stable_id(*id) {
            Some(c) => TypedResolveOutcome::Found(c),
            None => match bundle.resolve_stable_id(*id) {
                Some(other) => TypedResolveOutcome::WrongKind(other.kind()),
                None => TypedResolveOutcome::Missing,
            },
        },
        EntitySelector::Name(name) => {
            let matches: Vec<_> = bundle
                .cameras()
                .iter()
                .filter(|c| {
                    c.identity.name == *name
                        || c.identity.scene_path == *name
                        || c.identity.stable_key == *name
                })
                .collect();
            match matches.len() {
                0 => TypedResolveOutcome::Missing,
                1 => TypedResolveOutcome::Found(matches[0]),
                n => TypedResolveOutcome::Ambiguous(n),
            }
        }
        EntitySelector::RobotScopedName { robot, name } => {
            let matches: Vec<_> = bundle
                .cameras_for_robot(robot)
                .into_iter()
                .filter(|c| c.identity.name == *name)
                .collect();
            match matches.len() {
                0 => TypedResolveOutcome::Missing,
                1 => TypedResolveOutcome::Found(matches[0]),
                n => TypedResolveOutcome::Ambiguous(n),
            }
        }
    }
}
