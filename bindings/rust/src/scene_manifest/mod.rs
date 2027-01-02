//! Pure-Rust read-only Gobot SceneDescriptor v1 bundle loader, verifier, and query API.
//!
//! # Guarantees
//! - Uses Rust `std` only (zero external crates.io dependencies) and leaves the native
//!   standalone `control` SDK profile (`MUJOCO=0`, `f64`, zero hot-loop allocations) untouched.
//! - Designed for initialization/loading paths only (never call on real-time control hot loops).
//! - Fail-closed verification:
//!   - Rejects unsupported `schema_version != 1`.
//!   - Rejects `f32` preview bundles when `VerifyOptions::require_double_precision == true` (default).
//!   - Rejects duplicate JSON keys, trailing tokens, path traversal (`..` / absolute paths),
//!     SHA-256 tamper in `manifest.sha256` / `manifest.json` / `scene_descriptor.v1.json` /
//!     `compiled_model.xml` / staged `assets/*`, non-unit quaternions, non-SO(3) camera
//!     extrinsics, invalid pad limits, and duplicate `stable_id` / `stable_key`.

mod contracts;
mod json;
mod sha256;
mod types;

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::{Component, Path, PathBuf};

pub use crate::scene_manifest::contracts::*;
use crate::scene_manifest::json::{parse_json_strict, JsonValue};
pub use crate::scene_manifest::sha256::{sha256_file_hex, sha256_hex};
pub use crate::scene_manifest::types::*;

const QUAT_NORM_TOL: f64 = 1e-4;
const SO3_TOL: f64 = 1e-3;

/// Verified immutable handle to a Gobot read-only scene bundle on disk.
#[derive(Debug, Clone)]
pub struct SceneBundle {
    bundle_dir: PathBuf,
    manifest: BundleManifest,
    descriptor: SceneDescriptor,
    manifest_file_sha: BTreeMap<String, (String, u64)>,
}

impl SceneBundle {
    /// Loads and verifies a Gobot SceneDescriptor v1 bundle from `bundle_dir`.
    pub fn load_verified(
        bundle_dir: impl AsRef<Path>,
        options: VerifyOptions,
    ) -> Result<Self, SceneManifestError> {
        let dir = bundle_dir.as_ref().to_path_buf();
        let manifest_path = dir.join("manifest.json");
        if !manifest_path.is_file() {
            return Err(SceneManifestError::MissingFile(
                "manifest.json not found in bundle directory".to_string(),
            ));
        }
        let manifest_bytes = fs::read(&manifest_path)
            .map_err(|e| SceneManifestError::Io(format!("read manifest.json: {}", e)))?;
        let manifest_str = std::str::from_utf8(&manifest_bytes)
            .map_err(|e| SceneManifestError::JsonParse(format!("manifest.json UTF-8: {}", e)))?;
        let manifest_json = parse_json_strict(manifest_str)
            .map_err(|e| SceneManifestError::JsonParse(format!("manifest.json: {}", e)))?;
        let manifest = parse_manifest(&manifest_json)?;

        if manifest.schema_version != SCHEMA_VERSION {
            return Err(SceneManifestError::UnsupportedSchemaVersion {
                found: manifest.schema_version as u64,
                expected: SCHEMA_VERSION,
            });
        }

        // Precision gate (D2): check manifest before trusting payload.
        if options.require_double_precision
            && (manifest.build_real_precision != "f64" || manifest.allow_f32_preview)
        {
            return Err(SceneManifestError::PrecisionMismatch(format!(
                "bundle was exported with build_real_precision='{}' (allow_f32_preview={}); \
                 f64 build is required",
                manifest.build_real_precision, manifest.allow_f32_preview
            )));
        }

        validate_safe_relpath(&manifest.descriptor_relpath)?;
        if !manifest.compiled_mujoco_xml_relpath.is_empty() {
            validate_safe_relpath(&manifest.compiled_mujoco_xml_relpath)?;
        }

        let mut manifest_file_sha = BTreeMap::new();
        for entry in &manifest.files {
            validate_safe_relpath(&entry.relpath)?;
            validate_sha256_hex(&entry.sha256, &entry.relpath)?;
            if manifest_file_sha
                .insert(entry.relpath.clone(), (entry.sha256.clone(), entry.bytes))
                .is_some()
            {
                return Err(SceneManifestError::ValidationError(format!(
                    "duplicate file entry '{}' in manifest.json",
                    entry.relpath
                )));
            }
        }
        if !manifest_file_sha.contains_key(&manifest.descriptor_relpath) {
            return Err(SceneManifestError::ValidationError(format!(
                "manifest.json files[] is missing descriptor '{}'",
                manifest.descriptor_relpath
            )));
        }

        if options.verify_sha256 {
            verify_bundle_sha256(&dir, &manifest, &manifest_bytes, &manifest_file_sha)?;
        }

        // Parse and validate scene_descriptor.v1.json strictly.
        let desc_path = dir.join(&manifest.descriptor_relpath);
        if !desc_path.is_file() {
            return Err(SceneManifestError::MissingFile(format!(
                "{} not found in bundle directory",
                manifest.descriptor_relpath
            )));
        }
        let desc_bytes = fs::read(&desc_path).map_err(|e| {
            SceneManifestError::Io(format!("read {}: {}", manifest.descriptor_relpath, e))
        })?;
        if options.verify_sha256 {
            let actual = sha256_hex(&desc_bytes);
            if actual != manifest.descriptor_sha256 {
                return Err(SceneManifestError::IntegrityMismatch(format!(
                    "{}: expected {}, got {}",
                    manifest.descriptor_relpath, manifest.descriptor_sha256, actual
                )));
            }
        }
        let desc_str = std::str::from_utf8(&desc_bytes).map_err(|e| {
            SceneManifestError::JsonParse(format!("{}: UTF-8: {}", manifest.descriptor_relpath, e))
        })?;
        let desc_json = parse_json_strict(desc_str).map_err(|e| {
            SceneManifestError::JsonParse(format!("{}: {}", manifest.descriptor_relpath, e))
        })?;
        let descriptor = parse_descriptor(&desc_json)?;

        if descriptor.schema_version != SCHEMA_VERSION {
            return Err(SceneManifestError::UnsupportedSchemaVersion {
                found: descriptor.schema_version as u64,
                expected: SCHEMA_VERSION,
            });
        }
        if descriptor.provenance.build_real_precision != manifest.build_real_precision
            || descriptor.provenance.allow_f32_preview != manifest.allow_f32_preview
        {
            return Err(SceneManifestError::ValidationError(
                "manifest.json and scene_descriptor.v1.json disagree on build_real_precision/allow_f32_preview"
                    .to_string(),
            ));
        }
        if descriptor.provenance.required_features != manifest.required_features {
            return Err(SceneManifestError::ValidationError(
                "manifest.json and scene_descriptor.v1.json disagree on required_features"
                    .to_string(),
            ));
        }
        if options.require_double_precision
            && (descriptor.provenance.build_real_precision != "f64"
                || descriptor.provenance.allow_f32_preview)
        {
            return Err(SceneManifestError::PrecisionMismatch(format!(
                "descriptor build_real_precision='{}' (allow_f32_preview={}); f64 required",
                descriptor.provenance.build_real_precision,
                descriptor.provenance.allow_f32_preview
            )));
        }

        // Cross-check compiled artifact & staged assets against manifest inventory.
        if let Some(ref art) = descriptor.compiled_physics_artifact {
            validate_safe_relpath(&art.xml_relpath)?;
            if art.xml_relpath != manifest.compiled_mujoco_xml_relpath
                || art.xml_sha256 != manifest.compiled_mujoco_xml_sha256
            {
                return Err(SceneManifestError::IntegrityMismatch(
                    "compiled_physics_artifact xml_relpath/xml_sha256 disagrees with manifest.json"
                        .to_string(),
                ));
            }
            if !manifest_file_sha.contains_key(&art.xml_relpath) {
                return Err(SceneManifestError::ValidationError(format!(
                    "compiled artifact '{}' missing from manifest.json files[]",
                    art.xml_relpath
                )));
            }
        } else if !manifest.compiled_mujoco_xml_relpath.is_empty() {
            return Err(SceneManifestError::ValidationError(
                "manifest.json declares compiled_mujoco_xml_relpath but descriptor has no compiled_physics_artifact"
                    .to_string(),
            ));
        }

        for asset in &descriptor.provenance.staged_assets {
            validate_safe_relpath(&asset.relpath)?;
            match manifest_file_sha.get(&asset.relpath) {
                Some((sha, bytes)) if sha == &asset.sha256 && *bytes == asset.bytes => {}
                Some(_) => {
                    return Err(SceneManifestError::IntegrityMismatch(format!(
                        "staged asset '{}' metadata disagrees with manifest.json",
                        asset.relpath
                    )));
                }
                None => {
                    return Err(SceneManifestError::ValidationError(format!(
                        "staged asset '{}' missing from manifest.json files[]",
                        asset.relpath
                    )));
                }
            }
        }

        validate_descriptor_semantics(&descriptor)?;

        Ok(Self {
            bundle_dir: dir,
            manifest,
            descriptor,
            manifest_file_sha,
        })
    }

    pub fn bundle_dir(&self) -> &Path {
        &self.bundle_dir
    }

    pub fn manifest(&self) -> &BundleManifest {
        &self.manifest
    }

    pub fn descriptor(&self) -> &SceneDescriptor {
        &self.descriptor
    }

    // --- Collection slices & ergonomic iterators ---

    pub fn robots(&self) -> &[RobotDescriptor] {
        &self.descriptor.robots
    }

    pub fn cameras(&self) -> &[CameraDescriptor] {
        &self.descriptor.cameras
    }

    pub fn terrains(&self) -> &[TerrainDescriptor] {
        &self.descriptor.terrains
    }

    pub fn loose_collision_shapes(&self) -> &[CollisionShape] {
        &self.descriptor.loose_collision_shapes
    }

    pub fn attachment_pads(&self) -> Vec<(&RobotDescriptor, &AttachmentPadDescriptor)> {
        let mut out = Vec::new();
        for r in &self.descriptor.robots {
            for p in &r.attachment_pads {
                out.push((r, p));
            }
        }
        out
    }

    pub fn attachment_pads_for_robot(&self, robot_name: &str) -> &[AttachmentPadDescriptor] {
        self.find_robot(robot_name)
            .map(|r| r.attachment_pads.as_slice())
            .unwrap_or(&[])
    }

    pub fn sensors(&self) -> Vec<(&RobotDescriptor, &SensorDescriptor)> {
        let mut out = Vec::new();
        for r in &self.descriptor.robots {
            for s in &r.sensors {
                out.push((r, s));
            }
        }
        out
    }

    pub fn sensors_for_robot(&self, robot_name: &str) -> &[SensorDescriptor] {
        self.find_robot(robot_name)
            .map(|r| r.sensors.as_slice())
            .unwrap_or(&[])
    }

    pub fn cameras_for_robot(&self, robot_name: &str) -> Vec<&CameraDescriptor> {
        self.descriptor
            .cameras
            .iter()
            .filter(|c| c.parent_robot_name == robot_name)
            .collect()
    }

    pub fn cameras_on_link(&self, robot_name: &str, link_name: &str) -> Vec<&CameraDescriptor> {
        self.descriptor
            .cameras
            .iter()
            .filter(|c| c.parent_robot_name == robot_name && c.parent_link_name == link_name)
            .collect()
    }

    // --- Robot lookups ---

    pub fn robot(&self, name: &str) -> Option<&RobotDescriptor> {
        self.find_robot(name)
    }

    pub fn robot_by_stable_id(&self, stable_id: u64) -> Option<&RobotDescriptor> {
        self.find_robot_by_stable_id(stable_id)
    }

    pub fn robot_by_stable_key(&self, stable_key: &str) -> Option<&RobotDescriptor> {
        self.find_robot_by_stable_key(stable_key)
    }

    pub fn find_robot(&self, name: &str) -> Option<&RobotDescriptor> {
        self.descriptor
            .robots
            .iter()
            .find(|r| r.identity.name == name)
    }

    pub fn find_robot_by_stable_id(&self, stable_id: u64) -> Option<&RobotDescriptor> {
        self.descriptor
            .robots
            .iter()
            .find(|r| r.identity.stable_id == stable_id)
    }

    pub fn find_robot_by_stable_key(&self, stable_key: &str) -> Option<&RobotDescriptor> {
        self.descriptor
            .robots
            .iter()
            .find(|r| r.identity.stable_key == stable_key)
    }

    // --- Link lookups ---

    pub fn link(&self, robot_name: &str, link_name: &str) -> Option<(&RobotDescriptor, &LinkDescriptor)> {
        let r = self.find_robot(robot_name)?;
        r.links
            .iter()
            .find(|l| l.identity.name == link_name)
            .map(|l| (r, l))
    }

    pub fn link_by_stable_id(&self, stable_id: u64) -> Option<(&RobotDescriptor, &LinkDescriptor)> {
        for r in &self.descriptor.robots {
            if let Some(l) = r.links.iter().find(|l| l.identity.stable_id == stable_id) {
                return Some((r, l));
            }
        }
        None
    }

    pub fn link_by_stable_key(
        &self,
        stable_key: &str,
    ) -> Option<(&RobotDescriptor, &LinkDescriptor)> {
        for r in &self.descriptor.robots {
            if let Some(l) = r.links.iter().find(|l| l.identity.stable_key == stable_key) {
                return Some((r, l));
            }
        }
        None
    }

    pub fn find_link(
        &self,
        robot_name: &str,
        link_name: &str,
    ) -> Option<(&RobotDescriptor, &LinkDescriptor)> {
        self.link(robot_name, link_name)
    }

    pub fn find_link_by_stable_id(
        &self,
        stable_id: u64,
    ) -> Option<(&RobotDescriptor, &LinkDescriptor)> {
        self.link_by_stable_id(stable_id)
    }

    pub fn find_link_by_stable_key(
        &self,
        stable_key: &str,
    ) -> Option<(&RobotDescriptor, &LinkDescriptor)> {
        self.link_by_stable_key(stable_key)
    }

    // --- Joint lookups ---

    pub fn joint(
        &self,
        robot_name: &str,
        joint_name: &str,
    ) -> Option<(&RobotDescriptor, &JointDescriptor)> {
        let r = self.find_robot(robot_name)?;
        r.joints
            .iter()
            .find(|j| j.identity.name == joint_name)
            .map(|j| (r, j))
    }

    pub fn joint_by_stable_id(&self, stable_id: u64) -> Option<(&RobotDescriptor, &JointDescriptor)> {
        for r in &self.descriptor.robots {
            if let Some(j) = r.joints.iter().find(|j| j.identity.stable_id == stable_id) {
                return Some((r, j));
            }
        }
        None
    }

    pub fn joint_by_stable_key(
        &self,
        stable_key: &str,
    ) -> Option<(&RobotDescriptor, &JointDescriptor)> {
        for r in &self.descriptor.robots {
            if let Some(j) = r.joints.iter().find(|j| j.identity.stable_key == stable_key) {
                return Some((r, j));
            }
        }
        None
    }

    pub fn find_joint(
        &self,
        robot_name: &str,
        joint_name: &str,
    ) -> Option<(&RobotDescriptor, &JointDescriptor)> {
        self.joint(robot_name, joint_name)
    }

    pub fn find_joint_by_stable_id(
        &self,
        stable_id: u64,
    ) -> Option<(&RobotDescriptor, &JointDescriptor)> {
        self.joint_by_stable_id(stable_id)
    }

    pub fn find_joint_by_stable_key(
        &self,
        stable_key: &str,
    ) -> Option<(&RobotDescriptor, &JointDescriptor)> {
        self.joint_by_stable_key(stable_key)
    }

    // --- Attachment pad lookups ---

    pub fn attachment_pad(
        &self,
        robot_name: &str,
        pad_name: &str,
    ) -> Option<&AttachmentPadDescriptor> {
        self.find_attachment_pad(robot_name, pad_name)
    }

    pub fn attachment_pad_by_stable_id(
        &self,
        stable_id: u64,
    ) -> Option<(&RobotDescriptor, &AttachmentPadDescriptor)> {
        self.find_attachment_pad_by_stable_id(stable_id)
    }

    pub fn attachment_pad_by_stable_key(
        &self,
        stable_key: &str,
    ) -> Option<(&RobotDescriptor, &AttachmentPadDescriptor)> {
        self.find_attachment_pad_by_stable_key(stable_key)
    }

    pub fn find_attachment_pad(
        &self,
        robot_name: &str,
        pad_name: &str,
    ) -> Option<&AttachmentPadDescriptor> {
        self.find_robot(robot_name)?
            .attachment_pads
            .iter()
            .find(|p| p.identity.name == pad_name)
    }

    pub fn find_attachment_pad_by_stable_id(
        &self,
        stable_id: u64,
    ) -> Option<(&RobotDescriptor, &AttachmentPadDescriptor)> {
        for r in &self.descriptor.robots {
            if let Some(p) = r
                .attachment_pads
                .iter()
                .find(|p| p.identity.stable_id == stable_id)
            {
                return Some((r, p));
            }
        }
        None
    }

    pub fn find_attachment_pad_by_stable_key(
        &self,
        stable_key: &str,
    ) -> Option<(&RobotDescriptor, &AttachmentPadDescriptor)> {
        for r in &self.descriptor.robots {
            if let Some(p) = r
                .attachment_pads
                .iter()
                .find(|p| p.identity.stable_key == stable_key)
            {
                return Some((r, p));
            }
        }
        None
    }

    // --- Sensor lookups ---

    pub fn sensor(&self, robot_name: &str, sensor_name: &str) -> Option<&SensorDescriptor> {
        self.find_robot(robot_name)?
            .sensors
            .iter()
            .find(|s| s.identity.name == sensor_name)
    }

    pub fn sensor_by_stable_id(
        &self,
        stable_id: u64,
    ) -> Option<(&RobotDescriptor, &SensorDescriptor)> {
        for r in &self.descriptor.robots {
            if let Some(s) = r.sensors.iter().find(|s| s.identity.stable_id == stable_id) {
                return Some((r, s));
            }
        }
        None
    }

    pub fn sensor_by_stable_key(
        &self,
        stable_key: &str,
    ) -> Option<(&RobotDescriptor, &SensorDescriptor)> {
        for r in &self.descriptor.robots {
            if let Some(s) = r
                .sensors
                .iter()
                .find(|s| s.identity.stable_key == stable_key)
            {
                return Some((r, s));
            }
        }
        None
    }

    // --- Camera lookups ---

    pub fn camera(&self, name_or_path: &str) -> Option<&CameraDescriptor> {
        self.find_camera(name_or_path)
    }

    pub fn camera_by_stable_id(&self, stable_id: u64) -> Option<&CameraDescriptor> {
        self.find_camera_by_stable_id(stable_id)
    }

    pub fn camera_by_stable_key(&self, stable_key: &str) -> Option<&CameraDescriptor> {
        self.find_camera_by_stable_key(stable_key)
    }

    pub fn find_camera(&self, name_or_path: &str) -> Option<&CameraDescriptor> {
        self.descriptor.cameras.iter().find(|c| {
            c.identity.name == name_or_path
                || c.identity.scene_path == name_or_path
                || c.identity.stable_key == name_or_path
        })
    }

    pub fn find_camera_by_stable_id(&self, stable_id: u64) -> Option<&CameraDescriptor> {
        self.descriptor
            .cameras
            .iter()
            .find(|c| c.identity.stable_id == stable_id)
    }

    pub fn find_camera_by_stable_key(&self, stable_key: &str) -> Option<&CameraDescriptor> {
        self.descriptor
            .cameras
            .iter()
            .find(|c| c.identity.stable_key == stable_key)
    }

    // --- Collision shape & terrain lookups ---

    pub fn collision_shape_by_stable_id(&self, stable_id: u64) -> Option<&CollisionShape> {
        for r in &self.descriptor.robots {
            for l in &r.links {
                if let Some(s) = l
                    .collision_shapes
                    .iter()
                    .find(|s| s.identity.stable_id == stable_id)
                {
                    return Some(s);
                }
            }
        }
        self.find_loose_collision_shape_by_stable_id(stable_id)
    }

    pub fn collision_shape_by_stable_key(&self, stable_key: &str) -> Option<&CollisionShape> {
        for r in &self.descriptor.robots {
            for l in &r.links {
                if let Some(s) = l
                    .collision_shapes
                    .iter()
                    .find(|s| s.identity.stable_key == stable_key)
                {
                    return Some(s);
                }
            }
        }
        self.find_loose_collision_shape_by_stable_key(stable_key)
    }

    pub fn find_loose_collision_shape_by_stable_id(
        &self,
        stable_id: u64,
    ) -> Option<&CollisionShape> {
        self.descriptor
            .loose_collision_shapes
            .iter()
            .find(|s| s.identity.stable_id == stable_id)
    }

    pub fn find_loose_collision_shape_by_stable_key(
        &self,
        stable_key: &str,
    ) -> Option<&CollisionShape> {
        self.descriptor
            .loose_collision_shapes
            .iter()
            .find(|s| s.identity.stable_key == stable_key)
    }

    pub fn terrain(&self, name: &str) -> Option<&TerrainDescriptor> {
        self.descriptor
            .terrains
            .iter()
            .find(|t| t.identity.name == name)
    }

    pub fn terrain_by_stable_id(&self, stable_id: u64) -> Option<&TerrainDescriptor> {
        self.descriptor
            .terrains
            .iter()
            .find(|t| t.identity.stable_id == stable_id)
    }

    pub fn terrain_by_stable_key(&self, stable_key: &str) -> Option<&TerrainDescriptor> {
        self.descriptor
            .terrains
            .iter()
            .find(|t| t.identity.stable_key == stable_key)
    }

    // --- Initial state & compiled artifact lookups ---

    pub fn initial_joint_state(
        &self,
        robot_name: &str,
        joint_name: &str,
    ) -> Option<&InitialJointState> {
        self.descriptor
            .initial_state
            .joints
            .iter()
            .find(|j| j.robot_name == robot_name && j.joint_name == joint_name)
    }

    pub fn initial_joint_state_by_stable_id(&self, stable_id: u64) -> Option<&InitialJointState> {
        self.descriptor
            .initial_state
            .joints
            .iter()
            .find(|j| j.stable_id == stable_id)
    }

    pub fn initial_floating_base_state(
        &self,
        robot_name: &str,
        link_name: &str,
    ) -> Option<&InitialFloatingBaseState> {
        self.descriptor
            .initial_state
            .floating_bases
            .iter()
            .find(|fb| fb.robot_name == robot_name && fb.link_name == link_name)
    }

    pub fn initial_floating_base_state_by_stable_id(
        &self,
        stable_id: u64,
    ) -> Option<&InitialFloatingBaseState> {
        self.descriptor
            .initial_state
            .floating_bases
            .iter()
            .find(|fb| fb.stable_id == stable_id)
    }

    pub fn initial_actuator_state(
        &self,
        robot_name: &str,
        joint_name: &str,
    ) -> Option<&InitialActuatorState> {
        self.descriptor
            .initial_state
            .actuators
            .iter()
            .find(|a| a.robot_name == robot_name && a.joint_name == joint_name)
    }

    /// Alias for [`Self::compiled_mujoco_xml_path`].
    pub fn mujoco_artifact_path(&self) -> Result<Option<PathBuf>, SceneManifestError> {
        self.compiled_mujoco_xml_path()
    }

    pub fn artifact_robot_topology(&self, robot_name: &str) -> Option<&ArtifactRobotTopology> {
        self.descriptor
            .compiled_physics_artifact
            .as_ref()?
            .robots
            .iter()
            .find(|r| r.name == robot_name)
    }

    pub fn artifact_controls_for_robot(&self, robot_name: &str) -> Vec<&ArtifactControlTopology> {
        let Some(ref art) = self.descriptor.compiled_physics_artifact else {
            return Vec::new();
        };
        art.controls
            .iter()
            .filter(|c| c.robot == robot_name)
            .collect()
    }

    // --- Universal identity, persistent-group, and semantic-label queries ---

    /// Returns every unique scene entity in deterministic descriptor order.
    ///
    /// For a standalone `RigidBody3D` (`robot.standalone_rigid_body == true`) whose single
    /// link shares the robot's `stable_id`, the entity is yielded once as [`EntityRef::Robot`]
    /// (preventing duplicate entries in group/label scans), while its child collision shapes
    /// are still yielded individually and [`Self::link_by_stable_id`] / [`Self::links_in_group`]
    /// still resolve its link descriptor directly.
    pub fn all_entities(&self) -> Vec<EntityRef<'_>> {
        let mut out = Vec::new();
        for r in &self.descriptor.robots {
            out.push(EntityRef::Robot(r));
            for l in &r.links {
                let mirrored_standalone_link =
                    r.standalone_rigid_body && l.identity.stable_id == r.identity.stable_id;
                if !mirrored_standalone_link {
                    out.push(EntityRef::Link { robot: r, link: l });
                }
                for s in &l.collision_shapes {
                    out.push(EntityRef::LinkCollisionShape {
                        robot: r,
                        link: l,
                        shape: s,
                    });
                }
            }
            for j in &r.joints {
                out.push(EntityRef::Joint { robot: r, joint: j });
            }
            for p in &r.attachment_pads {
                out.push(EntityRef::AttachmentPad { robot: r, pad: p });
            }
            for s in &r.sensors {
                out.push(EntityRef::Sensor {
                    robot: r,
                    sensor: s,
                });
            }
        }
        for c in &self.descriptor.cameras {
            out.push(EntityRef::Camera(c));
        }
        for t in &self.descriptor.terrains {
            out.push(EntityRef::Terrain(t));
        }
        for s in &self.descriptor.loose_collision_shapes {
            out.push(EntityRef::LooseCollisionShape(s));
        }
        out
    }

    pub fn resolve_stable_id(&self, stable_id: u64) -> Option<EntityRef<'_>> {
        self.all_entities()
            .into_iter()
            .find(|e| e.stable_id() == stable_id)
    }

    pub fn resolve_stable_key(&self, stable_key: &str) -> Option<EntityRef<'_>> {
        self.all_entities()
            .into_iter()
            .find(|e| e.stable_key() == stable_key)
    }

    pub fn members_of_group(&self, group: &str) -> Vec<EntityRef<'_>> {
        self.all_entities()
            .into_iter()
            .filter(|e| e.persistent_groups().iter().any(|g| g == group))
            .collect()
    }

    pub fn members_of_group_with_kind(&self, group: &str, kind: EntityKind) -> Vec<EntityRef<'_>> {
        match kind {
            EntityKind::Link => self
                .links_in_group(group)
                .into_iter()
                .map(|(robot, link)| EntityRef::Link { robot, link })
                .collect(),
            _ => self
                .all_entities()
                .into_iter()
                .filter(|e| e.kind() == kind && e.persistent_groups().iter().any(|g| g == group))
                .collect(),
        }
    }

    pub fn robots_in_group(&self, group: &str) -> Vec<&RobotDescriptor> {
        self.descriptor
            .robots
            .iter()
            .filter(|r| r.identity.persistent_groups.iter().any(|g| g == group))
            .collect()
    }

    pub fn links_in_group(&self, group: &str) -> Vec<(&RobotDescriptor, &LinkDescriptor)> {
        let mut out = Vec::new();
        for r in &self.descriptor.robots {
            for l in &r.links {
                if l.identity.persistent_groups.iter().any(|g| g == group) {
                    out.push((r, l));
                }
            }
        }
        out
    }

    pub fn joints_in_group(&self, group: &str) -> Vec<(&RobotDescriptor, &JointDescriptor)> {
        let mut out = Vec::new();
        for r in &self.descriptor.robots {
            for j in &r.joints {
                if j.identity.persistent_groups.iter().any(|g| g == group) {
                    out.push((r, j));
                }
            }
        }
        out
    }

    pub fn attachment_pads_in_group(
        &self,
        group: &str,
    ) -> Vec<(&RobotDescriptor, &AttachmentPadDescriptor)> {
        let mut out = Vec::new();
        for r in &self.descriptor.robots {
            for p in &r.attachment_pads {
                if p.identity.persistent_groups.iter().any(|g| g == group) {
                    out.push((r, p));
                }
            }
        }
        out
    }

    pub fn cameras_in_group(&self, group: &str) -> Vec<&CameraDescriptor> {
        self.descriptor
            .cameras
            .iter()
            .filter(|c| c.identity.persistent_groups.iter().any(|g| g == group))
            .collect()
    }

    pub fn loose_collision_shapes_in_group(&self, group: &str) -> Vec<&CollisionShape> {
        self.descriptor
            .loose_collision_shapes
            .iter()
            .filter(|s| s.identity.persistent_groups.iter().any(|g| g == group))
            .collect()
    }

    pub fn entities_by_semantic_label(&self, label: &str) -> Vec<EntityRef<'_>> {
        self.all_entities()
            .into_iter()
            .filter(|e| e.semantic_label() == label)
            .collect()
    }

    pub fn entities_by_semantic_label_with_kind(
        &self,
        label: &str,
        kind: EntityKind,
    ) -> Vec<EntityRef<'_>> {
        match kind {
            EntityKind::Link => {
                let mut out = Vec::new();
                for r in &self.descriptor.robots {
                    for l in &r.links {
                        if l.identity.semantic_label == label {
                            out.push(EntityRef::Link { robot: r, link: l });
                        }
                    }
                }
                out
            }
            _ => self
                .all_entities()
                .into_iter()
                .filter(|e| e.kind() == kind && e.semantic_label() == label)
                .collect(),
        }
    }

    /// Returns all distinct `persistent_groups` names referenced in the scene, sorted lexicographically.
    pub fn all_group_names(&self) -> Vec<&str> {
        let mut groups = BTreeSet::new();
        for e in self.all_entities() {
            for g in e.persistent_groups() {
                groups.insert(g.as_str());
            }
        }
        groups.into_iter().collect()
    }

    /// Returns all distinct non-empty `semantic_label` values referenced in the scene, sorted lexicographically.
    pub fn all_semantic_labels(&self) -> Vec<&str> {
        let mut labels = BTreeSet::new();
        for e in self.all_entities() {
            let lbl = e.semantic_label();
            if !lbl.is_empty() {
                labels.insert(lbl);
            }
        }
        labels.into_iter().collect()
    }

    // --- Declarative startup contract verification ---

    /// Evaluates a caller-defined [`SceneContract`] against this verified bundle without
    /// short-circuiting, returning every violation and resolved role binding.
    pub fn check_contract(&self, contract: &SceneContract) -> ContractReport {
        evaluate_contract(self, contract)
    }

    /// Verifies a caller-defined [`SceneContract`] against this bundle, returning
    /// `Ok(ContractReport)` when all requirements pass or `Err(ContractError)` containing
    /// all violations when one or more checks fail.
    pub fn verify_contract(&self, contract: &SceneContract) -> Result<ContractReport, ContractError> {
        let report = evaluate_contract(self, contract);
        if report.is_ok() {
            Ok(report)
        } else {
            Err(ContractError {
                violations: report.violations,
            })
        }
    }

    /// Re-verifies the compiled MuJoCo XML file's SHA-256 on disk and returns its path if present.
    pub fn compiled_mujoco_xml_path(&self) -> Result<Option<PathBuf>, SceneManifestError> {
        let Some(ref art) = self.descriptor.compiled_physics_artifact else {
            return Ok(None);
        };
        let path = self.bundle_dir.join(&art.xml_relpath);
        if !path.is_file() {
            return Err(SceneManifestError::MissingFile(format!(
                "compiled artifact '{}' missing on disk",
                art.xml_relpath
            )));
        }
        let (actual_sha, _) = sha256_file_hex(&path)
            .map_err(|e| SceneManifestError::Io(format!("hash {}: {}", art.xml_relpath, e)))?;
        if actual_sha != art.xml_sha256 {
            return Err(SceneManifestError::IntegrityMismatch(format!(
                "{}: expected {}, got {}",
                art.xml_relpath, art.xml_sha256, actual_sha
            )));
        }
        Ok(Some(path))
    }

    /// Verifies and loads a staged content-addressed triangle mesh asset from `assets/meshes/*.json`.
    pub fn load_staged_mesh(&self, relpath: &str) -> Result<StagedMeshAsset, SceneManifestError> {
        validate_safe_relpath(relpath)?;
        let (expected_sha, expected_bytes) = self.manifest_file_sha.get(relpath).ok_or_else(|| {
            SceneManifestError::ValidationError(format!(
                "mesh asset '{}' is not registered in manifest.json",
                relpath
            ))
        })?;
        let path = self.bundle_dir.join(relpath);
        let bytes = fs::read(&path)
            .map_err(|e| SceneManifestError::Io(format!("read {}: {}", relpath, e)))?;
        if bytes.len() as u64 != *expected_bytes {
            return Err(SceneManifestError::IntegrityMismatch(format!(
                "{}: expected {} bytes, got {}",
                relpath,
                expected_bytes,
                bytes.len()
            )));
        }
        let actual_sha = sha256_hex(&bytes);
        if &actual_sha != expected_sha {
            return Err(SceneManifestError::IntegrityMismatch(format!(
                "{}: expected {}, got {}",
                relpath, expected_sha, actual_sha
            )));
        }
        let text = std::str::from_utf8(&bytes)
            .map_err(|e| SceneManifestError::JsonParse(format!("{}: {}", relpath, e)))?;
        let val = parse_json_strict(text)
            .map_err(|e| SceneManifestError::JsonParse(format!("{}: {}", relpath, e)))?;
        let obj = req_obj(&val, relpath)?;
        let sv = req_u64(obj, "schema_version", relpath)?;
        if sv != 1 {
            return Err(SceneManifestError::UnsupportedSchemaVersion {
                found: sv,
                expected: 1,
            });
        }
        let verts_arr = req_arr(obj, "vertices_m", relpath)?;
        let mut vertices_m = Vec::with_capacity(verts_arr.len());
        for v in verts_arr {
            vertices_m.push(parse_f64_arr3(v, "vertices_m[]")?);
        }
        let idx_arr = req_arr(obj, "indices", relpath)?;
        let mut indices = Vec::with_capacity(idx_arr.len());
        for iv in idx_arr {
            let idx = iv.as_u64().ok_or_else(|| {
                SceneManifestError::ValidationError(format!("{}: non-u32 index", relpath))
            })?;
            let idx32 = u32::try_from(idx).map_err(|_| {
                SceneManifestError::ValidationError(format!("{}: index overflow", relpath))
            })?;
            if (idx32 as usize) >= vertices_m.len() {
                return Err(SceneManifestError::ValidationError(format!(
                    "{}: triangle index {} out of range ({})",
                    relpath,
                    idx32,
                    vertices_m.len()
                )));
            }
            indices.push(idx32);
        }
        if indices.len() % 3 != 0 {
            return Err(SceneManifestError::ValidationError(format!(
                "{}: index count {} is not a multiple of 3",
                relpath,
                indices.len()
            )));
        }
        Ok(StagedMeshAsset {
            schema_version: 1,
            vertices_m,
            indices,
        })
    }
}

fn validate_safe_relpath(relpath: &str) -> Result<(), SceneManifestError> {
    if relpath.is_empty() || relpath.contains('\0') || relpath.contains('\\') {
        return Err(SceneManifestError::InvalidPath(format!(
            "forbidden characters or empty relative path '{}'",
            relpath
        )));
    }
    let path = Path::new(relpath);
    if path.is_absolute() {
        return Err(SceneManifestError::InvalidPath(format!(
            "absolute path forbidden in bundle: '{}'",
            relpath
        )));
    }
    for comp in path.components() {
        match comp {
            Component::Normal(_) => {}
            _ => {
                return Err(SceneManifestError::InvalidPath(format!(
                    "path traversal or non-normal component forbidden: '{}'",
                    relpath
                )));
            }
        }
    }
    Ok(())
}

fn validate_sha256_hex(hex: &str, ctx: &str) -> Result<(), SceneManifestError> {
    if hex.len() != 64 || !hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return Err(SceneManifestError::ValidationError(format!(
            "{}: invalid 64-char lowercase SHA-256 hex digest '{}'",
            ctx, hex
        )));
    }
    Ok(())
}

fn verify_bundle_sha256(
    dir: &Path,
    manifest: &BundleManifest,
    manifest_bytes: &[u8],
    manifest_file_sha: &BTreeMap<String, (String, u64)>,
) -> Result<(), SceneManifestError> {
    let sha_file_path = dir.join("manifest.sha256");
    if !sha_file_path.is_file() {
        return Err(SceneManifestError::MissingFile(
            "manifest.sha256 not found in bundle directory".to_string(),
        ));
    }
    let sha_text = fs::read_to_string(&sha_file_path)
        .map_err(|e| SceneManifestError::Io(format!("read manifest.sha256: {}", e)))?;

    let mut sha_lines: BTreeMap<String, String> = BTreeMap::new();
    for (idx, line) in sha_text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let Some((digest, relpath)) = line.split_once("  ") else {
            return Err(SceneManifestError::ValidationError(format!(
                "manifest.sha256 line {} malformed (expected '<sha256>  <relpath>')",
                idx + 1
            )));
        };
        validate_sha256_hex(digest, "manifest.sha256")?;
        validate_safe_relpath(relpath)?;
        if sha_lines
            .insert(relpath.to_string(), digest.to_string())
            .is_some()
        {
            return Err(SceneManifestError::ValidationError(format!(
                "duplicate entry '{}' in manifest.sha256",
                relpath
            )));
        }
    }

    // Verify manifest.json itself matches manifest.sha256.
    let actual_manifest_sha = sha256_hex(manifest_bytes);
    match sha_lines.get("manifest.json") {
        Some(expected) if expected == &actual_manifest_sha => {}
        Some(expected) => {
            return Err(SceneManifestError::IntegrityMismatch(format!(
                "manifest.json: expected {}, got {}",
                expected, actual_manifest_sha
            )));
        }
        None => {
            return Err(SceneManifestError::IntegrityMismatch(
                "manifest.sha256 is missing manifest.json entry".to_string(),
            ));
        }
    }

    // Verify exact inventory agreement between manifest.json and manifest.sha256.
    if sha_lines.len() != manifest_file_sha.len() + 1 {
        return Err(SceneManifestError::IntegrityMismatch(format!(
            "file inventory mismatch between manifest.json ({} files) and manifest.sha256 ({} entries)",
            manifest_file_sha.len(),
            sha_lines.len()
        )));
    }

    for (relpath, (expected_sha, expected_bytes)) in manifest_file_sha {
        match sha_lines.get(relpath) {
            Some(line_sha) if line_sha == expected_sha => {}
            Some(line_sha) => {
                return Err(SceneManifestError::IntegrityMismatch(format!(
                    "{}: manifest.json digest {} disagrees with manifest.sha256 digest {}",
                    relpath, expected_sha, line_sha
                )));
            }
            None => {
                return Err(SceneManifestError::IntegrityMismatch(format!(
                    "{}: missing from manifest.sha256",
                    relpath
                )));
            }
        }
        let full_path = dir.join(relpath);
        if !full_path.is_file() {
            return Err(SceneManifestError::MissingFile(format!(
                "{} listed in manifest but missing on disk",
                relpath
            )));
        }
        let (actual_sha, actual_bytes) = sha256_file_hex(&full_path)
            .map_err(|e| SceneManifestError::Io(format!("hash {}: {}", relpath, e)))?;
        if actual_bytes != *expected_bytes {
            return Err(SceneManifestError::IntegrityMismatch(format!(
                "{}: expected {} bytes, got {}",
                relpath, expected_bytes, actual_bytes
            )));
        }
        if &actual_sha != expected_sha {
            return Err(SceneManifestError::IntegrityMismatch(format!(
                "{}: expected {}, got {}",
                relpath, expected_sha, actual_sha
            )));
        }
    }

    if let Some((desc_sha, _)) = manifest_file_sha.get(&manifest.descriptor_relpath) {
        if desc_sha != &manifest.descriptor_sha256 {
            return Err(SceneManifestError::IntegrityMismatch(
                "manifest.json descriptor_sha256 disagrees with manifest.json files[] entry"
                    .to_string(),
            ));
        }
    }
    if !manifest.compiled_mujoco_xml_relpath.is_empty() {
        match manifest_file_sha.get(&manifest.compiled_mujoco_xml_relpath) {
            Some((xml_sha, _)) if xml_sha == &manifest.compiled_mujoco_xml_sha256 => {}
            _ => {
                return Err(SceneManifestError::IntegrityMismatch(
                    "manifest.json compiled_mujoco_xml_sha256 disagrees with files[] entry"
                        .to_string(),
                ));
            }
        }
    }

    Ok(())
}

// --- JSON field extraction helpers ---

fn req_obj<'a>(
    v: &'a JsonValue,
    ctx: &str,
) -> Result<&'a BTreeMap<String, JsonValue>, SceneManifestError> {
    v.as_object()
        .ok_or_else(|| SceneManifestError::ValidationError(format!("{}: expected JSON object", ctx)))
}

fn req_field<'a>(
    obj: &'a BTreeMap<String, JsonValue>,
    key: &str,
    ctx: &str,
) -> Result<&'a JsonValue, SceneManifestError> {
    obj.get(key)
        .ok_or_else(|| SceneManifestError::ValidationError(format!("{}: missing field '{}'", ctx, key)))
}

fn req_str(
    obj: &BTreeMap<String, JsonValue>,
    key: &str,
    ctx: &str,
) -> Result<String, SceneManifestError> {
    req_field(obj, key, ctx)?
        .as_str()
        .map(|s| s.to_string())
        .ok_or_else(|| {
            SceneManifestError::ValidationError(format!("{}.{}: expected string", ctx, key))
        })
}

fn req_bool(
    obj: &BTreeMap<String, JsonValue>,
    key: &str,
    ctx: &str,
) -> Result<bool, SceneManifestError> {
    req_field(obj, key, ctx)?.as_bool().ok_or_else(|| {
        SceneManifestError::ValidationError(format!("{}.{}: expected bool", ctx, key))
    })
}

fn req_u64(
    obj: &BTreeMap<String, JsonValue>,
    key: &str,
    ctx: &str,
) -> Result<u64, SceneManifestError> {
    req_field(obj, key, ctx)?.as_u64().ok_or_else(|| {
        SceneManifestError::ValidationError(format!("{}.{}: expected u64", ctx, key))
    })
}

fn req_i64(
    obj: &BTreeMap<String, JsonValue>,
    key: &str,
    ctx: &str,
) -> Result<i64, SceneManifestError> {
    req_field(obj, key, ctx)?.as_i64().ok_or_else(|| {
        SceneManifestError::ValidationError(format!("{}.{}: expected i64", ctx, key))
    })
}

fn req_f64(
    obj: &BTreeMap<String, JsonValue>,
    key: &str,
    ctx: &str,
) -> Result<f64, SceneManifestError> {
    req_field(obj, key, ctx)?.as_f64().ok_or_else(|| {
        SceneManifestError::ValidationError(format!("{}.{}: expected finite f64", ctx, key))
    })
}

fn opt_f64_or(
    obj: &BTreeMap<String, JsonValue>,
    key: &str,
    default: f64,
    ctx: &str,
) -> Result<f64, SceneManifestError> {
    match obj.get(key) {
        None => Ok(default),
        Some(v) => v.as_f64().ok_or_else(|| {
            SceneManifestError::ValidationError(format!("{}.{}: expected finite f64", ctx, key))
        }),
    }
}

fn req_arr<'a>(
    obj: &'a BTreeMap<String, JsonValue>,
    key: &str,
    ctx: &str,
) -> Result<&'a [JsonValue], SceneManifestError> {
    req_field(obj, key, ctx)?.as_array().ok_or_else(|| {
        SceneManifestError::ValidationError(format!("{}.{}: expected array", ctx, key))
    })
}

fn req_str_vec(
    obj: &BTreeMap<String, JsonValue>,
    key: &str,
    ctx: &str,
) -> Result<Vec<String>, SceneManifestError> {
    let arr = req_arr(obj, key, ctx)?;
    let mut out = Vec::with_capacity(arr.len());
    for v in arr {
        out.push(
            v.as_str()
                .ok_or_else(|| {
                    SceneManifestError::ValidationError(format!(
                        "{}.{}: expected string element",
                        ctx, key
                    ))
                })?
                .to_string(),
        );
    }
    Ok(out)
}

fn parse_f64_arr<const N: usize>(v: &JsonValue, ctx: &str) -> Result<[f64; N], SceneManifestError> {
    let arr = v.as_array().ok_or_else(|| {
        SceneManifestError::ValidationError(format!("{}: expected array[{}]", ctx, N))
    })?;
    if arr.len() != N {
        return Err(SceneManifestError::ValidationError(format!(
            "{}: expected {} elements, got {}",
            ctx,
            N,
            arr.len()
        )));
    }
    let mut out = [0.0f64; N];
    for (i, item) in arr.iter().enumerate() {
        out[i] = item.as_f64().ok_or_else(|| {
            SceneManifestError::ValidationError(format!("{}[{}]: expected finite f64", ctx, i))
        })?;
    }
    Ok(out)
}

fn parse_f64_arr3(v: &JsonValue, ctx: &str) -> Result<[f64; 3], SceneManifestError> {
    parse_f64_arr::<3>(v, ctx)
}

fn parse_pose(v: &JsonValue, ctx: &str) -> Result<Pose, SceneManifestError> {
    let obj = req_obj(v, ctx)?;
    let position_m = parse_f64_arr::<3>(req_field(obj, "position_m", ctx)?, ctx)?;
    let quaternion_wxyz = parse_f64_arr::<4>(req_field(obj, "quaternion_wxyz", ctx)?, ctx)?;
    validate_unit_quaternion(&quaternion_wxyz, ctx)?;
    Ok(Pose {
        position_m,
        quaternion_wxyz,
    })
}

fn validate_unit_quaternion(q: &[f64; 4], ctx: &str) -> Result<(), SceneManifestError> {
    let norm = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if !norm.is_finite() || (norm - 1.0).abs() > QUAT_NORM_TOL {
        return Err(SceneManifestError::ValidationError(format!(
            "{}: non-unit quaternion (norm = {})",
            ctx, norm
        )));
    }
    Ok(())
}

fn validate_so3_matrix4_row_major(m: &[f64; 16], ctx: &str) -> Result<(), SceneManifestError> {
    // Check bottom row == [0, 0, 0, 1].
    if m[12].abs() > 1e-6 || m[13].abs() > 1e-6 || m[14].abs() > 1e-6 || (m[15] - 1.0).abs() > 1e-6 {
        return Err(SceneManifestError::ValidationError(format!(
            "{}: invalid homogeneous bottom row",
            ctx
        )));
    }
    let r = [
        [m[0], m[1], m[2]],
        [m[4], m[5], m[6]],
        [m[8], m[9], m[10]],
    ];
    for i in 0..3 {
        for j in 0..3 {
            let dot = r[0][i] * r[0][j] + r[1][i] * r[1][j] + r[2][i] * r[2][j];
            let target = if i == j { 1.0 } else { 0.0 };
            if !dot.is_finite() || (dot - target).abs() > SO3_TOL {
                return Err(SceneManifestError::ValidationError(format!(
                    "{}: rotation matrix not orthonormal (R^T R[{},{}] = {})",
                    ctx, i, j, dot
                )));
            }
        }
    }
    let det = r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
        - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
        + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]);
    if !det.is_finite() || (det - 1.0).abs() > SO3_TOL {
        return Err(SceneManifestError::ValidationError(format!(
            "{}: rotation determinant not +1 (det = {})",
            ctx, det
        )));
    }
    Ok(())
}

fn parse_identity(
    obj: &BTreeMap<String, JsonValue>,
    ctx: &str,
) -> Result<EntityIdentity, SceneManifestError> {
    let source_str = req_str(obj, "stable_id_source", ctx)?;
    let stable_id_source = match source_str.as_str() {
        "path_fallback" => StableIdentitySource::PathFallback,
        "authored" => StableIdentitySource::Authored,
        "instance_scoped" => StableIdentitySource::InstanceScoped,
        _ => {
            return Err(SceneManifestError::ValidationError(format!(
                "{}: unknown stable_id_source '{}'",
                ctx, source_str
            )))
        }
    };
    let stable_id = req_u64(obj, "stable_id", ctx)?;
    let stable_key = req_str(obj, "stable_key", ctx)?;
    if stable_id == 0 || stable_key.is_empty() {
        return Err(SceneManifestError::ValidationError(format!(
            "{}: empty or zero stable_id/stable_key",
            ctx
        )));
    }
    Ok(EntityIdentity {
        stable_id,
        stable_key,
        stable_id_source,
        name: req_str(obj, "name", ctx)?,
        scene_path: req_str(obj, "scene_path", ctx)?,
        semantic_label: req_str(obj, "semantic_label", ctx)?,
        persistent_groups: req_str_vec(obj, "persistent_groups", ctx)?,
    })
}

fn parse_material(v: &JsonValue, ctx: &str) -> Result<PhysicsMaterial, SceneManifestError> {
    let obj = req_obj(v, ctx)?;
    Ok(PhysicsMaterial {
        sliding_friction: req_f64(obj, "sliding_friction", ctx)?,
        torsional_friction: req_f64(obj, "torsional_friction", ctx)?,
        rolling_friction: req_f64(obj, "rolling_friction", ctx)?,
        restitution: req_f64(obj, "restitution", ctx)?,
        contact_compliance: req_f64(obj, "contact_compliance", ctx)?,
        contact_damping: req_f64(obj, "contact_damping", ctx)?,
        contact_friction_mode: req_str(obj, "contact_friction_mode", ctx)?,
        contact_priority: req_i64(obj, "contact_priority", ctx)?,
        contact_impedance: parse_f64_arr::<5>(req_field(obj, "contact_impedance", ctx)?, ctx)?,
    })
}

fn parse_collision_shape(v: &JsonValue, ctx: &str) -> Result<CollisionShape, SceneManifestError> {
    let obj = req_obj(v, ctx)?;
    Ok(CollisionShape {
        identity: parse_identity(obj, ctx)?,
        shape_type: req_str(obj, "type", ctx)?,
        convex: req_bool(obj, "convex", ctx)?,
        disabled: req_bool(obj, "disabled", ctx)?,
        local_pose: parse_pose(req_field(obj, "local_pose", ctx)?, ctx)?,
        world_pose: parse_pose(req_field(obj, "world_pose", ctx)?, ctx)?,
        box_size_m: parse_f64_arr::<3>(req_field(obj, "box_size_m", ctx)?, ctx)?,
        radius_m: req_f64(obj, "radius_m", ctx)?,
        height_m: req_f64(obj, "height_m", ctx)?,
        mesh_asset_relpath: req_str(obj, "mesh_asset_relpath", ctx)?,
        mesh_asset_sha256: req_str(obj, "mesh_asset_sha256", ctx)?,
        mesh_vertex_count: req_u64(obj, "mesh_vertex_count", ctx)?,
        mesh_index_count: req_u64(obj, "mesh_index_count", ctx)?,
        collision_layer: req_u64(obj, "collision_layer", ctx)? as u32,
        collision_mask: req_u64(obj, "collision_mask", ctx)? as u32,
        contact_offset_m: req_f64(obj, "contact_offset_m", ctx)?,
        rest_offset_m: req_f64(obj, "rest_offset_m", ctx)?,
        material: parse_material(req_field(obj, "material", ctx)?, ctx)?,
    })
}

fn is_supported_bundle_v1_feature(feature: &str) -> bool {
    matches!(
        feature,
        "sensor_noise_model_v1" | "sensor_contact_v1" | "sensor_raycast_v1" | "loose_sensors_v1"
    )
}

fn parse_required_features(
    obj: &BTreeMap<String, JsonValue>,
    ctx: &str,
) -> Result<Vec<String>, SceneManifestError> {
    let mut features = Vec::new();
    if let Some(val) = obj.get("required_features") {
        if !matches!(val, JsonValue::Null) {
            let arr = val.as_array().ok_or_else(|| {
                SceneManifestError::ValidationError(format!(
                    "{}.required_features: expected string array",
                    ctx
                ))
            })?;
            for entry in arr {
                let s = entry.as_str().ok_or_else(|| {
                    SceneManifestError::ValidationError(format!(
                        "{}.required_features[]: expected string",
                        ctx
                    ))
                })?;
                if s.is_empty() || !is_supported_bundle_v1_feature(s) {
                    return Err(SceneManifestError::ValidationError(format!(
                        "{}.required_features contains unsupported v1 feature '{}'",
                        ctx, s
                    )));
                }
                features.push(s.to_string());
            }
            features.sort();
            features.dedup();
        }
    }
    Ok(features)
}

fn parse_sensor(v: &JsonValue, ctx: &str) -> Result<SensorDescriptor, SceneManifestError> {
    let so = req_obj(v, ctx)?;
    let has_noise_model = req_bool(so, "has_noise_model", ctx)?;
    let mut channel_names = Vec::new();
    if let Some(cn_val) = so.get("channel_names") {
        if !matches!(cn_val, JsonValue::Null) {
            let arr = cn_val.as_array().ok_or_else(|| {
                SceneManifestError::ValidationError(format!("{}.channel_names: expected array", ctx))
            })?;
            for entry in arr {
                let name = entry.as_str().ok_or_else(|| {
                    SceneManifestError::ValidationError(format!("{}.channel_names[]: expected string", ctx))
                })?;
                channel_names.push(name.to_string());
            }
        }
    }
    let noise_model = match so.get("noise_model") {
        None | Some(JsonValue::Null) => None,
        Some(nm_val) => {
            if !has_noise_model {
                return Err(SceneManifestError::ValidationError(format!(
                    "{}: noise_model present while has_noise_model is false",
                    ctx
                )));
            }
            let nm_obj = req_obj(nm_val, "sensor.noise_model")?;
            let clip_min = match nm_obj.get("clip_min") {
                None | Some(JsonValue::Null) => None,
                Some(_) => Some(req_f64(nm_obj, "clip_min", "sensor.noise_model")?),
            };
            let clip_max = match nm_obj.get("clip_max") {
                None | Some(JsonValue::Null) => None,
                Some(_) => Some(req_f64(nm_obj, "clip_max", "sensor.noise_model")?),
            };
            Some(SensorNoiseModel {
                white_noise_stddev: req_f64(nm_obj, "white_noise_stddev", "sensor.noise_model")?,
                bias_mean: req_f64(nm_obj, "bias_mean", "sensor.noise_model")?,
                bias_stddev: req_f64(nm_obj, "bias_stddev", "sensor.noise_model")?,
                random_walk_stddev: req_f64(nm_obj, "random_walk_stddev", "sensor.noise_model")?,
                quantization_step: req_f64(nm_obj, "quantization_step", "sensor.noise_model")?,
                clip_min,
                clip_max,
                seed_offset: req_u64(nm_obj, "seed_offset", "sensor.noise_model")? as u32,
            })
        }
    };
    let contact = match so.get("contact") {
        None | Some(JsonValue::Null) => None,
        Some(c_val) => {
            let c_obj = req_obj(c_val, "sensor.contact")?;
            Some(ContactSensorParams {
                radius_m: req_f64(c_obj, "radius_m", "sensor.contact")?,
                min_threshold_n: req_f64(c_obj, "min_threshold_n", "sensor.contact")?,
                max_threshold_n: req_f64(c_obj, "max_threshold_n", "sensor.contact")?,
            })
        }
    };
    let raycast = match so.get("raycast") {
        None | Some(JsonValue::Null) => None,
        Some(rc_val) => {
            let rc_obj = req_obj(rc_val, "sensor.raycast")?;
            let mut sample_offsets_m = Vec::new();
            for ov in req_arr(rc_obj, "sample_offsets_m", "sensor.raycast")? {
                sample_offsets_m.push(parse_f64_arr::<3>(ov, "sensor.raycast.sample_offsets_m[]")?);
            }
            Some(RaycastSensorParams {
                sample_offsets_m,
                ray_direction: parse_f64_arr::<3>(
                    req_field(rc_obj, "ray_direction", "sensor.raycast")?,
                    "sensor.raycast.ray_direction",
                )?,
                ray_direction_world_space: req_bool(
                    rc_obj,
                    "ray_direction_world_space",
                    "sensor.raycast",
                )?,
                max_distance_m: req_f64(rc_obj, "max_distance_m", "sensor.raycast")?,
                reduction_mode: req_str(rc_obj, "reduction_mode", "sensor.raycast")?,
                pattern_mode: req_str(rc_obj, "pattern_mode", "sensor.raycast")?,
                grid_size_m: parse_f64_arr::<2>(
                    req_field(rc_obj, "grid_size_m", "sensor.raycast")?,
                    "sensor.raycast.grid_size_m",
                )?,
                grid_resolution_m: req_f64(rc_obj, "grid_resolution_m", "sensor.raycast")?,
                ray_alignment: req_str(rc_obj, "ray_alignment", "sensor.raycast")?,
            })
        }
    };
    Ok(SensorDescriptor {
        identity: parse_identity(so, ctx)?,
        sensor_type: req_str(so, "type", ctx)?,
        link_name: req_str(so, "link_name", ctx)?,
        local_pose: parse_pose(req_field(so, "local_pose", ctx)?, "sensor.local_pose")?,
        world_pose: parse_pose(req_field(so, "world_pose", ctx)?, "sensor.world_pose")?,
        enabled: req_bool(so, "enabled", ctx)?,
        sensor_period_s: req_f64(so, "sensor_period_s", ctx)?,
        noise_stddev: req_f64(so, "noise_stddev", ctx)?,
        has_noise_model,
        channel_names,
        noise_model,
        contact,
        raycast,
    })
}

fn parse_manifest(v: &JsonValue) -> Result<BundleManifest, SceneManifestError> {
    let ctx = "manifest.json";
    let obj = req_obj(v, ctx)?;
    let sv = req_u64(obj, "schema_version", ctx)?;
    if sv != SCHEMA_VERSION as u64 {
        return Err(SceneManifestError::UnsupportedSchemaVersion {
            found: sv,
            expected: SCHEMA_VERSION,
        });
    }
    let required_features = parse_required_features(obj, ctx)?;
    let files_arr = req_arr(obj, "files", ctx)?;
    let mut files = Vec::with_capacity(files_arr.len());
    for entry in files_arr {
        let eo = req_obj(entry, "manifest.files[]")?;
        files.push(ManifestFileEntry {
            relpath: req_str(eo, "relpath", "manifest.files[]")?,
            sha256: req_str(eo, "sha256", "manifest.files[]")?,
            bytes: req_u64(eo, "bytes", "manifest.files[]")?,
        });
    }
    Ok(BundleManifest {
        schema_version: sv as u32,
        gobot_version: req_str(obj, "gobot_version", ctx)?,
        gobot_commit: req_str(obj, "gobot_commit", ctx)?,
        build_real_precision: req_str(obj, "build_real_precision", ctx)?,
        allow_f32_preview: req_bool(obj, "allow_f32_preview", ctx)?,
        source_scene_path: req_str(obj, "source_scene_path", ctx)?,
        descriptor_relpath: req_str(obj, "descriptor_relpath", ctx)?,
        descriptor_sha256: req_str(obj, "descriptor_sha256", ctx)?,
        compiled_mujoco_xml_relpath: req_str(obj, "compiled_mujoco_xml_relpath", ctx)?,
        compiled_mujoco_xml_sha256: req_str(obj, "compiled_mujoco_xml_sha256", ctx)?,
        files,
        required_features,
    })
}

fn parse_descriptor(v: &JsonValue) -> Result<SceneDescriptor, SceneManifestError> {
    let ctx = "scene_descriptor";
    let obj = req_obj(v, ctx)?;
    let sv = req_u64(obj, "schema_version", ctx)?;
    if sv != SCHEMA_VERSION as u64 {
        return Err(SceneManifestError::UnsupportedSchemaVersion {
            found: sv,
            expected: SCHEMA_VERSION,
        });
    }

    // Provenance
    let prov_obj = req_obj(req_field(obj, "provenance", ctx)?, "provenance")?;
    let mut referenced_scenes = Vec::new();
    for rv in req_arr(prov_obj, "referenced_scenes", "provenance")? {
        let ro = req_obj(rv, "provenance.referenced_scenes[]")?;
        referenced_scenes.push(ReferencedSceneProvenance {
            path: req_str(ro, "path", "referenced_scenes[]")?,
            sha256: req_str(ro, "sha256", "referenced_scenes[]")?,
        });
    }
    let mut referenced_resources = Vec::new();
    if let Some(rr_val) = prov_obj.get("referenced_resources") {
        let rr_arr = rr_val.as_array().ok_or_else(|| {
            SceneManifestError::ValidationError(
                "provenance.referenced_resources: expected array".to_string(),
            )
        })?;
        for rv in rr_arr {
            let ro = req_obj(rv, "provenance.referenced_resources[]")?;
            let path = req_str(ro, "path", "referenced_resources[]")?;
            let sha256 = req_str(ro, "sha256", "referenced_resources[]")?;
            validate_sha256_hex(&sha256, "provenance.referenced_resources[].sha256")?;
            referenced_resources.push(ReferencedResourceProvenance {
                path,
                resource_type: req_str(ro, "type", "referenced_resources[]")?,
                sha256,
                bytes: req_u64(ro, "bytes", "referenced_resources[]")?,
            });
        }
    }
    let mut scene_instances = Vec::new();
    if let Some(si_val) = prov_obj.get("scene_instances") {
        let si_arr = si_val.as_array().ok_or_else(|| {
            SceneManifestError::ValidationError(
                "provenance.scene_instances: expected array".to_string(),
            )
        })?;
        for iv in si_arr {
            let io = req_obj(iv, "provenance.scene_instances[]")?;
            let src_str = req_str(io, "stable_id_source", "scene_instances[]")?;
            let stable_id_source = match src_str.as_str() {
                "path_fallback" => StableIdentitySource::PathFallback,
                "authored" => StableIdentitySource::Authored,
                "instance_scoped" => StableIdentitySource::InstanceScoped,
                _ => {
                    return Err(SceneManifestError::ValidationError(format!(
                        "provenance.scene_instances[]: unknown stable_id_source '{}'",
                        src_str
                    )))
                }
            };
            let stable_id = req_u64(io, "stable_id", "scene_instances[]")?;
            let stable_key = req_str(io, "stable_key", "scene_instances[]")?;
            if stable_id == 0 || stable_key.is_empty() {
                return Err(SceneManifestError::ValidationError(
                    "provenance.scene_instances[]: empty or zero stable_id/stable_key".to_string(),
                ));
            }
            scene_instances.push(SceneInstanceProvenance {
                name: req_str(io, "name", "scene_instances[]")?,
                scene_path: req_str(io, "scene_path", "scene_instances[]")?,
                parent_scene_path: req_str(io, "parent_scene_path", "scene_instances[]")?,
                source_scene_path: req_str(io, "source_scene_path", "scene_instances[]")?,
                stable_id,
                stable_key,
                stable_id_source,
            });
        }
    }
    let mut staged_assets = Vec::new();
    for av in req_arr(prov_obj, "staged_assets", "provenance")? {
        let ao = req_obj(av, "provenance.staged_assets[]")?;
        staged_assets.push(StagedAssetProvenance {
            relpath: req_str(ao, "relpath", "staged_assets[]")?,
            sha256: req_str(ao, "sha256", "staged_assets[]")?,
            bytes: req_u64(ao, "bytes", "staged_assets[]")?,
        });
    }
    let required_features = parse_required_features(prov_obj, "provenance")?;
    let provenance = SceneProvenance {
        schema_version: req_u64(prov_obj, "schema_version", "provenance")? as u32,
        gobot_version: req_str(prov_obj, "gobot_version", "provenance")?,
        gobot_commit: req_str(prov_obj, "gobot_commit", "provenance")?,
        build_real_precision: req_str(prov_obj, "build_real_precision", "provenance")?,
        allow_f32_preview: req_bool(prov_obj, "allow_f32_preview", "provenance")?,
        source_scene_path: req_str(prov_obj, "source_scene_path", "provenance")?,
        referenced_scenes,
        referenced_resources,
        scene_instances,
        staged_assets,
        required_features,
    };

    // Conventions
    let conv_obj = req_obj(req_field(obj, "conventions", ctx)?, "conventions")?;
    let conventions = SceneConventions {
        units: req_str(conv_obj, "units", "conventions")?,
        up_axis: req_str(conv_obj, "up_axis", "conventions")?,
        quaternion_order: req_str(conv_obj, "quaternion_order", "conventions")?,
        first_step_control_contract: req_str(conv_obj, "first_step_control_contract", "conventions")?,
    };

    // PhysicsSettings
    let ps_obj = req_obj(req_field(obj, "physics_settings", ctx)?, "physics_settings")?;
    let mj_obj = req_obj(req_field(ps_obj, "mujoco_solver", "physics_settings")?, "mujoco_solver")?;
    let pool_obj = req_obj(
        req_field(ps_obj, "dynamic_attachment_pool", "physics_settings")?,
        "dynamic_attachment_pool",
    )?;
    let physics_settings = PhysicsSettingsDescriptor {
        has_scene_authored_settings: req_bool(ps_obj, "has_scene_authored_settings", "physics_settings")?,
        source_scene_path: req_str(ps_obj, "source_scene_path", "physics_settings")?,
        gravity_mps2: parse_f64_arr::<3>(req_field(ps_obj, "gravity_mps2", "physics_settings")?, "gravity_mps2")?,
        fixed_time_step_s: req_f64(ps_obj, "fixed_time_step_s", "physics_settings")?,
        solver: req_str(mj_obj, "solver", "mujoco_solver")?,
        integrator: req_str(mj_obj, "integrator", "mujoco_solver")?,
        cone: req_str(mj_obj, "cone", "mujoco_solver")?,
        jacobian: req_str(mj_obj, "jacobian", "mujoco_solver")?,
        iterations: req_i64(mj_obj, "iterations", "mujoco_solver")?,
        line_search_iterations: req_i64(mj_obj, "line_search_iterations", "mujoco_solver")?,
        no_slip_iterations: req_i64(mj_obj, "no_slip_iterations", "mujoco_solver")?,
        convex_collision_iterations: req_i64(mj_obj, "convex_collision_iterations", "mujoco_solver")?,
        tolerance: req_f64(mj_obj, "tolerance", "mujoco_solver")?,
        line_search_tolerance: req_f64(mj_obj, "line_search_tolerance", "mujoco_solver")?,
        no_slip_tolerance: req_f64(mj_obj, "no_slip_tolerance", "mujoco_solver")?,
        convex_collision_tolerance: req_f64(mj_obj, "convex_collision_tolerance", "mujoco_solver")?,
        impedance_ratio: req_f64(mj_obj, "impedance_ratio", "mujoco_solver")?,
        enable_multiccd: req_bool(mj_obj, "enable_multiccd", "mujoco_solver")?,
        disable_nativeccd: req_bool(mj_obj, "disable_nativeccd", "mujoco_solver")?,
        disable_gravity: req_bool(mj_obj, "disable_gravity", "mujoco_solver")?,
        enable_sleep: req_bool(mj_obj, "enable_sleep", "mujoco_solver")?,
        enable_contact_override: req_bool(mj_obj, "enable_contact_override", "mujoco_solver")?,
        override_margin: req_f64(mj_obj, "override_margin", "mujoco_solver")?,
        override_solref: parse_f64_arr::<2>(req_field(mj_obj, "override_solref", "mujoco_solver")?, "override_solref")?,
        override_solimp: parse_f64_arr::<5>(req_field(mj_obj, "override_solimp", "mujoco_solver")?, "override_solimp")?,
        override_friction: parse_f64_arr::<5>(req_field(mj_obj, "override_friction", "mujoco_solver")?, "override_friction")?,
        memory_size_mb: req_i64(mj_obj, "memory_size_mb", "mujoco_solver")?,
        dynamic_attachment_pool_mode: req_str(pool_obj, "mode", "dynamic_attachment_pool")?,
        dynamic_attachment_weld_slot_capacity: req_u64(pool_obj, "weld_slot_capacity", "dynamic_attachment_pool")?,
        dynamic_attachment_connect_slot_capacity: req_u64(pool_obj, "connect_slot_capacity", "dynamic_attachment_pool")?,
        resolved_dynamic_weld_slots: req_u64(pool_obj, "resolved_weld_slots", "dynamic_attachment_pool")?,
        resolved_dynamic_connect_slots: req_u64(pool_obj, "resolved_connect_slots", "dynamic_attachment_pool")?,
    };

    // Robots
    let mut robots = Vec::new();
    for rv in req_arr(obj, "robots", ctx)? {
        robots.push(parse_robot(rv)?);
    }

    // Cameras
    let mut cameras = Vec::new();
    for cv in req_arr(obj, "cameras", ctx)? {
        cameras.push(parse_camera(cv)?);
    }

    // Terrains
    let mut terrains = Vec::new();
    for tv in req_arr(obj, "terrains", ctx)? {
        let to = req_obj(tv, "terrains[]")?;
        let mut boxes = Vec::new();
        for bv in req_arr(to, "boxes", "terrains[]")? {
            let bo = req_obj(bv, "terrains[].boxes[]")?;
            boxes.push(TerrainBox {
                world_pose: parse_pose(req_field(bo, "world_pose", "terrain_box")?, "terrain_box")?,
                size_m: parse_f64_arr::<3>(req_field(bo, "size_m", "terrain_box")?, "terrain_box")?,
            });
        }
        terrains.push(TerrainDescriptor {
            identity: parse_identity(to, "terrains[]")?,
            collision_layer: req_u64(to, "collision_layer", "terrains[]")? as u32,
            collision_mask: req_u64(to, "collision_mask", "terrains[]")? as u32,
            contact_offset_m: req_f64(to, "contact_offset_m", "terrains[]")?,
            rest_offset_m: req_f64(to, "rest_offset_m", "terrains[]")?,
            material: parse_material(req_field(to, "material", "terrains[]")?, "terrains[].material")?,
            boxes,
            heightfield_count: req_u64(to, "heightfield_count", "terrains[]")?,
            mesh_patch_count: req_u64(to, "mesh_patch_count", "terrains[]")?,
        });
    }

    // Loose static collision shapes
    let mut loose_collision_shapes = Vec::new();
    for sv in req_arr(obj, "loose_collision_shapes", ctx)? {
        loose_collision_shapes.push(parse_collision_shape(sv, "loose_collision_shapes[]")?);
    }

    // Initial state (D4)
    let is_obj = req_obj(req_field(obj, "initial_state", ctx)?, "initial_state")?;
    let mut floating_bases = Vec::new();
    for fbv in req_arr(is_obj, "floating_bases", "initial_state")? {
        let fbo = req_obj(fbv, "initial_state.floating_bases[]")?;
        let quat = parse_f64_arr::<4>(req_field(fbo, "quaternion_wxyz", "floating_base")?, "floating_base")?;
        validate_unit_quaternion(&quat, "initial_state.floating_base")?;
        floating_bases.push(InitialFloatingBaseState {
            robot_name: req_str(fbo, "robot_name", "floating_base")?,
            link_name: req_str(fbo, "link_name", "floating_base")?,
            joint_name: req_str(fbo, "joint_name", "floating_base")?,
            runtime_joint_name: req_str(fbo, "runtime_joint_name", "floating_base")?,
            standalone_rigid_body: req_bool(fbo, "standalone_rigid_body", "floating_base")?,
            stable_id: req_u64(fbo, "stable_id", "floating_base")?,
            position_m: parse_f64_arr::<3>(req_field(fbo, "position_m", "floating_base")?, "floating_base")?,
            quaternion_wxyz: quat,
            linear_velocity_world_mps: parse_f64_arr::<3>(
                req_field(fbo, "linear_velocity_world_mps", "floating_base")?,
                "floating_base",
            )?,
            angular_velocity_world_radps: parse_f64_arr::<3>(
                req_field(fbo, "angular_velocity_world_radps", "floating_base")?,
                "floating_base",
            )?,
        });
    }
    let mut init_joints = Vec::new();
    for jv in req_arr(is_obj, "joints", "initial_state")? {
        let jo = req_obj(jv, "initial_state.joints[]")?;
        init_joints.push(InitialJointState {
            robot_name: req_str(jo, "robot_name", "initial_state.joint")?,
            joint_name: req_str(jo, "joint_name", "initial_state.joint")?,
            runtime_joint_name: req_str(jo, "runtime_joint_name", "initial_state.joint")?,
            stable_id: req_u64(jo, "stable_id", "initial_state.joint")?,
            joint_type: req_str(jo, "joint_type", "initial_state.joint")?,
            reference_position: req_f64(jo, "reference_position", "initial_state.joint")?,
            initial_position: req_f64(jo, "initial_position", "initial_state.joint")?,
            initial_velocity: req_f64(jo, "initial_velocity", "initial_state.joint")?,
            drive_mode: req_str(jo, "drive_mode", "initial_state.joint")?,
            initial_target_position: req_f64(jo, "initial_target_position", "initial_state.joint")?,
            initial_target_velocity: req_f64(jo, "initial_target_velocity", "initial_state.joint")?,
            initial_target_effort: req_f64(jo, "initial_target_effort", "initial_state.joint")?,
        });
    }
    let mut init_actuators = Vec::new();
    for av in req_arr(is_obj, "actuators", "initial_state")? {
        let ao = req_obj(av, "initial_state.actuators[]")?;
        init_actuators.push(InitialActuatorState {
            control_index: req_i64(ao, "control_index", "initial_state.actuator")? as i32,
            actuator_name: req_str(ao, "actuator_name", "initial_state.actuator")?,
            robot_name: req_str(ao, "robot_name", "initial_state.actuator")?,
            joint_name: req_str(ao, "joint_name", "initial_state.actuator")?,
            mode: req_str(ao, "mode", "initial_state.actuator")?,
            initial_ctrl: req_f64(ao, "initial_ctrl", "initial_state.actuator")?,
        });
    }
    let initial_state = SceneInitialState {
        first_step_control_contract: req_str(is_obj, "first_step_control_contract", "initial_state")?,
        floating_bases,
        joints: init_joints,
        actuators: init_actuators,
    };

    // Diagnostics
    let mut diagnostics = Vec::new();
    for dv in req_arr(obj, "diagnostics", ctx)? {
        let do_ = req_obj(dv, "diagnostics[]")?;
        diagnostics.push(SceneDiagnostic {
            severity: req_str(do_, "severity", "diagnostics[]")?,
            path: req_str(do_, "path", "diagnostics[]")?,
            message: req_str(do_, "message", "diagnostics[]")?,
        });
    }

    // Optional compiled_physics_artifact
    let compiled_physics_artifact = match req_field(obj, "compiled_physics_artifact", ctx)? {
        JsonValue::Null => None,
        other => Some(parse_compiled_artifact(other)?),
    };

    // Optional loose_sensors
    let mut loose_sensors = Vec::new();
    if let Some(ls_val) = obj.get("loose_sensors") {
        if !matches!(ls_val, JsonValue::Null) {
            let ls_arr = ls_val.as_array().ok_or_else(|| {
                SceneManifestError::ValidationError("loose_sensors: expected array".to_string())
            })?;
            for sv in ls_arr {
                loose_sensors.push(parse_sensor(sv, "loose_sensors[]")?);
            }
        }
    }

    Ok(SceneDescriptor {
        schema_version: sv as u32,
        provenance,
        conventions,
        physics_settings,
        robots,
        cameras,
        terrains,
        loose_collision_shapes,
        initial_state,
        diagnostics,
        compiled_physics_artifact,
        loose_sensors,
    })
}

fn parse_robot(v: &JsonValue) -> Result<RobotDescriptor, SceneManifestError> {
    let ctx = "robots[]";
    let obj = req_obj(v, ctx)?;
    let identity = parse_identity(obj, ctx)?;

    let mut links = Vec::new();
    for lv in req_arr(obj, "links", ctx)? {
        let lo = req_obj(lv, "links[]")?;
        let ino = req_obj(req_field(lo, "inertial", "links[]")?, "links[].inertial")?;
        let iquat = parse_f64_arr::<4>(req_field(ino, "inertia_quat_wxyz", "inertial")?, "inertial")?;
        validate_unit_quaternion(&iquat, "link.inertial.inertia_quat_wxyz")?;
        let mut collision_shapes = Vec::new();
        for sv in req_arr(lo, "collision_shapes", "links[]")? {
            collision_shapes.push(parse_collision_shape(sv, "links[].collision_shapes[]")?);
        }
        links.push(LinkDescriptor {
            identity: parse_identity(lo, "links[]")?,
            role: req_str(lo, "role", "links[]")?,
            local_pose: parse_pose(req_field(lo, "local_pose", "links[]")?, "link.local_pose")?,
            world_pose: parse_pose(req_field(lo, "world_pose", "links[]")?, "link.world_pose")?,
            inertial: Inertial {
                has_inertial: req_bool(ino, "has_inertial", "inertial")?,
                mass_kg: req_f64(ino, "mass_kg", "inertial")?,
                com_m: parse_f64_arr::<3>(req_field(ino, "com_m", "inertial")?, "inertial")?,
                inertia_quat_wxyz: iquat,
                diagonal: parse_f64_arr::<3>(req_field(ino, "diagonal", "inertial")?, "inertial")?,
                off_diagonal: parse_f64_arr::<3>(req_field(ino, "off_diagonal", "inertial")?, "inertial")?,
                gravity_compensation: req_f64(ino, "gravity_compensation", "inertial")?,
            },
            initial_linear_velocity_world_mps: parse_f64_arr::<3>(
                req_field(lo, "initial_linear_velocity_world_mps", "links[]")?,
                "link.initial_linear_velocity",
            )?,
            initial_angular_velocity_world_radps: parse_f64_arr::<3>(
                req_field(lo, "initial_angular_velocity_world_radps", "links[]")?,
                "link.initial_angular_velocity",
            )?,
            collision_shapes,
        });
    }

    let mut joints = Vec::new();
    for jv in req_arr(obj, "joints", ctx)? {
        let jo = req_obj(jv, "joints[]")?;
        let lim = req_obj(req_field(jo, "limits", "joints[]")?, "joints[].limits")?;
        let dyn_ = req_obj(req_field(jo, "dynamics", "joints[]")?, "joints[].dynamics")?;
        let sep = req_obj(req_field(jo, "state_separation", "joints[]")?, "joints[].state_separation")?;
        let act = req_obj(req_field(jo, "actuator", "joints[]")?, "joints[].actuator")?;
        let mimic = match req_field(jo, "mimic", "joints[]")? {
            JsonValue::Null => None,
            mv => {
                let mo = req_obj(mv, "joints[].mimic")?;
                Some(JointMimic {
                    mimic_joint: req_str(mo, "mimic_joint", "mimic")?,
                    multiplier: req_f64(mo, "multiplier", "mimic")?,
                    offset: req_f64(mo, "offset", "mimic")?,
                    stiffness: req_f64(mo, "stiffness", "mimic")?,
                    damping: req_f64(mo, "damping", "mimic")?,
                    compliance: req_f64(mo, "compliance", "mimic")?,
                    damping_ratio: req_f64(mo, "damping_ratio", "mimic")?,
                    impedance: parse_f64_arr::<5>(req_field(mo, "impedance", "mimic")?, "mimic")?,
                })
            }
        };
        joints.push(JointDescriptor {
            identity: parse_identity(jo, "joints[]")?,
            joint_type: req_str(jo, "joint_type", "joints[]")?,
            parent_link: req_str(jo, "parent_link", "joints[]")?,
            child_link: req_str(jo, "child_link", "joints[]")?,
            axis: parse_f64_arr::<3>(req_field(jo, "axis", "joints[]")?, "joint.axis")?,
            local_pose: parse_pose(req_field(jo, "local_pose", "joints[]")?, "joint.local_pose")?,
            world_pose: parse_pose(req_field(jo, "world_pose", "joints[]")?, "joint.world_pose")?,
            limits: JointLimits {
                lower: req_f64(lim, "lower", "limits")?,
                upper: req_f64(lim, "upper", "limits")?,
                effort: req_f64(lim, "effort", "limits")?,
                velocity: req_f64(lim, "velocity", "limits")?,
                stiffness: req_f64(lim, "stiffness", "limits")?,
                damping: req_f64(lim, "damping", "limits")?,
                compliance: req_f64(lim, "compliance", "limits")?,
                damping_ratio: req_f64(lim, "damping_ratio", "limits")?,
                impedance: parse_f64_arr::<5>(req_field(lim, "impedance", "limits")?, "limits")?,
            },
            dynamics: JointDynamics {
                damping: req_f64(dyn_, "damping", "dynamics")?,
                armature: req_f64(dyn_, "armature", "dynamics")?,
                friction_loss: req_f64(dyn_, "friction_loss", "dynamics")?,
            },
            state_separation: JointStateSeparation {
                reference_position: req_f64(sep, "reference_position", "state_separation")?,
                initial_position: req_f64(sep, "initial_position", "state_separation")?,
                authored_initial_position: req_f64(sep, "authored_initial_position", "state_separation")?,
                has_authored_initial_position: req_bool(sep, "has_authored_initial_position", "state_separation")?,
                initial_velocity: req_f64(sep, "initial_velocity", "state_separation")?,
            },
            actuator: JointActuator {
                drive_mode: req_str(act, "drive_mode", "actuator")?,
                initial_target_position: req_f64(act, "initial_target_position", "actuator")?,
                initial_target_velocity: req_f64(act, "initial_target_velocity", "actuator")?,
                initial_target_effort: req_f64(act, "initial_target_effort", "actuator")?,
                stiffness: req_f64(act, "stiffness", "actuator")?,
                damping: req_f64(act, "damping", "actuator")?,
                control_lower_limit: req_f64(act, "control_lower_limit", "actuator")?,
                control_upper_limit: req_f64(act, "control_upper_limit", "actuator")?,
                force_lower_limit: req_f64(act, "force_lower_limit", "actuator")?,
                force_upper_limit: req_f64(act, "force_upper_limit", "actuator")?,
                gear: parse_f64_arr::<6>(req_field(act, "gear", "actuator")?, "actuator.gear")?,
                affine_enabled: req_bool(act, "affine_enabled", "actuator")?,
                affine_control_gain: req_f64(act, "affine_control_gain", "actuator")?,
                affine_force_offset: req_f64(act, "affine_force_offset", "actuator")?,
                affine_position_gain: req_f64(act, "affine_position_gain", "actuator")?,
                affine_velocity_gain: req_f64(act, "affine_velocity_gain", "actuator")?,
                affine_inherit_range: req_f64(act, "affine_inherit_range", "actuator")?,
                command_delay_steps: req_i64(act, "command_delay_steps", "actuator")?,
                command_deadband: req_f64(act, "command_deadband", "actuator")?,
                command_slew_rate: req_f64(act, "command_slew_rate", "actuator")?,
                strength_scale: req_f64(act, "strength_scale", "actuator")?,
                motor_velocity_limit: req_f64(act, "motor_velocity_limit", "actuator")?,
                motor_stall_effort: req_f64(act, "motor_stall_effort", "actuator")?,
            },
            mimic,
        });
    }

    let mut attachment_pads = Vec::new();
    for pv in req_arr(obj, "attachment_pads", ctx)? {
        let po = req_obj(pv, "attachment_pads[]")?;
        let ov = req_obj(req_field(po, "overload_limits", "pad")?, "pad.overload_limits")?;
        let cp = req_obj(req_field(po, "compliance", "pad")?, "pad.compliance")?;
        let mut offsets = Vec::new();
        for pt in req_arr(po, "contact_point_offsets_m", "pad")? {
            offsets.push(parse_f64_arr3(pt, "pad.contact_point_offsets_m[]")?);
        }
        attachment_pads.push(AttachmentPadDescriptor {
            identity: parse_identity(po, "attachment_pads[]")?,
            host_link_name: req_str(po, "host_link_name", "pad")?,
            enabled: req_bool(po, "enabled", "pad")?,
            local_pose: parse_pose(req_field(po, "local_pose", "pad")?, "pad.local_pose")?,
            world_pose: parse_pose(req_field(po, "world_pose", "pad")?, "pad.world_pose")?,
            mechanism: req_str(po, "mechanism", "pad")?,
            constraint_type: req_str(po, "constraint_type", "pad")?,
            pad_normal_local: parse_f64_arr::<3>(req_field(po, "pad_normal_local", "pad")?, "pad.normal")?,
            pad_radius_m: req_f64(po, "pad_radius_m", "pad")?,
            contact_point_offsets_m: offsets,
            engagement_distance_m: req_f64(po, "engagement_distance_m", "pad")?,
            max_alignment_angle_deg: req_f64(po, "max_alignment_angle_deg", "pad")?,
            min_engaged_points: req_u64(po, "min_engaged_points", "pad")? as u32,
            overload_limits: AttachmentPadOverloadLimits {
                max_normal_tension_n: req_f64(ov, "max_normal_tension_n", "pad.overload")?,
                max_tangential_shear_n: req_f64(ov, "max_tangential_shear_n", "pad.overload")?,
                max_total_force_n: opt_f64_or(ov, "max_total_force_n", 0.0, "pad.overload")?,
                max_peel_moment_nm: req_f64(ov, "max_peel_moment_nm", "pad.overload")?,
                max_twist_moment_nm: req_f64(ov, "max_twist_moment_nm", "pad.overload")?,
                max_total_torque_nm: opt_f64_or(ov, "max_total_torque_nm", 0.0, "pad.overload")?,
                overload_break_time_s: req_f64(ov, "overload_break_time_s", "pad.overload")?,
            },
            compliance: AttachmentPadCompliance {
                solref: parse_f64_arr::<2>(req_field(cp, "solref", "pad.compliance")?, "solref")?,
                solimp: parse_f64_arr::<5>(req_field(cp, "solimp", "pad.compliance")?, "solimp")?,
                torquescale: req_f64(cp, "torquescale", "pad.compliance")?,
            },
        });
    }

    let mut sensors = Vec::new();
    for sv in req_arr(obj, "sensors", ctx)? {
        sensors.push(parse_sensor(sv, "sensors[]")?);
    }

    let mut collision_exclusions = Vec::new();
    for pv in req_arr(obj, "collision_exclusions", ctx)? {
        let pair = pv.as_array().ok_or_else(|| {
            SceneManifestError::ValidationError("collision_exclusions[]: expected 2-string array".to_string())
        })?;
        if pair.len() != 2 {
            return Err(SceneManifestError::ValidationError(
                "collision_exclusions[]: expected exactly 2 elements".to_string(),
            ));
        }
        let a = pair[0].as_str().ok_or_else(|| {
            SceneManifestError::ValidationError("collision_exclusions[][0]: expected string".to_string())
        })?;
        let b = pair[1].as_str().ok_or_else(|| {
            SceneManifestError::ValidationError("collision_exclusions[][1]: expected string".to_string())
        })?;
        collision_exclusions.push([a.to_string(), b.to_string()]);
    }

    Ok(RobotDescriptor {
        identity,
        standalone_rigid_body: req_bool(obj, "standalone_rigid_body", ctx)?,
        source_scene_path: req_str(obj, "source_scene_path", ctx)?,
        world_pose: parse_pose(req_field(obj, "world_pose", ctx)?, "robot.world_pose")?,
        links,
        joints,
        attachment_pads,
        sensors,
        collision_exclusions,
    })
}

fn parse_camera(v: &JsonValue) -> Result<CameraDescriptor, SceneManifestError> {
    let ctx = "cameras[]";
    let obj = req_obj(v, ctx)?;
    let local_pose_in_parent_link = match req_field(obj, "local_pose_in_parent_link", ctx)? {
        JsonValue::Null => None,
        pv => Some(parse_pose(pv, "camera.local_pose_in_parent_link")?),
    };
    let io = req_obj(req_field(obj, "intrinsics", ctx)?, "camera.intrinsics")?;
    let eo = req_obj(req_field(obj, "extrinsics", ctx)?, "camera.extrinsics")?;
    let world_from_camera_gl =
        parse_f64_arr::<16>(req_field(eo, "world_from_camera_gl", "camera.extrinsics")?, "world_from_camera_gl")?;
    let world_from_optical =
        parse_f64_arr::<16>(req_field(eo, "world_from_optical", "camera.extrinsics")?, "world_from_optical")?;
    let world_from_opencv =
        parse_f64_arr::<16>(req_field(eo, "world_from_opencv", "camera.extrinsics")?, "world_from_opencv")?;
    validate_so3_matrix4_row_major(&world_from_camera_gl, "camera.world_from_camera_gl")?;
    validate_so3_matrix4_row_major(&world_from_optical, "camera.world_from_optical")?;
    validate_so3_matrix4_row_major(&world_from_opencv, "camera.world_from_opencv")?;

    Ok(CameraDescriptor {
        identity: parse_identity(obj, ctx)?,
        frame_id: req_str(obj, "frame_id", ctx)?,
        parent_robot_name: req_str(obj, "parent_robot_name", ctx)?,
        parent_link_name: req_str(obj, "parent_link_name", ctx)?,
        local_pose_in_parent_link,
        world_pose: parse_pose(req_field(obj, "world_pose", ctx)?, "camera.world_pose")?,
        intrinsics: CameraIntrinsics {
            width: req_i64(io, "width", "camera.intrinsics")?,
            height: req_i64(io, "height", "camera.intrinsics")?,
            fx: req_f64(io, "fx", "camera.intrinsics")?,
            fy: req_f64(io, "fy", "camera.intrinsics")?,
            cx: req_f64(io, "cx", "camera.intrinsics")?,
            cy: req_f64(io, "cy", "camera.intrinsics")?,
            z_near: req_f64(io, "z_near", "camera.intrinsics")?,
            z_far: req_f64(io, "z_far", "camera.intrinsics")?,
            fov_y_deg: req_f64(io, "fov_y_deg", "camera.intrinsics")?,
            optical_frame: req_str(io, "optical_frame", "camera.intrinsics")?,
            intrinsics_mode: req_str(io, "intrinsics_mode", "camera.intrinsics")?,
        },
        extrinsics: CameraExtrinsics {
            optical_frame: req_str(eo, "optical_frame", "camera.extrinsics")?,
            world_position_m: parse_f64_arr::<3>(
                req_field(eo, "world_position_m", "camera.extrinsics")?,
                "camera.world_position_m",
            )?,
            world_from_camera_gl,
            world_from_optical,
            world_from_opencv,
        },
        stereo_baseline_m: req_f64(obj, "stereo_baseline_m", ctx)?,
    })
}

fn parse_compiled_artifact(v: &JsonValue) -> Result<CompiledPhysicsArtifact, SceneManifestError> {
    let ctx = "compiled_physics_artifact";
    let obj = req_obj(v, ctx)?;
    let dims = req_obj(req_field(obj, "dimensions", ctx)?, "dimensions")?;
    let mut robots = Vec::new();
    for rv in req_arr(obj, "robots", ctx)? {
        let ro = req_obj(rv, "artifact.robots[]")?;
        let mut control_indices = Vec::new();
        for ci in req_arr(ro, "control_indices", "artifact.robots[]")? {
            let val = ci.as_i64().ok_or_else(|| {
                SceneManifestError::ValidationError("artifact.robots[].control_indices: expected i32".to_string())
            })?;
            control_indices.push(val as i32);
        }
        robots.push(ArtifactRobotTopology {
            name: req_str(ro, "name", "artifact.robots[]")?,
            runtime_prefix: req_str(ro, "runtime_prefix", "artifact.robots[]")?,
            body_names: req_str_vec(ro, "body_names", "artifact.robots[]")?,
            joint_names: req_str_vec(ro, "joint_names", "artifact.robots[]")?,
            control_indices,
        });
    }
    let mut controls = Vec::new();
    for cv in req_arr(obj, "controls", ctx)? {
        let co = req_obj(cv, "artifact.controls[]")?;
        controls.push(ArtifactControlTopology {
            index: req_i64(co, "index", "artifact.controls[]")? as i32,
            name: req_str(co, "name", "artifact.controls[]")?,
            robot: req_str(co, "robot", "artifact.controls[]")?,
            joint: req_str(co, "joint", "artifact.controls[]")?,
            mode: req_str(co, "mode", "artifact.controls[]")?,
        });
    }
    Ok(CompiledPhysicsArtifact {
        backend: req_str(obj, "backend", ctx)?,
        schema_version: req_u64(obj, "schema_version", ctx)? as u32,
        xml_relpath: req_str(obj, "xml_relpath", ctx)?,
        xml_sha256: req_str(obj, "xml_sha256", ctx)?,
        content_digest: req_str(obj, "content_digest", ctx)?,
        nq: req_u64(dims, "nq", "dimensions")?,
        nv: req_u64(dims, "nv", "dimensions")?,
        nu: req_u64(dims, "nu", "dimensions")?,
        nbody: req_u64(dims, "nbody", "dimensions")?,
        njoint: req_u64(dims, "njoint", "dimensions")?,
        ngeom: req_u64(dims, "ngeom", "dimensions")?,
        nsensor: req_u64(dims, "nsensor", "dimensions")?,
        nhfield: req_u64(dims, "nhfield", "dimensions")?,
        dynamic_weld_slot_count: req_u64(obj, "dynamic_weld_slot_count", ctx)?,
        dynamic_connect_slot_count: req_u64(obj, "dynamic_connect_slot_count", ctx)?,
        robots,
        controls,
    })
}

fn is_supported_v1_joint_type(jt: &str) -> bool {
    matches!(jt, "fixed" | "revolute" | "continuous" | "prismatic" | "floating")
}

fn is_supported_v1_scalar_joint_type(jt: &str) -> bool {
    matches!(jt, "revolute" | "continuous" | "prismatic")
}

fn validate_descriptor_semantics(d: &SceneDescriptor) -> Result<(), SceneManifestError> {
    if d.physics_settings.fixed_time_step_s <= 0.0 || !d.physics_settings.fixed_time_step_s.is_finite() {
        return Err(SceneManifestError::ValidationError(
            "physics_settings.fixed_time_step_s must be finite > 0".to_string(),
        ));
    }

    let mut seen_ids: HashMap<u64, String> = HashMap::new();
    let mut seen_keys: HashSet<String> = HashSet::new();
    let mut check_id = |id: &EntityIdentity, kind: &str| -> Result<(), SceneManifestError> {
        if let Some(prev) = seen_ids.insert(id.stable_id, id.scene_path.clone()) {
            return Err(SceneManifestError::ValidationError(format!(
                "duplicate stable_id {} for {} ('{}' and '{}')",
                id.stable_id, kind, prev, id.scene_path
            )));
        }
        if !seen_keys.insert(id.stable_key.clone()) {
            return Err(SceneManifestError::ValidationError(format!(
                "duplicate stable_key '{}' for {}",
                id.stable_key, kind
            )));
        }
        Ok(())
    };

    for robot in &d.robots {
        let standalone_shares_link_identity = robot.standalone_rigid_body
            && robot.links.iter().any(|l| {
                l.identity.stable_id == robot.identity.stable_id
                    && l.identity.stable_key == robot.identity.stable_key
            });
        if !standalone_shares_link_identity {
            check_id(&robot.identity, "Robot3D")?;
        }
        for link in &robot.links {
            check_id(&link.identity, "Link3D")?;
            if link.inertial.mass_kg < 0.0 {
                return Err(SceneManifestError::ValidationError(format!(
                    "link '{}' has negative mass_kg",
                    link.identity.name
                )));
            }
            for shape in &link.collision_shapes {
                check_id(&shape.identity, "CollisionShape3D")?;
            }
        }
        for joint in &robot.joints {
            check_id(&joint.identity, "Joint3D")?;
            if !is_supported_v1_joint_type(&joint.joint_type) {
                return Err(SceneManifestError::ValidationError(format!(
                    "unsupported v1 joint_type '{}' on '{}::{}' \
                     (supported: fixed, revolute, continuous, prismatic, floating)",
                    joint.joint_type, robot.identity.name, joint.identity.name
                )));
            }
        }
        for pad in &robot.attachment_pads {
            check_id(&pad.identity, "AttachmentPad3D")?;
            let lim = &pad.overload_limits;
            if pad.pad_radius_m <= 0.0
                || pad.engagement_distance_m <= 0.0
                || lim.max_normal_tension_n <= 0.0
                || lim.max_tangential_shear_n <= 0.0
                || !lim.max_total_force_n.is_finite()
                || lim.max_total_force_n < 0.0
                || lim.max_peel_moment_nm <= 0.0
                || lim.max_twist_moment_nm <= 0.0
                || !lim.max_total_torque_nm.is_finite()
                || lim.max_total_torque_nm < 0.0
                || lim.overload_break_time_s < 0.0
            {
                return Err(SceneManifestError::ValidationError(format!(
                    "attachment pad '{}' has non-positive limit or invalid break time",
                    pad.identity.name
                )));
            }
        }
        for sensor in &robot.sensors {
            check_id(&sensor.identity, "Sensor3D")?;
        }
    }
    for cam in &d.cameras {
        check_id(&cam.identity, "Camera3D")?;
        if cam.intrinsics.width <= 0
            || cam.intrinsics.height <= 0
            || cam.intrinsics.fx <= 0.0
            || cam.intrinsics.fy <= 0.0
            || cam.intrinsics.z_near <= 0.0
            || cam.intrinsics.z_far <= cam.intrinsics.z_near
            || cam.stereo_baseline_m < 0.0
        {
            return Err(SceneManifestError::ValidationError(format!(
                "camera '{}' has invalid intrinsics or stereo baseline",
                cam.identity.name
            )));
        }
    }
    for terrain in &d.terrains {
        check_id(&terrain.identity, "Terrain3D")?;
    }
    for shape in &d.loose_collision_shapes {
        check_id(&shape.identity, "CollisionShape3D")?;
    }
    for sensor in &d.loose_sensors {
        check_id(&sensor.identity, "Sensor3D")?;
        if !sensor.link_name.is_empty() {
            return Err(SceneManifestError::ValidationError(format!(
                "loose sensor '{}' must have empty link_name",
                sensor.identity.name
            )));
        }
    }
    let mut used_features: BTreeSet<&'static str> = BTreeSet::new();
    let mut inspect_sensor = |s: &SensorDescriptor| {
        if s.noise_model.is_some() {
            used_features.insert("sensor_noise_model_v1");
        }
        if s.contact.is_some() {
            used_features.insert("sensor_contact_v1");
        }
        if s.raycast.is_some() {
            used_features.insert("sensor_raycast_v1");
        }
    };
    for robot in &d.robots {
        for sensor in &robot.sensors {
            inspect_sensor(sensor);
        }
    }
    for sensor in &d.loose_sensors {
        inspect_sensor(sensor);
    }
    drop(inspect_sensor);
    if !d.loose_sensors.is_empty() {
        used_features.insert("loose_sensors_v1");
    }
    for needed in used_features {
        if !d.provenance.required_features.iter().any(|f| f == needed) {
            return Err(SceneManifestError::ValidationError(format!(
                "provenance.required_features must declare '{}' when v1 sensor extension is present",
                needed
            )));
        }
    }
    for ij in &d.initial_state.joints {
        if !is_supported_v1_scalar_joint_type(&ij.joint_type) {
            return Err(SceneManifestError::ValidationError(format!(
                "unsupported v1 scalar initial_state joint_type '{}' on '{}::{}' \
                 (supported scalar 1-DOF types: revolute, continuous, prismatic)",
                ij.joint_type, ij.robot_name, ij.joint_name
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn sha256_nist_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn json_parser_rejects_duplicate_keys_and_preserves_full_u64() {
        assert!(parse_json_strict(r#"{"a": 1, "a": 2}"#).is_err());
        assert!(parse_json_strict(r#"{"a": 1} trailing"#).is_err());
        let v = parse_json_strict(r#"{"stable_id": 18446744073709551613}"#).unwrap();
        let obj = v.as_object().unwrap();
        assert_eq!(
            obj.get("stable_id").unwrap().as_u64(),
            Some(18446744073709551613u64)
        );
    }
}
