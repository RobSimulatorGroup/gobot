#![cfg(feature = "scene-manifest")]

mod common;

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use gobot::scene_manifest::{
    sha256_hex, SceneBundle, SceneManifestError, StableIdentitySource, VerifyOptions,
};
use gobot::{ControlSdk, Features};

static NEXT_TMP_ID: AtomicU64 = AtomicU64::new(1);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let id = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "gobot_rust_scene_manifest_{}_{}_{}",
            tag,
            std::process::id(),
            id
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp bundle dir");
        Self { path }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn write_bundle_fixture(
    dir: &Path,
    precision: &str,
    allow_f32: bool,
    schema_version: u32,
    extra_pad_stable_id: u64,
    cam_quat_w: f64,
    cam_det_flip: f64,
) {
    let mesh_json = r#"{
  "indices": [0, 2, 1, 0, 1, 3, 1, 2, 3, 2, 0, 3],
  "schema_version": 1,
  "vertex_count": 4,
  "index_count": 12,
  "vertices_m": [[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.0, 0.2, 0.0], [0.0, 0.0, 0.2]]
}
"#;
    let mesh_sha = sha256_hex(mesh_json.as_bytes());
    let mesh_rel = format!("assets/meshes/{}.json", mesh_sha);
    fs::create_dir_all(dir.join("assets/meshes")).unwrap();
    fs::write(dir.join(&mesh_rel), mesh_json).unwrap();

    let xml_content = "<mujoco model=\"fixture\"><worldbody/></mujoco>\n";
    let xml_sha = sha256_hex(xml_content.as_bytes());
    fs::write(dir.join("compiled_model.xml"), xml_content).unwrap();

    let descriptor_json = format!(
        r#"{{
  "cameras": [
    {{
      "extrinsics": {{
        "optical_frame": "opencv",
        "world_from_camera_gl": [1.0, 0.0, 0.0, 0.1, 0.0, {det}, 0.0, 0.2, 0.0, 0.0, 1.0, 0.5, 0.0, 0.0, 0.0, 1.0],
        "world_from_opencv": [1.0, 0.0, 0.0, 0.1, 0.0, -1.0, 0.0, 0.2, 0.0, 0.0, -1.0, 0.5, 0.0, 0.0, 0.0, 1.0],
        "world_from_optical": [1.0, 0.0, 0.0, 0.1, 0.0, -1.0, 0.0, 0.2, 0.0, 0.0, -1.0, 0.5, 0.0, 0.0, 0.0, 1.0],
        "world_position_m": [0.1, 0.2, 0.5]
      }},
      "frame_id": "wrist_optical",
      "intrinsics": {{
        "cx": 319.5,
        "cy": 239.5,
        "fov_y_deg": 49.0,
        "fx": 525.0,
        "fy": 525.0,
        "height": 480,
        "intrinsics_mode": "pinhole",
        "optical_frame": "opencv",
        "width": 640,
        "z_far": 20.0,
        "z_near": 0.02
      }},
      "local_pose_in_parent_link": {{
        "position_m": [0.04, 0.0, -0.02],
        "quaternion_wxyz": [{qw}, 0.0, 0.0, 0.0]
      }},
      "name": "left_mount/wrist_camera",
      "parent_link_name": "left_mount/palm",
      "parent_robot_name": "DualArmBot",
      "persistent_groups": [],
      "scene_path": "/Workstation/DualArmBot/left_mount/wrist_camera",
      "semantic_label": "",
      "stable_id": 18446744073709551001,
      "stable_id_source": "instance_scoped",
      "stable_key": "left_tool::wrist_cam",
      "stereo_baseline_m": 0.0,
      "world_pose": {{
        "position_m": [0.1, 0.2, 0.5],
        "quaternion_wxyz": [{qw}, 0.0, 0.0, 0.0]
      }}
    }}
  ],
  "compiled_physics_artifact": {{
    "backend": "mujoco_cpu",
    "content_digest": "fnv1a64:0123456789abcdef",
    "controls": [
      {{"index": 0, "joint": "left_arm_joint", "mode": "position", "name": "act_0", "robot": "DualArmBot"}}
    ],
    "dimensions": {{"nbody": 4, "ngeom": 3, "nhfield": 0, "njoint": 2, "nq": 8, "nsensor": 0, "nu": 1, "nv": 7}},
    "dynamic_connect_slot_count": 0,
    "dynamic_weld_slot_count": 2,
    "robots": [
      {{"body_names": ["r0_base"], "control_indices": [0], "joint_names": ["r0_left_arm_joint"], "name": "DualArmBot", "runtime_prefix": "r0_"}}
    ],
    "schema_version": 3,
    "xml_relpath": "compiled_model.xml",
    "xml_sha256": "{xml_sha}"
  }},
  "conventions": {{
    "first_step_control_contract": "sync_before_first_step",
    "quaternion_order": "wxyz",
    "units": "si_metric",
    "up_axis": "z"
  }},
  "diagnostics": [],
  "initial_state": {{
    "actuators": [
      {{"actuator_name": "act_0", "control_index": 0, "initial_ctrl": 0.45, "joint_name": "left_arm_joint", "mode": "position", "robot_name": "DualArmBot"}}
    ],
    "first_step_control_contract": "sync_before_first_step",
    "floating_bases": [],
    "joints": [
      {{
        "drive_mode": "position",
        "initial_position": 0.45,
        "initial_target_effort": 0.0,
        "initial_target_position": 0.45,
        "initial_target_velocity": 0.25,
        "initial_velocity": 0.25,
        "joint_name": "left_arm_joint",
        "joint_type": "revolute",
        "reference_position": 0.0,
        "robot_name": "DualArmBot",
        "runtime_joint_name": "r0_left_arm_joint",
        "stable_id": 1002
      }}
    ]
  }},
  "loose_collision_shapes": [
    {{
      "box_size_m": [1.0, 1.0, 1.0],
      "collision_layer": 1,
      "collision_mask": 1,
      "contact_offset_m": 0.0,
      "convex": true,
      "disabled": false,
      "height_m": 0.0,
      "local_pose": {{"position_m": [-0.8, 0.0, 0.0], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}},
      "material": {{
        "contact_compliance": 0.0,
        "contact_damping": 1.0,
        "contact_friction_mode": "auto",
        "contact_impedance": [0.9, 0.95, 0.001, 0.5, 2.0],
        "contact_priority": 0,
        "restitution": 0.0,
        "rolling_friction": 0.0001,
        "sliding_friction": 1.0,
        "torsional_friction": 0.005
      }},
      "mesh_asset_relpath": "{mesh_rel}",
      "mesh_asset_sha256": "{mesh_sha}",
      "mesh_index_count": 12,
      "mesh_vertex_count": 4,
      "name": "StaticWedge",
      "persistent_groups": ["static_surfaces"],
      "radius_m": 0.0,
      "rest_offset_m": 0.0,
      "scene_path": "/Workstation/StaticWedge",
      "semantic_label": "support",
      "stable_id": 1099,
      "stable_id_source": "authored",
      "stable_key": "static_wedge",
      "type": "mesh",
      "world_pose": {{"position_m": [-0.8, 0.0, 0.0], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}}
    }}
  ],
  "physics_settings": {{
    "default_joint_gains": {{"damping": 10.0, "effort_limit": 0.0, "stiffness": 100.0, "velocity_limit": 0.0}},
    "dynamic_attachment_pool": {{
      "connect_slot_capacity": 0,
      "mode": "auto",
      "resolved_connect_slots": 0,
      "resolved_weld_slots": 2,
      "weld_slot_capacity": 0
    }},
    "fixed_time_step_s": 0.002,
    "gravity_mps2": [0.0, 0.0, -9.81],
    "has_scene_authored_settings": true,
    "mujoco_solver": {{
      "cone": "pyramidal",
      "convex_collision_iterations": 35,
      "convex_collision_tolerance": 1e-6,
      "disable_gravity": false,
      "disable_nativeccd": false,
      "enable_contact_override": false,
      "enable_multiccd": true,
      "enable_sleep": false,
      "impedance_ratio": 1.0,
      "integrator": "implicitfast",
      "iterations": 60,
      "jacobian": "auto",
      "line_search_iterations": 50,
      "line_search_tolerance": 0.01,
      "memory_size_mb": 16,
      "no_slip_iterations": 0,
      "no_slip_tolerance": 1e-6,
      "override_friction": [1.0, 1.0, 0.005, 0.0001, 0.0001],
      "override_margin": 0.0,
      "override_solimp": [0.9, 0.95, 0.001, 0.5, 2.0],
      "override_solref": [0.02, 1.0],
      "solver": "newton",
      "tolerance": 1e-8
    }},
    "source_scene_path": "/Workstation/PhysicsSettings"
  }},
  "provenance": {{
    "allow_f32_preview": {allow_f32},
    "build_real_precision": "{precision}",
    "gobot_commit": "test",
    "gobot_version": "0.9.7",
    "referenced_scenes": [],
    "schema_version": {schema_version},
    "source_scene_path": "res://workstation.jscn",
    "staged_assets": [{{"bytes": {mesh_bytes}, "relpath": "{mesh_rel}", "sha256": "{mesh_sha}"}}]
  }},
  "robots": [
    {{
      "attachment_pads": [
        {{
          "compliance": {{"solimp": [0.95, 0.99, 0.001, 0.5, 2.0], "solref": [0.006, 1.0], "torquescale": 1.0}},
          "constraint_type": "weld",
          "contact_point_offsets_m": [[0.0, 0.0, 0.0]],
          "enabled": true,
          "engagement_distance_m": 0.015,
          "host_link_name": "left_mount/palm",
          "local_pose": {{"position_m": [0.0, 0.0, -0.05], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}},
          "max_alignment_angle_deg": 15.0,
          "mechanism": "vacuum",
          "min_engaged_points": 1,
          "name": "left_mount/suction_pad",
          "overload_limits": {{
            "max_normal_tension_n": 80.0,
            "max_peel_moment_nm": 4.0,
            "max_tangential_shear_n": 40.0,
            "max_twist_moment_nm": 4.0,
            "overload_break_time_s": 0.05
          }},
          "pad_normal_local": [0.0, 0.0, -1.0],
          "pad_radius_m": 0.035,
          "persistent_groups": [],
          "scene_path": "/Workstation/DualArmBot/left_mount/suction_pad",
          "semantic_label": "",
          "stable_id": 2001,
          "stable_id_source": "instance_scoped",
          "stable_key": "left_tool::main_pad",
          "world_pose": {{"position_m": [0.25, 0.25, 0.35], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}}
        }},
        {{
          "compliance": {{"solimp": [0.95, 0.99, 0.001, 0.5, 2.0], "solref": [0.006, 1.0], "torquescale": 1.0}},
          "constraint_type": "weld",
          "contact_point_offsets_m": [[0.0, 0.0, 0.0]],
          "enabled": true,
          "engagement_distance_m": 0.015,
          "host_link_name": "right_mount/palm",
          "local_pose": {{"position_m": [0.0, 0.0, -0.05], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}},
          "max_alignment_angle_deg": 15.0,
          "mechanism": "vacuum",
          "min_engaged_points": 1,
          "name": "right_mount/suction_pad",
          "overload_limits": {{
            "max_normal_tension_n": 80.0,
            "max_peel_moment_nm": 4.0,
            "max_tangential_shear_n": 40.0,
            "max_twist_moment_nm": 4.0,
            "overload_break_time_s": 0.05
          }},
          "pad_normal_local": [0.0, 0.0, -1.0],
          "pad_radius_m": 0.035,
          "persistent_groups": [],
          "scene_path": "/Workstation/DualArmBot/right_mount/suction_pad",
          "semantic_label": "",
          "stable_id": {extra_pad_stable_id},
          "stable_id_source": "instance_scoped",
          "stable_key": "right_tool::main_pad",
          "world_pose": {{"position_m": [0.25, -0.25, 0.35], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}}
        }}
      ],
      "collision_exclusions": [],
      "joints": [],
      "links": [],
      "name": "DualArmBot",
      "persistent_groups": [],
      "scene_path": "/Workstation/DualArmBot",
      "semantic_label": "",
      "sensors": [],
      "source_scene_path": "res://robot.jscn",
      "stable_id": 1001,
      "stable_id_source": "authored",
      "stable_key": "dual_arm_bot",
      "standalone_rigid_body": false,
      "world_pose": {{"position_m": [0.0, 0.0, 0.0], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}}
    }}
  ],
  "schema_version": {schema_version},
  "terrains": []
}}
"#,
        det = cam_det_flip,
        qw = cam_quat_w,
        xml_sha = xml_sha,
        mesh_rel = mesh_rel,
        mesh_sha = mesh_sha,
        mesh_bytes = mesh_json.len(),
        allow_f32 = allow_f32,
        precision = precision,
        schema_version = schema_version,
        extra_pad_stable_id = extra_pad_stable_id,
    );
    let desc_sha = sha256_hex(descriptor_json.as_bytes());
    fs::write(dir.join("scene_descriptor.v1.json"), &descriptor_json).unwrap();

    let manifest_json = format!(
        r#"{{
  "allow_f32_preview": {allow_f32},
  "build_real_precision": "{precision}",
  "compiled_mujoco_xml_relpath": "compiled_model.xml",
  "compiled_mujoco_xml_sha256": "{xml_sha}",
  "descriptor_relpath": "scene_descriptor.v1.json",
  "descriptor_sha256": "{desc_sha}",
  "files": [
    {{"bytes": {mesh_bytes}, "relpath": "{mesh_rel}", "sha256": "{mesh_sha}"}},
    {{"bytes": {xml_bytes}, "relpath": "compiled_model.xml", "sha256": "{xml_sha}"}},
    {{"bytes": {desc_bytes}, "relpath": "scene_descriptor.v1.json", "sha256": "{desc_sha}"}}
  ],
  "gobot_commit": "test",
  "gobot_version": "0.9.7",
  "schema_version": {schema_version},
  "source_scene_path": "res://workstation.jscn"
}}
"#,
        allow_f32 = allow_f32,
        precision = precision,
        xml_sha = xml_sha,
        desc_sha = desc_sha,
        mesh_bytes = mesh_json.len(),
        mesh_rel = mesh_rel,
        mesh_sha = mesh_sha,
        xml_bytes = xml_content.len(),
        desc_bytes = descriptor_json.len(),
        schema_version = schema_version,
    );
    let manifest_sha = sha256_hex(manifest_json.as_bytes());
    fs::write(dir.join("manifest.json"), &manifest_json).unwrap();

    let sha_file = format!(
        "{mesh_sha}  {mesh_rel}\n{xml_sha}  compiled_model.xml\n{manifest_sha}  manifest.json\n{desc_sha}  scene_descriptor.v1.json\n"
    );
    fs::write(dir.join("manifest.sha256"), sha_file).unwrap();
}

#[test]
fn load_verified_bundle_queries_and_control_sdk_coexistence() {
    // Native control SDK remains strictly MUJOCO=0 even when `scene-manifest` is enabled.
    let sdk = ControlSdk::connect().expect("control SDK handshake must pass");
    assert!(!sdk.build_info().features.contains(Features::MUJOCO));

    let tmp = TempDirGuard::new("valid");
    write_bundle_fixture(&tmp.path, "f64", false, 1, 2002, 1.0, 1.0);

    let bundle = SceneBundle::load_verified(&tmp.path, VerifyOptions::default())
        .expect("valid f64 bundle should verify");
    assert_eq!(bundle.descriptor().schema_version, 1);
    assert_eq!(bundle.descriptor().provenance.build_real_precision, "f64");
    assert!(!bundle.descriptor().provenance.allow_f32_preview);

    let bot = bundle.find_robot_by_stable_id(1001).expect("find robot by stable_id");
    assert_eq!(bot.identity.name, "DualArmBot");
    assert_eq!(bot.identity.stable_id_source, StableIdentitySource::Authored);

    let (owner, pad) = bundle
        .find_attachment_pad_by_stable_key("left_tool::main_pad")
        .expect("find pad by stable_key");
    assert_eq!(owner.identity.name, "DualArmBot");
    assert_eq!(pad.identity.stable_id, 2001);
    assert!((pad.overload_limits.max_peel_moment_nm - 4.0).abs() < 1e-12);
    assert!((pad.overload_limits.max_total_force_n - 0.0).abs() < 1e-12);
    assert!((pad.overload_limits.max_total_torque_nm - 0.0).abs() < 1e-12);
    assert!((pad.overload_limits.overload_break_time_s - 0.05).abs() < 1e-12);

    // Full u64 precision (> 2^53) preserved for camera stable_id!
    let cam = bundle
        .find_camera_by_stable_id(18446744073709551001u64)
        .expect("find camera by >2^53 stable_id");
    assert_eq!(cam.identity.stable_key, "left_tool::wrist_cam");
    assert_eq!(cam.parent_link_name, "left_mount/palm");
    assert!((cam.intrinsics.fx - 525.0).abs() < 1e-12);

    let wedge = bundle
        .find_loose_collision_shape_by_stable_key("static_wedge")
        .expect("find loose mesh shape");
    let mesh = bundle
        .load_staged_mesh(&wedge.mesh_asset_relpath)
        .expect("load verified staged mesh");
    assert_eq!(mesh.vertices_m.len(), 4);
    assert_eq!(mesh.indices.len(), 12);

    let xml_path = bundle
        .compiled_mujoco_xml_path()
        .expect("re-verify xml sha256")
        .expect("xml present");
    assert!(xml_path.is_file());
}

#[test]
fn fail_closed_on_tamper_precision_schema_path_traversal_and_invalid_geometry() {
    // 1. Tamper 1 byte in scene_descriptor.v1.json -> IntegrityMismatch
    {
        let tmp = TempDirGuard::new("tamper_desc");
        write_bundle_fixture(&tmp.path, "f64", false, 1, 2002, 1.0, 1.0);
        let p = tmp.path.join("scene_descriptor.v1.json");
        let mut content = fs::read_to_string(&p).unwrap();
        content.push(' ');
        fs::write(&p, content).unwrap();
        let err = SceneBundle::load_verified(&tmp.path, VerifyOptions::default()).unwrap_err();
        assert!(matches!(err, SceneManifestError::IntegrityMismatch(_)), "{:?}", err);
    }

    // 2. Tamper 1 byte in compiled_model.xml -> IntegrityMismatch
    {
        let tmp = TempDirGuard::new("tamper_xml");
        write_bundle_fixture(&tmp.path, "f64", false, 1, 2002, 1.0, 1.0);
        let p = tmp.path.join("compiled_model.xml");
        let mut content = fs::read_to_string(&p).unwrap();
        content.push(' ');
        fs::write(&p, content).unwrap();
        let err = SceneBundle::load_verified(&tmp.path, VerifyOptions::default()).unwrap_err();
        assert!(matches!(err, SceneManifestError::IntegrityMismatch(_)), "{:?}", err);
    }

    // 3. Tamper manifest.json without updating manifest.sha256 -> IntegrityMismatch
    {
        let tmp = TempDirGuard::new("tamper_manifest");
        write_bundle_fixture(&tmp.path, "f64", false, 1, 2002, 1.0, 1.0);
        let p = tmp.path.join("manifest.json");
        let mut content = fs::read_to_string(&p).unwrap();
        content.push(' ');
        fs::write(&p, content).unwrap();
        let err = SceneBundle::load_verified(&tmp.path, VerifyOptions::default()).unwrap_err();
        assert!(matches!(err, SceneManifestError::IntegrityMismatch(_)), "{:?}", err);
    }

    // 4. Downgrade to f32 preview -> rejected by default, accepted only when explicitly relaxed
    {
        let tmp = TempDirGuard::new("f32_gate");
        write_bundle_fixture(&tmp.path, "f32", true, 1, 2002, 1.0, 1.0);
        let err = SceneBundle::load_verified(&tmp.path, VerifyOptions::default()).unwrap_err();
        assert!(matches!(err, SceneManifestError::PrecisionMismatch(_)), "{:?}", err);

        let relaxed = VerifyOptions {
            require_double_precision: false,
            verify_sha256: true,
        };
        let bundle = SceneBundle::load_verified(&tmp.path, relaxed).expect("f32 allowed when relaxed");
        assert!(bundle.descriptor().provenance.allow_f32_preview);
    }

    // 5. Unsupported schema_version -> UnsupportedSchemaVersion
    {
        let tmp = TempDirGuard::new("bad_schema");
        write_bundle_fixture(&tmp.path, "f64", false, 99, 2002, 1.0, 1.0);
        let err = SceneBundle::load_verified(&tmp.path, VerifyOptions::default()).unwrap_err();
        assert!(
            matches!(err, SceneManifestError::UnsupportedSchemaVersion { found: 99, expected: 1 }),
            "{:?}",
            err
        );
    }

    // 6. Path traversal in manifest.json -> InvalidPath
    {
        let tmp = TempDirGuard::new("path_traversal");
        write_bundle_fixture(&tmp.path, "f64", false, 1, 2002, 1.0, 1.0);
        let p = tmp.path.join("manifest.json");
        let text = fs::read_to_string(&p)
            .unwrap()
            .replace("compiled_model.xml", "../compiled_model.xml");
        fs::write(&p, text).unwrap();
        let err = SceneBundle::load_verified(&tmp.path, VerifyOptions::default()).unwrap_err();
        assert!(matches!(err, SceneManifestError::InvalidPath(_)), "{:?}", err);
    }

    // 7. Non-unit quaternion -> ValidationError
    {
        let tmp = TempDirGuard::new("bad_quat");
        write_bundle_fixture(&tmp.path, "f64", false, 1, 2002, 2.0, 1.0);
        let err = SceneBundle::load_verified(&tmp.path, VerifyOptions::default()).unwrap_err();
        assert!(matches!(err, SceneManifestError::ValidationError(_)), "{:?}", err);
    }

    // 8. Non-SO(3) camera extrinsics (det = -1 reflection) -> ValidationError
    {
        let tmp = TempDirGuard::new("bad_so3");
        write_bundle_fixture(&tmp.path, "f64", false, 1, 2002, 1.0, -1.0);
        let err = SceneBundle::load_verified(&tmp.path, VerifyOptions::default()).unwrap_err();
        assert!(matches!(err, SceneManifestError::ValidationError(_)), "{:?}", err);
    }

    // 9. Duplicate stable_id across two pads -> ValidationError
    {
        let tmp = TempDirGuard::new("dup_id");
        write_bundle_fixture(&tmp.path, "f64", false, 1, 2001, 1.0, 1.0);
        let err = SceneBundle::load_verified(&tmp.path, VerifyOptions::default()).unwrap_err();
        assert!(matches!(err, SceneManifestError::ValidationError(_)), "{:?}", err);
    }

    // 10. Unsupported multi-DOF / non-scalar joint_type in initial_state.joints -> ValidationError
    for bad_jtype in ["ball", "planar", "floating", "fixed"] {
        let tmp = TempDirGuard::new(&format!("bad_init_jtype_{}", bad_jtype));
        write_bundle_fixture(&tmp.path, "f64", false, 1, 2002, 1.0, 1.0);
        let desc_path = tmp.path.join("scene_descriptor.v1.json");
        let tampered_desc = fs::read_to_string(&desc_path)
            .unwrap()
            .replace(
                "\"joint_type\": \"revolute\"",
                &format!("\"joint_type\": \"{}\"", bad_jtype),
            );
        fs::write(&desc_path, &tampered_desc).unwrap();
        let err = SceneBundle::load_verified(
            &tmp.path,
            VerifyOptions {
                require_double_precision: true,
                verify_sha256: false,
            },
        )
        .unwrap_err();
        assert!(
            matches!(err, SceneManifestError::ValidationError(ref m) if m.contains(bad_jtype)),
            "expected ValidationError for initial_state joint_type={}, got {:?}",
            bad_jtype,
            err
        );
    }

    // 11. Unsupported multi-DOF joint_type ("ball" / "planar") in robots[].joints[] -> ValidationError
    for bad_jtype in ["ball", "planar"] {
        let tmp = TempDirGuard::new(&format!("bad_robot_jtype_{}", bad_jtype));
        write_bundle_fixture(&tmp.path, "f64", false, 1, 2002, 1.0, 1.0);
        let desc_path = tmp.path.join("scene_descriptor.v1.json");
        let ball_joint_json = format!(
            r#"{{
          "actuator": {{
            "affine_control_gain": 0.0,
            "affine_enabled": false,
            "affine_force_offset": 0.0,
            "affine_inherit_range": 0.0,
            "affine_position_gain": 0.0,
            "affine_velocity_gain": 0.0,
            "command_deadband": 0.0,
            "command_delay_steps": 0,
            "command_slew_rate": 0.0,
            "control_lower_limit": 0.0,
            "control_upper_limit": 0.0,
            "damping": 0.0,
            "drive_mode": "passive",
            "force_lower_limit": 0.0,
            "force_upper_limit": 0.0,
            "gear": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "initial_target_effort": 0.0,
            "initial_target_position": 0.0,
            "initial_target_velocity": 0.0,
            "motor_stall_effort": 0.0,
            "motor_velocity_limit": 0.0,
            "stiffness": 0.0,
            "strength_scale": 1.0
          }},
          "axis": [0.0, 0.0, 1.0],
          "child_link": "child",
          "dynamics": {{"armature": 0.0, "damping": 0.0, "friction_loss": 0.0}},
          "joint_type": "{bad_jtype}",
          "limits": {{
            "compliance": 0.0,
            "damping": 0.0,
            "damping_ratio": 1.0,
            "effort": 0.0,
            "impedance": [0.9, 0.95, 0.001, 0.5, 2.0],
            "lower": 0.0,
            "stiffness": 0.0,
            "upper": 0.0,
            "velocity": 0.0
          }},
          "local_pose": {{"position_m": [0.0, 0.0, 0.0], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}},
          "mimic": null,
          "name": "unsupported_joint",
          "parent_link": "base",
          "persistent_groups": [],
          "scene_path": "/Workstation/DualArmBot/unsupported_joint",
          "semantic_label": "",
          "stable_id": 9999,
          "stable_id_source": "authored",
          "stable_key": "unsupported_joint",
          "state_separation": {{
            "authored_initial_position": 0.0,
            "has_authored_initial_position": false,
            "initial_position": 0.0,
            "initial_velocity": 0.0,
            "reference_position": 0.0
          }},
          "world_pose": {{"position_m": [0.0, 0.0, 0.0], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}}
        }}"#,
            bad_jtype = bad_jtype
        );
        let tampered_desc = fs::read_to_string(&desc_path)
            .unwrap()
            .replace("\"joints\": [],", &format!("\"joints\": [{}],", ball_joint_json));
        fs::write(&desc_path, &tampered_desc).unwrap();
        let err = SceneBundle::load_verified(
            &tmp.path,
            VerifyOptions {
                require_double_precision: true,
                verify_sha256: false,
            },
        )
        .unwrap_err();
        assert!(
            matches!(err, SceneManifestError::ValidationError(ref m) if m.contains(bad_jtype)),
            "expected ValidationError for robots[].joints[] joint_type={}, got {:?}",
            bad_jtype,
            err
        );
    }
}

#[test]
fn attachment_pad_optional_total_limits_parse_and_reject_negative() {
    let tmp = TempDirGuard::new("pad_total_limits");
    write_bundle_fixture(&tmp.path, "f64", false, 1, 2002, 1.0, 1.0);
    let desc_path = tmp.path.join("scene_descriptor.v1.json");
    let orig = fs::read_to_string(&desc_path).unwrap();

    // Explicit non-negative total limits parse accurately.
    let with_totals = orig.replace(
        "\"max_peel_moment_nm\": 4.0,",
        "\"max_peel_moment_nm\": 4.0,\n            \"max_total_force_n\": 80.0,\n            \"max_total_torque_nm\": 4.25,",
    );
    fs::write(&desc_path, &with_totals).unwrap();
    let bundle = SceneBundle::load_verified(
        &tmp.path,
        VerifyOptions {
            require_double_precision: true,
            verify_sha256: false,
        },
    )
    .expect("valid optional total limits must parse");
    let (_, pad) = bundle
        .find_attachment_pad_by_stable_key("left_tool::main_pad")
        .unwrap();
    assert!((pad.overload_limits.max_total_force_n - 80.0).abs() < 1e-12);
    assert!((pad.overload_limits.max_total_torque_nm - 4.25).abs() < 1e-12);

    // Negative optional total limits MUST be rejected fail-closed.
    for bad_field in [
        "\"max_total_force_n\": -1.0,",
        "\"max_total_torque_nm\": -0.5,",
    ] {
        let bad_desc = orig.replace(
            "\"max_peel_moment_nm\": 4.0,",
            &format!("\"max_peel_moment_nm\": 4.0,\n            {}", bad_field),
        );
        fs::write(&desc_path, &bad_desc).unwrap();
        let err = SceneBundle::load_verified(
            &tmp.path,
            VerifyOptions {
                require_double_precision: true,
                verify_sha256: false,
            },
        )
        .unwrap_err();
        assert!(
            matches!(err, SceneManifestError::ValidationError(_)),
            "expected ValidationError for {}, got {:?}",
            bad_field,
            err
        );
    }
}

#[test]
fn optional_live_exported_bundle_verification() {
    let Some(bundle_path) = common::resolve_live_scene_bundle_path() else {
        return;
    };
    let bundle = SceneBundle::load_verified(&bundle_path, VerifyOptions::default())
        .expect("live exported f64 bundle must pass strict verification");
    assert_eq!(bundle.descriptor().schema_version, 1);
    assert_eq!(bundle.descriptor().provenance.build_real_precision, "f64");
    assert!(!bundle.descriptor().provenance.allow_f32_preview);
    assert!(!bundle.descriptor().robots.is_empty());
    if bundle.descriptor().compiled_physics_artifact.is_some() {
        let xml = bundle
            .compiled_mujoco_xml_path()
            .expect("verify xml")
            .expect("xml path");
        assert!(xml.is_file());
    }
}

#[test]
fn sensor_extensions_loose_sensors_and_required_features_gate() {
    let tmp = TempDirGuard::new("sensor_v1_ext");
    write_bundle_fixture(&tmp.path, "f64", false, 1, 2002, 1.0, 1.0);
    let desc_path = tmp.path.join("scene_descriptor.v1.json");
    let manifest_path = tmp.path.join("manifest.json");
    let orig_desc = fs::read_to_string(&desc_path).unwrap();
    let orig_manifest = fs::read_to_string(&manifest_path).unwrap();

    // 1. Valid optional sensor_noise_model_v1 + loose_sensors_v1 + required_features parses cleanly.
    let valid_desc = orig_desc
        .replace(
            "\"source_scene_path\": \"res://workstation.jscn\",",
            "\"required_features\": [\"loose_sensors_v1\", \"sensor_noise_model_v1\", \"sensor_raycast_v1\"],\n    \"source_scene_path\": \"res://workstation.jscn\",",
        )
        .replace(
            "\"terrains\": []",
            "\"loose_sensors\": [{\n      \"channel_names\": [\"distance_0\"],\n      \"enabled\": true,\n      \"has_noise_model\": true,\n      \"link_name\": \"\",\n      \"local_pose\": {\"position_m\": [0.0, 0.0, 1.0], \"quaternion_wxyz\": [1.0, 0.0, 0.0, 0.0]},\n      \"name\": \"world_ray\",\n      \"noise_model\": {\n        \"bias_mean\": 0.01,\n        \"bias_stddev\": 0.002,\n        \"clip_max\": 5.0,\n        \"clip_min\": null,\n        \"quantization_step\": 0.001,\n        \"random_walk_stddev\": 0.0005,\n        \"seed_offset\": 42,\n        \"white_noise_stddev\": 0.005\n      },\n      \"noise_stddev\": 0.005,\n      \"persistent_groups\": [],\n      \"raycast\": {\n        \"grid_resolution_m\": 0.1,\n        \"grid_size_m\": [1.0, 1.0],\n        \"max_distance_m\": 4.0,\n        \"pattern_mode\": \"custom\",\n        \"ray_alignment\": \"world\",\n        \"ray_direction\": [0.0, 0.0, -1.0],\n        \"ray_direction_world_space\": true,\n        \"reduction_mode\": \"none\",\n        \"sample_offsets_m\": [[0.0, 0.0, 0.0]]\n      },\n      \"scene_path\": \"/Workstation/world_ray\",\n      \"semantic_label\": \"\",\n      \"sensor_period_s\": 0.02,\n      \"stable_id\": 9901,\n      \"stable_id_source\": \"authored\",\n      \"stable_key\": \"world_ray_key\",\n      \"type\": \"raycast\",\n      \"world_pose\": {\"position_m\": [0.0, 0.0, 1.0], \"quaternion_wxyz\": [1.0, 0.0, 0.0, 0.0]}\n    }],\n  \"terrains\": []",
        );
    let valid_manifest = orig_manifest.replace(
        "\"schema_version\": 1,",
        "\"required_features\": [\"loose_sensors_v1\", \"sensor_noise_model_v1\", \"sensor_raycast_v1\"],\n  \"schema_version\": 1,",
    );
    fs::write(&desc_path, &valid_desc).unwrap();
    fs::write(&manifest_path, &valid_manifest).unwrap();

    let bundle = SceneBundle::load_verified(
        &tmp.path,
        VerifyOptions {
            require_double_precision: true,
            verify_sha256: false,
        },
    )
    .expect("valid v1 sensor extensions + required_features must pass");
    assert_eq!(bundle.descriptor().loose_sensors.len(), 1);
    let ls = &bundle.descriptor().loose_sensors[0];
    assert_eq!(ls.channel_names, vec!["distance_0"]);
    assert_eq!(ls.noise_model.as_ref().unwrap().seed_offset, 42);
    assert_eq!(ls.noise_model.as_ref().unwrap().clip_min, None);
    assert_eq!(ls.noise_model.as_ref().unwrap().clip_max, Some(5.0));
    assert_eq!(ls.raycast.as_ref().unwrap().max_distance_m, 4.0);

    // 2. Unknown required_features token MUST fail closed.
    let future_manifest = orig_manifest.replace(
        "\"schema_version\": 1,",
        "\"required_features\": [\"sensor_lidar_v2\"],\n  \"schema_version\": 1,",
    );
    fs::write(&manifest_path, &future_manifest).unwrap();
    let err = SceneBundle::load_verified(
        &tmp.path,
        VerifyOptions {
            require_double_precision: true,
            verify_sha256: false,
        },
    )
    .unwrap_err();
    assert!(matches!(err, SceneManifestError::ValidationError(ref m) if m.contains("sensor_lidar_v2")));

    // 3. Manifest vs descriptor required_features disagreement MUST fail closed.
    fs::write(&manifest_path, &orig_manifest).unwrap();
    let err = SceneBundle::load_verified(
        &tmp.path,
        VerifyOptions {
            require_double_precision: true,
            verify_sha256: false,
        },
    )
    .unwrap_err();
    assert!(matches!(err, SceneManifestError::ValidationError(ref m) if m.contains("required_features")));

    // 4. Stripping required_features from BOTH manifest and descriptor while retaining loose_sensors MUST fail closed.
    let stripped_desc = valid_desc.replace(
        "\"required_features\": [\"loose_sensors_v1\", \"sensor_noise_model_v1\", \"sensor_raycast_v1\"],\n    ",
        "",
    );
    fs::write(&desc_path, &stripped_desc).unwrap();
    fs::write(&manifest_path, &orig_manifest).unwrap();
    let err = SceneBundle::load_verified(
        &tmp.path,
        VerifyOptions {
            require_double_precision: true,
            verify_sha256: false,
        },
    )
    .unwrap_err();
    assert!(matches!(err, SceneManifestError::ValidationError(ref m) if m.contains("required_features")));
}
