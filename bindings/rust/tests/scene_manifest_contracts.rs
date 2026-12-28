#![cfg(feature = "scene-manifest")]

mod common;

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use gobot::scene_manifest::{
    sha256_hex, AttachmentPadRequirement, CameraRequirement, ContractViolationKind, EntityKind,
    EntityRequirement, GroupRequirement, JointRequirement, RobotRequirement, ScalarBounds,
    SceneBundle, SceneContract, SceneManifestError, SemanticLabelRequirement, VerifyOptions,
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
            "gobot_rust_scene_contracts_{}_{}_{}",
            tag,
            std::process::id(),
            id
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

struct FixtureOptions<'a> {
    precision: &'a str,
    allow_f32: bool,
    include_s44a_provenance: bool,
    include_compiled_artifact: bool,
    extra_provenance_field: &'a str,
    fallback_joint_source: &'a str,
}

impl Default for FixtureOptions<'static> {
    fn default() -> Self {
        Self {
            precision: "f64",
            allow_f32: false,
            include_s44a_provenance: true,
            include_compiled_artifact: true,
            extra_provenance_field: "",
            fallback_joint_source: "authored",
        }
    }
}

fn write_rich_bundle_fixture(dir: &Path, opts: &FixtureOptions<'_>) {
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

    let xml_content = "<mujoco model=\"rich_cell\"><worldbody/></mujoco>\n";
    let xml_sha = sha256_hex(xml_content.as_bytes());
    if opts.include_compiled_artifact {
        fs::write(dir.join("compiled_model.xml"), xml_content).unwrap();
    }

    let res_sha = sha256_hex(b"dummy_mesh_source_bytes");
    let s44a_prov = if opts.include_s44a_provenance {
        format!(
            r#"
    "referenced_resources": [
      {{"bytes": 23, "path": "res://meshes/palm.stl", "sha256": "{res_sha}", "type": "mesh"}}
    ],
    "scene_instances": [
      {{
        "name": "tool_a",
        "parent_scene_path": "/Cell/ManipulatorA/flange_a",
        "scene_path": "/Cell/ManipulatorA/flange_a/tool_a",
        "source_scene_path": "res://tools/vacuum_tool.jscn",
        "stable_id": 7001,
        "stable_id_source": "authored",
        "stable_key": "tool_a"
      }}
    ],"#
        )
    } else {
        String::new()
    };

    let compiled_artifact_json = if opts.include_compiled_artifact {
        format!(
            r#"{{
    "backend": "mujoco_cpu",
    "content_digest": "fnv1a64:0123456789abcdef",
    "controls": [
      {{"index": 0, "joint": "arm_joint_1", "mode": "position", "name": "act_arm_1", "robot": "ManipulatorA"}},
      {{"index": 1, "joint": "shared_joint", "mode": "velocity", "name": "act_aux_1", "robot": "AuxRobotB"}}
    ],
    "dimensions": {{"nbody": 7, "ngeom": 5, "nhfield": 0, "njoint": 4, "nq": 16, "nsensor": 1, "nu": 2, "nv": 14}},
    "dynamic_connect_slot_count": 1,
    "dynamic_weld_slot_count": 2,
    "robots": [
      {{"body_names": ["r0_base", "r0_flange_a"], "control_indices": [0], "joint_names": ["r0_arm_joint_1"], "name": "ManipulatorA", "runtime_prefix": "r0_"}},
      {{"body_names": ["r1_base", "r1_tip"], "control_indices": [1], "joint_names": ["r1_shared_joint"], "name": "AuxRobotB", "runtime_prefix": "r1_"}}
    ],
    "schema_version": 3,
    "xml_relpath": "compiled_model.xml",
    "xml_sha256": "{xml_sha}"
  }}"#
        )
    } else {
        "null".to_string()
    };

    let descriptor_json = format!(
        r#"{{
  "cameras": [
    {{
      "extrinsics": {{
        "optical_frame": "opencv",
        "world_from_camera_gl": [1.0, 0.0, 0.0, 0.1, 0.0, 1.0, 0.0, 0.2, 0.0, 0.0, 1.0, 0.5, 0.0, 0.0, 0.0, 1.0],
        "world_from_opencv": [1.0, 0.0, 0.0, 0.1, 0.0, -1.0, 0.0, 0.2, 0.0, 0.0, -1.0, 0.5, 0.0, 0.0, 0.0, 1.0],
        "world_from_optical": [1.0, 0.0, 0.0, 0.1, 0.0, -1.0, 0.0, 0.2, 0.0, 0.0, -1.0, 0.5, 0.0, 0.0, 0.0, 1.0],
        "world_position_m": [0.1, 0.2, 0.5]
      }},
      "frame_id": "wrist_cam_optical",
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
        "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]
      }},
      "name": "tool_a/wrist_cam",
      "parent_link_name": "flange_a",
      "parent_robot_name": "ManipulatorA",
      "persistent_groups": ["observation_cameras", "wrist_cameras"],
      "scene_path": "/Cell/ManipulatorA/flange_a/tool_a/wrist_cam",
      "semantic_label": "wrist_rgb",
      "stable_id": 18446744073709551001,
      "stable_id_source": "instance_scoped",
      "stable_key": "tool_a::wrist_cam",
      "stereo_baseline_m": 0.0,
      "world_pose": {{
        "position_m": [0.1, 0.2, 0.5],
        "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]
      }}
    }},
    {{
      "extrinsics": {{
        "optical_frame": "opencv",
        "world_from_camera_gl": [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.6, 0.0, 0.0, 0.0, 1.0],
        "world_from_opencv": [1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 1.6, 0.0, 0.0, 0.0, 1.0],
        "world_from_optical": [1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 1.6, 0.0, 0.0, 0.0, 1.0],
        "world_position_m": [0.0, 0.0, 1.6]
      }},
      "frame_id": "overhead_stereo_optical",
      "intrinsics": {{
        "cx": 639.5,
        "cy": 359.5,
        "fov_y_deg": 60.0,
        "fx": 700.0,
        "fy": 700.0,
        "height": 720,
        "intrinsics_mode": "pinhole",
        "optical_frame": "opencv",
        "width": 1280,
        "z_far": 25.0,
        "z_near": 0.05
      }},
      "local_pose_in_parent_link": null,
      "name": "overhead_stereo",
      "parent_link_name": "",
      "parent_robot_name": "",
      "persistent_groups": ["observation_cameras"],
      "scene_path": "/Cell/overhead_stereo",
      "semantic_label": "scene_stereo",
      "stable_id": 3002,
      "stable_id_source": "authored",
      "stable_key": "overhead_stereo",
      "stereo_baseline_m": 0.12,
      "world_pose": {{
        "position_m": [0.0, 0.0, 1.6],
        "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]
      }}
    }}
  ],
  "compiled_physics_artifact": {compiled_artifact_json},
  "conventions": {{
    "first_step_control_contract": "sync_before_first_step",
    "quaternion_order": "wxyz",
    "units": "si_metric",
    "up_axis": "z"
  }},
  "diagnostics": [],
  "initial_state": {{
    "actuators": [
      {{"actuator_name": "act_arm_1", "control_index": 0, "initial_ctrl": 0.45, "joint_name": "arm_joint_1", "mode": "position", "robot_name": "ManipulatorA"}},
      {{"actuator_name": "act_aux_1", "control_index": 1, "initial_ctrl": 0.0, "joint_name": "shared_joint", "mode": "velocity", "robot_name": "AuxRobotB"}}
    ],
    "first_step_control_contract": "sync_before_first_step",
    "floating_bases": [
      {{
        "angular_velocity_world_radps": [0.0, 0.0, 0.0],
        "joint_name": "free_joint",
        "linear_velocity_world_mps": [0.0, 0.0, 0.0],
        "link_name": "PayloadBox1",
        "position_m": [0.6, 0.0, 0.8],
        "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
        "robot_name": "PayloadBox1",
        "runtime_joint_name": "p0_free_joint",
        "stable_id": 5001,
        "standalone_rigid_body": true
      }}
    ],
    "joints": [
      {{
        "drive_mode": "position",
        "initial_position": 0.45,
        "initial_target_effort": 0.0,
        "initial_target_position": 0.45,
        "initial_target_velocity": 0.0,
        "initial_velocity": 0.0,
        "joint_name": "arm_joint_1",
        "joint_type": "revolute",
        "reference_position": 0.0,
        "robot_name": "ManipulatorA",
        "runtime_joint_name": "r0_arm_joint_1",
        "stable_id": 1201
      }},
      {{
        "drive_mode": "velocity",
        "initial_position": 0.0,
        "initial_target_effort": 0.0,
        "initial_target_position": 0.0,
        "initial_target_velocity": 0.0,
        "initial_velocity": 0.0,
        "joint_name": "shared_joint",
        "joint_type": "continuous",
        "reference_position": 0.0,
        "robot_name": "AuxRobotB",
        "runtime_joint_name": "r1_shared_joint",
        "stable_id": 2201
      }}
    ]
  }},
  "loose_collision_shapes": [
    {{
      "box_size_m": [1.0, 0.8, 0.04],
      "collision_layer": 1,
      "collision_mask": 1,
      "contact_offset_m": 0.0,
      "convex": true,
      "disabled": false,
      "height_m": 0.0,
      "local_pose": {{"position_m": [0.6, 0.0, 0.72], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}},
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
      "name": "SupportDeck",
      "persistent_groups": ["support_surfaces"],
      "radius_m": 0.0,
      "rest_offset_m": 0.0,
      "scene_path": "/Cell/SupportDeck",
      "semantic_label": "support_surface",
      "stable_id": 6001,
      "stable_id_source": "authored",
      "stable_key": "support_deck",
      "type": "mesh",
      "world_pose": {{"position_m": [0.6, 0.0, 0.72], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}}
    }}
  ],
  "physics_settings": {{
    "default_joint_gains": {{"damping": 10.0, "effort_limit": 0.0, "stiffness": 100.0, "velocity_limit": 0.0}},
    "dynamic_attachment_pool": {{
      "connect_slot_capacity": 1,
      "mode": "auto",
      "resolved_connect_slots": 1,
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
    "source_scene_path": "/Cell/PhysicsSettings"
  }},
  "provenance": {{
    "allow_f32_preview": {allow_f32},
    "build_real_precision": "{precision}",
    "gobot_commit": "test",
    "gobot_version": "0.9.7",{s44a_prov}{extra_prov}
    "referenced_scenes": [{{"path": "res://tools/vacuum_tool.jscn", "sha256": "{res_sha}"}}],
    "schema_version": 1,
    "source_scene_path": "res://cell.jscn",
    "staged_assets": [{{"bytes": {mesh_bytes}, "relpath": "{mesh_rel}", "sha256": "{mesh_sha}"}}]
  }},
  "robots": [
    {{
      "attachment_pads": [
        {{
          "compliance": {{"solimp": [0.95, 0.99, 0.001, 0.5, 2.0], "solref": [0.006, 1.0], "torquescale": 1.0}},
          "constraint_type": "weld",
          "contact_point_offsets_m": [[-0.02, 0.0, 0.0], [0.02, 0.0, 0.0]],
          "enabled": true,
          "engagement_distance_m": 0.015,
          "host_link_name": "flange_a",
          "local_pose": {{"position_m": [0.0, 0.0, -0.05], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}},
          "max_alignment_angle_deg": 15.0,
          "mechanism": "vacuum",
          "min_engaged_points": 2,
          "name": "tool_a/pad",
          "overload_limits": {{
            "max_normal_tension_n": 80.0,
            "max_peel_moment_nm": 4.0,
            "max_tangential_shear_n": 40.0,
            "max_twist_moment_nm": 4.0,
            "overload_break_time_s": 0.05
          }},
          "pad_normal_local": [0.0, 0.0, -1.0],
          "pad_radius_m": 0.035,
          "persistent_groups": ["active_pads"],
          "scene_path": "/Cell/ManipulatorA/flange_a/tool_a/pad",
          "semantic_label": "vacuum_pad",
          "stable_id": 1401,
          "stable_id_source": "instance_scoped",
          "stable_key": "tool_a::pad",
          "world_pose": {{"position_m": [0.3, 0.1, 0.5], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}}
        }}
      ],
      "collision_exclusions": [["base_link", "flange_a"]],
      "joints": [
        {{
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
            "control_lower_limit": -3.14,
            "control_upper_limit": 3.14,
            "damping": 20.0,
            "drive_mode": "position",
            "force_lower_limit": -50.0,
            "force_upper_limit": 50.0,
            "gear": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "initial_target_effort": 0.0,
            "initial_target_position": 0.45,
            "initial_target_velocity": 0.0,
            "motor_stall_effort": 0.0,
            "motor_velocity_limit": 0.0,
            "stiffness": 200.0,
            "strength_scale": 1.0
          }},
          "axis": [0.0, 0.0, 1.0],
          "child_link": "flange_a",
          "dynamics": {{"armature": 0.01, "damping": 0.2, "friction_loss": 0.0}},
          "joint_type": "revolute",
          "limits": {{
            "compliance": 0.0,
            "damping": 0.0,
            "damping_ratio": 1.0,
            "effort": 50.0,
            "impedance": [0.9, 0.95, 0.001, 0.5, 2.0],
            "lower": -3.14,
            "stiffness": 0.0,
            "upper": 3.14,
            "velocity": 2.0
          }},
          "local_pose": {{"position_m": [0.0, 0.0, 0.2], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}},
          "mimic": null,
          "name": "arm_joint_1",
          "parent_link": "base_link",
          "persistent_groups": ["controlled_joints"],
          "scene_path": "/Cell/ManipulatorA/arm_joint_1",
          "semantic_label": "arm_axis",
          "stable_id": 1201,
          "stable_id_source": "{fallback_joint_source}",
          "stable_key": "manip_a::arm_joint_1",
          "state_separation": {{
            "authored_initial_position": 0.45,
            "has_authored_initial_position": true,
            "initial_position": 0.45,
            "initial_velocity": 0.0,
            "reference_position": 0.0
          }},
          "world_pose": {{"position_m": [0.0, 0.0, 0.2], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}}
        }},
        {{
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
          "child_link": "flange_a",
          "dynamics": {{"armature": 0.0, "damping": 0.0, "friction_loss": 0.0}},
          "joint_type": "fixed",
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
          "name": "shared_joint",
          "parent_link": "base_link",
          "persistent_groups": [],
          "scene_path": "/Cell/ManipulatorA/shared_joint",
          "semantic_label": "",
          "stable_id": 1202,
          "stable_id_source": "authored",
          "stable_key": "manip_a::shared_joint",
          "state_separation": {{
            "authored_initial_position": 0.0,
            "has_authored_initial_position": false,
            "initial_position": 0.0,
            "initial_velocity": 0.0,
            "reference_position": 0.0
          }},
          "world_pose": {{"position_m": [0.0, 0.0, 0.0], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}}
        }}
      ],
      "links": [
        {{
          "collision_shapes": [
            {{
              "box_size_m": [0.3, 0.3, 0.2],
              "collision_layer": 1,
              "collision_mask": 1,
              "contact_offset_m": 0.0,
              "convex": true,
              "disabled": false,
              "height_m": 0.0,
              "local_pose": {{"position_m": [0.0, 0.0, 0.1], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}},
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
              "mesh_asset_relpath": "",
              "mesh_asset_sha256": "",
              "mesh_index_count": 0,
              "mesh_vertex_count": 0,
              "name": "base_box",
              "persistent_groups": ["robot_colliders"],
              "radius_m": 0.0,
              "rest_offset_m": 0.0,
              "scene_path": "/Cell/ManipulatorA/base_link/base_box",
              "semantic_label": "base_collider",
              "stable_id": 1151,
              "stable_id_source": "authored",
              "stable_key": "manip_a::base_box",
              "type": "box",
              "world_pose": {{"position_m": [0.0, 0.0, 0.1], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}}
            }}
          ],
          "inertial": {{
            "com_m": [0.0, 0.0, 0.1],
            "diagonal": [0.1, 0.1, 0.1],
            "gravity_compensation": 0.0,
            "has_inertial": true,
            "inertia_quat_wxyz": [1.0, 0.0, 0.0, 0.0],
            "mass_kg": 10.0,
            "off_diagonal": [0.0, 0.0, 0.0]
          }},
          "initial_angular_velocity_world_radps": [0.0, 0.0, 0.0],
          "initial_linear_velocity_world_mps": [0.0, 0.0, 0.0],
          "local_pose": {{"position_m": [0.0, 0.0, 0.0], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}},
          "name": "base_link",
          "persistent_groups": ["robot_bases"],
          "role": "physical",
          "scene_path": "/Cell/ManipulatorA/base_link",
          "semantic_label": "robot_base",
          "stable_id": 1101,
          "stable_id_source": "authored",
          "stable_key": "manip_a::base_link",
          "world_pose": {{"position_m": [0.0, 0.0, 0.0], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}}
        }},
        {{
          "collision_shapes": [],
          "inertial": {{
            "com_m": [0.0, 0.0, 0.0],
            "diagonal": [0.02, 0.02, 0.02],
            "gravity_compensation": 0.0,
            "has_inertial": true,
            "inertia_quat_wxyz": [1.0, 0.0, 0.0, 0.0],
            "mass_kg": 1.5,
            "off_diagonal": [0.0, 0.0, 0.0]
          }},
          "initial_angular_velocity_world_radps": [0.0, 0.0, 0.0],
          "initial_linear_velocity_world_mps": [0.0, 0.0, 0.0],
          "local_pose": {{"position_m": [0.3, 0.1, 0.55], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}},
          "name": "flange_a",
          "persistent_groups": ["tool_flanges"],
          "role": "physical",
          "scene_path": "/Cell/ManipulatorA/flange_a",
          "semantic_label": "end_effector_flange",
          "stable_id": 1102,
          "stable_id_source": "authored",
          "stable_key": "manip_a::flange_a",
          "world_pose": {{"position_m": [0.3, 0.1, 0.55], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}}
        }}
      ],
      "name": "ManipulatorA",
      "persistent_groups": ["manipulators"],
      "scene_path": "/Cell/ManipulatorA",
      "semantic_label": "primary_robot",
      "sensors": [
        {{
          "enabled": true,
          "has_noise_model": false,
          "link_name": "flange_a",
          "local_pose": {{"position_m": [0.0, 0.0, 0.0], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}},
          "name": "ft_sensor_a",
          "noise_stddev": 0.0,
          "persistent_groups": ["wrist_sensors"],
          "scene_path": "/Cell/ManipulatorA/flange_a/ft_sensor_a",
          "semantic_label": "force_torque",
          "sensor_period_s": 0.002,
          "stable_id": 1501,
          "stable_id_source": "authored",
          "stable_key": "manip_a::ft_sensor",
          "type": "force_torque",
          "world_pose": {{"position_m": [0.3, 0.1, 0.55], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}}
        }}
      ],
      "source_scene_path": "res://robots/manipulator_a.jscn",
      "stable_id": 1001,
      "stable_id_source": "authored",
      "stable_key": "manipulator_a",
      "standalone_rigid_body": false,
      "world_pose": {{"position_m": [0.0, 0.0, 0.0], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}}
    }},
    {{
      "attachment_pads": [],
      "collision_exclusions": [],
      "joints": [
        {{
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
            "control_lower_limit": -5.0,
            "control_upper_limit": 5.0,
            "damping": 5.0,
            "drive_mode": "velocity",
            "force_lower_limit": -20.0,
            "force_upper_limit": 20.0,
            "gear": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "initial_target_effort": 0.0,
            "initial_target_position": 0.0,
            "initial_target_velocity": 0.0,
            "motor_stall_effort": 0.0,
            "motor_velocity_limit": 0.0,
            "stiffness": 0.0,
            "strength_scale": 1.0
          }},
          "axis": [0.0, 1.0, 0.0],
          "child_link": "tip",
          "dynamics": {{"armature": 0.0, "damping": 0.1, "friction_loss": 0.0}},
          "joint_type": "continuous",
          "limits": {{
            "compliance": 0.0,
            "damping": 0.0,
            "damping_ratio": 1.0,
            "effort": 20.0,
            "impedance": [0.9, 0.95, 0.001, 0.5, 2.0],
            "lower": 0.0,
            "stiffness": 0.0,
            "upper": 0.0,
            "velocity": 5.0
          }},
          "local_pose": {{"position_m": [0.0, 0.0, 0.1], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}},
          "mimic": null,
          "name": "shared_joint",
          "parent_link": "base_link",
          "persistent_groups": ["controlled_joints"],
          "scene_path": "/Cell/AuxRobotB/shared_joint",
          "semantic_label": "conveyor_axis",
          "stable_id": 2201,
          "stable_id_source": "authored",
          "stable_key": "aux_b::shared_joint",
          "state_separation": {{
            "authored_initial_position": 0.0,
            "has_authored_initial_position": false,
            "initial_position": 0.0,
            "initial_velocity": 0.0,
            "reference_position": 0.0
          }},
          "world_pose": {{"position_m": [1.0, 0.0, 0.1], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}}
        }}
      ],
      "links": [
        {{
          "collision_shapes": [],
          "inertial": {{
            "com_m": [0.0, 0.0, 0.0],
            "diagonal": [0.05, 0.05, 0.05],
            "gravity_compensation": 0.0,
            "has_inertial": true,
            "inertia_quat_wxyz": [1.0, 0.0, 0.0, 0.0],
            "mass_kg": 4.0,
            "off_diagonal": [0.0, 0.0, 0.0]
          }},
          "initial_angular_velocity_world_radps": [0.0, 0.0, 0.0],
          "initial_linear_velocity_world_mps": [0.0, 0.0, 0.0],
          "local_pose": {{"position_m": [0.0, 0.0, 0.0], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}},
          "name": "base_link",
          "persistent_groups": ["robot_bases"],
          "role": "physical",
          "scene_path": "/Cell/AuxRobotB/base_link",
          "semantic_label": "robot_base",
          "stable_id": 2101,
          "stable_id_source": "authored",
          "stable_key": "aux_b::base_link",
          "world_pose": {{"position_m": [1.0, 0.0, 0.0], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}}
        }},
        {{
          "collision_shapes": [],
          "inertial": {{
            "com_m": [0.0, 0.0, 0.0],
            "diagonal": [0.01, 0.01, 0.01],
            "gravity_compensation": 0.0,
            "has_inertial": true,
            "inertia_quat_wxyz": [1.0, 0.0, 0.0, 0.0],
            "mass_kg": 0.5,
            "off_diagonal": [0.0, 0.0, 0.0]
          }},
          "initial_angular_velocity_world_radps": [0.0, 0.0, 0.0],
          "initial_linear_velocity_world_mps": [0.0, 0.0, 0.0],
          "local_pose": {{"position_m": [0.0, 0.0, 0.1], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}},
          "name": "tip",
          "persistent_groups": [],
          "role": "physical",
          "scene_path": "/Cell/AuxRobotB/tip",
          "semantic_label": "",
          "stable_id": 2102,
          "stable_id_source": "authored",
          "stable_key": "aux_b::tip",
          "world_pose": {{"position_m": [1.0, 0.0, 0.1], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}}
        }}
      ],
      "name": "AuxRobotB",
      "persistent_groups": ["manipulators"],
      "scene_path": "/Cell/AuxRobotB",
      "semantic_label": "aux_robot",
      "sensors": [],
      "source_scene_path": "",
      "stable_id": 2001,
      "stable_id_source": "authored",
      "stable_key": "aux_robot_b",
      "standalone_rigid_body": false,
      "world_pose": {{"position_m": [1.0, 0.0, 0.0], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}}
    }},
    {{
      "attachment_pads": [],
      "collision_exclusions": [],
      "joints": [],
      "links": [
        {{
          "collision_shapes": [
            {{
              "box_size_m": [0.25, 0.25, 0.2],
              "collision_layer": 1,
              "collision_mask": 1,
              "contact_offset_m": 0.0,
              "convex": true,
              "disabled": false,
              "height_m": 0.0,
              "local_pose": {{"position_m": [0.0, 0.0, 0.0], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}},
              "material": {{
                "contact_compliance": 0.0,
                "contact_damping": 1.0,
                "contact_friction_mode": "auto",
                "contact_impedance": [0.9, 0.95, 0.001, 0.5, 2.0],
                "contact_priority": 0,
                "restitution": 0.0,
                "rolling_friction": 0.0001,
                "sliding_friction": 0.8,
                "torsional_friction": 0.005
              }},
              "mesh_asset_relpath": "",
              "mesh_asset_sha256": "",
              "mesh_index_count": 0,
              "mesh_vertex_count": 0,
              "name": "payload_geom",
              "persistent_groups": [],
              "radius_m": 0.0,
              "rest_offset_m": 0.0,
              "scene_path": "/Cell/PayloadBox1/payload_geom",
              "semantic_label": "",
              "stable_id": 5101,
              "stable_id_source": "authored",
              "stable_key": "payload_1::geom",
              "type": "box",
              "world_pose": {{"position_m": [0.6, 0.0, 0.8], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}}
            }}
          ],
          "inertial": {{
            "com_m": [0.0, 0.0, 0.0],
            "diagonal": [0.01, 0.01, 0.01],
            "gravity_compensation": 0.0,
            "has_inertial": true,
            "inertia_quat_wxyz": [1.0, 0.0, 0.0, 0.0],
            "mass_kg": 1.2,
            "off_diagonal": [0.0, 0.0, 0.0]
          }},
          "initial_angular_velocity_world_radps": [0.0, 0.0, 0.0],
          "initial_linear_velocity_world_mps": [0.0, 0.0, 0.0],
          "local_pose": {{"position_m": [0.6, 0.0, 0.8], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}},
          "name": "PayloadBox1",
          "persistent_groups": ["movable_payloads"],
          "role": "physical",
          "scene_path": "/Cell/PayloadBox1",
          "semantic_label": "payload_unit",
          "stable_id": 5001,
          "stable_id_source": "authored",
          "stable_key": "payload_1",
          "world_pose": {{"position_m": [0.6, 0.0, 0.8], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}}
        }}
      ],
      "name": "PayloadBox1",
      "persistent_groups": ["movable_payloads"],
      "scene_path": "/Cell/PayloadBox1",
      "semantic_label": "payload_unit",
      "sensors": [],
      "source_scene_path": "res://props/payload_box.jscn",
      "stable_id": 5001,
      "stable_id_source": "authored",
      "stable_key": "payload_1",
      "standalone_rigid_body": true,
      "world_pose": {{"position_m": [0.6, 0.0, 0.8], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}}
    }}
  ],
  "schema_version": 1,
  "terrains": [
    {{
      "boxes": [
        {{"size_m": [10.0, 10.0, 0.1], "world_pose": {{"position_m": [0.0, 0.0, -0.05], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}}}}
      ],
      "collision_layer": 1,
      "collision_mask": 1,
      "contact_offset_m": 0.0,
      "heightfield_count": 0,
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
      "mesh_patch_count": 0,
      "name": "FloorTerrain",
      "persistent_groups": ["support_surfaces"],
      "rest_offset_m": 0.0,
      "scene_path": "/Cell/FloorTerrain",
      "semantic_label": "floor",
      "stable_id": 4001,
      "stable_id_source": "authored",
      "stable_key": "floor_terrain"
    }}
  ]
}}
"#,
        compiled_artifact_json = compiled_artifact_json,
        mesh_rel = mesh_rel,
        mesh_sha = mesh_sha,
        mesh_bytes = mesh_json.len(),
        allow_f32 = opts.allow_f32,
        precision = opts.precision,
        s44a_prov = s44a_prov,
        extra_prov = opts.extra_provenance_field,
        res_sha = res_sha,
        fallback_joint_source = opts.fallback_joint_source,
    );
    let desc_sha = sha256_hex(descriptor_json.as_bytes());
    fs::write(dir.join("scene_descriptor.v1.json"), &descriptor_json).unwrap();

    let (xml_rel_str, xml_sha_str, files_json, sha_lines) = if opts.include_compiled_artifact {
        (
            "compiled_model.xml",
            xml_sha.as_str(),
            format!(
                r#"    {{"bytes": {mesh_bytes}, "relpath": "{mesh_rel}", "sha256": "{mesh_sha}"}},
    {{"bytes": {xml_bytes}, "relpath": "compiled_model.xml", "sha256": "{xml_sha}"}},
    {{"bytes": {desc_bytes}, "relpath": "scene_descriptor.v1.json", "sha256": "{desc_sha}"}}"#,
                mesh_bytes = mesh_json.len(),
                mesh_rel = mesh_rel,
                mesh_sha = mesh_sha,
                xml_bytes = xml_content.len(),
                xml_sha = xml_sha,
                desc_bytes = descriptor_json.len(),
                desc_sha = desc_sha,
            ),
            format!(
                "{mesh_sha}  {mesh_rel}\n{xml_sha}  compiled_model.xml\n{{manifest_sha}}  manifest.json\n{desc_sha}  scene_descriptor.v1.json\n"
            ),
        )
    } else {
        (
            "",
            "",
            format!(
                r#"    {{"bytes": {mesh_bytes}, "relpath": "{mesh_rel}", "sha256": "{mesh_sha}"}},
    {{"bytes": {desc_bytes}, "relpath": "scene_descriptor.v1.json", "sha256": "{desc_sha}"}}"#,
                mesh_bytes = mesh_json.len(),
                mesh_rel = mesh_rel,
                mesh_sha = mesh_sha,
                desc_bytes = descriptor_json.len(),
                desc_sha = desc_sha,
            ),
            format!(
                "{mesh_sha}  {mesh_rel}\n{{manifest_sha}}  manifest.json\n{desc_sha}  scene_descriptor.v1.json\n"
            ),
        )
    };

    let manifest_json = format!(
        r#"{{
  "allow_f32_preview": {allow_f32},
  "build_real_precision": "{precision}",
  "compiled_mujoco_xml_relpath": "{xml_rel_str}",
  "compiled_mujoco_xml_sha256": "{xml_sha_str}",
  "descriptor_relpath": "scene_descriptor.v1.json",
  "descriptor_sha256": "{desc_sha}",
  "files": [
{files_json}
  ],
  "gobot_commit": "test",
  "gobot_version": "0.9.7",
  "schema_version": 1,
  "source_scene_path": "res://cell.jscn"
}}
"#,
        allow_f32 = opts.allow_f32,
        precision = opts.precision,
        xml_rel_str = xml_rel_str,
        xml_sha_str = xml_sha_str,
        desc_sha = desc_sha,
        files_json = files_json,
    );
    let manifest_sha = sha256_hex(manifest_json.as_bytes());
    fs::write(dir.join("manifest.json"), &manifest_json).unwrap();
    fs::write(
        dir.join("manifest.sha256"),
        sha_lines.replace("{manifest_sha}", &manifest_sha),
    )
    .unwrap();
}

#[test]
fn semantic_queries_deduplicate_standalone_rigid_bodies_and_parse_v1_provenance() {
    // Control SDK remains strictly MUJOCO=0 alongside scene-manifest queries.
    let sdk = ControlSdk::connect().expect("control SDK handshake");
    assert!(!sdk.build_info().features.contains(Features::MUJOCO));

    let tmp = TempDirGuard::new("semantic_queries");
    write_rich_bundle_fixture(&tmp.path, &FixtureOptions::default());

    let bundle = SceneBundle::load_verified(&tmp.path, VerifyOptions::default())
        .expect("rich fixture must verify");

    // Additive S4.4a provenance fields parsed when present.
    assert_eq!(bundle.descriptor().provenance.referenced_resources.len(), 1);
    assert_eq!(
        bundle.descriptor().provenance.referenced_resources[0].path,
        "res://meshes/palm.stl"
    );
    assert_eq!(bundle.descriptor().provenance.scene_instances.len(), 1);
    assert_eq!(
        bundle.descriptor().provenance.scene_instances[0].stable_key,
        "tool_a"
    );

    // Typed link, joint, pad, sensor, camera, terrain, shape queries.
    let (owner_r, flange) = bundle
        .link_by_stable_id(1102)
        .expect("link by stable_id");
    assert_eq!(owner_r.identity.name, "ManipulatorA");
    assert_eq!(flange.identity.name, "flange_a");
    assert_eq!(
        bundle.link("ManipulatorA", "flange_a").unwrap().1.identity.stable_key,
        "manip_a::flange_a"
    );
    assert_eq!(
        bundle.link_by_stable_key("manip_a::base_link").unwrap().1.identity.stable_id,
        1101
    );

    let (j_owner, arm_j) = bundle
        .joint_by_stable_id(1201)
        .expect("joint by stable_id");
    assert_eq!(j_owner.identity.name, "ManipulatorA");
    assert_eq!(arm_j.identity.name, "arm_joint_1");
    assert_eq!(
        bundle.joint("AuxRobotB", "shared_joint").unwrap().1.identity.stable_id,
        2201
    );
    assert_eq!(
        bundle.joint_by_stable_key("manip_a::shared_joint").unwrap().1.joint_type,
        "fixed"
    );

    assert_eq!(bundle.attachment_pads().len(), 1);
    assert_eq!(bundle.attachment_pads_for_robot("ManipulatorA").len(), 1);
    assert_eq!(bundle.attachment_pads_for_robot("AuxRobotB").len(), 0);
    assert_eq!(
        bundle.attachment_pad("ManipulatorA", "tool_a/pad").unwrap().identity.stable_id,
        1401
    );

    assert_eq!(bundle.sensors().len(), 1);
    assert_eq!(
        bundle.sensor("ManipulatorA", "ft_sensor_a").unwrap().identity.stable_id,
        1501
    );
    assert_eq!(
        bundle.sensor_by_stable_key("manip_a::ft_sensor").unwrap().1.sensor_type,
        "force_torque"
    );

    assert_eq!(bundle.cameras().len(), 2);
    assert_eq!(bundle.cameras_for_robot("ManipulatorA").len(), 1);
    assert_eq!(bundle.cameras_on_link("ManipulatorA", "flange_a").len(), 1);
    assert_eq!(
        bundle.camera_by_stable_id(18446744073709551001).unwrap().identity.stable_key,
        "tool_a::wrist_cam"
    );

    assert_eq!(bundle.terrain("FloorTerrain").unwrap().identity.stable_id, 4001);
    assert_eq!(
        bundle.collision_shape_by_stable_id(1151).unwrap().identity.name,
        "base_box"
    );
    assert_eq!(
        bundle.collision_shape_by_stable_key("support_deck").unwrap().identity.stable_id,
        6001
    );

    // Initial state and artifact lookups.
    assert!(
        (bundle.initial_joint_state("ManipulatorA", "arm_joint_1").unwrap().initial_position - 0.45)
            .abs()
            < 1e-12
    );
    assert_eq!(
        bundle.initial_joint_state_by_stable_id(2201).unwrap().drive_mode,
        "velocity"
    );
    assert_eq!(
        bundle
            .initial_floating_base_state("PayloadBox1", "PayloadBox1")
            .unwrap()
            .stable_id,
        5001
    );
    assert_eq!(
        bundle
            .initial_floating_base_state_by_stable_id(5001)
            .unwrap()
            .runtime_joint_name,
        "p0_free_joint"
    );
    assert_eq!(
        bundle
            .initial_actuator_state("ManipulatorA", "arm_joint_1")
            .unwrap()
            .control_index,
        0
    );
    assert!(bundle.mujoco_artifact_path().unwrap().unwrap().is_file());
    assert_eq!(
        bundle.artifact_robot_topology("ManipulatorA").unwrap().runtime_prefix,
        "r0_"
    );
    assert_eq!(bundle.artifact_controls_for_robot("AuxRobotB").len(), 1);

    // Universal identity resolution + standalone RigidBody3D deduplication invariant.
    let all = bundle.all_entities();
    let unique_ids: HashSet<u64> = all.iter().map(|e| e.stable_id()).collect();
    assert_eq!(
        all.len(),
        unique_ids.len(),
        "all_entities() must yield each unique stable_id exactly once"
    );
    let payload_ref = bundle.resolve_stable_id(5001).expect("resolve standalone payload");
    assert_eq!(payload_ref.kind(), EntityKind::Robot);
    assert!(payload_ref.as_robot().unwrap().standalone_rigid_body);
    // Standalone rigid body is STILL directly queryable as BOTH a robot and a link:
    assert_eq!(bundle.robot_by_stable_id(5001).unwrap().identity.name, "PayloadBox1");
    assert!(
        (bundle.link_by_stable_id(5001).unwrap().1.inertial.mass_kg - 1.2).abs() < 1e-12
    );
    assert_eq!(bundle.resolve_stable_key("tool_a::pad").unwrap().kind(), EntityKind::AttachmentPad);

    // Group & semantic label queries (zero double-counting on standalone rigid body!).
    let movable = bundle.members_of_group("movable_payloads");
    assert_eq!(movable.len(), 1, "standalone rigid body must not be double-counted in members_of_group");
    assert_eq!(bundle.robots_in_group("movable_payloads").len(), 1);
    assert_eq!(bundle.links_in_group("movable_payloads").len(), 1);
    assert_eq!(
        bundle.members_of_group_with_kind("movable_payloads", EntityKind::Link).len(),
        1
    );
    assert_eq!(bundle.members_of_group("support_surfaces").len(), 2); // Terrain + LooseShape
    assert_eq!(
        bundle.loose_collision_shapes_in_group("support_surfaces").len(),
        1
    );
    assert_eq!(bundle.joints_in_group("controlled_joints").len(), 2);
    assert_eq!(bundle.attachment_pads_in_group("active_pads").len(), 1);
    assert_eq!(bundle.cameras_in_group("observation_cameras").len(), 2);
    assert_eq!(bundle.entities_by_semantic_label("payload_unit").len(), 1);
    assert_eq!(
        bundle
            .entities_by_semantic_label_with_kind("robot_base", EntityKind::Link)
            .len(),
        2
    );

    let all_groups = bundle.all_group_names();
    assert!(all_groups.contains(&"active_pads"));
    assert!(all_groups.contains(&"movable_payloads"));
    assert!(all_groups.contains(&"observation_cameras"));
    let all_labels = bundle.all_semantic_labels();
    assert!(all_labels.contains(&"payload_unit"));
    assert!(all_labels.contains(&"vacuum_pad"));
}

#[test]
fn legacy_s42_bundle_without_additive_provenance_loads_cleanly_and_invalid_provenance_fails_closed() {
    // 1. S4.2 bundle without referenced_resources / scene_instances loads cleanly.
    {
        let tmp = TempDirGuard::new("legacy_s42");
        let opts = FixtureOptions {
            include_s44a_provenance: false,
            ..FixtureOptions::default()
        };
        write_rich_bundle_fixture(&tmp.path, &opts);
        let bundle = SceneBundle::load_verified(&tmp.path, VerifyOptions::default())
            .expect("S4.2 v1 bundle without additive provenance must load cleanly");
        assert!(bundle.descriptor().provenance.referenced_resources.is_empty());
        assert!(bundle.descriptor().provenance.scene_instances.is_empty());
    }

    // 2. Malformed SHA-256 in provenance.referenced_resources fails closed.
    {
        let tmp = TempDirGuard::new("bad_ref_res_sha");
        let opts = FixtureOptions {
            include_s44a_provenance: false,
            extra_provenance_field: r#"
    "referenced_resources": [
      {"bytes": 10, "path": "res://bad.stl", "sha256": "not-a-sha256", "type": "mesh"}
    ],"#,
            ..FixtureOptions::default()
        };
        write_rich_bundle_fixture(&tmp.path, &opts);
        let err = SceneBundle::load_verified(&tmp.path, VerifyOptions::default()).unwrap_err();
        assert!(matches!(err, SceneManifestError::ValidationError(_)), "{:?}", err);
    }
}

#[test]
fn declarative_contract_verification_passes_and_binds_caller_roles() {
    let tmp = TempDirGuard::new("contract_pass");
    write_rich_bundle_fixture(&tmp.path, &FixtureOptions::default());
    let bundle = SceneBundle::load_verified(&tmp.path, VerifyOptions::default()).unwrap();

    // Caller defines its own domain-specific roles completely outside Gobot.
    let contract = SceneContract::new()
        .require_double_precision(true)
        .require_compiled_mujoco_artifact(true)
        .verify_compiled_mujoco_artifact_on_disk(true)
        .require_authored_physics_settings(true)
        .require_referenced_resources_provenance(true)
        .forbid_all_path_fallback_identities(true)
        .with_fixed_time_step_exact(0.002, 1e-9)
        .with_min_resolved_weld_slots(2)
        .with_min_resolved_connect_slots(1)
        .require_robot(
            RobotRequirement::by_stable_key("manipulator_a")
                .with_role("primary_manipulator")
                .standalone_rigid_body(false)
                .min_links(2)
                .min_joints(1)
                .require_link("base_link")
                .require_link("flange_a")
                .require_joint("arm_joint_1")
                .with_group("manipulators")
                .with_semantic_label("primary_robot"),
        )
        .require_joint(
            JointRequirement::by_robot_scoped_name("ManipulatorA", "arm_joint_1")
                .with_role("primary_axis")
                .allow_joint_type("revolute")
                .allow_drive_mode("position")
                .require_initial_state(true)
                .require_actuator_in_initial_state(true)
                .with_group("controlled_joints"),
        )
        .require_attachment_pad(
            AttachmentPadRequirement::by_stable_key("tool_a::pad")
                .with_role("end_effector_pad")
                .require_enabled(true)
                .with_mechanism("vacuum")
                .with_constraint_type("weld")
                .min_contact_points(2)
                .with_max_normal_tension_n(ScalarBounds::exact(80.0, 1e-6))
                .with_max_total_force_n(ScalarBounds::exact(0.0, 1e-6))
                .with_max_peel_moment_nm(ScalarBounds::exact(4.0, 1e-6))
                .with_max_total_torque_nm(ScalarBounds::exact(0.0, 1e-6))
                .with_overload_break_time_s(ScalarBounds::exact(0.05, 1e-6))
                .with_group("active_pads"),
        )
        .require_camera(
            CameraRequirement::by_stable_key("tool_a::wrist_cam")
                .with_role("wrist_observer")
                .with_optical_frame("opencv")
                .min_resolution(640, 480)
                .with_parent_robot("ManipulatorA")
                .with_parent_link("flange_a"),
        )
        .require_camera(
            CameraRequirement::by_stable_key("overhead_stereo")
                .with_role("stereo_observer")
                .min_resolution(1280, 720)
                .require_stereo(true),
        )
        .require_entity(
            EntityRequirement::by_stable_id(5001)
                .with_role("target_payload_link")
                .with_kind(EntityKind::Link)
                .with_group("movable_payloads")
                .with_semantic_label("payload_unit"),
        )
        .require_group(
            GroupRequirement::exact("movable_payloads", 1).require_non_fallback_identities(true),
        )
        .require_group(GroupRequirement::at_least("observation_cameras", 2).with_kind(EntityKind::Camera))
        .require_semantic_label(SemanticLabelRequirement::exact("support_surface", 1));

    let report = bundle
        .verify_contract(&contract)
        .expect("well-formed contract must pass");
    assert!(report.is_ok());
    assert_eq!(report.role("primary_manipulator").unwrap().stable_id, 1001);
    assert_eq!(report.role("primary_axis").unwrap().stable_id, 1201);
    assert_eq!(report.role("end_effector_pad").unwrap().stable_id, 1401);
    assert_eq!(
        report.role("wrist_observer").unwrap().stable_id,
        18446744073709551001
    );
    assert_eq!(report.role("stereo_observer").unwrap().stable_id, 3002);
    assert_eq!(report.role("target_payload_link").unwrap().kind, EntityKind::Link);
}

#[test]
fn contract_verification_aggregates_all_violations_and_fails_closed() {
    // 1. Multi-violation non-short-circuiting check on a valid f64 bundle with one PathFallback joint.
    {
        let tmp = TempDirGuard::new("contract_multi_fail");
        let opts = FixtureOptions {
            fallback_joint_source: "path_fallback",
            include_compiled_artifact: false,
            ..FixtureOptions::default()
        };
        write_rich_bundle_fixture(&tmp.path, &opts);
        let bundle = SceneBundle::load_verified(&tmp.path, VerifyOptions::default()).unwrap();

        let bad_contract = SceneContract::new()
            .require_compiled_mujoco_artifact(true)
            .with_fixed_time_step_exact(0.001, 1e-9)
            .with_min_resolved_weld_slots(8)
            .forbid_path_fallback_identities(true)
            .require_robot(
                RobotRequirement::by_stable_key("manipulator_a")
                    .with_role("dup_role")
                    .standalone_rigid_body(true)
                    .require_link("nonexistent_link"),
            )
            .require_robot(
                // Wrong kind: points at a camera stable_key
                RobotRequirement::by_stable_key("overhead_stereo").with_role("wrong_kind_robot"),
            )
            .require_joint(
                // Ambiguous unqualified name present in both ManipulatorA and AuxRobotB
                JointRequirement::by_name("shared_joint"),
            )
            .require_joint(
                // PathFallback identity + wrong drive mode
                JointRequirement::by_stable_key("manip_a::arm_joint_1")
                    .with_role("dup_role")
                    .allow_drive_mode("effort"),
            )
            .require_attachment_pad(
                AttachmentPadRequirement::by_stable_key("tool_a::pad")
                    .with_max_peel_moment_nm(ScalarBounds::at_most(2.0))
                    .with_max_total_torque_nm(ScalarBounds::at_least(3.5)),
            )
            .require_camera(
                CameraRequirement::by_stable_key("tool_a::wrist_cam").require_stereo(true),
            )
            .require_entity(EntityRequirement::by_stable_key("does_not_exist"))
            .require_group(GroupRequirement::between("movable_payloads", 5, 2))
            .require_group(GroupRequirement::at_least("movable_payloads", 3))
            .require_semantic_label(SemanticLabelRequirement::exact("missing_label", 1));

        let err = bundle
            .verify_contract(&bad_contract)
            .expect_err("contract with multiple failures must return Err");
        let kinds: HashSet<ContractViolationKind> =
            err.violations().iter().map(|v| v.kind).collect();

        for expected in [
            ContractViolationKind::MissingCompiledArtifact,
            ContractViolationKind::TimeStepOutOfBounds,
            ContractViolationKind::InsufficientDynamicAttachmentSlots,
            ContractViolationKind::RobotConstraintMismatch,
            ContractViolationKind::EntityKindMismatch,
            ContractViolationKind::AmbiguousEntitySelector,
            ContractViolationKind::IdentityFallbackForbidden,
            ContractViolationKind::JointConstraintMismatch,
            ContractViolationKind::AttachmentPadConstraintMismatch,
            ContractViolationKind::CameraConstraintMismatch,
            ContractViolationKind::MissingEntity,
            ContractViolationKind::InvalidContractRequirement,
            ContractViolationKind::GroupCardinalityMismatch,
            ContractViolationKind::SemanticLabelCardinalityMismatch,
        ] {
            assert!(
                kinds.contains(&expected),
                "expected violation {:?} in aggregated report:\n{}",
                expected,
                err
            );
        }
        assert!(err.to_string().contains("scene contract verification failed"));
    }

    // 2. f32 preview bundle loaded with relaxed VerifyOptions is STILL rejected by default SceneContract.
    {
        let tmp = TempDirGuard::new("contract_f32_reject");
        let opts = FixtureOptions {
            precision: "f32",
            allow_f32: true,
            ..FixtureOptions::default()
        };
        write_rich_bundle_fixture(&tmp.path, &opts);
        let bundle = SceneBundle::load_verified(
            &tmp.path,
            VerifyOptions {
                require_double_precision: false,
                verify_sha256: true,
            },
        )
        .unwrap();
        let err = bundle
            .verify_contract(&SceneContract::new())
            .expect_err("default SceneContract must reject f32 preview bundle");
        assert!(err
            .violations()
            .iter()
            .any(|v| v.kind == ContractViolationKind::PrecisionMismatch));
    }

    // 3. Post-load on-disk tamper of compiled_model.xml is caught by verify_compiled_mujoco_artifact_on_disk.
    {
        let tmp = TempDirGuard::new("contract_disk_tamper");
        write_rich_bundle_fixture(&tmp.path, &FixtureOptions::default());
        let bundle = SceneBundle::load_verified(&tmp.path, VerifyOptions::default()).unwrap();
        let xml_path = tmp.path.join("compiled_model.xml");
        let mut content = fs::read_to_string(&xml_path).unwrap();
        content.push_str("<!-- tampered -->");
        fs::write(&xml_path, content).unwrap();

        let contract = SceneContract::new()
            .require_compiled_mujoco_artifact(true)
            .verify_compiled_mujoco_artifact_on_disk(true);
        let err = bundle
            .verify_contract(&contract)
            .expect_err("tampered XML on disk must fail contract");
        assert!(err
            .violations()
            .iter()
            .any(|v| v.kind == ContractViolationKind::ArtifactIntegrityError));
    }

    // 4. NaN scalar bounds fail closed as InvalidContractRequirement.
    {
        let tmp = TempDirGuard::new("contract_nan_bounds");
        write_rich_bundle_fixture(&tmp.path, &FixtureOptions::default());
        let bundle = SceneBundle::load_verified(&tmp.path, VerifyOptions::default()).unwrap();
        let contract = SceneContract::new().with_fixed_time_step(ScalarBounds::range(f64::NAN, 0.01));
        let err = bundle.verify_contract(&contract).unwrap_err();
        assert!(err
            .violations()
            .iter()
            .any(|v| v.kind == ContractViolationKind::InvalidContractRequirement));
    }
}

#[test]
fn live_bundle_env_resolver_handles_required_optional_and_missing_paths() {
    use std::env::VarError;

    // Optional & unset => skip (Ok(None)).
    assert_eq!(
        common::resolve_live_scene_bundle_path_from(
            Err(VarError::NotPresent),
            Err(VarError::NotPresent),
        )
        .unwrap(),
        None
    );
    assert_eq!(
        common::resolve_live_scene_bundle_path_from(
            Err(VarError::NotPresent),
            Ok("0".to_string()),
        )
        .unwrap(),
        None
    );

    // Required & unset => Err.
    let err = common::resolve_live_scene_bundle_path_from(
        Err(VarError::NotPresent),
        Ok("1".to_string()),
    )
    .unwrap_err();
    assert!(err.contains("GOBOT_TEST_SCENE_BUNDLE_REQUIRED"));

    // Set to whitespace-only => Err even when optional.
    let err = common::resolve_live_scene_bundle_path_from(
        Ok("   ".to_string()),
        Err(VarError::NotPresent),
    )
    .unwrap_err();
    assert!(err.contains("empty"));

    // Invalid required flag => Err.
    let err = common::resolve_live_scene_bundle_path_from(
        Err(VarError::NotPresent),
        Ok("maybe".to_string()),
    )
    .unwrap_err();
    assert!(err.contains("invalid GOBOT_TEST_SCENE_BUNDLE_REQUIRED"));

    // Non-existent path => Err in both optional and required modes.
    let tmp = TempDirGuard::new("env_resolver_paths");
    let missing = tmp.path.join("does_not_exist");
    let err = common::resolve_live_scene_bundle_path_from(
        Ok(missing.display().to_string()),
        Err(VarError::NotPresent),
    )
    .unwrap_err();
    assert!(err.contains("non-existent"));
    let err = common::resolve_live_scene_bundle_path_from(
        Ok(missing.display().to_string()),
        Ok("1".to_string()),
    )
    .unwrap_err();
    assert!(err.contains("non-existent"));

    // Regular file instead of directory => Err.
    let file_path = tmp.path.join("not_a_dir.txt");
    fs::write(&file_path, "hello").unwrap();
    let err = common::resolve_live_scene_bundle_path_from(
        Ok(file_path.display().to_string()),
        Ok("1".to_string()),
    )
    .unwrap_err();
    assert!(err.contains("non-directory"));

    // Existing directory => Ok(Some(path)).
    let resolved = common::resolve_live_scene_bundle_path_from(
        Ok(tmp.path.display().to_string()),
        Ok("1".to_string()),
    )
    .unwrap();
    assert_eq!(resolved.as_deref(), Some(tmp.path.as_path()));
}

#[test]
fn optional_live_bundle_semantic_queries_and_generic_contract() {
    let Some(bundle_path) = common::resolve_live_scene_bundle_path() else {
        return;
    };

    let bundle = SceneBundle::load_verified(&bundle_path, VerifyOptions::default())
        .expect("live bundle must pass strict verification");

    // Verify deduplication and universal lookup consistency across every entity in the live bundle.
    let all = bundle.all_entities();
    assert!(!all.is_empty());
    let mut seen_ids = HashSet::new();
    for entity in &all {
        assert!(
            seen_ids.insert(entity.stable_id()),
            "duplicate stable_id {} in all_entities()",
            entity.stable_id()
        );
        let resolved_id = bundle
            .resolve_stable_id(entity.stable_id())
            .expect("resolve_stable_id must find every entity");
        assert_eq!(resolved_id.stable_key(), entity.stable_key());
        let resolved_key = bundle
            .resolve_stable_key(entity.stable_key())
            .expect("resolve_stable_key must find every entity");
        assert_eq!(resolved_key.stable_id(), entity.stable_id());
    }

    // Build a generic self-consistent contract dynamically from the loaded bundle's first robot/pad/camera.
    let mut contract = SceneContract::new()
        .require_double_precision(true)
        .with_fixed_time_step(ScalarBounds::at_least(1e-6));
    if bundle.descriptor().compiled_physics_artifact.is_some() {
        contract = contract
            .require_compiled_mujoco_artifact(true)
            .verify_compiled_mujoco_artifact_on_disk(true);
    }
    if let Some(first_robot) = bundle.robots().first() {
        contract = contract.require_robot(
            RobotRequirement::by_stable_id(first_robot.identity.stable_id)
                .with_role("first_robot")
                .standalone_rigid_body(first_robot.standalone_rigid_body),
        );
        if let Some(first_joint) = first_robot.joints.first() {
            let (_, j) = bundle
                .joint_by_stable_id(first_joint.identity.stable_id)
                .expect("joint_by_stable_id");
            assert_eq!(j.identity.name, first_joint.identity.name);
            contract = contract.require_joint(
                JointRequirement::by_stable_id(first_joint.identity.stable_id)
                    .with_role("first_joint")
                    .allow_joint_type(first_joint.joint_type.clone()),
            );
        }
    }
    if let Some((_, first_pad)) = bundle.attachment_pads().first() {
        contract = contract.require_attachment_pad(
            AttachmentPadRequirement::by_stable_id(first_pad.identity.stable_id)
                .with_role("first_pad")
                .with_mechanism(first_pad.mechanism.clone()),
        );
    }
    if let Some(first_cam) = bundle.cameras().first() {
        contract = contract.require_camera(
            CameraRequirement::by_stable_id(first_cam.identity.stable_id)
                .with_role("first_camera")
                .with_optical_frame(first_cam.intrinsics.optical_frame.clone()),
        );
    }
    let report = bundle
        .verify_contract(&contract)
        .expect("generic live-bundle contract must pass");
    assert!(report.is_ok());
}
