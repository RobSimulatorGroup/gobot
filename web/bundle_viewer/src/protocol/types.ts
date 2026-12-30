// The gobot is a robot simulation platform.
// Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
// SPDX-License-Identifier: Apache-2.0

/** Canonical gobot.viz.v1 protocol types (SI, right-handed Z-up, lossless decimal uint64 strings). */

export const VIZ_PROTOCOL_VERSION = "gobot.viz.v1" as const;

export type Vec3 = readonly [number, number, number];
export type QuatWxyz = readonly [number, number, number, number];
export type Mat4RowMajor = readonly [
  number, number, number, number,
  number, number, number, number,
  number, number, number, number,
  number, number, number, number,
];

export type Uint64String = string;
export type CollisionShapeType = "box" | "sphere" | "cylinder" | "capsule" | "mesh" | "plane";
export type DeliveryKind = "snapshot" | "stream" | "command_result" | "state_change";

export interface PoseZUp {
  readonly position_m: Vec3;
  readonly quaternion_wxyz: QuatWxyz;
}

export interface StagedMeshJson {
  readonly schema_version: number;
  readonly vertex_count: number;
  readonly index_count: number;
  readonly vertices_m: readonly Vec3[];
  readonly indices: readonly number[];
}

export interface VizMeshAssetRef {
  readonly sha256: string;
  readonly relpath: string;
  readonly vertex_count: number;
  readonly index_count: number;
  readonly bytes: number;
}

export interface VizCollisionShape {
  readonly name: string;
  readonly stable_id: Uint64String;
  readonly stable_key: string;
  readonly scene_path: string;
  readonly type: CollisionShapeType;
  readonly convex: boolean;
  readonly disabled: boolean;
  readonly local_pose: PoseZUp;
  readonly world_pose?: PoseZUp;
  readonly box_size_m: Vec3;
  readonly radius_m: number;
  readonly height_m: number;
  readonly mesh_sha256: string;
  readonly mesh_relpath: string;
  readonly mesh_vertex_count: number;
  readonly mesh_index_count: number;
  readonly collision_layer: number;
  readonly collision_mask: number;
}

export interface VizLinkStatic {
  readonly link_index: number;
  readonly robot_index: number;
  readonly robot_name: string;
  readonly name: string;
  readonly stable_id: Uint64String;
  readonly stable_key: string;
  readonly scene_path: string;
  readonly role: string;
  /** Assembly-time descriptor pose metadata only; never used directly for initial rendering. */
  readonly authored_assembly_world_pose: PoseZUp;
  readonly inertial: {
    readonly has_inertial: boolean;
    readonly mass_kg: number;
    readonly com_m: Vec3;
  };
  readonly collision_shapes: readonly VizCollisionShape[];
}

export interface VizJointStatic {
  readonly joint_index: number;
  readonly robot_index: number;
  readonly robot_name: string;
  readonly name: string;
  readonly stable_id: Uint64String;
  readonly stable_key: string;
  readonly scene_path: string;
  readonly joint_type: string;
  readonly parent_link: string;
  readonly child_link: string;
  readonly axis: Vec3;
  readonly limits: {
    readonly lower: number;
    readonly upper: number;
    readonly effort: number;
    readonly velocity: number;
  };
  readonly drive_mode: string;
}

export interface VizAttachmentPadStatic {
  readonly pad_index: number;
  readonly robot_index: number;
  readonly robot_name: string;
  readonly name: string;
  readonly host_link_name: string;
  readonly host_link_index: number;
  readonly stable_id: Uint64String;
  readonly stable_key: string;
  readonly scene_path: string;
  readonly enabled: boolean;
  readonly mechanism: string;
  readonly constraint_type: string;
  readonly local_pose: PoseZUp;
  readonly pad_normal_local: Vec3;
  readonly pad_radius_m: number;
  readonly contact_point_offsets_m: readonly Vec3[];
  readonly overload_limits: {
    readonly max_normal_tension_n: number;
    readonly max_tangential_shear_n: number;
    readonly max_total_force_n: number;
    readonly max_peel_moment_nm: number;
    readonly max_twist_moment_nm: number;
    readonly max_total_torque_nm: number;
    readonly overload_break_time_s: number;
  };
}

export interface VizRobotStatic {
  readonly robot_index: number;
  readonly name: string;
  readonly stable_id: Uint64String;
  readonly stable_key: string;
  readonly scene_path: string;
  readonly standalone_rigid_body: boolean;
  readonly links: readonly VizLinkStatic[];
  readonly joints: readonly VizJointStatic[];
  readonly attachment_pads: readonly VizAttachmentPadStatic[];
}

export interface VizTerrainBox {
  readonly terrain_name: string;
  readonly terrain_stable_id: Uint64String;
  readonly box_index: number;
  readonly world_pose: PoseZUp;
  readonly size_m: Vec3;
}

export interface VizCameraStatic {
  readonly camera_index: number;
  readonly name: string;
  readonly frame_id: string;
  readonly stable_id: Uint64String;
  readonly stable_key: string;
  readonly scene_path: string;
  readonly parent_robot_name: string;
  readonly parent_link_name: string;
  readonly parent_link_index: number;
  readonly local_pose_in_parent_link: PoseZUp | null;
  readonly world_pose: PoseZUp;
  readonly intrinsics: {
    readonly width: number;
    readonly height: number;
    readonly fx: number;
    readonly fy: number;
    readonly cx: number;
    readonly cy: number;
    readonly z_near: number;
    readonly z_far: number;
    readonly fov_y_deg: number;
    readonly optical_frame: string;
    readonly intrinsics_mode: string;
  };
  readonly extrinsics: {
    readonly optical_frame: string;
    readonly world_position_m: Vec3;
    readonly world_from_camera_gl: Mat4RowMajor;
  };
  readonly stereo_baseline_m: number;
}

export interface VizWarning {
  readonly code: string;
  readonly message: string;
  readonly terrain_name?: string;
  readonly heightfield_count?: number;
  readonly mesh_patch_count?: number;
}

export interface VizScene {
  readonly protocol_version: typeof VIZ_PROTOCOL_VERSION;
  readonly bundle_digest: string;
  readonly descriptor_sha256: string;
  readonly compiled_xml_sha256: string;
  readonly build_real_precision: string;
  readonly preview_f32: boolean;
  readonly conventions: {
    readonly units: string;
    readonly up_axis: string;
    readonly quaternion_order: string;
    readonly uint64_encoding: "decimal_string";
    readonly authoritative_display_pose_source: "runtime_observation";
  };
  readonly physics: {
    readonly gravity_mps2: Vec3;
    readonly fixed_time_step_s: number;
  };
  readonly warnings: readonly VizWarning[];
  readonly mesh_assets: readonly VizMeshAssetRef[];
  readonly robots: readonly VizRobotStatic[];
  readonly static_shapes: readonly VizCollisionShape[];
  readonly terrain_boxes: readonly VizTerrainBox[];
  readonly cameras: readonly VizCameraStatic[];
}

export interface VizLinkFrame {
  readonly link_index: number;
  readonly robot_name: string;
  readonly name: string;
  readonly stable_id: Uint64String;
  readonly position_m: Vec3;
  readonly quaternion_wxyz: QuatWxyz;
  readonly linear_velocity_world_mps: Vec3;
  readonly angular_velocity_world_radps: Vec3;
}

export interface VizJointFrame {
  readonly joint_index: number;
  readonly robot_name: string;
  readonly name: string;
  readonly stable_id: Uint64String;
  readonly position: number;
  readonly velocity: number;
  readonly effort: number;
  readonly applied_effort: number;
  readonly control_mode: string;
  readonly target_position: number;
  readonly target_velocity: number;
  readonly target_effort: number;
  readonly tracking_error: number;
  readonly effort_saturated: boolean;
}

export interface VizContactFrame {
  readonly robot_name: string;
  readonly link_name: string;
  readonly other_robot_name: string;
  readonly other_link_name: string;
  readonly shape_name: string;
  readonly shape_path: string;
  readonly shape_stable_id: Uint64String;
  readonly other_shape_name: string;
  readonly other_shape_path: string;
  readonly other_shape_stable_id: Uint64String;
  readonly position_m: Vec3;
  readonly normal: Vec3;
  readonly force_n: Vec3;
  readonly tangent_force_n: Vec3;
  readonly torque_nm: Vec3;
  readonly normal_force_n: number;
  readonly normal_impulse_ns: number;
  readonly distance_m: number;
}

export interface VizAttachmentPadFrame {
  readonly pad_index: number;
  readonly robot_name: string;
  readonly pad_name: string;
  readonly host_link_name: string;
  readonly stable_id: Uint64String;
  readonly stable_key: string;
  readonly mechanism: string;
  readonly constraint_type: string;
  readonly enabled: boolean;
  readonly attached: boolean;
  readonly attached_at_time_s: number;
  readonly active_handle: {
    readonly slot: number;
    readonly generation: Uint64String;
    readonly valid: boolean;
  };
  readonly attached_body: {
    readonly robot_name: string;
    readonly link_name: string;
    readonly is_world: boolean;
  } | null;
  readonly wrench: {
    readonly valid: boolean;
    readonly wrench_validity: string;
    readonly invalid_reason: string;
    readonly constraint_type: string;
    readonly measured_time_s: number;
    readonly linear_forces_observable: boolean;
    readonly rotational_moments_observable: boolean;
    readonly pad_origin_world: Vec3;
    readonly pad_normal_world: Vec3;
    readonly force_world_n: Vec3;
    readonly torque_world_nm: Vec3;
    readonly normal_force_signed_n: number;
    readonly normal_tension_n: number;
    readonly tangential_shear_n: number;
    readonly total_force_n: number;
    readonly twist_moment_signed_nm: number;
    readonly peel_moment_nm: number;
    readonly twist_moment_nm: number;
    readonly total_torque_nm: number;
  };
  readonly overload: {
    readonly status: string;
    readonly overload_elapsed_s: number;
    readonly overload_break_time_s: number;
    readonly normal_tension_exceeded: boolean;
    readonly tangential_shear_exceeded: boolean;
    readonly total_force_exceeded: boolean;
    readonly peel_moment_exceeded: boolean;
    readonly twist_moment_exceeded: boolean;
    readonly total_torque_exceeded: boolean;
    readonly overload_break_count: Uint64String;
    readonly last_overload_break_time_s: number;
    readonly observation_fault_active: boolean;
    readonly observation_fault_reason: string;
  };
}

export interface VizFrame {
  readonly type: "viz_frame";
  readonly protocol_version: typeof VIZ_PROTOCOL_VERSION;
  readonly session_id: string;
  readonly bundle_digest: string;
  readonly descriptor_sha256: string;
  readonly compiled_xml_sha256: string;
  readonly state_epoch: Uint64String;
  readonly frame_seq: Uint64String;
  readonly episode: Uint64String;
  readonly tick: Uint64String;
  readonly sim_time_s: number;
  readonly fixed_time_step_s: number;
  readonly host_monotonic_ns: Uint64String;
  readonly delivery_kind: DeliveryKind;
  readonly paused: boolean;
  readonly faulted: boolean;
  readonly state_valid: boolean;
  readonly preview_f32: boolean;
  readonly links: readonly VizLinkFrame[];
  readonly joints: readonly VizJointFrame[];
  readonly contacts: readonly VizContactFrame[];
  readonly attachment_pads: readonly VizAttachmentPadFrame[];
}

export interface VizFramesDocument {
  readonly protocol_version: typeof VIZ_PROTOCOL_VERSION;
  readonly bundle_digest: string;
  readonly frame_count: number;
  readonly frames: readonly VizFrame[];
}

export interface VizSampleEntry {
  readonly sample_id: string;
  readonly title: string;
  readonly description: string;
  readonly path: string;
  readonly build_real_precision?: string;
  readonly summary?: {
    readonly link_count: number;
    readonly joint_count: number;
    readonly collision_shape_count: number;
    readonly unique_mesh_count: number;
    readonly terrain_box_count: number;
    readonly camera_count: number;
    readonly attachment_pad_count: number;
    readonly max_contact_count: number;
  };
}

export interface VizCatalog {
  readonly protocol_version: typeof VIZ_PROTOCOL_VERSION;
  readonly samples: readonly VizSampleEntry[];
}
