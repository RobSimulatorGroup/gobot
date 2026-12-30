# The gobot is a robot simulation platform.
# Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
# SPDX-License-Identifier: Apache-2.0

"""Backend-neutral physical visualization data schema (gobot.viz.v1).

Key invariants:
- Static scene descriptors provide topology, collision geometry, local shape transforms,
  cameras, attachment pads, and terrain boxes ONLY.
- Runtime observations (`SceneBundleRuntime.get_observation()`) are the sole authoritative
  source of initial (`tick=0`), dynamic, and post-reset link display poses.
- All 64-bit unsigned identifiers, nanosecond timestamps, and monotonic counters are encoded
  as lossless base-10 strings so JavaScript / JSON clients never lose precision above 2^53 - 1.
- Staged mesh payloads are sourced exclusively from verified in-memory bundle bytes via
  `SceneBundleRuntime.get_verified_asset_bytes()` with zero post-verify disk re-reads.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import re
from typing import Any

VIZ_PROTOCOL_VERSION = "gobot.viz.v1"
_UINT64_MAX = (1 << 64) - 1
_DECIMAL_UINT_RE = re.compile(r"^(?:0|[1-9][0-9]*)$")
_VALID_DELIVERY_KINDS = frozenset({"snapshot", "stream", "command_result", "state_change"})
_VALID_SHAPE_TYPES = frozenset({"box", "sphere", "cylinder", "capsule", "mesh", "plane"})


@dataclass(frozen=True)
class SceneIndexMaps:
    """Compact deterministic indices mapping descriptor entities to dynamic frame slots."""

    robot_index_by_name: dict[str, int]
    link_index_by_pair: dict[tuple[str, str], int]
    link_stable_id_by_index: list[str]
    joint_index_by_pair: dict[tuple[str, str], int]
    joint_stable_id_by_index: list[str]
    pad_index_by_pair: dict[tuple[str, str], int]
    pad_stable_id_by_index: list[str]


def uint64_to_decimal_str(value: Any, field_name: str) -> str:
    """Convert an unsigned 64-bit integer to a lossless base-10 string."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be an integer, got {type(value).__name__}")
    if value < 0 or value > _UINT64_MAX:
        raise ValueError(f"{field_name} out of uint64 range: {value}")
    return str(value)


def validate_uint64_str(value: Any, field_name: str) -> int:
    """Validate a base-10 uint64 string and return its integer value."""
    if not isinstance(value, str) or not _DECIMAL_UINT_RE.match(value):
        raise ValueError(f"{field_name} must be a canonical decimal uint64 string, got {value!r}")
    parsed = int(value, 10)
    if parsed < 0 or parsed > _UINT64_MAX:
        raise ValueError(f"{field_name} exceeds uint64 max: {value!r}")
    return parsed


def _finite_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a finite number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{field_name} must be finite, got {out!r}")
    return out


def _finite_vec(values: Any, length: int, field_name: str) -> list[float]:
    if not isinstance(values, (list, tuple)) or len(values) != length:
        raise ValueError(f"{field_name} must have length {length}")
    return [_finite_float(v, f"{field_name}[{idx}]") for idx, v in enumerate(values)]


def _normalize_pose(pose: dict[str, Any], field_name: str) -> dict[str, list[float]]:
    if not isinstance(pose, dict):
        raise ValueError(f"{field_name} must be an object")
    return {
        "position_m": _finite_vec(pose.get("position_m"), 3, f"{field_name}.position_m"),
        "quaternion_wxyz": _finite_vec(pose.get("quaternion_wxyz"), 4, f"{field_name}.quaternion_wxyz"),
    }


def _identity_dict(obj: dict[str, Any]) -> dict[str, Any]:
    nested = obj.get("identity")
    return nested if isinstance(nested, dict) else obj


def _extract_collision_shape(
    shape: dict[str, Any],
    *,
    is_static_world_shape: bool,
    verified_mesh_map: dict[str, tuple[str, bytes, int, int]],
    runtime: Any,
    field_prefix: str,
) -> dict[str, Any]:
    identity = _identity_dict(shape)
    shape_type = str(shape.get("type", ""))
    if shape_type not in _VALID_SHAPE_TYPES:
        raise ValueError(f"{field_prefix}.type unsupported: {shape_type!r}")

    mesh_sha256 = str(shape.get("mesh_asset_sha256", "") or "")
    mesh_relpath = str(shape.get("mesh_asset_relpath", "") or "")
    if shape_type == "mesh":
        if not mesh_relpath or not mesh_sha256:
            raise ValueError(f"{field_prefix}: mesh shape missing relpath or sha256")
        if mesh_sha256 not in verified_mesh_map:
            raw = runtime.get_verified_asset_bytes(mesh_relpath)
            if raw is None:
                raise ValueError(
                    f"{field_prefix}: verified asset payload missing in runtime memory: {mesh_relpath!r}"
                )
            actual_sha256 = hashlib.sha256(raw).hexdigest()
            if actual_sha256 != mesh_sha256:
                raise ValueError(
                    f"{field_prefix}: verified asset SHA-256 mismatch for {mesh_relpath!r}: "
                    f"expected {mesh_sha256}, got {actual_sha256}"
                )
            verified_mesh_map[mesh_sha256] = (
                mesh_relpath,
                bytes(raw),
                int(shape.get("mesh_vertex_count", 0)),
                int(shape.get("mesh_index_count", 0)),
            )

    out: dict[str, Any] = {
        "name": str(identity.get("name", "")),
        "stable_id": uint64_to_decimal_str(identity.get("stable_id"), f"{field_prefix}.stable_id"),
        "stable_key": str(identity.get("stable_key", "")),
        "scene_path": str(identity.get("scene_path", "")),
        "type": shape_type,
        "convex": bool(shape.get("convex", True)),
        "disabled": bool(shape.get("disabled", False)),
        "local_pose": _normalize_pose(shape.get("local_pose", {}), f"{field_prefix}.local_pose"),
        "box_size_m": _finite_vec(shape.get("box_size_m", [0.0, 0.0, 0.0]), 3, f"{field_prefix}.box_size_m"),
        "radius_m": _finite_float(shape.get("radius_m", 0.0), f"{field_prefix}.radius_m"),
        "height_m": _finite_float(shape.get("height_m", 0.0), f"{field_prefix}.height_m"),
        "mesh_sha256": mesh_sha256,
        "mesh_relpath": mesh_relpath,
        "mesh_vertex_count": int(shape.get("mesh_vertex_count", 0)),
        "mesh_index_count": int(shape.get("mesh_index_count", 0)),
        "collision_layer": int(shape.get("collision_layer", 1)),
        "collision_mask": int(shape.get("collision_mask", 1)),
    }
    if is_static_world_shape:
        out["world_pose"] = _normalize_pose(shape.get("world_pose", {}), f"{field_prefix}.world_pose")
    return out


def build_viz_scene(runtime: Any) -> tuple[dict[str, Any], dict[str, bytes], SceneIndexMaps]:
    """Extract a static gobot.viz.v1 scene manifest and verified mesh payloads from a loaded runtime.

    Never reads from disk; consumes only `get_bundle_info()`, `get_descriptor()`,
    `list_verified_assets()`, and `get_verified_asset_bytes()`.
    """
    if not getattr(runtime, "is_loaded", False):
        raise ValueError("SceneBundleRuntime is not loaded")

    bundle_info = runtime.get_bundle_info()
    descriptor = runtime.get_descriptor()
    if not isinstance(bundle_info, dict) or not isinstance(descriptor, dict):
        raise ValueError("SceneBundleRuntime bundle info or descriptor unavailable")

    verified_mesh_map: dict[str, tuple[str, bytes, int, int]] = {}
    robot_index_by_name: dict[str, int] = {}
    link_index_by_pair: dict[tuple[str, str], int] = {}
    link_stable_id_by_index: list[str] = []
    joint_index_by_pair: dict[tuple[str, str], int] = {}
    joint_stable_id_by_index: list[str] = []
    pad_index_by_pair: dict[tuple[str, str], int] = {}
    pad_stable_id_by_index: list[str] = []

    robots_out: list[dict[str, Any]] = []
    next_link_index = 0
    next_joint_index = 0
    next_pad_index = 0

    for robot_idx, robot in enumerate(descriptor.get("robots", [])):
        r_id = _identity_dict(robot)
        robot_name = str(r_id.get("name", ""))
        if not robot_name or robot_name in robot_index_by_name:
            raise ValueError(f"Duplicate or empty robot name in descriptor: {robot_name!r}")
        robot_index_by_name[robot_name] = robot_idx

        links_out: list[dict[str, Any]] = []
        for link in robot.get("links", []):
            l_id = _identity_dict(link)
            link_name = str(l_id.get("name", ""))
            pair = (robot_name, link_name)
            if not link_name or pair in link_index_by_pair:
                raise ValueError(f"Duplicate or empty link in descriptor: {pair!r}")
            link_idx = next_link_index
            next_link_index += 1
            link_index_by_pair[pair] = link_idx

            link_stable_id = uint64_to_decimal_str(
                l_id.get("stable_id"), f"robots[{robot_idx}].links[{link_name}].stable_id"
            )
            link_stable_id_by_index.append(link_stable_id)

            shapes_out = [
                _extract_collision_shape(
                    shape,
                    is_static_world_shape=False,
                    verified_mesh_map=verified_mesh_map,
                    runtime=runtime,
                    field_prefix=f"robots[{robot_name}].links[{link_name}].collision_shapes[{s_idx}]",
                )
                for s_idx, shape in enumerate(link.get("collision_shapes", []))
            ]

            inertial = link.get("inertial", {})
            links_out.append(
                {
                    "link_index": link_idx,
                    "robot_index": robot_idx,
                    "robot_name": robot_name,
                    "name": link_name,
                    "stable_id": link_stable_id,
                    "stable_key": str(l_id.get("stable_key", "")),
                    "scene_path": str(l_id.get("scene_path", "")),
                    "role": str(link.get("role", "physical")),
                    "authored_assembly_world_pose": _normalize_pose(
                        link.get("world_pose", {}),
                        f"robots[{robot_name}].links[{link_name}].world_pose",
                    ),
                    "inertial": {
                        "has_inertial": bool(inertial.get("has_inertial", False)),
                        "mass_kg": _finite_float(inertial.get("mass_kg", 0.0), "inertial.mass_kg"),
                        "com_m": _finite_vec(inertial.get("com_m", [0.0, 0.0, 0.0]), 3, "inertial.com_m"),
                    },
                    "collision_shapes": shapes_out,
                }
            )

        joints_out: list[dict[str, Any]] = []
        for joint in robot.get("joints", []):
            j_id = _identity_dict(joint)
            joint_name = str(j_id.get("name", ""))
            pair = (robot_name, joint_name)
            if not joint_name or pair in joint_index_by_pair:
                raise ValueError(f"Duplicate or empty joint in descriptor: {pair!r}")
            joint_idx = next_joint_index
            next_joint_index += 1
            joint_index_by_pair[pair] = joint_idx

            joint_stable_id = uint64_to_decimal_str(
                j_id.get("stable_id"), f"robots[{robot_name}].joints[{joint_name}].stable_id"
            )
            joint_stable_id_by_index.append(joint_stable_id)
            limits = joint.get("limits", {})
            actuator = joint.get("actuator", {})
            joints_out.append(
                {
                    "joint_index": joint_idx,
                    "robot_index": robot_idx,
                    "robot_name": robot_name,
                    "name": joint_name,
                    "stable_id": joint_stable_id,
                    "stable_key": str(j_id.get("stable_key", "")),
                    "scene_path": str(j_id.get("scene_path", "")),
                    "joint_type": str(joint.get("joint_type", "")),
                    "parent_link": str(joint.get("parent_link", "")),
                    "child_link": str(joint.get("child_link", "")),
                    "axis": _finite_vec(joint.get("axis", [1.0, 0.0, 0.0]), 3, f"joint[{joint_name}].axis"),
                    "limits": {
                        "lower": _finite_float(limits.get("lower", 0.0), "limits.lower"),
                        "upper": _finite_float(limits.get("upper", 0.0), "limits.upper"),
                        "effort": _finite_float(limits.get("effort", 0.0), "limits.effort"),
                        "velocity": _finite_float(limits.get("velocity", 0.0), "limits.velocity"),
                    },
                    "drive_mode": str(actuator.get("drive_mode", "passive")),
                }
            )

        pads_out: list[dict[str, Any]] = []
        for pad in robot.get("attachment_pads", []):
            p_id = _identity_dict(pad)
            pad_name = str(p_id.get("name", ""))
            pair = (robot_name, pad_name)
            if not pad_name or pair in pad_index_by_pair:
                raise ValueError(f"Duplicate or empty attachment pad in descriptor: {pair!r}")
            pad_idx = next_pad_index
            next_pad_index += 1
            pad_index_by_pair[pair] = pad_idx

            pad_stable_id = uint64_to_decimal_str(
                p_id.get("stable_id"), f"robots[{robot_name}].attachment_pads[{pad_name}].stable_id"
            )
            pad_stable_id_by_index.append(pad_stable_id)
            host_link_name = str(pad.get("host_link_name", ""))
            host_link_index = link_index_by_pair.get((robot_name, host_link_name), -1)
            if host_link_index < 0:
                raise ValueError(
                    f"Attachment pad {pair!r} references unknown host link {host_link_name!r}"
                )
            overload_limits = pad.get("overload_limits", {})
            pads_out.append(
                {
                    "pad_index": pad_idx,
                    "robot_index": robot_idx,
                    "robot_name": robot_name,
                    "name": pad_name,
                    "host_link_name": host_link_name,
                    "host_link_index": host_link_index,
                    "stable_id": pad_stable_id,
                    "stable_key": str(p_id.get("stable_key", "")),
                    "scene_path": str(p_id.get("scene_path", "")),
                    "enabled": bool(pad.get("enabled", True)),
                    "mechanism": str(pad.get("mechanism", "vacuum")),
                    "constraint_type": str(pad.get("constraint_type", "weld")),
                    "local_pose": _normalize_pose(
                        pad.get("local_pose", {}), f"attachment_pad[{pad_name}].local_pose"
                    ),
                    "pad_normal_local": _finite_vec(
                        pad.get("pad_normal_local", [0.0, 0.0, 1.0]),
                        3,
                        f"attachment_pad[{pad_name}].pad_normal_local",
                    ),
                    "pad_radius_m": _finite_float(pad.get("pad_radius_m", 0.025), "pad_radius_m"),
                    "contact_point_offsets_m": [
                        _finite_vec(pt, 3, f"attachment_pad[{pad_name}].contact_point_offsets_m[{i}]")
                        for i, pt in enumerate(pad.get("contact_point_offsets_m", []))
                    ],
                    "overload_limits": {
                        "max_normal_tension_n": _finite_float(
                            overload_limits.get("max_normal_tension_n", 0.0), "max_normal_tension_n"
                        ),
                        "max_tangential_shear_n": _finite_float(
                            overload_limits.get("max_tangential_shear_n", 0.0), "max_tangential_shear_n"
                        ),
                        "max_total_force_n": _finite_float(
                            overload_limits.get("max_total_force_n", 0.0), "max_total_force_n"
                        ),
                        "max_peel_moment_nm": _finite_float(
                            overload_limits.get("max_peel_moment_nm", 0.0), "max_peel_moment_nm"
                        ),
                        "max_twist_moment_nm": _finite_float(
                            overload_limits.get("max_twist_moment_nm", 0.0), "max_twist_moment_nm"
                        ),
                        "max_total_torque_nm": _finite_float(
                            overload_limits.get("max_total_torque_nm", 0.0), "max_total_torque_nm"
                        ),
                        "overload_break_time_s": _finite_float(
                            overload_limits.get("overload_break_time_s", 0.0), "overload_break_time_s"
                        ),
                    },
                }
            )

        robots_out.append(
            {
                "robot_index": robot_idx,
                "name": robot_name,
                "stable_id": uint64_to_decimal_str(r_id.get("stable_id"), f"robots[{robot_idx}].stable_id"),
                "stable_key": str(r_id.get("stable_key", "")),
                "scene_path": str(r_id.get("scene_path", "")),
                "standalone_rigid_body": bool(robot.get("standalone_rigid_body", False)),
                "links": links_out,
                "joints": joints_out,
                "attachment_pads": pads_out,
            }
        )

    static_shapes_out = [
        _extract_collision_shape(
            shape,
            is_static_world_shape=True,
            verified_mesh_map=verified_mesh_map,
            runtime=runtime,
            field_prefix=f"loose_collision_shapes[{idx}]",
        )
        for idx, shape in enumerate(descriptor.get("loose_collision_shapes", []))
    ]

    terrain_boxes_out: list[dict[str, Any]] = []
    warnings_out: list[dict[str, Any]] = []
    for t_idx, terrain in enumerate(descriptor.get("terrains", [])):
        t_id = _identity_dict(terrain)
        t_name = str(t_id.get("name", f"terrain_{t_idx}"))
        t_stable_id = uint64_to_decimal_str(t_id.get("stable_id"), f"terrains[{t_idx}].stable_id")
        hf_count = int(terrain.get("heightfield_count", 0))
        mp_count = int(terrain.get("mesh_patch_count", 0))
        if hf_count > 0 or mp_count > 0:
            warnings_out.append(
                {
                    "code": "terrain_heightfield_omitted",
                    "terrain_name": t_name,
                    "terrain_stable_id": t_stable_id,
                    "heightfield_count": hf_count,
                    "mesh_patch_count": mp_count,
                    "message": (
                        f"Terrain '{t_name}' contains {hf_count} heightfield(s) and {mp_count} "
                        "mesh patch(es) not serialized in SceneDescriptor v1; only terrain boxes are shown."
                    ),
                }
            )
        for b_idx, box in enumerate(terrain.get("boxes", [])):
            terrain_boxes_out.append(
                {
                    "terrain_name": t_name,
                    "terrain_stable_id": t_stable_id,
                    "box_index": b_idx,
                    "world_pose": _normalize_pose(
                        box.get("world_pose", {}), f"terrains[{t_name}].boxes[{b_idx}].world_pose"
                    ),
                    "size_m": _finite_vec(
                        box.get("size_m", [1.0, 1.0, 1.0]), 3, f"terrains[{t_name}].boxes[{b_idx}].size_m"
                    ),
                }
            )

    cameras_out: list[dict[str, Any]] = []
    for c_idx, cam in enumerate(descriptor.get("cameras", [])):
        c_id = _identity_dict(cam)
        parent_robot = str(cam.get("parent_robot_name", "") or "")
        parent_link = str(cam.get("parent_link_name", "") or "")
        parent_link_index = -1
        local_pose = None
        if parent_robot and parent_link:
            parent_link_index = link_index_by_pair.get((parent_robot, parent_link), -1)
            if parent_link_index < 0:
                raise ValueError(
                    f"Camera[{c_idx}] references unknown parent link ({parent_robot!r}, {parent_link!r})"
                )
            if cam.get("local_pose_in_parent_link") is not None:
                local_pose = _normalize_pose(
                    cam["local_pose_in_parent_link"], f"cameras[{c_idx}].local_pose_in_parent_link"
                )
        intr = cam.get("intrinsics", {})
        extr = cam.get("extrinsics", {})
        cameras_out.append(
            {
                "camera_index": c_idx,
                "name": str(c_id.get("name", f"camera_{c_idx}")),
                "frame_id": str(cam.get("frame_id", "")),
                "stable_id": uint64_to_decimal_str(c_id.get("stable_id"), f"cameras[{c_idx}].stable_id"),
                "stable_key": str(c_id.get("stable_key", "")),
                "scene_path": str(c_id.get("scene_path", "")),
                "parent_robot_name": parent_robot,
                "parent_link_name": parent_link,
                "parent_link_index": parent_link_index,
                "local_pose_in_parent_link": local_pose,
                "world_pose": _normalize_pose(cam.get("world_pose", {}), f"cameras[{c_idx}].world_pose"),
                "intrinsics": {
                    "width": int(intr.get("width", 640)),
                    "height": int(intr.get("height", 480)),
                    "fx": _finite_float(intr.get("fx", 0.0), "intrinsics.fx"),
                    "fy": _finite_float(intr.get("fy", 0.0), "intrinsics.fy"),
                    "cx": _finite_float(intr.get("cx", 0.0), "intrinsics.cx"),
                    "cy": _finite_float(intr.get("cy", 0.0), "intrinsics.cy"),
                    "z_near": _finite_float(intr.get("z_near", 0.05), "intrinsics.z_near"),
                    "z_far": _finite_float(intr.get("z_far", 100.0), "intrinsics.z_far"),
                    "fov_y_deg": _finite_float(intr.get("fov_y_deg", 60.0), "intrinsics.fov_y_deg"),
                    "optical_frame": str(intr.get("optical_frame", "opengl")),
                    "intrinsics_mode": str(intr.get("intrinsics_mode", "field_of_view")),
                },
                "extrinsics": {
                    "optical_frame": str(extr.get("optical_frame", "opengl")),
                    "world_position_m": _finite_vec(
                        extr.get("world_position_m", [0.0, 0.0, 0.0]), 3, "extrinsics.world_position_m"
                    ),
                    "world_from_camera_gl": _finite_vec(
                        extr.get("world_from_camera_gl", [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]),
                        16,
                        "extrinsics.world_from_camera_gl",
                    ),
                },
                "stereo_baseline_m": _finite_float(cam.get("stereo_baseline_m", 0.0), "stereo_baseline_m"),
            }
        )

    mesh_assets_out: list[dict[str, Any]] = []
    mesh_payloads_out: dict[str, bytes] = {}
    for sha256 in sorted(verified_mesh_map):
        relpath, raw_bytes, v_count, i_count = verified_mesh_map[sha256]
        mesh_assets_out.append(
            {
                "sha256": sha256,
                "relpath": relpath,
                "vertex_count": v_count,
                "index_count": i_count,
                "bytes": len(raw_bytes),
            }
        )
        mesh_payloads_out[relpath] = raw_bytes

    physics_settings = descriptor.get("physics_settings", {})
    scene_doc: dict[str, Any] = {
        "protocol_version": VIZ_PROTOCOL_VERSION,
        "bundle_digest": str(bundle_info.get("manifest_sha256", "")),
        "descriptor_sha256": str(bundle_info.get("descriptor_sha256", "")),
        "compiled_xml_sha256": str(bundle_info.get("compiled_mujoco_xml_sha256", "")),
        "build_real_precision": str(bundle_info.get("build_real_precision", "")),
        "preview_f32": bool(bundle_info.get("preview_f32", False)),
        "conventions": {
            "units": "si_metric",
            "up_axis": "z",
            "quaternion_order": "wxyz",
            "uint64_encoding": "decimal_string",
            "authoritative_display_pose_source": "runtime_observation",
        },
        "physics": {
            "gravity_mps2": _finite_vec(
                physics_settings.get("gravity_mps2", [0.0, 0.0, -9.81]), 3, "physics.gravity_mps2"
            ),
            "fixed_time_step_s": _finite_float(
                physics_settings.get("fixed_time_step_s", 0.002), "physics.fixed_time_step_s"
            ),
        },
        "warnings": warnings_out,
        "mesh_assets": mesh_assets_out,
        "robots": robots_out,
        "static_shapes": static_shapes_out,
        "terrain_boxes": terrain_boxes_out,
        "cameras": cameras_out,
    }
    index_maps = SceneIndexMaps(
        robot_index_by_name=robot_index_by_name,
        link_index_by_pair=link_index_by_pair,
        link_stable_id_by_index=link_stable_id_by_index,
        joint_index_by_pair=joint_index_by_pair,
        joint_stable_id_by_index=joint_stable_id_by_index,
        pad_index_by_pair=pad_index_by_pair,
        pad_stable_id_by_index=pad_stable_id_by_index,
    )
    validate_viz_scene(scene_doc)
    return scene_doc, mesh_payloads_out, index_maps


def build_viz_frame(
    obs: dict[str, Any],
    index_maps: SceneIndexMaps,
    *,
    session_id: str,
    state_epoch: int,
    frame_seq: int,
    host_monotonic_ns: int,
    delivery_kind: str = "snapshot",
) -> dict[str, Any]:
    """Convert a `SceneBundleRuntime.get_observation()` dict into a lossless gobot.viz.v1 frame."""
    if delivery_kind not in _VALID_DELIVERY_KINDS:
        raise ValueError(f"Unsupported delivery_kind: {delivery_kind!r}")
    if not obs.get("loaded", False):
        raise ValueError("Observation is not from a loaded SceneBundleRuntime")

    links_out: list[dict[str, Any] | None] = [None] * len(index_maps.link_stable_id_by_index)
    joints_out: list[dict[str, Any] | None] = [None] * len(index_maps.joint_stable_id_by_index)

    for robot in obs.get("robots", []):
        robot_name = str(robot.get("name", ""))
        for link in robot.get("links", []):
            link_name = str(link.get("name", ""))
            pair = (robot_name, link_name)
            if pair not in index_maps.link_index_by_pair:
                raise ValueError(f"Observation link not in static scene: {pair!r}")
            idx = index_maps.link_index_by_pair[pair]
            stable_id = uint64_to_decimal_str(link.get("stable_id"), f"link[{pair}].stable_id")
            if stable_id != index_maps.link_stable_id_by_index[idx]:
                raise ValueError(
                    f"Observation link {pair!r} stable_id {stable_id} != static {index_maps.link_stable_id_by_index[idx]}"
                )
            links_out[idx] = {
                "link_index": idx,
                "robot_name": robot_name,
                "name": link_name,
                "stable_id": stable_id,
                "position_m": _finite_vec(link.get("position_m"), 3, f"link[{pair}].position_m"),
                "quaternion_wxyz": _finite_vec(
                    link.get("quaternion_wxyz"), 4, f"link[{pair}].quaternion_wxyz"
                ),
                "linear_velocity_world_mps": _finite_vec(
                    link.get("linear_velocity_world_mps"), 3, f"link[{pair}].linear_velocity_world_mps"
                ),
                "angular_velocity_world_radps": _finite_vec(
                    link.get("angular_velocity_world_radps"), 3, f"link[{pair}].angular_velocity_world_radps"
                ),
            }

        for joint in robot.get("joints", []):
            joint_name = str(joint.get("name", ""))
            pair = (robot_name, joint_name)
            if pair not in index_maps.joint_index_by_pair:
                raise ValueError(f"Observation joint not in static scene: {pair!r}")
            idx = index_maps.joint_index_by_pair[pair]
            stable_id = uint64_to_decimal_str(joint.get("stable_id"), f"joint[{pair}].stable_id")
            if stable_id != index_maps.joint_stable_id_by_index[idx]:
                raise ValueError(
                    f"Observation joint {pair!r} stable_id {stable_id} != static {index_maps.joint_stable_id_by_index[idx]}"
                )
            joints_out[idx] = {
                "joint_index": idx,
                "robot_name": robot_name,
                "name": joint_name,
                "stable_id": stable_id,
                "position": _finite_float(joint.get("position", 0.0), f"joint[{pair}].position"),
                "velocity": _finite_float(joint.get("velocity", 0.0), f"joint[{pair}].velocity"),
                "effort": _finite_float(joint.get("effort", 0.0), f"joint[{pair}].effort"),
                "applied_effort": _finite_float(
                    joint.get("applied_effort", 0.0), f"joint[{pair}].applied_effort"
                ),
                "control_mode": str(joint.get("control_mode", "passive")),
                "target_position": _finite_float(
                    joint.get("target_position", 0.0), f"joint[{pair}].target_position"
                ),
                "target_velocity": _finite_float(
                    joint.get("target_velocity", 0.0), f"joint[{pair}].target_velocity"
                ),
                "target_effort": _finite_float(
                    joint.get("target_effort", 0.0), f"joint[{pair}].target_effort"
                ),
                "tracking_error": _finite_float(
                    joint.get("tracking_error", 0.0), f"joint[{pair}].tracking_error"
                ),
                "effort_saturated": bool(joint.get("effort_saturated", False)),
            }

    if any(item is None for item in links_out):
        missing = [i for i, item in enumerate(links_out) if item is None]
        raise ValueError(f"Observation missing static links at indices: {missing}")
    if any(item is None for item in joints_out):
        missing = [i for i, item in enumerate(joints_out) if item is None]
        raise ValueError(f"Observation missing static joints at indices: {missing}")

    contacts_out: list[dict[str, Any]] = []
    for c_idx, c in enumerate(obs.get("contacts", [])):
        contacts_out.append(
            {
                "robot_name": str(c.get("robot_name", "")),
                "link_name": str(c.get("link_name", "")),
                "other_robot_name": str(c.get("other_robot_name", "")),
                "other_link_name": str(c.get("other_link_name", "")),
                "shape_name": str(c.get("shape_name", "")),
                "shape_path": str(c.get("shape_path", "")),
                "shape_stable_id": uint64_to_decimal_str(
                    c.get("shape_stable_id", 0), f"contacts[{c_idx}].shape_stable_id"
                ),
                "other_shape_name": str(c.get("other_shape_name", "")),
                "other_shape_path": str(c.get("other_shape_path", "")),
                "other_shape_stable_id": uint64_to_decimal_str(
                    c.get("other_shape_stable_id", 0), f"contacts[{c_idx}].other_shape_stable_id"
                ),
                "position_m": _finite_vec(c.get("position_m"), 3, f"contacts[{c_idx}].position_m"),
                "normal": _finite_vec(c.get("normal"), 3, f"contacts[{c_idx}].normal"),
                "force_n": _finite_vec(c.get("force_n"), 3, f"contacts[{c_idx}].force_n"),
                "tangent_force_n": _finite_vec(
                    c.get("tangent_force_n"), 3, f"contacts[{c_idx}].tangent_force_n"
                ),
                "torque_nm": _finite_vec(c.get("torque_nm"), 3, f"contacts[{c_idx}].torque_nm"),
                "normal_force_n": _finite_float(
                    c.get("normal_force_n", 0.0), f"contacts[{c_idx}].normal_force_n"
                ),
                "normal_impulse_ns": _finite_float(
                    c.get("normal_impulse_ns", 0.0), f"contacts[{c_idx}].normal_impulse_ns"
                ),
                "distance_m": _finite_float(c.get("distance_m", 0.0), f"contacts[{c_idx}].distance_m"),
            }
        )

    pads_out: list[dict[str, Any] | None] = [None] * len(index_maps.pad_stable_id_by_index)
    for pad in obs.get("attachment_pads", []):
        pair = (str(pad.get("robot_name", "")), str(pad.get("pad_name", "")))
        if pair not in index_maps.pad_index_by_pair:
            raise ValueError(f"Observation attachment_pad not in static scene: {pair!r}")
        idx = index_maps.pad_index_by_pair[pair]
        stable_id = uint64_to_decimal_str(pad.get("stable_id"), f"pad[{pair}].stable_id")
        if stable_id != index_maps.pad_stable_id_by_index[idx]:
            raise ValueError(
                f"Observation pad {pair!r} stable_id {stable_id} != static {index_maps.pad_stable_id_by_index[idx]}"
            )
        wrench = pad.get("wrench", {})
        overload = pad.get("overload", {})
        handle = pad.get("active_handle", {})
        attached_body = pad.get("attached_body")
        wrench_validity = str(wrench.get("wrench_validity", "unattached"))
        pads_out[idx] = {
            "pad_index": idx,
            "robot_name": pair[0],
            "pad_name": pair[1],
            "host_link_name": str(pad.get("host_link_name", "")),
            "stable_id": stable_id,
            "stable_key": str(pad.get("stable_key", "")),
            "mechanism": str(pad.get("mechanism", "vacuum")),
            "constraint_type": str(pad.get("constraint_type", "weld")),
            "enabled": bool(pad.get("enabled", True)),
            "attached": bool(pad.get("attached", False)),
            "attached_at_time_s": _finite_float(pad.get("attached_at_time_s", 0.0), "attached_at_time_s"),
            "active_handle": {
                "slot": int(handle.get("slot", 0)),
                "generation": uint64_to_decimal_str(
                    handle.get("generation", 0), f"pad[{pair}].active_handle.generation"
                ),
                "valid": bool(handle.get("valid", False)),
            },
            "attached_body": (
                {
                    "robot_name": str(attached_body.get("robot_name", "")),
                    "link_name": str(attached_body.get("link_name", "")),
                    "is_world": bool(attached_body.get("is_world", False)),
                }
                if isinstance(attached_body, dict)
                else None
            ),
            "wrench": {
                "valid": wrench_validity == "valid",
                "wrench_validity": wrench_validity,
                "invalid_reason": str(wrench.get("invalid_reason", "none")),
                "constraint_type": str(wrench.get("constraint_type", "weld")),
                "measured_time_s": _finite_float(wrench.get("measured_time_s", 0.0), "measured_time_s"),
                "linear_forces_observable": bool(wrench.get("linear_forces_observable", False)),
                "rotational_moments_observable": bool(wrench.get("rotational_moments_observable", False)),
                "pad_origin_world": _finite_vec(
                    wrench.get("pad_origin_world", [0.0, 0.0, 0.0]), 3, "pad_origin_world"
                ),
                "pad_normal_world": _finite_vec(
                    wrench.get("pad_normal_world", [0.0, 0.0, 1.0]), 3, "pad_normal_world"
                ),
                "force_world_n": _finite_vec(wrench.get("force_world", [0.0, 0.0, 0.0]), 3, "force_world"),
                "torque_world_nm": _finite_vec(
                    wrench.get("total_torque_at_ref_world", [0.0, 0.0, 0.0]), 3, "total_torque_at_ref_world"
                ),
                "normal_force_signed_n": _finite_float(
                    wrench.get("normal_force_signed_n", 0.0), "normal_force_signed_n"
                ),
                "normal_tension_n": _finite_float(wrench.get("normal_tension_n", 0.0), "normal_tension_n"),
                "tangential_shear_n": _finite_float(
                    wrench.get("tangential_shear_n", 0.0), "tangential_shear_n"
                ),
                "total_force_n": _finite_float(wrench.get("total_force_n", 0.0), "total_force_n"),
                "twist_moment_signed_nm": _finite_float(
                    wrench.get("twist_moment_signed_nm", 0.0), "twist_moment_signed_nm"
                ),
                "peel_moment_nm": _finite_float(wrench.get("peel_moment_nm", 0.0), "peel_moment_nm"),
                "twist_moment_nm": _finite_float(wrench.get("twist_moment_nm", 0.0), "twist_moment_nm"),
                "total_torque_nm": _finite_float(wrench.get("total_torque_nm", 0.0), "total_torque_nm"),
            },
            "overload": {
                "status": str(overload.get("status", "unattached")),
                "overload_elapsed_s": _finite_float(
                    overload.get("overload_elapsed_s", 0.0), "overload_elapsed_s"
                ),
                "overload_break_time_s": _finite_float(
                    overload.get("overload_break_time_s", 0.0), "overload_break_time_s"
                ),
                "normal_tension_exceeded": bool(overload.get("normal_tension_exceeded", False)),
                "tangential_shear_exceeded": bool(overload.get("tangential_shear_exceeded", False)),
                "total_force_exceeded": bool(overload.get("total_force_exceeded", False)),
                "peel_moment_exceeded": bool(overload.get("peel_moment_exceeded", False)),
                "twist_moment_exceeded": bool(overload.get("twist_moment_exceeded", False)),
                "total_torque_exceeded": bool(overload.get("total_torque_exceeded", False)),
                "overload_break_count": uint64_to_decimal_str(
                    overload.get("overload_break_count", 0), "overload_break_count"
                ),
                "last_overload_break_time_s": _finite_float(
                    overload.get("last_overload_break_time_s", 0.0), "last_overload_break_time_s"
                ),
                "observation_fault_active": bool(overload.get("observation_fault_active", False)),
                "observation_fault_reason": str(overload.get("observation_fault_reason", "none")),
            },
        }

    if any(item is None for item in pads_out):
        missing = [i for i, item in enumerate(pads_out) if item is None]
        raise ValueError(f"Observation missing static attachment pads at indices: {missing}")

    frame_doc: dict[str, Any] = {
        "type": "viz_frame",
        "protocol_version": VIZ_PROTOCOL_VERSION,
        "session_id": str(session_id),
        "bundle_digest": str(obs.get("bundle_digest", "")),
        "descriptor_sha256": str(obs.get("descriptor_sha256", "")),
        "compiled_xml_sha256": str(obs.get("compiled_xml_sha256", "")),
        "state_epoch": uint64_to_decimal_str(state_epoch, "state_epoch"),
        "frame_seq": uint64_to_decimal_str(frame_seq, "frame_seq"),
        "episode": uint64_to_decimal_str(obs.get("episode", 0), "episode"),
        "tick": uint64_to_decimal_str(obs.get("tick", 0), "tick"),
        "sim_time_s": _finite_float(obs.get("sim_time_s", 0.0), "sim_time_s"),
        "fixed_time_step_s": _finite_float(obs.get("fixed_time_step_s", 0.0), "fixed_time_step_s"),
        "host_monotonic_ns": uint64_to_decimal_str(host_monotonic_ns, "host_monotonic_ns"),
        "delivery_kind": delivery_kind,
        "paused": bool(obs.get("paused", True)),
        "faulted": bool(obs.get("faulted", False)),
        "state_valid": bool(obs.get("state_valid", False)),
        "preview_f32": bool(obs.get("preview_f32", False)),
        "links": links_out,
        "joints": joints_out,
        "contacts": contacts_out,
        "attachment_pads": pads_out,
    }
    return frame_doc


def validate_viz_scene(scene: dict[str, Any]) -> None:
    """Validate structural invariants of a gobot.viz.v1 static scene manifest."""
    if scene.get("protocol_version") != VIZ_PROTOCOL_VERSION:
        raise ValueError(f"Unsupported protocol_version: {scene.get('protocol_version')!r}")
    if not scene.get("bundle_digest"):
        raise ValueError("viz_scene missing bundle_digest")
    conventions = scene.get("conventions", {})
    if conventions.get("uint64_encoding") != "decimal_string":
        raise ValueError("viz_scene must declare uint64_encoding == 'decimal_string'")
    if conventions.get("authoritative_display_pose_source") != "runtime_observation":
        raise ValueError("viz_scene must declare authoritative_display_pose_source == 'runtime_observation'")

    mesh_hashes = {m["sha256"] for m in scene.get("mesh_assets", [])}
    seen_link_indices: set[int] = set()
    for robot in scene.get("robots", []):
        validate_uint64_str(robot.get("stable_id"), "robot.stable_id")
        for link in robot.get("links", []):
            validate_uint64_str(link.get("stable_id"), "link.stable_id")
            idx = link.get("link_index")
            if not isinstance(idx, int) or idx in seen_link_indices:
                raise ValueError(f"Invalid or duplicate link_index: {idx!r}")
            seen_link_indices.add(idx)
            for shape in link.get("collision_shapes", []):
                validate_uint64_str(shape.get("stable_id"), "shape.stable_id")
                if shape.get("type") == "mesh" and shape.get("mesh_sha256") not in mesh_hashes:
                    raise ValueError(f"Missing mesh_asset entry for sha256={shape.get('mesh_sha256')!r}")
        for joint in robot.get("joints", []):
            validate_uint64_str(joint.get("stable_id"), "joint.stable_id")
        for pad in robot.get("attachment_pads", []):
            validate_uint64_str(pad.get("stable_id"), "pad.stable_id")
    for cam in scene.get("cameras", []):
        validate_uint64_str(cam.get("stable_id"), "camera.stable_id")


def validate_viz_frame(frame: dict[str, Any], scene: dict[str, Any]) -> None:
    """Validate structural and cross-reference invariants of a gobot.viz.v1 frame."""
    if frame.get("protocol_version") != VIZ_PROTOCOL_VERSION:
        raise ValueError(f"Unsupported frame protocol_version: {frame.get('protocol_version')!r}")
    if frame.get("bundle_digest") != scene.get("bundle_digest"):
        raise ValueError("Frame bundle_digest does not match static scene bundle_digest")
    for key in ("state_epoch", "frame_seq", "episode", "tick", "host_monotonic_ns"):
        validate_uint64_str(frame.get(key), f"frame.{key}")
    if frame.get("delivery_kind") not in _VALID_DELIVERY_KINDS:
        raise ValueError(f"Invalid delivery_kind: {frame.get('delivery_kind')!r}")

    expected_links = sum(len(r.get("links", [])) for r in scene.get("robots", []))
    expected_joints = sum(len(r.get("joints", [])) for r in scene.get("robots", []))
    expected_pads = sum(len(r.get("attachment_pads", [])) for r in scene.get("robots", []))

    if len(frame.get("links", [])) != expected_links:
        raise ValueError(f"Frame link count {len(frame.get('links', []))} != static {expected_links}")
    if len(frame.get("joints", [])) != expected_joints:
        raise ValueError(f"Frame joint count {len(frame.get('joints', []))} != static {expected_joints}")
    if len(frame.get("attachment_pads", [])) != expected_pads:
        raise ValueError(f"Frame pad count {len(frame.get('attachment_pads', []))} != static {expected_pads}")

    for link in frame["links"]:
        validate_uint64_str(link.get("stable_id"), "frame.link.stable_id")
        _finite_vec(link.get("position_m"), 3, "frame.link.position_m")
        _finite_vec(link.get("quaternion_wxyz"), 4, "frame.link.quaternion_wxyz")
    for joint in frame["joints"]:
        validate_uint64_str(joint.get("stable_id"), "frame.joint.stable_id")
    for contact in frame.get("contacts", []):
        validate_uint64_str(contact.get("shape_stable_id"), "contact.shape_stable_id")
        validate_uint64_str(contact.get("other_shape_stable_id"), "contact.other_shape_stable_id")
        _finite_vec(contact.get("position_m"), 3, "contact.position_m")
        _finite_vec(contact.get("normal"), 3, "contact.normal")
        _finite_vec(contact.get("force_n"), 3, "contact.force_n")
    for pad in frame["attachment_pads"]:
        validate_uint64_str(pad.get("stable_id"), "frame.pad.stable_id")
        wrench = pad.get("wrench", {})
        for metric in (
            "normal_tension_n",
            "tangential_shear_n",
            "total_force_n",
            "peel_moment_nm",
            "twist_moment_nm",
            "total_torque_nm",
        ):
            _finite_float(wrench.get(metric), f"frame.pad.wrench.{metric}")
        overload = pad.get("overload", {})
        validate_uint64_str(overload.get("overload_break_count"), "frame.pad.overload.overload_break_count")
