# The gobot is a robot simulation platform.
# Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
# SPDX-License-Identifier: Apache-2.0

"""Offline gobot.viz.v1 exporter, parity, and full-contract fixture acceptance tests."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]

import gobot

if str(ROOT / "python") not in sys.path:
    sys.path.append(str(ROOT / "python"))
import gobot_viz


def _has_mujoco_cpu() -> bool:
    return any(
        info.get("name") == "MuJoCo CPU" and info.get("available")
        for info in gobot.backend_infos()
    )


def _find_cli_binary(name: str) -> Path | None:
    env_key_map = {
        "gobot_bundle_run": "GOBOT_BUNDLE_RUN_BIN",
        "gobot_scene_export": "GOBOT_SCENE_EXPORT_BIN",
    }
    env_key = env_key_map.get(name, f"GOBOT_{name.upper()}_BIN")
    if env_key in os.environ and Path(os.environ[env_key]).is_file():
        return Path(os.environ[env_key])
    core_path = Path(gobot._core.__file__).resolve()
    for parent in [core_path.parent, *core_path.parents[:4]]:
        for cand in (parent / name, parent / "bin" / name):
            if cand.is_file():
                return cand
    return None


def _run_cli_bundle_run(
    bundle_dir: Path,
    *,
    steps: int,
    allow_f32: bool,
    controls_path: Path | None = None,
    json_out: Path,
) -> dict:
    cli = _find_cli_binary("gobot_bundle_run")
    if cli is None:
        raise unittest.SkipTest("gobot_bundle_run binary not found alongside build output")
    cmd = [
        str(cli),
        "run",
        "--bundle",
        str(bundle_dir),
        "--steps",
        str(steps),
        "--record-trajectory",
        "--json-out",
        str(json_out),
        "--json",
    ]
    if allow_f32:
        cmd.append("--allow-f32")
    if controls_path is not None:
        cmd.extend(["--controls", str(controls_path)])

    env = dict(os.environ)
    for var in ("DISPLAY", "WAYLAND_DISPLAY", "XDG_SESSION_TYPE"):
        env.pop(var, None)
    res = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)
    if res.returncode != 0:
        raise AssertionError(
            f"gobot_bundle_run exited {res.returncode}\nstdout={res.stdout}\nstderr={res.stderr}"
        )
    return json.loads(json_out.read_text(encoding="utf-8"))


def _export_public_scene_bundle(
    scene_path: Path,
    bundle_dir: Path,
    *,
    allow_f32_preview: bool,
) -> None:
    cli = _find_cli_binary("gobot_scene_export")
    if cli is None:
        raise unittest.SkipTest("gobot_scene_export binary not found alongside build output")
    cmd = [
        str(cli),
        "export",
        "--project",
        str(scene_path.parent),
        "--scene",
        f"res://{scene_path.name}",
        "--out",
        str(bundle_dir),
        "--with-mujoco-artifact",
    ]
    if allow_f32_preview:
        cmd.append("--allow-f32")
    env = dict(os.environ)
    for var in ("DISPLAY", "WAYLAND_DISPLAY", "XDG_SESSION_TYPE"):
        env.pop(var, None)
    res = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)
    if res.returncode != 0:
        raise AssertionError(
            f"gobot_scene_export exited {res.returncode}\nstdout={res.stdout}\nstderr={res.stderr}"
        )


def _assert_frame_matches_cli_observation(
    testcase: unittest.TestCase,
    viz_frame: dict,
    cli_obs: dict,
    *,
    tol: float = 1e-12,
) -> None:
    testcase.assertEqual(viz_frame["tick"], str(cli_obs["tick"]))
    testcase.assertEqual(viz_frame["episode"], str(cli_obs["episode"]))
    testcase.assertAlmostEqual(viz_frame["sim_time_s"], cli_obs["sim_time_s"], delta=tol)
    testcase.assertEqual(viz_frame["bundle_digest"], cli_obs["bundle_digest"])

    cli_links: dict[tuple[str, str], dict] = {}
    cli_joints: dict[tuple[str, str], dict] = {}
    for robot in cli_obs["robots"]:
        rname = robot["name"]
        for link in robot["links"]:
            cli_links[(rname, link["name"])] = link
        for joint in robot["joints"]:
            cli_joints[(rname, joint["name"])] = joint

    testcase.assertEqual(len(viz_frame["links"]), len(cli_links))
    for vlink in viz_frame["links"]:
        clink = cli_links[(vlink["robot_name"], vlink["name"])]
        testcase.assertEqual(vlink["stable_id"], str(clink["stable_id"]))
        for a, b in zip(vlink["position_m"], clink["position_m"]):
            testcase.assertAlmostEqual(a, b, delta=tol)
        for a, b in zip(vlink["quaternion_wxyz"], clink["quaternion_wxyz"]):
            testcase.assertAlmostEqual(a, b, delta=tol)

    testcase.assertEqual(len(viz_frame["joints"]), len(cli_joints))
    for vjoint in viz_frame["joints"]:
        cjoint = cli_joints[(vjoint["robot_name"], vjoint["name"])]
        testcase.assertEqual(vjoint["stable_id"], str(cjoint["stable_id"]))
        testcase.assertAlmostEqual(vjoint["position"], cjoint["position"], delta=tol)
        testcase.assertAlmostEqual(vjoint["velocity"], cjoint["velocity"], delta=tol)
        testcase.assertAlmostEqual(vjoint["effort"], cjoint["effort"], delta=tol)
        testcase.assertAlmostEqual(vjoint["applied_effort"], cjoint["applied_effort"], delta=tol)
        testcase.assertEqual(vjoint["control_mode"], cjoint["control_mode"])
        testcase.assertAlmostEqual(vjoint["target_position"], cjoint["target_position"], delta=tol)
        testcase.assertAlmostEqual(vjoint["target_velocity"], cjoint["target_velocity"], delta=tol)
        testcase.assertAlmostEqual(vjoint["target_effort"], cjoint["target_effort"], delta=tol)
        testcase.assertAlmostEqual(vjoint["tracking_error"], cjoint["tracking_error"], delta=tol)
        testcase.assertEqual(vjoint["effort_saturated"], cjoint["effort_saturated"])

    testcase.assertEqual(len(viz_frame["contacts"]), len(cli_obs["contacts"]))
    for vc, cc in zip(viz_frame["contacts"], cli_obs["contacts"]):
        testcase.assertEqual(vc["shape_stable_id"], str(cc["shape_stable_id"]))
        testcase.assertEqual(vc["other_shape_stable_id"], str(cc["other_shape_stable_id"]))
        for a, b in zip(vc["position_m"], cc["position_m"]):
            testcase.assertAlmostEqual(a, b, delta=tol)
        for a, b in zip(vc["normal"], cc["normal"]):
            testcase.assertAlmostEqual(a, b, delta=tol)
        testcase.assertAlmostEqual(vc["normal_force_n"], cc["normal_force_n"], delta=tol)


def _write_tetrahedron_obj(path: Path) -> None:
    path.write_text(
        "\n".join(
            [
                "v 0.0 0.0 0.0",
                "v 0.08 0.0 0.0",
                "v 0.04 0.08 0.0",
                "v 0.04 0.04 0.08",
                "f 1 3 2",
                "f 1 2 4",
                "f 2 3 4",
                "f 3 1 4",
                "",
            ]
        ),
        encoding="utf-8",
    )


def _build_full_contract_fixture_bundle(tmp_root: Path, *, allow_f32: bool) -> Path:
    """Create a hermetic synthetic bundle covering all 6 shapes, static+attached cameras, and pad 6-load + fault."""
    project_dir = tmp_root / "fixture_project"
    bundle_dir = tmp_root / "fixture_bundle"
    isolated_dir = tmp_root / "fixture_standalone_bundle"
    project_dir.mkdir(parents=True, exist_ok=True)

    mesh_obj = project_dir / "tetra.obj"
    _write_tetrahedron_obj(mesh_obj)

    gobot.set_project_path(str(project_dir))
    ctx = gobot.app.create_context()
    ctx.set_project_path(str(project_dir))

    root = gobot.create_node("Node3D", "FullContractFixture")

    ps = gobot.create_node("PhysicsSettings", "PhysicsSettings")
    ps.fixed_time_step = 0.004
    ps.gravity = (0.0, 0.0, -9.81)
    ps.dynamic_attachment_pool_mode = gobot.DynamicAttachmentPoolMode.Explicit
    ps.weld_slot_capacity = 2
    ps.connect_slot_capacity = 1
    root.add_child(ps)

    # Static plane shape
    plane = gobot.create_plane_collision("GroundPlane")
    plane.stable_id = "fixture_ground_plane"
    root.add_child(plane)

    # Static overview Camera3D
    static_cam = gobot.create_node("Camera3D", "OverviewCamera")
    static_cam.stable_id = "fixture_overview_cam"
    static_cam.position = (1.2, -1.2, 0.9)
    root.add_child(static_cam)

    # Robot with box, sphere, cylinder, capsule, mesh shapes + attached Camera3D + AttachmentPad3D
    bot = gobot.create_node("Robot3D", "fixture_bot")
    bot.stable_id = "fixture_bot"

    base = gobot.create_node("Link3D", "base_link")
    base.stable_id = "fixture_base"
    base.position = (0.0, 0.0, 0.25)
    base.has_inertial = True
    base.mass = 4.0
    base.inertia_diagonal = (0.04, 0.04, 0.04)

    box_col = gobot.create_box_collision("base_box", (0.16, 0.16, 0.16))
    box_col.stable_id = "fixture_box_shape"
    base.add_child(box_col)

    sph_col = gobot.create_sphere_collision("base_sphere", 0.05, (0.18, 0.0, 0.0))
    sph_col.stable_id = "fixture_sphere_shape"
    base.add_child(sph_col)

    cyl_col = gobot.create_cylinder_collision("base_cylinder", 0.04, 0.14, (-0.18, 0.0, 0.0))
    cyl_col.stable_id = "fixture_cylinder_shape"
    base.add_child(cyl_col)

    # Placeholders replaced with CapsuleShape3D & ConvexMeshShape3D SubResources in saved .jscn.
    cap_col = gobot.create_box_collision("base_capsule", (0.05, 0.05, 0.05), (0.0, 0.18, 0.0))
    cap_col.stable_id = "fixture_capsule_shape"
    base.add_child(cap_col)

    mesh_col = gobot.create_box_collision("base_mesh", (0.05, 0.05, 0.05), (0.0, -0.18, 0.0))
    mesh_col.stable_id = "fixture_mesh_shape"
    base.add_child(mesh_col)

    ee = gobot.create_node("Link3D", "ee_link")
    ee.stable_id = "fixture_ee"
    ee.position = (0.28, 0.0, 0.0)
    ee.has_inertial = True
    ee.mass = 1.0
    ee.inertia_diagonal = (0.01, 0.01, 0.01)
    ee_box = gobot.create_box_collision("ee_box", (0.10, 0.10, 0.06))
    ee_box.stable_id = "fixture_ee_box"
    ee.add_child(ee_box)

    wrist_cam = gobot.create_node("Camera3D", "WristCamera")
    wrist_cam.stable_id = "fixture_wrist_cam"
    wrist_cam.position = (0.0, 0.0, 0.06)
    ee.add_child(wrist_cam)

    pad = gobot.create_node("AttachmentPad3D", "suction_pad")
    pad.stable_id = "fixture_suction_pad"
    pad.position = (0.0, 0.0, -0.03)
    pad.mechanism = gobot.AttachmentPadMechanism.Vacuum
    pad.constraint_type = gobot.AttachmentPadConstraintType.Weld
    pad.pad_normal = (0.0, 0.0, -1.0)
    pad.pad_radius = 0.035
    pad.engagement_distance = 0.02
    pad.contact_point_offsets = [(-0.015, 0.0, 0.0), (0.015, 0.0, 0.0)]
    pad.min_engaged_points = 2
    pad.max_normal_tension_n = 120.0
    pad.max_tangential_shear_n = 60.0
    pad.max_total_force_n = 130.0
    pad.max_peel_moment_nm = 8.0
    pad.max_twist_moment_nm = 8.0
    pad.max_total_torque_nm = 10.0
    ee.add_child(pad)

    joint = gobot.create_node("Joint3D", "arm_joint")
    joint.stable_id = "fixture_arm_joint"
    joint.joint_type = gobot.JointType.Revolute
    joint.parent_link = "base_link"
    joint.child_link = "ee_link"
    joint.axis = (0.0, 1.0, 0.0)
    joint.position = (-0.14, 0.0, 0.0)
    joint.lower_limit = -1.5
    joint.upper_limit = 1.5
    joint.effort_limit = 80.0
    joint.velocity_limit = 4.0
    joint.drive_mode = gobot.JointDriveMode.Position
    joint.drive_stiffness = 120.0
    joint.drive_damping = 12.0
    ee.add_child(joint)

    base.add_child(ee)
    bot.add_child(base)
    root.add_child(bot)

    # Free cargo box positioned directly under suction_pad (z_pad = 0.22, cargo top = 0.215 -> 5mm gap < 20mm)
    cargo = gobot.create_node("RigidBody3D", "cargo_box")
    cargo.stable_id = "fixture_cargo_box"
    cargo.position = (0.28, 0.0, 0.165)
    cargo.mass = 1.2
    cargo_col = gobot.create_box_collision("cargo_col", (0.10, 0.10, 0.10))
    cargo_col.stable_id = "fixture_cargo_col"
    cargo.add_child(cargo_col)
    root.add_child(cargo)

    scene_path = project_dir / "fixture.jscn"
    gobot.save_scene(root, str(scene_path))

    # Upgrade base_capsule and base_mesh placeholders to CapsuleShape3D and ConvexMeshShape3D.
    scene_doc = json.loads(scene_path.read_text(encoding="utf-8"))
    scene_doc.setdefault("__EXT_RESOURCES__", []).append(
        {"__ID__": "fixture_tetra_mesh", "__TYPE__": "ArrayMesh", "__PATH__": "res://tetra.obj"}
    )
    scene_doc.setdefault("__SUB_RESOURCES__", []).extend(
        [
            {
                "__ID__": "fixture_capsule_res",
                "__TYPE__": "CapsuleShape3D",
                "height": 0.12,
                "radius": 0.035,
                "resource_name": "",
            },
            {
                "__ID__": "fixture_mesh_res",
                "__TYPE__": "ConvexMeshShape3D",
                "mesh": "ExtResource(fixture_tetra_mesh)",
            },
        ]
    )
    for node in scene_doc.get("__NODES__", []):
        if node.get("name") == "base_capsule":
            node.setdefault("properties", {})["shape"] = "SubResource(fixture_capsule_res)"
        elif node.get("name") == "base_mesh":
            node.setdefault("properties", {})["shape"] = "SubResource(fixture_mesh_res)"
    scene_path.write_text(json.dumps(scene_doc, indent=2) + "\n", encoding="utf-8")

    gobot.set_project_path(str(project_dir))
    report = gobot.export_readonly_scene_bundle(
        "res://fixture.jscn",
        str(bundle_dir),
        require_double_precision=not allow_f32,
        include_compiled_mujoco_artifact=True,
    )
    if not report.get("ok", False):
        raise AssertionError(f"export_readonly_scene_bundle failed: {report}")

    shutil.copytree(bundle_dir, isolated_dir)
    shutil.rmtree(project_dir)
    shutil.rmtree(bundle_dir)
    return isolated_dir


class GobotVizOfflineTest(unittest.TestCase):
    def test_uint64_decimal_string_lossless_validation(self) -> None:
        big_ts = 1735540000123456789
        big_u64 = (1 << 64) - 1
        self.assertEqual(gobot_viz.uint64_to_decimal_str(big_ts, "ts"), "1735540000123456789")
        self.assertEqual(gobot_viz.uint64_to_decimal_str(big_u64, "u64"), "18446744073709551615")
        self.assertEqual(gobot_viz.validate_uint64_str("1735540000123456789", "ts"), big_ts)
        with self.assertRaises(ValueError):
            gobot_viz.uint64_to_decimal_str(True, "bool_rejected")
        with self.assertRaises(ValueError):
            gobot_viz.uint64_to_decimal_str(-1, "neg")
        with self.assertRaises(ValueError):
            gobot_viz.validate_uint64_str("01", "leading_zero")
        with self.assertRaises(ValueError):
            gobot_viz.validate_uint64_str(big_ts, "number_rejected")

    @unittest.skipUnless(_has_mujoco_cpu(), "MuJoCo CPU backend required")
    def test_panda_public_scene_offline_export_and_cli_parity(self) -> None:
        allow_f32 = gobot.get_build_real_precision() != "f64"
        with tempfile.TemporaryDirectory(prefix="gobot_viz_panda_") as tmp:
            tmp_root = Path(tmp)
            bundle_dir = tmp_root / "panda_bundle"
            viz_dir = tmp_root / "panda_viz"
            _export_public_scene_bundle(
                ROOT / "examples" / "panda_trajopt" / "world.jscn",
                bundle_dir,
                allow_f32_preview=allow_f32,
            )

            controls = {
                "schema_version": 1,
                "actions": [
                    {
                        "tick": 0,
                        "op": "set_joint_control",
                        "robot": "panda",
                        "joint": "panda_joint1",
                        "mode": "position",
                        "target": 0.45,
                    }
                ],
            }
            controls_path = tmp_root / "panda_controls.json"
            controls_path.write_text(json.dumps(controls), encoding="utf-8")

            sample = gobot_viz.export_offline_viz_sample(
                bundle_dir,
                viz_dir,
                allow_f32_preview=allow_f32,
                steps=40,
                capture_ticks=[0, 1, 20, 40],
                actions=controls["actions"],
                sample_id="panda_trajopt",
            )
            self.assertEqual(sample["summary"]["link_count"], 10)
            self.assertEqual(sample["summary"]["joint_count"], 9)
            self.assertEqual(sample["summary"]["collision_shape_count"], 24)
            self.assertEqual(sample["summary"]["unique_mesh_count"], 14)
            self.assertEqual(sample["ticks"], ["0", "1", "20", "40"])

            scene = json.loads((viz_dir / "viz_scene.v1.json").read_text(encoding="utf-8"))
            frames_doc = json.loads((viz_dir / "viz_frames.v1.json").read_text(encoding="utf-8"))
            gobot_viz.validate_viz_scene(scene)
            for f in frames_doc["frames"]:
                gobot_viz.validate_viz_frame(f, scene)

            # Verify every referenced mesh file exists and matches its SHA-256.
            for asset in scene["mesh_assets"]:
                mesh_bytes = (viz_dir / asset["relpath"]).read_bytes()
                self.assertEqual(hashlib.sha256(mesh_bytes).hexdigest(), asset["sha256"])

            # Verify tick=0 captures pre-control passive state, while tick=1 reflects the tick=0 control action.
            j1_t0 = next(j for j in frames_doc["frames"][0]["joints"] if j["name"] == "panda_joint1")
            j1_t1 = next(j for j in frames_doc["frames"][1]["joints"] if j["name"] == "panda_joint1")
            j1_t40 = next(j for j in frames_doc["frames"][-1]["joints"] if j["name"] == "panda_joint1")
            self.assertEqual(j1_t0["control_mode"], "passive")
            self.assertAlmostEqual(j1_t0["target_position"], 0.0, delta=1e-12)
            self.assertEqual(j1_t1["control_mode"], "position")
            self.assertAlmostEqual(
                j1_t1["target_position"], 0.45, delta=1e-6 if allow_f32 else 1e-12
            )
            self.assertGreater(abs(j1_t40["position"] - j1_t0["position"]), 0.05)

            # Cross-check tick=0, tick=1, tick=20, tick=40 against independent gobot_bundle_run CLI baseline.
            cli_report = _run_cli_bundle_run(
                bundle_dir,
                steps=40,
                allow_f32=allow_f32,
                controls_path=controls_path,
                json_out=tmp_root / "cli_panda.json",
            )
            cli_by_tick = {obs["tick"]: obs for obs in cli_report["trajectory"]}
            for vframe in frames_doc["frames"]:
                _assert_frame_matches_cli_observation(self, vframe, cli_by_tick[int(vframe["tick"])])

            # Trailing action at tick == steps must be rejected by default (matching gobot_bundle_run),
            # and skipped cleanly only when allow_truncated_controls=True.
            trailing_action = [
                {
                    "tick": 5,
                    "op": "set_joint_control",
                    "robot": "panda",
                    "joint": "panda_joint1",
                    "mode": "position",
                    "target": 0.45,
                }
            ]
            with self.assertRaises(ValueError):
                gobot_viz.export_offline_viz_sample(
                    bundle_dir,
                    tmp_root / "panda_viz_bad_trailing",
                    allow_f32_preview=allow_f32,
                    steps=5,
                    actions=trailing_action,
                )
            with self.assertRaises(ValueError):
                gobot_viz.export_offline_viz_sample(
                    bundle_dir,
                    tmp_root / "panda_viz_bad_bool",
                    allow_f32_preview=allow_f32,
                    steps=5,
                    actions=[{**trailing_action[0], "tick": True}],
                )
            truncated_sample = gobot_viz.export_offline_viz_sample(
                bundle_dir,
                tmp_root / "panda_viz_truncated_ok",
                allow_f32_preview=allow_f32,
                steps=5,
                capture_ticks=[0, 5],
                actions=trailing_action,
                allow_truncated_controls=True,
            )
            self.assertEqual(truncated_sample["ticks"], ["0", "5"])

    @unittest.skipUnless(_has_mujoco_cpu(), "MuJoCo CPU backend required")
    def test_go1_public_contact_scene_and_cli_parity(self) -> None:
        allow_f32 = gobot.get_build_real_precision() != "f64"
        with tempfile.TemporaryDirectory(prefix="gobot_viz_go1_") as tmp:
            tmp_root = Path(tmp)
            bundle_dir = tmp_root / "go1_bundle"
            viz_dir = tmp_root / "go1_viz"
            _export_public_scene_bundle(
                ROOT / "examples" / "go1" / "go1_flat_scene.jscn",
                bundle_dir,
                allow_f32_preview=allow_f32,
            )

            sample = gobot_viz.export_offline_viz_sample(
                bundle_dir,
                viz_dir,
                allow_f32_preview=allow_f32,
                steps=240,
                capture_ticks=[0, 120, 240],
                sample_id="go1_flat",
            )
            self.assertEqual(sample["summary"]["link_count"], 13)
            self.assertEqual(sample["summary"]["joint_count"], 13)
            self.assertEqual(sample["summary"]["collision_shape_count"], 30)
            self.assertEqual(sample["summary"]["terrain_box_count"], 74)
            self.assertGreater(sample["summary"]["max_contact_count"], 0)

            frames_doc = json.loads((viz_dir / "viz_frames.v1.json").read_text(encoding="utf-8"))
            final_frame = frames_doc["frames"][-1]
            self.assertGreater(len(final_frame["contacts"]), 0)
            self.assertTrue(any(c["normal_force_n"] > 1.0 for c in final_frame["contacts"]))

            cli_report = _run_cli_bundle_run(
                bundle_dir,
                steps=240,
                allow_f32=allow_f32,
                json_out=tmp_root / "cli_go1.json",
            )
            cli_by_tick = {obs["tick"]: obs for obs in cli_report["trajectory"]}
            for vframe in frames_doc["frames"]:
                _assert_frame_matches_cli_observation(self, vframe, cli_by_tick[int(vframe["tick"])])

    @unittest.skipUnless(_has_mujoco_cpu(), "MuJoCo CPU backend required")
    def test_conveyor_packages_authoritative_tick0_pose_regression(self) -> None:
        """Prove tick=0 display pose comes strictly from Runtime (not authored assembly descriptor pose)."""
        allow_f32 = gobot.get_build_real_precision() != "f64"
        with tempfile.TemporaryDirectory(prefix="gobot_viz_conveyor_") as tmp:
            tmp_root = Path(tmp)
            bundle_dir = tmp_root / "conveyor_bundle"
            viz_dir = tmp_root / "conveyor_viz"
            _export_public_scene_bundle(
                ROOT / "examples" / "conveyor_packages" / "conveyor_packages.jscn",
                bundle_dir,
                allow_f32_preview=allow_f32,
            )

            sample = gobot_viz.export_offline_viz_sample(
                bundle_dir,
                viz_dir,
                allow_f32_preview=allow_f32,
                steps=5,
                capture_ticks=[0, 5],
                sample_id="conveyor_packages",
            )
            # Verified exact counts including all 3 standalone RigidBody3D cartons: 91 links, 90 shapes, 41 meshes.
            self.assertEqual(sample["summary"]["link_count"], 91)
            self.assertEqual(sample["summary"]["collision_shape_count"], 90)
            self.assertEqual(sample["summary"]["unique_mesh_count"], 41)

            scene = json.loads((viz_dir / "viz_scene.v1.json").read_text(encoding="utf-8"))
            frames_doc = json.loads((viz_dir / "viz_frames.v1.json").read_text(encoding="utf-8"))
            frame0 = frames_doc["frames"][0]

            # Measure assembly-vs-runtime tick=0 delta across all 91 links (known ~0.687 m discrepancy).
            assembly_pos_by_idx = {
                link["link_index"]: link["authored_assembly_world_pose"]["position_m"]
                for robot in scene["robots"]
                for link in robot["links"]
            }
            deltas = []
            for lf in frame0["links"]:
                ap = assembly_pos_by_idx[lf["link_index"]]
                rp = lf["position_m"]
                deltas.append(math.dist(ap, rp))
            self.assertGreater(max(deltas), 0.60, "Expected >0.60 m assembly vs tick=0 runtime delta")
            self.assertGreater(sum(1 for d in deltas if d > 1e-7), 50)

            # Assert tick=0 frame matches independent CLI runtime observation across all 91 links to 1e-12 m.
            cli_report = _run_cli_bundle_run(
                bundle_dir,
                steps=5,
                allow_f32=allow_f32,
                json_out=tmp_root / "cli_conveyor.json",
            )
            cli_by_tick = {obs["tick"]: obs for obs in cli_report["trajectory"]}
            for vframe in frames_doc["frames"]:
                _assert_frame_matches_cli_observation(self, vframe, cli_by_tick[int(vframe["tick"])])

    @unittest.skipUnless(_has_mujoco_cpu(), "MuJoCo CPU backend required")
    def test_full_contract_fixture_covers_all_shapes_cameras_and_pad_6loads_and_fault(self) -> None:
        allow_f32 = gobot.get_build_real_precision() != "f64"
        with tempfile.TemporaryDirectory(prefix="gobot_viz_fixture_") as tmp:
            tmp_root = Path(tmp)
            bundle_dir = _build_full_contract_fixture_bundle(tmp_root, allow_f32=allow_f32)
            viz_dir = tmp_root / "fixture_viz"

            actions = [
                {"tick": 0, "op": "attach_attachment_pad", "robot": "fixture_bot", "pad": "suction_pad"},
                {
                    "tick": 0,
                    "op": "set_joint_control",
                    "robot": "fixture_bot",
                    "joint": "arm_joint",
                    "mode": "position",
                    "target": 0.15,
                },
                {
                    "tick": 6,
                    "op": "set_attachment_pad_observation_fault",
                    "robot": "fixture_bot",
                    "pad": "suction_pad",
                    "faulted": True,
                    "reason": "missing_equality_rows",
                },
            ]
            sample = gobot_viz.export_offline_viz_sample(
                bundle_dir,
                viz_dir,
                allow_f32_preview=allow_f32,
                steps=8,
                capture_ticks=[0, 5, 8],
                actions=actions,
                sample_id="full_contract_fixture",
            )
            self.assertEqual(sample["summary"]["camera_count"], 2)
            self.assertEqual(sample["summary"]["attachment_pad_count"], 1)

            scene = json.loads((viz_dir / "viz_scene.v1.json").read_text(encoding="utf-8"))
            frames_doc = json.loads((viz_dir / "viz_frames.v1.json").read_text(encoding="utf-8"))

            # Verify all 6 collision shape types are present
            shape_types = {s["type"] for s in scene["static_shapes"]}
            for r in scene["robots"]:
                for l in r["links"]:
                    for s in l["collision_shapes"]:
                        shape_types.add(s["type"])
            self.assertEqual(shape_types, {"box", "sphere", "cylinder", "capsule", "mesh", "plane"})

            # Verify both static and link-attached cameras
            self.assertEqual(len(scene["cameras"]), 2)
            parent_indices = sorted(c["parent_link_index"] for c in scene["cameras"])
            self.assertEqual(parent_indices[0], -1)
            self.assertGreaterEqual(parent_indices[1], 0)

            # Frame at tick=5: attached, valid wrench, finite positive loads across 6-load schema
            pad_t5 = frames_doc["frames"][1]["attachment_pads"][0]
            self.assertTrue(pad_t5["attached"])
            self.assertTrue(pad_t5["wrench"]["valid"])
            self.assertEqual(pad_t5["wrench"]["wrench_validity"], "valid")
            self.assertGreater(pad_t5["wrench"]["total_force_n"], 1.0)
            for metric in (
                "normal_tension_n",
                "tangential_shear_n",
                "total_force_n",
                "peel_moment_nm",
                "twist_moment_nm",
                "total_torque_nm",
            ):
                self.assertIn(metric, pad_t5["wrench"])
                self.assertTrue(math.isfinite(pad_t5["wrench"][metric]))

            # Frame at tick=8: observation fault actively reflected
            pad_t8 = frames_doc["frames"][2]["attachment_pads"][0]
            self.assertTrue(pad_t8["overload"]["observation_fault_active"])
            self.assertEqual(
                pad_t8["overload"]["observation_fault_reason"],
                "equality constraint rows missing from solver output",
            )
            self.assertEqual(pad_t8["wrench"]["wrench_validity"], "invalid")
            self.assertFalse(pad_t8["wrench"]["valid"])


if __name__ == "__main__":
    unittest.main()
