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

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

import gobot


def _has_mujoco_cpu() -> bool:
    return any(
        info.get("name") == "MuJoCo CPU" and info.get("available")
        for info in gobot.backend_infos()
    )


def _resign_bundle(bundle_dir: Path) -> None:
    manifest_path = bundle_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sha_entries: dict[str, str] = {}
    for item in manifest["files"]:
        rel = item["relpath"]
        raw = (bundle_dir / rel).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        item["bytes"] = len(raw)
        item["sha256"] = digest
        sha_entries[rel] = digest
        if rel == "scene_descriptor.v1.json":
            manifest["descriptor_sha256"] = digest
        if manifest.get("compiled_mujoco_xml_relpath") == rel:
            manifest["compiled_mujoco_xml_sha256"] = digest
    manifest_text = json.dumps(manifest, indent=2) + "\n"
    manifest_path.write_text(manifest_text, encoding="utf-8")
    sha_entries["manifest.json"] = hashlib.sha256(manifest_text.encode("utf-8")).hexdigest()
    sha_lines = [f"{sha_entries[k]}  {k}\n" for k in sorted(sha_entries)]
    (bundle_dir / "manifest.sha256").write_text("".join(sha_lines), encoding="utf-8")


def _build_workcell_bundle(
    tmp_root: Path,
    *,
    include_mujoco_artifact: bool,
    allow_f32_override: bool | None = None,
) -> tuple[Path, Path]:
    """Build a rich workcell scene, export a bundle, copy to isolated dir, and delete source project."""
    project_dir = tmp_root / "authoring_project"
    src_bundle_dir = tmp_root / "exported_bundle"
    isolated_bundle_dir = tmp_root / "standalone_bundle"
    project_dir.mkdir(parents=True, exist_ok=True)

    gobot.set_project_path(str(project_dir))
    ctx = gobot.app.create_context()
    ctx.set_project_path(str(project_dir))

    root = gobot.create_node("Node3D", "Workcell")

    ps = gobot.create_node("PhysicsSettings", "PhysicsSettings")
    ps.fixed_time_step = 0.004  # 250 Hz (distinct from 200 Hz default)
    ps.gravity = (0.0, 0.0, -9.80665)
    ps.iterations = 50
    ps.dynamic_attachment_pool_mode = gobot.DynamicAttachmentPoolMode.Explicit
    ps.weld_slot_capacity = 2
    ps.connect_slot_capacity = 1
    root.add_child(ps)

    table = gobot.create_box_collision("TableTop", (2.0, 2.0, 0.1), (0.0, 0.0, -0.05))
    table.stable_id = "table_top"
    root.add_child(table)

    # Articulated 2-DOF arm with vacuum pad on end link.
    arm = gobot.create_node("Robot3D", "arm_bot")
    arm.stable_id = "arm_bot"

    base = gobot.create_node("Link3D", "base_link")
    base.stable_id = "arm_base"
    base.position = (0.0, 0.0, 0.15)
    base.has_inertial = True
    base.mass = 5.0
    base.inertia_diagonal = (0.05, 0.05, 0.05)
    base_col = gobot.create_box_collision("base_col", (0.14, 0.14, 0.14))
    base_col.stable_id = "arm_base_col"
    base.add_child(base_col)

    upper = gobot.create_node("Link3D", "upper_link")
    upper.stable_id = "arm_upper"
    upper.position = (0.0, 0.0, 0.35)
    upper.has_inertial = True
    upper.mass = 1.8
    upper.inertia_diagonal = (0.02, 0.02, 0.01)
    upper_col = gobot.create_box_collision("upper_col", (0.08, 0.08, 0.24))
    upper_col.stable_id = "arm_upper_col"
    upper.add_child(upper_col)

    shoulder = gobot.create_node("Joint3D", "shoulder")
    shoulder.stable_id = "arm_shoulder"
    shoulder.joint_type = gobot.JointType.Revolute
    shoulder.parent_link = "base_link"
    shoulder.child_link = "upper_link"
    shoulder.axis = (0.0, 1.0, 0.0)
    shoulder.position = (0.0, 0.0, -0.10)
    shoulder.lower_limit = -1.5
    shoulder.upper_limit = 1.5
    shoulder.effort_limit = 80.0
    shoulder.velocity_limit = 6.0
    shoulder.damping = 0.2
    shoulder.drive_mode = gobot.JointDriveMode.Position
    shoulder.drive_stiffness = 60.0
    shoulder.drive_damping = 6.0
    shoulder.joint_position = 0.12
    upper.add_child(shoulder)

    tool = gobot.create_node("Link3D", "tool_link")
    tool.stable_id = "arm_tool"
    tool.position = (0.30, 0.0, 0.0)
    tool.has_inertial = True
    tool.mass = 0.8
    tool.inertia_diagonal = (0.008, 0.008, 0.008)
    tool_col = gobot.create_box_collision("tool_col", (0.10, 0.10, 0.06))
    tool_col.stable_id = "arm_tool_col"
    tool.add_child(tool_col)

    elbow = gobot.create_node("Joint3D", "elbow")
    elbow.stable_id = "arm_elbow"
    elbow.joint_type = gobot.JointType.Revolute
    elbow.parent_link = "upper_link"
    elbow.child_link = "tool_link"
    elbow.axis = (0.0, 1.0, 0.0)
    elbow.position = (-0.15, 0.0, 0.0)
    elbow.lower_limit = -1.5
    elbow.upper_limit = 1.5
    elbow.effort_limit = 40.0
    elbow.velocity_limit = 6.0
    elbow.damping = 0.1
    elbow.drive_mode = gobot.JointDriveMode.Motor
    elbow.joint_position = -0.08
    tool.add_child(elbow)

    pad = gobot.create_node("AttachmentPad3D", "vac_pad")
    pad.stable_id = "arm_vac_pad"
    pad.position = (0.0, 0.0, -0.03)
    pad.mechanism = gobot.AttachmentPadMechanism.Vacuum
    pad.constraint_type = gobot.AttachmentPadConstraintType.Weld
    pad.pad_normal = (0.0, 0.0, -1.0)
    pad.pad_radius = 0.03
    pad.contact_point_offsets = [(-0.015, 0.0, 0.0), (0.015, 0.0, 0.0)]
    pad.min_engaged_points = 2
    pad.max_normal_tension_n = 120.0
    pad.max_total_force_n = 120.0
    pad.max_peel_moment_nm = 10.0
    pad.max_total_torque_nm = 10.0
    tool.add_child(pad)

    upper.add_child(tool)
    base.add_child(upper)
    arm.add_child(base)
    root.add_child(arm)

    # Free rigid cargo placed right below the table-facing area.
    cargo = gobot.create_node("RigidBody3D", "cargo_box")
    cargo.stable_id = "cargo_box"
    cargo.position = (0.45, 0.25, 0.22)
    cargo.mass = 0.6
    cargo_col = gobot.create_box_collision("cargo_col", (0.12, 0.12, 0.12))
    cargo_col.stable_id = "cargo_box_col"
    cargo.add_child(cargo_col)
    root.add_child(cargo)

    scene_path = project_dir / "workcell.jscn"
    gobot.save_scene(root, str(scene_path))

    assert gobot.get_build_real_precision() == "f64"
    require_f64 = True if allow_f32_override is None else (not allow_f32_override)
    summary = gobot.export_readonly_scene_bundle(
        "res://workcell.jscn",
        str(src_bundle_dir),
        require_double_precision=require_f64,
        include_compiled_mujoco_artifact=include_mujoco_artifact,
        check_initial_self_contacts=False,
    )
    assert summary["ok"], summary

    shutil.copytree(src_bundle_dir, isolated_bundle_dir)
    shutil.rmtree(project_dir)
    shutil.rmtree(src_bundle_dir)
    assert not project_dir.exists()
    assert not src_bundle_dir.exists()
    return isolated_bundle_dir, project_dir


def _normalize_obs_for_episode_and_pause(obs: dict, *, ignore_paused: bool = False) -> dict:
    copy = json.loads(json.dumps(obs))
    copy["episode"] = 0
    if ignore_paused:
        copy["paused"] = False
    return copy


def _display_free_env(home_dir: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    for key in ("DISPLAY", "WAYLAND_DISPLAY", "XDG_SESSION_TYPE"):
        env.pop(key, None)
    env["HOME"] = str(home_dir)
    env["PYTHONNOUSERSITE"] = "1"
    if extra:
        env.update(extra)
    return env


class TestSceneBundleRuntimePythonAndCli(unittest.TestCase):
    def test_unloaded_api_exports_and_type_validation(self) -> None:
        self.assertIs(gobot.sim.SceneBundleRuntime, gobot.SceneBundleRuntime)
        self.assertIs(gobot.sim.SceneBundleLoadErrorCode, gobot.SceneBundleLoadErrorCode)
        self.assertIs(gobot.sim.BundleRuntimeCheckpoint, gobot.BundleRuntimeCheckpoint)

        with gobot.SceneBundleRuntime() as rt:
            self.assertFalse(rt.is_loaded)
            self.assertTrue(rt.is_paused)
            self.assertEqual(rt.episode, 0)
            self.assertEqual(rt.tick, 0)
            self.assertEqual(rt.sim_time_s, 0.0)
            self.assertEqual(rt.fixed_time_step_s, 0.0)
            self.assertFalse(rt.is_faulted)
            self.assertFalse(rt.is_state_valid)
            self.assertIsNone(rt.get_bundle_info())
            self.assertIsNone(rt.get_descriptor())
            self.assertIsNone(rt.get_generalized_state())
            self.assertIsNone(rt.capture_checkpoint())
            self.assertEqual(
                rt.get_dynamic_attachment_pool_capacity(),
                {"weld_slots": 0, "connect_slots": 0, "total_slots": 0},
            )

            obs = rt.get_observation()
            self.assertFalse(obs["loaded"])
            self.assertEqual(obs["robots"], [])

            step_res = rt.step(1)
            self.assertFalse(step_res.ok)
            self.assertFalse(bool(step_res))
            self.assertIn("not loaded", step_res.error.lower())

            adv_res = rt.advance(0.01)
            self.assertFalse(adv_res.ok)
            self.assertFalse(rt.reset())
            self.assertFalse(rt.set_joint_control("arm_bot", "shoulder", "position", 0.0))
            self.assertFalse(rt.restore_checkpoint(gobot.BundleRuntimeCheckpoint()))
            self.assertTrue(bool(rt.last_error))

            # Strict Python argument validation.
            with self.assertRaises(TypeError):
                rt.step(True)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                rt.step(-1)
            with self.assertRaises(TypeError):
                rt.set_joint_control("arm_bot", "shoulder", "position", True)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                rt.set_joint_control("arm_bot", "shoulder", "invalid_mode", 0.0)
            with self.assertRaises(ValueError):
                rt.set_link_external_force("arm_bot", "upper_link", [0.0, 0.0], [1.0, 0.0, 0.0])
            with self.assertRaises(ValueError):
                rt.set_attachment_pad_observation_fault("arm_bot", "vac_pad", True, "bogus_reason")

    def test_mujoco_off_fail_closed_in_python_and_cli(self) -> None:
        if _has_mujoco_cpu():
            return

        with tempfile.TemporaryDirectory(prefix="gobot_py_s47b3_nomj_") as tmp:
            root = Path(tmp)
            bundle_dir, _ = _build_workcell_bundle(root, include_mujoco_artifact=False)

            # Inject a signed synthetic compiled_model.xml so we reach the BackendUnavailable gate.
            xml_bytes = b"<mujoco model='stub'><worldbody/></mujoco>\n"
            (bundle_dir / "compiled_model.xml").write_bytes(xml_bytes)
            xml_sha = hashlib.sha256(xml_bytes).hexdigest()

            desc_path = bundle_dir / "scene_descriptor.v1.json"
            desc = json.loads(desc_path.read_text(encoding="utf-8"))
            art_robots = []
            total_bodies = 1
            total_joints = 0
            for r in desc["robots"]:
                rname = r["name"]
                prefix = rname + "_"
                body_names = []
                for link in r["links"]:
                    if link["role"] != "virtual_root":
                        body_names.append(prefix + link["name"])
                        total_bodies += 1
                joint_names = []
                if r["standalone_rigid_body"]:
                    joint_names.append(prefix + "free_joint")
                    total_joints += 1
                else:
                    for joint in r["joints"]:
                        if joint["joint_type"] != "fixed":
                            joint_names.append(prefix + joint["name"])
                            total_joints += 1
                art_robots.append(
                    {
                        "name": rname,
                        "runtime_prefix": prefix,
                        "body_names": body_names,
                        "joint_names": joint_names,
                        "control_indices": [],
                    }
                )
            for fb in desc["initial_state"]["floating_bases"]:
                fb["runtime_joint_name"] = fb["robot_name"] + "_" + fb["joint_name"]
            for ij in desc["initial_state"]["joints"]:
                ij["runtime_joint_name"] = ij["robot_name"] + "_" + ij["joint_name"]
            art_controls = []
            next_ctrl_idx = 0
            for act in desc["initial_state"]["actuators"]:
                rname = act["robot_name"]
                jname = act["joint_name"]
                raw_mode = act["mode"]
                ctrl_mode = "direct" if raw_mode == "effort" else raw_mode
                act_name = rname + "_" + jname + ("_position" if ctrl_mode == "position" else "_motor")
                act["control_index"] = next_ctrl_idx
                act["actuator_name"] = act_name
                act["mode"] = ctrl_mode
                art_controls.append(
                    {
                        "index": next_ctrl_idx,
                        "name": act_name,
                        "robot": rname,
                        "joint": rname + "_" + jname,
                        "mode": ctrl_mode,
                    }
                )
                for rt_entry in art_robots:
                    if rt_entry["name"] == rname:
                        rt_entry["control_indices"].append(next_ctrl_idx)
                        break
                next_ctrl_idx += 1

            desc["compiled_physics_artifact"] = {
                "backend": "mujoco_cpu",
                "schema_version": 3,
                "xml_relpath": "compiled_model.xml",
                "xml_sha256": xml_sha,
                "content_digest": "fnv1a64:0000000000000001",
                "dimensions": {
                    "nq": 9,
                    "nv": 8,
                    "nu": len(art_controls),
                    "nbody": total_bodies,
                    "njoint": total_joints,
                    "ngeom": 0,
                    "nsensor": 0,
                    "nhfield": 0,
                },
                "dynamic_weld_slot_count": 2,
                "dynamic_connect_slot_count": 1,
                "robots": art_robots,
                "controls": art_controls,
            }
            desc_path.write_text(json.dumps(desc, indent=2) + "\n", encoding="utf-8")

            manifest_path = bundle_dir / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["compiled_mujoco_xml_relpath"] = "compiled_model.xml"
            manifest["compiled_mujoco_xml_sha256"] = xml_sha
            manifest["files"].append(
                {"relpath": "compiled_model.xml", "bytes": len(xml_bytes), "sha256": xml_sha}
            )
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            _resign_bundle(bundle_dir)

            rt = gobot.SceneBundleRuntime()
            load_res = rt.load(bundle_dir, allow_f32_preview=False)
            self.assertFalse(load_res.ok)
            self.assertEqual(load_res.error_code, gobot.SceneBundleLoadErrorCode.BackendUnavailable)
            self.assertEqual(load_res.error_code_name, "backend_unavailable")
            self.assertFalse(rt.is_loaded)

            cli_bin = os.environ.get("GOBOT_BUNDLE_RUN_BIN")
            if cli_bin and Path(cli_bin).is_file():
                home_dir = root / "home"
                home_dir.mkdir()
                env = _display_free_env(home_dir)

                info_proc = subprocess.run(
                    [cli_bin, "info", "--json"],
                    capture_output=True,
                    text=True,
                    env=env,
                    cwd=home_dir,
                    check=False,
                )
                self.assertEqual(info_proc.returncode, 0, info_proc.stderr)
                info_doc = json.loads(info_proc.stdout)
                self.assertFalse(info_doc["mujoco_enabled"])
                self.assertFalse(info_doc["capabilities"]["run_f64_bundle"])

                verify_args = [cli_bin, "verify", "--bundle", str(bundle_dir)]
                verify_proc = subprocess.run(
                    verify_args, capture_output=True, text=True, env=env, cwd=home_dir, check=False
                )
                self.assertEqual(verify_proc.returncode, 1)
                self.assertEqual(json.loads(verify_proc.stdout)["error_code"], "backend_unavailable")

                verify_nophys = subprocess.run(
                    [*verify_args, "--no-physics-check"],
                    capture_output=True,
                    text=True,
                    env=env,
                    cwd=home_dir,
                    check=False,
                )
                self.assertEqual(verify_nophys.returncode, 0, verify_nophys.stderr)
                nophys_doc = json.loads(verify_nophys.stdout)
                self.assertTrue(nophys_doc["ok"])
                self.assertFalse(nophys_doc["physics_verified"])

                run_args = [cli_bin, "run", "--bundle", str(bundle_dir), "--steps", "3"]
                run_proc = subprocess.run(
                    run_args, capture_output=True, text=True, env=env, cwd=home_dir, check=False
                )
                self.assertEqual(run_proc.returncode, 1)
                self.assertEqual(json.loads(run_proc.stdout)["error_code"], "backend_unavailable")
                self.assertFalse((home_dir / "imgui.ini").exists())

    def test_precision_tamper_missing_xml_and_full_python_api(self) -> None:
        if not _has_mujoco_cpu():
            return

        self.assertEqual(gobot.get_build_real_precision(), "f64")

        with tempfile.TemporaryDirectory(prefix="gobot_py_s47b3_api_") as tmp:
            root = Path(tmp)
            bundle_dir, deleted_project = _build_workcell_bundle(root, include_mujoco_artifact=True)
            self.assertFalse(deleted_project.exists())

            # 1. Precision fail-closed check on synthetic historical f32 preview bundles.
            preview_copy = root / "synthetic_f32_preview"
            shutil.copytree(bundle_dir, preview_copy)
            desc_p = preview_copy / "scene_descriptor.v1.json"
            desc_doc = json.loads(desc_p.read_text(encoding="utf-8"))
            desc_doc["provenance"]["build_real_precision"] = "f32"
            desc_doc["provenance"]["allow_f32_preview"] = True
            desc_p.write_text(json.dumps(desc_doc, indent=2) + "\n", encoding="utf-8")
            man_p = preview_copy / "manifest.json"
            man_doc = json.loads(man_p.read_text(encoding="utf-8"))
            man_doc["build_real_precision"] = "f32"
            man_doc["allow_f32_preview"] = True
            man_p.write_text(json.dumps(man_doc, indent=2) + "\n", encoding="utf-8")
            _resign_bundle(preview_copy)

            rt_strict = gobot.SceneBundleRuntime()
            res_strict = rt_strict.load(preview_copy, allow_f32_preview=False)
            self.assertFalse(res_strict.ok)
            self.assertEqual(
                res_strict.error_code, gobot.SceneBundleLoadErrorCode.PrecisionMismatch
            )
            res_optin = rt_strict.load(preview_copy, allow_f32_preview=True)
            self.assertTrue(res_optin.ok, res_optin.error)
            self.assertTrue(rt_strict.get_observation()["preview_f32"])
            rt_strict.unload()

            # 2. Tampered compiled_model.xml must fail closed with IntegrityMismatch.
            tampered_dir = root / "tampered_bundle"
            shutil.copytree(bundle_dir, tampered_dir)
            xml_path = tampered_dir / "compiled_model.xml"
            xml_path.write_text(xml_path.read_text(encoding="utf-8") + "\n<!-- tamper -->\n", encoding="utf-8")
            rt_tamper = gobot.SceneBundleRuntime()
            tamper_res = rt_tamper.load(tampered_dir, allow_f32_preview=False)
            self.assertFalse(tamper_res.ok)
            self.assertEqual(
                tamper_res.error_code, gobot.SceneBundleLoadErrorCode.IntegrityMismatch
            )

            # 3. Bundle exported without compiled_model.xml fails closed with MissingCompiledPhysicsArtifact.
            noxml_root = root / "noxml"
            noxml_root.mkdir()
            noxml_bundle, _ = _build_workcell_bundle(noxml_root, include_mujoco_artifact=False)
            rt_noxml = gobot.SceneBundleRuntime()
            noxml_res = rt_noxml.load(noxml_bundle, allow_f32_preview=False)
            self.assertFalse(noxml_res.ok)
            self.assertEqual(
                noxml_res.error_code, gobot.SceneBundleLoadErrorCode.MissingCompiledPhysicsArtifact
            )

            # 4. Full Python API exercise on the isolated bundle.
            rt = gobot.SceneBundleRuntime()
            load_res = rt.load(bundle_dir, allow_f32_preview=False, start_paused=True)
            self.assertTrue(load_res.ok, load_res.error)
            self.assertTrue(rt.is_loaded)
            self.assertTrue(rt.is_paused)
            self.assertAlmostEqual(rt.fixed_time_step_s, 0.004, places=12)

            binfo = rt.get_bundle_info()
            self.assertIsNotNone(binfo)
            assert binfo is not None
            self.assertEqual(binfo["schema_version"], 1)
            self.assertFalse(binfo["preview_f32"])
            self.assertTrue(binfo["has_compiled_physics_artifact"])

            desc = rt.get_descriptor()
            self.assertIsNotNone(desc)
            assert desc is not None
            self.assertEqual(desc["schema_version"], 1)

            # Verify observation & generalized state list vs NumPy float64 parity.
            obs_list = rt.get_observation(as_numpy=False)
            obs_np = rt.get_observation(as_numpy=True)
            self.assertEqual(obs_list["tick"], 0)
            self.assertEqual(obs_list["episode"], 0)
            self.assertFalse(obs_list["preview_f32"])
            pos_np = obs_np["robots"][0]["links"][0]["position_m"]
            self.assertIsInstance(pos_np, np.ndarray)
            self.assertEqual(pos_np.dtype, np.float64)
            self.assertEqual(pos_np.shape, (3,))
            self.assertEqual(pos_np.tolist(), obs_list["robots"][0]["links"][0]["position_m"])

            gen_np = rt.get_generalized_state(as_numpy=True)
            gen_list = rt.get_generalized_state(as_numpy=False)
            self.assertIsNotNone(gen_np)
            self.assertIsNotNone(gen_list)
            assert gen_np is not None and gen_list is not None
            self.assertIsInstance(gen_np["qpos"], np.ndarray)
            self.assertEqual(gen_np["qpos"].dtype, np.float64)
            self.assertIsInstance(gen_np["dynamic_eq_active"], np.ndarray)
            self.assertEqual(gen_np["dynamic_eq_active"].dtype, np.uint8)
            self.assertEqual(gen_np["qpos"].tolist(), gen_list["qpos"])
            self.assertEqual(gen_np["dynamic_eq_active"].tolist(), gen_list["dynamic_eq_active"])

            # Verify explicit pool capacity + dynamic attachment create/release + pad queries.
            cap = rt.get_dynamic_attachment_pool_capacity()
            self.assertEqual(cap, {"weld_slots": 2, "connect_slots": 1, "total_slots": 3})

            handle = rt.create_dynamic_attachment(
                {
                    "attachment_id": "test_weld",
                    "type": "weld",
                    "body_a": {"robot_name": "arm_bot", "link_name": "tool_link"},
                    "body_b": {"robot_name": "cargo_box", "link_name": "cargo_box"},
                    "capture_current_relative_pose": True,
                }
            )
            self.assertTrue(handle["valid"], rt.last_error)
            self.assertTrue(rt.step(2).ok)
            active_attachments = [
                a for a in rt.get_observation()["dynamic_attachments"] if a["active"]
            ]
            self.assertEqual(len(active_attachments), 1)
            self.assertEqual(active_attachments[0]["attachment_id"], "test_weld")
            self.assertTrue(rt.release_dynamic_attachment(handle))
            rt.clear_dynamic_attachments()

            eng = rt.query_attachment_pad_engagement("arm_bot", "vac_pad")
            self.assertEqual(eng["pad_name"], "vac_pad")
            attach_res = rt.attach_attachment_pad("arm_bot", "vac_pad")
            self.assertIn("ok", attach_res)
            self.assertIn("engagement", attach_res)
            wrench = rt.query_attachment_pad_wrench("arm_bot", "vac_pad")
            self.assertIn("wrench_validity", wrench)
            self.assertTrue(
                rt.set_attachment_pad_observation_fault(
                    "arm_bot", "vac_pad", True, "non_finite_force"
                )
            )
            self.assertTrue(
                rt.set_attachment_pad_observation_fault("arm_bot", "vac_pad", False, "none")
            )

            # Non-finite control/force/advance inputs fail closed.
            self.assertFalse(rt.set_joint_control("arm_bot", "shoulder", "position", math.nan))
            self.assertFalse(
                rt.set_link_external_force(
                    "arm_bot", "upper_link", [0.0, 0.0, 0.0], [math.inf, 0.0, 0.0]
                )
            )
            self.assertFalse(rt.advance(math.nan).ok)
            self.assertFalse(rt.step(0).ok)

            # Joint controls, commands, gains, external forces, spring forces, checkpoints.
            self.assertTrue(rt.reset())
            self.assertTrue(
                rt.set_joint_gains(
                    "arm_bot",
                    "shoulder",
                    {"position_stiffness": 90.0, "velocity_damping": 8.0},
                )
            )
            self.assertTrue(
                rt.set_joint_command(
                    "arm_bot",
                    "elbow",
                    {"mode": "effort", "target_effort": 1.25},
                )
            )
            self.assertTrue(
                rt.set_link_spring_force(
                    "arm_bot",
                    "tool_link",
                    [0.0, 0.0, 0.0],
                    [0.35, 0.05, 0.55],
                    [0.5, 0.0, 0.0],
                )
            )
            self.assertTrue(rt.step(5).ok)

            cp = rt.capture_checkpoint()
            self.assertIsNotNone(cp)
            assert cp is not None
            self.assertTrue(cp.valid)
            self.assertEqual(cp.clock.tick, 5)
            obs_at_5 = rt.get_observation(as_numpy=False)

            self.assertTrue(rt.step(5).ok)
            obs_at_10 = rt.get_observation(as_numpy=False)
            self.assertEqual(obs_at_10["tick"], 10)

            # Failure-atomic restore: invalid checkpoint must preserve tick=10 state exactly!
            self.assertFalse(rt.restore_checkpoint(gobot.BundleRuntimeCheckpoint()))
            self.assertEqual(rt.get_observation(as_numpy=False), obs_at_10)

            # Valid checkpoint restore reproduces exact tick=5 and tick=10 state.
            self.assertTrue(rt.restore_checkpoint(cp))
            self.assertEqual(rt.get_observation(as_numpy=False), obs_at_5)
            self.assertTrue(rt.step(5).ok)
            self.assertEqual(rt.get_observation(as_numpy=False), obs_at_10)
            self.assertTrue(rt.clear_joint_gains("arm_bot", "shoulder"))
            rt.clear_external_forces()
            rt.unload()
            self.assertFalse(rt.is_loaded)

    def test_three_way_python_and_cli_bit_exact_parity_in_hermetic_display_free_env(self) -> None:
        if not _has_mujoco_cpu():
            return

        cli_bin = os.environ.get("GOBOT_BUNDLE_RUN_BIN")
        if not cli_bin or not Path(cli_bin).is_file():
            self.skipTest("GOBOT_BUNDLE_RUN_BIN is not configured")

        with tempfile.TemporaryDirectory(prefix="gobot_py_s47b3_parity_") as tmp:
            root = Path(tmp)
            bundle_dir, deleted_project = _build_workcell_bundle(root, include_mujoco_artifact=True)
            self.assertFalse(deleted_project.exists())

            controls = {
                "schema_version": 1,
                "actions": [
                    {
                        "tick": 0,
                        "op": "set_joint_gains",
                        "robot": "arm_bot",
                        "joint": "shoulder",
                        "gains": {"position_stiffness": 75.0, "velocity_damping": 7.0},
                    },
                    {
                        "tick": 0,
                        "op": "set_joint_control",
                        "robot": "arm_bot",
                        "joint": "shoulder",
                        "mode": "position",
                        "target": 0.45,
                    },
                    {
                        "tick": 4,
                        "op": "set_joint_command",
                        "robot": "arm_bot",
                        "joint": "elbow",
                        "command": {"mode": "effort", "target_effort": 2.5},
                    },
                    {
                        "tick": 8,
                        "op": "set_link_external_force",
                        "robot": "cargo_box",
                        "link": "cargo_box",
                        "point_world_m": [0.45, 0.25, 0.22],
                        "force_world_n": [1.5, -0.75, 0.0],
                    },
                    {"tick": 14, "op": "clear_external_forces"},
                    {
                        "tick": 18,
                        "op": "clear_joint_gains",
                        "robot": "arm_bot",
                        "joint": "shoulder",
                    },
                ],
            }
            controls_path = root / "controls.json"
            controls_path.write_text(json.dumps(controls, indent=2), encoding="utf-8")

            iso_home = root / "iso_home"
            iso_cwd = root / "iso_cwd"
            iso_home.mkdir()
            iso_cwd.mkdir()

            # 1. Verify via native CLI in display-free isolated env.
            cli_env = _display_free_env(iso_home)
            verify_cmd = [cli_bin, "verify", "--bundle", str(bundle_dir)]
            verify_proc = subprocess.run(
                verify_cmd, capture_output=True, text=True, env=cli_env, cwd=iso_cwd, check=False
            )
            self.assertEqual(verify_proc.returncode, 0, verify_proc.stderr)
            verify_doc = json.loads(verify_proc.stdout)
            self.assertTrue(verify_doc["ok"])
            self.assertTrue(verify_doc["physics_verified"])
            self.assertTrue(verify_doc["physics_verification"]["ok"])
            self.assertGreater(verify_doc["physics_verification"]["nq"], 0)

            # 2. Run native CLI continuous trajectory (ticks 0..25) with --reset-check.
            cli_cont_out = root / "cli_continuous.json"
            run_cont_cmd = [
                cli_bin,
                "run",
                "--bundle",
                str(bundle_dir),
                "--steps",
                "25",
                "--controls",
                str(controls_path),
                "--record-trajectory",
                "--include-generalized-state",
                "--reset-check",
                "--json-out",
                str(cli_cont_out),
            ]
            cont_proc = subprocess.run(
                run_cont_cmd, capture_output=True, text=True, env=cli_env, cwd=iso_cwd, check=False
            )
            self.assertEqual(cont_proc.returncode, 0, cont_proc.stderr)
            cont_stdout = json.loads(cont_proc.stdout)
            self.assertTrue(cont_stdout["ok"])
            self.assertNotIn("trajectory", cont_stdout)
            self.assertEqual(cont_stdout["trajectory_count"], 26)
            self.assertTrue(cont_stdout["reset_check"]["passed"])
            self.assertTrue(cont_stdout["reset_check"]["trajectory_checked"])
            self.assertIs(cont_stdout["reset_check"]["trajectory_exact"], True)
            self.assertEqual(cont_stdout["controls"]["total_actions"], 6)
            self.assertEqual(cont_stdout["controls"]["executed_actions"], 6)
            self.assertEqual(cont_stdout["controls"]["unexecuted_actions"], 0)
            cli_cont_doc = json.loads(cli_cont_out.read_text(encoding="utf-8"))
            self.assertEqual(len(cli_cont_doc["trajectory"]), 26)

            # 3. Run via Python console launcher (`python -S -m gobot_cli.bundle_run`) with --pause-at 10 --reset-check.
            cli_pause_out = root / "cli_pause.json"
            launcher_env = _display_free_env(
                iso_home,
                {
                    "PYTHONPATH": os.fspath(ROOT / "python"),
                    "GOBOT_BUNDLE_RUN_EXECUTABLE": cli_bin,
                },
            )
            pause_cmd = [
                sys.executable,
                "-S",
                "-m",
                "gobot_cli.bundle_run",
                "run",
                "--bundle",
                str(bundle_dir),
                "--steps",
                "25",
                "--pause-at",
                "10",
                "--controls",
                str(controls_path),
                "--record-trajectory",
                "--include-generalized-state",
                "--reset-check",
                "--json-out",
                str(cli_pause_out),
            ]
            pause_proc = subprocess.run(
                pause_cmd, capture_output=True, text=True, env=launcher_env, cwd=iso_cwd, check=False
            )
            self.assertEqual(pause_proc.returncode, 0, pause_proc.stderr)
            cli_pause_doc = json.loads(cli_pause_out.read_text(encoding="utf-8"))
            self.assertTrue(cli_pause_doc["pause_check"]["executed"])
            self.assertTrue(cli_pause_doc["pause_check"]["passed"])
            self.assertEqual(cli_pause_doc["pause_check"]["paused_advance_ticks_executed"], 0)
            self.assertTrue(cli_pause_doc["reset_check"]["passed"])

            # Assert bit-exact tick-by-tick parity between continuous CLI and paused CLI (ignoring only paused flag).
            for t in range(26):
                self.assertEqual(
                    _normalize_obs_for_episode_and_pause(cli_cont_doc["trajectory"][t], ignore_paused=True),
                    _normalize_obs_for_episode_and_pause(cli_pause_doc["trajectory"][t], ignore_paused=True),
                    f"CLI continuous vs pause-at-10 diverged at tick {t}",
                )

            # 4. Run Python gobot.SceneBundleRuntime in a fresh display-free hermetic subprocess!
            py_out = root / "py_hermetic.json"
            py_driver = root / "run_py_hermetic.py"
            py_driver.write_text(
                """
import json, sys
from pathlib import Path
import gobot

bundle_dir = Path(sys.argv[1])
controls_path = Path(sys.argv[2])
allow_f32 = sys.argv[3] == "1"
out_path = Path(sys.argv[4])

controls = json.loads(controls_path.read_text(encoding="utf-8"))
by_tick = {}
for action in controls["actions"]:
    by_tick.setdefault(action["tick"], []).append(action)

def apply_action(rt, a):
    op = a["op"]
    if op == "set_joint_control":
        assert rt.set_joint_control(a["robot"], a["joint"], a["mode"], a["target"])
    elif op == "set_joint_command":
        assert rt.set_joint_command(a["robot"], a["joint"], a["command"])
    elif op == "set_joint_gains":
        assert rt.set_joint_gains(a["robot"], a["joint"], a["gains"])
    elif op == "clear_joint_gains":
        assert rt.clear_joint_gains(a["robot"], a["joint"])
    elif op == "set_link_external_force":
        assert rt.set_link_external_force(a["robot"], a["link"], a["point_world_m"], a["force_world_n"])
    elif op == "clear_external_forces":
        rt.clear_external_forces()
    else:
        raise AssertionError(op)

with gobot.SceneBundleRuntime() as rt:
    res = rt.load(bundle_dir, allow_f32_preview=allow_f32, start_paused=True)
    assert res.ok, res.error
    traj = []
    obs0 = rt.get_observation(as_numpy=False)
    obs0["generalized_state"] = rt.get_generalized_state(as_numpy=False)
    traj.append(obs0)
    for t in range(25):
        for a in by_tick.get(t, []):
            apply_action(rt, a)
        sr = rt.step(1)
        assert sr.ok and sr.ticks_executed == 1, sr.error
        o = rt.get_observation(as_numpy=False)
        o["generalized_state"] = rt.get_generalized_state(as_numpy=False)
        traj.append(o)

    # Reset and verify bit-exact replay in Python too.
    assert rt.reset()
    traj_ep1 = []
    obs0_r = rt.get_observation(as_numpy=False)
    obs0_r["generalized_state"] = rt.get_generalized_state(as_numpy=False)
    traj_ep1.append(obs0_r)
    for t in range(25):
        for a in by_tick.get(t, []):
            apply_action(rt, a)
        sr = rt.step(1)
        assert sr.ok and sr.ticks_executed == 1, sr.error
        o = rt.get_observation(as_numpy=False)
        o["generalized_state"] = rt.get_generalized_state(as_numpy=False)
        traj_ep1.append(o)

out_path.write_text(json.dumps({"trajectory": traj, "trajectory_ep1": traj_ep1}), encoding="utf-8")
""",
                encoding="utf-8",
            )

            py_proc = subprocess.run(
                [
                    sys.executable,
                    "-S",
                    str(py_driver),
                    str(bundle_dir),
                    str(controls_path),
                    "0",
                    str(py_out),
                ],
                capture_output=True,
                text=True,
                env=cli_env,
                cwd=iso_cwd,
                check=False,
            )
            self.assertEqual(py_proc.returncode, 0, py_proc.stderr)
            py_doc = json.loads(py_out.read_text(encoding="utf-8"))
            self.assertEqual(len(py_doc["trajectory"]), 26)
            self.assertEqual(len(py_doc["trajectory_ep1"]), 26)

            # Assert 100% BIT-EXACT tick-by-tick parity across Python ep0, Python ep1, and CLI!
            for t in range(26):
                self.assertEqual(
                    py_doc["trajectory"][t],
                    cli_cont_doc["trajectory"][t],
                    f"Python vs CLI bit-exact parity failed at tick {t}",
                )
                self.assertEqual(
                    _normalize_obs_for_episode_and_pause(py_doc["trajectory"][t]),
                    _normalize_obs_for_episode_and_pause(py_doc["trajectory_ep1"][t]),
                    f"Python Reset replay parity failed at tick {t}",
                )

            # 5. CLI invalid-argument fail-closed checks (exit code 2), P2-1 control range guard,
            #    and P2-2 reset_check trajectory_checked/trajectory_exact distinction.
            bad_proc = subprocess.run(
                [cli_bin, "run", "--bundle", str(bundle_dir), "--steps", "5", "--pause-at", "9"],
                capture_output=True,
                text=True,
                env=cli_env,
                cwd=iso_cwd,
                check=False,
            )
            self.assertEqual(bad_proc.returncode, 2)

            bad_sub = subprocess.run(
                [cli_bin, "unknown-subcommand"],
                capture_output=True,
                text=True,
                env=cli_env,
                cwd=iso_cwd,
                check=False,
            )
            self.assertEqual(bad_sub.returncode, 2)

            oob_controls_path = root / "controls_oob.json"
            oob_controls_path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "actions": [
                            {
                                "tick": 0,
                                "op": "set_joint_control",
                                "robot": "arm_bot",
                                "joint": "shoulder",
                                "mode": "position",
                                "target": 0.25,
                            },
                            {
                                "tick": 16,
                                "op": "set_joint_control",
                                "robot": "arm_bot",
                                "joint": "missing_joint",
                                "mode": "position",
                                "target": 0.5,
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            oob_cmd = [
                cli_bin,
                "run",
                "--bundle",
                str(bundle_dir),
                "--steps",
                "16",
                "--controls",
                str(oob_controls_path),
            ]
            oob_reject = subprocess.run(
                oob_cmd, capture_output=True, text=True, env=cli_env, cwd=iso_cwd, check=False
            )
            self.assertEqual(oob_reject.returncode, 2, oob_reject.stdout)
            self.assertIn("tick >= --steps", oob_reject.stderr)

            oob_allow = subprocess.run(
                [*oob_cmd, "--allow-truncated-controls"],
                capture_output=True,
                text=True,
                env=cli_env,
                cwd=iso_cwd,
                check=False,
            )
            self.assertEqual(oob_allow.returncode, 0, oob_allow.stderr)
            oob_allow_doc = json.loads(oob_allow.stdout)
            self.assertTrue(oob_allow_doc["ok"])
            self.assertTrue(oob_allow_doc["controls"]["allow_truncated"])
            self.assertEqual(oob_allow_doc["controls"]["total_actions"], 2)
            self.assertEqual(oob_allow_doc["controls"]["executed_actions"], 1)
            self.assertEqual(oob_allow_doc["controls"]["unexecuted_actions"], 1)

            reset_no_traj_cmd = [
                cli_bin,
                "run",
                "--bundle",
                str(bundle_dir),
                "--steps",
                "8",
                "--reset-check",
            ]
            reset_no_traj = subprocess.run(
                reset_no_traj_cmd, capture_output=True, text=True, env=cli_env, cwd=iso_cwd, check=False
            )
            self.assertEqual(reset_no_traj.returncode, 0, reset_no_traj.stderr)
            reset_no_traj_doc = json.loads(reset_no_traj.stdout)
            self.assertTrue(reset_no_traj_doc["reset_check"]["requested"])
            self.assertTrue(reset_no_traj_doc["reset_check"]["passed"])
            self.assertFalse(reset_no_traj_doc["reset_check"]["trajectory_checked"])
            self.assertIsNone(reset_no_traj_doc["reset_check"]["trajectory_exact"])

            # Confirm zero imgui.ini leakage in isolated HOME/CWD.
            self.assertFalse((iso_home / "imgui.ini").exists())
            self.assertFalse((iso_cwd / "imgui.ini").exists())

    def test_sensor_v1_values_and_legacy_truncated_fail_closed(self) -> None:
        if not _has_mujoco_cpu():
            self.skipTest("MuJoCo CPU backend not available in this build.")
        cli_bin = os.environ.get("GOBOT_BUNDLE_RUN_BIN", "")
        self.assertTrue(cli_bin and Path(cli_bin).is_file(), f"Missing CLI binary: {cli_bin}")

        with tempfile.TemporaryDirectory(prefix="gobot_s47c1b_py_") as tmp:
            root_dir = Path(tmp)
            project_dir = root_dir / "proj"
            bundle_dir = root_dir / "bundle"
            project_dir.mkdir(parents=True, exist_ok=True)

            gobot.set_project_path(str(project_dir))
            ctx = gobot.app.create_context()
            ctx.set_project_path(str(project_dir))

            scene_root = gobot.create_node("Node3D", "PySensorScene")
            ps = gobot.create_node("PhysicsSettings", "PhysicsSettings")
            ps.fixed_time_step = 0.005
            scene_root.add_child(ps)

            terrain = gobot.create_node("Terrain3D", "py_floor")
            terrain.stable_id = "py_floor"
            terrain.add_box((0.0, 0.0, -0.5), (4.0, 4.0, 1.0))
            scene_root.add_child(terrain)

            bot = gobot.create_node("Robot3D", "arm_bot")
            bot.stable_id = "arm_bot"
            base = gobot.create_node("Link3D", "base_link")
            base.stable_id = "base_link"
            base.position = (0.0, 0.0, 0.5)
            base.has_inertial = True
            base.mass = 2.0
            base.inertia_diagonal = (0.02, 0.02, 0.02)
            base_col = gobot.create_box_collision("base_col", (0.2, 0.2, 0.2))
            base_col.stable_id = "base_col"
            base.add_child(base_col)

            clean_imu = gobot.create_node("IMUSensor3D", "clean_imu")
            clean_imu.stable_id = "clean_imu"
            base.add_child(clean_imu)

            foot_contact = gobot.create_node("ContactSensor3D", "foot_contact")
            foot_contact.stable_id = "foot_contact"
            base.add_child(foot_contact)

            down_scan = gobot.create_node("HeightScanner3D", "down_scan")
            down_scan.stable_id = "down_scan"
            down_scan.sample_offsets = [(0.0, 0.0, 0.0)]
            down_scan.ray_direction = (0.0, 0.0, -1.0)
            down_scan.ray_direction_world_space = True
            down_scan.max_distance = 3.0
            base.add_child(down_scan)

            bot.add_child(base)
            scene_root.add_child(bot)

            world_scan = gobot.create_node("HeightScanner3D", "world_scan")
            world_scan.stable_id = "world_scan"
            world_scan.position = (0.2, 0.0, 1.5)
            world_scan.sample_offsets = [(0.0, 0.0, 0.0)]
            world_scan.ray_direction = (0.0, 0.0, -1.0)
            world_scan.ray_direction_world_space = True
            world_scan.max_distance = 3.0
            scene_root.add_child(world_scan)

            gobot.save_scene(scene_root, str(project_dir / "py_sensors.jscn"))
            summary = gobot.export_readonly_scene_bundle(
                "res://py_sensors.jscn",
                str(bundle_dir),
                require_double_precision=True,
                include_compiled_mujoco_artifact=True,
                check_initial_self_contacts=False,
            )
            self.assertTrue(summary["ok"], summary)

            # 1. Full v1 bundle loads strictly with complete sensors and non-empty 13-ch IMU values.
            rt = gobot.SceneBundleRuntime()
            load_res = rt.load(
                bundle_dir,
                allow_f32_preview=False,
                start_paused=True,
                require_complete_sensor_descriptors=True,
            )
            self.assertTrue(load_res.ok, load_res.error)
            self.assertFalse(rt.has_incomplete_sensors)
            self.assertEqual(rt.sensor_diagnostics, [])
            binfo = rt.get_bundle_info()
            self.assertIsNotNone(binfo)
            assert binfo is not None
            self.assertEqual(
                binfo["required_features"],
                ["loose_sensors_v1", "sensor_contact_v1", "sensor_raycast_v1"],
            )

            obs = rt.get_observation(as_numpy=False)
            obs_np = rt.get_observation(as_numpy=True)
            sensors = {s["name"]: s for s in obs["robots"][0]["sensors"]}
            self.assertTrue(sensors["clean_imu"]["valid"])
            self.assertFalse(sensors["clean_imu"]["descriptor_incomplete"])
            self.assertEqual(len(sensors["clean_imu"]["channel_names"]), 13)
            self.assertEqual(len(sensors["clean_imu"]["values"]), 13)
            imu_np_vals = obs_np["robots"][0]["sensors"][0]["values"]
            self.assertIsInstance(imu_np_vals, np.ndarray)
            self.assertEqual(imu_np_vals.dtype, np.float64)
            self.assertEqual(imu_np_vals.shape, (13,))

            self.assertTrue(sensors["down_scan"]["valid"])
            self.assertEqual(len(sensors["down_scan"]["hits"]), 1)
            self.assertTrue(sensors["down_scan"]["hits"][0]["hit"])
            self.assertEqual(sensors["down_scan"]["hits"][0]["terrain_name"], "py_floor")

            self.assertEqual(len(obs["loose_sensors"]), 1)
            self.assertTrue(obs["loose_sensors"][0]["valid"])
            self.assertEqual(obs["loose_sensors"][0]["hits"][0]["terrain_name"], "py_floor")

            cl_ok = rt.validate_required_sensors_for_closed_loop(
                ["arm_bot::clean_imu", "arm_bot::foot_contact", "arm_bot::down_scan", "world_scan"]
            )
            self.assertTrue(cl_ok["ok"], cl_ok["error"])
            rt.unload()

            # 2. Simulate legacy v1 bundle (strip optional v1 extensions & required_features, re-sign).
            legacy_dir = root_dir / "legacy_bundle"
            shutil.copytree(bundle_dir, legacy_dir)
            desc_path = legacy_dir / "scene_descriptor.v1.json"
            desc = json.loads(desc_path.read_text(encoding="utf-8"))
            desc["provenance"].pop("required_features", None)
            desc.pop("loose_sensors", None)
            for r in desc["robots"]:
                for s in r["sensors"]:
                    s.pop("channel_names", None)
                    s.pop("noise_model", None)
                    s.pop("contact", None)
                    s.pop("raycast", None)
            desc_path.write_text(json.dumps(desc, indent=2) + "\n", encoding="utf-8")
            manifest_path = legacy_dir / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest.pop("required_features", None)
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            _resign_bundle(legacy_dir)

            # Strict load fails closed in Python.
            strict_res = rt.load(
                legacy_dir,
                allow_f32_preview=False,
                require_complete_sensor_descriptors=True,
            )
            self.assertFalse(strict_res.ok)
            self.assertFalse(rt.is_loaded)

            # Read-only load succeeds, keeps clean_imu valid, and marks contact/down_scan incomplete.
            ro_res = rt.load(
                legacy_dir,
                allow_f32_preview=False,
                require_complete_sensor_descriptors=False,
            )
            self.assertTrue(ro_res.ok, ro_res.error)
            self.assertTrue(rt.has_incomplete_sensors)
            self.assertEqual(len(rt.sensor_diagnostics), 2)
            self.assertTrue(rt.step(3).ok)

            lobs = rt.get_observation(as_numpy=False)
            lsensors = {s["name"]: s for s in lobs["robots"][0]["sensors"]}
            self.assertTrue(lsensors["clean_imu"]["valid"])
            self.assertEqual(len(lsensors["clean_imu"]["values"]), 13)
            for name in ("foot_contact", "down_scan"):
                self.assertFalse(lsensors[name]["valid"])
                self.assertTrue(lsensors[name]["descriptor_incomplete"])
                self.assertEqual(lsensors[name]["values"], [])
                self.assertEqual(lsensors[name]["sample_count"], 0)

            self.assertTrue(
                rt.validate_required_sensors_for_closed_loop(["arm_bot::clean_imu"])["ok"]
            )
            self.assertFalse(
                rt.validate_required_sensors_for_closed_loop(["arm_bot::foot_contact"])["ok"]
            )
            self.assertFalse(
                rt.validate_required_sensors_for_closed_loop(["arm_bot::down_scan"])["ok"]
            )
            rt.unload()

            # CLI --strict-sensors rejects legacy truncated bundle while default succeeds.
            iso_home = root_dir / "iso_home"
            iso_cwd = root_dir / "iso_cwd"
            iso_home.mkdir()
            iso_cwd.mkdir()
            cli_env = _display_free_env(iso_home)
            strict_proc = subprocess.run(
                [cli_bin, "run", "--bundle", str(legacy_dir), "--steps", "2", "--strict-sensors"],
                capture_output=True,
                text=True,
                env=cli_env,
                cwd=iso_cwd,
                check=False,
            )
            self.assertNotEqual(strict_proc.returncode, 0)
            ok_proc = subprocess.run(
                [cli_bin, "run", "--bundle", str(legacy_dir), "--steps", "2"],
                capture_output=True,
                text=True,
                env=cli_env,
                cwd=iso_cwd,
                check=False,
            )
            self.assertEqual(ok_proc.returncode, 0, ok_proc.stderr)
            self.assertEqual(
                len(json.loads(ok_proc.stdout)["final_observation"]["sensor_diagnostics"]), 2
            )


if __name__ == "__main__":
    unittest.main()
