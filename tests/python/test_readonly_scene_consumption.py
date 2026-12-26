import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import gobot


class TestReadOnlySceneConsumption(unittest.TestCase):
    def test_python_extract_and_bundle_export_and_precision_gate(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gobot_py_s42_") as tmp:
            project_dir = Path(tmp) / "project"
            project_dir.mkdir(parents=True, exist_ok=True)
            gobot.set_project_path(str(project_dir))
            ctx = gobot.app.create_context()
            ctx.set_project_path(str(project_dir))

            root = gobot.create_node("Node3D", "World")
            ps = gobot.create_node("PhysicsSettings", "PhysicsSettings")
            ps.fixed_time_step = 0.002
            ps.iterations = 50
            root.add_child(ps)

            body = gobot.create_node("RigidBody3D", "CargoA")
            body.stable_id = "cargo_01"
            body.semantic_label = "cargo"
            body.position = (0.3, 0.1, 0.5)
            body.mass = 1.5
            col = gobot.create_box_collision("CargoCol", (0.2, 0.2, 0.2))
            col.stable_id = "cargo_01_col"
            body.add_child(col)
            root.add_child(body)

            cam = gobot.create_node("Camera3D", "OverviewCam")
            cam.stable_id = "overview_cam"
            cam.position = (1.0, 0.0, 1.2)
            cam.image_width = 640
            cam.image_height = 480
            cam.stereo_baseline = 0.06
            root.add_child(cam)

            gobot.save_scene(root, str(project_dir / "demo.jscn"))
            self.assertTrue((project_dir / "demo.jscn").is_file())

            precision = gobot.get_build_real_precision()
            self.assertIn(precision, ("f32", "f64"))

            if precision == "f32":
                with self.assertRaises(RuntimeError) as exc_info:
                    gobot.extract_scene_descriptor("res://demo.jscn")
                self.assertIn("precision_mismatch", str(exc_info.exception))
                desc = gobot.extract_scene_descriptor(
                    "res://demo.jscn",
                    require_double_precision=False,
                    include_compiled_mujoco_artifact=True,
                )
                self.assertTrue(desc["provenance"]["allow_f32_preview"])
            else:
                desc = gobot.extract_scene_descriptor(
                    "res://demo.jscn",
                    require_double_precision=True,
                    include_compiled_mujoco_artifact=True,
                )
                self.assertFalse(desc["provenance"]["allow_f32_preview"])

            self.assertEqual(desc["schema_version"], 1)
            self.assertEqual(desc["provenance"]["build_real_precision"], precision)
            self.assertEqual(len(desc["robots"]), 1)
            self.assertEqual(desc["robots"][0]["stable_key"], "cargo_01")
            self.assertEqual(len(desc["cameras"]), 1)
            self.assertEqual(desc["cameras"][0]["stable_key"], "overview_cam")
            self.assertAlmostEqual(desc["cameras"][0]["stereo_baseline_m"], 0.06, places=6)
            self.assertIsNotNone(desc["compiled_physics_artifact"])

            bundle_dir = Path(tmp) / "bundle"
            summary = gobot.export_readonly_scene_bundle(
                "res://demo.jscn",
                str(bundle_dir),
                require_double_precision=(precision == "f64"),
                include_compiled_mujoco_artifact=True,
            )
            self.assertTrue(summary["ok"])
            self.assertTrue((bundle_dir / "scene_descriptor.v1.json").is_file())
            self.assertTrue((bundle_dir / "compiled_model.xml").is_file())
            self.assertTrue((bundle_dir / "manifest.json").is_file())
            self.assertTrue((bundle_dir / "manifest.sha256").is_file())

            # Verify every entry in manifest.sha256 matches actual file bytes.
            for line in (bundle_dir / "manifest.sha256").read_text(encoding="utf-8").splitlines():
                expected_sha, relpath = line.split("  ", 1)
                actual_sha = hashlib.sha256((bundle_dir / relpath).read_bytes()).hexdigest()
                self.assertEqual(actual_sha, expected_sha, f"SHA-256 mismatch for {relpath}")

            manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["descriptor_sha256"], summary["descriptor_sha256"])

            # Non-empty existing bundle directory refuses overwrite by default, succeeds with overwrite=True.
            with self.assertRaises(RuntimeError) as exc_info:
                gobot.export_readonly_scene_bundle(
                    "res://demo.jscn",
                    str(bundle_dir),
                    require_double_precision=(precision == "f64"),
                    include_compiled_mujoco_artifact=True,
                )
            self.assertIn("io_error", str(exc_info.exception))

            summary_overwrite = gobot.export_readonly_scene_bundle(
                "res://demo.jscn",
                str(bundle_dir),
                require_double_precision=(precision == "f64"),
                include_compiled_mujoco_artifact=True,
                overwrite=True,
            )
            self.assertTrue(summary_overwrite["ok"])

            # Non-bundle user directory with assets/ is NEVER overwritten even with overwrite=True.
            user_dir = Path(tmp) / "user_dir"
            (user_dir / "assets").mkdir(parents=True, exist_ok=True)
            keep_file = user_dir / "assets" / "keep.txt"
            keep_file.write_text("user-owned", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                gobot.export_readonly_scene_bundle(
                    "res://demo.jscn",
                    str(user_dir),
                    require_double_precision=(precision == "f64"),
                    overwrite=True,
                )
            self.assertEqual(keep_file.read_text(encoding="utf-8"), "user-owned")

    def test_python_s44a_validate_verify_diff_and_batch_workflow(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gobot_py_s44a_") as tmp:
            project_dir = Path(tmp) / "project"
            project_dir.mkdir(parents=True, exist_ok=True)
            gobot.set_project_path(str(project_dir))
            ctx = gobot.app.create_context()
            ctx.set_project_path(str(project_dir))

            precision = gobot.get_build_real_precision()
            req_f64 = precision == "f64"

            def build_scene(filename: str, body_name: str, mass: float, pos_x: float, with_id: bool = True) -> str:
                root = gobot.create_node("Node3D", "World")
                ps = gobot.create_node("PhysicsSettings", "PhysicsSettings")
                ps.fixed_time_step = 0.002
                root.add_child(ps)

                body = gobot.create_node("RigidBody3D", body_name)
                if with_id:
                    body.stable_id = "cargo_01"
                body.position = (pos_x, 0.0, 0.5)
                body.mass = mass
                col = gobot.create_box_collision("CargoCol", (0.2, 0.2, 0.2))
                if with_id:
                    col.stable_id = "cargo_01_col"
                body.add_child(col)
                root.add_child(body)
                gobot.save_scene(root, str(project_dir / filename))
                return f"res://{filename}"

            s_base = build_scene("base.jscn", "CargoA", 1.5, 0.3, with_id=True)
            s_renamed = build_scene("renamed.jscn", "CargoARenamed", 1.5, 0.3, with_id=True)
            s_phys = build_scene("phys.jscn", "CargoA", 2.2, 0.3, with_id=True)
            s_fallback = build_scene("fallback.jscn", "NoIdBody", 1.5, 0.3, with_id=False)

            # 1. Zero-write validate + authored stable_id gate
            val_ok = gobot.validate_readonly_scene(
                s_base,
                require_double_precision=req_f64,
                require_authored_stable_ids=True,
            )
            self.assertTrue(val_ok["ok"])
            self.assertEqual(val_ok["path_fallback_entity_count"], 0)

            val_fb = gobot.validate_readonly_scene(
                s_fallback,
                require_double_precision=req_f64,
                require_authored_stable_ids=True,
            )
            self.assertFalse(val_fb["ok"])
            self.assertEqual(val_fb["error_code"], "path_fallback_identity_not_allowed")

            # 2. Export + verify-bundle (fresh & stale on external resource mutation)
            stl_v1 = (
                "solid tri\n"
                "  facet normal 0 0 1\n"
                "    outer loop\n"
                "      vertex 0 0 0\n"
                "      vertex 0.05 0 0\n"
                "      vertex 0 0.05 0\n"
                "    endloop\n"
                "  endfacet\n"
                "endsolid tri\n"
            )
            stl_v2 = stl_v1.replace("0.05", "0.09")
            ext_mesh = project_dir / "assets" / "dummy.stl"
            ext_mesh.parent.mkdir(parents=True, exist_ok=True)
            ext_mesh.write_text(stl_v1, encoding="utf-8")
            base_doc = json.loads((project_dir / "base.jscn").read_text(encoding="utf-8"))
            base_doc["__EXT_RESOURCES__"].append(
                {"__ID__": "ext_stl", "__PATH__": "res://assets/dummy.stl", "__TYPE__": "ArrayMesh"}
            )
            (project_dir / "base.jscn").write_text(json.dumps(base_doc, indent=2) + "\n", encoding="utf-8")

            b_base = Path(tmp) / "b_base"
            b_renamed = Path(tmp) / "b_renamed"
            b_phys = Path(tmp) / "b_phys"
            exp_base = gobot.export_readonly_scene_bundle(
                s_base, str(b_base), require_double_precision=req_f64
            )
            self.assertTrue(exp_base["ok"])
            self.assertEqual(exp_base["referenced_resource_count"], 1)
            gobot.export_readonly_scene_bundle(s_renamed, str(b_renamed), require_double_precision=req_f64)
            gobot.export_readonly_scene_bundle(s_phys, str(b_phys), require_double_precision=req_f64)

            ver_fresh = gobot.verify_readonly_scene_bundle(
                str(b_base),
                require_double_precision=req_f64,
                against_project_dir=str(project_dir),
            )
            self.assertTrue(ver_fresh["ok"])
            self.assertFalse(ver_fresh["stale"])

            # Mutate ONLY external .stl -> stale!
            ext_mesh.write_text(stl_v2, encoding="utf-8")
            ver_stale = gobot.verify_readonly_scene_bundle(
                str(b_base),
                require_double_precision=req_f64,
                against_project_dir=str(project_dir),
            )
            self.assertFalse(ver_stale["ok"])
            self.assertTrue(ver_stale["stale"])
            self.assertEqual(ver_stale["error_code"], "stale_bundle")
            self.assertEqual(ver_stale["stale_dependencies"][0]["kind"], "resource")
            ext_mesh.write_text(stl_v1, encoding="utf-8")

            # 3. Diff bundles: pure rename = 0 physics changes & non-breaking; mass change = breaking
            diff_rename = gobot.diff_readonly_scene_bundles(
                str(b_base), str(b_renamed), require_double_precision=req_f64
            )
            self.assertTrue(diff_rename["ok"])
            self.assertGreater(diff_rename["renamed_count"], 0)
            self.assertEqual(diff_rename["physics_changed_count"], 0)
            self.assertEqual(diff_rename["moved_count"], 0)
            self.assertFalse(diff_rename["has_breaking_changes"])

            diff_phys = gobot.diff_readonly_scene_bundles(
                str(b_base), str(b_phys), require_double_precision=req_f64
            )
            self.assertTrue(diff_phys["ok"])
            self.assertGreater(diff_phys["physics_changed_count"], 0)
            self.assertTrue(diff_phys["has_breaking_changes"])

            # 4. Batch failure isolation (P2)
            catalog_path = project_dir / "catalog.json"
            catalog_path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "project_root": ".",
                        "default_export_options": {"require_double_precision": req_f64},
                        "scenes": [
                            {"id": "ok_base", "scene": s_base, "bundle_dir": "batch_out/base"},
                            {"id": "missing_scene", "scene": "res://missing.jscn", "bundle_dir": "batch_out/bad"},
                            {"id": "ok_phys", "scene": s_phys, "bundle_dir": "batch_out/phys"},
                        ],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            batch_rep = gobot.run_scene_catalog_batch(str(catalog_path), mode="export", overwrite=True)
            self.assertFalse(batch_rep["ok"])
            self.assertEqual(batch_rep["passed_count"], 2)
            self.assertEqual(batch_rep["failed_count"], 1)
            self.assertTrue((project_dir / "batch_out" / "base" / "manifest.json").is_file())
            self.assertTrue((project_dir / "batch_out" / "phys" / "manifest.json").is_file())

    def test_python_s45b_initial_self_contact_preflight(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gobot_py_s45b_") as tmp:
            project_dir = Path(tmp) / "project"
            project_dir.mkdir(parents=True, exist_ok=True)
            gobot.set_project_path(str(project_dir))
            ctx = gobot.app.create_context()
            ctx.set_project_path(str(project_dir))
            req_f64 = gobot.get_build_real_precision() == "f64"

            def save_dual_jaw(filename: str, init_q: float) -> str:
                root = gobot.create_node("Node3D", "World")
                bot = gobot.create_node("Robot3D", "jaw_bot")
                bot.stable_id = "jaw_bot"
                root.add_child(bot)

                base = gobot.create_node("Link3D", "base_link")
                base.stable_id = "base_link"
                base.has_inertial = True
                base.mass = 2.0
                base.inertia_diagonal = (0.02, 0.02, 0.02)
                bot.add_child(base)

                for side, sign in (("left", -1.0), ("right", 1.0)):
                    j = gobot.create_node("Joint3D", f"{side}_jaw_joint")
                    j.stable_id = f"{side}_jaw_joint"
                    j.joint_type = gobot.JointType.Revolute
                    j.parent_link = "base_link"
                    j.child_link = f"{side}_jaw_link"
                    j.position = (sign * 0.05, 0.0, 0.40)
                    j.axis = (0.0, -sign, 0.0)
                    j.lower_limit = 0.0
                    j.upper_limit = 2.0
                    j.joint_reference_position = 0.0
                    j.initial_position = init_q
                    base.add_child(j)

                    lnk = gobot.create_node("Link3D", f"{side}_jaw_link")
                    lnk.stable_id = f"{side}_jaw_link"
                    lnk.has_inertial = True
                    lnk.mass = 0.2
                    lnk.inertia_diagonal = (0.001, 0.001, 0.001)
                    j.add_child(lnk)

                    col = gobot.create_box_collision(
                        f"{side}_jaw_col", (0.06, 0.04, 0.04), (-sign * 0.025, 0.0, -0.05)
                    )
                    col.stable_id = f"{side}_jaw_col"
                    lnk.add_child(col)

                gobot.save_scene(root, str(project_dir / filename))
                return f"res://{filename}"

            s_overlap = save_dual_jaw("overlap.jscn", 0.0)
            s_clear = save_dual_jaw("clear.jscn", 0.5)

            mujoco_avail = any(
                b["name"] == "MuJoCo CPU" and b["available"] for b in gobot.backend_infos()
            )
            rep_warn = gobot.validate_readonly_scene(
                s_overlap, require_double_precision=req_f64
            )
            self.assertTrue(rep_warn["ok"])
            isc = rep_warn["initial_self_contact_check"]
            if mujoco_avail:
                self.assertTrue(isc["executed"])
                self.assertEqual(isc["status"], "warning")
                self.assertEqual(isc["pair_count"], 1)
                self.assertGreater(isc["max_penetration_m"], 0.008)
                self.assertEqual(
                    {j["joint_name"] for j in isc["pairs"][0]["relevant_joints"]},
                    {"left_jaw_joint", "right_jaw_joint"},
                )

                rep_fail = gobot.validate_readonly_scene(
                    s_overlap,
                    require_double_precision=req_f64,
                    fail_on_initial_self_contact=True,
                )
                self.assertFalse(rep_fail["ok"])
                self.assertEqual(rep_fail["error_code"], "initial_self_contact_detected")

                rep_clear = gobot.validate_readonly_scene(
                    s_clear,
                    require_double_precision=req_f64,
                    initial_self_contact_penetration_threshold_m=0.0,
                    fail_on_initial_self_contact=True,
                )
                self.assertTrue(rep_clear["ok"])
                self.assertEqual(rep_clear["initial_self_contact_check"]["status"], "passed")
                self.assertEqual(rep_clear["initial_self_contact_check"]["pair_count"], 0)
            else:
                self.assertFalse(isc["executed"])
                self.assertEqual(isc["status"], "skipped_backend_unavailable")


if __name__ == "__main__":
    unittest.main()
