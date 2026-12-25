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


if __name__ == "__main__":
    unittest.main()
