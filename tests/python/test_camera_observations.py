"""End-to-end Python verification for S3.3 wrist cameras, stereo cameras & decoupled observations."""

from __future__ import annotations

import math
from pathlib import Path
import tempfile

import gobot
import numpy as np


def _has_mujoco() -> bool:
    return any(
        info["name"] == "MuJoCo CPU" and info["available"]
        for info in gobot.backend_infos()
    )


def _write_camera_mjcf(path: Path) -> None:
    path.write_text(
        """<mujoco model="py_camera_bot">
  <compiler angle="radian"/>
  <worldbody>
    <geom name="target_box" type="box" pos="0 0 2.2" size="0.2 0.2 0.2" contype="0" conaffinity="0" rgba="0.8 0.2 0.2 1"/>
    <camera name="world_cam" pos="1.0 -2.0 1.2" fovy="55" resolution="320 240"/>
    <body name="base_link" pos="0 0 0.2">
      <inertial pos="0 0 0" mass="5" diaginertia="0.2 0.2 0.2"/>
      <body name="arm_link" pos="0 0 0.2">
        <inertial pos="0 0 0" mass="0.5" diaginertia="0.02 0.02 0.02"/>
        <joint name="arm_pan" type="hinge" axis="0 1 0" range="-1.5 1.5" armature="0.05" damping="1.0"/>
        <camera name="wrist_rgb" pos="0 0 0.05" quat="0 1 0 0"
                resolution="128 96" sensorsize="0.0064 0.0048"
                focalpixel="80 80" principalpixel="0 0"/>
        <camera name="head_stereo" pos="0 0 0.05" quat="0 1 0 0"
                resolution="128 96" sensorsize="0.0064 0.0048"
                focalpixel="80 80" principalpixel="0 0" ipd="0.20"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="arm_pan_act" joint="arm_pan" kp="30" kv="2"/>
  </actuator>
</mujoco>
""",
        encoding="utf-8",
    )


def test_camera3d_python_api_and_intrinsics() -> None:
    cam = gobot.create_node("Camera3D", "wrist_cam")
    assert isinstance(cam, gobot.Camera3D)
    assert isinstance(cam, gobot.scene.Camera3D)

    cam.optical_frame = gobot.CameraOpticalFrame.OpenCV
    cam.set_pinhole_intrinsics(640, 480, 520.0, 515.0, 325.0, 238.0)
    cam.stereo_baseline = 0.063
    cam.frame_id = "wrist_optical"

    intr = cam.intrinsics()
    assert intr["width"] == 640
    assert intr["height"] == 480
    assert math.isclose(intr["fx"], 520.0, rel_tol=1e-4)
    assert math.isclose(intr["fy"], 515.0, rel_tol=1e-4)
    assert math.isclose(intr["cx"], 325.0, rel_tol=1e-4)
    assert math.isclose(intr["cy"], 238.0, rel_tol=1e-4)
    assert intr["optical_frame"] == "opencv"
    np.testing.assert_allclose(
        intr["K"],
        [[520.0, 0.0, 325.0], [0.0, 515.0, 238.0], [0.0, 0.0, 1.0]],
        atol=1e-4,
    )

    ext = cam.extrinsics()
    assert ext["optical_frame"] == "opencv"
    assert ext["world_from_opencv"].shape == (4, 4)
    assert ext["view_gl"].shape == (4, 4)


def test_mjcf_cameras_multienv_observation_and_stereo_sync() -> None:
    if not _has_mujoco():
        return

    with tempfile.TemporaryDirectory(prefix="gobot_s33_py_") as tmpdir:
        tmp = Path(tmpdir)
        xml_path = tmp / "py_camera_bot.xml"
        scene_path = tmp / "py_camera_bot.jscn"
        _write_camera_mjcf(xml_path)

        ctx = gobot.app.create_context()
        ctx.set_project_path(str(tmp))
        gobot.import_mjcf_scene(str(xml_path), str(scene_path))
        root = ctx.load_scene(str(scene_path))
        ctx.build_world(gobot.PhysicsBackendType.MuJoCoCpu)
        ctx.configure_batch_world(2)
        wrist_cam = root.find("base_link/arm_pan/arm_link/wrist_rgb")
        stereo_cam = root.find("base_link/arm_pan/arm_link/head_stereo")
        assert isinstance(wrist_cam, gobot.Camera3D)
        assert isinstance(stereo_cam, gobot.Camera3D)
        assert wrist_cam.intrinsics_mode == gobot.CameraIntrinsicsMode.Pinhole
        assert math.isclose(stereo_cam.stereo_baseline, 0.20, rel_tol=1e-5)

        # Diverge env 0 and env 1 joint targets and step different tick counts.
        ctx.set_batch_joint_position_target(0, "py_camera_bot", "arm_pan", 0.55)
        ctx.set_batch_joint_position_target(1, "py_camera_bot", "arm_pan", -0.55)
        ctx.step_batch_env(0, 60)
        ctx.step_batch_env(1, 90)

        snap0 = ctx.capture_observation_snapshot(environment_index=0)
        snap1 = ctx.capture_observation_snapshot(environment_index=1)
        assert snap0.has_simulation_state and snap1.has_simulation_state
        assert snap0.environment_id == 0
        assert snap1.environment_id == 1
        assert snap0.simulation_tick == 60
        assert snap1.simulation_tick == 90
        assert snap1.simulation_time > snap0.simulation_time
        assert snap0.environment_epoch >= 1
        assert snap1.environment_epoch >= 1
        assert len(snap0.cameras) == 3

        # P1-2: resetting env 1 bumps ONLY env 1's environment_epoch while keeping
        # global simulation_epoch and env 0's environment_epoch unchanged.
        env0_epoch_before = snap0.environment_epoch
        env1_epoch_before = snap1.environment_epoch
        sim_epoch_before = snap1.simulation_epoch
        ctx.reset_batch_env(1)
        ctx.set_batch_joint_position_target(1, "py_camera_bot", "arm_pan", 0.55)
        ctx.step_batch_env(1, 90)
        snap1_round2 = ctx.capture_observation_snapshot(environment_index=1)
        snap0_after = ctx.capture_observation_snapshot(environment_index=0)
        assert snap1_round2.simulation_tick == 90
        assert math.isclose(snap1_round2.simulation_time, snap1.simulation_time, rel_tol=1e-9)
        assert snap1_round2.simulation_epoch == sim_epoch_before
        assert snap1_round2.environment_epoch > env1_epoch_before
        assert snap0_after.environment_epoch == env0_epoch_before

        cam0 = snap0.find_camera("wrist_rgb")
        cam1 = snap1.find_camera("wrist_rgb")
        cam1_r2 = snap1_round2.find_camera("wrist_rgb")
        assert cam0 is not None and cam1 is not None and cam1_r2 is not None
        p0 = np.asarray(cam0["extrinsics"]["world_position"])
        p1 = np.asarray(cam1["extrinsics"]["world_position"])
        p1_r2 = np.asarray(cam1_r2["extrinsics"]["world_position"])
        r0 = np.asarray(cam0["extrinsics"]["world_from_opencv"])[:3, :3]
        r1 = np.asarray(cam1["extrinsics"]["world_from_opencv"])[:3, :3]
        assert float(np.linalg.norm(p0 - p1)) > 0.02
        assert float(np.linalg.norm(p1 - p1_r2)) > 0.02
        assert float(np.linalg.norm(r0 - r1)) > 0.3

        # P1-1: detached camera missing from explicit snapshot MUST fail closed (never fall back to live camera).
        detached_cam = gobot.create_node("Camera3D", "detached_cam")
        detached_cam.set_pinhole_intrinsics(128, 96, 80.0, 80.0, 64.0, 48.0)
        detached_cam.stereo_baseline = 0.15
        detached_mono = gobot.render.CameraSensor(detached_cam, root=root, device="cpu")
        detached_stereo = gobot.render.StereoCameraSensor(detached_cam, root=root, device="cpu")

        # Real pixel rendering + synchronized stereo disparity when EGL is available.
        wrist_sensor = gobot.render.CameraSensor(
            wrist_cam, root=root, outputs=("rgb", "linear_depth", "instance_id"), device="cpu"
        )
        stereo_sensor = gobot.render.StereoCameraSensor(
            stereo_cam, root=root, outputs=("rgb", "linear_depth", "instance_id"), device="cpu"
        )
        try:
            wrist_frame = wrist_sensor.capture(snap0)
            stereo_frame = stereo_sensor.capture(snap0)
        except RuntimeError as error:
            if "EGL" in str(error) or "egl" in str(error):
                return
            raise

        for fn in (lambda: detached_mono.capture(snap0), lambda: detached_stereo.capture(snap0)):
            try:
                fn()
                raise AssertionError("explicit snapshot with missing camera must raise RuntimeError")
            except RuntimeError as error:
                assert "missing from the provided ObservationSceneSnapshot" in str(error), str(error)

        # Mutating live camera intrinsics after snap0 MUST NOT change repeated renders from snap0.
        orig_fx = wrist_frame.intrinsics["fx"]
        wrist_cam.set_pinhole_intrinsics(128, 96, 150.0, 150.0, 20.0, 20.0)
        wrist_frame_again = wrist_sensor.capture(snap0)
        assert math.isclose(wrist_frame_again.intrinsics["fx"], orig_fx, rel_tol=1e-9)

        assert wrist_frame.environment_id == 0
        assert wrist_frame.environment_epoch == snap0.environment_epoch
        assert wrist_frame.simulation_tick == 60
        assert math.isclose(wrist_frame.simulation_time, snap0.simulation_time, rel_tol=1e-9)
        assert stereo_frame.environment_id == 0
        assert stereo_frame.environment_epoch == snap0.environment_epoch
        assert stereo_frame.left.environment_epoch == snap0.environment_epoch
        assert stereo_frame.right.environment_epoch == snap0.environment_epoch
        assert stereo_frame.simulation_tick == 60
        assert stereo_frame.left.simulation_time == stereo_frame.right.simulation_time
        assert stereo_frame.left.simulation_tick == stereo_frame.right.simulation_tick
        assert stereo_frame.left.stereo_pair_id == stereo_frame.right.stereo_pair_id
        assert math.isclose(stereo_frame.baseline_m, 0.20, rel_tol=1e-5)
        np.testing.assert_allclose(
            stereo_frame.left_from_right_opencv[:3, 3], [0.20, 0.0, 0.0], atol=1e-5
        )
        assert stereo_frame.left["rgb"].numpy().shape == (96, 128, 3)
        assert stereo_frame.right["rgb"].numpy().shape == (96, 128, 3)

        # Also test headless stereo disparity on a centered box scene at rest (snap at env 0 after reset).
        ctx.reset_batch_env(0)
        snap_rest = ctx.capture_observation_snapshot(environment_index=0)
        assert snap_rest.environment_epoch > env0_epoch_before
        stereo_rest = stereo_sensor.capture(snap_rest)
        id_l = stereo_rest.left["instance_id"].numpy()
        id_r = stereo_rest.right["instance_id"].numpy()
        ys_l, xs_l = np.where(id_l != 0)
        ys_r, xs_r = np.where(id_r != 0)
        assert xs_l.size > 30 and xs_r.size > 30
        # Camera at z=0.45 looking along +Z (quat 0 1 0 0 flips -Z_gl to +Z_world),
        # box center z=2.2, half-size 0.2 -> front face at Z_face = 2.0 - 0.45 = 1.55m.
        expected_disp = 80.0 * 0.20 / 1.55
        measured_disp = float((xs_l + 0.5).mean() - (xs_r + 0.5).mean())
        assert abs(measured_disp - expected_disp) < 1.0, (
            f"measured stereo disparity {measured_disp:.3f} vs expected {expected_disp:.3f}"
        )


def main() -> int:
    import gc

    try:
        test_camera3d_python_api_and_intrinsics()
        test_mjcf_cameras_multienv_observation_and_stereo_sync()
    finally:
        gc.collect()
        gobot.render.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
