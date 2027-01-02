import gc
import os
import subprocess
import sys

import gobot
import numpy as np


OUTPUTS = (
    "rgb",
    "linear_depth",
    "world_normal",
    "instance_id",
    "semantic_id",
)


def main() -> int:
    configured_raster_settings = gobot.render.RasterSettings(
        frustum_culling=False,
        anti_aliasing="disabled",
        shadow_quality="low",
        shadow_distance=24.0,
    )
    try:
        original_raster_settings = gobot.render.get_raster_settings()
        gobot.render.set_raster_settings(configured_raster_settings)
        assert gobot.render.get_raster_settings() == configured_raster_settings
        gobot.render.set_raster_settings(original_raster_settings)
    except RuntimeError as error:
        if "EGL" in str(error) or "egl" in str(error):
            print(f"render product test skipped: {error}")
            return 77
        raise
    try:
        gobot.render.RasterSettings(anti_aliasing="msaa")
        raise AssertionError("unknown raster anti-aliasing mode should fail")
    except ValueError:
        pass
    try:
        gobot.render.RasterSettings(shadow_distance=float("nan"))
        raise AssertionError("non-finite shadow distance should fail")
    except ValueError:
        pass

    root = gobot.create_node("Node3D", "World")
    root.semantic_label = "crate"
    box = gobot.create_box_visual("box", (1.0, 1.0, 1.0))
    root.add_child(box)

    camera = gobot.create_node("Camera3D", "camera")
    camera.set("eye", (0.0, -3.0, 0.0))
    camera.set("target", (0.0, 0.0, 0.0))
    camera.set("up", (0.0, 0.0, 1.0))
    camera.set("fov_y", 55.0)
    camera.set("z_near", 0.05)
    camera.set("z_far", 20.0)

    sensor = gobot.render.CameraSensor(
        camera,
        root=root,
        width=65,
        height=49,
        outputs=OUTPUTS,
        device="cpu",
        mode="minimal",
    )
    try:
        frame = sensor.capture()
    except RuntimeError as error:
        if "EGL" in str(error) or "egl" in str(error):
            print(f"render product test skipped: {error}")
            return 77
        raise

    assert set(frame.keys()) == set(OUTPUTS)
    rgb = frame["rgb"].numpy()
    depth = frame["linear_depth"].numpy()
    normal = frame["world_normal"].numpy()
    instance_id = frame["instance_id"].numpy()
    semantic_id = frame["semantic_id"].numpy()

    assert rgb.shape == (49, 65, 3) and rgb.dtype == np.uint8
    assert depth.shape == (49, 65) and depth.dtype == np.float32
    assert normal.shape == (49, 65, 3) and normal.dtype == np.float32
    assert instance_id.shape == (49, 65) and instance_id.dtype == np.uint32
    assert semantic_id.shape == (49, 65) and semantic_id.dtype == np.uint32
    assert not rgb.flags.writeable

    foreground = instance_id != 0
    background = ~foreground
    assert foreground.any()
    assert background.any()
    foreground_y, foreground_x = np.where(foreground)
    assert foreground[24, 32], (
        "center pixel missed rendered box; foreground bounds="
        f"x[{foreground_x.min()},{foreground_x.max()}] "
        f"y[{foreground_y.min()},{foreground_y.max()}]"
    )
    assert np.isfinite(depth[foreground]).all()
    assert (depth[foreground] > 0.0).all()
    assert np.isposinf(depth[background]).all()
    np.testing.assert_allclose(normal[background], 0.0)
    np.testing.assert_allclose(
        np.linalg.norm(normal[foreground], axis=1),
        1.0,
        rtol=1.0e-4,
        atol=1.0e-4,
    )
    center_depth = float(depth[24, 32])
    assert abs(center_depth - 2.5) < 1.0e-3, f"unexpected center depth: {center_depth}"
    np.testing.assert_allclose(normal[24, 32], (0.0, -1.0, 0.0), atol=1.0e-4)
    assert (semantic_id[foreground] != 0).all()
    assert (semantic_id[background] == 0).all()

    instance_values = set(int(value) for value in np.unique(instance_id[foreground]))
    semantic_values = set(int(value) for value in np.unique(semantic_id[foreground]))
    assert instance_values == set(frame.instance_id_to_path)
    assert set(frame.instance_id_to_path.values()) == {"box"}
    assert semantic_values == set(frame.semantic_id_to_label)
    assert set(frame.semantic_id_to_label.values()) == {"crate"}

    dlpack_depth = np.from_dlpack(frame["linear_depth"])
    np.testing.assert_array_equal(dlpack_depth, depth)
    assert frame["linear_depth"].__dlpack_device__() == (1, 0)

    legacy_rgb = gobot.render.capture_rgb(root=root, width=32, height=24)
    assert legacy_rgb.shape == (24, 32, 3)
    assert legacy_rgb.dtype == np.uint8
    legacy_overlay_rgb = gobot.render.capture_rgb(
        root=root,
        width=20,
        height=12,
        debug_arrows=(
            gobot.render.DebugArrow(
                start=(0.0, 0.0, 0.0),
                vector=(0.0, 0.0, 1.0),
            ),
        ),
    )
    assert legacy_overlay_rgb.shape == (12, 20, 3)

    single_slot = gobot.render.CameraSensor(
        camera,
        root=root,
        width=16,
        height=12,
        outputs=("linear_depth",),
        device="cpu",
        frame_slots=1,
    )
    held_frame = single_slot.capture()
    held_array = held_frame["linear_depth"].numpy()
    del held_frame
    try:
        single_slot.capture()
        raise AssertionError("retained NumPy view should hold the only frame slot")
    except RuntimeError as error:
        assert "frame pool exhausted" in str(error)
    del held_array
    gc.collect()
    single_slot.capture()

    cuda_sensor = gobot.render.CameraSensor(
        camera,
        root=root,
        width=8,
        height=8,
        outputs=("rgb",),
        device="cuda",
    )
    cuda_available = False
    try:
        cuda_frame = cuda_sensor.capture()
        cuda_available = True
        assert cuda_sensor.render_product.device == "cuda", (
            "explicit CUDA capture must never silently fall back to CPU"
        )
        assert cuda_frame["rgb"].device == "cuda"
        cuda_frame = None
    except RuntimeError as error:
        assert "does not fall back" in str(error) or "CUDA render-product" in str(error)

    sensor = None
    single_slot = None
    cuda_sensor = None
    frame = None
    gc.collect()
    gobot.render._shutdown_headless_render_context()

    if cuda_available:
        # Even on CUDA-enabled hosts, verify that disabling the Luisa module
        # via an explicit missing override still rejects device="cuda" without
        # silently falling back to CPU.
        no_cuda_env = dict(os.environ)
        no_cuda_env["GOBOT_LUISA_RENDERER_LIBRARY"] = "/nonexistent/gobot_missing_luisa_module.so"
        no_cuda_probe = subprocess.run(
            [
                sys.executable,
                "-S",
                "-c",
                (
                    "import gobot\n"
                    "root = gobot.create_node('Node3D', 'World')\n"
                    "root.add_child(gobot.create_box_visual('box', (1.0, 1.0, 1.0)))\n"
                    "cam = gobot.create_node('Camera3D', 'camera')\n"
                    "cam.set('eye', (0.0, -3.0, 0.0))\n"
                    "cam.set('target', (0.0, 0.0, 0.0))\n"
                    "cam.set('up', (0.0, 0.0, 1.0))\n"
                    "cpu = gobot.render.CameraSensor(cam, root=root, width=8, height=8, outputs=('rgb',), device='cpu')\n"
                    "assert cpu.capture()['rgb'].device == 'cpu'\n"
                    "cuda = gobot.render.CameraSensor(cam, root=root, width=8, height=8, outputs=('rgb',), device='cuda')\n"
                    "try:\n"
                    "    cuda.capture()\n"
                    "    raise AssertionError('explicit CUDA capture must not silently fall back')\n"
                    "except RuntimeError as err:\n"
                    "    assert 'does not fall back' in str(err) or 'CUDA render-product' in str(err), str(err)\n"
                ),
            ],
            env=no_cuda_env,
            capture_output=True,
            text=True,
        )
        assert no_cuda_probe.returncode == 0, (
            f"missing-Luisa non-fallback probe failed (rc={no_cuda_probe.returncode}):\n"
            f"stdout={no_cuda_probe.stdout}\nstderr={no_cuda_probe.stderr}"
        )

        # Verify abnormal process exit (uncaught exception while holding a live
        # CUDA RenderFrame, without calling _shutdown_headless_render_context())
        # tears down cleanly via atexit/Py_FinalizeEx instead of aborting with
        # SIGABRT / fmt::format_error during static destruction.
        abnormal_probe = subprocess.run(
            [
                sys.executable,
                "-S",
                "-c",
                (
                    "import gobot\n"
                    "root = gobot.create_node('Node3D', 'World')\n"
                    "root.add_child(gobot.create_box_visual('box', (1.0, 1.0, 1.0)))\n"
                    "cam = gobot.create_node('Camera3D', 'camera')\n"
                    "cam.set('eye', (0.0, -3.0, 0.0))\n"
                    "cam.set('target', (0.0, 0.0, 0.0))\n"
                    "cam.set('up', (0.0, 0.0, 1.0))\n"
                    "cuda = gobot.render.CameraSensor(cam, root=root, width=8, height=8, outputs=('rgb',), device='cuda')\n"
                    "held_frame = cuda.capture()\n"
                    "assert held_frame['rgb'].device == 'cuda'\n"
                    "raise RuntimeError('intentional abnormal exit probe')\n"
                ),
            ],
            env=dict(os.environ),
            capture_output=True,
            text=True,
        )
        assert abnormal_probe.returncode == 1, (
            f"expected clean Python exit code 1, got {abnormal_probe.returncode}:\n"
            f"stderr={abnormal_probe.stderr}"
        )
        assert "intentional abnormal exit probe" in abnormal_probe.stderr
        assert "format_error" not in abnormal_probe.stderr
        assert "terminate called" not in abnormal_probe.stderr

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
