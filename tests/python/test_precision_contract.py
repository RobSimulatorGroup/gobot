"""Regression contracts for removing GOB_REAL_T_IS_DOUBLE and fixing RealType = double (S4.7d.4b)."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys

import gobot
import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[2]


def _find_cmake() -> str:
    env_cmake = os.environ.get("GOBOT_TEST_CMAKE_EXECUTABLE")
    if env_cmake and Path(env_cmake).is_file():
        return env_cmake
    if sys.prefix != getattr(sys, "base_prefix", sys.prefix):
        candidate = Path(sys.prefix) / ("Scripts" if os.name == "nt" else "bin") / "cmake"
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return os.fspath(candidate)
    resolved = shutil.which("cmake")
    assert resolved is not None, "cmake executable is required for precision guard tests"
    return resolved


def _run_cmake(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [_find_cmake(), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def _mujoco_available() -> bool:
    return any(
        info["name"] == "MuJoCo CPU" and info["available"]
        for info in gobot.backend_infos()
    )


def test_precision_switch_removed_from_cmake_and_math_defs() -> None:
    cmake_text = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    assert "option(GOB_REAL_T_IS_DOUBLE" not in cmake_text
    assert "REAL_T_IS_DOUBLE=1" not in cmake_text

    math_defs = (ROOT / "include/gobot/core/math/math_defs.hpp").read_text(encoding="utf-8")
    assert "using RealType = double;" in math_defs
    assert "static_assert(sizeof(RealType) == 8" in math_defs
    assert "REAL_T_IS_DOUBLE" not in math_defs


@pytest.mark.parametrize(
    "value",
    [
        "OFF",
        "off",
        "0",
        "FALSE",
        "false",
        "NO",
        "N",
        "",
        " ON ",
        "f32",
        "f64",
        "2",
        "NOTFOUND",
        "ON;OFF",
    ],
)
def test_cmake_rejects_falsy_and_invalid_legacy_precision_values(
    tmp_path: Path, value: str
) -> None:
    build_dir = tmp_path / "build"
    result = _run_cmake(
        [
            "-S",
            str(ROOT),
            "-B",
            str(build_dir),
            f"-DGOB_REAL_T_IS_DOUBLE={value}",
        ]
    )
    assert result.returncode != 0, (
        f"Expected CMake to reject GOB_REAL_T_IS_DOUBLE={value!r}\n"
        f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )
    assert "GOB_REAL_T_IS_DOUBLE" in result.stderr


@pytest.mark.parametrize(
    "profile_args",
    [
        ["-DGOB_BUILD_PROFILE=control"],
        ["-DGOB_BUILD_DEPENDENCIES_ONLY=ON"],
    ],
)
def test_cmake_rejects_legacy_precision_off_across_all_profiles(
    tmp_path: Path, profile_args: list[str]
) -> None:
    build_dir = tmp_path / "build"
    result = _run_cmake(
        [
            "-S",
            str(ROOT),
            "-B",
            str(build_dir),
            *profile_args,
            "-DGOB_REAL_T_IS_DOUBLE=OFF",
        ]
    )
    assert result.returncode != 0, result.stdout + result.stderr
    assert "GOB_REAL_T_IS_DOUBLE" in result.stderr


def test_cmake_rejects_stale_cache_and_parent_variable_shadowing(tmp_path: Path) -> None:
    # 1. Stale CMakeCache.txt carrying GOB_REAL_T_IS_DOUBLE=OFF must fail closed even
    #    when no -DGOB_REAL_T_IS_DOUBLE flag is passed on the command line.
    stale_build = tmp_path / "stale_cache"
    stale_build.mkdir()
    (stale_build / "CMakeCache.txt").write_text(
        "GOB_REAL_T_IS_DOUBLE:BOOL=OFF\n", encoding="utf-8"
    )
    stale_res = _run_cmake(
        [
            "-S",
            str(ROOT),
            "-B",
            str(stale_build),
            "-DGOB_BUILD_PROFILE=control",
        ]
    )
    assert stale_res.returncode != 0, stale_res.stdout + stale_res.stderr
    assert "GOB_REAL_T_IS_DOUBLE" in stale_res.stderr

    # 2. Parent normal variable `set(GOB_REAL_T_IS_DOUBLE ON)` must NOT shadow a stale
    #    `CACHE{GOB_REAL_T_IS_DOUBLE}=OFF` entry.
    shadow_parent = tmp_path / "parent_on_cache_off"
    shadow_parent.mkdir()
    (shadow_parent / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.16)\n"
        "project(gobot_precision_guard_shadow NONE)\n"
        "set(GOB_REAL_T_IS_DOUBLE ON)\n"
        f'add_subdirectory("{ROOT.as_posix()}" gobot_sub)\n',
        encoding="utf-8",
    )
    shadow_build = tmp_path / "parent_on_cache_off_build"
    shadow_build.mkdir()
    (shadow_build / "CMakeCache.txt").write_text(
        "GOB_REAL_T_IS_DOUBLE:BOOL=OFF\n", encoding="utf-8"
    )
    shadow_res = _run_cmake(
        [
            "-S",
            str(shadow_parent),
            "-B",
            str(shadow_build),
            "-DGOB_BUILD_PROFILE=control",
        ]
    )
    assert shadow_res.returncode != 0, shadow_res.stdout + shadow_res.stderr
    assert "CACHE{GOB_REAL_T_IS_DOUBLE}" in shadow_res.stderr

    # 3. Parent normal variable `set(GOB_REAL_T_IS_DOUBLE OFF)` must NOT be bypassed by
    #    `-DGOB_REAL_T_IS_DOUBLE=ON` in cache.
    reverse_parent = tmp_path / "parent_off_cache_on"
    reverse_parent.mkdir()
    (reverse_parent / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.16)\n"
        "project(gobot_precision_guard_reverse NONE)\n"
        "set(GOB_REAL_T_IS_DOUBLE OFF)\n"
        f'add_subdirectory("{ROOT.as_posix()}" gobot_sub)\n',
        encoding="utf-8",
    )
    reverse_res = _run_cmake(
        [
            "-S",
            str(reverse_parent),
            "-B",
            str(tmp_path / "parent_off_cache_on_build"),
            "-DGOB_BUILD_PROFILE=control",
            "-DGOB_REAL_T_IS_DOUBLE=ON",
        ]
    )
    assert reverse_res.returncode != 0, reverse_res.stdout + reverse_res.stderr
    assert "GOB_REAL_T_IS_DOUBLE" in reverse_res.stderr

    # 4. Parent normal variable set to empty string shadowing cache ON must fail closed.
    empty_parent = tmp_path / "parent_empty_cache_on"
    empty_parent.mkdir()
    (empty_parent / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.16)\n"
        "project(gobot_precision_guard_empty NONE)\n"
        'set(GOB_REAL_T_IS_DOUBLE "")\n'
        f'add_subdirectory("{ROOT.as_posix()}" gobot_sub)\n',
        encoding="utf-8",
    )
    empty_res = _run_cmake(
        [
            "-S",
            str(empty_parent),
            "-B",
            str(tmp_path / "parent_empty_cache_on_build"),
            "-DGOB_BUILD_PROFILE=control",
            "-DGOB_REAL_T_IS_DOUBLE=ON",
        ]
    )
    assert empty_res.returncode != 0, empty_res.stdout + empty_res.stderr
    assert "GOB_REAL_T_IS_DOUBLE" in empty_res.stderr


def test_cmake_accepts_legacy_precision_on_with_deprecation_warning(tmp_path: Path) -> None:
    # Default configure (without GOB_REAL_T_IS_DOUBLE) emits no legacy deprecation warning.
    clean_res = _run_cmake(
        [
            "-S",
            str(ROOT),
            "-B",
            str(tmp_path / "clean_control"),
            "-DGOB_BUILD_PROFILE=control",
        ]
    )
    assert clean_res.returncode == 0, clean_res.stdout + clean_res.stderr
    assert "GOB_REAL_T_IS_DOUBLE" not in clean_res.stderr

    # Explicit legacy truthy values emit a deprecation warning and succeed.
    for value in ("ON", "1"):
        res = _run_cmake(
            [
                "-S",
                str(ROOT),
                "-B",
                str(tmp_path / f"legacy_{value}"),
                "-DGOB_BUILD_PROFILE=control",
                f"-DGOB_REAL_T_IS_DOUBLE={value}",
            ]
        )
        assert res.returncode == 0, res.stdout + res.stderr
        assert "deprecated" in res.stderr.lower(), res.stderr
        assert res.stderr.count("GOB_REAL_T_IS_DOUBLE is deprecated") == 1, res.stderr

    # Parent normal variable truthy value with clean cache also warns once and succeeds.
    parent = tmp_path / "parent_truthy"
    parent.mkdir()
    (parent / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.16)\n"
        "project(gobot_precision_guard_parent_on LANGUAGES C CXX)\n"
        "set(GOB_REAL_T_IS_DOUBLE yes)\n"
        f'add_subdirectory("{ROOT.as_posix()}" gobot_sub)\n',
        encoding="utf-8",
    )
    parent_res = _run_cmake(
        [
            "-S",
            str(parent),
            "-B",
            str(tmp_path / "parent_truthy_build"),
            "-DGOB_BUILD_PROFILE=control",
        ]
    )
    assert parent_res.returncode == 0, parent_res.stdout + parent_res.stderr
    assert "deprecated" in parent_res.stderr.lower(), parent_res.stderr
    assert parent_res.stderr.count("GOB_REAL_T_IS_DOUBLE is deprecated") == 1, parent_res.stderr


@pytest.mark.parametrize(
    ("profile_label", "profile_args"),
    [
        ("desktop", ["-DGOB_BUILD_LIBUIPC=OFF"]),
        ("control", ["-DGOB_BUILD_PROFILE=control"]),
        ("dependencies", ["-DGOB_BUILD_DEPENDENCIES_ONLY=ON"]),
    ],
)
@pytest.mark.parametrize(
    ("tc_label", "tc_line"),
    [
        ("normal_off", "set(GOB_REAL_T_IS_DOUBLE OFF)\n"),
        ("cache_off", 'set(GOB_REAL_T_IS_DOUBLE OFF CACHE BOOL "")\n'),
        ("normal_invalid", "set(GOB_REAL_T_IS_DOUBLE f32)\n"),
        ("cache_invalid", 'set(GOB_REAL_T_IS_DOUBLE f32 CACHE STRING "")\n'),
    ],
)
def test_cmake_toolchain_rejects_off_and_invalid_values_on_first_configure(
    tmp_path: Path,
    profile_label: str,
    profile_args: list[str],
    tc_label: str,
    tc_line: str,
) -> None:
    toolchain = tmp_path / f"{profile_label}_{tc_label}_toolchain.cmake"
    toolchain.write_text(tc_line, encoding="utf-8")
    build_dir = tmp_path / f"build_{profile_label}_{tc_label}"
    res = _run_cmake(
        [
            "-S",
            str(ROOT),
            "-B",
            str(build_dir),
            *profile_args,
            f"-DCMAKE_TOOLCHAIN_FILE={toolchain}",
        ]
    )
    assert res.returncode != 0, (
        f"Expected toolchain ({profile_label}/{tc_label}) to fail on first configure\n"
        f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    )
    assert "GOB_REAL_T_IS_DOUBLE" in res.stderr, res.stderr


def test_cmake_toolchain_valid_on_warns_once_and_off_overrides_cli_on(tmp_path: Path) -> None:
    # 1. Toolchain setting valid ON (normal or cache) succeeds and emits exactly one
    #    deprecation warning, even when combined with CLI -DGOB_REAL_T_IS_DOUBLE=ON.
    for label, tc_line, extra_args in (
        ("tc_normal_on", "set(GOB_REAL_T_IS_DOUBLE ON)\n", []),
        ("tc_cache_on", 'set(GOB_REAL_T_IS_DOUBLE ON CACHE BOOL "")\n', []),
        ("tc_normal_on_plus_cli_on", "set(GOB_REAL_T_IS_DOUBLE ON)\n", ["-DGOB_REAL_T_IS_DOUBLE=ON"]),
    ):
        toolchain = tmp_path / f"{label}.cmake"
        toolchain.write_text(tc_line, encoding="utf-8")
        res = _run_cmake(
            [
                "-S",
                str(ROOT),
                "-B",
                str(tmp_path / f"build_{label}"),
                "-DGOB_BUILD_PROFILE=control",
                f"-DCMAKE_TOOLCHAIN_FILE={toolchain}",
                *extra_args,
            ]
        )
        assert res.returncode == 0, res.stdout + res.stderr
        assert "deprecated" in res.stderr.lower(), res.stderr
        assert res.stderr.count("GOB_REAL_T_IS_DOUBLE is deprecated") == 1, res.stderr

    # 2. Toolchain setting OFF (normal or FORCE cache) must STILL fail closed after
    #    project() even when CLI passed -DGOB_REAL_T_IS_DOUBLE=ON.
    for label, tc_line in (
        ("tc_normal_off_overrides_cli_on", "set(GOB_REAL_T_IS_DOUBLE OFF)\n"),
        ("tc_force_cache_off_overrides_cli_on", 'set(GOB_REAL_T_IS_DOUBLE OFF CACHE BOOL "" FORCE)\n'),
    ):
        toolchain = tmp_path / f"{label}.cmake"
        toolchain.write_text(tc_line, encoding="utf-8")
        res = _run_cmake(
            [
                "-S",
                str(ROOT),
                "-B",
                str(tmp_path / f"build_{label}"),
                "-DGOB_BUILD_PROFILE=control",
                "-DGOB_REAL_T_IS_DOUBLE=ON",
                f"-DCMAKE_TOOLCHAIN_FILE={toolchain}",
            ]
        )
        assert res.returncode != 0, res.stdout + res.stderr
        assert "GOB_REAL_T_IS_DOUBLE" in res.stderr, res.stderr


def test_python_build_precision_and_node_properties_are_float64() -> None:
    assert gobot.get_build_real_precision() == "f64"

    node = gobot.create_node("Node3D", "precision_probe")
    high_prec_pos = (1.0 + 1.0e-12, -2.0 - 3.0e-12, 3.5 + 7.0e-12)
    high_prec_scale = (1.0 + 5.0e-12, 2.0, 3.0)
    node.position = high_prec_pos
    node.scale = high_prec_scale

    pos = node.position
    scale = node.scale
    assert isinstance(pos, np.ndarray)
    assert isinstance(scale, np.ndarray)
    assert pos.dtype == np.float64
    assert scale.dtype == np.float64
    assert np.allclose(pos, high_prec_pos, rtol=0.0, atol=1.0e-15)
    assert np.allclose(scale, high_prec_scale, rtol=0.0, atol=1.0e-15)


def test_authoritative_physics_and_presentation_dtype_contracts(tmp_path: Path) -> None:
    author = gobot.app.context()
    author.set_project_path(str(tmp_path))
    root = gobot.create_node("Node3D", "world")
    root.add_child(gobot.scene.create_cartpole_scene())
    target_node = gobot.create_node("Node3D", "pose_target")
    root.add_child(target_node)

    body = gobot.create_node("DeformableBody3D", "soft")
    mesh = gobot.TetrahedralMesh()
    mesh.vertices = [(0.0, 0.0, 0.0), (0.1, 0.0, 0.0), (0.0, 0.1, 0.0), (0.0, 0.0, 0.1)]
    mesh.tetrahedra = [(0, 1, 2, 3)]
    body.mesh = mesh
    root.add_child(body)
    gobot.save_scene(root, "res://dtype_contract.jscn")
    author.clear_scene()

    ctx = gobot.app.create_context()
    try:
        ctx.set_project_path(str(tmp_path))
        ctx.load_scene("res://dtype_contract.jscn")
        ctx.build_world(gobot.PhysicsBackendType.Null)

        # 1. get_physics_state_view() returns read-only float64 views.
        view = ctx.get_physics_state_view()
        robot_view = view["robots"][0]
        for key in ("joint_position", "joint_velocity", "joint_effort"):
            arr = robot_view[key]
            assert isinstance(arr, np.ndarray), key
            assert arr.dtype == np.float64, (key, arr.dtype)
            assert arr.flags.writeable is False, key
        deformable_view = view["deformables"][0]
        for key in ("local_vertices", "local_velocities", "contact_forces_world", "world_vertices"):
            arr = deformable_view[key]
            assert isinstance(arr, np.ndarray), key
            assert arr.dtype == np.float64, (key, arr.dtype)
            assert arr.flags.writeable is False, key

        # 2. get_runtime_pose_target() returns float64 and preserves f64 precision,
        #    while set_runtime_pose_target() accepts both float64 and float32 (forcecast).
        runtime_target = ctx.root.find("pose_target")
        assert runtime_target is not None
        ctx.register_runtime_pose_target(runtime_target, (-10.0, -10.0, -10.0), (10.0, 10.0, 10.0))
        pose_f64 = np.eye(4, dtype=np.float64)
        pose_f64[0, 3] = 0.1234567890123
        pose_f64[1, 3] = -0.5
        pose_f64[2, 3] = 0.25
        ctx.set_runtime_pose_target(runtime_target, pose_f64)
        got_f64 = ctx.get_runtime_pose_target(runtime_target)
        assert isinstance(got_f64, np.ndarray)
        assert got_f64.dtype == np.float64
        assert abs(float(got_f64[0, 3]) - 0.1234567890123) < 1.0e-15

        pose_f32 = np.eye(4, dtype=np.float32)
        pose_f32[0, 3] = np.float32(0.5)
        ctx.set_runtime_pose_target(runtime_target, pose_f32)
        got_after_f32 = ctx.get_runtime_pose_target(runtime_target)
        assert isinstance(got_after_f32, np.ndarray)
        assert got_after_f32.dtype == np.float64
        assert abs(float(got_after_f32[0, 3]) - 0.5) < 1.0e-7

        # 3. get_batch_robot_state() returns float64 for all continuous physics arrays;
        #    forcecast setters accept both float32 and float64.
        ctx.configure_batch_world(1)
        ctx.set_batch_joint_position_targets("cartpole", ["slider"], np.zeros((1, 1), dtype=np.float32))
        ctx.set_batch_joint_position_targets("cartpole", ["slider"], np.zeros((1, 1), dtype=np.float64))
        batch_state = ctx.get_batch_robot_state("cartpole", "cart", ["slider"], ["cart"], [])
        expected_f64_keys = (
            "base_position",
            "base_quaternion",
            "base_linear_velocity",
            "base_angular_velocity",
            "joint_position",
            "joint_velocity",
            "joint_effort",
            "joint_target_position",
            "joint_target_velocity",
            "joint_target_effort",
            "joint_lower_limit",
            "joint_upper_limit",
            "link_position",
            "link_quaternion",
            "link_linear_velocity",
            "link_angular_velocity",
            "contact_position",
            "contact_normal",
            "contact_force",
            "contact_tangent_force",
            "contact_torque",
            "contact_normal_force",
            "contact_normal_impulse",
            "contact_distance",
        )
        for key in expected_f64_keys:
            arr = batch_state[key]
            assert isinstance(arr, np.ndarray), key
            assert arr.dtype == np.float64, (key, arr.dtype)

        # 4. apply_link_poses() keeps an explicit float32 presentation boundary
        #    (accepting float32 directly and force-casting float64 through float32).
        cart_links = [n for n in ctx.nodes_by_type("Link3D") if n.name == "cart"]
        assert cart_links, "cart Link3D missing from cartpole test scene"
        cart_link = cart_links[0]
        poses_f32 = np.array([[0.25, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
        ctx.apply_link_poses([cart_link], poses_f32)
        assert abs(float(cart_link.position[0]) - 0.25) < 1.0e-7

        poses_f64 = np.array([[1.0 + 1.0e-11, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0]], dtype=np.float64)
        ctx.apply_link_poses([cart_link], poses_f64)
        assert float(cart_link.position[0]) == float(np.float32(1.0 + 1.0e-11))

        # 5. apply_deformable_vertices() accepts both float32 and float64 via forcecast,
        #    and deformable runtime state reports float64 arrays.
        soft_body = ctx.root.find("soft")
        assert soft_body is not None
        rt_state = soft_body.get_runtime_state()
        assert isinstance(rt_state["local_vertices"], list) or isinstance(rt_state["local_vertices"], np.ndarray)
        assert np.asarray(rt_state["local_vertices"]).dtype == np.float64
        verts_f64 = np.array(
            [[[0.5 + 1.0e-12, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 0.1]]],
            dtype=np.float64,
        )
        ctx.apply_deformable_vertices([soft_body], verts_f64, [4], space="local")
        verts_f32 = verts_f64.astype(np.float32)
        ctx.apply_deformable_vertices([soft_body], verts_f32, [4], space="local")
    finally:
        ctx.clear_scene()


def test_locomotion_batch_view_and_rl_tensors_stay_float32(tmp_path: Path) -> None:
    mujoco_ok = _mujoco_available()
    if os.environ.get("GOBOT_TEST_EXPECT_MUJOCO") == "1":
        assert mujoco_ok, "GOBOT_TEST_EXPECT_MUJOCO=1 but MuJoCo CPU backend is unavailable"
    if not mujoco_ok:
        return

    source = tmp_path / "dtype_robot.xml"
    source.write_text(
        """<mujoco model="dtype_bot"><compiler angle="radian"/>
        <worldbody><geom name="ground" type="plane" size="0 0 .05"/>
          <body name="base" pos="0 0 1"><freejoint/>
            <geom name="base_geom" type="sphere" size=".1"/>
            <body name="foot" pos=".1 0 -.2"><joint name="hinge" axis="0 1 0" range="-2 2"/>
              <geom name="foot_geom" type="sphere" size=".05"/>
            </body>
          </body>
        </worldbody><actuator><position joint="hinge" kp="20" kv="1"/></actuator></mujoco>""",
        encoding="utf-8",
    )

    gobot.set_project_path(str(tmp_path))
    gobot.import_mjcf_scene(str(source), "res://dtype_bot.jscn", name="dtype_bot")

    ctx = gobot.app.create_context()
    try:
        ctx.set_project_path(str(tmp_path))
        ctx.load_scene("res://dtype_bot.jscn")
        ctx.build_world(gobot.PhysicsBackendType.MuJoCoCpu)
        ctx.configure_batch_world(2)

        # Multi-env MuJoCo batch robot state stays float64.
        batch_state = ctx.get_batch_robot_state("dtype_bot", "base", ["hinge"], ["base", "foot"], [])
        assert batch_state["env_count"] == 2
        for key in ("base_position", "base_quaternion", "joint_position", "joint_velocity", "link_position"):
            assert batch_state[key].dtype == np.float64, (key, batch_state[key].dtype)

        # Native LocomotionBatchView must keep all floating buffers strictly float32.
        loco_view = ctx.create_locomotion_batch_view(
            "dtype_bot",
            "base",
            ["hinge"],
            ["foot"],
            [],
            [],
            foot_shape_groups=[["foot_geom"]],
        )
        try:
            arrays = loco_view.arrays()
            float_keys = [
                key
                for key, value in arrays.items()
                if isinstance(value, np.ndarray) and np.issubdtype(value.dtype, np.floating)
            ]
            assert float_keys, "LocomotionBatchView must expose floating-point buffers"
            for required_key in (
                "target_position",
                "action",
                "submitted_action",
                "command",
                "base_position",
                "base_quaternion",
                "joint_position",
                "joint_velocity",
            ):
                assert required_key in arrays, required_key
                assert arrays[required_key].dtype == np.float32, (
                    required_key,
                    arrays[required_key].dtype,
                )
            for key in float_keys:
                assert arrays[key].dtype == np.float32, (key, arrays[key].dtype)
        finally:
            loco_view.close()
    finally:
        ctx.clear_scene()

    # PyTorch ArticulationBatch RL interface must keep its batch tensors float32.
    import torch
    from gobot.rl.articulation import ArticulationBatch
    from gobot.sim.providers.base import RobotBatchSpec

    batch = ArticulationBatch(
        project_path=tmp_path,
        scene_path="res://dtype_bot.jscn",
        spec=RobotBatchSpec("dtype_bot", "base", ("hinge",), ("foot",)),
        num_envs=2,
        backend="mujoco-cpu",
        contact_links=("foot",),
    )
    try:
        state = batch.read_state()
        for field_name, tensor in state.__dict__.items():
            assert isinstance(tensor, torch.Tensor), field_name
            assert tensor.dtype == torch.float32, (field_name, tensor.dtype)
    finally:
        batch.close()
