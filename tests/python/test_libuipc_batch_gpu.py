from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import pytest


if os.environ.get("GOBOT_RUN_LIBUIPC_BATCH_GPU_TEST") != "1":
    raise SystemExit(77)

import torch

import gobot
from gobot.ipc import LibuipcBatchConfig, LibuipcBatchSolver, LibuipcConfig
from gobot.sim.providers import (
    CompiledMuJoCoIpcArtifact,
    MuJoCoIpcConfig,
    MuJoCoIpcProvider,
)

from libuipc_test_scenes import build_libuipc_test_scene


MODULE_PATH = os.environ.get("GOBOT_LIBUIPC_TEST_MODULE_PATH", "")
ROOT = Path(__file__).resolve().parents[2]
MUJOCO_LIBUIPC_EXAMPLE = ROOT / "examples" / "mujoco_libuipc"


def _load_mujoco_libuipc_play_script():
    spec = importlib.util.spec_from_file_location(
        "gobot_mujoco_libuipc_play_gpu_test",
        MUJOCO_LIBUIPC_EXAMPLE / "mujoco_libuipc_play.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_real_libuipc_batch_device_buffers() -> None:
    with tempfile.TemporaryDirectory(
        prefix="gobot-libuipc-batch-gpu-"
    ) as temporary_directory:
        project_root = Path(temporary_directory)
        scene_path = build_libuipc_test_scene(
            project_root, "soft_cube_press.jscn"
        )
        context = gobot.app.create_context()
        context.set_project_path(str(project_root))
        context.load_scene("res://" + scene_path.name)
        artifact = context.compile_ipc_scene_artifact()
        solver = LibuipcBatchSolver(
            artifact,
            num_envs=2,
            device="cuda:0",
            config=LibuipcBatchConfig(
                solver=LibuipcConfig(
                    fixed_time_step=0.01,
                    module_path=MODULE_PATH,
                    workspace=str(project_root / "workspace"),
                ),
                environments_per_shard=2,
                export_deformable_contact_forces=False,
            ),
        )
        try:
            assert solver.capabilities.device_native
            assert solver.shard_count == 1
            assert solver.diagnostics["valid"]
            device_native_coupling = os.environ.get(
                "GOBOT_LIBUIPC_DEVICE_NATIVE_COUPLING", "1"
            ).strip().lower() not in ("0", "false", "off")
            assert solver.diagnostics["device_native_coupling"] == (
                device_native_coupling
            )
            assert solver.diagnostics["cuda_stream_interop"]
            if device_native_coupling:
                assert (
                    solver.diagnostics["device_workspace_allocation_count"]
                    >= 1
                )
            else:
                assert (
                    solver.diagnostics["device_workspace_allocation_count"]
                    == 0
                )
            assert solver.diagnostics["affine_target_staging"] == (
                "per_shard_device_to_device"
                if device_native_coupling
                else "per_shard_device_host_device"
            )
            assert not solver.diagnostics[
                "export_deformable_contact_forces"
            ]
            positions = solver.arrays["positions"]
            transforms = solver.arrays["affine_transforms"]
            target_twists = solver.arrays["affine_target_twists"]
            assert positions.is_cuda and transforms.is_cuda
            assert target_twists.is_cuda
            assert positions.dtype == torch.float64
            assert target_twists.shape == (2, len(solver.affine_bodies), 6)
            assert torch.count_nonzero(target_twists) == 0
            assert torch.isfinite(positions).all().item()
            assert torch.isfinite(transforms).all().item()
            torch.testing.assert_close(
                transforms[..., 3, :],
                torch.tensor(
                    [0.0, 0.0, 0.0, 1.0],
                    dtype=transforms.dtype,
                    device=transforms.device,
                ).expand_as(transforms[..., 3, :]),
            )

            target_storage = solver.arrays["affine_targets"]
            initial_positions = positions.clone()
            initial_transforms = transforms.clone()
            press_index = next(
                index
                for index, body in enumerate(solver.affine_bodies)
                if str(body["path"]).endswith("/press_head")
            )
            position_pointer = positions.data_ptr()
            transform_pointer = transforms.data_ptr()
            twist_pointer = target_twists.data_ptr()

            caller_stream = torch.cuda.Stream(device="cuda:0")
            with torch.cuda.stream(caller_stream):
                target_storage.copy_(transforms)
                target_storage[0, press_index, 2, 3] -= 0.01
                target_twists[0, press_index, 2] = -1.0
                target_twists[0, press_index, 5] = 25.0
                solver.capture_checkpoint()
            assert solver.diagnostics["checkpoint_active"]

            solver.step()

            assert positions.data_ptr() == position_pointer
            assert transforms.data_ptr() == transform_pointer
            assert target_twists.data_ptr() == twist_pointer
            assert torch.isfinite(positions).all().item()
            assert torch.isfinite(transforms).all().item()
            assert (
                transforms[1, press_index, 2, 3]
                - transforms[0, press_index, 2, 3]
            ).item() > 0.005
            assert solver.diagnostics["frame"] == 1
            assert solver.diagnostics[
                "deformable_contact_force_frame"
            ] == 0
            contact_force_pointer = solver.arrays[
                "contact_forces"
            ].data_ptr()
            solver.refresh_deformable_contact_forces()
            assert solver.arrays["contact_forces"].data_ptr() == contact_force_pointer
            assert solver.diagnostics[
                "deformable_contact_force_frame"
            ] == 1
            first_step_contact_forces = solver.arrays[
                "contact_forces"
            ].clone()
            first_step_positions = positions.clone()
            first_step_transforms = transforms.clone()
            first_step_wrenches = solver.arrays[
                "affine_contact_wrenches"
            ].clone()

            solver.rewind_checkpoint()
            assert solver.diagnostics["frame"] == 0
            assert solver.diagnostics["checkpoint_active"]
            torch.testing.assert_close(positions, initial_positions)
            torch.testing.assert_close(transforms, initial_transforms)

            solver.step()
            assert solver.diagnostics[
                "deformable_contact_force_frame"
            ] == 0
            solver.refresh_deformable_contact_forces()
            torch.testing.assert_close(positions, first_step_positions)
            torch.testing.assert_close(transforms, first_step_transforms)
            torch.testing.assert_close(
                solver.arrays["affine_contact_wrenches"],
                first_step_wrenches,
            )
            torch.testing.assert_close(
                solver.arrays["contact_forces"],
                first_step_contact_forces,
            )
            solver.commit_checkpoint()
            assert not solver.diagnostics["checkpoint_active"]
            assert solver.diagnostics["frame"] == 1

            solver.reset(torch.ones(2, dtype=torch.bool, device="cuda:0"))
            assert solver.diagnostics["frame"] == 0
            assert positions.data_ptr() == position_pointer
            torch.testing.assert_close(positions, initial_positions)
            torch.testing.assert_close(transforms, initial_transforms)

            solver.step()
            torch.testing.assert_close(positions, first_step_positions)
            torch.testing.assert_close(transforms, first_step_transforms)

            # Runtime flags are independent: requesting only deformable contact
            # forces must not modify the affine-wrench output buffer.
            affine_wrenches = solver.arrays["affine_contact_wrenches"]
            affine_wrenches.fill_(123.0)
            solver._session.set_output_flags(1 << 2)
            solver.step()
            solver.synchronize()
            assert torch.all(affine_wrenches == 123.0).item()

            solver._session.set_output_flags(0)
            solver.step()
            assert solver.diagnostics["frame"] == 3

            # A non-finite external target must invalidate the native world
            # and cross the C ABI as an exception, never abort this process.
            target_storage[0, press_index, 0, 3] = torch.nan
            with pytest.raises(
                RuntimeError, match="libuipc batch world became invalid"
            ):
                solver.step()
            assert not solver.diagnostics["valid"]
        finally:
            solver.close()
            assert not tuple((project_root / "workspace").glob("batch_session_*"))
            del context


@pytest.mark.parametrize("rewind", [False, True])
@pytest.mark.parametrize("device_native", [False, True])
def test_real_libuipc_velocity_staging_preserves_friction(
    tmp_path, monkeypatch, record_property, rewind, device_native,
) -> None:
    monkeypatch.setenv("GOBOT_LIBUIPC_DEVICE_NATIVE_COUPLING", "1" if device_native else "0")
    scene_path = build_libuipc_test_scene(tmp_path, "soft_cube_press.jscn")
    context = gobot.app.create_context()
    context.set_project_path(str(tmp_path))
    context.load_scene("res://" + scene_path.name)
    solver = None
    try:
        solver = LibuipcBatchSolver(
            context.compile_ipc_scene_artifact(), num_envs=1, device="cuda:0",
            config=LibuipcBatchConfig(
                solver=LibuipcConfig(
                    fixed_time_step=.005, gravity=(1., 0., -9.81),
                    friction_coefficient=.8, module_path=MODULE_PATH,
                    workspace=str(tmp_path / "workspace"),
                ),
                environments_per_shard=1, newton_max_iterations=48,
                strict_convergence=True,
            ),
        )
        ground = next(index for index, body in enumerate(solver.affine_bodies)
                      if str(body["path"]).endswith("/ground"))
        solver.set_affine_targets(solver.arrays["affine_transforms"])
        initial = solver.arrays["positions"].clone()
        support_loads = []
        # Every step stages the (zero) affine velocities through the SDK.
        # Horizontal gravity must still be balanced by ground friction.
        for _ in range(120):
            if rewind:
                solver.capture_checkpoint()
                solver.step()
                solver.rewind_checkpoint()
            solver.step()
            if rewind:
                solver.commit_checkpoint()
            support_loads.append(float(solver.arrays["affine_contact_wrenches"][0, ground, 0]))
        solver.synchronize()
        positions = solver.arrays["positions"]
        displacement = float((positions - initial).mean(dim=1)[0, 0])
        reaction = sum(support_loads[-20:]) / 20.
        record_property("horizontal_displacement_meters", displacement)
        record_property("ground_tangential_reaction_newtons", reaction)
        assert torch.isfinite(positions).all().item()
        assert solver.diagnostics["valid"]
        assert solver.diagnostics["device_native_coupling"] == device_native
        assert reaction > .5, {"ground_tangential_reaction": reaction, "displacement": displacement}
        assert abs(displacement) < .02, {"displacement": displacement}
    finally:
        if solver is not None:
            solver.close()
        context.clear_scene()


def test_real_libuipc_strict_failure_rewinds_memory_checkpoint() -> None:
    with tempfile.TemporaryDirectory(
        prefix="gobot-libuipc-strict-recovery-gpu-"
    ) as temporary_directory:
        project_root = Path(temporary_directory)
        scene_path = build_libuipc_test_scene(
            project_root, "soft_cube_press.jscn"
        )
        context = gobot.app.create_context()
        context.set_project_path(str(project_root))
        context.load_scene("res://" + scene_path.name)
        artifact = context.compile_ipc_scene_artifact()
        solver = LibuipcBatchSolver(
            artifact,
            num_envs=1,
            device="cuda:0",
            config=LibuipcBatchConfig(
                solver=LibuipcConfig(
                    fixed_time_step=0.01,
                    module_path=MODULE_PATH,
                    workspace=str(project_root / "workspace"),
                ),
                environments_per_shard=1,
                export_deformable_contact_forces=False,
            ),
        )
        try:
            transforms = solver.arrays["affine_transforms"]
            targets = solver.arrays["affine_targets"]
            initial_positions = solver.arrays["positions"].clone()
            initial_transforms = transforms.clone()
            press_index = next(
                index
                for index, body in enumerate(solver.affine_bodies)
                if str(body["path"]).endswith("/press_head")
            )
            targets.copy_(transforms)
            targets[0, press_index, 2, 3] -= 0.03
            solver.capture_checkpoint()
            solver.set_runtime_solver_options(
                newton_max_iterations=1,
                line_search_max_iterations=1,
                linear_system_tolerance_rate=1.0e-3,
                strict_convergence=True,
            )

            with pytest.raises(
                RuntimeError, match="libuipc batch world became invalid"
            ):
                solver.step()
            failed = solver.diagnostics
            assert not failed["valid"]
            assert failed["strict_convergence"]
            assert failed["solver_failure"] != 0
            assert failed["solver_failure_message"]

            solver.rewind_checkpoint()
            recovered = solver.diagnostics
            assert recovered["valid"]
            assert recovered["recovered"]
            assert recovered["frame"] == 0
            assert recovered["solver_failure"] == 0
            assert recovered["solver_failure_message"] == ""
            assert recovered["failing_shard_index"] is None
            torch.testing.assert_close(
                solver.arrays["positions"], initial_positions
            )
            torch.testing.assert_close(transforms, initial_transforms)

            solver.set_runtime_solver_options(
                newton_max_iterations=32,
                line_search_max_iterations=16,
                linear_system_tolerance_rate=2.5e-4,
                strict_convergence=True,
            )
            solver.step()
            assert solver.diagnostics["valid"]
            assert solver.diagnostics["frame"] == 1
            solver.commit_checkpoint()
        finally:
            solver.close()
            del context


def test_real_libuipc_loose_static_box_collision() -> None:
    with tempfile.TemporaryDirectory(
        prefix="gobot-libuipc-static-gpu-"
    ) as temporary_directory:
        project_root = Path(temporary_directory)
        scene_path = build_libuipc_test_scene(
            project_root, "soft_cube_static_box.jscn"
        )
        context = gobot.app.create_context()
        context.set_project_path(str(project_root))
        context.load_scene("res://" + scene_path.name)
        artifact = context.compile_ipc_scene_artifact()
        solver = LibuipcBatchSolver(
            artifact,
            num_envs=1,
            device="cuda:0",
            config=LibuipcBatchConfig(
                solver=LibuipcConfig(
                    fixed_time_step=0.005,
                    module_path=MODULE_PATH,
                    workspace=str(project_root / "workspace"),
                ),
                environments_per_shard=1,
            ),
        )
        try:
            assert solver.capacities["affine_bodies_per_env"] == 0
            assert solver.capacities["static_colliders_per_env"] == 1
            assert solver.diagnostics["static_collider_count"] == 1
            for _ in range(80):
                solver.step()
            solver.synchronize()
            positions = solver.arrays["positions"]
            assert torch.isfinite(positions).all().item()
            assert positions[..., 2].amin().item() > -0.015
        finally:
            solver.close()
            del context


def test_real_libuipc_affine_output_excludes_static_colliders() -> None:
    with tempfile.TemporaryDirectory(
        prefix="gobot-libuipc-affine-static-gpu-"
    ) as temporary_directory:
        project_root = Path(temporary_directory)
        scene_path = build_libuipc_test_scene(
            project_root, "soft_cube_press_static_box.jscn"
        )
        context = gobot.app.create_context()
        context.set_project_path(str(project_root))
        context.load_scene("res://" + scene_path.name)
        artifact = context.compile_ipc_scene_artifact()
        solver = LibuipcBatchSolver(
            artifact,
            num_envs=1,
            device="cuda:0",
            config=LibuipcBatchConfig(
                solver=LibuipcConfig(
                    fixed_time_step=0.005,
                    module_path=MODULE_PATH,
                    workspace=str(project_root / "workspace"),
                ),
                environments_per_shard=1,
            ),
        )
        try:
            assert solver.capacities["affine_bodies_per_env"] == 2
            assert solver.capacities["static_colliders_per_env"] == 1
            positions = solver.arrays["positions"]
            transforms = solver.arrays["affine_transforms"]
            assert transforms.shape == (1, 2, 4, 4)
            torch.testing.assert_close(
                positions[0, 0],
                torch.tensor(
                    (-0.11, -0.11, 0.02),
                    dtype=positions.dtype,
                    device=positions.device,
                ),
            )
            torch.testing.assert_close(
                positions[0, -1],
                torch.tensor(
                    (0.11, 0.11, 0.18),
                    dtype=positions.dtype,
                    device=positions.device,
                ),
            )
        finally:
            solver.close()
            del context


def test_real_mujoco_libuipc_composite_step() -> None:
    with tempfile.TemporaryDirectory(
        prefix="gobot-mujoco-libuipc-gpu-"
    ) as temporary_directory:
        project_root = Path(temporary_directory)
        scene_path = build_libuipc_test_scene(
            project_root, "soft_cube_press.jscn"
        )
        context = gobot.app.create_context()
        context.set_project_path(str(project_root))
        context.load_scene("res://" + scene_path.name)
        artifact = CompiledMuJoCoIpcArtifact.from_context(context)
        provider = MuJoCoIpcProvider(
            artifact,
            config=MuJoCoIpcConfig(
                num_envs=2,
                device="cuda:0",
                environments_per_shard=2,
                capture_mujoco_graphs=True,
            ),
            libuipc_config=LibuipcBatchConfig(
                solver=LibuipcConfig(
                    fixed_time_step=0.002,
                    module_path=MODULE_PATH,
                    workspace=str(project_root / "workspace"),
                ),
                environments_per_shard=2,
            ),
        )
        try:
            assert provider.capabilities.device_native
            assert not provider.capabilities.graph_capture
            assert not provider.capabilities.masked_reset
            assert provider.rigid_solver.capabilities.graph_capture
            qpos_pointer = provider.arrays["qpos"].data_ptr()
            ipc_position_pointer = provider.arrays["ipc_positions"].data_ptr()

            provider.step()

            assert provider.arrays["qpos"].data_ptr() == qpos_pointer
            assert (
                provider.arrays["ipc_positions"].data_ptr()
                == ipc_position_pointer
            )
            assert torch.isfinite(provider.arrays["qpos"]).all().item()
            assert torch.isfinite(provider.arrays["xfrc_applied"]).all().item()
            assert torch.isfinite(provider.arrays["ipc_positions"]).all().item()
            assert torch.all(provider.arrays["time"] > 0.0).item()
            assert provider.diagnostics["frame"] == 1
            assert provider.diagnostics["libuipc"]["frame"] == 1

            provider.reset(
                torch.ones(2, dtype=torch.bool, device="cuda:0")
            )
            assert provider.diagnostics["frame"] == 0
            assert provider.arrays["qpos"].data_ptr() == qpos_pointer
        finally:
            provider.close()
            assert not tuple((project_root / "workspace").glob("batch_session_*"))
            del context


def test_real_mujoco_libuipc_solver_coupled_proxy_step() -> None:
    with tempfile.TemporaryDirectory(
        prefix="gobot-mujoco-libuipc-newton-gpu-"
    ) as temporary_directory:
        project_root = Path(temporary_directory)
        scene_path = build_libuipc_test_scene(
            project_root, "soft_cube_press.jscn"
        )
        context = gobot.app.create_context()
        context.set_project_path(str(project_root))
        context.load_scene("res://" + scene_path.name)
        artifact = CompiledMuJoCoIpcArtifact.from_context(context)
        def make_provider(
            *,
            capture_coupler_graphs: bool,
            export_deformable_contact_forces: bool = True,
            export_state: bool = True,
        ):
            mode = "captured" if capture_coupler_graphs else "eager"
            output = (
                "immediate" if export_deformable_contact_forces else "lazy"
            )
            return MuJoCoIpcProvider(
                artifact,
                config=MuJoCoIpcConfig(
                    num_envs=1,
                    device="cuda:0",
                    environments_per_shard=1,
                    coupling_iterations=2,
                    capture_mujoco_graphs=True,
                    capture_coupler_graphs=capture_coupler_graphs,
                ),
                libuipc_config=LibuipcBatchConfig(
                    solver=LibuipcConfig(
                        fixed_time_step=0.002,
                        module_path=MODULE_PATH,
                        workspace=str(
                            project_root / f"workspace_{mode}_{output}"
                        ),
                    ),
                    environments_per_shard=1,
                    export_deformable_state=export_state,
                    export_affine_state=export_state,
                    export_deformable_contact_forces=(
                        export_deformable_contact_forces
                    ),
                ),
            )

        provider = make_provider(capture_coupler_graphs=True)
        try:
            comparison_steps = 8
            initial_time = provider.arrays["time"].clone()
            provider.step(nsteps=comparison_steps)
            provider.synchronize()

            diagnostics = provider.diagnostics
            assert diagnostics["frame"] == comparison_steps
            assert diagnostics["libuipc"]["frame"] == comparison_steps
            assert diagnostics["actual_coupling_iterations"] == 2
            assert diagnostics["coupler_phase"] == "Idle"
            assert diagnostics["libuipc"]["checkpoint_active"] is False
            assert diagnostics["coupler_graph_captured"], diagnostics[
                "coupler_graph_capture_reason"
            ]
            assert diagnostics["phase_latency_ms"]
            assert torch.allclose(
                provider.arrays["time"],
                initial_time + comparison_steps * provider.fixed_time_step,
            )
            assert torch.isfinite(
                provider.arrays["ipc_affine_target_twists"]
            ).all().item()
            assert torch.isfinite(provider.arrays["xfrc_applied"]).all().item()
            captured_state = {
                name: provider.arrays[name].clone()
                for name in (
                    "qpos",
                    "qvel",
                    "xfrc_applied",
                    "ipc_positions",
                    "ipc_affine_transforms",
                    "ipc_affine_contact_wrenches",
                )
            }
        finally:
            provider.close()
            assert not tuple(
                (project_root / "workspace_captured_immediate").glob(
                    "batch_session_*"
                )
            )

        eager_provider = make_provider(capture_coupler_graphs=False)
        try:
            eager_provider.step(nsteps=comparison_steps)
            eager_provider.synchronize()
            eager_diagnostics = eager_provider.diagnostics
            assert not eager_diagnostics["coupler_graph_captured"]
            assert "disabled" in eager_diagnostics[
                "coupler_graph_capture_reason"
            ]
            for name, captured in captured_state.items():
                torch.testing.assert_close(
                    eager_provider.arrays[name], captured, rtol=0.0, atol=0.0
                )
        finally:
            eager_provider.close()
            assert not tuple(
                (project_root / "workspace_eager_immediate").glob(
                    "batch_session_*"
                )
            )

        lazy_provider = make_provider(
            capture_coupler_graphs=True,
            export_deformable_contact_forces=False,
            export_state=False,
        )
        try:
            lazy_provider.step(nsteps=comparison_steps)
            lazy_provider.refresh_state()
            lazy_provider.synchronize()
            assert not lazy_provider.diagnostics["libuipc"][
                "export_deformable_contact_forces"
            ]
            assert not lazy_provider.diagnostics["libuipc"]["export_deformable_state"]
            assert not lazy_provider.diagnostics["libuipc"]["export_affine_state"]
            for name, captured in captured_state.items():
                torch.testing.assert_close(
                    lazy_provider.arrays[name], captured, rtol=0.0, atol=0.0
                )
        finally:
            lazy_provider.close()
            assert not tuple(
                (project_root / "workspace_captured_lazy").glob(
                    "batch_session_*"
                )
            )
            del context


def test_mujoco_libuipc_editor_play_session() -> None:
    # ScenePlaySession normally exposes the active project's script directory.
    previous_sys_path = sys.path.copy()
    sys.path.insert(0, str(MUJOCO_LIBUIPC_EXAMPLE))
    previous_module = os.environ.get("GOBOT_LIBUIPC_SOLVER_MODULE")
    if MODULE_PATH:
        os.environ["GOBOT_LIBUIPC_SOLVER_MODULE"] = MODULE_PATH
    context = gobot.app.create_context()
    script = None
    try:
        module = _load_mujoco_libuipc_play_script()
        context.set_project_path(str(MUJOCO_LIBUIPC_EXAMPLE))
        root = context.load_scene("res://soft_press_batch.jscn")
        script = module.Script()
        script._attach(root, root, context)
        script._ready()
        script.runtime.subscribe(
            ("robot.press.link_pose", "deformable.local_vertices"),
            environments=range(module.NUM_ENVS), max_hz=1e9,
        )

        # Exercise the asynchronous Play callbacks; the native loop's clock
        # commits are covered by PythonSimulationRuntime's C++ bridge test.
        def complete():
            deadline = time.monotonic() + 180
            while time.monotonic() < deadline:
                result = script.play_session._poll()
                if result is not None:
                    assert not result.error, result.error
                    assert not result.presentation_error, result.presentation_error
                    assert result.snapshot is not None
                    script.play_session.sync_scene()
                    return result
                time.sleep(.001)
            raise AssertionError("editor provider completion timed out")

        initial = complete()
        initial_pose = np.asarray(initial.snapshot.buffer("robot.press.link_pose")).copy()
        initial_display_z = [nodes["press_head"].position[2] for nodes in script.display_nodes]
        assert complete().operation == "subscribe"
        for tick in range(1, 181):
            deadline = time.monotonic() + 10
            while not script.play_session._step(module.FIXED_DT):
                assert time.monotonic() < deadline, "editor provider did not become ready"
                time.sleep(.001)
            result = complete()
            assert result.step.completed
            assert all(clock.tick == tick for clock in result.clocks)

        pose = np.asarray(result.snapshot.buffer("robot.press.link_pose"))
        vertices = np.asarray(result.snapshot.buffer("deformable.local_vertices"))
        positions = vertices[:, 0, :script.scene_sync.vertex_counts[0]]
        heights = np.ptp(positions[..., 2], axis=1)
        assert np.isfinite(pose).all() and np.isfinite(positions).all()
        assert script.runtime.info.environment_count == module.NUM_ENVS == 4
        assert len(script.display_roots) == 4
        assert len(script.scene_sync.deformables) == 4
        grid_positions = {
            tuple(round(float(value), 6) for value in root.position)
            for root in script.display_roots
        }
        assert len(grid_positions) == 4
        scripts = tuple(root.get_property("script") for root in script.display_roots)
        assert bool(scripts[0]) and all(not value for value in scripts[1:])
        displacement = pose[:, 0, 2] - initial_pose[:, 0, 2]
        assert displacement[-1] < -0.1
        assert np.all(displacement[1:] < displacement[:-1])
        compression = 0.16 - heights
        assert compression[-1].item() > 0.005
        assert (compression.max() - compression.min()).item() > 0.001
        for env, nodes in enumerate(script.display_nodes):
            assert nodes["press_head"].position[2] - initial_display_z[env] == pytest.approx(
                displacement[env], abs=1e-5,
            )
        script.play_session.reset()
        reset = complete()
        assert all(clock.tick == 0 for clock in reset.clocks)
        np.testing.assert_allclose(
            np.asarray(reset.snapshot.buffer("robot.press.link_pose")), initial_pose,
            atol=1e-6,
        )
    finally:
        if script is not None:
            script._exit_tree()
        context.clear_scene()
        sys.path[:] = previous_sys_path
        if previous_module is None:
            os.environ.pop("GOBOT_LIBUIPC_SOLVER_MODULE", None)
        else:
            os.environ["GOBOT_LIBUIPC_SOLVER_MODULE"] = previous_module


@pytest.mark.parametrize(
    ("num_envs", "environments_per_shard"),
    [(2, 1), (4, 2)],
)
def test_real_libuipc_multi_shard_rollback_and_fault_latch(
    num_envs: int, environments_per_shard: int
) -> None:
    with tempfile.TemporaryDirectory(
        prefix="gobot-libuipc-multishard-rollback-"
    ) as temporary_directory:
        project_root = Path(temporary_directory)
        scene_path = build_libuipc_test_scene(
            project_root, "soft_cube_press.jscn"
        )
        context = gobot.app.create_context()
        context.set_project_path(str(project_root))
        context.load_scene("res://" + scene_path.name)
        artifact = CompiledMuJoCoIpcArtifact.from_context(context).ipc
        solver = LibuipcBatchSolver(
            artifact,
            num_envs=num_envs,
            device="cuda:0",
            config=LibuipcBatchConfig(
                solver=LibuipcConfig(
                    fixed_time_step=0.01,
                    module_path=MODULE_PATH,
                    workspace=str(project_root / "workspace"),
                ),
                environments_per_shard=environments_per_shard,
                newton_max_iterations=32,
                line_search_max_iterations=16,
                strict_convergence=True,
                export_deformable_contact_forces=False,
            ),
        )
        try:
            assert solver.shard_count == 2
            transforms = solver.arrays["affine_transforms"]
            targets = solver.arrays["affine_targets"]
            press_index = next(
                index
                for index, body in enumerate(solver.affine_bodies)
                if str(body["path"]).endswith("/press_head")
            )
            targets.copy_(transforms)
            # Advance to frame 1 first so rewind is exercised at a non-zero frame.
            solver.step()
            assert solver.diagnostics["frame"] == 1
            assert solver.diagnostics["valid"]
            assert solver.diagnostics["failing_shard_index"] is None

            solver.capture_checkpoint()
            checkpoint_positions = solver.arrays["positions"].clone()
            checkpoint_velocities = solver.arrays["velocities"].clone()
            checkpoint_transforms = transforms.clone()

            # Keep shard 0 moving gently (converges within 2 Newton iters), while
            # shard 1 receives a steep press jump that fails strict 2-iter Newton.
            targets.copy_(transforms)
            targets[:environments_per_shard, press_index, 2, 3] -= 0.0005
            targets[environments_per_shard:, press_index, 2, 3] -= 0.06
            solver.set_runtime_solver_options(
                newton_max_iterations=2,
                line_search_max_iterations=1,
                linear_system_tolerance_rate=1.0e-3,
                strict_convergence=True,
            )

            with pytest.raises(
                RuntimeError, match="libuipc batch world became invalid"
            ):
                solver.step()
            failed = solver.diagnostics
            assert not failed["valid"]
            assert failed["frame"] == 1
            assert failed["failing_shard_index"] == 1
            assert failed["solver_failure"] != 0
            assert failed["solver_failure_message"]
            assert failed["checkpoint_active"] is True

            # Verify shard 0 really advanced in device outputs before shard 1 failed,
            # and that the fault latch blocks further stepping without mutating shard 0.
            shard0_pos_after_failure = solver.arrays["positions"][
                :environments_per_shard
            ].clone()
            assert not torch.allclose(
                shard0_pos_after_failure,
                checkpoint_positions[:environments_per_shard],
            )
            with pytest.raises(RuntimeError, match="rewind checkpoint or reset"):
                solver.step()
            with pytest.raises(RuntimeError, match="rewind checkpoint or reset"):
                solver.commit_checkpoint()
            torch.testing.assert_close(
                solver.arrays["positions"][:environments_per_shard],
                shard0_pos_after_failure,
                rtol=0.0,
                atol=0.0,
            )
            assert solver.diagnostics["failing_shard_index"] == 1
            assert solver.diagnostics["solver_failure"] != 0

            # Rewind restores BOTH shards bitwise to frame 1 and clears stale failure state.
            solver.rewind_checkpoint()
            recovered = solver.diagnostics
            assert recovered["valid"] is True
            assert recovered["recovered"] is True
            assert recovered["frame"] == 1
            assert recovered["solver_failure"] == 0
            assert recovered["solver_failure_message"] == ""
            assert recovered["failing_shard_index"] is None
            assert recovered["deformable_contact_force_frame"] == 1
            torch.testing.assert_close(
                solver.arrays["positions"],
                checkpoint_positions,
                rtol=0.0,
                atol=0.0,
            )
            torch.testing.assert_close(
                solver.arrays["velocities"],
                checkpoint_velocities,
                rtol=0.0,
                atol=0.0,
            )
            torch.testing.assert_close(
                transforms, checkpoint_transforms, rtol=0.0, atol=0.0
            )

            # Retry with sufficient Newton budget advances both shards cleanly.
            solver.set_runtime_solver_options(
                newton_max_iterations=32,
                line_search_max_iterations=16,
                linear_system_tolerance_rate=2.5e-4,
                strict_convergence=True,
            )
            solver.step()
            assert solver.diagnostics["valid"] is True
            assert solver.diagnostics["frame"] == 2
            assert solver.diagnostics["solver_failure"] == 0
            assert solver.diagnostics["failing_shard_index"] is None
            solver.commit_checkpoint()
            assert solver.diagnostics["checkpoint_active"] is False

            # Without a checkpoint, shard-1 failure latches Reset-only until reset().
            targets.copy_(transforms)
            targets[:environments_per_shard, press_index, 2, 3] -= 0.0005
            targets[environments_per_shard:, press_index, 2, 3] -= 0.06
            solver.set_runtime_solver_options(
                newton_max_iterations=2,
                line_search_max_iterations=1,
                linear_system_tolerance_rate=1.0e-3,
                strict_convergence=True,
            )
            with pytest.raises(
                RuntimeError, match="libuipc batch world became invalid"
            ):
                solver.step()
            assert not solver.diagnostics["valid"]
            assert solver.diagnostics["failing_shard_index"] == 1
            with pytest.raises(RuntimeError, match="reset"):
                solver.step()
            with pytest.raises(RuntimeError, match="reset"):
                solver.capture_checkpoint()

            solver.set_runtime_solver_options(
                newton_max_iterations=32,
                line_search_max_iterations=16,
                linear_system_tolerance_rate=1.0e-3,
                strict_convergence=True,
            )
            solver.reset()
            after_reset = solver.diagnostics
            assert after_reset["valid"] is True
            assert after_reset["recovered"] is True
            assert after_reset["frame"] == 0
            assert after_reset["solver_failure"] == 0
            assert after_reset["failing_shard_index"] is None
            targets.copy_(transforms)
            solver.step()
            assert solver.diagnostics["valid"] is True
            assert solver.diagnostics["frame"] == 1
        finally:
            solver.close()
            del context


def test_real_mujoco_libuipc_multi_shard_rollback_and_failure_snapshot() -> None:
    with tempfile.TemporaryDirectory(
        prefix="gobot-mujoco-libuipc-multishard-gpu-"
    ) as temporary_directory:
        project_root = Path(temporary_directory)
        scene_path = build_libuipc_test_scene(
            project_root, "soft_cube_press.jscn"
        )
        context = gobot.app.create_context()
        context.set_project_path(str(project_root))
        context.load_scene("res://" + scene_path.name)
        artifact = CompiledMuJoCoIpcArtifact.from_context(context)
        provider = MuJoCoIpcProvider(
            artifact,
            config=MuJoCoIpcConfig(
                num_envs=2,
                device="cuda:0",
                environments_per_shard=1,
                coupling_iterations=2,
                capture_mujoco_graphs=False,
                capture_coupler_graphs=False,
            ),
            libuipc_config=LibuipcBatchConfig(
                solver=LibuipcConfig(
                    fixed_time_step=0.002,
                    module_path=MODULE_PATH,
                    workspace=str(project_root / "workspace"),
                ),
                environments_per_shard=1,
                newton_max_iterations=32,
                line_search_max_iterations=16,
                strict_convergence=True,
            ),
        )
        try:
            assert provider.diagnostics["shard_count"] == 2
            provider.step(nsteps=2)
            provider.synchronize()
            pre_qpos = provider.arrays["qpos"].clone()
            pre_qvel = provider.arrays["qvel"].clone()
            pre_positions = provider.arrays["ipc_positions"].clone()
            pre_transforms = provider.arrays["ipc_affine_transforms"].clone()

            # Force shard 1 (env 1) to experience a steep jump that fails strict
            # 1-iter Newton while shard 0 (env 0) remains quiescent.
            provider.ipc_solver.set_runtime_solver_options(
                newton_max_iterations=1,
                line_search_max_iterations=1,
                linear_system_tolerance_rate=1.0e-3,
                strict_convergence=True,
            )
            press_proxy_index = next(
                mapping.ipc_body_index
                for mapping in artifact.coupled_bodies
                if mapping.ipc_path.endswith("/press_head")
            )
            override_targets = provider.arrays["ipc_affine_transforms"][
                :, press_proxy_index
            ].clone()
            override_targets[1, 2, 3] -= 0.03
            provider.coupler.set_proxy_transform_override(
                press_proxy_index, override_targets
            )

            results = provider.advance_microstep(provider.fixed_time_step)
            assert all(not item.completed and item.state_valid for item in results)
            assert all(item.failure_stage == "StepIpc" for item in results)

            diagnostics = provider.diagnostics
            assert diagnostics["faulted"] is True
            assert diagnostics["libuipc"]["valid"] is True
            assert diagnostics["libuipc"]["recovered"] is True
            assert diagnostics["libuipc"]["solver_failure"] == 0
            assert diagnostics["libuipc"]["failing_shard_index"] is None
            assert diagnostics["libuipc"]["checkpoint_active"] is False
            assert diagnostics["last_failure_libuipc"]["valid"] is False
            assert diagnostics["last_failure_libuipc"]["solver_failure"] != 0
            assert diagnostics["last_failure_libuipc"]["failing_shard_index"] == 1
            assert diagnostics["last_rollback_error"] == ""

            torch.testing.assert_close(
                provider.arrays["qpos"], pre_qpos, rtol=0.0, atol=0.0
            )
            torch.testing.assert_close(
                provider.arrays["qvel"], pre_qvel, rtol=0.0, atol=0.0
            )
            torch.testing.assert_close(
                provider.arrays["ipc_positions"],
                pre_positions,
                rtol=0.0,
                atol=0.0,
            )
            torch.testing.assert_close(
                provider.arrays["ipc_affine_transforms"],
                pre_transforms,
                rtol=0.0,
                atol=0.0,
            )

            # Full reset clears faulted state and restores normal stepping.
            provider.ipc_solver.set_runtime_solver_options(
                newton_max_iterations=32,
                line_search_max_iterations=16,
                linear_system_tolerance_rate=1.0e-3,
                strict_convergence=True,
            )
            provider.reset(torch.ones(2, dtype=torch.bool, device="cuda:0"))
            provider.coupler.clear_proxy_transform_override(press_proxy_index)
            assert provider.diagnostics["faulted"] is False
            assert provider.diagnostics["last_failure_libuipc"] == {}
            provider.step(nsteps=2)
            assert provider.diagnostics["frame"] == 2
            assert provider.diagnostics["libuipc"]["valid"] is True
        finally:
            provider.close()
            del context


def test_real_libuipc_explicit_contact_resistance_is_not_clamped_by_fixture() -> None:
    def run_press(
        *,
        include_heavy_fixture: bool,
        contact_resistance: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with tempfile.TemporaryDirectory(
            prefix="gobot-libuipc-stiffness-gpu-"
        ) as temporary_directory:
            project_root = Path(temporary_directory)
            scene_path = build_libuipc_test_scene(
                project_root, "soft_cube_press.jscn"
            )
            context = gobot.app.create_context()
            context.set_project_path(str(project_root))
            context.load_scene("res://" + scene_path.name)
            if include_heavy_fixture:
                # Replicate workstation mass/bounding-box inflation (300 kg,
                # 6 m x 4 m distant static fixture) that drives Stiff-GIPC's
                # heuristic corridor above 1e12 Pa.
                root = context.root
                colliders = root.find("kinematic_colliders")
                fixture = gobot.create_node("Link3D", "heavy_floor_fixture")
                fixture.position = (0.0, 0.0, -3.0)
                fixture.has_inertial = True
                fixture.mass = 300.0
                fixture.inertia_diagonal = (400.25, 900.25, 1300.0)
                fixture.add_child(
                    gobot.create_box_collision(
                        "heavy_floor_collision", (6.0, 4.0, 0.1)
                    )
                )
                colliders.add_child(fixture)
                coupling = gobot.create_node(
                    "PhysicsCoupling", "heavy_floor_coupling"
                )
                coupling.rigid_link_path = (
                    "../kinematic_colliders/heavy_floor_fixture"
                )
                coupling.mode = gobot.PhysicsCouplingMode.OneWay
                root.add_child(coupling)
            artifact = context.compile_ipc_scene_artifact()
            solver = LibuipcBatchSolver(
                artifact,
                num_envs=1,
                device="cuda:0",
                config=LibuipcBatchConfig(
                    solver=LibuipcConfig(
                        fixed_time_step=0.002,
                        contact_activation_distance=0.005,
                        contact_resistance=contact_resistance,
                        friction_coefficient=0.0,
                        module_path=MODULE_PATH,
                        workspace=str(project_root / "workspace"),
                    ),
                    environments_per_shard=1,
                    newton_max_iterations=48,
                    line_search_max_iterations=16,
                    strict_convergence=True,
                ),
            )
            try:
                press_index = next(
                    index
                    for index, body in enumerate(solver.affine_bodies)
                    if str(body["path"]).endswith("/press_head")
                )
                targets = solver.arrays["affine_targets"]
                targets.copy_(solver.arrays["affine_transforms"])
                # Lower press_head 0.20 m (bottom from z=0.31 to z=0.11) to
                # solidly compress compression_block (settled top ~0.16 m).
                for _ in range(40):
                    targets[0, press_index, 2, 3] -= 0.005
                    solver.step()
                solver.synchronize()
                return (
                    solver.arrays["positions"].clone(),
                    solver.arrays["affine_contact_wrenches"][
                        :, press_index
                    ].clone(),
                )
            finally:
                solver.close()
                del context

    pos_1e9_clean, wrench_1e9_clean = run_press(
        include_heavy_fixture=False, contact_resistance=1.0e9
    )
    pos_1e9_heavy, wrench_1e9_heavy = run_press(
        include_heavy_fixture=True, contact_resistance=1.0e9
    )
    pos_1e6_heavy, wrench_1e6_heavy = run_press(
        include_heavy_fixture=True, contact_resistance=1.0e6
    )

    assert float(wrench_1e9_clean[0, 2].abs().item()) > 1.0
    # Adding the distant 300 kg / 6 m x 4 m static fixture must NOT clamp
    # explicit contact_resistance=1e9 Pa upward.
    torch.testing.assert_close(
        pos_1e9_heavy, pos_1e9_clean, rtol=1.0e-4, atol=1.0e-5
    )
    torch.testing.assert_close(
        wrench_1e9_heavy, wrench_1e9_clean, rtol=1.0e-3, atol=1.0e-2
    )
    # With the heavy fixture present, 1e9 Pa and 1e6 Pa must produce distinct
    # effective contact responses rather than both collapsing to the corridor.
    force_diff = float(
        (wrench_1e9_heavy - wrench_1e6_heavy).abs().max().item()
    )
    pos_diff = float((pos_1e9_heavy - pos_1e6_heavy).abs().max().item())
    assert force_diff > 0.1 or pos_diff > 1.0e-4, (
        f"expected distinct 1e9 vs 1e6 response under heavy fixture, got "
        f"force_diff={force_diff}, pos_diff={pos_diff}"
    )


def test_real_mujoco_libuipc_coupling_iteration_sees_refreshed_kinematics() -> None:
    with tempfile.TemporaryDirectory(
        prefix="gobot-mujoco-libuipc-kinematics-gpu-"
    ) as temporary_directory:
        project_root = Path(temporary_directory)
        context = gobot.app.create_context()
        context.set_project_path(str(MUJOCO_LIBUIPC_EXAMPLE))
        context.load_scene("res://soft_press_batch.jscn")
        artifact = CompiledMuJoCoIpcArtifact.from_context(context)
        provider = MuJoCoIpcProvider(
            artifact,
            config=MuJoCoIpcConfig(
                num_envs=1,
                device="cuda:0",
                environments_per_shard=1,
                coupling_iterations=2,
                relaxation_mode="fixed",
                relaxation_factor=0.5,
                capture_mujoco_graphs=True,
                capture_coupler_graphs=True,
            ),
            libuipc_config=LibuipcBatchConfig(
                solver=LibuipcConfig(
                    fixed_time_step=0.002,
                    friction_coefficient=0.8,
                    module_path=MODULE_PATH,
                    workspace=str(project_root / "workspace"),
                ),
                environments_per_shard=1,
                newton_max_iterations=48,
                line_search_max_iterations=16,
                strict_convergence=True,
            ),
        )
        try:
            press_proxy_index = next(
                mapping.ipc_body_index
                for mapping in artifact.coupled_bodies
                if mapping.ipc_path.endswith("/press_head")
            )
            view = provider.create_robot_view(
                robot_name="press",
                base_link="press_head",
                joint_names=("press_slide",),
                link_names=("press_head",),
            )
            command = torch.zeros(
                (1, 1),
                dtype=provider.arrays["ctrl"].dtype,
                device=provider.arrays["ctrl"].device,
            )

            recorded_step_targets: list[tuple[float, float]] = []
            current_step_targets: list[float] = []
            original_ipc_step = provider.ipc_solver.step

            def wrapped_ipc_step(*, nsteps: int = 1):
                provider.synchronize()
                current_step_targets.append(
                    float(
                        provider.ipc_solver.arrays["affine_targets"][
                            0, press_proxy_index, 2, 3
                        ].item()
                    )
                )
                return original_ipc_step(nsteps=nsteps)

            provider.ipc_solver.step = wrapped_ipc_step

            contact_steps_with_shift = 0
            max_contact_fz = 0.0
            max_iter_delta_z = 0.0
            for tick in range(120):
                progress = min(1.0, (tick + 1) / 80.0)
                command.fill_(-0.17 * progress)
                view.set_position_targets(command)
                current_step_targets.clear()
                provider.step()
                assert len(current_step_targets) == 2
                recorded_step_targets.append(
                    (current_step_targets[0], current_step_targets[1])
                )
                fz = float(
                    provider.arrays["ipc_affine_contact_wrenches"][
                        0, press_proxy_index, 2
                    ].item()
                )
                max_contact_fz = max(max_contact_fz, abs(fz))
                delta_z = abs(current_step_targets[1] - current_step_targets[0])
                max_iter_delta_z = max(max_iter_delta_z, delta_z)
                if abs(fz) > 1.0 and delta_z > 1.0e-7:
                    contact_steps_with_shift += 1

            diagnostics = provider.diagnostics
            assert diagnostics["phase_latency_ms"].get("rigid_kinematics", 0.0) > 0.0
            assert max_contact_fz > 1.0, (
                f"expected real press contact, got max |Fz|={max_contact_fz}"
            )
            assert contact_steps_with_shift > 0, (
                "expected it=1 target pose to shift under real contact wrench "
                f"(max_iter_delta_z={max_iter_delta_z}, max_contact_fz={max_contact_fz})"
            )
            assert diagnostics["interface_residual"] > 0.0
        finally:
            provider.close()
            del context


@pytest.mark.parametrize("export_deformable_contact_forces", [True, False])
def test_real_libuipc_nonzero_contact_checkpoint_rewind_and_refresh(
    export_deformable_contact_forces: bool,
) -> None:
    with tempfile.TemporaryDirectory(
        prefix="gobot-libuipc-contact-checkpoint-"
    ) as temporary_directory:
        project_root = Path(temporary_directory)
        scene_path = build_libuipc_test_scene(
            project_root, "soft_cube_press.jscn"
        )
        context = gobot.app.create_context()
        context.set_project_path(str(project_root))
        context.load_scene("res://" + scene_path.name)
        artifact = CompiledMuJoCoIpcArtifact.from_context(context).ipc
        solver = LibuipcBatchSolver(
            artifact,
            num_envs=2,
            device="cuda:0",
            config=LibuipcBatchConfig(
                solver=LibuipcConfig(
                    fixed_time_step=0.01,
                    module_path=MODULE_PATH,
                    workspace=str(project_root / "workspace"),
                ),
                environments_per_shard=1,
                export_deformable_contact_forces=export_deformable_contact_forces,
                newton_max_iterations=48,
                line_search_max_iterations=16,
                strict_convergence=True,
            ),
        )
        try:
            arrays = solver.arrays
            targets = arrays["affine_targets"]
            transforms = arrays["affine_transforms"]
            positions = arrays["positions"]
            velocities = arrays["velocities"]
            contact_forces = arrays["contact_forces"]
            affine_wrenches = arrays["affine_contact_wrenches"]
            press_index = next(
                index
                for index, body in enumerate(solver.affine_bodies)
                if str(body["path"]).endswith("/press_head")
            )
            contact_ptr = contact_forces.data_ptr()
            wrench_ptr = affine_wrenches.data_ptr()

            # Drive shard 0 into substantial non-zero contact by frame 5 while
            # shard 1 stays lightly loaded.
            targets.copy_(transforms)
            solver.step()
            for _ in range(4):
                targets[0, press_index, 2, 3] -= 0.005
                solver.step()
            assert solver.diagnostics["frame"] == 5
            assert affine_wrenches[0].abs().max().item() > 10.0

            if export_deformable_contact_forces:
                assert (
                    solver._session.shard_diagnostics(0)[
                        "deformable_contact_force_frame"
                    ]
                    == 5
                )
                assert contact_forces[0].abs().max().item() > 1.0
            else:
                assert (
                    solver._session.shard_diagnostics(0)[
                        "deformable_contact_force_frame"
                    ]
                    == 0
                )

            # 1. Normal rewind at non-zero contact frame 5.
            solver.capture_checkpoint()
            cp_positions = positions.clone()
            cp_velocities = velocities.clone()
            cp_transforms = transforms.clone()
            cp_wrenches = affine_wrenches.clone()
            cp_forces = (
                contact_forces.clone() if export_deformable_contact_forces else None
            )

            targets[0, press_index, 2, 3] -= 0.005
            solver.step()
            assert solver.diagnostics["frame"] == 6
            assert not torch.allclose(positions[0], cp_positions[0])

            solver.rewind_checkpoint()
            assert contact_forces.data_ptr() == contact_ptr
            assert affine_wrenches.data_ptr() == wrench_ptr
            s0_normal = solver._session.shard_diagnostics(0)
            assert s0_normal["frame"] == 5
            assert s0_normal["deformable_contact_force_frame"] == 5
            assert s0_normal["outputs_exported"] is True
            assert s0_normal["valid"] is True
            torch.testing.assert_close(positions, cp_positions, rtol=0.0, atol=0.0)
            torch.testing.assert_close(
                velocities, cp_velocities, rtol=0.0, atol=0.0
            )
            torch.testing.assert_close(
                transforms, cp_transforms, rtol=0.0, atol=0.0
            )
            torch.testing.assert_close(
                affine_wrenches, cp_wrenches, rtol=0.0, atol=0.0
            )
            if cp_forces is not None:
                torch.testing.assert_close(
                    contact_forces, cp_forces, rtol=0.0, atol=0.0
                )
            else:
                # Lazy mode must still recover exact non-zero frame-5 contact
                # forces on rewind rather than leaving zeros.
                assert contact_forces[0].abs().max().item() > 1.0
                cp_forces = contact_forces.clone()

            # Refreshing after rewind must NOT overwrite restored forces with 0.
            solver.refresh_deformable_contact_forces()
            torch.testing.assert_close(
                contact_forces, cp_forces, rtol=0.0, atol=0.0
            )
            torch.testing.assert_close(
                affine_wrenches, cp_wrenches, rtol=0.0, atol=0.0
            )

            # 2. Local failure on shard 1 -> rewind -> commit -> selective
            #    reset_shards([1]) -> refresh_deformable_contact_forces().
            targets.copy_(cp_transforms)
            targets[1, press_index, 2, 3] -= 0.06
            solver.set_runtime_solver_options(
                newton_max_iterations=2,
                line_search_max_iterations=1,
                linear_system_tolerance_rate=1.0e-3,
                strict_convergence=True,
            )
            with pytest.raises(
                RuntimeError, match="libuipc batch world became invalid"
            ):
                solver.step()
            assert solver._session.diagnostics["failure_scope"] == "shard_local"
            assert solver._session.diagnostics["failing_shard_index"] == 1
            assert solver._session.shard_diagnostics(0)["outputs_exported"] is True
            assert solver._session.shard_diagnostics(1)["outputs_exported"] is False

            solver.rewind_checkpoint()
            s0_rewound = solver._session.shard_diagnostics(0)
            assert s0_rewound["frame"] == 5
            assert s0_rewound["deformable_contact_force_frame"] == 5
            assert s0_rewound["outputs_exported"] is True
            torch.testing.assert_close(
                positions[0], cp_positions[0], rtol=0.0, atol=0.0
            )
            torch.testing.assert_close(
                contact_forces[0], cp_forces[0], rtol=0.0, atol=0.0
            )
            torch.testing.assert_close(
                affine_wrenches[0], cp_wrenches[0], rtol=0.0, atol=0.0
            )

            solver.commit_checkpoint()
            assert solver.diagnostics["checkpoint_active"] is False

            solver._session.reset_shards([1])
            s0_after_reset = solver._session.shard_diagnostics(0)
            s1_after_reset = solver._session.shard_diagnostics(1)
            assert s0_after_reset["frame"] == 5
            assert s0_after_reset["deformable_contact_force_frame"] == 5
            assert s1_after_reset["frame"] == 0
            assert s1_after_reset["deformable_contact_force_frame"] == 0
            torch.testing.assert_close(
                positions[0], cp_positions[0], rtol=0.0, atol=0.0
            )
            torch.testing.assert_close(
                contact_forces[0], cp_forces[0], rtol=0.0, atol=0.0
            )
            torch.testing.assert_close(
                affine_wrenches[0], cp_wrenches[0], rtol=0.0, atol=0.0
            )
            assert contact_forces[1].abs().max().item() == 0.0
            assert affine_wrenches[1].abs().max().item() == 0.0

            # Subsequent lazy refresh after commit + selective reset must still
            # preserve shard 0's restored frame-5 contact forces.
            solver.refresh_deformable_contact_forces()
            assert contact_forces.data_ptr() == contact_ptr
            assert affine_wrenches.data_ptr() == wrench_ptr
            assert (
                solver._session.shard_diagnostics(0)[
                    "deformable_contact_force_frame"
                ]
                == 5
            )
            assert (
                solver._session.shard_diagnostics(1)[
                    "deformable_contact_force_frame"
                ]
                == 0
            )
            torch.testing.assert_close(
                contact_forces[0], cp_forces[0], rtol=0.0, atol=0.0
            )
            torch.testing.assert_close(
                affine_wrenches[0], cp_wrenches[0], rtol=0.0, atol=0.0
            )
            assert contact_forces[1].abs().max().item() == 0.0

            # 3. Re-capture at the same post-rewind frame 5, advance to frame 6,
            #    rewind back to frame 5, commit, and verify stepping to frame 6
            #    invalidates the cached frame-5 reactions and exports live
            #    frame-6 reactions.
            solver.set_runtime_solver_options(
                newton_max_iterations=48,
                line_search_max_iterations=16,
                linear_system_tolerance_rate=1.0e-3,
                strict_convergence=True,
            )
            solver.capture_checkpoint()
            targets.copy_(transforms)
            targets[0, press_index, 2, 3] -= 0.005
            solver.step()
            assert solver._session.shard_diagnostics(0)["frame"] == 6
            assert solver._session.shard_diagnostics(1)["frame"] == 1
            solver.rewind_checkpoint()
            torch.testing.assert_close(
                contact_forces[0], cp_forces[0], rtol=0.0, atol=0.0
            )
            torch.testing.assert_close(
                affine_wrenches[0], cp_wrenches[0], rtol=0.0, atol=0.0
            )
            solver.commit_checkpoint()

            targets.copy_(transforms)
            targets[0, press_index, 2, 3] -= 0.005
            solver.step()
            assert solver._session.shard_diagnostics(0)["frame"] == 6
            solver.refresh_deformable_contact_forces()
            assert (
                solver._session.shard_diagnostics(0)[
                    "deformable_contact_force_frame"
                ]
                == 6
            )
            assert contact_forces[0].abs().max().item() > 1.0
            assert not torch.allclose(contact_forces[0], cp_forces[0])
        finally:
            solver.close()
            del context


def main() -> int:
    availability = LibuipcBatchSolver.availability(
        LibuipcBatchConfig(
            solver=LibuipcConfig(module_path=MODULE_PATH),
            environments_per_shard=2,
        )
    )
    assert availability.available, availability.reason
    test_real_libuipc_batch_device_buffers()
    test_real_libuipc_loose_static_box_collision()
    test_real_libuipc_affine_output_excludes_static_colliders()
    test_real_mujoco_libuipc_composite_step()
    test_real_mujoco_libuipc_solver_coupled_proxy_step()
    test_real_libuipc_multi_shard_rollback_and_fault_latch(2, 1)
    test_real_libuipc_multi_shard_rollback_and_fault_latch(4, 2)
    test_real_mujoco_libuipc_multi_shard_rollback_and_failure_snapshot()
    test_real_libuipc_explicit_contact_resistance_is_not_clamped_by_fixture()
    test_real_mujoco_libuipc_coupling_iteration_sees_refreshed_kinematics()
    test_real_libuipc_nonzero_contact_checkpoint_rewind_and_refresh(True)
    test_real_libuipc_nonzero_contact_checkpoint_rewind_and_refresh(False)
    test_mujoco_libuipc_editor_play_session()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
