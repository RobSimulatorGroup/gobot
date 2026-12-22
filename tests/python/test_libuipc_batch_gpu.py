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


def test_real_libuipc_batch_three_tier_partial_reset_and_zero_ffi() -> None:
    """C-4c Gate 1: Real CUDA GPU partial reset across masked, shard_aligned, full_batch_only."""

    with tempfile.TemporaryDirectory(
        prefix="gobot-libuipc-three-tier-reset-"
    ) as temporary_directory:
        project_root = Path(temporary_directory)
        scene_path = build_libuipc_test_scene(
            project_root, "soft_cube_press.jscn"
        )
        context = gobot.app.create_context()
        context.set_project_path(str(project_root))
        context.load_scene("res://" + scene_path.name)
        artifact = CompiledMuJoCoIpcArtifact.from_context(context).ipc
        try:
            # --- Tier 1: masked (4x1) ---
            s1 = LibuipcBatchSolver(
                artifact,
                num_envs=4,
                device="cuda:0",
                config=LibuipcBatchConfig(
                    solver=LibuipcConfig(
                        fixed_time_step=0.01,
                        module_path=MODULE_PATH,
                        workspace=str(project_root / "ws_4x1"),
                    ),
                    environments_per_shard=1,
                    newton_max_iterations=48,
                    line_search_max_iterations=16,
                    strict_convergence=True,
                ),
            )
            try:
                assert s1.capabilities.masked_reset is True
                assert s1.capabilities.reset_scope == "masked"
                press_index = next(
                    idx
                    for idx, body in enumerate(s1.affine_bodies)
                    if str(body["path"]).endswith("/press_head")
                )
                ptrs = {name: arr.data_ptr() for name, arr in s1.arrays.items()}
                frame0 = {
                    name: s1.arrays[name].clone()
                    for name in ("positions", "velocities", "affine_transforms")
                }

                # Confirm healthy step() performs 0 per-shard diagnostic FFI calls.
                shard_diag_calls = {"n": 0}
                orig_solver_sd = s1.shard_diagnostics

                def _counted_sd():
                    shard_diag_calls["n"] += 1
                    return orig_solver_sd()

                s1.shard_diagnostics = _counted_sd  # type: ignore[method-assign]

                targets = s1.arrays["affine_targets"]
                targets.copy_(s1.arrays["affine_transforms"])
                for step_i in range(6):
                    for env_i in range(4):
                        targets[env_i, press_index, 2, 3] -= 0.004 + 0.001 * env_i
                    s1.step()
                assert shard_diag_calls["n"] == 0
                assert s1.frame == 6
                assert s1.arrays["affine_contact_wrenches"].abs().max().item() > 1.0

                s1.arrays["affine_target_twists"].fill_(1.5)
                s1.arrays["external_forces"].fill_(0.25)
                pre = {name: arr.clone() for name, arr in s1.arrays.items()}

                # Empty mask is a pure no-op.
                assert s1.validate_reset_mask([False, False, False, False]) == ()
                s1.reset([False, False, False, False])
                assert s1.frame == 6
                for name in ("positions", "velocities", "affine_contact_wrenches"):
                    torch.testing.assert_close(
                        s1.arrays[name], pre[name], rtol=0.0, atol=0.0
                    )

                # Reset shard 1 only.
                assert s1.validate_reset_mask([False, True, False, False]) == (1,)
                s1.reset([False, True, False, False])
                assert {name: arr.data_ptr() for name, arr in s1.arrays.items()} == ptrs
                for env_i in (0, 2, 3):
                    for name in (
                        "positions",
                        "velocities",
                        "affine_transforms",
                        "contact_forces",
                        "affine_contact_wrenches",
                        "affine_target_twists",
                        "external_forces",
                    ):
                        torch.testing.assert_close(
                            s1.arrays[name][env_i],
                            pre[name][env_i],
                            rtol=0.0,
                            atol=0.0,
                        )
                for name in ("positions", "velocities", "affine_transforms"):
                    torch.testing.assert_close(
                        s1.arrays[name][1], frame0[name][1], rtol=0.0, atol=0.0
                    )
                for name in (
                    "contact_forces",
                    "affine_contact_wrenches",
                    "affine_target_twists",
                    "external_forces",
                ):
                    assert torch.all(s1.arrays[name][1] == 0.0).item()
                assert s1.diagnostics["shard_frames"] == (6, 0, 6, 6)

                # Advance [6, 0, 6, 6] -> [8, 2, 8, 8], then reset {0, 2, 3}:
                # aggregate frame must drop 8 -> 2 while shard 1 stays bitwise intact.
                targets.copy_(s1.arrays["affine_transforms"])
                s1.step(nsteps=2)
                assert s1.diagnostics["shard_frames"] == (8, 2, 8, 8)
                shard1_before = {
                    name: s1.arrays[name][1].clone()
                    for name in ("positions", "velocities", "affine_transforms", "affine_contact_wrenches")
                }
                s1.reset([True, False, True, True])
                assert s1.frame == 2
                assert s1.diagnostics["shard_frames"] == (0, 2, 0, 0)
                for name, expected in shard1_before.items():
                    torch.testing.assert_close(
                        s1.arrays[name][1], expected, rtol=0.0, atol=0.0
                    )
                targets.copy_(s1.arrays["affine_transforms"])
                s1.step()
                assert s1.diagnostics["shard_frames"] == (1, 3, 1, 1)
                assert {name: arr.data_ptr() for name, arr in s1.arrays.items()} == ptrs
            finally:
                s1.close()

            # --- Tier 2: shard_aligned (4x2) ---
            s2 = LibuipcBatchSolver(
                artifact,
                num_envs=4,
                device="cuda:0",
                config=LibuipcBatchConfig(
                    solver=LibuipcConfig(
                        fixed_time_step=0.01,
                        module_path=MODULE_PATH,
                        workspace=str(project_root / "ws_4x2"),
                    ),
                    environments_per_shard=2,
                    newton_max_iterations=48,
                    line_search_max_iterations=16,
                    strict_convergence=True,
                ),
            )
            try:
                assert s2.capabilities.masked_reset is False
                assert s2.capabilities.reset_scope == "shard_aligned"
                ptrs2 = {name: arr.data_ptr() for name, arr in s2.arrays.items()}
                frame0_2 = {
                    name: s2.arrays[name].clone()
                    for name in ("positions", "velocities", "affine_transforms")
                }
                s2.arrays["affine_targets"].copy_(s2.arrays["affine_transforms"])
                s2.step(nsteps=3)
                snap2 = {name: arr.clone() for name, arr in s2.arrays.items()}

                # Non-shard-aligned mask must reject with zero side effects.
                with pytest.raises(NotImplementedError, match="within a shard"):
                    s2.validate_reset_mask([True, False, False, False])
                with pytest.raises(NotImplementedError, match="within a shard"):
                    s2.reset([True, False, False, False])
                assert s2.diagnostics["shard_frames"] == (3, 3)
                for name in ("positions", "velocities", "affine_transforms"):
                    torch.testing.assert_close(
                        s2.arrays[name], snap2[name], rtol=0.0, atol=0.0
                    )

                # Shard-aligned reset of shard 1 ([2, 3]) keeps shard 0 ([0, 1]) bitwise intact.
                assert s2.validate_reset_mask([False, False, True, True]) == (1,)
                s2.reset([False, False, True, True])
                assert {name: arr.data_ptr() for name, arr in s2.arrays.items()} == ptrs2
                assert s2.diagnostics["shard_frames"] == (3, 0)
                for env_i in (0, 1):
                    for name in ("positions", "velocities", "affine_transforms", "affine_contact_wrenches"):
                        torch.testing.assert_close(
                            s2.arrays[name][env_i], snap2[name][env_i], rtol=0.0, atol=0.0
                        )
                for env_i in (2, 3):
                    for name in ("positions", "velocities", "affine_transforms"):
                        torch.testing.assert_close(
                            s2.arrays[name][env_i], frame0_2[name][env_i], rtol=0.0, atol=0.0
                        )
                s2.arrays["affine_targets"].copy_(s2.arrays["affine_transforms"])
                s2.step()
                assert s2.diagnostics["shard_frames"] == (4, 1)
            finally:
                s2.close()

            # --- Tier 3: full_batch_only (2x2) ---
            s3 = LibuipcBatchSolver(
                artifact,
                num_envs=2,
                device="cuda:0",
                config=LibuipcBatchConfig(
                    solver=LibuipcConfig(
                        fixed_time_step=0.01,
                        module_path=MODULE_PATH,
                        workspace=str(project_root / "ws_2x2"),
                    ),
                    environments_per_shard=2,
                    newton_max_iterations=48,
                    line_search_max_iterations=16,
                    strict_convergence=True,
                ),
            )
            try:
                assert s3.capabilities.masked_reset is False
                assert s3.capabilities.reset_scope == "full_batch_only"
                ptrs3 = {name: arr.data_ptr() for name, arr in s3.arrays.items()}
                frame0_3 = s3.arrays["positions"].clone()
                s3.arrays["affine_targets"].copy_(s3.arrays["affine_transforms"])
                s3.step(nsteps=2)
                snap3 = s3.arrays["positions"].clone()
                with pytest.raises(NotImplementedError, match="within a shard"):
                    s3.validate_reset_mask([True, False])
                with pytest.raises(NotImplementedError, match="within a shard"):
                    s3.reset([True, False])
                torch.testing.assert_close(
                    s3.arrays["positions"], snap3, rtol=0.0, atol=0.0
                )
                s3.reset([True, True])
                assert {name: arr.data_ptr() for name, arr in s3.arrays.items()} == ptrs3
                torch.testing.assert_close(
                    s3.arrays["positions"], frame0_3, rtol=0.0, atol=0.0
                )
                s3.arrays["affine_targets"].copy_(s3.arrays["affine_transforms"])
                s3.step()
                assert s3.frame == 1
            finally:
                s3.close()
        finally:
            del context


class _GpuRampTxController:
    """Transactional stateful press controller for real CUDA continuity & S1 tests."""

    def __init__(
        self, provider, view, num_envs: int, *, depth_scales: tuple[float, ...]
    ) -> None:
        self._view = view
        self.steps = [0] * num_envs
        self._scales = tuple(float(v) for v in depth_scales)
        self._cmd = torch.zeros(
            (num_envs, 1),
            dtype=provider.arrays["ctrl"].dtype,
            device=provider.arrays["ctrl"].device,
        )

    def capture_checkpoint(self):
        return list(self.steps)

    def rewind_checkpoint(self, snap):
        self.steps = list(snap)

    def commit_checkpoint(self, snap):
        pass

    def step(self, dt: float):
        for idx in range(len(self.steps)):
            self.steps[idx] += 1
            progress = min(1.0, self.steps[idx] / 70.0)
            self._cmd[idx, 0] = -self._scales[idx] * progress
        self._view.set_position_targets(self._cmd)
        return None

    def reset(self, environments):
        for env in environments:
            self.steps[env] = 0


@pytest.mark.parametrize("coupling_iterations", [1, 2])
def test_real_mujoco_libuipc_partial_reset_continuity_and_cuda_graphs(
    coupling_iterations: int,
) -> None:
    """C-4c Gates 2 & 4: Unselected-env continuity vs uninterrupted ref + CUDA Graph & memory stability."""

    from gobot.sim import SimulationSession

    with tempfile.TemporaryDirectory(
        prefix=f"gobot-c4c-continuity-x{coupling_iterations}-"
    ) as temporary_directory:
        project_root = Path(temporary_directory)
        context = gobot.app.create_context()
        context.set_project_path(str(MUJOCO_LIBUIPC_EXAMPLE))
        context.load_scene("res://soft_press_batch.jscn")
        artifact = CompiledMuJoCoIpcArtifact.from_context(context)

        def make_session(label: str):
            provider = MuJoCoIpcProvider(
                artifact,
                config=MuJoCoIpcConfig(
                    num_envs=2,
                    device="cuda:0",
                    environments_per_shard=1,
                    coupling_iterations=coupling_iterations,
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
                        workspace=str(project_root / label),
                    ),
                    environments_per_shard=1,
                    newton_max_iterations=48,
                    line_search_max_iterations=16,
                    strict_convergence=True,
                ),
            )
            try:
                view = provider.create_robot_view(
                    robot_name="press",
                    base_link="press_head",
                    joint_names=("press_slide",),
                    link_names=("press_head",),
                )
                ctrl = _GpuRampTxController(
                    provider, view, 2, depth_scales=(0.17, 0.15)
                )
                return provider, ctrl, SimulationSession(provider, controller=ctrl)
            except Exception:
                provider.close()
                raise

        ref_provider, ref_ctrl, ref_session = make_session("ref")
        tst_provider, tst_ctrl, tst_session = make_session("tst")
        try:
            assert tst_provider.capabilities.masked_reset is True
            assert tst_provider.capabilities.reset_scope == "masked"
            assert tst_provider.rigid_solver.graph_captured is True
            assert tst_provider.coupler.cuda_graph_captured is True
            sig_before = tst_provider.coupler.storage_signature
            ptrs_before = {
                name: arr.data_ptr() for name, arr in tst_provider.arrays.items()
            }

            # Drive both sessions identically 85 steps into substantial (~450 N) contact.
            for _ in range(85):
                assert ref_session.step().completed
                assert tst_session.step().completed
            assert (
                tst_provider.arrays["ipc_affine_contact_wrenches"][0]
                .abs()
                .max()
                .item()
                > 100.0
            )
            assert (
                tst_provider.rigid_solver.arrays["qacc_warmstart"][0]
                .abs()
                .max()
                .item()
                > 1.0
            )

            # Snapshot env 0 immediately before partial reset of env 1.
            tracked_keys = (
                "qpos",
                "qvel",
                "ctrl",
                "time",
                "xfrc_applied",
                "qacc_warmstart",
                "ipc_positions",
                "ipc_affine_targets",
                "ipc_affine_target_twists",
                "ipc_affine_contact_wrenches",
            )

            def read_env0(prov):
                out = {}
                for k in tracked_keys:
                    arr = (
                        prov.arrays[k]
                        if k in prov.arrays
                        else prov.rigid_solver.arrays[k]
                    )
                    out[k] = arr[0].clone()
                return out

            pre_env0 = read_env0(tst_provider)
            torch.cuda.synchronize()
            mem_before_resets = torch.cuda.memory_allocated()

            # Partial reset #1 on env 1 only.
            tst_session.reset([1])
            assert tst_provider.rigid_solver.graph_captured is True
            assert tst_provider.coupler.cuda_graph_captured is True
            assert tst_provider.coupler.storage_signature == sig_before
            assert {
                name: arr.data_ptr() for name, arr in tst_provider.arrays.items()
            } == ptrs_before
            assert [c.tick for c in tst_session.clocks] == [85, 0]
            assert [c.episode for c in tst_session.clocks] == [0, 1]
            assert all(not c.faulted for c in tst_session.clocks)
            assert tst_ctrl.steps == [85, 0]

            # Unselected env 0 must be bitwise identical immediately after partial reset.
            post_env0 = read_env0(tst_provider)
            for key in tracked_keys:
                torch.testing.assert_close(
                    post_env0[key], pre_env0[key], rtol=0.0, atol=0.0
                )
            del post_env0
            # Selected env 1 must be cleanly reset.
            assert torch.all(tst_provider.arrays["qpos"][1] == 0.0).item()
            assert float(tst_provider.arrays["time"][1].item()) == 0.0
            assert torch.all(
                tst_provider.arrays["ipc_affine_contact_wrenches"][1] == 0.0
            ).item()
            assert torch.all(
                tst_provider.coupler._applied_wrenches[1] == 0.0
            ).item()

            # Advance 10 steps, perform a SECOND repeated partial reset of env 1,
            # then advance 10 more steps (total +20 steps on env 0).
            for _ in range(10):
                assert ref_session.step().completed
                assert tst_session.step().completed
            tst_session.reset([1])
            assert tst_provider.rigid_solver.graph_captured is True
            assert tst_provider.coupler.cuda_graph_captured is True
            assert tst_provider.coupler.storage_signature == sig_before
            for _ in range(10):
                assert ref_session.step().completed
                assert tst_session.step().completed

            torch.cuda.synchronize()
            mem_after_resets = torch.cuda.memory_allocated()
            assert mem_after_resets == mem_before_resets, (
                f"unexpected CUDA tensor memory growth across repeated partial resets: "
                f"{mem_before_resets} -> {mem_after_resets}"
            )

            assert [c.tick for c in tst_session.clocks] == [105, 10]
            assert [c.episode for c in tst_session.clocks] == [0, 2]
            assert tst_ctrl.steps == [105, 10]
            assert ref_ctrl.steps == [105, 105]

            # Compare env 0 multi-step trajectory against uninterrupted reference run.
            ref_env0 = read_env0(ref_provider)
            final_env0 = read_env0(tst_provider)
            for key in (
                "qpos",
                "qvel",
                "ctrl",
                "time",
                "xfrc_applied",
                "qacc_warmstart",
                "ipc_affine_targets",
                "ipc_affine_target_twists",
            ):
                torch.testing.assert_close(
                    final_env0[key], ref_env0[key], rtol=0.0, atol=0.0
                )
            torch.testing.assert_close(
                final_env0["ipc_positions"],
                ref_env0["ipc_positions"],
                rtol=0.0,
                atol=1.0e-12,
            )
            torch.testing.assert_close(
                final_env0["ipc_affine_contact_wrenches"],
                ref_env0["ipc_affine_contact_wrenches"],
                rtol=1.0e-10,
                atol=1.0e-9,
            )
        finally:
            ref_session.close()
            tst_session.close()
            del context


def test_real_mujoco_libuipc_gpu_fault_matrix_s1_s2_s3_s4_s5() -> None:
    """C-4c Gate 3: Real CUDA S1-S5 fault isolation, controller transactions & multi-shard faults."""

    from gobot.sim import SimulationSession, SimulationStepError

    with tempfile.TemporaryDirectory(
        prefix="gobot-c4c-fault-matrix-"
    ) as temporary_directory:
        project_root = Path(temporary_directory)
        scene_path = build_libuipc_test_scene(
            project_root, "soft_cube_press.jscn"
        )
        context = gobot.app.create_context()
        context.set_project_path(str(project_root))
        context.load_scene("res://" + scene_path.name)
        artifact = CompiledMuJoCoIpcArtifact.from_context(context)
        press_idx = next(
            m.ipc_body_index
            for m in artifact.coupled_bodies
            if m.ipc_path.endswith("/press_head")
        )

        def make_provider(label: str, *, num_envs: int, coupling_iterations: int):
            return MuJoCoIpcProvider(
                artifact,
                config=MuJoCoIpcConfig(
                    num_envs=num_envs,
                    device="cuda:0",
                    environments_per_shard=1,
                    coupling_iterations=coupling_iterations,
                    capture_mujoco_graphs=True,
                    capture_coupler_graphs=True,
                ),
                libuipc_config=LibuipcBatchConfig(
                    solver=LibuipcConfig(
                        fixed_time_step=0.002,
                        module_path=MODULE_PATH,
                        workspace=str(project_root / label),
                    ),
                    environments_per_shard=1,
                    newton_max_iterations=48,
                    line_search_max_iterations=16,
                    strict_convergence=True,
                ),
            )

        class _TxCountController:
            def __init__(self, n: int) -> None:
                self.steps = [0] * n

            def capture_checkpoint(self):
                return list(self.steps)

            def rewind_checkpoint(self, snap):
                self.steps = list(snap)

            def commit_checkpoint(self, snap):
                pass

            def step(self, dt: float):
                self.steps = [v + 1 for v in self.steps]
                return None

            def reset(self, environments):
                for env in environments:
                    self.steps[env] = 0

        class _PlainCountController:
            def __init__(self, n: int) -> None:
                self.steps = [0] * n

            def step(self, dt: float):
                self.steps = [v + 1 for v in self.steps]
                return None

            def reset(self, environments):
                for env in environments:
                    self.steps[env] = 0

        def drive_shard0_contact(provider, session, steps: int = 12):
            # Press shard 0 down 0.18 m across 10 steps (closing both top 0.13 m and
            # bottom 0.02 m air gaps so the soft block is compressed against the ground),
            # then hold pose for 2 settling frames so shard 0 maintains > 10 N contact
            # wrench while converging within tight Newton limits.
            tf = provider.arrays["ipc_affine_targets"][:, press_idx].clone()
            press_steps = max(1, steps - 2)
            for _ in range(press_steps):
                tf[0, 2, 3] -= 0.018
                provider.coupler.set_proxy_transform_override(press_idx, tf)
                assert session.step().completed
            for _ in range(steps - press_steps):
                provider.coupler.set_proxy_transform_override(press_idx, tf)
                assert session.step().completed
            assert (
                provider.arrays["ipc_affine_contact_wrenches"][0]
                .abs()
                .max()
                .item()
                > 10.0
            )
            return tf

        def restore_normal_options(provider):
            provider.ipc_solver.set_runtime_solver_options(
                newton_max_iterations=48,
                line_search_max_iterations=16,
                linear_system_tolerance_rate=1.0e-3,
                strict_convergence=True,
            )

        try:
            # --- S1-a: 2x1 x2 Checkpointed ShardLocal + Transactional Controller ---
            p_s1 = make_provider("s1_tx", num_envs=2, coupling_iterations=2)
            ctrl_tx = _TxCountController(2)
            with SimulationSession(p_s1, controller=ctrl_tx) as session:
                tf = drive_shard0_contact(p_s1, session, steps=12)
                assert [c.tick for c in session.clocks] == [12, 12]
                assert ctrl_tx.steps == [12, 12]

                pre = {
                    k: p_s1.arrays[k].clone()
                    for k in (
                        "xfrc_applied",
                        "ipc_positions",
                        "ipc_affine_targets",
                        "ipc_affine_target_twists",
                        "ipc_affine_contact_wrenches",
                    )
                }
                tf_fail = tf.clone()
                tf_fail[1, 2, 3] -= 0.24
                p_s1.coupler.set_proxy_transform_override(press_idx, tf_fail)
                p_s1.coupler.set_proxy_twist_override(
                    press_idx,
                    torch.tensor(
                        [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, -5.0, 0.0, 0.0, 0.0]],
                        dtype=torch.float64,
                        device="cuda:0",
                    ),
                )
                p_s1.ipc_solver.set_runtime_solver_options(
                    newton_max_iterations=8,
                    line_search_max_iterations=8,
                    linear_system_tolerance_rate=1.0e-3,
                    strict_convergence=True,
                )
                res = session.step(raise_on_failure=False)
                assert not res.completed
                assert [c.tick for c in session.clocks] == [12, 12]
                assert [c.faulted for c in session.clocks] == [False, True]
                assert res.environments[0].state_valid is True
                assert res.environments[0].requires_reset is False
                assert res.environments[1].state_valid is True
                assert res.environments[1].requires_reset is True
                assert res.environments[1].failing_shard == 1
                assert ctrl_tx.steps == [12, 12]
                assert p_s1.faulted_environments() == (1,)
                assert p_s1.ipc_solver.diagnostics["checkpoint_active"] is False

                # Public targets, twists, contact reactions, and wrenches rolled back bitwise!
                for k, expected in pre.items():
                    torch.testing.assert_close(
                        p_s1.arrays[k][0], expected[0], rtol=0.0, atol=0.0
                    )

                restore_normal_options(p_s1)
                session.reset([1])
                p_s1.coupler.clear_proxy_twist_override(press_idx)
                p_s1.coupler.set_proxy_transform_override(press_idx, tf)
                assert [c.faulted for c in session.clocks] == [False, False]
                assert [c.tick for c in session.clocks] == [12, 0]
                assert [c.episode for c in session.clocks] == [0, 1]
                assert p_s1.faulted_environments() == ()
                torch.testing.assert_close(
                    p_s1.arrays["ipc_affine_contact_wrenches"][0],
                    pre["ipc_affine_contact_wrenches"][0],
                    rtol=0.0,
                    atol=0.0,
                )
                assert session.step().completed
                assert [c.tick for c in session.clocks] == [13, 1]
                assert ctrl_tx.steps == [13, 1]

            # --- S1-b: Non-transactional Stateful Controller Escalates Full Batch ---
            p_s1_plain = make_provider("s1_plain", num_envs=2, coupling_iterations=2)
            ctrl_plain = _PlainCountController(2)
            with SimulationSession(p_s1_plain, controller=ctrl_plain) as session:
                tf = drive_shard0_contact(p_s1_plain, session, steps=12)
                tf_fail = tf.clone()
                tf_fail[1, 2, 3] -= 0.24
                p_s1_plain.coupler.set_proxy_transform_override(press_idx, tf_fail)
                p_s1_plain.ipc_solver.set_runtime_solver_options(
                    newton_max_iterations=8,
                    line_search_max_iterations=8,
                    linear_system_tolerance_rate=1.0e-3,
                    strict_convergence=True,
                )
                res = session.step(raise_on_failure=False)
                assert not res.completed
                assert [c.faulted for c in session.clocks] == [True, True]
                assert all(
                    not e.state_valid and e.requires_reset for e in res.environments
                )
                assert p_s1_plain.faulted_environments() == (0, 1)
                assert p_s1_plain.coupler.phase == "Faulted"
                restore_normal_options(p_s1_plain)
                session.reset()
                p_s1_plain.coupler.clear_proxy_transform_override(press_idx)
                assert session.step().completed

            # --- S2: 2x1 x1 Checkpoint-Free ShardLocal Isolation ---
            p_s2 = make_provider("s2", num_envs=2, coupling_iterations=1)
            ctrl_s2 = _PlainCountController(2)
            with SimulationSession(p_s2, controller=ctrl_s2) as session:
                tf = drive_shard0_contact(p_s2, session, steps=12)
                tf_fail = tf.clone()
                tf_fail[0, 2, 3] -= 0.002
                tf_fail[1, 2, 3] -= 0.24
                p_s2.coupler.set_proxy_transform_override(press_idx, tf_fail)
                p_s2.ipc_solver.set_runtime_solver_options(
                    newton_max_iterations=8,
                    line_search_max_iterations=8,
                    linear_system_tolerance_rate=1.0e-3,
                    strict_convergence=True,
                )
                res = session.step(raise_on_failure=False)
                assert not res.completed
                assert [c.tick for c in session.clocks] == [13, 12]
                assert [c.faulted for c in session.clocks] == [False, True]
                assert res.environments[0].completed_ticks == 1
                assert res.environments[0].state_valid is True
                assert res.environments[0].requires_reset is False
                assert res.environments[0].error == ""
                assert res.environments[1].completed_ticks == 0
                assert res.environments[1].state_valid is False
                assert res.environments[1].requires_reset is True
                assert res.environments[1].failing_shard == 1
                assert p_s2.faulted_environments() == (1,)
                assert torch.all(p_s2.coupler._applied_wrenches[1] == 0.0).item()
                assert p_s2.coupler._applied_wrenches[0].abs().max().item() > 0.0
                restore_normal_options(p_s2)
                session.reset([1])
                p_s2.coupler.set_proxy_transform_override(press_idx, tf)
                assert [c.tick for c in session.clocks] == [13, 0]
                assert [c.episode for c in session.clocks] == [0, 1]
                assert session.step().completed
                assert [c.tick for c in session.clocks] == [14, 1]

            # --- S3 (All shards fail -> full-batch escalation) & S4 (StepRigid) ---
            p_s34 = make_provider("s34", num_envs=2, coupling_iterations=1)
            with SimulationSession(p_s34) as session:
                tf = p_s34.arrays["ipc_affine_targets"][:, press_idx].clone()
                tf_both = tf.clone()
                tf_both[:, 2, 3] -= 0.24
                p_s34.coupler.set_proxy_transform_override(press_idx, tf_both)
                p_s34.ipc_solver.set_runtime_solver_options(
                    newton_max_iterations=8,
                    line_search_max_iterations=8,
                    linear_system_tolerance_rate=1.0e-3,
                    strict_convergence=True,
                )
                res_s3 = session.step(raise_on_failure=False)
                assert not res_s3.completed
                assert [c.faulted for c in session.clocks] == [True, True]
                assert p_s34.faulted_environments() == (0, 1)
                assert torch.all(p_s34.coupler._applied_wrenches == 0.0).item()
                restore_normal_options(p_s34)
                session.reset()
                p_s34.coupler.clear_proxy_transform_override(press_idx)
                assert session.step().completed

                # S4: Non-StepIpc (StepRigid) failure escalates full batch.
                orig_rigid_step = p_s34.rigid_solver.step

                def _fail_rigid_once(*args, **kwargs):
                    p_s34.rigid_solver.step = orig_rigid_step  # type: ignore[method-assign]
                    raise RuntimeError("injected rigid CUDA failure")

                p_s34.rigid_solver.step = _fail_rigid_once  # type: ignore[method-assign]
                res_s4 = session.step(raise_on_failure=False)
                assert not res_s4.completed
                assert [c.faulted for c in session.clocks] == [True, True]
                assert all(e.failure_stage == "StepRigid" for e in res_s4.environments)
                assert p_s34.faulted_environments() == (0, 1)
                session.reset()
                assert session.step().completed

            # --- S5: 3x1 Multi-Shard Simultaneous Failure (x2 & x1) + Mid-Reset Failure ---
            for iters in (2, 1):
                p_multi = make_provider(
                    f"s5_x{iters}", num_envs=3, coupling_iterations=iters
                )
                ctrl_m = _TxCountController(3)
                with SimulationSession(p_multi, controller=ctrl_m) as session:
                    tf = drive_shard0_contact(p_multi, session, steps=12)
                    tf_fail = tf.clone()
                    tf_fail[1, 2, 3] -= 0.24
                    tf_fail[2, 2, 3] -= 0.24
                    p_multi.coupler.set_proxy_transform_override(press_idx, tf_fail)
                    p_multi.ipc_solver.set_runtime_solver_options(
                        newton_max_iterations=8,
                        line_search_max_iterations=8,
                        linear_system_tolerance_rate=1.0e-3,
                        strict_convergence=True,
                    )
                    res_m = session.step(raise_on_failure=False)
                    assert not res_m.completed
                    assert [c.faulted for c in session.clocks] == [False, True, True]
                    assert p_multi.faulted_environments() == (1, 2)
                    assert res_m.environments[1].failing_shard == 1
                    assert res_m.environments[2].failing_shard == 2
                    expected_tick0 = 12 if iters == 2 else 13
                    assert session.clocks[0].tick == expected_tick0

                    restore_normal_options(p_multi)
                    # Resetting only shard 1 must keep shard 2 faulted and block step().
                    session.reset([1])
                    assert [c.faulted for c in session.clocks] == [False, False, True]
                    assert p_multi.faulted_environments() == (2,)
                    with pytest.raises(RuntimeError, match="Reset faulted"):
                        session.step()

                    # Resetting shard 2 clears all faults and resumes with shard 0 continuous.
                    session.reset([2])
                    p_multi.coupler.set_proxy_transform_override(press_idx, tf)
                    assert [c.faulted for c in session.clocks] == [False, False, False]
                    assert p_multi.faulted_environments() == ()
                    assert session.step().completed
                    assert session.clocks[0].tick == expected_tick0 + 1
                    assert session.clocks[1].tick == 1
                    assert session.clocks[2].tick == 1

                    # S5 mid-reset execution failure on [1, 2]: latches BOTH 1 and 2 in
                    # Provider & Session while keeping unselected shard 0 bitwise untouched.
                    if iters == 1:
                        shard0_snap = p_multi.arrays["ipc_positions"][0].clone()
                        orig_ipc_reset = p_multi.ipc_solver.reset

                        def _fail_ipc_reset_once(mask=None):
                            p_multi.ipc_solver.reset = orig_ipc_reset  # type: ignore[method-assign]
                            raise RuntimeError("injected mid-reset failure on shard 2")

                        p_multi.ipc_solver.reset = _fail_ipc_reset_once  # type: ignore[method-assign]
                        with pytest.raises(RuntimeError, match="mid-reset failure"):
                            session.reset([1, 2])
                        assert [c.faulted for c in session.clocks] == [False, True, True]
                        assert p_multi.faulted_environments() == (1, 2)
                        torch.testing.assert_close(
                            p_multi.arrays["ipc_positions"][0],
                            shard0_snap,
                            rtol=0.0,
                            atol=0.0,
                        )
                        session.reset([1, 2])
                        assert [c.faulted for c in session.clocks] == [False, False, False]
                        assert p_multi.faulted_environments() == ()
                        assert session.step().completed
        finally:
            del context


def _make_async_mujoco_ipc_gpu_components(
    artifact_mapping: dict,
    *,
    num_envs: int,
    environments_per_shard: int,
    workspace: str,
    with_press_controller: bool = False,
):
    from gobot.sim import RuntimeComponents

    artifact = CompiledMuJoCoIpcArtifact.from_mapping(artifact_mapping)
    provider = MuJoCoIpcProvider(
        artifact,
        config=MuJoCoIpcConfig(
            num_envs=num_envs,
            device="cuda:0",
            environments_per_shard=environments_per_shard,
            coupling_iterations=1,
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
                workspace=workspace,
            ),
            environments_per_shard=environments_per_shard,
            newton_max_iterations=48,
            line_search_max_iterations=16,
            strict_convergence=True,
        ),
    )
    controller = None
    if with_press_controller:
        view = provider.create_robot_view(
            robot_name="press",
            base_link="press_head",
            joint_names=("press_slide",),
            link_names=("press_head",),
        )
        controller = _GpuRampTxController(
            provider, view, num_envs, depth_scales=tuple(0.17 for _ in range(num_envs))
        )
    return RuntimeComponents(provider=provider, controller=controller)


def test_real_mujoco_libuipc_async_session_partial_reset_and_preflight() -> None:
    """C-4c Gate 5: Real CUDA AsyncSimulationSession partial reset, snapshots & pre-flight rejection."""

    import gc
    from gobot.sim import AsyncSimulationSession, SimulationRuntimeSpec

    # Flush any dead CUDAGraph objects from prior tests on the main thread before
    # launching a CUDA worker thread that captures Warp graphs.
    gc.collect()
    torch.cuda.synchronize()

    def await_completion(session: AsyncSimulationSession, timeout_s: float = 60.0):
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            result = session.poll()
            if result is not None:
                return result
            time.sleep(0.001)
        raise AssertionError("AsyncSimulationSession GPU worker timed out")

    factory_target = "test_libuipc_batch_gpu:_make_async_mujoco_ipc_gpu_components"

    # 1. Real CUDA 2x1 masked partial reset with transactional stateful controller & snapshots.
    with tempfile.TemporaryDirectory(prefix="gobot-c4c-async-2x1-") as td:
        context = gobot.app.create_context()
        context.set_project_path(str(MUJOCO_LIBUIPC_EXAMPLE))
        context.load_scene("res://soft_press_batch.jscn")
        artifact_map = CompiledMuJoCoIpcArtifact.from_context(context).to_mapping()
        del context

        session = AsyncSimulationSession(
            SimulationRuntimeSpec(
                factory_target,
                {
                    "artifact_mapping": artifact_map,
                    "num_envs": 2,
                    "environments_per_shard": 1,
                    "workspace": str(Path(td) / "ws"),
                    "with_press_controller": True,
                },
            ),
            fields=("qpos", "ipc_positions"),
            environments=(0, 1),
            max_hz=1e9,
        )
        try:
            init = await_completion(session)
            assert init.error == "", init.error
            assert init.snapshot is not None
            init = None

            last_qpos = None
            for tick in range(1, 11):
                assert session.submit()
                stepped = await_completion(session)
                assert stepped.error == "" and stepped.step.completed
                assert [c.tick for c in stepped.clocks] == [tick, tick]
                last_qpos = np.asarray(stepped.snapshot.buffer("qpos")).copy()
                stepped = None

            assert abs(float(last_qpos[0, 0])) > 1.0e-4
            assert abs(float(last_qpos[1, 0])) > 1.0e-4

            assert session.reset([1])
            reset_res = await_completion(session)
            assert reset_res.error == "", reset_res.error
            assert [c.tick for c in reset_res.clocks] == [10, 0]
            assert [c.episode for c in reset_res.clocks] == [0, 1]
            assert all(not c.faulted for c in reset_res.clocks)
            post_reset_qpos = np.asarray(reset_res.snapshot.buffer("qpos")).copy()
            np.testing.assert_array_equal(post_reset_qpos[0], last_qpos[0])
            assert float(post_reset_qpos[1, 0]) == 0.0
            reset_res = None

            for step_i in range(1, 6):
                assert session.submit()
                resumed = await_completion(session)
                assert resumed.error == "" and resumed.step.completed
                assert [c.tick for c in resumed.clocks] == [10 + step_i, step_i]
                assert [c.episode for c in resumed.clocks] == [0, 1]
                resumed = None
        finally:
            session.shutdown()

    # 2. Real CUDA 4x2 shard_aligned zero-side-effect pre-flight rejection & aligned reset.
    with tempfile.TemporaryDirectory(prefix="gobot-c4c-async-4x2-") as td:
        project_root = Path(td)
        scene_path = build_libuipc_test_scene(project_root, "soft_cube_press.jscn")
        context = gobot.app.create_context()
        context.set_project_path(str(project_root))
        context.load_scene("res://" + scene_path.name)
        artifact_map = CompiledMuJoCoIpcArtifact.from_context(context).to_mapping()
        del context

        session = AsyncSimulationSession(
            SimulationRuntimeSpec(
                factory_target,
                {
                    "artifact_mapping": artifact_map,
                    "num_envs": 4,
                    "environments_per_shard": 2,
                    "workspace": str(project_root / "ws"),
                    "with_press_controller": False,
                },
            ),
            fields=("ipc_positions",),
            environments=(0, 1, 2, 3),
            max_hz=1e9,
        )
        try:
            init = await_completion(session)
            assert init.error == "", init.error
            init = None

            for tick in range(1, 3):
                assert session.submit()
                stepped = await_completion(session)
                assert stepped.error == "" and stepped.step.completed
                assert [c.tick for c in stepped.clocks] == [tick] * 4
                stepped = None

            # Non-aligned reset([0]) must reject pre-flight with zero side effects.
            assert session.reset([0])
            rejected = await_completion(session)
            assert rejected.operation == "reset"
            assert "within a shard" in rejected.error
            assert all(not c.faulted for c in rejected.clocks)
            assert [c.tick for c in rejected.clocks] == [2, 2, 2, 2]
            assert [c.episode for c in rejected.clocks] == [0, 0, 0, 0]
            rejected = None

            # Session stays completely healthy and accepts subsequent step + aligned reset.
            assert session.submit()
            stepped3 = await_completion(session)
            assert stepped3.error == "" and stepped3.step.completed
            assert [c.tick for c in stepped3.clocks] == [3, 3, 3, 3]
            stepped3 = None

            assert session.reset([2, 3])
            aligned = await_completion(session)
            assert aligned.error == "", aligned.error
            assert all(not c.faulted for c in aligned.clocks)
            assert [c.tick for c in aligned.clocks] == [3, 3, 0, 0]
            assert [c.episode for c in aligned.clocks] == [0, 0, 1, 1]
            aligned = None

            assert session.submit()
            stepped4 = await_completion(session)
            assert stepped4.error == "" and stepped4.step.completed
            assert [c.tick for c in stepped4.clocks] == [4, 4, 1, 1]
            stepped4 = None
        finally:
            session.shutdown()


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
    test_real_libuipc_batch_three_tier_partial_reset_and_zero_ffi()
    test_real_mujoco_libuipc_partial_reset_continuity_and_cuda_graphs(1)
    test_real_mujoco_libuipc_partial_reset_continuity_and_cuda_graphs(2)
    test_real_mujoco_libuipc_gpu_fault_matrix_s1_s2_s3_s4_s5()
    test_real_mujoco_libuipc_async_session_partial_reset_and_preflight()
    test_mujoco_libuipc_editor_play_session()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
