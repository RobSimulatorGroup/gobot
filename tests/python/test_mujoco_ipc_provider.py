from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    torch = None

import gobot
from gobot.ipc import (
    CompiledIpcSceneArtifact,
    LibuipcBatchConfig,
    LibuipcBatchSolver,
    LibuipcConfig,
)
from gobot.sim.providers import (
    CompiledMuJoCoIpcArtifact,
    MuJoCoIpcConvergencePolicy,
    MuJoCoIpcConfig,
    MuJoCoIpcProvider,
    SolverCoupledProxy,
)


ROOT = Path(__file__).resolve().parents[2]
SCENE = ROOT / "examples" / "mujoco_libuipc" / "soft_press_batch.jscn"
_ARTIFACT = None


def _artifact() -> CompiledMuJoCoIpcArtifact:
    global _ARTIFACT
    if _ARTIFACT is None:
        context = gobot.app.create_context()
        context.set_project_path(str(SCENE.parent))
        context.load_scene("res://" + SCENE.name)
        _ARTIFACT = CompiledMuJoCoIpcArtifact.from_context(context)
    return _ARTIFACT


def _raises(expected, callback):
    try:
        callback()
    except expected as error:
        return error
    raise AssertionError(f"expected {expected.__name__}")


class _FakeRigidSolver:
    def __init__(self, artifact, num_envs: int) -> None:
        self.artifact = artifact.mujoco
        self.num_envs = num_envs
        self.fixed_time_step = 0.01
        self._torch = torch
        names = tuple(mapping.mujoco_body_name for mapping in artifact.coupled_bodies)
        self._body_ids = {name: index for index, name in enumerate(names)}
        count = len(names)
        xmat = torch.zeros((num_envs, count, 3, 3), dtype=torch.float32)
        xmat[..., 0, 0] = 1.0
        xmat[..., 1, 1] = 1.0
        xmat[..., 2, 2] = 1.0
        self._arrays = MappingProxyType(
            {
                "time": torch.zeros((num_envs,), dtype=torch.float32),
                "qpos": torch.zeros((num_envs, 1), dtype=torch.float32),
                "qvel": torch.zeros((num_envs, 1), dtype=torch.float32),
                "ctrl": torch.zeros((num_envs, 1), dtype=torch.float32),
                "xpos": torch.zeros((num_envs, count, 3), dtype=torch.float32),
                "xipos": torch.zeros((num_envs, count, 3), dtype=torch.float32),
                "subtree_com": torch.zeros(
                    (num_envs, count, 3), dtype=torch.float32
                ),
                "xmat": xmat,
                "cvel": torch.zeros((num_envs, count, 6), dtype=torch.float32),
                "xfrc_applied": torch.zeros(
                    (num_envs, count, 6), dtype=torch.float32
                ),
            }
        )
        self.step_count = 0
        self.step_nsteps = []
        self.reset_count = 0
        self.last_actions = None
        self.fail_next_step = False
        self.closed = False
        self.runtime_fingerprint = "fake-rigid"
        self.capabilities = gobot.sim.ProviderCapabilities(
            "fake-mujoco",
            "cpu",
            False,
            True,
            True,
            True,
            runtime_checkpoint=True,
            exact_contact_wrench=True,
            sensor_batch=True,
            solver_substeps=True,
            reset_scope="masked",
        )
        self.capacities = {"bodies": count}

    @property
    def arrays(self):
        return self._arrays

    @property
    def diagnostics(self):
        return {"frame": self.step_count}

    def resolve_object_ids(self, object_type, names):
        assert object_type == "body"
        return tuple(self._body_ids[name] for name in names)

    def resolve_body_root_ids(self, body_ids):
        return tuple(body_ids)

    def step(self, actions=None, *, nsteps=1):
        if self.fail_next_step:
            self.fail_next_step = False
            raise RuntimeError("injected rigid step failure")
        self.step_count += nsteps
        self.step_nsteps.append(nsteps)
        self._arrays["time"].add_(self.fixed_time_step * nsteps)
        if actions is not None:
            self.last_actions = actions.clone()
        return self._arrays

    def reset(self, reset_mask, **state):
        self.reset_count += 1
        self._arrays["qpos"].zero_()
        self._arrays["qvel"].zero_()
        self._arrays["time"].zero_()
        self._arrays["xfrc_applied"].zero_()
        return self._arrays

    def forward(self):
        return self._arrays

    def close(self):
        self.closed = True


class _FakeIpcSolver:
    def __init__(self, artifact, num_envs: int) -> None:
        count = len(artifact.coupled_bodies)
        vertex_count = sum(
            int(body["vertex_count"]) for body in artifact.ipc.deformable_bodies
        )
        self.num_envs = num_envs
        self.fixed_time_step = 0.01
        self.shard_count = num_envs // 2
        self.affine_bodies = tuple(
            {
                "path": mapping.ipc_path,
                "element_offset": mapping.ipc_body_index,
                "element_count": 1,
            }
            for mapping in artifact.coupled_bodies
        )
        self._arrays = MappingProxyType(
            {
                "positions": torch.zeros(
                    (num_envs, vertex_count, 3), dtype=torch.float64
                ),
                "velocities": torch.zeros(
                    (num_envs, vertex_count, 3), dtype=torch.float64
                ),
                "external_forces": torch.zeros(
                    (num_envs, vertex_count, 3), dtype=torch.float64
                ),
                "contact_forces": torch.zeros(
                    (num_envs, vertex_count, 3), dtype=torch.float64
                ),
                "affine_targets": torch.zeros(
                    (num_envs, count, 4, 4), dtype=torch.float64
                ),
                "affine_target_twists": torch.zeros(
                    (num_envs, count, 6), dtype=torch.float64
                ),
                "affine_transforms": torch.zeros(
                    (num_envs, count, 4, 4), dtype=torch.float64
                ),
                "affine_contact_wrenches": torch.zeros(
                    (num_envs, count, 6), dtype=torch.float64
                ),
            }
        )
        self.step_count = 0
        self.step_nsteps = []
        self.reset_count = 0
        self.closed = False
        self.target_set_calls = 0
        self.fail_next_reset = False
        self.fail_next_rewind = False
        self.capture_count = 0
        self.rewind_count = 0
        self.commit_count = 0
        self._checkpoint = None
        self.runtime_fingerprint = "fake-ipc"
        self.capabilities = gobot.sim.ProviderCapabilities(
            "fake-libuipc",
            "cpu",
            False,
            False,
            False,
            True,
            runtime_checkpoint=True,
            exact_contact_wrench=True,
            solver_substeps=True,
            graph_capture_reason="fake staged exchange",
            reset_scope="full_batch_only",
        )
        self.capacities = {"affine_bodies_per_env": count}

    @property
    def arrays(self):
        return self._arrays

    @property
    def diagnostics(self):
        return {"frame": self.step_count}

    def set_affine_targets(self, targets):
        self.target_set_calls += 1

    def step(self, *, nsteps=1):
        self.step_count += nsteps
        self.step_nsteps.append(nsteps)
        base = torch.arange(1, 7, dtype=torch.float64)
        self._arrays["affine_contact_wrenches"].copy_(
            base * float(self.step_count)
        )
        return self._arrays

    def reset(self, reset_mask):
        if self.fail_next_reset:
            self.fail_next_reset = False
            raise RuntimeError("injected IPC reset failure")
        self.reset_count += 1
        self.step_count = 0
        self._checkpoint = None
        self._arrays["affine_contact_wrenches"].zero_()
        return self._arrays

    def capture_checkpoint(self):
        self.capture_count += 1
        if self._checkpoint is not None:
            raise RuntimeError("fake IPC checkpoint already active")
        self._checkpoint = {
            "step_count": self.step_count,
            "positions": self._arrays["positions"].clone(),
            "velocities": self._arrays["velocities"].clone(),
            "contact_forces": self._arrays["contact_forces"].clone(),
            "affine_transforms": self._arrays["affine_transforms"].clone(),
            "affine_contact_wrenches": self._arrays[
                "affine_contact_wrenches"
            ].clone(),
        }

    def rewind_checkpoint(self):
        self.rewind_count += 1
        if self.fail_next_rewind:
            self.fail_next_rewind = False
            raise RuntimeError("injected IPC checkpoint rewind failure")
        if self._checkpoint is None:
            raise RuntimeError("fake IPC checkpoint is not active")
        self.step_count = self._checkpoint["step_count"]
        for name, value in self._checkpoint.items():
            if name != "step_count":
                self._arrays[name].copy_(value)

    def commit_checkpoint(self):
        self.commit_count += 1
        if self._checkpoint is None:
            raise RuntimeError("fake IPC checkpoint is not active")
        self._checkpoint = None

    def close(self):
        self.closed = True


class _FakePoseErrorIpcSolver(_FakeIpcSolver):
    wrench_source = "pose_error"
    gravity = (0.0, 0.0, -9.81)

    def __init__(self, artifact, num_envs: int) -> None:
        super().__init__(artifact, num_envs)
        self.affine_bodies = tuple(
            {
                **body,
                "mass": 2.0,
                "center_of_mass": (0.0, 1.0, 0.0),
                "inertia_diagonal": (1.0, 1.0, 1.0),
                "inertia_off_diagonal": (0.0, 0.0, 0.0),
            }
            for body in self.affine_bodies
        )

    def step(self, *, nsteps=1):
        self.step_count += nsteps
        self.step_nsteps.append(nsteps)
        self._arrays["affine_transforms"].copy_(
            self._arrays["affine_targets"]
        )
        self._arrays["affine_transforms"][..., 0, 3].add_(0.001)
        self._arrays["affine_transforms"][..., 2, 3].add_(
            self.gravity[2] * self.fixed_time_step**2
        )
        return self._arrays


class _FakeNewtonRigidSolver(_FakeRigidSolver):
    def _update_derived_state(self) -> None:
        position = self._arrays["qpos"][:, 0]
        self._arrays["xpos"][..., 0].copy_(position[:, None])
        self._arrays["xipos"].copy_(self._arrays["xpos"])
        self._arrays["subtree_com"].copy_(self._arrays["xpos"])
        self._arrays["subtree_com"][..., 1].add_(1.0)
        self._arrays["cvel"].zero_()
        self._arrays["cvel"][..., 2] = 2.0
        self._arrays["cvel"][..., 3] = 1.0

    def step(self, actions=None, *, nsteps=1):
        super().step(actions, nsteps=nsteps)
        force = self._arrays["xfrc_applied"][:, 1, 0]
        self._arrays["qpos"][:, 0].add_(force * self.fixed_time_step)
        self._arrays["qvel"][:, 0].copy_(force)
        self._update_derived_state()
        return self._arrays

    def forward(self):
        self._update_derived_state()
        return self._arrays


class _FakeNewtonIpcSolver(_FakeIpcSolver):
    def step(self, *, nsteps=1):
        self.step_count += nsteps
        self.step_nsteps.append(nsteps)
        self._arrays["affine_transforms"].copy_(
            self._arrays["affine_targets"]
        )
        self._arrays["affine_contact_wrenches"].zero_()
        reaction = 1.0 - 50.0 * self._arrays["affine_targets"][..., 0, 3]
        self._arrays["affine_contact_wrenches"][..., 0].copy_(reaction)
        return self._arrays


class _FakeAdaptiveIpcSolver(_FakeNewtonIpcSolver):
    def __init__(self, artifact, num_envs: int) -> None:
        super().__init__(artifact, num_envs)
        self.failures_remaining = 0
        self.runtime_options_calls = []
        self.report_stressed = False
        self._solver_diagnostics = {
            "solver_failure": 0,
            "newton_iterations": 4,
            "line_search_iterations_max": 1,
            "minimum_step_length": 1.0,
            "linear_system_converged": True,
        }

    @property
    def diagnostics(self):
        return {"frame": self.step_count, **self._solver_diagnostics}

    def set_runtime_solver_options(
        self,
        *,
        newton_max_iterations,
        line_search_max_iterations,
        linear_system_tolerance_rate,
        strict_convergence,
    ):
        self.runtime_options_calls.append(
            {
                "newton_max_iterations": newton_max_iterations,
                "line_search_max_iterations": line_search_max_iterations,
                "linear_system_tolerance_rate": linear_system_tolerance_rate,
                "strict_convergence": strict_convergence,
            }
        )

    def step(self, *, nsteps=1):
        result = super().step(nsteps=nsteps)
        if self.failures_remaining:
            self.failures_remaining -= 1
            self._solver_diagnostics.update(
                {
                    "solver_failure": 2,
                    "newton_iterations": 16,
                    "line_search_iterations_max": 8,
                    "minimum_step_length": 1.0e-5,
                }
            )
            raise RuntimeError("injected strict Newton failure")
        self._solver_diagnostics.update(
            {
                "solver_failure": 0,
                "newton_iterations": 12 if self.report_stressed else 4,
                "line_search_iterations_max": 6 if self.report_stressed else 1,
                "minimum_step_length": 1.0e-5 if self.report_stressed else 1.0,
                "linear_system_converged": True,
            }
        )
        return result


class _FakeImpulseRigidSolver(_FakeNewtonRigidSolver):
    def step(self, actions=None, *, nsteps=1):
        _FakeRigidSolver.step(self, actions, nsteps=nsteps)
        force = self._arrays["xfrc_applied"][:, 1, 0]
        self._arrays["qvel"][:, 0].add_(
            force * self.fixed_time_step * nsteps
        )
        self._arrays["qpos"][:, 0].add_(
            self._arrays["qvel"][:, 0] * self.fixed_time_step * nsteps
        )
        self._update_derived_state()
        return self._arrays


class _FakeImpulseIpcSolver(_FakeNewtonIpcSolver):
    gravity = (0.0, 0.0, 0.0)

    def step(self, *, nsteps=1):
        super().step(nsteps=nsteps)
        self._arrays["velocities"].zero_()
        reaction = self._arrays["affine_contact_wrenches"][:, 1, 0]
        self._arrays["velocities"][:, 0, 0].copy_(reaction).mul_(
            -self.fixed_time_step * nsteps
        )
        return self._arrays


class _FakeNativeBatchSession:
    def __init__(self) -> None:
        self.buffers = None
        self.frame = 0
        self.closed = False
        self.checkpoint = None
        self.refresh_output_flags = []
        self.runtime_options_calls = []

    def bind_device_buffers(self, buffers):
        self.buffers = buffers
        self.buffers["positions"].zero_()
        self.buffers["velocities"].zero_()
        self.buffers["contact_forces"].zero_()
        self.buffers["affine_transforms"].zero_()

    @property
    def diagnostics(self):
        return {"frame": self.frame, "valid": True}

    def step(self, count):
        self.frame += count
        self.buffers["positions"].add_(0.01 * count)

    def refresh_outputs(self, output_flags):
        self.refresh_output_flags.append(output_flags)
        if output_flags & (1 << 2):
            self.buffers["contact_forces"].fill_(float(self.frame))

    def set_runtime_options(
        self,
        newton_max_iterations,
        line_search_max_iterations,
        linear_system_tolerance_rate,
        strict_convergence,
    ):
        self.runtime_options_calls.append(
            (
                newton_max_iterations,
                line_search_max_iterations,
                linear_system_tolerance_rate,
                strict_convergence,
            )
        )

    def reset(self):
        self.frame = 0
        self.checkpoint = None
        self.buffers["positions"].zero_()

    def capture_checkpoint(self):
        self.checkpoint = (self.frame, self.buffers["positions"].clone())

    def rewind_checkpoint(self):
        self.frame = self.checkpoint[0]
        self.buffers["positions"].copy_(self.checkpoint[1])

    def commit_checkpoint(self):
        self.checkpoint = None

    def close(self):
        self.closed = True


def test_context_compiles_artifacts_without_building_world() -> None:
    context = gobot.app.create_context()
    context.set_project_path(str(SCENE.parent))
    context.load_scene("res://" + SCENE.name)
    combined = context.compile_scene_artifacts(include_ipc=True)
    assert combined["physics"] == context.compile_scene_artifact()
    assert combined["ipc"] == context.compile_ipc_scene_artifact()
    assert context.compile_scene_artifacts()["ipc"] is None
    calls = []

    def compile_artifacts(*, include_ipc=False):
        calls.append(include_ipc)
        return combined

    artifact = CompiledMuJoCoIpcArtifact.from_context(SimpleNamespace(compile_scene_artifacts=compile_artifacts))
    assert calls == [True]
    assert artifact.mujoco.content_digest == combined["physics"]["content_digest"]


def test_composite_artifact_has_explicit_mapping_and_ownership() -> None:
    artifact = _artifact()
    assert artifact.schema_version == 4
    assert artifact.coupled_bodies
    assert tuple(mapping.mode for mapping in artifact.coupled_bodies) == (
        "OneWay",
        "TwoWay",
    )
    assert tuple(
        mapping.coupling_path for mapping in artifact.coupled_bodies
    ) == tuple(sorted(mapping.coupling_path for mapping in artifact.coupled_bodies))
    assert tuple(
        mapping.ipc_body_index for mapping in artifact.coupled_bodies
    ) == tuple(range(len(artifact.coupled_bodies)))
    assert all(
        mapping.mujoco_body_name.endswith(mapping.link_name)
        for mapping in artifact.coupled_bodies
    )
    assert artifact.collision_ownership == {
        "rigid_rigid": "mujoco",
        "rigid_terrain": "mujoco",
        "deformable_deformable": "libuipc",
        "deformable_rigid": "libuipc",
        "deformable_static": "libuipc",
        "deformable_terrain": "unsupported",
    }
    restored = CompiledMuJoCoIpcArtifact.from_mapping(artifact.to_mapping())
    assert restored.digest == artifact.digest

    changed = dict(artifact.to_mapping())
    changed["digest"] = "sha256:" + "0" * 64
    _raises(ValueError, lambda: CompiledMuJoCoIpcArtifact.from_mapping(changed))


def test_composite_rejects_v1_and_missing_physics_coupling() -> None:
    artifact = _artifact()
    legacy = dict(artifact.to_mapping())
    legacy["schema_version"] = 1
    error = _raises(
        ValueError, lambda: CompiledMuJoCoIpcArtifact.from_mapping(legacy)
    )
    assert "PhysicsCoupling" in str(error)

    ipc_mapping = dict(artifact.ipc.to_mapping())
    manifest = json.loads(str(ipc_mapping["manifest"]))
    manifest["couplings"] = []
    manifest_text = json.dumps(
        manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )
    ipc_mapping["manifest"] = manifest_text
    ipc_mapping["manifest_sha256"] = "sha256:" + hashlib.sha256(
        manifest_text.encode("utf-8")
    ).hexdigest()
    uncoupled_ipc = CompiledIpcSceneArtifact.from_mapping(ipc_mapping)
    error = _raises(
        ValueError,
        lambda: CompiledMuJoCoIpcArtifact.from_artifacts(
            artifact.mujoco, uncoupled_ipc
        ),
    )
    assert "PhysicsCoupling" in str(error)


def test_ipc_schema_v3_normalizes_missing_static_colliders() -> None:
    artifact = _artifact().ipc
    mapping = dict(artifact.to_mapping())
    manifest = json.loads(mapping["manifest"])
    manifest["schema_version"] = 3
    manifest.pop("static_colliders", None)
    manifest_text = json.dumps(
        manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )
    mapping["schema_version"] = 3
    mapping["manifest"] = manifest_text
    mapping["manifest_sha256"] = "sha256:" + hashlib.sha256(
        manifest_text.encode("utf-8")
    ).hexdigest()

    restored = CompiledIpcSceneArtifact.from_mapping(mapping)

    assert restored.schema_version == 3
    assert restored.static_colliders == ()
    assert restored.manifest_data["static_colliders"] == ()


def test_ipc_schema_v4_remains_readable() -> None:
    artifact = _artifact().ipc
    mapping = dict(artifact.to_mapping())
    manifest = json.loads(mapping["manifest"])
    manifest["schema_version"] = 4
    manifest_text = json.dumps(
        manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )
    mapping["schema_version"] = 4
    mapping["manifest"] = manifest_text
    mapping["manifest_sha256"] = "sha256:" + hashlib.sha256(
        manifest_text.encode("utf-8")
    ).hexdigest()

    restored = CompiledIpcSceneArtifact.from_mapping(mapping)

    assert restored.schema_version == 4
    assert restored.static_colliders == artifact.static_colliders


def test_libuipc_batch_solver_owns_stable_tensor_storage() -> None:
    artifact = _artifact()
    session = _FakeNativeBatchSession()
    config = LibuipcBatchConfig(
        solver=LibuipcConfig(fixed_time_step=0.01),
        environments_per_shard=2,
    )
    solver = LibuipcBatchSolver(
        artifact.ipc,
        num_envs=4,
        config=config,
        device="cpu",
        _session=session,
        _torch=torch,
    )
    assert solver.shard_count == 2
    assert solver.frame == 0
    assert solver.arrays["positions"].shape[0] == 4
    assert solver.arrays["affine_targets"].shape == (
        4,
        len(artifact.coupled_bodies),
        4,
        4,
    )
    assert solver.arrays["affine_target_twists"].shape == (
        4,
        len(artifact.coupled_bodies),
        6,
    )
    storage = solver.arrays["positions"]
    affine_paths = tuple(body["path"] for body in solver.affine_bodies)
    assert affine_paths == tuple(
        mapping.ipc_path for mapping in artifact.coupled_bodies
    )
    solver.step(nsteps=2)
    assert solver.frame == 2
    assert solver.arrays["positions"].data_ptr() == storage.data_ptr()
    assert torch.allclose(storage, torch.full_like(storage, 0.02))
    solver.capture_checkpoint()
    checkpoint_positions = storage.clone()
    solver.step()
    solver.rewind_checkpoint()
    assert torch.equal(storage, checkpoint_positions)
    solver.step()
    solver.commit_checkpoint()
    assert solver.diagnostics["checkpoint_active"] is False
    _raises(
        NotImplementedError,
        lambda: solver.reset(torch.tensor([True, False, True, True])),
    )
    solver.reset(torch.ones(4, dtype=torch.bool))
    assert torch.count_nonzero(storage) == 0
    solver.close()
    assert session.closed


def test_libuipc_batch_lazy_contact_force_refresh() -> None:
    artifact = _artifact()
    session = _FakeNativeBatchSession()
    config = LibuipcBatchConfig(
        solver=LibuipcConfig(fixed_time_step=0.01),
        environments_per_shard=2,
        newton_max_iterations=12,
        line_search_max_iterations=6,
        linear_system_tolerance_rate=2.0e-3,
        export_deformable_state=False,
        export_affine_state=False,
        export_deformable_contact_forces=False,
    )
    mapping = config.solver_mapping(2)
    assert mapping["newton_max_iterations"] == 12
    assert mapping["line_search_max_iterations"] == 6
    assert mapping["linear_system_tolerance_rate"] == 2.0e-3
    assert mapping["output_flags"] & (1 << 0) == 0
    assert mapping["output_flags"] & (1 << 1) == 0
    assert mapping["output_flags"] & (1 << 2) == 0
    solver = LibuipcBatchSolver(
        artifact.ipc,
        num_envs=2,
        config=config,
        device="cpu",
        _session=session,
        _torch=torch,
    )
    solver.step(nsteps=3)
    assert torch.count_nonzero(solver.arrays["contact_forces"]) == 0
    assert solver.diagnostics["affine_target_staging"] == (
        "per_shard_device_host_device"
    )
    assert solver.diagnostics["contact_wrench_staging"] == (
        "per_shard_device_host_device"
    )
    state = solver.refresh_state()
    assert state["positions"] is solver.arrays["positions"]
    refreshed = solver.refresh_deformable_contact_forces()
    assert torch.all(refreshed == 3.0)
    assert solver.diagnostics["deformable_contact_force_frame"] == 3
    assert session.refresh_output_flags == [(1 << 0) | (1 << 1), 1 << 2]
    solver.set_runtime_solver_options(
        newton_max_iterations=32,
        line_search_max_iterations=16,
        linear_system_tolerance_rate=2.5e-4,
        strict_convergence=True,
    )
    assert session.runtime_options_calls == [(32, 16, 2.5e-4, True)]
    _raises(
        ValueError,
        lambda: solver.set_runtime_solver_options(
            newton_max_iterations=0,
            line_search_max_iterations=16,
            linear_system_tolerance_rate=2.5e-4,
            strict_convergence=True,
        ),
    )
    solver.close()


def test_libuipc_al_ipc_config_reports_approximate_proxy_feedback() -> None:
    artifact = _artifact()
    config = LibuipcBatchConfig(
        solver=LibuipcConfig(fixed_time_step=0.01),
        environments_per_shard=2,
        contact_constitution="al-ipc",
        al_ipc_mu_scale_fem=4.0e7,
        al_ipc_mu_scale_abd=2.0e5,
        al_ipc_toi_threshold=0.2,
        al_ipc_alpha_lower_bound=2.0e-6,
        al_ipc_decay_factor=0.4,
    )
    mapping = config.solver_mapping(2)
    assert mapping["contact_constitution"] == "al-ipc"
    assert mapping["al_ipc_mu_scale_fem"] == 4.0e7
    solver = LibuipcBatchSolver(
        artifact.ipc,
        num_envs=2,
        config=config,
        device="cpu",
        _session=_FakeNativeBatchSession(),
        _torch=torch,
    )
    assert solver.wrench_source == "pose_error"
    assert solver.capabilities.exact_contact_wrench is False
    assert solver.diagnostics["contact_constitution"] == "al-ipc"
    assert solver.diagnostics["feedback_source"] == "proxy_constraint"
    solver.close()
    _raises(
        ValueError,
        lambda: LibuipcBatchConfig(contact_constitution="unknown"),
    )
    _raises(
        ValueError,
        lambda: LibuipcBatchConfig(al_ipc_decay_factor=0.0),
    )
    _raises(
        ValueError,
        lambda: LibuipcBatchConfig(newton_max_iterations=0),
    )
    _raises(
        TypeError,
        lambda: LibuipcBatchConfig(export_deformable_contact_forces=1),
    )
    _raises(
        TypeError,
        lambda: LibuipcBatchConfig(export_deformable_state=1),
    )


def test_mujoco_ipc_step_order_wrench_ownership_and_full_reset() -> None:
    artifact = _artifact()
    rigid = _FakeRigidSolver(artifact, 4)
    ipc = _FakeIpcSolver(artifact, 4)
    config = MuJoCoIpcConfig(
        num_envs=4,
        device="cpu",
        environments_per_shard=2,
        force_scale=2.0,
        torque_scale=0.5,
        coupling_iterations=1,
        capture_mujoco_graphs=False,
    )
    provider = MuJoCoIpcProvider(
        artifact, config=config, rigid_solver=rigid, ipc_solver=ipc
    )
    assert isinstance(provider, gobot.sim.BatchPhysicsProvider)
    assert provider.capabilities.graph_capture is False
    assert provider.capabilities.masked_reset is False
    assert provider.capacities["shards"] == 2
    assert provider.frame == 0
    assert not provider.diagnostics["coupler_graph_captured"]
    assert "requires CUDA" in provider.diagnostics[
        "coupler_graph_capture_reason"
    ]

    rigid.arrays["xpos"][..., 0] = 0.25
    rigid.arrays["xfrc_applied"][..., 0] = 10.0
    actions = torch.full((4, 1), 0.5)
    provider.step(actions)
    assert provider.frame == 1
    assert ipc.step_count == 1
    assert rigid.step_count == 1
    assert torch.equal(rigid.last_actions, actions)
    assert torch.allclose(
        ipc.arrays["affine_targets"][..., 0, 3],
        torch.full_like(ipc.arrays["affine_targets"][..., 0, 3], 0.25),
    )
    assert ipc.target_set_calls == 0
    expected = torch.tensor(
        [[10.0, 0.0, 0.0, 0.0, 0.0, 0.0],
         [12.0, 4.0, 6.0, 2.0, 2.5, 3.0]]
    )
    assert torch.allclose(rigid.arrays["xfrc_applied"], expected)

    # A caller may edit the same MuJoCo force slot. The coupler removes only
    # its previous contribution before applying the next IPC wrench.
    rigid.arrays["xfrc_applied"][..., 0].add_(5.0)
    provider.step()
    assert provider.frame == 2
    expected = torch.tensor(
        [[15.0, 0.0, 0.0, 0.0, 0.0, 0.0],
         [19.0, 8.0, 12.0, 4.0, 5.0, 6.0]]
    )
    assert torch.allclose(rigid.arrays["xfrc_applied"], expected)

    partial_error = _raises(
        NotImplementedError,
        lambda: provider.reset(torch.tensor([True, False, True, True])),
    )
    assert "within a shard" in str(partial_error)
    assert rigid.reset_count == 0
    assert ipc.reset_count == 0
    provider.reset(torch.ones(4, dtype=torch.bool))
    assert rigid.reset_count == 1
    assert ipc.reset_count == 1
    assert provider.frame == 0
    provider.close()
    assert rigid.closed and ipc.closed
    _raises(RuntimeError, lambda: provider.step())


def test_solver_coupled_proxy_x1_scales_storage_and_skips_checkpoints() -> None:
    artifact = _artifact()
    mappings = tuple(
        replace(mapping, force_scale=0.5, torque_scale=0.25)
        if mapping.mode == "TwoWay"
        else mapping
        for mapping in artifact.coupled_bodies
    )
    rigid = _FakeRigidSolver(artifact, 2)
    ipc = _FakeIpcSolver(artifact, 2)
    _raises(
        ValueError,
        lambda: SolverCoupledProxy(rigid, ipc, mappings, force_scale=-1.0),
    )
    _raises(
        ValueError,
        lambda: SolverCoupledProxy(
            rigid, ipc, mappings, torque_scale=float("nan")
        ),
    )
    coupler = SolverCoupledProxy(
        rigid,
        ipc,
        mappings,
        force_scale=2.0,
        torque_scale=4.0,
        coupling_iterations=1,
        relaxation_mode="fixed",
    )
    storage = coupler.storage_signature

    coupler.step()
    assert coupler.phase == "Idle"
    expected = torch.tensor(
        [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
         [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]]
    )
    assert torch.allclose(rigid.arrays["xfrc_applied"], expected)
    assert coupler.storage_signature == storage
    assert ipc.target_set_calls == 0
    assert ipc.capture_count == 0
    assert ipc.rewind_count == 0
    assert ipc.commit_count == 0
    assert "rigid_checkpoint" not in coupler.phase_latency_ms
    assert "ipc_checkpoint" not in coupler.phase_latency_ms
    coupler.release_wrenches()
    assert torch.count_nonzero(rigid.arrays["xfrc_applied"]) == 0


def test_solver_coupled_proxy_overrides_one_proxy_target_twist() -> None:
    artifact = _artifact()
    rigid = _FakeNewtonRigidSolver(artifact, 2)
    ipc = _FakeIpcSolver(artifact, 2)
    coupler = SolverCoupledProxy(
        rigid,
        ipc,
        artifact.coupled_bodies,
        coupling_iterations=1,
        relaxation_mode="fixed",
        capture_graphs=False,
    )
    storage = coupler.storage_signature
    override = torch.tensor(
        [0.75, -0.25, 0.0, 0.0, 0.0, 0.5], dtype=torch.float64
    )
    transform_override = torch.eye(4, dtype=torch.float64).repeat(2, 1, 1)
    transform_override[:, 0, 3] = torch.tensor(
        [0.4, 0.8], dtype=torch.float64
    )

    coupler.set_proxy_transform_override(0, transform_override)
    coupler.set_proxy_twist_override(0, override)
    coupler.step()

    assert torch.allclose(
        ipc.arrays["affine_targets"][:, 0], transform_override
    )
    expected = override.expand(2, 6)
    assert torch.allclose(
        ipc.arrays["affine_target_twists"][:, 0], expected
    )
    assert torch.allclose(
        ipc.arrays["affine_target_twists"][:, 1, 0],
        torch.full((2,), 3.0, dtype=torch.float64),
    )
    assert torch.allclose(
        ipc.arrays["affine_target_twists"][:, 1, 5],
        torch.full((2,), 2.0, dtype=torch.float64),
    )
    assert coupler.storage_signature == storage

    coupler.clear_proxy_transform_override(0)
    coupler.clear_proxy_twist_override(0)
    coupler.sync_rigid_pose()
    assert torch.allclose(
        ipc.arrays["affine_targets"][:, 0],
        torch.eye(4, dtype=torch.float64).expand(2, 4, 4),
    )
    assert torch.allclose(
        ipc.arrays["affine_target_twists"][:, 0],
        ipc.arrays["affine_target_twists"][:, 1],
    )
    _raises(IndexError, lambda: coupler.set_proxy_twist_override(-1, override))
    _raises(IndexError, lambda: coupler.clear_proxy_twist_override(99))
    _raises(
        IndexError,
        lambda: coupler.set_proxy_transform_override(99, transform_override),
    )
    _raises(IndexError, lambda: coupler.clear_proxy_transform_override(-1))
    _raises(
        ValueError,
        lambda: coupler.set_proxy_twist_override(0, torch.zeros(2, 5)),
    )
    _raises(
        ValueError,
        lambda: coupler.set_proxy_transform_override(0, torch.zeros(2, 3, 4)),
    )


def test_solver_coupled_proxy_stress_guard_promotes_x1_to_x2() -> None:
    artifact = _artifact()
    rigid = _FakeNewtonRigidSolver(artifact, 2)
    ipc = _FakeAdaptiveIpcSolver(artifact, 2)
    ipc.report_stressed = True
    coupler = SolverCoupledProxy(
        rigid,
        ipc,
        artifact.coupled_bodies,
        coupling_iterations=1,
        relaxation_mode="fixed",
        capture_graphs=False,
        convergence_policy=MuJoCoIpcConvergencePolicy(enabled=True),
    )

    coupler.step()
    assert coupler.convergence_guard_diagnostics["guarded"] is True
    assert coupler.rollback_enabled is True
    assert coupler.last_coupling_iterations == 1

    coupler.step()
    guard = coupler.convergence_guard_diagnostics
    assert guard["guarded_step_count"] == 1
    assert coupler.last_coupling_iterations == 2
    assert ipc.capture_count == 2
    assert ipc.rewind_count == 1
    assert ipc.commit_count == 2
    assert ipc.runtime_options_calls[0]["strict_convergence"] is True
    assert ipc.runtime_options_calls[-2] == {
        "newton_max_iterations": 64,
        "line_search_max_iterations": 16,
        "linear_system_tolerance_rate": 2.5e-4,
        "strict_convergence": True,
    }
    assert ipc.runtime_options_calls[-1] == ipc.runtime_options_calls[0]


def test_solver_coupled_proxy_strict_failure_rewinds_and_retries_once() -> None:
    artifact = _artifact()
    rigid = _FakeNewtonRigidSolver(artifact, 2)
    ipc = _FakeAdaptiveIpcSolver(artifact, 2)
    policy = MuJoCoIpcConvergencePolicy(enabled=True)
    coupler = SolverCoupledProxy(
        rigid,
        ipc,
        artifact.coupled_bodies,
        coupling_iterations=1,
        relaxation_mode="fixed",
        capture_graphs=False,
        convergence_policy=policy,
    )
    ipc.failures_remaining = 1

    coupler.step()

    assert coupler.phase == "Idle"
    assert rigid.step_count == 1
    assert ipc.step_count == 1
    assert ipc.capture_count == 1
    assert ipc.rewind_count == 2
    assert ipc.commit_count == 1
    assert coupler.last_coupling_iterations == 2
    guard = coupler.convergence_guard_diagnostics
    assert guard["solver_retry_count"] == 1
    assert guard["solver_restore_count"] == 1
    assert guard["strict_failure_count"] == 1
    assert "strict Newton failure" in guard["last_retry_reason"]
    assert ipc.runtime_options_calls[-2] == {
        "newton_max_iterations": policy.fallback_newton_max_iterations,
        "line_search_max_iterations": policy.fallback_line_search_max_iterations,
        "linear_system_tolerance_rate": (
            policy.fallback_linear_system_tolerance_rate
        ),
        "strict_convergence": True,
    }
    assert ipc.runtime_options_calls[-1] == ipc.runtime_options_calls[0]


def test_solver_coupled_proxy_x2_failure_rewinds_without_adaptive_policy() -> None:
    artifact = _artifact()
    rigid = _FakeNewtonRigidSolver(artifact, 2)
    ipc = _FakeAdaptiveIpcSolver(artifact, 2)
    coupler = SolverCoupledProxy(
        rigid,
        ipc,
        artifact.coupled_bodies,
        coupling_iterations=2,
        relaxation_mode="aitken",
        capture_graphs=False,
    )
    ipc.failures_remaining = 1

    error = _raises(RuntimeError, coupler.step)

    assert "strict Newton failure" in str(error)
    assert coupler.phase == "Idle"
    assert rigid.step_count == 0
    assert ipc.step_count == 0
    assert ipc.capture_count == 1
    assert ipc.rewind_count == 1
    assert ipc.commit_count == 1


def test_step_failure_releases_owned_wrench_and_full_reset_recovers() -> None:
    artifact = _artifact()
    rigid = _FakeRigidSolver(artifact, 2)
    ipc = _FakeIpcSolver(artifact, 2)
    provider = MuJoCoIpcProvider(
        artifact,
        config=MuJoCoIpcConfig(
            num_envs=2,
            device="cpu",
            environments_per_shard=2,
            coupling_iterations=1,
            capture_mujoco_graphs=False,
        ),
        rigid_solver=rigid,
        ipc_solver=ipc,
    )
    rigid.arrays["xfrc_applied"][..., 0] = 7.0
    rigid.fail_next_step = True
    _raises(RuntimeError, lambda: provider.step())
    assert torch.allclose(
        rigid.arrays["xfrc_applied"][..., 0],
        torch.full_like(rigid.arrays["xfrc_applied"][..., 0], 7.0),
    )
    assert torch.count_nonzero(rigid.arrays["xfrc_applied"][..., 1:]) == 0
    assert provider.diagnostics["faulted"] is True
    assert provider.diagnostics["coupler_phase"] == "Faulted"
    _raises(RuntimeError, lambda: provider.step())

    ipc.fail_next_reset = True
    _raises(RuntimeError, lambda: provider.reset(torch.ones(2, dtype=torch.bool)))
    assert provider.diagnostics["faulted"] is True
    provider.reset(torch.ones(2, dtype=torch.bool))
    assert provider.diagnostics["faulted"] is False
    assert provider.diagnostics["coupler_phase"] == "Idle"
    provider.step()
    provider.close()


def test_mujoco_ipc_pose_error_feedback_uses_proxy_displacement() -> None:
    artifact = _artifact()
    rigid = _FakeRigidSolver(artifact, 2)
    ipc = _FakePoseErrorIpcSolver(artifact, 2)
    provider = MuJoCoIpcProvider(
        artifact,
        config=MuJoCoIpcConfig(
            num_envs=2,
            device="cpu",
            environments_per_shard=2,
            coupling_iterations=1,
            capture_mujoco_graphs=False,
        ),
        rigid_solver=rigid,
        ipc_solver=ipc,
    )

    provider.step()

    # mass / dt^2 * displacement = 2 / 0.01^2 * 0.001 = 20 N.
    assert torch.allclose(
        rigid.arrays["xfrc_applied"][:, 1, 0],
        torch.full_like(rigid.arrays["xfrc_applied"][:, 1, 0], 20.0),
    )
    assert torch.count_nonzero(rigid.arrays["xfrc_applied"][:, 0]) == 0
    assert torch.count_nonzero(rigid.arrays["xfrc_applied"][:, 1, 1:]) == 0
    assert provider.diagnostics["feedback_source"] == "proxy_constraint"
    provider.close()


def test_mujoco_ipc_config_requires_matching_solver_substeps() -> None:
    config = MuJoCoIpcConfig(rigid_substeps=2, ipc_substeps=2)
    assert config.rigid_substeps == 2
    assert config.ipc_substeps == 2
    _raises(
        ValueError,
        lambda: MuJoCoIpcConfig(rigid_substeps=2, ipc_substeps=3),
    )
    _raises(ValueError, lambda: MuJoCoIpcConfig(rigid_substeps=0))
    _raises(ValueError, lambda: MuJoCoIpcConfig(ipc_substeps=True))
    _raises(TypeError, lambda: MuJoCoIpcConfig(ipc_substeps=1.5))
    _raises(TypeError, lambda: MuJoCoIpcConfig(require_full_reset=False))


def test_solver_coupled_proxy_config_defaults() -> None:
    config = MuJoCoIpcConfig()
    assert config.coupling_iterations == 2
    assert config.relaxation_mode == "aitken"
    assert config.relaxation_factor == 1.0
    assert config.relaxation_min == 0.1
    assert config.relaxation_max == 1.0
    assert config.capture_coupler_graphs
    assert not MuJoCoIpcConfig(capture_coupler_graphs=False).capture_coupler_graphs
    assert MuJoCoIpcConfig(coupling_iterations=1).relaxation_mode == "fixed"
    _raises(
        ValueError,
        lambda: MuJoCoIpcConfig(relaxation_factor=0.05),
    )
    _raises(
        ValueError,
        lambda: MuJoCoIpcConfig(relaxation_mode="unknown"),
    )


def test_solver_coupled_proxy_rewinds_each_iteration_and_transfers_origin_twist() -> None:
    artifact = _artifact()
    rigid = _FakeNewtonRigidSolver(artifact, 2)
    ipc = _FakeNewtonIpcSolver(artifact, 2)
    actions = torch.full((2, 1), 0.25)
    provider = MuJoCoIpcProvider(
        artifact,
        config=MuJoCoIpcConfig(
            num_envs=2,
            device="cpu",
            environments_per_shard=2,
            coupling_iterations=3,
            relaxation_mode="aitken",
            capture_mujoco_graphs=False,
        ),
        rigid_solver=rigid,
        ipc_solver=ipc,
    )
    rigid.arrays["xfrc_applied"][:, 1, 1] = 7.0

    provider.step(actions)

    assert rigid.step_nsteps == [1, 1, 1]
    assert ipc.step_nsteps == [1, 1, 1]
    assert rigid.step_count == 1
    assert ipc.step_count == 1
    assert ipc.capture_count == 1
    assert ipc.rewind_count == 2
    assert ipc.commit_count == 1
    assert torch.equal(rigid.last_actions, actions)
    expected_twist = torch.tensor(
        [3.0, 0.0, 0.0, 0.0, 0.0, 2.0], dtype=torch.float64
    )
    assert torch.allclose(
        ipc.arrays["affine_target_twists"],
        expected_twist.expand_as(ipc.arrays["affine_target_twists"]),
    )
    assert torch.count_nonzero(rigid.arrays["xfrc_applied"][:, 0]) == 0
    assert torch.allclose(
        rigid.arrays["xfrc_applied"][:, 1, 0],
        torch.full((2,), 2.0 / 3.0),
        atol=1.0e-5,
        rtol=0.0,
    )
    assert torch.allclose(
        rigid.arrays["xfrc_applied"][:, 1, 1],
        torch.full((2,), 7.0),
    )
    assert provider.diagnostics["actual_coupling_iterations"] == 3
    assert provider.diagnostics["interface_residual"] < 1.0e-5
    assert (
        provider.diagnostics["interface_residual_l2"]
        >= provider.diagnostics["interface_residual"]
    )
    assert abs(provider.diagnostics["aitken_coefficient"] - 2.0 / 3.0) < 1.0e-5
    assert provider.diagnostics["proxy_count"] == 2
    provider.close()


def test_solver_coupled_proxy_refreshes_kinematics_after_rigid_step() -> None:
    artifact = _artifact()

    class _FakeDelayedKinematicsRigidSolver(_FakeNewtonRigidSolver):
        """Mimics MuJoCo Warp step(): advances qpos/qvel without refreshing xpos/cvel."""

        def __init__(self, compiled_artifact, num_envs: int) -> None:
            super().__init__(compiled_artifact, num_envs)
            self.refresh_kinematics_count = 0

        def _update_derived_state(self) -> None:
            position = self._arrays["qpos"][:, 0]
            velocity = self._arrays["qvel"][:, 0]
            self._arrays["xpos"][..., 0].copy_(position[:, None])
            self._arrays["xipos"].copy_(self._arrays["xpos"])
            self._arrays["subtree_com"].copy_(self._arrays["xpos"])
            self._arrays["subtree_com"][..., 1].add_(1.0)
            self._arrays["cvel"].zero_()
            self._arrays["cvel"][..., 2] = 2.0
            self._arrays["cvel"][..., 3].copy_(velocity[:, None])

        def step(self, actions=None, *, nsteps=1):
            _FakeRigidSolver.step(self, actions, nsteps=nsteps)
            force = self._arrays["xfrc_applied"][:, 1, 0]
            self._arrays["qpos"][:, 0].add_(
                (1.0 + force) * self.fixed_time_step
            )
            self._arrays["qvel"][:, 0].copy_(1.0 + force)
            # Intentionally do NOT call _update_derived_state() here; xpos/cvel
            # remain at t_k until refresh_kinematics() is invoked.
            return self._arrays

        def refresh_kinematics(self):
            self.refresh_kinematics_count += 1
            self._update_derived_state()
            return self._arrays

    class _RecordingNewtonIpcSolver(_FakeNewtonIpcSolver):
        def __init__(self, compiled_artifact, num_envs: int) -> None:
            super().__init__(compiled_artifact, num_envs)
            self.observed_target_x: list[float] = []
            self.observed_twist_vx: list[float] = []

        def step(self, *, nsteps=1):
            self.observed_target_x.append(
                float(self._arrays["affine_targets"][0, 1, 0, 3].item())
            )
            self.observed_twist_vx.append(
                float(self._arrays["affine_target_twists"][0, 1, 0].item())
            )
            return super().step(nsteps=nsteps)

    # 1) coupling_iterations=3: refresh_kinematics() is called after every rigid
    #    advance so it=0 sees t_{k+1} and it=1 sees the reaction-shifted pose.
    rigid = _FakeDelayedKinematicsRigidSolver(artifact, 2)
    ipc = _RecordingNewtonIpcSolver(artifact, 2)
    provider = MuJoCoIpcProvider(
        artifact,
        config=MuJoCoIpcConfig(
            num_envs=2,
            device="cpu",
            environments_per_shard=2,
            coupling_iterations=3,
            relaxation_mode="aitken",
            capture_mujoco_graphs=False,
        ),
        rigid_solver=rigid,
        ipc_solver=ipc,
    )
    try:
        provider.step()
        assert rigid.refresh_kinematics_count == 3
        assert "rigid_kinematics" in provider.diagnostics["phase_latency_ms"]
        # it=0 receives t_{k+1} = 0.01 (not stale t_k = 0.0).
        assert abs(ipc.observed_target_x[0] - 0.01) < 1.0e-6
        # Reaction at it=0 is 1 - 50 * 0.01 = 0.5; default relaxation_factor=1.0
        # applies xfrc = 0.5 on it=1 -> x = (1 + 0.5) * 0.01 = 0.015.
        assert abs(ipc.observed_target_x[1] - 0.015) < 1.0e-6
        assert ipc.observed_target_x[1] != ipc.observed_target_x[0]
        assert ipc.observed_twist_vx[1] != ipc.observed_twist_vx[0]
        # Exact fixed point: f = 1 - 50 * 0.01 * (1 + f) => f = 1/3.
        assert torch.allclose(
            rigid.arrays["xfrc_applied"][:, 1, 0],
            torch.full((2,), 1.0 / 3.0),
            atol=1.0e-5,
            rtol=0.0,
        )
        assert provider.diagnostics["interface_residual"] < 1.0e-5
    finally:
        provider.close()

    # 2) coupling_iterations=1: refresh_kinematics() still refreshes t_{k+1}.
    rigid_x1 = _FakeDelayedKinematicsRigidSolver(artifact, 2)
    ipc_x1 = _RecordingNewtonIpcSolver(artifact, 2)
    provider_x1 = MuJoCoIpcProvider(
        artifact,
        config=MuJoCoIpcConfig(
            num_envs=2,
            device="cpu",
            environments_per_shard=2,
            coupling_iterations=1,
            capture_mujoco_graphs=False,
        ),
        rigid_solver=rigid_x1,
        ipc_solver=ipc_x1,
    )
    try:
        provider_x1.step()
        assert rigid_x1.refresh_kinematics_count == 1
        assert abs(ipc_x1.observed_target_x[0] - 0.01) < 1.0e-6
    finally:
        provider_x1.close()


def test_solver_coupled_proxy_residual_does_not_increase_with_more_iterations() -> None:
    artifact = _artifact()
    residuals = []
    for coupling_iterations in (1, 2, 4):
        rigid = _FakeNewtonRigidSolver(artifact, 2)
        ipc = _FakeNewtonIpcSolver(artifact, 2)
        provider = MuJoCoIpcProvider(
            artifact,
            config=MuJoCoIpcConfig(
                num_envs=2,
                device="cpu",
                environments_per_shard=2,
                coupling_iterations=coupling_iterations,
                relaxation_mode="aitken",
                capture_mujoco_graphs=False,
            ),
            rigid_solver=rigid,
            ipc_solver=ipc,
        )
        provider.step()
        residuals.append(provider.diagnostics["interface_residual"])
        assert rigid.step_count == 1
        assert ipc.step_count == 1
        provider.close()

    assert residuals[1] <= residuals[0]
    assert residuals[2] <= residuals[1]


def test_solver_coupled_proxy_no_gravity_impulse_balance_is_below_one_percent() -> None:
    artifact = _artifact()
    rigid = _FakeImpulseRigidSolver(artifact, 2)
    ipc = _FakeImpulseIpcSolver(artifact, 2)
    provider = MuJoCoIpcProvider(
        artifact,
        config=MuJoCoIpcConfig(
            num_envs=2,
            device="cpu",
            environments_per_shard=2,
            coupling_iterations=4,
            relaxation_mode="aitken",
            capture_mujoco_graphs=False,
        ),
        rigid_solver=rigid,
        ipc_solver=ipc,
    )

    provider.step()

    rigid_impulse = rigid.arrays["qvel"][:, 0]
    deformable_impulse = ipc.arrays["velocities"][..., 0].sum(dim=1)
    imbalance = (rigid_impulse + deformable_impulse).abs() / torch.maximum(
        rigid_impulse.abs(), deformable_impulse.abs()
    ).clamp_min(torch.finfo(rigid_impulse.dtype).eps)
    assert imbalance.max().item() < 0.01
    assert rigid.step_count == 1
    assert ipc.step_count == 1
    provider.close()


def test_aitken_relaxation_is_per_body_bounded_and_masks_one_way() -> None:
    artifact = _artifact()
    rigid = _FakeNewtonRigidSolver(artifact, 2)
    ipc = _FakeNewtonIpcSolver(artifact, 2)
    coupler = SolverCoupledProxy(
        rigid,
        ipc,
        artifact.coupled_bodies,
        coupling_iterations=2,
        relaxation_mode="aitken",
        relaxation_factor=0.5,
        relaxation_min=0.1,
        relaxation_max=0.8,
    )
    coupler._previous_residual.zero_()
    coupler._previous_residual[..., 0] = 1.0
    coupler._aitken_factors.fill_(0.5)
    coupler._iteration_guess.zero_()
    coupler._iteration_feedback.zero_()
    coupler._iteration_feedback[..., 0] = 0.9
    coupler._update_relaxed_wrench(1)
    assert torch.allclose(
        coupler._aitken_factors,
        torch.full_like(coupler._aitken_factors, 0.8),
    )
    assert torch.count_nonzero(coupler._next_wrenches[:, 0]) == 0

    coupler._previous_residual.zero_()
    coupler._previous_residual[..., 0] = 1.0
    coupler._aitken_factors.fill_(0.5)
    coupler._iteration_feedback.zero_()
    coupler._iteration_feedback[..., 0] = -100.0
    coupler._update_relaxed_wrench(1)
    assert torch.allclose(
        coupler._aitken_factors,
        torch.full_like(coupler._aitken_factors, 0.1),
    )

    coupler._relaxation_mode = "fixed"
    coupler._relaxation_factor = 0.25
    coupler._iteration_guess.zero_()
    coupler._iteration_feedback.zero_()
    coupler._iteration_feedback[..., 0] = 4.0
    coupler._update_relaxed_wrench(3)
    assert torch.allclose(
        coupler._next_wrenches[:, 1, 0],
        torch.ones_like(coupler._next_wrenches[:, 1, 0]),
    )
    assert torch.count_nonzero(coupler._next_wrenches[:, 0]) == 0


def test_newton_checkpoint_failure_faults_until_full_reset() -> None:
    artifact = _artifact()
    rigid = _FakeNewtonRigidSolver(artifact, 2)
    ipc = _FakeNewtonIpcSolver(artifact, 2)
    provider = MuJoCoIpcProvider(
        artifact,
        config=MuJoCoIpcConfig(
            num_envs=2,
            device="cpu",
            environments_per_shard=2,
            coupling_iterations=2,
            capture_mujoco_graphs=False,
        ),
        rigid_solver=rigid,
        ipc_solver=ipc,
    )
    ipc.fail_next_rewind = True
    _raises(RuntimeError, lambda: provider.step())
    assert provider.diagnostics["faulted"] is True
    assert provider.diagnostics["coupler_phase"] == "Faulted"
    _raises(RuntimeError, lambda: provider.step())
    provider.reset(torch.ones(2, dtype=torch.bool))
    assert provider.diagnostics["faulted"] is False
    provider.step()
    provider.close()


def test_composite_supports_explicit_solver_subcycling() -> None:
    artifact = _artifact()
    rigid = _FakeRigidSolver(artifact, 4)
    ipc = _FakeIpcSolver(artifact, 4)
    provider = MuJoCoIpcProvider(
        artifact,
        config=MuJoCoIpcConfig(
            num_envs=4,
            device="cpu",
            environments_per_shard=2,
            rigid_substeps=2,
            ipc_substeps=2,
            coupling_iterations=1,
        ),
        rigid_solver=rigid,
        ipc_solver=ipc,
    )

    provider.step()

    assert provider.fixed_time_step == 0.02
    assert rigid.step_nsteps == [1, 1]
    assert ipc.step_nsteps == [1, 1]
    assert provider.capabilities.exact_contact_wrench is True
    assert provider.capabilities.sensor_batch is True
    assert provider.capabilities.solver_substeps is True
    assert provider.capabilities.runtime_checkpoint is False
    assert provider.capabilities.reset_scope == "full_batch_only"
    assert provider.diagnostics["coupling_solver"] == "SolverCoupledProxy"
    assert provider.diagnostics["rollback_enabled"] is False
    assert provider.diagnostics["rigid_substeps"] == 2
    assert provider.diagnostics["ipc_substeps"] == 2
    provider.close()


def test_composite_rejects_time_step_and_layout_mismatch() -> None:
    artifact = _artifact()
    rigid = _FakeRigidSolver(artifact, 4)
    ipc = _FakeIpcSolver(artifact, 4)
    ipc.fixed_time_step = 0.02
    config = MuJoCoIpcConfig(
        num_envs=4, device="cpu", environments_per_shard=2
    )
    error = _raises(
        ValueError,
        lambda: MuJoCoIpcProvider(
            artifact, config=config, rigid_solver=rigid, ipc_solver=ipc
        ),
    )
    assert "same macro fixed time step" in str(error)
    assert rigid.closed and ipc.closed

    rigid = _FakeRigidSolver(artifact, 4)
    ipc = _FakeIpcSolver(artifact, 4)
    ipc.shard_count = 1
    error = _raises(
        ValueError,
        lambda: MuJoCoIpcProvider(
            artifact, config=config, rigid_solver=rigid, ipc_solver=ipc
        ),
    )
    assert "shard layout" in str(error)
    assert rigid.closed and ipc.closed


def test_stage_profile_keeps_every_attempt_including_failed_solve():
    import pytest
    coupler = object.__new__(SolverCoupledProxy)
    coupler._torch = None
    coupler._profile_stages = True
    coupler._stage_profiles = []
    coupler._phase_latency_ms = {}
    coupler.ipc_solver = SimpleNamespace(diagnostics={
        "last_stage_profile_json": '{"name":"solve","duration":0.002}'})
    assert coupler._timed("ipc_advance", lambda: 123) == 123
    def fail():
        raise RuntimeError("strict Newton limit")
    with pytest.raises(RuntimeError, match="strict Newton limit"):
        coupler._timed("ipc_advance", fail)
    assert len(coupler._stage_profiles) == 2
    assert coupler._phase_latency_ms["ipc_advance"] >= 0.
    coupler.ipc_solver.diagnostics["last_stage_profile_json"] = "damaged"
    with pytest.raises(RuntimeError, match="strict Newton limit"):
        coupler._timed("ipc_advance", fail)
    assert "error" in coupler._stage_profiles[-1]


def test_stage_profiling_off_does_not_read_native_diagnostics():
    coupler = object.__new__(SolverCoupledProxy)
    coupler._torch = None
    coupler._profile_stages = False
    coupler._stage_profiles = []
    coupler._phase_latency_ms = {}
    class Solver:
        @property
        def diagnostics(self):
            raise AssertionError("disabled profiling read SDK diagnostics")
    coupler.ipc_solver = Solver()
    coupler._timed("ipc_advance", lambda: None)
    assert coupler._stage_profiles == []


def test_solver_coupled_proxy_preserves_last_failure_libuipc_across_fatal_rollback() -> None:
    artifact = _artifact()
    rigid = _FakeNewtonRigidSolver(artifact, 4)

    class _ShardFailIpc(_FakeAdaptiveIpcSolver):
        def __init__(self) -> None:
            super().__init__(artifact, 4)
            self._solver_diagnostics.update(
                {
                    "valid": True,
                    "recovered": False,
                    "failing_shard_index": None,
                    "solver_failure_message": "",
                }
            )

        def step(self, *, nsteps=1):
            if self.failures_remaining:
                self.failures_remaining -= 1
                self._solver_diagnostics.update(
                    {
                        "valid": False,
                        "recovered": False,
                        "solver_failure": 2,
                        "failing_shard_index": 1,
                        "solver_failure_message": "NewtonLimit on shard 1",
                        "newton_iterations": 48,
                        "line_search_iterations_max": 4,
                        "minimum_step_length": 1.0e-4,
                    }
                )
                raise RuntimeError("libuipc batch world became invalid while stepping")
            return super().step(nsteps=nsteps)

        def rewind_checkpoint(self):
            result = super().rewind_checkpoint()
            self._solver_diagnostics.update(
                {
                    "valid": True,
                    "recovered": True,
                    "solver_failure": 0,
                    "failing_shard_index": None,
                    "solver_failure_message": "",
                    "newton_iterations": 0,
                    "line_search_iterations_max": 0,
                    "minimum_step_length": 1.0,
                }
            )
            return result

    ipc = _ShardFailIpc()
    provider = MuJoCoIpcProvider(
        artifact,
        config=MuJoCoIpcConfig(
            num_envs=4,
            device="cpu",
            environments_per_shard=2,
            coupling_iterations=2,
            capture_mujoco_graphs=False,
            capture_coupler_graphs=False,
        ),
        rigid_solver=rigid,
        ipc_solver=ipc,
    )
    provider.step()
    ipc.failures_remaining = 1

    results = provider.advance_microstep(provider.fixed_time_step)
    assert all(not item.completed and item.state_valid for item in results)
    assert all(item.failure_stage == "StepIpc" for item in results)

    diagnostics = provider.diagnostics
    assert diagnostics["faulted"] is True
    assert diagnostics["libuipc"]["valid"] is True
    assert diagnostics["libuipc"]["recovered"] is True
    assert diagnostics["libuipc"]["solver_failure"] == 0
    assert diagnostics["libuipc"]["failing_shard_index"] is None
    assert diagnostics["last_failure_libuipc"]["valid"] is False
    assert diagnostics["last_failure_libuipc"]["solver_failure"] == 2
    assert diagnostics["last_failure_libuipc"]["failing_shard_index"] == 1
    assert diagnostics["last_failure_libuipc"]["solver_failure_message"] == "NewtonLimit on shard 1"
    assert diagnostics["last_rollback_error"] == ""

    provider.reset(torch.ones(4, dtype=torch.bool))
    assert provider.diagnostics["faulted"] is False
    assert provider.diagnostics["last_failure_libuipc"] == {}
    assert provider.diagnostics["last_rollback_error"] == ""
    provider.close()


def test_solver_coupled_proxy_does_not_mask_primary_error_when_cleanup_fails() -> None:
    artifact = _artifact()

    for cleanup_mode in ("rewind", "commit", "restore_options"):
        rigid = _FakeNewtonRigidSolver(artifact, 4)

        class _CleanupFailIpc(_FakeAdaptiveIpcSolver):
            def __init__(self, mode: str) -> None:
                super().__init__(artifact, 4)
                self._mode = mode
                self.failures_remaining = 2 if mode == "restore_options" else 1
                self._options_calls = 0

            def step(self, *, nsteps=1):
                if self.failures_remaining:
                    self.failures_remaining -= 1
                    self._solver_diagnostics.update(
                        {
                            "valid": False,
                            "solver_failure": 2,
                            "failing_shard_index": 1,
                            "solver_failure_message": "primary solver failure",
                        }
                    )
                    raise RuntimeError("primary solver failure")
                return super().step(nsteps=nsteps)

            def rewind_checkpoint(self):
                if self._mode == "rewind":
                    raise RuntimeError("secondary rewind failure")
                return super().rewind_checkpoint()

            def commit_checkpoint(self):
                if self._mode == "commit":
                    raise RuntimeError("secondary commit failure")
                return super().commit_checkpoint()

            def set_runtime_solver_options(self, **kwargs):
                self._options_calls += 1
                # Call 1 is __init__ base options, call 2 is fallback, call 3 is finally restore.
                if self._mode == "restore_options" and self._options_calls == 3:
                    raise RuntimeError("secondary options restore failure")
                return super().set_runtime_solver_options(**kwargs)

        ipc = _CleanupFailIpc(cleanup_mode)
        policy = (
            MuJoCoIpcConvergencePolicy(enabled=True, max_retries=1)
            if cleanup_mode == "restore_options"
            else MuJoCoIpcConvergencePolicy(enabled=False)
        )
        provider = MuJoCoIpcProvider(
            artifact,
            config=MuJoCoIpcConfig(
                num_envs=4,
                device="cpu",
                environments_per_shard=2,
                coupling_iterations=2,
                convergence_policy=policy,
                capture_mujoco_graphs=False,
                capture_coupler_graphs=False,
            ),
            rigid_solver=rigid,
            ipc_solver=ipc,
        )
        results = provider.advance_microstep(provider.fixed_time_step)
        assert all(not item.completed and not item.state_valid for item in results)
        assert all("primary solver failure" in item.error for item in results)
        assert all("rollback error" in item.error for item in results)
        diagnostics = provider.diagnostics
        assert diagnostics["last_failure_libuipc"]["failing_shard_index"] == 1
        assert diagnostics["last_failure_libuipc"]["solver_failure"] == 2
        assert diagnostics["last_rollback_error"]
        assert provider.coupler.phase == "Faulted"
        provider.close()


def test_solver_coupled_proxy_retry_setup_failures_preserve_primary_error() -> None:
    artifact = _artifact()

    for setup_mode in (
        "retry_rewind",
        "fallback_options_clean_commit",
        "fallback_options_split_commit_fail",
    ):
        rigid = _FakeNewtonRigidSolver(artifact, 4)

        class _RetrySetupFailIpc(_FakeAdaptiveIpcSolver):
            def __init__(self, mode: str) -> None:
                super().__init__(artifact, 4)
                self._mode = mode
                self.failures_remaining = 1
                self._options_calls = 0
                self._solver_diagnostics.update(
                    {
                        "valid": True,
                        "recovered": False,
                        "failing_shard_index": None,
                        "solver_failure_message": "",
                    }
                )

            def step(self, *, nsteps=1):
                if self.failures_remaining:
                    self.failures_remaining -= 1
                    self._solver_diagnostics.update(
                        {
                            "valid": False,
                            "recovered": False,
                            "solver_failure": 2,
                            "failing_shard_index": 1,
                            "solver_failure_message": "primary solver failure",
                            "newton_iterations": 48,
                        }
                    )
                    raise RuntimeError("primary solver failure")
                return super().step(nsteps=nsteps)

            def rewind_checkpoint(self):
                if self._mode == "retry_rewind":
                    raise RuntimeError("secondary rewind failure")
                result = super().rewind_checkpoint()
                # Mirror libuipc do_apply_recover() cleaning live diagnostics.
                self._solver_diagnostics.update(
                    {
                        "valid": True,
                        "recovered": True,
                        "solver_failure": 0,
                        "failing_shard_index": None,
                        "solver_failure_message": "",
                        "newton_iterations": 0,
                    }
                )
                return result

            def set_runtime_solver_options(self, **kwargs):
                self._options_calls += 1
                # Call 1 is __init__ base options, call 2 is retry fallback options.
                if (
                    self._mode
                    in (
                        "fallback_options_clean_commit",
                        "fallback_options_split_commit_fail",
                    )
                    and self._options_calls == 2
                ):
                    if self._mode == "fallback_options_split_commit_fail":
                        self._solver_diagnostics["valid"] = False
                    raise RuntimeError("fallback options failure")
                return super().set_runtime_solver_options(**kwargs)

            def commit_checkpoint(self):
                if self._mode == "fallback_options_split_commit_fail":
                    raise RuntimeError("commit blocked by split options")
                return super().commit_checkpoint()

        ipc = _RetrySetupFailIpc(setup_mode)
        provider = MuJoCoIpcProvider(
            artifact,
            config=MuJoCoIpcConfig(
                num_envs=4,
                device="cpu",
                environments_per_shard=2,
                coupling_iterations=2,
                convergence_policy=MuJoCoIpcConvergencePolicy(
                    enabled=True, max_retries=1
                ),
                capture_mujoco_graphs=False,
                capture_coupler_graphs=False,
            ),
            rigid_solver=rigid,
            ipc_solver=ipc,
        )

        results = provider.advance_microstep(provider.fixed_time_step)
        assert all(not item.completed and not item.state_valid for item in results)
        assert all(item.failure_stage == "StepIpc" for item in results)
        assert all("primary solver failure" in item.error for item in results)
        assert all("rollback error:" in item.error for item in results)

        diagnostics = provider.diagnostics
        assert diagnostics["faulted"] is True
        assert diagnostics["fault_reason"] == "primary solver failure"
        assert diagnostics["coupler_phase"] == "Faulted"
        assert provider.coupler.phase == "Faulted"
        assert diagnostics["last_failure_libuipc"]["valid"] is False
        assert diagnostics["last_failure_libuipc"]["solver_failure"] == 2
        assert diagnostics["last_failure_libuipc"]["failing_shard_index"] == 1
        assert (
            diagnostics["last_failure_libuipc"]["solver_failure_message"]
            == "primary solver failure"
        )
        guard = diagnostics["convergence_guard"]
        assert guard["strict_failure_count"] == 1
        assert guard["solver_retry_count"] == 0

        if setup_mode == "retry_rewind":
            assert (
                diagnostics["last_rollback_error"]
                == "retry rewind failed: secondary rewind failure"
            )
            assert ipc.rewind_count == 0
            assert ipc.commit_count == 0
            assert guard["solver_restore_count"] == 0
        elif setup_mode == "fallback_options_clean_commit":
            assert (
                diagnostics["last_rollback_error"]
                == "retry fallback options failed: fallback options failure"
            )
            assert diagnostics["libuipc"]["valid"] is True
            assert diagnostics["libuipc"]["recovered"] is True
            assert diagnostics["libuipc"]["solver_failure"] == 0
            assert ipc.rewind_count == 1
            assert ipc.commit_count == 1
            assert guard["solver_restore_count"] == 1
        else:
            assert (
                "retry fallback options failed: fallback options failure"
                in diagnostics["last_rollback_error"]
            )
            assert (
                "commit_checkpoint failed: commit blocked by split options"
                in diagnostics["last_rollback_error"]
            )
            assert ipc.rewind_count == 1
            assert ipc.commit_count == 0
            assert guard["solver_restore_count"] == 1

        provider.close()

    # Also verify direct coupler.step() raises the primary StepIpc exception
    # directly (not the secondary rewind error).
    rigid = _FakeNewtonRigidSolver(artifact, 4)
    ipc = _FakeAdaptiveIpcSolver(artifact, 4)
    ipc.failures_remaining = 1

    def _fail_rewind() -> None:
        raise RuntimeError("secondary rewind failure")

    ipc.rewind_checkpoint = _fail_rewind  # type: ignore[method-assign]
    coupler = SolverCoupledProxy(
        rigid,
        ipc,
        artifact.coupled_bodies,
        coupling_iterations=2,
        relaxation_mode="aitken",
        capture_graphs=False,
        convergence_policy=MuJoCoIpcConvergencePolicy(
            enabled=True, max_retries=1
        ),
    )
    error = _raises(RuntimeError, coupler.step)
    assert "strict Newton failure" in str(error)
    assert coupler.phase == "Faulted"
    assert coupler._last_failure_stage == "StepIpc"
    assert coupler._last_rollback_succeeded is False
    assert coupler.last_rollback_error == "retry rewind failed: secondary rewind failure"
    assert coupler.last_failure_diagnostics["solver_failure"] == 2


def test_libuipc_batch_solver_syncs_contact_frame_and_checkpoint_on_rewind() -> None:
    artifact = _artifact().ipc

    class _FakeNativeSession:
        def __init__(self) -> None:
            self.frame = 0
            self.checkpoint_frame = None
            self.contact_frame = 0
            self.fail_rewind = False

        def bind_device_buffers(self, _buffers):
            return None

        def set_execution_context(self, _stream):
            return None

        def step(self, nsteps):
            self.frame += nsteps

        def capture_checkpoint(self):
            self.checkpoint_frame = self.frame

        def rewind_checkpoint(self):
            if self.fail_rewind:
                self.checkpoint_frame = None
                raise RuntimeError("partial shard rewind failure")
            self.frame = self.checkpoint_frame
            self.contact_frame = self.frame

        def commit_checkpoint(self):
            self.checkpoint_frame = None

        def set_output_flags(self, _flags):
            return None

        def close(self):
            return None

        @property
        def diagnostics(self):
            return {
                "frame": self.frame,
                "shard_count": 2,
                "environment_count": 4,
                "deformable_body_count_per_environment": len(artifact.deformable_bodies),
                "deformable_vertex_count_per_environment": sum(
                    int(body["vertex_count"]) for body in artifact.deformable_bodies
                ),
                "affine_body_count_per_environment": len(artifact.couplings),
                "checkpoint_active": self.checkpoint_frame is not None,
                "deformable_contact_force_frame": self.contact_frame,
                "valid": not self.fail_rewind,
            }

    native = _FakeNativeSession()
    solver = LibuipcBatchSolver(
        artifact,
        num_envs=4,
        device="cpu",
        config=LibuipcBatchConfig(
            environments_per_shard=2,
            export_deformable_contact_forces=False,
        ),
        _session=native,
    )
    solver.step()
    solver.step()
    assert solver.frame == 2
    assert solver._deformable_contact_force_frame == 0
    solver.capture_checkpoint()
    solver.step()
    solver.rewind_checkpoint()
    assert solver.frame == 2
    assert solver._deformable_contact_force_frame == 2
    assert solver.diagnostics["deformable_contact_force_frame"] == 2

    native.fail_rewind = True
    _raises(RuntimeError, solver.rewind_checkpoint)
    assert solver._checkpoint_frame is None
    assert solver.diagnostics["checkpoint_active"] is False
    solver.close()


class _FakeV8NativeSession:
    """ABI v8-shaped in-memory native batch session for CPU contract tests."""

    def __init__(
        self,
        artifact,
        *,
        num_envs: int,
        environments_per_shard: int,
        export_deformable_contact_forces: bool = True,
    ) -> None:
        self.artifact = artifact
        self.num_envs = num_envs
        self.eps = environments_per_shard
        self.shard_count = num_envs // environments_per_shard
        self.export_deformable_contact_forces = export_deformable_contact_forces
        self.buffers = None
        self.shard_frames = [0] * self.shard_count
        self.shard_contact_frames = [0] * self.shard_count
        self.shard_status = ["healthy"] * self.shard_count
        self.shard_scope = ["none"] * self.shard_count
        self.shard_valid = [True] * self.shard_count
        self.shard_exported = [True] * self.shard_count
        self.shard_failure_kind = [0] * self.shard_count
        self.shard_failure_msg = [""] * self.shard_count
        self.checkpoint_frames = None
        self.checkpoint_buffers = None
        self.all_shard_diag_calls = 0
        self.single_shard_diag_calls = 0
        self.reset_shards_calls = []
        self.reset_full_calls = 0
        self.inject_step_fail: dict[int, tuple[str, int, str]] = {}
        self.inject_healthy_unexported: set[int] = set()
        self.inject_reset_fail: dict[int, tuple[str, str]] = {}
        self.fail_diagnostics_errors: list[str | None] = []
        self.fail_all_shard_diagnostics_errors: list[str | None] = []
        self.post_rewind_diagnostics_override: dict[str, Any] | None = None
        self.config_split = False

    def bind_device_buffers(self, buffers):
        self.buffers = buffers
        for s in range(self.shard_count):
            self._init_shard_buffers(s)

    def _init_shard_buffers(self, shard: int) -> None:
        lo = shard * self.eps
        hi = lo + self.eps
        self.buffers["positions"][lo:hi].fill_(float(shard + 1))
        self.buffers["velocities"][lo:hi].zero_()
        self.buffers["contact_forces"][lo:hi].zero_()
        self.buffers["affine_transforms"][lo:hi].zero_()
        for e in range(lo, hi):
            self.buffers["affine_transforms"][e, :, 0, 0] = 1.0
            self.buffers["affine_transforms"][e, :, 1, 1] = 1.0
            self.buffers["affine_transforms"][e, :, 2, 2] = 1.0
            self.buffers["affine_transforms"][e, :, 3, 3] = 1.0
        self.buffers["affine_contact_wrenches"][lo:hi].zero_()

    def set_runtime_options(self, *_args):
        return None

    def step(self, nsteps: int):
        if any(not v or st != "healthy" for v, st in zip(self.shard_valid, self.shard_status)):
            raise RuntimeError("session is faulted; reset faulted shards first")
        for s in range(self.shard_count):
            self.shard_exported[s] = False
        first_err = None
        for s in range(self.shard_count):
            if s in self.inject_step_fail:
                scope, kind, msg = self.inject_step_fail.pop(s)
                if scope == "batch_global":
                    self.checkpoint_frames = None
                    self.checkpoint_buffers = None
                    for k in range(self.shard_count):
                        self.shard_status[k] = "needs_reset"
                        self.shard_scope[k] = "batch_global"
                        self.shard_valid[k] = False
                        self.shard_exported[k] = False
                        self.shard_failure_kind[k] = kind
                        self.shard_failure_msg[k] = msg
                    raise RuntimeError(msg)
                self.shard_status[s] = (
                    "step_failed_rewindable"
                    if self.checkpoint_frames is not None
                    else "step_failed_reset_only"
                )
                self.shard_scope[s] = "shard_local"
                self.shard_valid[s] = False
                self.shard_exported[s] = False
                self.shard_failure_kind[s] = kind
                self.shard_failure_msg[s] = msg
                if first_err is None:
                    first_err = msg
                continue
            self.shard_frames[s] += nsteps
            lo, hi = s * self.eps, (s + 1) * self.eps
            self.buffers["positions"][lo:hi].add_(float(nsteps))
            base = torch.arange(1, 7, dtype=torch.float64)
            self.buffers["affine_contact_wrenches"][lo:hi].copy_(
                base * float(self.shard_frames[s])
            )
            if self.export_deformable_contact_forces:
                self.buffers["contact_forces"][lo:hi].fill_(
                    float(self.shard_frames[s])
                )
                self.shard_contact_frames[s] = self.shard_frames[s]
            self.shard_exported[s] = s not in self.inject_healthy_unexported
        self.inject_healthy_unexported.clear()
        if first_err is not None:
            raise RuntimeError(first_err)

    def capture_checkpoint(self):
        if self.checkpoint_frames is not None:
            raise RuntimeError("checkpoint already active")
        self.checkpoint_frames = list(self.shard_frames)
        self.checkpoint_buffers = {
            name: tensor.clone() for name, tensor in self.buffers.items()
        }

    def rewind_checkpoint(self):
        if self.checkpoint_frames is None:
            raise RuntimeError("checkpoint not active")
        for name, saved in self.checkpoint_buffers.items():
            self.buffers[name].copy_(saved)
        for s in range(self.shard_count):
            self.shard_frames[s] = self.checkpoint_frames[s]
            self.shard_contact_frames[s] = self.checkpoint_frames[s]
            self.shard_status[s] = "healthy"
            self.shard_scope[s] = "none"
            self.shard_valid[s] = True
            self.shard_exported[s] = True
            self.shard_failure_kind[s] = 0
            self.shard_failure_msg[s] = ""

    def commit_checkpoint(self):
        if self.checkpoint_frames is None:
            raise RuntimeError("checkpoint not active")
        self.checkpoint_frames = None
        self.checkpoint_buffers = None

    def reset(self):
        self.reset_full_calls += 1
        self.checkpoint_frames = None
        self.checkpoint_buffers = None
        for s in range(self.shard_count):
            self.shard_frames[s] = 0
            self.shard_contact_frames[s] = 0
            self.shard_status[s] = "healthy"
            self.shard_scope[s] = "none"
            self.shard_valid[s] = True
            self.shard_exported[s] = True
            self.shard_failure_kind[s] = 0
            self.shard_failure_msg[s] = ""
            self._init_shard_buffers(s)

    def reset_shards(self, indices):
        indices = list(indices)
        self.reset_shards_calls.append(indices)
        if not indices:
            return
        if len(indices) == self.shard_count:
            self.reset()
            return
        if self.checkpoint_frames is not None:
            raise RuntimeError("cannot partially reset shards while checkpoint is active")
        for s in indices:
            if s in self.inject_reset_fail:
                scope, msg = self.inject_reset_fail.pop(s)
                if scope == "batch_global":
                    for k in range(self.shard_count):
                        self.shard_status[k] = "needs_reset"
                        self.shard_scope[k] = "batch_global"
                        self.shard_valid[k] = False
                        self.shard_exported[k] = False
                        self.shard_failure_msg[k] = msg
                else:
                    self.shard_status[s] = "needs_reset"
                    self.shard_scope[s] = "shard_local"
                    self.shard_valid[s] = False
                    self.shard_exported[s] = False
                    self.shard_failure_msg[s] = msg
                raise RuntimeError(msg)
            self.shard_frames[s] = 0
            self.shard_contact_frames[s] = 0
            self.shard_status[s] = "healthy"
            self.shard_scope[s] = "none"
            self.shard_valid[s] = True
            self.shard_exported[s] = True
            self.shard_failure_kind[s] = 0
            self.shard_failure_msg[s] = ""
            self._init_shard_buffers(s)

    def _shard_dict(self, s: int):
        status = "needs_config_repair" if self.config_split else self.shard_status[s]
        valid = False if self.config_split else self.shard_valid[s]
        scope = "batch_global" if self.config_split else self.shard_scope[s]
        return {
            "shard_index": s,
            "frame": self.shard_frames[s],
            "deformable_contact_force_frame": self.shard_contact_frames[s],
            "status": status,
            "failure_scope": scope,
            "solver_stage": 0,
            "solver_failure": self.shard_failure_kind[s],
            "solver_failure_message": self.shard_failure_msg[s],
            "newton_converged": valid,
            "linear_system_converged": valid,
            "strict_convergence": True,
            "recovered": False,
            "outputs_exported": self.shard_exported[s],
            "valid": valid,
        }

    def all_shard_diagnostics(self):
        self.all_shard_diag_calls += 1
        if self.fail_all_shard_diagnostics_errors:
            err = self.fail_all_shard_diagnostics_errors.pop(0)
            if err is not None:
                raise RuntimeError(err)
        return tuple(self._shard_dict(s) for s in range(self.shard_count))

    def shard_diagnostics(self, index: int):
        self.single_shard_diag_calls += 1
        return self._shard_dict(index)

    @property
    def diagnostics(self):
        if self.fail_diagnostics_errors:
            err = self.fail_diagnostics_errors.pop(0)
            if err is not None:
                raise RuntimeError(err)
        all_valid = (not self.config_split) and all(
            v and st == "healthy" for v, st in zip(self.shard_valid, self.shard_status)
        )
        failing = [
            s
            for s in range(self.shard_count)
            if self.config_split or not self.shard_valid[s] or self.shard_status[s] != "healthy"
        ]
        if all_valid:
            scope = "none"
        elif self.config_split or any(sc == "batch_global" for sc in self.shard_scope):
            scope = "batch_global"
        else:
            scope = "shard_local"
        frame = (
            max(self.checkpoint_frames)
            if (self.checkpoint_frames is not None and not all_valid and scope == "shard_local")
            else max(self.shard_frames)
        )
        first_fail = failing[0] if failing else None
        payload = {
            "frame": frame,
            "deformable_contact_force_frame": min(self.shard_contact_frames),
            "shard_count": self.shard_count,
            "environment_count": self.num_envs,
            "checkpoint_active": self.checkpoint_frames is not None,
            "valid": all_valid,
            "failure_scope": scope,
            "failing_shard_index": first_fail,
            "solver_failure": self.shard_failure_kind[first_fail] if first_fail is not None else 0,
            "solver_failure_message": self.shard_failure_msg[first_fail] if first_fail is not None else "",
            "recovered": False,
        }
        if self.post_rewind_diagnostics_override is not None and all_valid:
            payload.update(self.post_rewind_diagnostics_override)
        return payload

    def close(self):
        return None


class _FakeMaskedRigidSolver(_FakeRigidSolver):
    """Rigid fake that supports true masked reset and per-env kinematics."""

    def __init__(self, artifact, num_envs: int) -> None:
        super().__init__(artifact, num_envs)
        self.last_reset_masks: list[list[bool]] = []
        self.fail_next_reset = False

    def step(self, actions=None, *, nsteps=1):
        if self.fail_next_step:
            self.fail_next_step = False
            raise RuntimeError("injected rigid step failure")
        self.step_count += nsteps
        self.step_nsteps.append(nsteps)
        self._arrays["time"].add_(self.fixed_time_step * nsteps)
        # Advance each env uniquely so pose/twist changes are observable.
        env_scale = torch.arange(1, self.num_envs + 1, dtype=torch.float32)
        self._arrays["qpos"][:, 0].add_(0.01 * env_scale)
        self._arrays["qvel"][:, 0].add_(0.02 * env_scale)
        self._arrays["xpos"][:, :, 0].add_(0.01 * env_scale.unsqueeze(1))
        self._arrays["cvel"][:, :, 3].add_(0.05 * env_scale.unsqueeze(1))
        if actions is not None:
            self.last_actions = actions.clone() if hasattr(actions, "clone") else actions
        return self._arrays

    def reset(self, reset_mask, **state):
        if self.fail_next_reset:
            self.fail_next_reset = False
            raise RuntimeError("injected rigid reset failure")
        mask = torch.as_tensor(reset_mask, dtype=torch.bool)
        self.reset_count += 1
        self.last_reset_masks.append(mask.tolist())
        self._arrays["qpos"].masked_fill_(mask.view(-1, 1), 0.0)
        self._arrays["qvel"].masked_fill_(mask.view(-1, 1), 0.0)
        self._arrays["time"].masked_fill_(mask, 0.0)
        self._arrays["xpos"].masked_fill_(mask.view(-1, 1, 1), 0.0)
        self._arrays["cvel"].masked_fill_(mask.view(-1, 1, 1), 0.0)
        self._arrays["xfrc_applied"].masked_fill_(mask.view(-1, 1, 1), 0.0)
        return self._arrays


def test_libuipc_batch_solver_three_tier_capabilities_and_partial_reset() -> None:
    artifact = _artifact().ipc

    # Tier 1: eps == 1 -> masked
    n1 = _FakeV8NativeSession(artifact, num_envs=4, environments_per_shard=1)
    s1 = LibuipcBatchSolver(
        artifact,
        num_envs=4,
        device="cpu",
        config=LibuipcBatchConfig(environments_per_shard=1),
        _session=n1,
    )
    assert s1.capabilities.masked_reset is True
    assert s1.capabilities.reset_scope == "masked"

    # Healthy step() must NOT invoke per-shard diagnostics FFI.
    s1.step(nsteps=2)
    assert n1.all_shard_diag_calls == 0
    assert n1.single_shard_diag_calls == 0
    assert s1.frame == 2

    # Populate inputs & verify data_ptr stability + bitwise unselected isolation.
    ptrs = {name: arr.data_ptr() for name, arr in s1.arrays.items()}
    s1.arrays["affine_target_twists"].fill_(7.0)
    s1.arrays["external_forces"].fill_(3.0)
    before = {name: arr.clone() for name, arr in s1.arrays.items()}

    # Empty mask is pure no-op.
    assert s1.validate_reset_mask([False, False, False, False]) == ()
    s1.reset([False, False, False, False])
    assert n1.reset_shards_calls == []
    assert s1.frame == 2

    # Partial reset shard 1 only.
    assert s1.validate_reset_mask([False, True, False, False]) == (1,)
    s1.reset([False, True, False, False])
    assert n1.reset_shards_calls == [[1]]
    assert {name: arr.data_ptr() for name, arr in s1.arrays.items()} == ptrs
    for env in (0, 2, 3):
        for name in ("positions", "affine_target_twists", "external_forces", "contact_forces", "affine_contact_wrenches"):
            torch.testing.assert_close(s1.arrays[name][env], before[name][env], rtol=0.0, atol=0.0)
    for name in ("affine_target_twists", "external_forces", "contact_forces", "affine_contact_wrenches"):
        assert torch.all(s1.arrays[name][1] == 0.0).item()

    # Advance [2, 0, 2, 2] -> [4, 2, 4, 4], then reset {0, 2, 3} -> aggregate frame drops 4 -> 2.
    s1.step(nsteps=2)
    assert s1.frame == 4
    s1.reset([True, False, True, True])
    assert s1.frame == 2
    diag = s1.diagnostics
    assert diag["reset_scope"] == "masked"
    assert diag["shard_frames"] == (0, 2, 0, 0)
    assert diag["failure_scope"] == "none"
    assert n1.all_shard_diag_calls == 1
    assert n1.single_shard_diag_calls == 0

    # Active checkpoint rejects proper subset reset with zero side effects.
    s1.capture_checkpoint()
    _raises(RuntimeError, lambda: s1.validate_reset_mask([False, True, False, False]))
    _raises(RuntimeError, lambda: s1.reset([False, True, False, False]))
    assert s1.diagnostics["checkpoint_active"] is True
    s1.commit_checkpoint()

    # Split configuration rejects reset with zero side effects.
    n1.config_split = True
    _raises(RuntimeError, lambda: s1.validate_reset_mask([True, False, False, False]))
    _raises(RuntimeError, lambda: s1.validate_reset_mask(None))
    n1.config_split = False
    s1.close()

    # Tier 2: eps > 1 && shard_count > 1 -> shard_aligned
    n2 = _FakeV8NativeSession(artifact, num_envs=4, environments_per_shard=2)
    s2 = LibuipcBatchSolver(
        artifact,
        num_envs=4,
        device="cpu",
        config=LibuipcBatchConfig(environments_per_shard=2),
        _session=n2,
    )
    assert s2.capabilities.masked_reset is False
    assert s2.capabilities.reset_scope == "shard_aligned"
    err = _raises(NotImplementedError, lambda: s2.validate_reset_mask([True, False, False, False]))
    assert "within a shard" in str(err)
    assert s2.validate_reset_mask([False, False, True, True]) == (1,)
    s2.step(nsteps=1)
    s2.reset([False, False, True, True])
    assert n2.reset_shards_calls == [[1]]
    assert s2.diagnostics["shard_frames"] == (1, 0)
    s2.close()

    # Tier 3: eps > 1 && shard_count == 1 -> full_batch_only
    n3 = _FakeV8NativeSession(artifact, num_envs=2, environments_per_shard=2)
    s3 = LibuipcBatchSolver(
        artifact,
        num_envs=2,
        device="cpu",
        config=LibuipcBatchConfig(environments_per_shard=2),
        _session=n3,
    )
    assert s3.capabilities.masked_reset is False
    assert s3.capabilities.reset_scope == "full_batch_only"
    err = _raises(NotImplementedError, lambda: s3.validate_reset_mask([True, False]))
    assert "within a shard" in str(err)
    s3.close()


def test_mujoco_ipc_partial_reset_in_place_and_preflight_validation() -> None:
    artifact = _artifact()

    # 4x2 shard_aligned pre-flight rejection & shard-aligned reset.
    rigid2 = _FakeMaskedRigidSolver(artifact, 4)
    native2 = _FakeV8NativeSession(artifact.ipc, num_envs=4, environments_per_shard=2)
    ipc2 = LibuipcBatchSolver(
        artifact.ipc,
        num_envs=4,
        device="cpu",
        config=LibuipcBatchConfig(environments_per_shard=2),
        _session=native2,
    )
    provider2 = MuJoCoIpcProvider(
        artifact,
        config=MuJoCoIpcConfig(
            num_envs=4,
            device="cpu",
            environments_per_shard=2,
            coupling_iterations=1,
            capture_mujoco_graphs=False,
        ),
        rigid_solver=rigid2,
        ipc_solver=ipc2,
    )
    assert provider2.capabilities.masked_reset is False
    assert provider2.capabilities.reset_scope == "shard_aligned"
    provider2.step()
    provider2.step()
    sig_before = provider2.coupler.storage_signature
    snap = {name: arr.clone() for name, arr in provider2.arrays.items()}

    # Non-aligned mask rejected with zero side effects.
    err = _raises(NotImplementedError, lambda: provider2.reset([True, False, False, False]))
    assert "within a shard" in str(err)
    assert rigid2.reset_count == 0
    assert native2.reset_shards_calls == []
    assert provider2.diagnostics["faulted"] is False
    for name, arr in snap.items():
        torch.testing.assert_close(provider2.arrays[name], arr, rtol=0.0, atol=0.0)

    # Shard-aligned reset of shard 1 ([2, 3]) keeps shard 0 ([0, 1]) bitwise intact.
    provider2.reset([False, False, True, True])
    assert provider2.coupler.storage_signature == sig_before
    assert rigid2.last_reset_masks == [[False, False, True, True]]
    assert native2.reset_shards_calls == [[1]]
    for env in (0, 1):
        for name in ("qpos", "qvel", "xfrc_applied", "ipc_positions", "ipc_affine_targets", "ipc_affine_target_twists", "ipc_affine_contact_wrenches"):
            torch.testing.assert_close(provider2.arrays[name][env], snap[name][env], rtol=0.0, atol=0.0)
    for env in (2, 3):
        assert torch.all(provider2.arrays["qpos"][env] == 0.0).item()
        assert torch.all(provider2.arrays["ipc_affine_contact_wrenches"][env] == 0.0).item()
        assert torch.all(provider2.coupler._applied_wrenches[env] == 0.0).item()
    provider2.close()


def test_mujoco_ipc_s1_rollback_restores_public_targets_twists_and_overrides() -> None:
    artifact = _artifact()
    rigid = _FakeMaskedRigidSolver(artifact, 2)
    native = _FakeV8NativeSession(artifact.ipc, num_envs=2, environments_per_shard=1)
    ipc = LibuipcBatchSolver(
        artifact.ipc,
        num_envs=2,
        device="cpu",
        config=LibuipcBatchConfig(environments_per_shard=1),
        _session=native,
    )
    provider = MuJoCoIpcProvider(
        artifact,
        config=MuJoCoIpcConfig(
            num_envs=2,
            device="cpu",
            environments_per_shard=1,
            coupling_iterations=2,
            relaxation_mode="aitken",
            capture_mujoco_graphs=False,
            capture_coupler_graphs=False,
        ),
        rigid_solver=rigid,
        ipc_solver=ipc,
    )
    assert provider.capabilities.masked_reset is True
    assert provider.capabilities.reset_scope == "masked"

    # Enable transform & twist overrides on proxy 0 to verify P2-2 rollback under overrides.
    override_tf = torch.eye(4, dtype=torch.float64).unsqueeze(0).repeat(2, 1, 1)
    override_tf[0, 0, 3] = 0.42
    override_tf[1, 0, 3] = -0.37
    override_tw = torch.tensor([[1.1, 2.2, 3.3, 0.1, 0.2, 0.3], [-1.0, -2.0, -3.0, 0.4, 0.5, 0.6]], dtype=torch.float64)
    provider.coupler.set_proxy_transform_override(0, override_tf)
    provider.coupler.set_proxy_twist_override(0, override_tw)

    # Step 1 cleanly.
    res1 = provider.advance_microstep(provider.fixed_time_step)
    assert all(r.completed for r in res1)

    # Change overrides before step 2 so PushRigidKinematics mutates public target/twist
    # tensors differently during the failed step 2 attempt.
    step2_tf = override_tf.clone()
    step2_tf[:, 1, 3] = 0.99
    step2_tw = override_tw * 3.0
    provider.coupler.set_proxy_transform_override(0, step2_tf)
    provider.coupler.set_proxy_twist_override(0, step2_tw)

    pre = {
        "qpos": provider.arrays["qpos"].clone(),
        "qvel": provider.arrays["qvel"].clone(),
        "xfrc_applied": provider.arrays["xfrc_applied"].clone(),
        "ipc_affine_targets": provider.arrays["ipc_affine_targets"].clone(),
        "ipc_affine_target_twists": provider.arrays["ipc_affine_target_twists"].clone(),
        "applied_wrenches": provider.coupler._applied_wrenches.clone(),
        "iteration_guess": provider.coupler._iteration_guess.clone(),
        "previous_residual": provider.coupler._previous_residual.clone(),
        "aitken_factors": provider.coupler._aitken_factors.clone(),
    }
    sig_before = provider.coupler.storage_signature

    # Inject ShardLocal Newton failure on shard 1 during step 2.
    native.inject_step_fail[1] = ("shard_local", 2, "strict Newton limit on shard 1")
    res2 = provider.advance_microstep(provider.fixed_time_step)

    # Verify S1 per-env contract.
    assert not res2[0].completed and res2[0].advanced_time == 0.0
    assert res2[0].state_valid is True and res2[0].requires_reset is False
    assert not res2[1].completed and res2[1].advanced_time == 0.0
    assert res2[1].state_valid is True and res2[1].requires_reset is True
    assert res2[1].failing_shard == 1
    assert provider.diagnostics["faulted"] is True
    assert provider.diagnostics["faulted_shards"] == (1,)
    assert provider.diagnostics["faulted_environments"] == (1,)

    # P2-2: public targets, twists, rigid arrays & coupler caches restored bitwise!
    torch.testing.assert_close(provider.arrays["qpos"], pre["qpos"], rtol=0.0, atol=0.0)
    torch.testing.assert_close(provider.arrays["qvel"], pre["qvel"], rtol=0.0, atol=0.0)
    torch.testing.assert_close(provider.arrays["xfrc_applied"], pre["xfrc_applied"], rtol=0.0, atol=0.0)
    torch.testing.assert_close(provider.arrays["ipc_affine_targets"], pre["ipc_affine_targets"], rtol=0.0, atol=0.0)
    torch.testing.assert_close(provider.arrays["ipc_affine_target_twists"], pre["ipc_affine_target_twists"], rtol=0.0, atol=0.0)
    torch.testing.assert_close(provider.coupler._applied_wrenches, pre["applied_wrenches"], rtol=0.0, atol=0.0)
    torch.testing.assert_close(provider.coupler._iteration_guess, pre["iteration_guess"], rtol=0.0, atol=0.0)
    torch.testing.assert_close(provider.coupler._previous_residual, pre["previous_residual"], rtol=0.0, atol=0.0)
    torch.testing.assert_close(provider.coupler._aitken_factors, pre["aitken_factors"], rtol=0.0, atol=0.0)
    assert provider.coupler.storage_signature == sig_before

    # Direct step blocked until shard 1 is reset; selective reset([False, True]) restores health
    # while leaving shard 0 bitwise untouched.
    _raises(RuntimeError, provider.step)
    provider.reset([False, True])
    assert provider.diagnostics["faulted"] is False
    assert provider.diagnostics["faulted_shards"] == ()
    torch.testing.assert_close(provider.arrays["ipc_affine_targets"][0], pre["ipc_affine_targets"][0], rtol=0.0, atol=0.0)
    torch.testing.assert_close(provider.arrays["ipc_affine_target_twists"][0], pre["ipc_affine_target_twists"][0], rtol=0.0, atol=0.0)
    torch.testing.assert_close(provider.arrays["xfrc_applied"][0], pre["xfrc_applied"][0], rtol=0.0, atol=0.0)
    assert all(r.completed for r in provider.advance_microstep(provider.fixed_time_step))
    provider.close()


def test_mujoco_ipc_fault_isolation_matrix_s1_s2_s3_s4() -> None:
    artifact = _artifact()

    def make_provider(*, coupling_iterations: int):
        rigid = _FakeMaskedRigidSolver(artifact, 2)
        native = _FakeV8NativeSession(artifact.ipc, num_envs=2, environments_per_shard=1)
        ipc = LibuipcBatchSolver(
            artifact.ipc,
            num_envs=2,
            device="cpu",
            config=LibuipcBatchConfig(environments_per_shard=1),
            _session=native,
        )
        provider = MuJoCoIpcProvider(
            artifact,
            config=MuJoCoIpcConfig(
                num_envs=2,
                device="cpu",
                environments_per_shard=1,
                coupling_iterations=coupling_iterations,
                relaxation_factor=0.5,
                capture_mujoco_graphs=False,
                capture_coupler_graphs=False,
            ),
            rigid_solver=rigid,
            ipc_solver=ipc,
        )
        return provider, rigid, native

    # S2: checkpoint-free x1 ShardLocal failure isolates shard 1 and commits shard 0 feedback.
    provider, rigid, native = make_provider(coupling_iterations=1)
    assert all(r.completed for r in provider.advance_microstep(provider.fixed_time_step))
    env0_xfrc_before = provider.arrays["xfrc_applied"][0].clone()
    native.inject_step_fail[1] = ("shard_local", 2, "Newton limit on shard 1")
    res = provider.advance_microstep(provider.fixed_time_step)
    assert res[0].completed is True and res[0].advanced_time == provider.fixed_time_step
    assert res[0].state_valid is True and res[0].requires_reset is False and res[0].error == ""
    assert res[1].completed is False and res[1].advanced_time == 0.0
    assert res[1].state_valid is False and res[1].requires_reset is True and res[1].failing_shard == 1
    assert provider.diagnostics["faulted_shards"] == (1,)
    # Healthy env 0 received relaxed feedback update; failed env 1 had coupler wrench released.
    assert not torch.allclose(provider.arrays["xfrc_applied"][0], env0_xfrc_before)
    assert torch.all(provider.coupler._applied_wrenches[1] == 0.0).item()
    assert torch.all(provider.arrays["xfrc_applied"][1] == 0.0).item()
    provider.reset([False, True])
    assert provider.diagnostics["faulted"] is False
    assert all(r.completed for r in provider.advance_microstep(provider.fixed_time_step))
    provider.close()

    # S3-a: BatchGlobal failure forces full-batch escalation + coupler.abort().
    provider, rigid, native = make_provider(coupling_iterations=1)
    assert all(r.completed for r in provider.advance_microstep(provider.fixed_time_step))
    native.inject_step_fail[1] = ("batch_global", 6, "CUDA illegal memory access")
    res = provider.advance_microstep(provider.fixed_time_step)
    assert all(not r.completed and not r.state_valid and r.requires_reset for r in res)
    assert provider.diagnostics["faulted_shards"] == (0, 1)
    assert torch.all(provider.coupler._applied_wrenches == 0.0).item()
    provider.close()

    # S3-b: S2 when healthy shard outputs_exported == False forces full-batch escalation.
    provider, rigid, native = make_provider(coupling_iterations=1)
    assert all(r.completed for r in provider.advance_microstep(provider.fixed_time_step))
    native.inject_healthy_unexported.add(0)
    native.inject_step_fail[1] = ("shard_local", 2, "Newton limit on shard 1")
    res = provider.advance_microstep(provider.fixed_time_step)
    assert all(not r.completed and not r.state_valid and r.requires_reset for r in res)
    assert provider.diagnostics["faulted_shards"] == (0, 1)
    assert torch.all(provider.coupler._applied_wrenches == 0.0).item()
    provider.close()

    # S4: Non-StepIpc failure (StepRigid) forces full-batch escalation.
    provider, rigid, native = make_provider(coupling_iterations=1)
    assert all(r.completed for r in provider.advance_microstep(provider.fixed_time_step))
    rigid.fail_next_step = True
    res = provider.advance_microstep(provider.fixed_time_step)
    assert all(not r.completed and not r.state_valid and r.requires_reset for r in res)
    assert all(r.failure_stage == "StepRigid" for r in res)
    assert provider.diagnostics["faulted_shards"] == (0, 1)
    provider.close()


def test_mujoco_ipc_partial_reset_failure_latches_all_selected_shards_and_preserves_prior_faults() -> None:
    artifact = _artifact()
    rigid = _FakeMaskedRigidSolver(artifact, 3)
    native = _FakeV8NativeSession(artifact.ipc, num_envs=3, environments_per_shard=1)
    ipc = LibuipcBatchSolver(
        artifact.ipc,
        num_envs=3,
        device="cpu",
        config=LibuipcBatchConfig(environments_per_shard=1),
        _session=native,
    )
    provider = MuJoCoIpcProvider(
        artifact,
        config=MuJoCoIpcConfig(
            num_envs=3,
            device="cpu",
            environments_per_shard=1,
            coupling_iterations=1,
            capture_mujoco_graphs=False,
            capture_coupler_graphs=False,
        ),
        rigid_solver=rigid,
        ipc_solver=ipc,
    )
    provider.step()
    provider.step()
    shard0_xfrc = provider.arrays["xfrc_applied"][0].clone()
    shard0_pos = provider.arrays["ipc_positions"][0].clone()

    # P2-3: reset {1, 2} where native shard 1 resets to frame 0 but shard 2 fails locally.
    native.inject_reset_fail[2] = ("shard_local", "shard 2 initial dump missing")
    _raises(RuntimeError, lambda: provider.reset([False, True, True]))
    assert provider.diagnostics["faulted_shards"] == (1, 2)
    assert provider.diagnostics["faulted_environments"] == (1, 2)
    # Unselected healthy shard 0 must stay bitwise untouched.
    torch.testing.assert_close(provider.arrays["xfrc_applied"][0], shard0_xfrc, rtol=0.0, atol=0.0)
    torch.testing.assert_close(provider.arrays["ipc_positions"][0], shard0_pos, rtol=0.0, atol=0.0)

    # Resetting only shard 2 must NOT unlock step() because shard 1 never completed
    # composite recovery.
    provider.reset([False, False, True])
    assert provider.diagnostics["faulted_shards"] == (1,)
    _raises(RuntimeError, provider.step)

    # Resetting shard 1 clears the remaining fault; step() resumes cleanly.
    provider.reset([False, True, False])
    assert provider.diagnostics["faulted_shards"] == ()
    provider.step()

    # Prior fault retention: shard 2 is faulted; resetting {1} fails -> {1, 2} both latched.
    native.inject_step_fail[2] = ("shard_local", 2, "Newton limit on shard 2")
    res = provider.advance_microstep(provider.fixed_time_step)
    assert res[2].requires_reset is True and res[0].completed is True and res[1].completed is True
    assert provider.diagnostics["faulted_shards"] == (2,)
    native.inject_reset_fail[1] = ("shard_local", "shard 1 local reset fail")
    _raises(RuntimeError, lambda: provider.reset([False, True, False]))
    assert provider.diagnostics["faulted_shards"] == (1, 2)

    # BatchGlobal during partial reset escalates ALL shards (0, 1, 2) and aborts wrenches.
    native.inject_reset_fail[1] = ("batch_global", "CUDA reset failure on shard 1")
    _raises(RuntimeError, lambda: provider.reset([False, True, False]))
    assert provider.diagnostics["faulted_shards"] == (0, 1, 2)
    assert torch.all(provider.coupler._applied_wrenches == 0.0).item()
    provider.reset([True, True, True])
    assert provider.diagnostics["faulted_shards"] == ()
    provider.step()
    provider.close()


def test_mujoco_ipc_session_end_to_end_s1_s2_preflight_and_partial_reset_failure() -> None:
    from gobot.sim import SimulationSession, SimulationStepError

    artifact = _artifact()

    class _TxController:
        def __init__(self, num_envs: int) -> None:
            self.steps = [0] * num_envs

        def capture_checkpoint(self):
            return list(self.steps)

        def rewind_checkpoint(self, snap):
            self.steps = list(snap)

        def commit_checkpoint(self, snap):
            pass

        def step(self, dt):
            self.steps = [v + 1 for v in self.steps]
            return torch.tensor([[float(v)] for v in self.steps], dtype=torch.float32)

        def reset(self, environments):
            for env in environments:
                self.steps[env] = 0

    # End-to-end S1 + P2-3 partial reset sync in SimulationSession.
    rigid = _FakeMaskedRigidSolver(artifact, 3)
    native = _FakeV8NativeSession(artifact.ipc, num_envs=3, environments_per_shard=1)
    ipc = LibuipcBatchSolver(
        artifact.ipc,
        num_envs=3,
        device="cpu",
        config=LibuipcBatchConfig(environments_per_shard=1),
        _session=native,
    )
    provider = MuJoCoIpcProvider(
        artifact,
        config=MuJoCoIpcConfig(
            num_envs=3,
            device="cpu",
            environments_per_shard=1,
            coupling_iterations=2,
            capture_mujoco_graphs=False,
            capture_coupler_graphs=False,
        ),
        rigid_solver=rigid,
        ipc_solver=ipc,
    )
    ctrl = _TxController(3)
    with SimulationSession(provider, controller=ctrl) as session:
        assert session.step().completed
        assert ctrl.steps == [1, 1, 1]
        native.inject_step_fail[1] = ("shard_local", 2, "Newton limit on shard 1")
        err = _raises(SimulationStepError, session.step)
        assert not session.clocks[0].faulted and session.clocks[0].tick == 1
        assert session.clocks[1].faulted and session.clocks[1].tick == 1
        assert not session.clocks[2].faulted and session.clocks[2].tick == 1
        assert ctrl.steps == [1, 1, 1]
        assert provider.diagnostics["faulted_shards"] == (1,)

        # Mid-reset failure on [1, 2] latches BOTH 1 and 2 in BOTH Provider & Session.
        native.inject_reset_fail[2] = ("shard_local", "shard 2 dump missing")
        _raises(RuntimeError, lambda: session.reset([1, 2]))
        assert [c.faulted for c in session.clocks] == [False, True, True]
        assert provider.diagnostics["faulted_shards"] == (1, 2)

        # Resetting only [2] still keeps [1] faulted in both Session & Provider.
        session.reset([2])
        assert [c.faulted for c in session.clocks] == [False, True, False]
        assert provider.diagnostics["faulted_shards"] == (1,)
        _raises(RuntimeError, session.step)

        # Resetting [1] clears both layers and resumes with shard 0 continuous.
        session.reset([1])
        assert [c.faulted for c in session.clocks] == [False, False, False]
        assert provider.diagnostics["faulted_shards"] == ()
        assert session.step().completed
        assert [c.tick for c in session.clocks] == [2, 1, 1]
        assert ctrl.steps == [2, 1, 1]

        # BatchGlobal escalation during partial session.reset([1, 2]) must
        # synchronize ALL clocks (including unselected env 0) as faulted.
        native.inject_reset_fail[2] = ("batch_global", "CUDA reset failure on shard 2")
        _raises(RuntimeError, lambda: session.reset([1, 2]))
        assert [c.faulted for c in session.clocks] == [True, True, True]
        assert provider.diagnostics["faulted_shards"] == (0, 1, 2)
        session.reset()
        assert [c.faulted for c in session.clocks] == [False, False, False]
        assert provider.diagnostics["faulted_shards"] == ()
        assert session.step().completed


def test_mujoco_ipc_post_rollback_diagnostics_failure_escalates_s3_without_escape() -> None:
    from gobot.sim import SimulationSession, SimulationStepError

    artifact = _artifact()

    def make_provider():
        rigid = _FakeMaskedRigidSolver(artifact, 2)
        native = _FakeV8NativeSession(artifact.ipc, num_envs=2, environments_per_shard=1)
        ipc = LibuipcBatchSolver(
            artifact.ipc,
            num_envs=2,
            device="cpu",
            config=LibuipcBatchConfig(environments_per_shard=1),
            _session=native,
        )
        provider = MuJoCoIpcProvider(
            artifact,
            config=MuJoCoIpcConfig(
                num_envs=2,
                device="cpu",
                environments_per_shard=1,
                coupling_iterations=2,
                capture_mujoco_graphs=False,
                capture_coupler_graphs=False,
            ),
            rigid_solver=rigid,
            ipc_solver=ipc,
        )
        return provider, rigid, ipc, native

    # P1-a: native.diagnostics / all_shard_diagnostics raises or reports invalid
    # live state on the post-rollback S1 verification read.
    for fail_source in ("native_diagnostics", "all_shard_diagnostics", "invalid_live_state"):
        provider, _, ipc, native = make_provider()
        assert all(r.completed for r in provider.advance_microstep(provider.fixed_time_step))
        native.inject_step_fail[1] = ("shard_local", 2, "strict Newton limit on shard 1")
        if fail_source == "native_diagnostics":
            # Call 1: _capture_ipc_failure_diagnostics(); Call 2: rewind sync; Call 3: S1 live check.
            native.fail_diagnostics_errors = [None, None, "post-rollback diag boom"]
        elif fail_source == "all_shard_diagnostics":
            # Call 1: _capture_ipc_failure_diagnostics(); Call 2: S1 live check.
            native.fail_all_shard_diagnostics_errors = [None, "post-rollback shard diag boom"]
        else:
            native.post_rewind_diagnostics_override = {"valid": False}

        # Must NEVER raise out of advance_microstep(); must escalate conservatively to S3.
        res = provider.advance_microstep(provider.fixed_time_step)
        assert all(
            not r.completed
            and r.advanced_time == 0.0
            and not r.state_valid
            and r.requires_reset
            and r.failure_stage == "StepIpc"
            and r.failing_shard == 1
            for r in res
        )
        assert all("strict Newton limit on shard 1" in r.error for r in res)
        if fail_source == "native_diagnostics":
            assert all("post-rollback diagnostics failed: post-rollback diag boom" in r.error for r in res)
        elif fail_source == "all_shard_diagnostics":
            assert all("post-rollback diagnostics failed: post-rollback shard diag boom" in r.error for r in res)
        else:
            assert all("post-rollback IPC state invalid" in r.error for r in res)
        assert provider.faulted_environments() == (0, 1)
        assert provider.coupler.phase == "Faulted"
        assert native.checkpoint_frames is None
        assert ipc._checkpoint_frame is None
        assert torch.all(provider.coupler._applied_wrenches == 0.0).item()
        _raises(RuntimeError, provider.step)

        native.post_rewind_diagnostics_override = None
        provider.reset([True, True])
        assert provider.faulted_environments() == ()
        assert provider.coupler.phase == "Idle"
        assert all(r.completed for r in provider.advance_microstep(provider.fixed_time_step))
        provider.close()

    # P1-b: Sync SimulationSession with a transactional stateful controller must
    # synchronize full-batch faults and block stepping until full reset.
    class _TxController:
        def __init__(self, num_envs: int) -> None:
            self.steps = [0] * num_envs

        def capture_checkpoint(self):
            return list(self.steps)

        def rewind_checkpoint(self, snap):
            self.steps = list(snap)

        def commit_checkpoint(self, snap):
            pass

        def step(self, dt):
            self.steps = [v + 1 for v in self.steps]
            return torch.tensor([[float(v)] for v in self.steps], dtype=torch.float32)

        def reset(self, environments):
            for env in environments:
                self.steps[env] = 0

    provider, _, ipc, native = make_provider()
    ctrl = _TxController(2)
    with SimulationSession(provider, controller=ctrl) as session:
        assert session.step().completed
        assert [c.tick for c in session.clocks] == [1, 1]
        assert ctrl.steps == [1, 1]

        native.inject_step_fail[1] = ("shard_local", 2, "strict Newton limit on shard 1")
        native.fail_diagnostics_errors = [None, None, "post-rollback diag boom"]
        err = _raises(SimulationStepError, session.step)
        assert "strict Newton limit on shard 1" in str(err)
        assert "post-rollback diagnostics failed: post-rollback diag boom" in str(err)
        assert [c.faulted for c in session.clocks] == [True, True]
        assert [c.tick for c in session.clocks] == [1, 1]
        assert all(not e.state_valid and e.requires_reset for e in session.last_result.environments)
        assert provider.faulted_environments() == (0, 1)
        assert provider.coupler.phase == "Faulted"
        assert native.checkpoint_frames is None and ipc._checkpoint_frame is None

        # Partial reset of env 1 must NOT unblock step() because env 0 is also faulted.
        session.reset([1])
        assert [c.faulted for c in session.clocks] == [True, False]
        assert provider.faulted_environments() == (0,)
        _raises(RuntimeError, session.step)

        # Full reset recovers cleanly and resumes stepping.
        session.reset()
        assert [c.faulted for c in session.clocks] == [False, False]
        assert provider.faulted_environments() == ()
        assert provider.coupler.phase == "Idle"
        assert ctrl.steps == [0, 0]
        assert session.step().completed
        assert [c.tick for c in session.clocks] == [1, 1]


def test_mujoco_ipc_first_failure_diagnostics_error_preserves_primary_and_closes_checkpoint() -> None:
    from gobot.sim import SimulationSession, SimulationStepError

    artifact = _artifact()

    class _ShardDiagFailWrapper:
        """Wraps LibuipcBatchSolver so diagnostics succeeds without shards, then shard_diagnostics raises."""

        def __init__(self, inner: LibuipcBatchSolver) -> None:
            self._inner = inner
            self.fail_shard_diag = False

        def __getattr__(self, name: str):
            return getattr(self._inner, name)

        @property
        def diagnostics(self):
            values = dict(self._inner.diagnostics)
            if self.fail_shard_diag:
                values.pop("shards", None)
            return values

        def shard_diagnostics(self):
            if self.fail_shard_diag:
                self.fail_shard_diag = False
                raise RuntimeError("shard_diagnostics wrapper boom")
            return self._inner.shard_diagnostics()

    def make_stack(*, retry_enabled: bool, wrap_shard_diag: bool = False):
        rigid = _FakeMaskedRigidSolver(artifact, 2)
        native = _FakeV8NativeSession(artifact.ipc, num_envs=2, environments_per_shard=1)
        raw_ipc = LibuipcBatchSolver(
            artifact.ipc,
            num_envs=2,
            device="cpu",
            config=LibuipcBatchConfig(environments_per_shard=1),
            _session=native,
        )
        ipc = _ShardDiagFailWrapper(raw_ipc) if wrap_shard_diag else raw_ipc
        policy = (
            MuJoCoIpcConvergencePolicy(enabled=True, max_retries=1)
            if retry_enabled
            else MuJoCoIpcConvergencePolicy(enabled=False)
        )
        provider = MuJoCoIpcProvider(
            artifact,
            config=MuJoCoIpcConfig(
                num_envs=2,
                device="cpu",
                environments_per_shard=1,
                coupling_iterations=2,
                convergence_policy=policy,
                capture_mujoco_graphs=False,
                capture_coupler_graphs=False,
            ),
            rigid_solver=rigid,
            ipc_solver=ipc,
        )
        return provider, rigid, raw_ipc, ipc, native

    # P2-a: Direct coupler.step() + Sync SimulationSession across all diagnostic failure modes.
    cases = (
        ("native_diagnostics", False),
        ("native_diagnostics", True),
        ("all_shard_diagnostics", True),
        ("wrapper_shard_diagnostics", True),
    )
    for mode, retry_enabled in cases:
        # 1) Direct coupler.step(): must re-raise original Newton error and close checkpoint.
        provider, _, raw_ipc, ipc, native = make_stack(
            retry_enabled=retry_enabled,
            wrap_shard_diag=(mode == "wrapper_shard_diagnostics"),
        )
        provider.coupler.step()
        native.inject_step_fail[1] = ("shard_local", 2, "strict Newton limit on shard 1")
        if mode == "native_diagnostics":
            native.fail_diagnostics_errors = ["first failure diag boom"]
        elif mode == "all_shard_diagnostics":
            native.fail_all_shard_diagnostics_errors = ["first failure shard diag boom"]
        else:
            ipc.fail_shard_diag = True

        err = _raises(RuntimeError, provider.coupler.step)
        assert str(err) == "strict Newton limit on shard 1"
        assert native.checkpoint_frames is None
        assert raw_ipc._checkpoint_frame is None
        assert raw_ipc.diagnostics["checkpoint_active"] is False
        assert provider.coupler.phase == "Faulted"
        assert provider.coupler._last_failure_stage == "StepIpc"
        assert provider.coupler.last_failure_diagnostics["failure_scope"] == "batch_global"
        if mode == "wrapper_shard_diagnostics":
            assert "shard_diagnostics wrapper boom" in provider.coupler.last_failure_diagnostics["shard_diagnostics_error"]
        else:
            assert "diagnostics_error" in provider.coupler.last_failure_diagnostics
        assert provider.coupler.convergence_guard_diagnostics["solver_retry_count"] == 0
        provider.close()

        # 2) Sync SimulationSession: must preserve original Newton error, close checkpoint,
        #    escalate full-batch fault, and recover cleanly on full reset.
        provider, _, raw_ipc, ipc, native = make_stack(
            retry_enabled=retry_enabled,
            wrap_shard_diag=(mode == "wrapper_shard_diagnostics"),
        )
        with SimulationSession(provider) as session:
            assert session.step().completed
            assert [c.tick for c in session.clocks] == [1, 1]

            native.inject_step_fail[1] = ("shard_local", 2, "strict Newton limit on shard 1")
            if mode == "native_diagnostics":
                native.fail_diagnostics_errors = ["first failure diag boom"]
            elif mode == "all_shard_diagnostics":
                native.fail_all_shard_diagnostics_errors = ["first failure shard diag boom"]
            else:
                ipc.fail_shard_diag = True

            err = _raises(SimulationStepError, session.step)
            assert "strict Newton limit on shard 1" in str(err)
            assert "failure diagnostics failed:" in str(err)
            assert native.checkpoint_frames is None
            assert raw_ipc._checkpoint_frame is None
            assert raw_ipc.diagnostics["checkpoint_active"] is False
            assert [c.faulted for c in session.clocks] == [True, True]
            assert [c.tick for c in session.clocks] == [1, 1]
            assert all(not e.state_valid and e.requires_reset for e in session.last_result.environments)
            assert provider.faulted_environments() == (0, 1)
            assert provider.coupler.phase == "Faulted"
            assert provider._fault_reason == "strict Newton limit on shard 1"

            session.reset()
            assert [c.faulted for c in session.clocks] == [False, False]
            assert provider.faulted_environments() == ()
            assert provider.coupler.phase == "Idle"
            assert session.step().completed
            assert [c.tick for c in session.clocks] == [1, 1]

    # P2-b: Retry-attempt failure where diagnostics read fails on the second failure.
    provider, _, raw_ipc, _, native = make_stack(retry_enabled=True)
    with SimulationSession(provider) as session:
        assert session.step().completed
        step_calls = {"n": 0}
        orig_step = native.step

        def _fail_twice(nsteps: int):
            step_calls["n"] += 1
            if step_calls["n"] == 1:
                native.inject_step_fail[1] = ("shard_local", 2, "first strict Newton failure")
            elif step_calls["n"] == 2:
                native.inject_step_fail[1] = ("shard_local", 2, "retry strict Newton failure")
                native.fail_diagnostics_errors = ["retry failure diag boom"]
            return orig_step(nsteps)

        native.step = _fail_twice  # type: ignore[method-assign]
        err = _raises(SimulationStepError, session.step)
        assert "retry strict Newton failure" in str(err)
        assert "failure diagnostics failed: retry failure diag boom" in str(err)
        assert native.checkpoint_frames is None
        assert raw_ipc._checkpoint_frame is None
        assert raw_ipc.diagnostics["checkpoint_active"] is False
        assert provider.coupler.phase == "Faulted"
        assert provider.faulted_environments() == (0, 1)
        assert provider.coupler.convergence_guard_diagnostics["solver_retry_count"] == 1
        session.reset()
        assert session.step().completed


def main() -> int:
    if torch is None:
        print("MuJoCo+IPC provider test skipped: Torch is not installed")
        return 77
    test_context_compiles_artifacts_without_building_world()
    test_composite_artifact_has_explicit_mapping_and_ownership()
    test_composite_rejects_v1_and_missing_physics_coupling()
    test_ipc_schema_v3_normalizes_missing_static_colliders()
    test_ipc_schema_v4_remains_readable()
    test_libuipc_batch_solver_owns_stable_tensor_storage()
    test_libuipc_batch_lazy_contact_force_refresh()
    test_libuipc_al_ipc_config_reports_approximate_proxy_feedback()
    test_mujoco_ipc_step_order_wrench_ownership_and_full_reset()
    test_solver_coupled_proxy_x1_scales_storage_and_skips_checkpoints()
    test_solver_coupled_proxy_overrides_one_proxy_target_twist()
    test_step_failure_releases_owned_wrench_and_full_reset_recovers()
    test_mujoco_ipc_pose_error_feedback_uses_proxy_displacement()
    test_mujoco_ipc_config_requires_matching_solver_substeps()
    test_solver_coupled_proxy_config_defaults()
    test_solver_coupled_proxy_rewinds_each_iteration_and_transfers_origin_twist()
    test_solver_coupled_proxy_refreshes_kinematics_after_rigid_step()
    test_solver_coupled_proxy_residual_does_not_increase_with_more_iterations()
    test_solver_coupled_proxy_no_gravity_impulse_balance_is_below_one_percent()
    test_aitken_relaxation_is_per_body_bounded_and_masks_one_way()
    test_newton_checkpoint_failure_faults_until_full_reset()
    test_composite_supports_explicit_solver_subcycling()
    test_composite_rejects_time_step_and_layout_mismatch()
    test_solver_coupled_proxy_preserves_last_failure_libuipc_across_fatal_rollback()
    test_solver_coupled_proxy_does_not_mask_primary_error_when_cleanup_fails()
    test_solver_coupled_proxy_retry_setup_failures_preserve_primary_error()
    test_libuipc_batch_solver_syncs_contact_frame_and_checkpoint_on_rewind()
    test_libuipc_batch_solver_three_tier_capabilities_and_partial_reset()
    test_mujoco_ipc_partial_reset_in_place_and_preflight_validation()
    test_mujoco_ipc_s1_rollback_restores_public_targets_twists_and_overrides()
    test_mujoco_ipc_fault_isolation_matrix_s1_s2_s3_s4()
    test_mujoco_ipc_partial_reset_failure_latches_all_selected_shards_and_preserves_prior_faults()
    test_mujoco_ipc_session_end_to_end_s1_s2_preflight_and_partial_reset_failure()
    test_mujoco_ipc_post_rollback_diagnostics_failure_escalates_s3_without_escape()
    test_mujoco_ipc_first_failure_diagnostics_error_preserves_primary_and_closes_checkpoint()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
