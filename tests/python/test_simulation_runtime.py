from __future__ import annotations

import gc
import threading
import time

import numpy as np
import pytest

from gobot.sim import (
    AsyncSimulationSession,
    ProviderCapabilities,
    RuntimeComponents,
    SimulationRuntimeSpec,
)
from gobot._core import SimulationMicrostepResult


class Probe:
    def __init__(self):
        self.events = []
        self.entered = threading.Event()
        self.release = threading.Event()
        self.release.set()
        self.resets = []
        self.calls = 0


_probe = None


class Provider:
    num_envs = 2
    fixed_time_step = .002

    def __init__(self, fail_at=0):
        self.probe = _probe
        self.fail_at = fail_at
        self.probe.events.append(("build", threading.get_ident()))
        self.arrays = {"positions": np.zeros((2, 3))}

    def step(self, actions=None, *, nsteps=1):
        self.probe.events.append(("step", threading.get_ident()))
        self.probe.entered.set()
        assert self.probe.release.wait(timeout=5)
        self.probe.calls += 1
        if self.probe.calls == self.fail_at:
            raise RuntimeError("injected solver failure")
        self.arrays["positions"] += 1

    def reset(self, mask):
        self.probe.events.append(("reset", threading.get_ident()))
        self.probe.resets.append(mask)
        self.arrays["positions"][mask] = 0

    def contact_snapshot(self, environments):
        if not getattr(self.probe, "contacts", False):
            return None
        pairs = []
        for env in range(self.num_envs):
            if self.arrays["positions"][env, 0]:
                other = 99 if getattr(self.probe, "bad_contact", False) else 1
                pairs.append([env, 0, other, 1, 2, 0, 0, 0, 1, 3, 4, 100 + env,
                              0, 0, 0, -0.001])
        return {"geometries": [("", "ground", "floor"), ("robot", "foot", "sole")],
                "pairs": np.asarray(pairs).reshape(-1, 16), "sample_dt": .002}

    def close(self):
        self.probe.events.append(("close", threading.get_ident()))

    def __del__(self):
        self.probe.events.append(("destroy", threading.get_ident()))


def make_provider(fail_at=0):
    return Provider(fail_at)


def fail_factory():
    raise RuntimeError("injected build failure")


def binary_factory(payload):
    assert payload == {"blob": b"\x00\xffmesh", "tag": {"kind": "bytes", "value": "authored"}}
    return Provider()


class _ShardAlignedAsyncProvider:
    num_envs = 4
    fixed_time_step = .002
    capabilities = ProviderCapabilities(
        "async-shard-aligned",
        "cpu",
        False,
        False,
        False,
        True,
        reset_scope="shard_aligned",
    )

    def __init__(self):
        self.probe = _probe
        self.arrays = {"positions": np.zeros((4, 3))}

    def step(self, actions=None, *, nsteps=1):
        self.probe.calls += 1
        self.arrays["positions"] += 1

    def validate_reset(self, mask):
        if any(mask) and not all(mask):
            if mask[0] != mask[1] or mask[2] != mask[3]:
                raise NotImplementedError(
                    "partial reset is unsupported within a shard"
                )

    def reset(self, mask):
        self.probe.resets.append(list(mask))
        self.arrays["positions"][mask] = 0

    def close(self):
        pass


def make_shard_aligned_provider():
    return _ShardAlignedAsyncProvider()


class _AsyncS1Provider:
    num_envs = 2
    fixed_time_step = .002
    session_substeps = 1

    def __init__(self):
        self.probe = _probe
        self.calls = 0
        self.arrays = {"positions": np.zeros((2, 3))}

    def advance_microstep(self, dt, actions):
        self.calls += 1
        values = [SimulationMicrostepResult(), SimulationMicrostepResult()]
        if self.calls == 2:
            values[0].completed = False
            values[0].advanced_time = 0.0
            values[0].state_valid = True
            values[0].requires_reset = False
            values[0].error = "shard 1 Newton limit"
            values[0].failure_stage = "StepIpc"

            values[1].completed = False
            values[1].advanced_time = 0.0
            values[1].state_valid = True
            values[1].requires_reset = True
            values[1].error = "shard 1 Newton limit"
            values[1].failure_stage = "StepIpc"
            values[1].failing_shard = 1
            return values
        for env, value in enumerate(values):
            value.completed = True
            value.advanced_time = dt
            value.state_valid = True
            self.arrays["positions"][env] = actions[env]
        return values

    def escalate_full_fault(self, reason):
        self.probe.events.append(("escalated", reason))

    def reset(self, mask):
        self.probe.resets.append(list(mask))
        self.arrays["positions"][mask] = 0

    def close(self):
        pass


class _AsyncPlainController:
    def __init__(self):
        self.steps = [0, 0]

    def apply_commands(self, commands):
        pass

    def step(self, dt):
        self.steps = [v + 1 for v in self.steps]
        return list(self.steps)

    def reset(self, environments):
        for env in environments:
            self.steps[env] = 0


class _AsyncTransactionalController(_AsyncPlainController):
    def capture_checkpoint(self):
        return list(self.steps)

    def rewind_checkpoint(self, snapshot):
        self.steps = list(snapshot)

    def commit_checkpoint(self, snapshot):
        pass


def make_async_s1_components(transactional: bool):
    controller = (
        _AsyncTransactionalController()
        if transactional
        else _AsyncPlainController()
    )
    return RuntimeComponents(provider=_AsyncS1Provider(), controller=controller)


class _AsyncObservedMuJoCoIpcProvider:
    """Thin delegating wrapper to record real MuJoCoIpcProvider state on the worker thread."""

    def __init__(self, inner, native, raw_ipc, probe, *, mode: str):
        self._inner = inner
        self._native = native
        self._raw_ipc = raw_ipc
        self._probe = probe
        self._mode = mode
        self._step_calls = 0

    def __getattr__(self, name: str):
        return getattr(self._inner, name)

    @property
    def arrays(self):
        return {
            "positions": np.asarray(
                self._inner.arrays["qpos"].detach().cpu(), dtype=np.float32
            )
        }

    def advance_microstep(self, dt: float, actions=None):
        self._step_calls += 1
        if self._step_calls == 2:
            self._native.inject_step_fail[1] = (
                "shard_local",
                2,
                "strict Newton limit on shard 1",
            )
            if self._mode == "post_rollback_diag_fail":
                self._native.fail_diagnostics_errors = [
                    None,
                    None,
                    "async post-rollback diag boom",
                ]
            elif self._mode == "first_failure_diag_fail":
                self._native.fail_diagnostics_errors = [
                    "async first failure diag boom"
                ]
            elif self._mode == "first_failure_all_shard_diag_fail":
                self._native.fail_all_shard_diagnostics_errors = [
                    "async first failure shard diag boom"
                ]
        escaped = False
        try:
            return self._inner.advance_microstep(dt, actions)
        except Exception:
            escaped = True
            raise
        finally:
            if self._step_calls == 2:
                self._probe.events.append(
                    (
                        "after_fail_step",
                        {
                            "escaped": escaped,
                            "faulted_environments": self._inner.faulted_environments(),
                            "phase": self._inner.coupler.phase,
                            "native_checkpoint_active": (
                                self._native.checkpoint_frames is not None
                            ),
                            "solver_checkpoint_active": (
                                self._raw_ipc._checkpoint_frame is not None
                            ),
                            "wrenches_zero": bool(
                                (self._inner.coupler._applied_wrenches == 0.0)
                                .all()
                                .item()
                            ),
                            "last_failure_diag": dict(
                                self._inner.coupler.last_failure_diagnostics
                            ),
                        },
                    )
                )

    def validate_reset(self, mask):
        return self._inner.validate_reset(mask)

    def faulted_environments(self):
        return self._inner.faulted_environments()

    def escalate_full_fault(self, reason: str):
        return self._inner.escalate_full_fault(reason)

    def latch_environment_faults(self, environments, reason: str):
        return self._inner.latch_environment_faults(environments, reason)

    def reset(self, mask):
        return self._inner.reset(mask)

    def close(self):
        return self._inner.close()


def make_async_mujoco_ipc_diag_fail_components(
    mode: str, retry_enabled: bool = False
):
    import torch
    from gobot.ipc import LibuipcBatchConfig, LibuipcBatchSolver
    from gobot.sim.providers.mujoco_ipc import (
        MuJoCoIpcConfig,
        MuJoCoIpcConvergencePolicy,
        MuJoCoIpcProvider,
    )
    from test_mujoco_ipc_provider import (
        _FakeMaskedRigidSolver,
        _FakeV8NativeSession,
        _artifact,
    )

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
    wrapped = _AsyncObservedMuJoCoIpcProvider(
        provider, native, ipc, _probe, mode=mode
    )

    class _TxTorchController:
        def __init__(self) -> None:
            self.steps = [0, 0]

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

    return RuntimeComponents(provider=wrapped, controller=_TxTorchController())


@pytest.fixture
def probe():
    global _probe
    _probe = Probe()
    yield _probe
    _probe.release.set()


def await_result(session):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        result = session.poll()
        if result is not None:
            return result
        time.sleep(.001)
    raise AssertionError("simulation completion timeout")


def spec(**arguments):
    return SimulationRuntimeSpec(__name__ + ":make_provider", arguments)


def test_provider_lifecycle_uses_one_worker_and_held_views_survive_close(probe):
    session = AsyncSimulationSession(spec(), fields=("positions",), max_hz=1e9)
    try:
        installed = await_result(session)
        assert installed.error == ""
        assert session.info.provider_name == "Provider"
        assert session.info.environment_count == 2
        assert session.info.fixed_time_step == pytest.approx(.002)
        snapshot = installed.snapshot
        original = np.asarray(snapshot.buffer("positions"))
        assert original.shape == (1, 3)
        assert not original.flags.writeable
        assert session.submit()
        stepped = await_result(session)
        assert stepped.step.completed
        assert stepped.clocks[0].time == pytest.approx(.002)
        assert np.asarray(stepped.snapshot.buffer("positions")).tolist() == [[1, 1, 1]]
        assert original.tolist() == [[0, 0, 0]]
        assert session.reset([1])
        reset = await_result(session)
        assert reset.clocks[0].tick == 1
        assert reset.clocks[1].tick == 0
        assert probe.resets == [[False, True]]
    finally:
        session.shutdown()
    assert original.tolist() == [[0, 0, 0]]
    assert {name for name, _ in probe.events} == {"build", "step", "reset", "close", "destroy"}
    threads = {thread for _, thread in probe.events}
    assert len(threads) == 1
    assert threading.get_ident() not in threads


def test_reset_during_solve_discards_old_epoch_and_stop_does_not_join(probe):
    session = AsyncSimulationSession(spec(), fields=("positions",))
    try:
        await_result(session)
        probe.release.clear()
        assert session.submit()
        assert probe.entered.wait(timeout=2)
        assert not session.submit()
        assert session.reset()
        assert session.epoch == 2
        probe.release.set()
        result = await_result(session)
        assert result.operation == "reset"
        assert result.epoch == 2
        assert result.clocks[0].time == 0
        probe.entered.clear()
        probe.release.clear()
        assert session.submit()
        assert probe.entered.wait(timeout=2)
        start = time.monotonic()
        session.close()
        assert time.monotonic() - start < .1
        assert session.poll() is None
    finally:
        probe.release.set()
        session.shutdown()


def test_partial_failure_preserves_progress_and_requires_reset(probe):
    session = AsyncSimulationSession(spec(fail_at=3), fields=("positions",))
    try:
        await_result(session)
        assert session.submit(nsteps=4)
        failed = await_result(session)
        assert not failed.step.completed
        assert failed.step.environments[0].advanced_time == pytest.approx(.004)
        assert failed.clocks[0].tick == 2
        assert failed.clocks[0].faulted
        assert failed.snapshot is None
        assert "injected solver failure" in failed.step.environments[0].error
        assert session.reset()
        await_result(session)
        assert session.submit()
        assert await_result(session).step.completed
    finally:
        session.shutdown()


def test_full_snapshot_pool_does_not_stop_physics(probe):
    session = AsyncSimulationSession(spec(), fields=("positions",), max_hz=1e9)
    try:
        # Retain only NumPy views: their buffer owners must lease the frames.
        views = [np.asarray(await_result(session).snapshot.buffer("positions"))]
        for _ in range(2):
            assert session.submit()
            views.append(np.asarray(await_result(session).snapshot.buffer("positions")))
        assert session.submit()
        skipped = await_result(session)
        assert skipped.snapshot_skipped and skipped.snapshot is None
        assert skipped.clocks[0].tick == 3
        assert [view[0, 0] for view in views] == [0, 1, 2]
        views.pop()
        gc.collect()
        assert session.submit()
        assert await_result(session).snapshot is not None
    finally:
        session.shutdown()


def test_factory_failure_and_recipe_reject_live_objects(probe):
    with pytest.raises(TypeError):
        SimulationRuntimeSpec(__name__ + ":make_provider", {"context": object()})
    with pytest.raises(ValueError):
        SimulationRuntimeSpec("not a callable", {})
    session = AsyncSimulationSession(SimulationRuntimeSpec(__name__ + ":fail_factory", {}))
    try:
        result = await_result(session)
        assert "injected build failure" in result.error
        assert not session.ready
        assert not session.submit()
    finally:
        session.shutdown()


def test_binary_artifact_transport_preserves_bytes_and_authored_tag_keys(probe):
    recipe = SimulationRuntimeSpec(__name__ + ":binary_factory", {
        "payload": {"blob": b"\x00\xffmesh", "tag": {"kind": "bytes", "value": "authored"}}})
    session = AsyncSimulationSession(recipe)
    try:
        assert await_result(session).error == ""
    finally:
        session.shutdown()


def test_subscription_during_solve_preserves_completion_and_coalesces_selection(probe):
    session = AsyncSimulationSession(spec(), fields=("positions",), max_hz=1e9)
    try:
        await_result(session)
        probe.release.clear()
        assert session.submit()
        assert probe.entered.wait(timeout=2)
        assert session.subscribe([], environments=[0])
        assert session.subscribe(["positions"], environments=[1])
        assert not session.ready
        probe.release.set()
        stepped = await_result(session)
        assert stepped.operation == "step" and stepped.clocks[0].tick == 1
        changed = await_result(session)
        assert changed.operation == "subscribe"
        assert changed.clocks[0].tick == 1
        assert changed.snapshot.environments == [1]
        assert np.asarray(changed.snapshot.buffer("positions")).tolist() == [[1, 1, 1]]
        assert session.ready
    finally:
        probe.release.set()
        session.shutdown()


def test_play_rejects_runtime_timestep_mismatch_before_first_physics_step(probe):
    from gobot.sim import ProviderPlaySession
    from test_provider_play_session import FakeContext

    class AsyncContext(FakeContext):
        def _begin_external_simulation(self, *callbacks, **asynchronous):
            self.asynchronous = asynchronous
            return super()._begin_external_simulation(*callbacks)

    context = AsyncContext()
    session = AsyncSimulationSession(spec())
    play = ProviderPlaySession(context, session, fixed_dt=.004).start()
    try:
        deadline = time.monotonic() + 5
        with pytest.raises(ValueError, match="timestep differs"):
            while time.monotonic() < deadline:
                context.asynchronous["poll"]()
                time.sleep(.001)
        assert probe.calls == 0
    finally:
        play.close()
        session.shutdown()


def test_typed_contacts_share_snapshot_epoch_selection_and_reset(probe):
    probe.contacts = True
    session = AsyncSimulationSession(spec(), fields=("positions",), environments=(1,), max_hz=1e9)
    try:
        initial = await_result(session)
        assert initial.snapshot.contacts == []
        assert session.submit()
        stepped = await_result(session)
        contacts = stepped.snapshot.contacts
        assert len(contacts) == 1
        contact = contacts[0]
        assert contact.environment == 1
        assert contact.body.robot_name == "robot" and contact.body.link_name == "foot"
        assert contact.other_body.shape_name == "floor"
        np.testing.assert_allclose(contact.force, [3, 4, 101])
        assert contact.normal_impulse == pytest.approx(.202)
        assert session.reset()
        reset = await_result(session)
        assert reset.snapshot.epoch > stepped.snapshot.epoch
        assert reset.snapshot.contacts == []
        assert stepped.snapshot.contacts[0].force == contact.force
    finally:
        session.shutdown()


def test_async_preflight_reset_rejection_preserves_healthy_clocks(probe):
    session = AsyncSimulationSession(
        SimulationRuntimeSpec(__name__ + ":make_shard_aligned_provider", {}),
        fields=("positions",),
        environments=(0, 1, 2, 3),
        max_hz=1e9,
    )
    try:
        assert await_result(session).error == ""
        assert session.submit()
        stepped = await_result(session)
        assert stepped.step.completed
        assert [c.tick for c in stepped.clocks] == [1, 1, 1, 1]

        # Unaligned partial reset must reject cleanly with zero side effects.
        assert session.reset([0])
        rejected = await_result(session)
        assert rejected.operation == "reset"
        assert "within a shard" in rejected.error
        assert probe.resets == []
        assert all(not c.faulted for c in rejected.clocks)
        assert [c.tick for c in rejected.clocks] == [1, 1, 1, 1]
        assert [c.episode for c in rejected.clocks] == [0, 0, 0, 0]

        # Session stays healthy and accepts subsequent steps and aligned resets.
        assert session.submit()
        stepped2 = await_result(session)
        assert stepped2.step.completed
        assert [c.tick for c in stepped2.clocks] == [2, 2, 2, 2]

        assert session.reset([2, 3])
        aligned = await_result(session)
        assert aligned.error == ""
        assert [c.tick for c in aligned.clocks] == [2, 2, 0, 0]
        assert [c.episode for c in aligned.clocks] == [0, 0, 1, 1]
        assert all(not c.faulted for c in aligned.clocks)
    finally:
        session.shutdown()


def test_async_s1_controller_transaction_and_conservative_escalation(probe):
    # 1. Non-transactional stateful controller on S1 escalates full batch.
    session = AsyncSimulationSession(
        SimulationRuntimeSpec(
            __name__ + ":make_async_s1_components", {"transactional": False}
        ),
        fields=("positions",),
        environments=(0, 1),
        max_hz=1e9,
    )
    try:
        assert await_result(session).error == ""
        assert session.submit()
        assert await_result(session).step.completed
        assert session.submit()
        failed = await_result(session)
        assert not failed.step.completed
        assert all(c.faulted for c in failed.clocks)
        assert all(not e.state_valid and e.requires_reset for e in failed.step.environments)
        assert any(tag == "escalated" for tag, _ in probe.events)
    finally:
        session.shutdown()

    # 2. Transactional stateful controller on S1 rewinds and isolates shard 1.
    probe.events.clear()
    probe.resets.clear()
    session = AsyncSimulationSession(
        SimulationRuntimeSpec(
            __name__ + ":make_async_s1_components", {"transactional": True}
        ),
        fields=("positions",),
        environments=(0, 1),
        max_hz=1e9,
    )
    try:
        assert await_result(session).error == ""
        assert session.submit()
        step1 = await_result(session)
        assert step1.step.completed
        assert np.asarray(step1.snapshot.buffer("positions"))[:, 0].tolist() == [1.0, 1.0]

        assert session.submit()
        failed = await_result(session)
        assert not failed.step.completed
        assert not failed.clocks[0].faulted and failed.clocks[0].tick == 1
        assert failed.clocks[1].faulted and failed.clocks[1].tick == 1
        assert not probe.events

        assert session.reset([1])
        reset = await_result(session)
        assert reset.error == ""
        assert not reset.clocks[0].faulted and reset.clocks[0].tick == 1
        assert not reset.clocks[1].faulted and reset.clocks[1].tick == 0
        assert reset.clocks[1].episode == 1
        # Release previous leased snapshots from the 3-slot pool before next step.
        step1 = failed = reset = None

        assert session.submit()
        resumed = await_result(session)
        assert resumed.step.completed
        assert [c.tick for c in resumed.clocks] == [2, 1]
        # Controller counter stayed in lockstep with clocks: env 0 -> 2, env 1 -> 1.
        assert np.asarray(resumed.snapshot.buffer("positions"))[:, 0].tolist() == [2.0, 1.0]
    finally:
        session.shutdown()


def test_bad_contact_is_presentation_failure_without_losing_physics_tick(probe):
    probe.contacts = True
    session = AsyncSimulationSession(spec(), max_hz=1e9)
    try:
        await_result(session)
        probe.bad_contact = True
        assert session.submit()
        result = await_result(session)
        assert result.step.completed
        assert result.clocks[0].tick == 1
        assert not result.clocks[0].faulted
        assert result.snapshot is None
        assert "geometry index" in result.presentation_error
    finally:
        session.shutdown()


@pytest.mark.parametrize(
    ("mode", "retry_enabled", "expected_diag_substring"),
    [
        ("post_rollback_diag_fail", False, "post-rollback diagnostics failed: async post-rollback diag boom"),
        ("first_failure_diag_fail", False, "failure diagnostics failed: async first failure diag boom"),
        ("first_failure_diag_fail", True, "failure diagnostics failed: async first failure diag boom"),
        ("first_failure_all_shard_diag_fail", True, "failure diagnostics failed: async first failure shard diag boom"),
    ],
)
def test_async_mujoco_ipc_diagnostics_failures_escalate_and_close_checkpoint(
    probe, mode, retry_enabled, expected_diag_substring
):
    pytest.importorskip("torch")
    session = AsyncSimulationSession(
        SimulationRuntimeSpec(
            __name__ + ":make_async_mujoco_ipc_diag_fail_components",
            {"mode": mode, "retry_enabled": retry_enabled},
        ),
        fields=("positions",),
        environments=(0, 1),
        max_hz=1e9,
    )
    try:
        assert await_result(session).error == ""
        assert session.submit()
        step1 = await_result(session)
        assert step1.step.completed
        assert [c.tick for c in step1.clocks] == [1, 1]

        assert session.submit()
        failed = await_result(session)
        assert not failed.step.completed
        assert [c.faulted for c in failed.clocks] == [True, True]
        assert [c.tick for c in failed.clocks] == [1, 1]
        assert failed.snapshot is None
        assert failed.snapshot_skipped is True
        assert "[0, 1]" in failed.presentation_error
        assert all(
            not e.completed
            and not e.state_valid
            and e.requires_reset
            and e.failure_stage == "StepIpc"
            and "strict Newton limit on shard 1" in e.error
            and expected_diag_substring in e.error
            for e in failed.step.environments
        )

        observed = [payload for tag, payload in probe.events if tag == "after_fail_step"]
        assert len(observed) == 1
        state = observed[0]
        assert state["escaped"] is False
        assert state["faulted_environments"] == (0, 1)
        assert state["phase"] == "Faulted"
        assert state["native_checkpoint_active"] is False
        assert state["solver_checkpoint_active"] is False
        assert state["wrenches_zero"] is True

        # Release leased snapshots before subscribe/reset checks.
        step1 = failed = None

        # Re-subscribing to faulted/invalid environments must NOT publish a snapshot.
        assert session.subscribe(["positions"], environments=[0, 1], max_hz=1e9)
        sub = await_result(session)
        assert sub.error == ""
        assert [c.faulted for c in sub.clocks] == [True, True]
        assert sub.snapshot is None
        assert sub.snapshot_skipped is True
        assert "[0, 1]" in sub.presentation_error
        sub = None

        # Partial reset of env 1 only: [0, 1] subscription must remain blocked (env 0 invalid),
        # while subscribing strictly to recovered env 1 must succeed.
        assert session.reset([1])
        partial = await_result(session)
        assert partial.error == ""
        assert [c.faulted for c in partial.clocks] == [True, False]
        assert partial.snapshot is None
        assert partial.snapshot_skipped is True
        assert "[0]" in partial.presentation_error
        partial = None

        assert session.subscribe(["positions"], environments=[1], max_hz=1e9)
        sub1 = await_result(session)
        assert sub1.error == ""
        assert sub1.presentation_error == ""
        assert sub1.snapshot_skipped is False
        assert sub1.snapshot is not None
        assert sub1.snapshot.environments == [1]
        sub1 = None

        # Full reset + subscribing back to [0, 1] restores complete snapshot publication & stepping.
        assert session.subscribe(["positions"], environments=[0, 1], max_hz=1e9)
        assert await_result(session).snapshot is None
        assert session.reset()
        reset = await_result(session)
        assert reset.error == ""
        assert reset.presentation_error == ""
        assert reset.snapshot_skipped is False
        assert reset.snapshot is not None
        assert [c.faulted for c in reset.clocks] == [False, False]
        assert [c.tick for c in reset.clocks] == [0, 0]
        reset = None

        assert session.submit()
        resumed = await_result(session)
        assert resumed.step.completed
        assert resumed.presentation_error == ""
        assert resumed.snapshot is not None
        assert [c.tick for c in resumed.clocks] == [1, 1]
    finally:
        session.shutdown()


class _AsyncSnapshotValidityProvider:
    """3-env async provider exercising S1 vs S2/S3 snapshot and contact publication rules."""

    num_envs = 3
    fixed_time_step = .002
    session_substeps = 1

    def __init__(self, mode: str):
        self.probe = _probe
        self.mode = mode
        self.calls = 0
        self.arrays = {"positions": np.zeros((3, 3), dtype=np.float64)}

    def advance_microstep(self, dt, actions):
        self.calls += 1
        values = [SimulationMicrostepResult() for _ in range(3)]
        if self.calls == 2 and self.mode == "s1":
            for env, v in enumerate(values):
                v.completed = False
                v.advanced_time = 0.0
                v.state_valid = True
                v.requires_reset = (env == 1)
                v.error = "shard 1 rolled back"
                v.failure_stage = "StepIpc"
                if env == 1:
                    v.failing_shard = 1
            return values
        if self.calls == 2 and self.mode == "s2_multi":
            self.arrays["positions"][0] += 1.0
            values[0].completed = True
            values[0].advanced_time = dt
            values[0].state_valid = True
            values[0].requires_reset = False
            for env in (1, 2):
                values[env].completed = False
                values[env].advanced_time = 0.0
                values[env].state_valid = False
                values[env].requires_reset = True
                values[env].error = f"shard {env} Newton limit"
                values[env].failure_stage = "StepIpc"
                values[env].failing_shard = env
            return values
        for env, v in enumerate(values):
            self.arrays["positions"][env] += 1.0
            v.completed = True
            v.advanced_time = dt
            v.state_valid = True
            v.requires_reset = False
        return values

    def contact_snapshot(self, environments):
        self.probe.events.append(("contact_snapshot", tuple(environments)))
        pairs = [
            [env, 0, 1, 1, 2, 0, 0, 0, 1, 3, 4, 50.0 + env, 0, 0, 0, -0.001]
            for env in environments
        ]
        return {
            "geometries": [("", "ground", "floor"), ("robot", "foot", "sole")],
            "pairs": np.asarray(pairs, dtype=np.float64).reshape(-1, 16),
            "sample_dt": .002,
        }

    def reset(self, mask):
        self.probe.resets.append(list(mask))
        self.arrays["positions"][mask] = 0.0

    def close(self):
        pass


def make_async_snapshot_validity_provider(mode: str):
    return _AsyncSnapshotValidityProvider(mode)


def test_async_snapshot_validity_contract_s1_vs_s2_and_contacts(probe):
    # 1. S1 (state_valid=True, requires_reset=True on shard 1): snapshot & contacts stay readable.
    session = AsyncSimulationSession(
        SimulationRuntimeSpec(
            __name__ + ":make_async_snapshot_validity_provider", {"mode": "s1"}
        ),
        fields=("positions",),
        environments=(0, 1, 2),
        max_hz=1e9,
    )
    try:
        assert await_result(session).snapshot is not None
        assert session.submit()
        step1 = await_result(session)
        assert step1.step.completed
        step1 = None

        assert session.submit()
        s1 = await_result(session)
        assert not s1.step.completed
        assert [c.faulted for c in s1.clocks] == [False, True, False]
        assert s1.presentation_error == ""
        assert s1.snapshot_skipped is False
        assert s1.snapshot is not None
        assert len(s1.snapshot.contacts) == 3
        s1 = None

        assert session.subscribe(["positions"], environments=[0, 1, 2], max_hz=1e9)
        sub_s1 = await_result(session)
        assert sub_s1.presentation_error == ""
        assert sub_s1.snapshot is not None
        assert len(sub_s1.snapshot.contacts) == 3
        sub_s1 = None

        assert session.reset([1])
        recovered = await_result(session)
        assert recovered.error == "" and recovered.presentation_error == ""
        assert recovered.snapshot is not None
        assert [c.faulted for c in recovered.clocks] == [False, False, False]
    finally:
        session.shutdown()

    # 2. S2 multi-shard failure (env 0 valid, envs 1 & 2 invalid): invalid envs never publish
    #    buffers or contacts, healthy env 0 stays subscribable, partial reset [1] enables [0, 1]
    #    while keeping [0, 1, 2] blocked until env 2 is also reset.
    probe.events.clear()
    probe.resets.clear()
    session = AsyncSimulationSession(
        SimulationRuntimeSpec(
            __name__ + ":make_async_snapshot_validity_provider", {"mode": "s2_multi"}
        ),
        fields=("positions",),
        environments=(0, 1, 2),
        max_hz=1e9,
    )
    try:
        assert await_result(session).snapshot is not None
        assert session.submit()
        step1 = await_result(session)
        assert step1.step.completed
        step1 = None

        contact_calls_before = len(probe.events)
        assert session.submit()
        s2 = await_result(session)
        assert not s2.step.completed
        assert [c.faulted for c in s2.clocks] == [False, True, True]
        assert [c.tick for c in s2.clocks] == [2, 1, 1]
        assert s2.snapshot is None
        assert s2.snapshot_skipped is True
        assert "[1, 2]" in s2.presentation_error
        assert len(probe.events) == contact_calls_before
        s2 = None

        # Subscribing strictly to healthy env 0 publishes env 0 buffer & contact cleanly.
        assert session.subscribe(["positions"], environments=[0], max_hz=1e9)
        sub0 = await_result(session)
        assert sub0.error == "" and sub0.presentation_error == ""
        assert sub0.snapshot_skipped is False
        assert sub0.snapshot is not None
        assert sub0.snapshot.environments == [0]
        assert np.asarray(sub0.snapshot.buffer("positions")).tolist() == [[2.0, 2.0, 2.0]]
        assert [c.environment for c in sub0.snapshot.contacts] == [0]
        sub0 = None

        # Re-subscribing to [0, 1, 2] blocks publication without touching contact_snapshot.
        contact_calls_before = len(probe.events)
        assert session.subscribe(["positions"], environments=[0, 1, 2], max_hz=1e9)
        sub_all_blocked = await_result(session)
        assert sub_all_blocked.snapshot is None
        assert sub_all_blocked.snapshot_skipped is True
        assert "[1, 2]" in sub_all_blocked.presentation_error
        assert len(probe.events) == contact_calls_before
        sub_all_blocked = None

        # Partial reset [1] while subscribed to [0, 1, 2] still blocks (env 2 invalid).
        assert session.reset([1])
        partial = await_result(session)
        assert partial.error == ""
        assert [c.faulted for c in partial.clocks] == [False, False, True]
        assert partial.snapshot is None
        assert partial.snapshot_skipped is True
        assert "[2]" in partial.presentation_error
        assert len(probe.events) == contact_calls_before
        partial = None

        # Subscribing to valid [0, 1] succeeds after partial recovery of env 1.
        assert session.subscribe(["positions"], environments=[0, 1], max_hz=1e9)
        sub01 = await_result(session)
        assert sub01.error == "" and sub01.presentation_error == ""
        assert sub01.snapshot is not None
        assert sub01.snapshot.environments == [0, 1]
        assert [c.environment for c in sub01.snapshot.contacts] == [0, 1]
        sub01 = None

        # Resetting remaining env 2 + re-subscribing [0, 1, 2] restores full publication & stepping.
        assert session.reset([2])
        done_reset = await_result(session)
        assert done_reset.error == "" and done_reset.presentation_error == ""
        assert done_reset.snapshot is not None
        done_reset = None

        assert session.subscribe(["positions"], environments=[0, 1, 2], max_hz=1e9)
        sub_all = await_result(session)
        assert sub_all.presentation_error == ""
        assert sub_all.snapshot is not None
        assert sub_all.snapshot.environments == [0, 1, 2]
        assert [c.environment for c in sub_all.snapshot.contacts] == [0, 1, 2]
        sub_all = None

        assert session.submit()
        resumed = await_result(session)
        assert resumed.step.completed
        assert resumed.presentation_error == ""
        assert resumed.snapshot is not None
        assert [c.tick for c in resumed.clocks] == [3, 1, 1]
    finally:
        session.shutdown()
