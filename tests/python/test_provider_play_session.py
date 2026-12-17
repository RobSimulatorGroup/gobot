from __future__ import annotations

from types import SimpleNamespace

import gobot


class FakeProvider:
    def __init__(self) -> None:
        self.steps = 0
        self.closed = False
        self.capabilities = SimpleNamespace(name="Newton", device="cuda:0", graph_capture=True)
        self.num_envs = 4
        self.capacities = {"nconmax": 64}
        self.graph_captured = True
        self._last_robot_view_joint_count = 43

    def step(self, *, nsteps: int = 1) -> None:
        self.steps += nsteps

    def close(self) -> None:
        self.closed = True


class FakeContext:
    def __init__(self) -> None:
        self.token = 41
        self.callbacks = None
        self.ended = []
        self.diagnostics = []

    def _begin_external_simulation(self, *callbacks):
        self.callbacks = callbacks
        return self.token

    def _reset_external_simulation(self, token: int) -> bool:
        assert token == self.token
        self.callbacks[1]()
        self.callbacks[2]()
        return True

    def _end_external_simulation(self, token: int) -> bool:
        self.ended.append(token)
        self.callbacks[3]()
        return True

    def _sync_external_simulation(self, token: int) -> bool:
        assert token == self.token
        self.callbacks[2]()
        return True

    def _set_external_simulation_diagnostics(self, token: int, values: dict) -> bool:
        assert token == self.token
        self.diagnostics.append(values)
        return True


class FailingEndContext(FakeContext):
    def _end_external_simulation(self, token: int) -> bool:
        assert token == self.token
        raise RuntimeError("external end failed")


def assert_raises(expected: type[BaseException], callback) -> BaseException:
    try:
        callback()
    except expected as error:
        return error
    raise AssertionError(f"expected {expected.__name__}")


def test_parameter_validation() -> None:
    provider = FakeProvider()
    context = FakeContext()
    for fixed_dt in (float("nan"), float("inf"), float("-inf"), 0.0, -0.1):
        assert_raises(
            ValueError,
            lambda value=fixed_dt: gobot.sim.ProviderPlaySession(
                context, provider, fixed_dt=value
            ),
        )
    assert_raises(
        TypeError,
        lambda: gobot.sim.ProviderPlaySession(
            context, provider, fixed_dt=0.005, max_sub_steps=1.5
        ),
    )
    for max_sub_steps in (True, 0, -1):
        assert_raises(
            ValueError,
            lambda value=max_sub_steps: gobot.sim.ProviderPlaySession(
                context, provider, fixed_dt=0.005, max_sub_steps=value
            ),
        )


def test_close_failure_still_closes_provider() -> None:
    provider = FakeProvider()
    session = gobot.sim.ProviderPlaySession(
        FailingEndContext(), provider, fixed_dt=0.005
    ).start()

    error = assert_raises(RuntimeError, session.close)
    assert "external end failed" in str(error)
    assert provider.closed
    assert not session.running
    session.close()


def test_wrapper_delegates_diagnostics_and_contacts() -> None:
    class KwargsContext(FakeContext):
        def __init__(self) -> None:
            super().__init__()
            self.extra_kwargs = {}

        def _begin_external_simulation(self, *callbacks, **kwargs):
            self.extra_kwargs = dict(kwargs)
            return super()._begin_external_simulation(*callbacks)

    class InnerProvider:
        def __init__(self) -> None:
            self.capabilities = SimpleNamespace(name="MuJoCoWarp", device="cuda:0", graph_capture=True)
            self.num_envs = 1
            self.capacities = {"nconmax": 64, "njmax": 500}
            self.graph_captured = True
            self.controlled_joint_count = 29
            self.contacts_enabled = False

        def enable_contact_snapshots(self) -> None:
            self.contacts_enabled = True

        def contact_snapshot(self, environments):
            return {"geometries": [], "pairs": [], "sample_dt": 0.005, "envs": list(environments)}

    class MinimalPlaybackWrapper:
        def __init__(self, inner: InnerProvider) -> None:
            self.env = SimpleNamespace(provider=inner)
            self.steps = 0

        def step(self, *, nsteps: int = 1) -> None:
            self.steps += nsteps

    inner = InnerProvider()
    wrapper = MinimalPlaybackWrapper(inner)
    context = KwargsContext()
    session = gobot.sim.ProviderPlaySession(
        context,
        wrapper,
        fixed_dt=0.02,
        reset=lambda: None,
        sync_scene=lambda: None,
        close_provider=False,
        contact_roots={0: "root_node"},
    ).start()
    try:
        assert inner.contacts_enabled is True
        assert callable(context.extra_kwargs["contact_snapshot"])
        assert context.extra_kwargs["contact_roots"] == {0: "root_node"}
        assert context.extra_kwargs["contact_snapshot"]([0])["envs"] == [0]
        assert context.diagnostics[-1] == {
            "provider_name": "MuJoCoWarp",
            "device": "cuda:0",
            "environment_count": 1,
            "controlled_joint_count": 29,
            "capacities": '{"nconmax":64,"njmax":500}',
            "graph_status": "Captured",
            "status": "Starting",
        }
    finally:
        session.close()

    # Sync provider without contact_snapshot rejects contact_roots clearly.
    assert_raises(
        ValueError,
        lambda: gobot.sim.ProviderPlaySession(
            KwargsContext(), FakeProvider(), fixed_dt=0.02, contact_roots={0: "root_node"}
        ).start(),
    )

    # Opting out via enable_contacts=False leaves contact_snapshot unwired.
    inner_disabled = InnerProvider()
    wrapper_disabled = MinimalPlaybackWrapper(inner_disabled)
    disabled_context = KwargsContext()
    disabled_session = gobot.sim.ProviderPlaySession(
        disabled_context,
        wrapper_disabled,
        fixed_dt=0.02,
        close_provider=False,
        enable_contacts=False,
    ).start()
    try:
        assert inner_disabled.contacts_enabled is False
        assert disabled_context.extra_kwargs == {}
    finally:
        disabled_session.close()


def test_mujoco_warp_contact_filter_handles_degenerate_zero_frame() -> None:
    import numpy as np
    from gobot.sim.providers.mujoco_warp_contacts import _filter_contact_pairs

    worldid = np.array([0, 0, 0, 0, 0], dtype=np.int32)
    geom = np.array([[1, 2], [1, 3], [1, 4], [1, 5], [1, 6]], dtype=np.int32)
    pos = np.zeros((5, 3), dtype=np.float32)
    # Row 0: valid near-unit float32 normal (slightly drifted)
    # Row 1: degenerate zero-frame grazing contact with zero wrench -> must be dropped
    # Row 2: zero-frame with non-zero wrench -> must be preserved so C++ rejects corruption
    # Row 3: NaN normal -> must be preserved so C++ rejects corruption
    # Row 4: inactive efc_address < 0 -> must be dropped
    normal = np.array(
        [
            [0.0, 0.0, 0.9995],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [np.nan, 0.0, 1.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    wrench = np.array(
        [
            [0.0, 0.0, 100.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 25.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 50.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    dist = np.array([-1e-4, -1e-8, -1e-4, -1e-4, -1e-4], dtype=np.float32)
    efc = np.array([[0, 1], [4, 5], [8, 9], [12, 13], [-1, -1]], dtype=np.int32)

    pairs = _filter_contact_pairs(worldid, geom, pos, normal, wrench, dist, efc)
    assert pairs.shape == (3, 16)
    assert [int(row[2]) for row in pairs] == [2, 4, 5]
    assert abs(float(np.linalg.norm(pairs[0, 6:9])) - 1.0) < 1e-12
    assert float(np.linalg.norm(pairs[1, 6:9])) == 0.0
    assert np.isnan(pairs[2, 6])


def main() -> int:
    test_parameter_validation()
    test_close_failure_still_closes_provider()
    test_wrapper_delegates_diagnostics_and_contacts()
    test_mujoco_warp_contact_filter_handles_degenerate_zero_frame()
    provider = FakeProvider()
    context = FakeContext()
    events: list[object] = []
    session = gobot.sim.ProviderPlaySession(
        context,
        provider,
        fixed_dt=0.005,
        max_sub_steps=4,
        before_step=lambda dt: events.append(("step", dt)),
        reset=lambda: events.append("reset"),
        sync_scene=lambda: events.append("sync"),
    ).start()

    assert session.running
    assert context.diagnostics[-1] == {
        "provider_name": "Newton",
        "device": "cuda:0",
        "environment_count": 4,
        "controlled_joint_count": 43,
        "capacities": '{"nconmax":64}',
        "graph_status": "Captured",
        "status": "Starting",
    }
    session.set_status("Running")
    assert context.diagnostics[-1]["status"] == "Running"
    step, reset, sync, close, fixed_dt, max_sub_steps = context.callbacks
    assert fixed_dt == 0.005
    assert max_sub_steps == 4
    step(fixed_dt)
    assert provider.steps == 1
    assert events == [("step", 0.005)]
    session.reset()
    assert events[-2:] == ["reset", "sync"]
    session.sync_scene()
    assert events[-1] == "sync"

    session.close()
    session.close()
    assert context.ended == [context.token]
    assert provider.closed
    assert not session.running
    close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
