from __future__ import annotations

import threading

import pytest

from gobot.sim import SimulationSession, SimulationStepError
from gobot._core import SimulationMicrostepResult


class Provider:
    num_envs = 2
    fixed_time_step = .004
    session_substeps = 2

    def __init__(self):
        self.calls = 0
        self.fail_at = 0
        self.close_calls = 0
        self.commands = []
        self.resets = []

    def advance_microstep(self, dt, actions):
        self.calls += 1
        self.commands.append(actions)
        values = []
        for _ in range(self.num_envs):
            value = SimulationMicrostepResult()
            if self.calls == self.fail_at:
                value.error = "injected Newton failure; microstep rolled back"
                value.failure_stage = "contact"
            else:
                value.completed = True
                value.advanced_time = dt
            values.append(value)
        return values

    def reset(self, mask):
        self.resets.append(mask)

    def close(self):
        self.close_calls += 1


def test_partial_progress_and_exception_share_the_cpp_clock():
    provider = Provider()
    provider.fail_at = 4
    with SimulationSession(provider) as session:
        with pytest.raises(SimulationStepError) as error:
            session.step("command", nsteps=3)
        result = error.value.result
        assert result is session.last_result
        assert result.environments[0].completed_microsteps == 3
        assert result.environments[0].completed_ticks == 1
        assert result.environments[0].advanced_time == pytest.approx(.006)
        assert session.clocks[0].time == pytest.approx(.006)
        assert provider.commands == ["command", None, None, None]
        with pytest.raises(RuntimeError, match="Reset faulted"):
            session.step()
        session.reset()
        assert session.step().completed
        assert session.clocks[0].time == pytest.approx(.004)
    assert provider.close_calls == 1


def test_reset_selection_noop_and_validation():
    provider = Provider()
    with SimulationSession(provider) as session:
        session.step(nsteps=2)
        session.reset([])
        assert provider.resets == []
        session.reset([1])
        assert provider.resets == [[False, True]]
        assert session.clocks[0].tick == 2
        assert session.clocks[1].tick == 0
        for invalid in ([0, 0], [2], [-1], [True]):
            with pytest.raises((ValueError, TypeError)):
                session.reset(invalid)
        assert len(provider.resets) == 1
        for invalid in (0, -1, True, 1.5):
            with pytest.raises((ValueError, TypeError, OverflowError)):
                session.step(nsteps=invalid)


def test_session_rejects_cross_thread_access():
    provider = Provider()
    errors = []
    with SimulationSession(provider) as session:
        def run():
            try:
                session.step()
            except RuntimeError as error:
                errors.append(str(error))
        thread = threading.Thread(target=run)
        thread.start()
        thread.join(timeout=2)
        assert not thread.is_alive()
        assert errors == ["SimulationSession must be used on its owner thread"]
        assert provider.calls == 0


@pytest.mark.parametrize("substeps", [0, -1, True, 1.5])
def test_substeps_reject_invalid_configuration(substeps):
    provider = Provider()
    provider.session_substeps = substeps
    with pytest.raises((ValueError, TypeError)):
        SimulationSession(provider)
    assert provider.calls == 0


def test_preflight_validate_reset_rejection_has_zero_side_effects():
    from gobot.sim import ProviderCapabilities

    class ShardAlignedProvider(Provider):
        num_envs = 4
        session_substeps = 1
        fixed_time_step = .002
        capabilities = ProviderCapabilities(
            "shard-aligned-fake",
            "cpu",
            False,
            False,
            False,
            True,
            reset_scope="shard_aligned",
        )

        def validate_reset(self, mask):
            if any(mask) and not all(mask):
                if mask[0] != mask[1] or mask[2] != mask[3]:
                    raise NotImplementedError(
                        "partial reset is unsupported within a shard"
                    )

    provider = ShardAlignedProvider()
    with SimulationSession(provider) as session:
        assert session.step(nsteps=2).completed
        with pytest.raises(NotImplementedError, match="within a shard"):
            session.reset([0])
        assert provider.resets == []
        assert all(not clock.faulted for clock in session.clocks)
        assert all(clock.tick == 2 and clock.episode == 0 for clock in session.clocks)
        # Subsequent stepping still succeeds with zero clock/fault pollution.
        assert session.step(nsteps=1).completed
        assert all(clock.tick == 3 for clock in session.clocks)
        # Shard-aligned subset reset succeeds.
        session.reset([2, 3])
        assert session.clocks[0].tick == 3 and session.clocks[1].tick == 3
        assert session.clocks[2].tick == 0 and session.clocks[2].episode == 1
        assert session.clocks[3].tick == 0 and session.clocks[3].episode == 1

    # Fallback check: provider with capabilities.reset_scope == "full_batch_only"
    # and no custom validate_reset method still rejects partial reset cleanly.
    class FullOnlyProvider(Provider):
        num_envs = 2
        session_substeps = 1
        fixed_time_step = .002
        capabilities = ProviderCapabilities(
            "full-only-fake",
            "cpu",
            False,
            False,
            False,
            True,
            reset_scope="full_batch_only",
        )

    full_only = FullOnlyProvider()
    with SimulationSession(full_only) as session:
        assert session.step().completed
        with pytest.raises(NotImplementedError, match="full-batch reset"):
            session.reset([0])
        assert full_only.resets == []
        assert all(not clock.faulted for clock in session.clocks)
        assert session.step().completed

    # Controller validate_reset rejection also leaves clocks/faults untouched.
    class RejectingController:
        def step(self, dt):
            return None

        def validate_reset(self, environments):
            if tuple(environments) == (0,):
                raise ValueError("controller rejected partial reset")

        def reset(self, environments):
            raise AssertionError("controller.reset must not run on validation failure")

    guarded = Provider()
    guarded.session_substeps = 1
    with SimulationSession(guarded, controller=RejectingController()) as session:
        assert session.step().completed
        with pytest.raises(ValueError, match="controller rejected"):
            session.reset([0])
        assert guarded.resets == []
        assert all(not clock.faulted for clock in session.clocks)
        assert session.step().completed


def test_s1_stateful_controller_transaction_contract_and_s2_sync():
    class S1S2Provider:
        num_envs = 2
        fixed_time_step = .002
        session_substeps = 1

        def __init__(self, mode: str) -> None:
            self.mode = mode  # "s1" or "s2"
            self.calls = 0
            self.fail_at = 2
            self.escalated_reasons: list[str] = []
            self.latched_faults: list[tuple[int, ...]] = []
            self.resets: list[list[bool]] = []

        def advance_microstep(self, dt, actions):
            self.calls += 1
            values = [SimulationMicrostepResult(), SimulationMicrostepResult()]
            if self.calls == self.fail_at:
                if self.mode == "s1":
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
                else:
                    values[0].completed = True
                    values[0].advanced_time = dt
                    values[0].state_valid = True
                    values[0].requires_reset = False

                    values[1].completed = False
                    values[1].advanced_time = 0.0
                    values[1].state_valid = False
                    values[1].requires_reset = True
                    values[1].error = "shard 1 Newton limit"
                    values[1].failure_stage = "StepIpc"
                    values[1].failing_shard = 1
                return values
            for value in values:
                value.completed = True
                value.advanced_time = dt
                value.state_valid = True
            return values

        def escalate_full_fault(self, reason: str):
            self.escalated_reasons.append(reason)

        def latch_environment_faults(self, environments, reason: str):
            self.latched_faults.append(tuple(environments))

        def reset(self, mask):
            self.resets.append(list(mask))

        def close(self):
            pass

    # (a) Non-transactional stateful controller on S1 -> conservative full-batch escalation.
    class PlainStatefulController:
        def __init__(self):
            self.steps = [0, 0]

        def step(self, dt):
            self.steps = [v + 1 for v in self.steps]
            return list(self.steps)

        def reset(self, environments):
            for env in environments:
                self.steps[env] = 0

    provider = S1S2Provider("s1")
    ctrl = PlainStatefulController()
    with SimulationSession(provider, controller=ctrl) as session:
        assert session.step().completed
        assert ctrl.steps == [1, 1]
        with pytest.raises(SimulationStepError) as exc_info:
            session.step()
        envs = exc_info.value.result.environments
        assert all(not e.completed and not e.state_valid and e.requires_reset for e in envs)
        assert all(clock.faulted for clock in session.clocks)
        assert all(clock.tick == 1 for clock in session.clocks)
        assert len(provider.escalated_reasons) == 1
        assert "checkpoint rollback" in provider.escalated_reasons[0]

    # (b) Transactional stateful controller on S1 -> exact rewind + isolated recovery.
    class TransactionalController:
        def __init__(self, *, fail_rewind: bool = False):
            self.steps = [0, 0]
            self.fail_rewind = fail_rewind
            self.committed = 0
            self.rewound = 0

        def capture_checkpoint(self):
            return list(self.steps)

        def rewind_checkpoint(self, snapshot):
            if self.fail_rewind:
                raise RuntimeError("controller rewind boom")
            self.steps = list(snapshot)
            self.rewound += 1

        def commit_checkpoint(self, snapshot):
            self.committed += 1

        def step(self, dt):
            self.steps = [v + 1 for v in self.steps]
            return list(self.steps)

        def reset(self, environments):
            for env in environments:
                self.steps[env] = 0

    provider = S1S2Provider("s1")
    ctrl = TransactionalController()
    with SimulationSession(provider, controller=ctrl) as session:
        assert session.step().completed
        assert ctrl.steps == [1, 1]
        assert ctrl.committed == 1
        with pytest.raises(SimulationStepError) as exc_info:
            session.step()
        envs = exc_info.value.result.environments
        assert not envs[0].completed and envs[0].state_valid and not envs[0].requires_reset
        assert not envs[1].completed and envs[1].state_valid and envs[1].requires_reset
        assert not session.clocks[0].faulted and session.clocks[0].tick == 1
        assert session.clocks[1].faulted and session.clocks[1].tick == 1
        assert ctrl.steps == [1, 1]
        assert ctrl.rewound == 1
        assert ctrl.committed == 2
        assert provider.escalated_reasons == []

        session.reset([1])
        assert ctrl.steps == [1, 0]
        assert not session.clocks[0].faulted and session.clocks[0].tick == 1
        assert not session.clocks[1].faulted and session.clocks[1].tick == 0
        assert session.clocks[1].episode == 1

        assert session.step().completed
        assert ctrl.steps == [2, 1]
        assert [c.tick for c in session.clocks] == [2, 1]

    # (c) Transactional controller whose rewind_checkpoint raises -> full-batch escalation.
    provider = S1S2Provider("s1")
    ctrl = TransactionalController(fail_rewind=True)
    with SimulationSession(provider, controller=ctrl) as session:
        assert session.step().completed
        with pytest.raises(SimulationStepError) as exc_info:
            session.step()
        envs = exc_info.value.result.environments
        assert all(not e.state_valid and e.requires_reset for e in envs)
        assert all(clock.faulted for clock in session.clocks)
        assert len(provider.escalated_reasons) == 1
        assert "controller rewind boom" in provider.escalated_reasons[0]

    # (d) Explicitly stateless controller allows S1 without checkpoint hooks.
    class StatelessController:
        stateless = True

        def step(self, dt):
            return "constant"

        def reset(self, environments):
            pass

    provider = S1S2Provider("s1")
    with SimulationSession(provider, controller=StatelessController()) as session:
        assert session.step().completed
        with pytest.raises(SimulationStepError):
            session.step()
        assert not session.clocks[0].faulted
        assert session.clocks[1].faulted
        assert provider.escalated_reasons == []

    # (e) S2: healthy env advances +dt together with stateful controller (no rewind).
    provider = S1S2Provider("s2")
    ctrl = TransactionalController()
    with SimulationSession(provider, controller=ctrl) as session:
        assert session.step().completed
        with pytest.raises(SimulationStepError):
            session.step()
        assert not session.clocks[0].faulted and session.clocks[0].tick == 2
        assert session.clocks[1].faulted and session.clocks[1].tick == 1
        assert ctrl.steps == [2, 2]
        assert ctrl.rewound == 0
        assert ctrl.committed == 2
        session.reset([1])
        assert ctrl.steps == [2, 0]
        assert session.step().completed
        assert ctrl.steps == [3, 1]
        assert [c.tick for c in session.clocks] == [3, 1]


def test_controller_reset_failure_synchronizes_provider_and_session_faults():
    class LatchingProvider(Provider):
        session_substeps = 1
        fixed_time_step = .002

        def __init__(self):
            super().__init__()
            self.latched = []

        def latch_environment_faults(self, environments, reason: str):
            self.latched.append((tuple(environments), reason))

    class FailingResetController:
        def step(self, dt):
            return None

        def reset(self, environments):
            raise RuntimeError("controller reset failure")

    provider = LatchingProvider()
    with SimulationSession(provider, controller=FailingResetController()) as session:
        assert session.step().completed
        with pytest.raises(RuntimeError, match="controller reset failure"):
            session.reset([1])
        assert not session.clocks[0].faulted
        assert session.clocks[1].faulted
        assert len(provider.latched) == 1
        assert provider.latched[0][0] == (1,)
        assert "controller reset failure" in provider.latched[0][1]
