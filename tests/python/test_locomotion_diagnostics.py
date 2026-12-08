"""Unit tests for structured low-speed, turn-in-place, and stop-transition diagnostics."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from gobot.rl.locomotion.eval.assessment import rollout
from gobot.rl.locomotion.eval.diagnostics import (
    DEFAULT_G1_DIAGNOSTIC_SCENARIOS,
    DiagnosticScenarioSpec,
    OnnxDiagnosticPolicy,
    run_diagnostic_scenario,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _yaw_quat(yaw_rad: np.ndarray) -> np.ndarray:
    half = 0.5 * np.asarray(yaw_rad, dtype=np.float64)
    return np.stack(
        (np.cos(half), np.zeros_like(half), np.zeros_like(half), np.sin(half)),
        axis=1,
    ).astype(np.float32)


class _ScriptedDiagnosticEnv:
    """Deterministic fake environment returning scripted pre-reset transition states."""

    def __init__(self, *, num_envs: int, step_dt: float, init_pos_xy: np.ndarray, step_fn):
        self.num_envs = int(num_envs)
        self.step_dt = float(step_dt)
        self.cfg_obj = NS(robot=NS(feet=("left", "right")))
        self.terrain_grid_shape = (1, 1)
        self.terrain_type_names = ("flat",)
        self.terrain_origins = np.zeros((1, 3), dtype=np.float32)
        self.terrain_assignments = (np.zeros(self.num_envs, int), np.zeros(self.num_envs, int))
        self._init_pos_xy = np.asarray(init_pos_xy, dtype=np.float32).copy()
        self._step_fn = step_fn
        self._step = 0
        self.last_command = np.zeros(3, dtype=np.float32)

    def reset(self, seed=None):
        del seed
        self._step = 0

    def set_command(self, command):
        self.last_command = np.asarray(command, dtype=np.float32).copy()

    def get_observations(self):
        return {"actor": np.zeros((self.num_envs, 1), dtype=np.float32)}

    def locomotion_state(self):
        pos = np.zeros((self.num_envs, 3), dtype=np.float32)
        pos[:, :2] = self._init_pos_xy
        pos[:, 2] = 0.76
        return {
            "base_position": pos,
            "base_quaternion": _yaw_quat(np.zeros(self.num_envs)),
        }

    def step(self, action):
        del action
        idx = self._step
        self._step += 1
        pos_xy, yaw, vel_xy, wz, terminated, truncated, reason = self._step_fn(idx, self.last_command)
        pos = np.zeros((self.num_envs, 3), dtype=np.float32)
        pos[:, :2] = pos_xy
        pos[:, 2] = 0.76
        lin_vel = np.zeros((self.num_envs, 3), dtype=np.float32)
        lin_vel[:, :2] = vel_xy
        ang_vel = np.zeros((self.num_envs, 3), dtype=np.float32)
        ang_vel[:, 2] = wz
        state = {
            "base_position": pos,
            "base_quaternion": _yaw_quat(yaw),
            "base_linear_velocity_body": lin_vel,
            "base_angular_velocity_body": ang_vel,
            "foot_force": np.zeros((self.num_envs, 2, 3), dtype=np.float32),
            "foot_position": np.zeros((self.num_envs, 2, 3), dtype=np.float32),
            "foot_velocity": np.zeros((self.num_envs, 2, 3), dtype=np.float32),
            "base_clearance": np.full(self.num_envs, 0.76, dtype=np.float32),
        }
        return NS(
            terminated=np.asarray(terminated, dtype=bool),
            truncated=np.asarray(truncated, dtype=bool),
            info={"transition_state": state, "reset_reason": np.asarray(reason, dtype=np.int64)},
        )


def test_default_g1_diagnostic_scenarios_cover_required_matrix():
    by_name = {spec.name: spec for spec in DEFAULT_G1_DIAGNOSTIC_SCENARIOS}
    for speed in ("0.1", "0.2", "0.4"):
        assert f"forward_{speed}" in by_name
        assert f"backward_{speed}" in by_name
    for rate in ("0.3", "0.6"):
        assert f"yaw_pos_{rate}" in by_name
        assert f"yaw_neg_{rate}" in by_name
    assert "stop_from_0.4" in by_name
    assert "stop_from_0.8" in by_name


def test_low_speed_diagnostics_separates_startup_steady_and_failures():
    # dt = 0.1s, 40 steps = 4.0s, steady_start_s = 2.5s, startup_hold_s = 0.3s (3 steps).
    # Target speed = 0.2 m/s, threshold = 0.1 m/s.
    # env 0: starts at t=0.4s (step 4..6 >= 0.1), steady vx=0.18, vy=0.01
    # env 1: starts late at t=1.5s, steady vx=0.22, vy=0.0
    # env 2: never starts (vx=0.02 throughout) -> failed
    # env 3: falls at t=0.8s (step 8) -> failed, post-fall samples ignored
    def step_fn(step, _cmd):
        t = step * 0.1
        vx = np.array([
            0.18 if t >= 0.4 - 1e-9 else 0.02,
            0.22 if t >= 1.5 - 1e-9 else 0.01,
            0.02,
            0.99 if step > 8 else 0.0,
        ])
        vy = np.array([0.01 if t >= 2.5 - 1e-9 else 0.0, 0.0, 0.0, 0.0])
        vel_xy = np.stack((vx, vy), axis=1)
        pos_xy = vel_xy * t
        yaw = np.zeros(4)
        wz = np.zeros(4)
        term = np.array([False, False, False, step == 8])
        trunc = np.zeros(4, dtype=bool)
        reason = np.array([0, 0, 0, 1 if step == 8 else 0])
        return pos_xy, yaw, vel_xy, wz, term, trunc, reason

    env = _ScriptedDiagnosticEnv(num_envs=4, step_dt=0.1, init_pos_xy=np.zeros((4, 2)), step_fn=step_fn)
    spec = DiagnosticScenarioSpec(
        "forward_0.2",
        "low_speed",
        (0.2, 0.0, 0.0),
        steps=40,
        steady_start_s=2.5,
        startup_hold_s=0.3,
    )
    result = run_diagnostic_scenario(env, lambda obs: np.zeros((4, 1)), spec, seed=1)
    eps = result["episodes"]
    summary = result["summary"]

    assert eps[0]["started"] is True
    assert eps[0]["failed"] is False
    assert eps[0]["startup_time_s"] == pytest.approx(0.4, abs=1e-6)
    assert eps[0]["steady_state_signed_along_error_m_s"] == pytest.approx(-0.02, abs=1e-5)
    assert eps[0]["steady_state_lateral_error_m_s"] == pytest.approx(0.01, abs=1e-5)

    assert eps[1]["started"] is True
    assert eps[1]["failed"] is False
    assert eps[1]["startup_time_s"] == pytest.approx(1.5, abs=1e-6)
    assert eps[1]["steady_state_signed_along_error_m_s"] == pytest.approx(0.02, abs=1e-5)

    assert eps[2]["started"] is False
    assert eps[2]["startup_time_s"] is None
    assert eps[2]["failed"] is True

    assert eps[3]["fell"] is True
    assert eps[3]["failed"] is True
    assert eps[3]["steady_samples"] == 0
    assert eps[3]["steady_state_vel_error_m_s"] is None

    assert summary["started_rate"] == pytest.approx(0.5)
    assert summary["fall_rate"] == pytest.approx(0.25)
    assert summary["failed_rate"] == pytest.approx(0.5)
    assert summary["success_rate"] == pytest.approx(0.5)
    assert summary["startup_time_s"]["mean"] == pytest.approx(0.95, abs=1e-6)


@pytest.mark.parametrize("target_wz,actual_wz,expected_signed_err", [
    (0.6, 0.4, -0.2),
    (-0.6, -0.4, +0.2),
])
def test_turn_in_place_diagnostics_signed_yaw_error_and_peak_drift(target_wz, actual_wz, expected_signed_err):
    # env 0 survives with peak drift 0.35m at mid-episode returning to 0.1m at end.
    # env 1 falls at step 5 with drift 0.12m (subsequent steps must be ignored).
    def step_fn(step, _cmd):
        drift0 = 0.35 if step == 10 else 0.10
        drift1 = 9.99 if step > 5 else 0.12
        pos_xy = np.array([[drift0, 0.0], [drift1, 0.0]], dtype=np.float32)
        yaw = np.array([actual_wz * (step + 1) * 0.1, actual_wz * (step + 1) * 0.1])
        vel_xy = np.zeros((2, 2), dtype=np.float32)
        wz = np.array([actual_wz, actual_wz if step <= 5 else 5.0])
        term = np.array([False, step == 5])
        trunc = np.zeros(2, dtype=bool)
        reason = np.array([0, 1 if step == 5 else 0])
        return pos_xy, yaw, vel_xy, wz, term, trunc, reason

    env = _ScriptedDiagnosticEnv(num_envs=2, step_dt=0.1, init_pos_xy=np.zeros((2, 2)), step_fn=step_fn)
    spec = DiagnosticScenarioSpec(
        "yaw_test",
        "turn_in_place",
        (0.0, 0.0, target_wz),
        steps=20,
        steady_start_s=1.0,
    )
    result = run_diagnostic_scenario(env, lambda obs: np.zeros((2, 1)), spec, seed=1)
    eps = result["episodes"]
    summary = result["summary"]

    assert eps[0]["failed"] is False
    assert eps[0]["signed_yaw_error_rad_s"] == pytest.approx(expected_signed_err, abs=1e-5)
    assert eps[0]["steady_state_signed_yaw_error_rad_s"] == pytest.approx(expected_signed_err, abs=1e-5)
    assert eps[0]["max_translation_drift_m"] == pytest.approx(0.35, abs=1e-5)

    assert eps[1]["fell"] is True
    assert eps[1]["failed"] is True
    assert eps[1]["max_translation_drift_m"] == pytest.approx(0.12, abs=1e-5)
    assert summary["fall_rate"] == pytest.approx(0.5)
    assert summary["failed_rate"] == pytest.approx(0.5)


def test_stop_transition_diagnostics_measures_from_raw_zero_onset():
    # dt = 0.1s, 40 steps (0.0..3.9s). Zero command begins at t = 2.0s (step 20).
    # settle_hold_s = 0.3s (3 consecutive calm steps).
    # env 0: walks to x=1.6 by step 19 (t=1.9). After t=2.0 moves to x=1.95 (along dist = 0.35m).
    #        Step 22 dips calm for 1 frame then bounces at step 23; calm from step 24..26 -> settling_time = 0.4s.
    # env 1: falls BEFORE zero command (step 10) -> pre_stop_fell=True, entered_stop=False, failed=True.
    # env 2: falls AFTER zero command (step 25) -> post_stop_fell=True, settled=False, failed=True.
    # env 3: survives whole window but never settles (vx=0.25) -> fell=False, settled=False, failed=True.
    def step_fn(step, _cmd):
        x0 = 0.08 * (step + 1) if step < 20 else min(1.95, 1.60 + 0.07 * (step - 19))
        if step < 20:
            v0 = 0.8
        elif step in (20, 21):
            v0 = 0.4
        elif step == 22:
            v0 = 0.02  # Single transient calm frame; must NOT trigger settling.
        elif step == 23:
            v0 = 0.15  # Bounce breaks streak.
        else:
            v0 = 0.02  # Step 24, 25, 26 -> 3 consecutive calm steps; onset at step 24 (t=2.4 -> +0.4s).

        pos_xy = np.array([
            [x0, 0.0],
            [0.5, 0.0],
            [1.6 + 0.05 * max(0, step - 19), 0.0],
            [1.6 + 0.025 * max(0, step - 19), 0.0],
        ], dtype=np.float32)
        vel_xy = np.array([
            [v0, 0.0],
            [0.8, 0.0],
            [0.3, 0.0],
            [0.25, 0.0],
        ], dtype=np.float32)
        yaw = np.zeros(4)
        wz = np.zeros(4)
        term = np.array([False, step == 10, step == 25, False])
        trunc = np.zeros(4, dtype=bool)
        reason = np.array([0, 1 if step == 10 else 0, 1 if step == 25 else 0, 0])
        return pos_xy, yaw, vel_xy, wz, term, trunc, reason

    env = _ScriptedDiagnosticEnv(num_envs=4, step_dt=0.1, init_pos_xy=np.zeros((4, 2)), step_fn=step_fn)
    spec = DiagnosticScenarioSpec(
        "stop_from_0.8",
        "stop_transition",
        (0.8, 0.0, 0.0),
        steps=40,
        sequence=((0.0, (0.8, 0.0, 0.0)), (2.0, (0.0, 0.0, 0.0))),
        settle_hold_s=0.3,
        settle_lin_tol_m_s=0.08,
        settle_yaw_tol_rad_s=0.12,
    )
    result = run_diagnostic_scenario(env, lambda obs: np.zeros((4, 1)), spec, seed=1)
    eps = result["episodes"]
    summary = result["summary"]

    assert eps[0]["entered_stop"] is True
    assert eps[0]["settled"] is True
    assert eps[0]["failed"] is False
    assert eps[0]["stopping_distance_along_m"] == pytest.approx(0.35, abs=1e-5)
    assert eps[0]["settling_time_s"] == pytest.approx(0.4, abs=1e-5)

    assert eps[1]["pre_stop_fell"] is True
    assert eps[1]["entered_stop"] is False
    assert eps[1]["stopping_distance_along_m"] is None
    assert eps[1]["settling_time_s"] is None
    assert eps[1]["failed"] is True

    assert eps[2]["post_stop_fell"] is True
    assert eps[2]["settled"] is False
    assert eps[2]["settling_time_s"] is None
    assert eps[2]["failed"] is True

    assert eps[3]["fell"] is False
    assert eps[3]["settled"] is False
    assert eps[3]["settling_time_s"] is None
    assert eps[3]["failed"] is True

    assert summary["pre_stop_fall_rate"] == pytest.approx(0.25)
    assert summary["post_stop_fall_rate"] == pytest.approx(0.25)
    assert summary["fall_rate"] == pytest.approx(0.5)
    assert summary["settled_rate"] == pytest.approx(0.25)
    assert summary["unsettled_or_failed_rate"] == pytest.approx(0.75)
    assert summary["settling_time_s"]["count"] == 1
    assert summary["settling_time_s"]["mean"] == pytest.approx(0.4, abs=1e-5)


def test_rollout_step_observer_matches_unobserved_rollout():
    def step_fn(step, _cmd):
        pos_xy = np.array([[0.1 * (step + 1), 0.0]], dtype=np.float32)
        vel_xy = np.array([[0.5, 0.0]], dtype=np.float32)
        return pos_xy, np.zeros(1), vel_xy, np.zeros(1), np.zeros(1, bool), np.zeros(1, bool), np.zeros(1, int)

    env1 = _ScriptedDiagnosticEnv(num_envs=1, step_dt=0.02, init_pos_xy=np.zeros((1, 2)), step_fn=step_fn)
    env2 = _ScriptedDiagnosticEnv(num_envs=1, step_dt=0.02, init_pos_xy=np.zeros((1, 2)), step_fn=step_fn)
    seen = []
    r1 = rollout(env1, lambda obs: np.zeros((1, 1)), command=(0.5, 0.0, 0.0), steps=5)
    r2 = rollout(
        env2,
        lambda obs: np.zeros((1, 1)),
        command=(0.5, 0.0, 0.0),
        steps=5,
        step_observer=lambda **kwargs: seen.append(kwargs["step"]),
    )
    assert seen == [0, 1, 2, 3, 4]
    assert r1 == r2


def test_onnx_diagnostic_policy_loads_shipped_g1_manifest():
    policy_path = REPO_ROOT / "examples/g1_velocity/policies/g1_velocity.onnx"
    if not policy_path.exists():
        pytest.skip("shipped g1_velocity.onnx not present")
    policy = OnnxDiagnosticPolicy(policy_path)
    assert policy.manifest.task_name == "g1_rough_velocity"
    assert policy.manifest.observation_spec["dim"] == 286
    assert policy.manifest.action_spec["dim"] == 29
    actions = policy(np.zeros((2, 286), dtype=np.float32))
    assert actions.shape == (2, 29)
    assert np.isfinite(actions).all()
