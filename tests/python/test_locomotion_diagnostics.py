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
        for prefix in ("forward", "backward"):
            spec = by_name[f"{prefix}_{speed}"]
            assert spec.sequence is not None
            assert spec.sequence[0] == (0.0, (0.0, 0.0, 0.0))
            assert spec.sequence[1][0] == pytest.approx(1.5)
    for rate in ("0.3", "0.6"):
        for prefix in ("yaw_pos", "yaw_neg"):
            spec = by_name[f"{prefix}_{rate}"]
            assert spec.sequence is not None
            assert spec.sequence[0] == (0.0, (0.0, 0.0, 0.0))
            assert spec.sequence[1][0] == pytest.approx(1.5)
    for name, expected_wz in (("curve_0.6_yaw_pos_0.4", 0.4), ("curve_0.6_yaw_neg_0.4", -0.4)):
        spec = by_name[name]
        assert spec.kind == "curve_turn"
        assert spec.sequence == (
            (0.0, (0.0, 0.0, 0.0)),
            (1.5, (0.6, 0.0, 0.0)),
            (4.5, (0.6, 0.0, expected_wz)),
        )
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


def test_low_speed_stand_settle_ignores_drop_in_sway_and_counts_settle_falls():
    # dt = 0.1s, stand settle 0.0..1.0s (steps 0..9), forward 0.2 m/s from t=1.0s (step 10..49).
    # env 0: wobbles at vx=0.18 during t=0.0..0.4s (must NOT trigger startup!), settles to 0.02 at t=0.5..0.9s,
    #        then accelerates to 0.20 starting at t=1.4s -> startup_time_s = 0.4s relative to onset.
    # env 1: falls during stand settle at t=0.5s (step 5) -> pre_cmd_fell=True, fell=True, failed=True.
    def step_fn(step, _cmd):
        t = step * 0.1
        if step <= 4:
            vx0 = 0.18  # Drop-in wobble during stand settle.
        elif step < 10:
            vx0 = 0.02  # Settled before command onset.
        elif step < 14:
            vx0 = 0.03
        else:
            vx0 = 0.20
        vel_xy = np.array([[vx0, 0.0], [0.02, 0.0]], dtype=np.float32)
        pos_xy = vel_xy * t
        wz = np.array([0.01 if step < 10 else 0.0, 0.01], dtype=np.float32)
        term = np.array([False, step == 5])
        trunc = np.zeros(2, dtype=bool)
        reason = np.array([0, 1 if step == 5 else 0])
        return pos_xy, np.zeros(2), vel_xy, wz, term, trunc, reason

    env = _ScriptedDiagnosticEnv(num_envs=2, step_dt=0.1, init_pos_xy=np.zeros((2, 2)), step_fn=step_fn)
    spec = DiagnosticScenarioSpec(
        "forward_0.2_settled",
        "low_speed",
        (0.2, 0.0, 0.0),
        steps=50,
        sequence=((0.0, (0.0, 0.0, 0.0)), (1.0, (0.2, 0.0, 0.0))),
        steady_start_s=2.0,
        startup_hold_s=0.3,
    )
    result = run_diagnostic_scenario(env, lambda obs: np.zeros((2, 1)), spec, seed=1)
    eps = result["episodes"]
    summary = result["summary"]

    assert summary["cmd_onset_s"] == pytest.approx(1.0)
    assert eps[0]["pre_cmd_settled"] is True
    assert eps[0]["pre_cmd_lin_speed_m_s"] == pytest.approx(0.02, abs=1e-5)
    assert eps[0]["pre_cmd_yaw_rate_abs_rad_s"] == pytest.approx(0.01, abs=1e-5)
    assert eps[0]["started"] is True
    assert eps[0]["startup_time_s"] == pytest.approx(0.4, abs=1e-6)
    assert eps[0]["failed"] is False

    assert eps[1]["pre_cmd_fell"] is True
    assert eps[1]["pre_cmd_settled"] is False
    assert eps[1]["fell"] is True
    assert eps[1]["failed"] is True
    assert summary["pre_cmd_settled_rate"] == pytest.approx(0.5)


def test_turn_in_place_stand_settle_locks_origin_and_heading_at_command_onset():
    # dt = 0.1s, stand settle 0.0..1.0s (steps 0..9), turn +0.5 rad/s from t=1.0s (steps 10..39).
    # During settle, env drifts to x=0.40m and yaws +0.2 rad; after onset, stays at x=0.45m (drift 0.05m)
    # and turns at +0.5 rad/s for 3.0s (+1.5 rad ~= 85.94 deg).
    def step_fn(step, _cmd):
        if step < 10:
            pos_xy = np.array([[0.40, 0.0]], dtype=np.float32)
            yaw = np.array([0.2], dtype=np.float32)
            vel_xy = np.array([[0.01, 0.0]], dtype=np.float32)
            wz = np.array([0.02], dtype=np.float32)
        else:
            pos_xy = np.array([[0.45, 0.0]], dtype=np.float32)
            yaw = np.array([0.2 + 0.5 * (step - 9) * 0.1], dtype=np.float32)
            vel_xy = np.zeros((1, 2), dtype=np.float32)
            wz = np.array([0.5], dtype=np.float32)
        return pos_xy, yaw, vel_xy, wz, np.zeros(1, bool), np.zeros(1, bool), np.zeros(1, int)

    env = _ScriptedDiagnosticEnv(num_envs=1, step_dt=0.1, init_pos_xy=np.zeros((1, 2)), step_fn=step_fn)
    spec = DiagnosticScenarioSpec(
        "yaw_settled",
        "turn_in_place",
        (0.0, 0.0, 0.5),
        steps=40,
        sequence=((0.0, (0.0, 0.0, 0.0)), (1.0, (0.0, 0.0, 0.5))),
        steady_start_s=1.0,
    )
    result = run_diagnostic_scenario(env, lambda obs: np.zeros((1, 1)), spec, seed=1)
    ep = result["episodes"][0]
    assert ep["pre_cmd_settled"] is True
    assert ep["pre_cmd_lin_speed_m_s"] == pytest.approx(0.01, abs=1e-5)
    assert ep["pre_cmd_yaw_rate_abs_rad_s"] == pytest.approx(0.02, abs=1e-5)
    assert ep["max_translation_drift_m"] == pytest.approx(0.05, abs=1e-5)
    assert ep["net_yaw_deg"] == pytest.approx(np.rad2deg(1.5), abs=1e-3)
    assert ep["steady_state_signed_yaw_error_rad_s"] == pytest.approx(0.0, abs=1e-5)


def test_curve_turn_diagnostics_reports_pre_turn_speed_in_turn_speed_and_yaw():
    # dt = 0.1s, 60 steps (6.0s):
    #   0.0..1.0s stand -> 1.0..3.0s straight 0.6 m/s -> 3.0..6.0s curve (0.6, 0.0, 0.4), steady_start_s=1.0 (t>=4.0).
    # env 0: pre-turn vx=0.58, during turn slows to vx=0.48 (drop=0.10), wz=0.32 (signed err -0.08).
    # env 1: falls during straight walk at step 15 -> pre_turn_fell=True, failed=True.
    def step_fn(step, _cmd):
        if step < 10:
            vx0, wz0 = 0.01, 0.01
            yaw0 = 0.0
        elif step < 30:
            vx0, wz0 = 0.58, 0.0
            yaw0 = 0.0
        else:
            vx0, wz0 = 0.48, 0.32
            yaw0 = 0.32 * (step - 29) * 0.1
        vel_xy = np.array([[vx0, 0.0], [0.55, 0.0]], dtype=np.float32)
        pos_xy = np.zeros((2, 2), dtype=np.float32)
        yaw = np.array([yaw0, 0.0], dtype=np.float32)
        wz = np.array([wz0, 0.0], dtype=np.float32)
        term = np.array([False, step == 15])
        trunc = np.zeros(2, dtype=bool)
        reason = np.array([0, 1 if step == 15 else 0])
        return pos_xy, yaw, vel_xy, wz, term, trunc, reason

    env = _ScriptedDiagnosticEnv(num_envs=2, step_dt=0.1, init_pos_xy=np.zeros((2, 2)), step_fn=step_fn)
    spec = DiagnosticScenarioSpec(
        "curve_0.6_yaw_pos_0.4",
        "curve_turn",
        (0.6, 0.0, 0.4),
        steps=60,
        sequence=((0.0, (0.0, 0.0, 0.0)), (1.0, (0.6, 0.0, 0.0)), (3.0, (0.6, 0.0, 0.4))),
        steady_start_s=1.0,
    )
    result = run_diagnostic_scenario(env, lambda obs: np.zeros((2, 1)), spec, seed=1)
    eps = result["episodes"]
    summary = result["summary"]

    assert eps[0]["pre_walk_settled"] is True
    assert eps[0]["pre_turn_forward_speed_m_s"] == pytest.approx(0.58, abs=1e-5)
    assert eps[0]["steady_state_forward_speed_m_s"] == pytest.approx(0.48, abs=1e-5)
    assert eps[0]["steady_state_forward_speed_drop_m_s"] == pytest.approx(0.10, abs=1e-5)
    assert eps[0]["steady_state_yaw_rate_rad_s"] == pytest.approx(0.32, abs=1e-5)
    assert eps[0]["steady_state_signed_yaw_error_rad_s"] == pytest.approx(-0.08, abs=1e-5)
    assert eps[0]["net_yaw_deg"] == pytest.approx(np.rad2deg(0.32 * 3.0), abs=1e-3)
    assert eps[0]["failed"] is False

    assert eps[1]["pre_turn_fell"] is True
    assert eps[1]["in_turn_fell"] is False
    assert eps[1]["failed"] is True
    assert summary["pre_turn_fall_rate"] == pytest.approx(0.5)
    assert summary["in_turn_fall_rate"] == pytest.approx(0.0)
    assert summary["failed_rate"] == pytest.approx(0.5)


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
    assert summary["episode_invalid_or_fell_rate"] == pytest.approx(0.5)
    assert summary["yaw_tracking_ratio"]["mean"] == pytest.approx(actual_wz / target_wz, abs=1e-5)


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
    assert summary["target_pre_stop_speed_m_s"] == pytest.approx(0.8, abs=1e-5)
    assert eps[0]["pre_stop_window_forward_speed_m_s"] == pytest.approx(0.8, abs=1e-5)
    assert eps[0]["pre_stop_window_lin_speed_m_s"] == pytest.approx(0.8, abs=1e-5)
    assert summary["pre_stop_window_forward_speed_m_s"]["count"] == 3
    assert summary["pre_stop_window_forward_speed_m_s"]["mean"] == pytest.approx((0.8 + 0.3 + 0.25) / 3.0, abs=1e-5)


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
    assert policy.manifest.observation_spec["dim"] == 289
    assert policy.manifest.observation_spec["version"] == "gobot_velocity_v3"
    assert policy.manifest.action_spec["dim"] == 29
    assert policy.manifest.extras["include_height_scan"] is True
    assert policy.manifest.extras["solver_settings"]["convex_collision_iterations"] == 50
    assert policy.manifest.extras["bipedal_gait_clock"]["enabled"] is True
    assert policy.manifest.extras["bipedal_gait_clock"]["run_launch_clock_s"] == pytest.approx(0.40)
    actions = policy(np.zeros((2, 289), dtype=np.float32))
    assert actions.shape == (2, 29)
    assert np.isfinite(actions).all()


def test_diagnostics_per_foot_landings_swing_duration_and_double_support():
    # dt = 0.02s, stand settle 0.0..0.10s (steps 0..4), active turn 0.10..0.60s (steps 5..29).
    # env 0: alternates left (swing 5 steps = 0.10s, effective) and right (swing 6 steps = 0.12s, effective).
    # env 1: single-foot micro-taps (left foot lifts for 1 step = 0.02s < 0.06s twice; right foot stays planted).
    class _FootForceEnv(_ScriptedDiagnosticEnv):
        def step(self, action):
            out = super().step(action)
            step_idx = self._step - 1
            force = np.zeros((2, 2, 3), dtype=np.float32)
            # Default: both feet planted (Fz = 200 N > 10 N).
            force[:, :, 2] = 200.0
            # env 0: left foot in air steps 8..12 (5 steps = 0.10s), lands at step 13;
            #        right foot in air steps 17..22 (6 steps = 0.12s), lands at step 23.
            if 8 <= step_idx <= 12:
                force[0, 0, 2] = 0.0
            if 17 <= step_idx <= 22:
                force[0, 1, 2] = 0.0
            # env 1: left foot lifts only at step 10 (1 step = 0.02s, lands at 11) and step 20 (lands at 21).
            if step_idx in (10, 20):
                force[1, 0, 2] = 0.0
            out.info["transition_state"]["foot_force"] = force
            return out

    def step_fn(step, _cmd):
        pos_xy = np.zeros((2, 2), dtype=np.float32)
        vel_xy = np.zeros((2, 2), dtype=np.float32)
        wz = np.array([0.3 if step >= 5 else 0.0, 0.05 if step >= 5 else 0.0], dtype=np.float32)
        yaw = wz * max(0, step - 4) * 0.02
        return pos_xy, yaw, vel_xy, wz, np.zeros(2, bool), np.zeros(2, bool), np.zeros(2, int)

    env = _FootForceEnv(num_envs=2, step_dt=0.02, init_pos_xy=np.zeros((2, 2)), step_fn=step_fn)
    spec = DiagnosticScenarioSpec(
        "yaw_pos_0.3_per_foot",
        "turn_in_place",
        (0.0, 0.0, 0.3),
        steps=30,
        sequence=((0.0, (0.0, 0.0, 0.0)), (0.10, (0.0, 0.0, 0.3))),
        steady_start_s=0.10,
    )
    result = run_diagnostic_scenario(env, lambda obs: np.zeros((2, 1)), spec, seed=1)
    eps = result["episodes"]
    summary = result["summary"]

    # env 0: true alternating steps
    assert eps[0]["active_landings"] == 2
    assert eps[0]["left_foot_landings"] == 1
    assert eps[0]["right_foot_landings"] == 1
    assert eps[0]["left_foot_effective_landings"] == 1
    assert eps[0]["right_foot_effective_landings"] == 1
    assert eps[0]["min_foot_landings"] == 1
    assert eps[0]["min_foot_effective_landings"] == 1
    assert eps[0]["left_foot_mean_swing_s"] == pytest.approx(0.10, abs=1e-6)
    assert eps[0]["right_foot_mean_swing_s"] == pytest.approx(0.12, abs=1e-6)
    assert eps[0]["mean_swing_duration_s"] == pytest.approx(0.11, abs=1e-6)
    # 25 active steps (5..29), 11 single-support steps -> 14/25 double support.
    assert eps[0]["double_support_ratio"] == pytest.approx(14.0 / 25.0, abs=1e-6)

    # env 1: single-foot micro-taps caught by effective landings & min_foot_landings
    assert eps[1]["active_landings"] == 2
    assert eps[1]["left_foot_landings"] == 2
    assert eps[1]["right_foot_landings"] == 0
    assert eps[1]["left_foot_effective_landings"] == 0
    assert eps[1]["right_foot_effective_landings"] == 0
    assert eps[1]["min_foot_landings"] == 0
    assert eps[1]["min_foot_effective_landings"] == 0
    assert eps[1]["left_foot_mean_swing_s"] == pytest.approx(0.02, abs=1e-6)
    assert eps[1]["right_foot_mean_swing_s"] is None
    assert eps[1]["double_support_ratio"] == pytest.approx(23.0 / 25.0, abs=1e-6)

    assert summary["min_foot_effective_landings"]["mean"] == pytest.approx(0.5)
    assert summary["left_foot_effective_landings"]["mean"] == pytest.approx(0.5)
    assert summary["right_foot_effective_landings"]["mean"] == pytest.approx(0.5)


def test_turn_diagnostics_steady_cadence_yaw_per_step_and_roll_pitch():
    """Verify steady-window effective landings/s, signed yaw/step, and wx^2+wy^2."""

    class _CadenceEnv(_ScriptedDiagnosticEnv):
        def step(self, action):
            step_idx = self._step
            out = super().step(action)
            force = np.zeros((self.num_envs, 2, 3), dtype=np.float32)
            force[:, :, 2] = 200.0
            # Steady starts at step 10 (t=0.20s).
            # Create effective swings (5 steps = 0.10s >= 0.06s) landing at steps 15, 25, 35, 45
            # -> 4 landings in 40 steady steps (0.80s) -> 5.0 landings/s.
            # Interval between consecutive landings = 10 steps = 0.20s; at wz=0.6 rad/s -> +0.12 rad/step.
            for land_step, foot_i in ((15, 0), (25, 1), (35, 0), (45, 1)):
                if land_step - 5 <= step_idx < land_step:
                    force[:, foot_i, 2] = 0.0
            out.info["transition_state"]["foot_force"] = force
            ang = out.info["transition_state"]["base_angular_velocity_body"]
            ang[:, 0] = 0.2
            ang[:, 1] = -0.3
            return out

    def step_fn(step, _cmd):
        pos_xy = np.zeros((2, 2), dtype=np.float32)
        vel_xy = np.zeros((2, 2), dtype=np.float32)
        wz = np.array([0.6 if step >= 5 else 0.0, -0.6 if step >= 5 else 0.0], dtype=np.float32)
        yaw = wz * max(0, step - 4) * 0.02
        return pos_xy, yaw, vel_xy, wz, np.zeros(2, bool), np.zeros(2, bool), np.zeros(2, int)

    env = _CadenceEnv(num_envs=2, step_dt=0.02, init_pos_xy=np.zeros((2, 2)), step_fn=step_fn)
    spec = DiagnosticScenarioSpec(
        "yaw_cadence_test",
        "turn_in_place",
        (0.0, 0.0, 0.6),
        steps=50,
        sequence=((0.0, (0.0, 0.0, 0.0)), (0.10, (0.0, 0.0, 0.6))),
        steady_start_s=0.10,
    )
    result = run_diagnostic_scenario(env, lambda obs: np.zeros((2, 1)), spec, seed=1)
    eps = result["episodes"]
    # Steady window: steps 10..49 -> 40 steps = 0.80s, 4 effective landings -> 5.0 landings/s.
    assert eps[0]["steady_effective_landings_per_s"] == pytest.approx(5.0, abs=1e-6)
    assert eps[0]["steady_yaw_per_step_rad"] == pytest.approx(0.12, abs=1e-5)
    assert eps[0]["steady_yaw_per_step_deg"] == pytest.approx(np.rad2deg(0.12), abs=1e-4)
    assert eps[0]["steady_roll_pitch_ang_vel_sq_rad2_s2"] == pytest.approx(0.2**2 + 0.3**2, abs=1e-6)
    assert eps[1]["steady_yaw_per_step_rad"] == pytest.approx(-0.12, abs=1e-5)
    assert result["summary"]["steady_effective_landings_per_s"]["mean"] == pytest.approx(5.0, abs=1e-6)
    assert result["summary"]["steady_roll_pitch_ang_vel_sq_rad2_s2"]["mean"] == pytest.approx(0.13, abs=1e-6)
