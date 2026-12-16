"""Structured low-speed, turn-in-place, curve-turn, and stop-transition diagnostics."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import subprocess
import tempfile
from typing import Any, Mapping, Sequence

import numpy as np

from .assessment import (
    array,
    describe_scene_terrain_resource,
    evaluation_scene,
    fixed_commands,
    heading_angle,
    resolve_evaluation_scene_path,
    rollout,
)


@dataclass(frozen=True)
class DiagnosticScenarioSpec:
    """Single diagnostic scenario executed via the shared ``rollout`` loop."""

    name: str
    kind: str  # "low_speed" | "turn_in_place" | "curve_turn" | "stop_transition"
    command: tuple[float, float, float]
    steps: int
    sequence: tuple[tuple[float, tuple[float, float, float]], ...] | None = None
    steady_start_s: float = 3.0
    startup_hold_s: float = 0.5
    startup_speed_ratio: float = 0.5
    settle_hold_s: float = 0.5
    settle_lin_tol_m_s: float = 0.08
    settle_yaw_tol_rad_s: float = 0.12

    def __post_init__(self) -> None:
        if self.kind not in {"low_speed", "turn_in_place", "curve_turn", "stop_transition", "run_transition"}:
            raise ValueError(f"unsupported diagnostic scenario kind {self.kind!r}")
        if self.steps < 1:
            raise ValueError(f"diagnostic scenario steps must be positive, got {self.steps}")
        if self.kind in {"stop_transition", "curve_turn"} and not self.sequence:
            raise ValueError(f"{self.kind} scenarios require an explicit command sequence")


def _stand_then_command(
    command: tuple[float, float, float],
    stand_s: float = 1.5,
) -> tuple[tuple[float, tuple[float, float, float]], ...]:
    return ((0.0, (0.0, 0.0, 0.0)), (float(stand_s), command))


DEFAULT_G1_DIAGNOSTIC_SCENARIOS: tuple[DiagnosticScenarioSpec, ...] = (
    DiagnosticScenarioSpec(
        "forward_0.1", "low_speed", (0.1, 0.0, 0.0), steps=575, sequence=_stand_then_command((0.1, 0.0, 0.0))
    ),
    DiagnosticScenarioSpec(
        "forward_0.2", "low_speed", (0.2, 0.0, 0.0), steps=575, sequence=_stand_then_command((0.2, 0.0, 0.0))
    ),
    DiagnosticScenarioSpec(
        "forward_0.4", "low_speed", (0.4, 0.0, 0.0), steps=575, sequence=_stand_then_command((0.4, 0.0, 0.0))
    ),
    DiagnosticScenarioSpec(
        "backward_0.1", "low_speed", (-0.1, 0.0, 0.0), steps=575, sequence=_stand_then_command((-0.1, 0.0, 0.0))
    ),
    DiagnosticScenarioSpec(
        "backward_0.2", "low_speed", (-0.2, 0.0, 0.0), steps=575, sequence=_stand_then_command((-0.2, 0.0, 0.0))
    ),
    DiagnosticScenarioSpec(
        "backward_0.4", "low_speed", (-0.4, 0.0, 0.0), steps=575, sequence=_stand_then_command((-0.4, 0.0, 0.0))
    ),
    DiagnosticScenarioSpec(
        "yaw_pos_0.3", "turn_in_place", (0.0, 0.0, 0.3), steps=575, sequence=_stand_then_command((0.0, 0.0, 0.3))
    ),
    DiagnosticScenarioSpec(
        "yaw_neg_0.3", "turn_in_place", (0.0, 0.0, -0.3), steps=575, sequence=_stand_then_command((0.0, 0.0, -0.3))
    ),
    DiagnosticScenarioSpec(
        "yaw_pos_0.6", "turn_in_place", (0.0, 0.0, 0.6), steps=575, sequence=_stand_then_command((0.0, 0.0, 0.6))
    ),
    DiagnosticScenarioSpec(
        "yaw_neg_0.6", "turn_in_place", (0.0, 0.0, -0.6), steps=575, sequence=_stand_then_command((0.0, 0.0, -0.6))
    ),
    DiagnosticScenarioSpec(
        "curve_0.6_yaw_pos_0.4",
        "curve_turn",
        (0.6, 0.0, 0.4),
        steps=575,
        sequence=((0.0, (0.0, 0.0, 0.0)), (1.5, (0.6, 0.0, 0.0)), (4.5, (0.6, 0.0, 0.4))),
        steady_start_s=2.0,
    ),
    DiagnosticScenarioSpec(
        "curve_0.6_yaw_neg_0.4",
        "curve_turn",
        (0.6, 0.0, -0.4),
        steps=575,
        sequence=((0.0, (0.0, 0.0, 0.0)), (1.5, (0.6, 0.0, 0.0)), (4.5, (0.6, 0.0, -0.4))),
        steady_start_s=2.0,
    ),
    DiagnosticScenarioSpec(
        "stop_from_0.4",
        "stop_transition",
        (0.4, 0.0, 0.0),
        steps=450,
        sequence=((0.0, (0.4, 0.0, 0.0)), (4.0, (0.0, 0.0, 0.0))),
    ),
    DiagnosticScenarioSpec(
        "stop_from_0.8",
        "stop_transition",
        (0.8, 0.0, 0.0),
        steps=450,
        sequence=((0.0, (0.8, 0.0, 0.0)), (4.0, (0.0, 0.0, 0.0))),
    ),
)

RUN_TRANSITION_DIAGNOSTIC_SCENARIOS: tuple[DiagnosticScenarioSpec, ...] = (
    DiagnosticScenarioSpec(
        "run_1.0",
        "run_transition",
        (1.0, 0.0, 0.0),
        steps=425,
        sequence=((0.0, (0.0, 0.0, 0.0)), (1.5, (1.0, 0.0, 0.0))),
        steady_start_s=1.5,
    ),
    DiagnosticScenarioSpec(
        "run_1.5",
        "run_transition",
        (1.5, 0.0, 0.0),
        steps=425,
        sequence=((0.0, (0.0, 0.0, 0.0)), (1.5, (1.5, 0.0, 0.0))),
        steady_start_s=1.5,
    ),
    DiagnosticScenarioSpec(
        "run_1.5_to_walk_0.8",
        "run_transition",
        (0.8, 0.0, 0.0),
        steps=525,
        sequence=((0.0, (0.0, 0.0, 0.0)), (1.5, (1.5, 0.0, 0.0)), (4.5, (0.8, 0.0, 0.0))),
        steady_start_s=1.5,
    ),
    DiagnosticScenarioSpec(
        "run_1.5_to_turn_0.6",
        "run_transition",
        (0.0, 0.0, 0.6),
        steps=525,
        sequence=((0.0, (0.0, 0.0, 0.0)), (1.5, (1.5, 0.0, 0.0)), (4.5, (0.0, 0.0, 0.6))),
        steady_start_s=1.5,
    ),
    DiagnosticScenarioSpec(
        "run_1.5_to_stop",
        "run_transition",
        (0.0, 0.0, 0.0),
        steps=475,
        sequence=((0.0, (0.0, 0.0, 0.0)), (1.5, (1.5, 0.0, 0.0)), (4.5, (0.0, 0.0, 0.0))),
        steady_start_s=1.5,
    ),
)


def _finite_stats(values: Sequence[float | None]) -> dict[str, float | int | None]:
    valid = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not valid:
        return {"count": 0, "mean": None, "median": None, "min": None, "max": None}
    arr = np.asarray(valid, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _episode_failed_step(terminated: np.ndarray, truncated: np.ndarray, reason: np.ndarray) -> np.ndarray:
    """Match ``assessment.rollout`` failure semantics (falls or non-timeout truncation)."""
    return terminated | (truncated & (reason != 2))


def _episode_fell_step(terminated: np.ndarray, reason: np.ndarray) -> np.ndarray:
    return terminated & (reason == 1)


def _resolve_active_onset(
    sequence: Sequence[tuple[float, tuple[float, float, float]]] | None,
) -> float:
    """Return the first non-zero command timestamp when a sequence starts with a stand phase."""
    if not sequence:
        return 0.0
    ordered = sorted(sequence, key=lambda item: float(item[0]))
    if float(np.linalg.norm(np.asarray(ordered[0][1], dtype=np.float64))) >= 1e-6:
        return 0.0
    for begin, cmd in ordered[1:]:
        if float(begin) > 0.0 and float(np.linalg.norm(np.asarray(cmd, dtype=np.float64))) >= 1e-6:
            return float(begin)
    return 0.0


class _PreCommandSettleTracker:
    """Audit pre-command stand velocity and yaw rate right before active command onset."""

    def __init__(
        self,
        *,
        onset_s: float,
        num_envs: int,
        lin_tol: float,
        yaw_tol: float,
        window_s: float = 0.3,
    ) -> None:
        self.onset_s = float(onset_s)
        self.num_envs = int(num_envs)
        self.lin_tol = float(lin_tol)
        self.yaw_tol = float(yaw_tol)
        self.window_start_s = max(0.0, self.onset_s - float(window_s))

        self._win_lin_sum = np.zeros(self.num_envs, dtype=np.float64)
        self._win_yaw_sum = np.zeros(self.num_envs, dtype=np.float64)
        self._win_samples = np.zeros(self.num_envs, dtype=np.int64)
        self._last_lin = np.full(self.num_envs, np.nan, dtype=np.float64)
        self._last_yaw = np.full(self.num_envs, np.nan, dtype=np.float64)
        self._has_any = np.zeros(self.num_envs, dtype=bool)
        self._fell = np.zeros(self.num_envs, dtype=bool)
        self._bad = np.zeros(self.num_envs, dtype=bool)

    def update(
        self,
        *,
        time_s: float,
        speed: np.ndarray,
        yaw_abs: np.ndarray,
        active: np.ndarray,
        step_fell: np.ndarray,
        step_bad: np.ndarray,
    ) -> None:
        self._last_lin[active] = speed[active]
        self._last_yaw[active] = yaw_abs[active]
        self._has_any[active] = True
        if time_s >= self.window_start_s - 1e-9:
            self._win_lin_sum[active] += speed[active]
            self._win_yaw_sum[active] += yaw_abs[active]
            self._win_samples[active] += 1
        self._fell |= active & step_fell
        self._bad |= active & step_bad

    def episode_metrics(self, idx: int) -> tuple[float | None, float | None, bool | None, bool]:
        if self.onset_s <= 0.0:
            return None, None, None, False
        n = int(self._win_samples[idx])
        if n > 0:
            lin = float(self._win_lin_sum[idx] / n)
            yaw = float(self._win_yaw_sum[idx] / n)
        elif bool(self._has_any[idx]):
            lin = float(self._last_lin[idx])
            yaw = float(self._last_yaw[idx])
        else:
            lin = None
            yaw = None
        settled = bool(
            (not self._bad[idx])
            and lin is not None
            and yaw is not None
            and lin <= self.lin_tol
            and yaw <= self.yaw_tol
        )
        return lin, yaw, settled, bool(self._fell[idx])


class _ActiveLandingCounter:
    """Count total & per-foot landings, swing durations, and double-support ratio."""

    def __init__(
        self,
        num_envs: int,
        force_threshold: float = 10.0,
        *,
        step_dt: float = 0.02,
        min_effective_swing_s: float = 0.06,
    ) -> None:
        self.num_envs = int(num_envs)
        self.force_threshold = float(force_threshold)
        self.step_dt = float(step_dt)
        self.min_effective_swing_s = float(min_effective_swing_s)
        self._prev_contact: np.ndarray | None = None
        self.landings = np.zeros(self.num_envs, dtype=np.int64)
        self._num_feet: int = 0
        self.per_foot_landings: np.ndarray | None = None
        self.per_foot_effective_landings: np.ndarray | None = None
        self._swing_steps: np.ndarray | None = None
        self._completed_swings: list[list[list[float]]] | None = None
        self.active_steps = np.zeros(self.num_envs, dtype=np.int64)
        self.double_support_steps = np.zeros(self.num_envs, dtype=np.int64)
        self.first_lift_time_s = np.full(self.num_envs, np.nan, dtype=np.float64)
        self.first_sustained_swing_time_s = np.full(self.num_envs, np.nan, dtype=np.float64)
        self.first_sustained_swing_foot = np.full(self.num_envs, -1, dtype=np.int64)
        self.first_sustained_swing_duration_s = np.full(self.num_envs, np.nan, dtype=np.float64)
        self.first_sustained_swing_peak_clearance_m = np.full(self.num_envs, np.nan, dtype=np.float64)
        self._swing_start_time_s: np.ndarray | None = None
        self._swing_peak_height_m: np.ndarray | None = None
        self._per_foot_first_sustained_time_s: np.ndarray | None = None
        self._per_foot_first_sustained_duration_s: np.ndarray | None = None
        self._per_foot_first_sustained_peak_clearance_m: np.ndarray | None = None
        self._per_foot_first_sustained_open: np.ndarray | None = None
        self._effective_landing_feet: list[list[int]] | None = None

    def _ensure_feet(self, num_feet: int) -> None:
        if self.per_foot_landings is not None:
            return
        self._num_feet = int(num_feet)
        self.per_foot_landings = np.zeros((self.num_envs, self._num_feet), dtype=np.int64)
        self.per_foot_effective_landings = np.zeros((self.num_envs, self._num_feet), dtype=np.int64)
        self._swing_steps = np.zeros((self.num_envs, self._num_feet), dtype=np.int64)
        self._swing_start_time_s = np.full((self.num_envs, self._num_feet), np.nan, dtype=np.float64)
        self._swing_peak_height_m = np.full((self.num_envs, self._num_feet), np.nan, dtype=np.float64)
        self._per_foot_first_sustained_time_s = np.full((self.num_envs, self._num_feet), np.nan, dtype=np.float64)
        self._per_foot_first_sustained_duration_s = np.full((self.num_envs, self._num_feet), np.nan, dtype=np.float64)
        self._per_foot_first_sustained_peak_clearance_m = np.full((self.num_envs, self._num_feet), np.nan, dtype=np.float64)
        self._per_foot_first_sustained_open = np.zeros((self.num_envs, self._num_feet), dtype=bool)
        self._completed_swings = [
            [[] for _ in range(self._num_feet)] for _ in range(self.num_envs)
        ]
        self._effective_landing_feet = [[] for _ in range(self.num_envs)]

    def update(
        self, physical: dict[str, np.ndarray], active: np.ndarray, *, count_now: bool
    ) -> np.ndarray | None:
        foot_force = physical.get("foot_force")
        if foot_force is None:
            return None
        contact = np.linalg.norm(np.asarray(foot_force, dtype=np.float64), axis=-1) > self.force_threshold
        if contact.ndim != 2 or contact.shape[1] == 0:
            return None
        self._ensure_feet(contact.shape[1])
        assert self.per_foot_landings is not None
        assert self.per_foot_effective_landings is not None
        assert self._swing_steps is not None
        assert self._completed_swings is not None
        assert self._swing_start_time_s is not None
        assert self._effective_landing_feet is not None

        if count_now:
            self.active_steps[active] += 1
            self.double_support_steps[active] += contact.all(axis=1)[active].astype(np.int64)
            any_lifted = (~contact).any(axis=1)
            first_lift = active & any_lifted & np.isnan(self.first_lift_time_s)
            if first_lift.any():
                self.first_lift_time_s[first_lift] = (self.active_steps[first_lift] - 1) * self.step_dt

        effective_out: np.ndarray | None = None
        if self._prev_contact is not None and count_now:
            rising = contact & (~self._prev_contact) & active[:, None]
            self.landings[active] += rising.sum(axis=1)[active]
            self.per_foot_landings += rising.astype(np.int64)
            swing_dur = self._swing_steps * self.step_dt
            effective = rising & (swing_dur >= self.min_effective_swing_s - 1e-9)
            effective_out = effective
            self.per_foot_effective_landings += effective.astype(np.int64)
            if rising.any():
                env_ids, foot_ids = np.nonzero(rising)
                for env_i, foot_i in zip(env_ids.tolist(), foot_ids.tolist()):
                    steps = int(self._swing_steps[env_i, foot_i])
                    if steps > 0:
                        self._completed_swings[env_i][foot_i].append(float(steps * self.step_dt))
                    if bool(effective[env_i, foot_i]):
                        self._effective_landing_feet[env_i].append(int(foot_i))

        # Advance continuous swing step counters for active environments; reset on contact.
        assert self._swing_peak_height_m is not None
        assert self._per_foot_first_sustained_time_s is not None
        assert self._per_foot_first_sustained_duration_s is not None
        assert self._per_foot_first_sustained_peak_clearance_m is not None
        assert self._per_foot_first_sustained_open is not None

        foot_height_raw = physical.get("foot_height")
        foot_height: np.ndarray | None = None
        if foot_height_raw is not None:
            fh = np.asarray(foot_height_raw, dtype=np.float64)
            if fh.shape == contact.shape:
                foot_height = fh

        in_air = (~contact) & active[:, None]
        # Close any open first-sustained-swing interval upon touchdown or episode end.
        self._per_foot_first_sustained_open &= in_air
        if count_now:
            cur_rel_t = (self.active_steps - 1).astype(np.float64) * self.step_dt
            new_air = in_air & (self._swing_steps == 0)
            self._swing_start_time_s = np.where(
                contact,
                np.nan,
                np.where(new_air, cur_rel_t[:, None], self._swing_start_time_s),
            )
        else:
            self._swing_start_time_s = np.where(contact, np.nan, self._swing_start_time_s)
        self._swing_steps = np.where(contact, 0, self._swing_steps + in_air.astype(np.int64))
        if foot_height is not None:
            updated_peak = np.where(
                np.isnan(self._swing_peak_height_m),
                foot_height,
                np.maximum(self._swing_peak_height_m, foot_height),
            )
            self._swing_peak_height_m = np.where(
                contact,
                np.nan,
                np.where(in_air, updated_peak, self._swing_peak_height_m),
            )
        else:
            self._swing_peak_height_m = np.where(contact, np.nan, self._swing_peak_height_m)

        if count_now:
            sustained = (self._swing_steps * self.step_dt >= self.min_effective_swing_s - 1e-9) & active[:, None]
            # Per-foot first sustained low-force interval onset & ongoing duration/peak-clearance tracking.
            new_pf = sustained & np.isnan(self._per_foot_first_sustained_time_s)
            if new_pf.any():
                e_ids, f_ids = np.nonzero(new_pf)
                for env_i, foot_i in zip(e_ids.tolist(), f_ids.tolist()):
                    onset = self._swing_start_time_s[env_i, foot_i]
                    if np.isfinite(onset):
                        self._per_foot_first_sustained_time_s[env_i, foot_i] = float(onset)
                    else:
                        self._per_foot_first_sustained_time_s[env_i, foot_i] = max(
                            0.0,
                            float((self.active_steps[env_i] - self._swing_steps[env_i, foot_i]) * self.step_dt),
                        )
                    self._per_foot_first_sustained_open[env_i, foot_i] = True
            open_pf = self._per_foot_first_sustained_open
            if open_pf.any():
                self._per_foot_first_sustained_duration_s = np.where(
                    open_pf,
                    self._swing_steps.astype(np.float64) * self.step_dt,
                    self._per_foot_first_sustained_duration_s,
                )
                self._per_foot_first_sustained_peak_clearance_m = np.where(
                    open_pf,
                    self._swing_peak_height_m,
                    self._per_foot_first_sustained_peak_clearance_m,
                )

            need_first = np.isnan(self.first_sustained_swing_time_s) & sustained.any(axis=1)
            if need_first.any():
                for env_i in np.nonzero(need_first)[0].tolist():
                    foot_i = int(np.argmax(sustained[env_i]))
                    onset = self._swing_start_time_s[env_i, foot_i]
                    if np.isfinite(onset):
                        self.first_sustained_swing_time_s[env_i] = float(onset)
                    else:
                        self.first_sustained_swing_time_s[env_i] = max(
                            0.0,
                            float((self.active_steps[env_i] - self._swing_steps[env_i, foot_i]) * self.step_dt),
                        )
                    self.first_sustained_swing_foot[env_i] = foot_i
            # Keep the episode-level first-sustained-swing duration and peak clearance synchronized
            # with that foot's first sustained interval until touchdown.
            has_first = self.first_sustained_swing_foot >= 0
            if has_first.any():
                env_idx = np.nonzero(has_first)[0]
                foot_idx = self.first_sustained_swing_foot[env_idx]
                self.first_sustained_swing_duration_s[env_idx] = self._per_foot_first_sustained_duration_s[env_idx, foot_idx]
                self.first_sustained_swing_peak_clearance_m[env_idx] = self._per_foot_first_sustained_peak_clearance_m[env_idx, foot_idx]
        self._prev_contact = contact
        return effective_out

    def episode_metrics(self, idx: int) -> dict[str, Any]:
        landings = int(self.landings[idx])
        active_n = int(self.active_steps[idx])
        ds_ratio = float(self.double_support_steps[idx] / active_n) if active_n > 0 else None
        if self.per_foot_landings is None or self._num_feet == 0:
            return {
                "active_landings": landings,
                "per_foot_landings": [],
                "per_foot_effective_landings": [],
                "left_foot_landings": None,
                "right_foot_landings": None,
                "left_foot_effective_landings": None,
                "right_foot_effective_landings": None,
                "min_foot_landings": None,
                "min_foot_effective_landings": None,
                "left_foot_mean_swing_s": None,
                "right_foot_mean_swing_s": None,
                "mean_swing_duration_s": None,
                "double_support_ratio": ds_ratio,
                "first_lift_time_s": None,
                "first_sustained_swing_time_s": None,
                "first_sustained_swing_foot": None,
                "first_sustained_swing_duration_s": None,
                "first_sustained_swing_peak_clearance_m": None,
                "per_foot_first_sustained_swing_time_s": [],
                "per_foot_first_sustained_swing_duration_s": [],
                "per_foot_first_sustained_swing_peak_clearance_m": [],
                "landing_alternation_rate": None,
                "effective_landing_sequence_head": [],
            }
        assert self.per_foot_effective_landings is not None
        assert self._completed_swings is not None
        assert self._effective_landing_feet is not None
        pf = [int(v) for v in self.per_foot_landings[idx].tolist()]
        pfe = [int(v) for v in self.per_foot_effective_landings[idx].tolist()]
        swings = self._completed_swings[idx]
        all_swings = [d for foot_swings in swings for d in foot_swings]
        left_swings = swings[0] if self._num_feet >= 2 else []
        right_swings = swings[1] if self._num_feet >= 2 else []
        seq = self._effective_landing_feet[idx]
        alt_rate = (
            float(sum(1 for a, b in zip(seq[:-1], seq[1:]) if a != b) / (len(seq) - 1))
            if len(seq) >= 2
            else None
        )
        foot_code = int(self.first_sustained_swing_foot[idx])
        if foot_code == 0 and self._num_feet == 2:
            first_sw_foot: str | int | None = "left"
        elif foot_code == 1 and self._num_feet == 2:
            first_sw_foot = "right"
        elif foot_code >= 0:
            first_sw_foot = foot_code
        else:
            first_sw_foot = None
        seq_head = [
            ("L" if f == 0 else "R") if self._num_feet == 2 else int(f)
            for f in seq[:12]
        ]
        return {
            "active_landings": landings,
            "per_foot_landings": pf,
            "per_foot_effective_landings": pfe,
            "left_foot_landings": pf[0] if self._num_feet >= 2 else None,
            "right_foot_landings": pf[1] if self._num_feet >= 2 else None,
            "left_foot_effective_landings": pfe[0] if self._num_feet >= 2 else None,
            "right_foot_effective_landings": pfe[1] if self._num_feet >= 2 else None,
            "min_foot_landings": min(pf),
            "min_foot_effective_landings": min(pfe),
            "left_foot_mean_swing_s": float(np.mean(left_swings)) if left_swings else None,
            "right_foot_mean_swing_s": float(np.mean(right_swings)) if right_swings else None,
            "mean_swing_duration_s": float(np.mean(all_swings)) if all_swings else None,
            "double_support_ratio": ds_ratio,
            "first_lift_time_s": (
                float(self.first_lift_time_s[idx]) if np.isfinite(self.first_lift_time_s[idx]) else None
            ),
            "first_sustained_swing_time_s": (
                float(self.first_sustained_swing_time_s[idx])
                if np.isfinite(self.first_sustained_swing_time_s[idx])
                else None
            ),
            "first_sustained_swing_foot": first_sw_foot,
            "first_sustained_swing_duration_s": (
                float(self.first_sustained_swing_duration_s[idx])
                if np.isfinite(self.first_sustained_swing_duration_s[idx])
                else None
            ),
            "first_sustained_swing_peak_clearance_m": (
                float(self.first_sustained_swing_peak_clearance_m[idx])
                if np.isfinite(self.first_sustained_swing_peak_clearance_m[idx])
                else None
            ),
            "per_foot_first_sustained_swing_time_s": [
                (float(v) if np.isfinite(v) else None)
                for v in self._per_foot_first_sustained_time_s[idx].tolist()
            ],
            "per_foot_first_sustained_swing_duration_s": [
                (float(v) if np.isfinite(v) else None)
                for v in self._per_foot_first_sustained_duration_s[idx].tolist()
            ],
            "per_foot_first_sustained_swing_peak_clearance_m": [
                (float(v) if np.isfinite(v) else None)
                for v in self._per_foot_first_sustained_peak_clearance_m[idx].tolist()
            ],
            "landing_alternation_rate": alt_rate,
            "effective_landing_sequence_head": seq_head,
        }

    def summary_metrics(self) -> dict[str, Any]:
        eps = [self.episode_metrics(idx) for idx in range(self.num_envs)]
        return {
            "active_landings": _finite_stats([float(e["active_landings"]) for e in eps]),
            "left_foot_landings": _finite_stats([e["left_foot_landings"] for e in eps]),
            "right_foot_landings": _finite_stats([e["right_foot_landings"] for e in eps]),
            "left_foot_effective_landings": _finite_stats([e["left_foot_effective_landings"] for e in eps]),
            "right_foot_effective_landings": _finite_stats([e["right_foot_effective_landings"] for e in eps]),
            "min_foot_landings": _finite_stats([e["min_foot_landings"] for e in eps]),
            "min_foot_effective_landings": _finite_stats([e["min_foot_effective_landings"] for e in eps]),
            "left_foot_mean_swing_s": _finite_stats([e["left_foot_mean_swing_s"] for e in eps]),
            "right_foot_mean_swing_s": _finite_stats([e["right_foot_mean_swing_s"] for e in eps]),
            "mean_swing_duration_s": _finite_stats([e["mean_swing_duration_s"] for e in eps]),
            "double_support_ratio": _finite_stats([e["double_support_ratio"] for e in eps]),
            "first_lift_time_s": _finite_stats([e["first_lift_time_s"] for e in eps]),
            "first_sustained_swing_time_s": _finite_stats([e["first_sustained_swing_time_s"] for e in eps]),
            "first_sustained_swing_duration_s": _finite_stats([e["first_sustained_swing_duration_s"] for e in eps]),
            "first_sustained_swing_peak_clearance_m": _finite_stats(
                [e["first_sustained_swing_peak_clearance_m"] for e in eps]
            ),
            "first_sustained_swing_left_count": sum(1 for e in eps if e["first_sustained_swing_foot"] == "left"),
            "first_sustained_swing_right_count": sum(1 for e in eps if e["first_sustained_swing_foot"] == "right"),
            "landing_alternation_rate": _finite_stats([e["landing_alternation_rate"] for e in eps]),
        }


class LowSpeedDiagnosticObserver:
    """Measure startup latency and steady-state tracking error for low-speed commands."""

    def __init__(self, spec: DiagnosticScenarioSpec, num_envs: int, step_dt: float) -> None:
        self.spec = spec
        self.num_envs = int(num_envs)
        self.step_dt = float(step_dt)
        self.cmd_onset_s = _resolve_active_onset(spec.sequence)
        self.steady_start_abs_s = self.cmd_onset_s + float(spec.steady_start_s)
        self.rollout_warmup_s = self.steady_start_abs_s
        cmd_xy = np.asarray(spec.command[:2], dtype=np.float64)
        self.target_speed = float(np.linalg.norm(cmd_xy))
        if self.target_speed <= 1e-6:
            raise ValueError("low_speed diagnostic requires non-zero planar command")
        self.direction = cmd_xy / self.target_speed
        self.perp = np.array([-self.direction[1], self.direction[0]], dtype=np.float64)
        self.startup_threshold = self.target_speed * float(spec.startup_speed_ratio)
        self.startup_hold_steps = max(1, int(math.ceil(spec.startup_hold_s / max(self.step_dt, 1e-9))))
        self._pre_settle = _PreCommandSettleTracker(
            onset_s=self.cmd_onset_s,
            num_envs=self.num_envs,
            lin_tol=spec.settle_lin_tol_m_s,
            yaw_tol=spec.settle_yaw_tol_rad_s,
        )
        self._landings = _ActiveLandingCounter(self.num_envs, step_dt=self.step_dt)

        self._streak = np.zeros(self.num_envs, dtype=np.int64)
        self._startup_time_s = np.full(self.num_envs, np.nan, dtype=np.float64)
        self._started = np.zeros(self.num_envs, dtype=bool)
        self._steady_vel_err_sum = np.zeros(self.num_envs, dtype=np.float64)
        self._steady_along_speed_sum = np.zeros(self.num_envs, dtype=np.float64)
        self._steady_signed_along_err_sum = np.zeros(self.num_envs, dtype=np.float64)
        self._steady_lat_err_sum = np.zeros(self.num_envs, dtype=np.float64)
        self._steady_samples = np.zeros(self.num_envs, dtype=np.int64)
        self._samples = np.zeros(self.num_envs, dtype=np.int64)
        self._fell = np.zeros(self.num_envs, dtype=bool)
        self._terminated_bad = np.zeros(self.num_envs, dtype=bool)

    def __call__(
        self,
        *,
        step: int,
        time_s: float,
        command: np.ndarray,
        physical: dict[str, np.ndarray],
        alive: np.ndarray,
        terminated: np.ndarray,
        truncated: np.ndarray,
        reason: np.ndarray,
    ) -> None:
        del step
        active = np.asarray(alive, dtype=bool)
        if not active.any():
            return
        vel_xy = np.asarray(physical["base_linear_velocity_body"], dtype=np.float64)[:, :2]
        speed = np.linalg.norm(vel_xy, axis=1)
        yaw_abs = np.abs(np.asarray(physical["base_angular_velocity_body"], dtype=np.float64)[:, 2])
        step_fell = _episode_fell_step(terminated, reason)
        step_bad = _episode_failed_step(terminated, truncated, reason)

        self._samples[active] += 1
        self._fell |= active & step_fell
        self._terminated_bad |= active & step_bad

        if time_s < self.cmd_onset_s - 1e-9:
            self._pre_settle.update(
                time_s=time_s,
                speed=speed,
                yaw_abs=yaw_abs,
                active=active,
                step_fell=step_fell,
                step_bad=step_bad,
            )
            self._landings.update(physical, active, count_now=False)
            return

        self._landings.update(physical, active, count_now=True)
        cmd_xy = np.asarray(command[:2], dtype=np.float64)
        along = vel_xy @ self.direction
        lateral = vel_xy @ self.perp
        vel_err = np.linalg.norm(vel_xy - cmd_xy[None, :], axis=1)

        # Startup detection: first time along-command speed holds >= threshold for hold_steps after command onset.
        meets = active & (~self._started) & (along >= self.startup_threshold)
        breaks = active & (~self._started) & (along < self.startup_threshold)
        self._streak[meets] += 1
        self._streak[breaks] = 0
        just_started = meets & (self._streak >= self.startup_hold_steps)
        if just_started.any():
            self._started[just_started] = True
            start_time = max(0.0, float(time_s) - (self.startup_hold_steps - 1) * self.step_dt - self.cmd_onset_s)
            self._startup_time_s[just_started] = start_time

        if time_s >= self.steady_start_abs_s - 1e-9:
            self._steady_vel_err_sum[active] += vel_err[active]
            self._steady_along_speed_sum[active] += along[active]
            self._steady_signed_along_err_sum[active] += (along - self.target_speed)[active]
            self._steady_lat_err_sum[active] += np.abs(lateral)[active]
            self._steady_samples[active] += 1

    def finalize(self) -> dict[str, Any]:
        episodes: list[dict[str, Any]] = []
        startup_times: list[float | None] = []
        steady_vel_errors: list[float | None] = []
        steady_along_speeds: list[float | None] = []
        steady_signed_errors: list[float | None] = []
        steady_lat_errors: list[float | None] = []
        pre_lin_speeds: list[float | None] = []
        pre_yaw_rates: list[float | None] = []
        pre_settled_flags: list[bool] = []
        active_landings: list[float] = []
        successes: list[bool] = []
        failed_list: list[bool] = []

        for idx in range(self.num_envs):
            fell = bool(self._fell[idx])
            started = bool(self._started[idx])
            n_steady = int(self._steady_samples[idx])
            startup_t = float(self._startup_time_s[idx]) if started else None
            steady_vel = float(self._steady_vel_err_sum[idx] / n_steady) if n_steady > 0 else None
            steady_along = float(self._steady_along_speed_sum[idx] / n_steady) if n_steady > 0 else None
            steady_signed = float(self._steady_signed_along_err_sum[idx] / n_steady) if n_steady > 0 else None
            steady_lat = float(self._steady_lat_err_sum[idx] / n_steady) if n_steady > 0 else None
            pre_lin, pre_yaw, pre_settled, pre_fell = self._pre_settle.episode_metrics(idx)
            foot_stats = self._landings.episode_metrics(idx)
            landings = foot_stats["active_landings"]

            # Failing early (including during stand settle), never starting, or never reaching steady window counts as failed.
            failed = bool(self._terminated_bad[idx] or not started or n_steady == 0)
            succeeded = not failed
            startup_times.append(startup_t)
            steady_vel_errors.append(steady_vel)
            steady_along_speeds.append(steady_along)
            steady_signed_errors.append(steady_signed)
            steady_lat_errors.append(steady_lat)
            pre_lin_speeds.append(pre_lin)
            pre_yaw_rates.append(pre_yaw)
            if pre_settled is not None:
                pre_settled_flags.append(pre_settled)
            active_landings.append(float(landings))
            successes.append(succeeded)
            failed_list.append(failed)

            episodes.append(
                {
                    "env_id": idx,
                    "duration_s": float(self._samples[idx] * self.step_dt),
                    "pre_cmd_fell": pre_fell,
                    "pre_cmd_settled": pre_settled,
                    "pre_cmd_lin_speed_m_s": pre_lin,
                    "pre_cmd_yaw_rate_abs_rad_s": pre_yaw,
                    "fell": fell,
                    "started": started,
                    "failed": failed,
                    "startup_time_s": startup_t,
                    **foot_stats,
                    "steady_samples": n_steady,
                    "steady_state_vel_error_m_s": steady_vel,
                    "steady_state_along_speed_m_s": steady_along,
                    "steady_state_signed_along_error_m_s": steady_signed,
                    "steady_state_lateral_error_m_s": steady_lat,
                }
            )

        return {
            "summary": {
                "episodes": self.num_envs,
                "cmd_onset_s": float(self.cmd_onset_s),
                "target_speed_m_s": self.target_speed,
                "startup_threshold_m_s": self.startup_threshold,
                "steady_start_s": float(self.spec.steady_start_s),
                "steady_start_abs_s": float(self.steady_start_abs_s),
                "pre_cmd_settled_rate": float(np.mean(pre_settled_flags)) if pre_settled_flags else None,
                "pre_cmd_lin_speed_m_s": _finite_stats(pre_lin_speeds),
                "pre_cmd_yaw_rate_abs_rad_s": _finite_stats(pre_yaw_rates),
                "started_rate": float(np.mean(self._started)),
                "fall_rate": float(np.mean(self._fell)),
                "failed_rate": float(np.mean(failed_list)),
                "success_rate": float(np.mean(successes)),
                **self._landings.summary_metrics(),
                "startup_time_s": _finite_stats(startup_times),
                "steady_state_vel_error_m_s": _finite_stats(steady_vel_errors),
                "steady_state_along_speed_m_s": _finite_stats(steady_along_speeds),
                "steady_state_signed_along_error_m_s": _finite_stats(steady_signed_errors),
                "steady_state_lateral_error_m_s": _finite_stats(steady_lat_errors),
            },
            "episodes": episodes,
        }


class TurnInPlaceDiagnosticObserver:
    """Measure signed yaw-rate error and peak planar drift during in-place turning."""

    def __init__(self, spec: DiagnosticScenarioSpec, num_envs: int, step_dt: float) -> None:
        self.spec = spec
        self.num_envs = int(num_envs)
        self.step_dt = float(step_dt)
        self.cmd_onset_s = _resolve_active_onset(spec.sequence)
        self.steady_start_abs_s = self.cmd_onset_s + float(spec.steady_start_s)
        self.rollout_warmup_s = self.steady_start_abs_s
        self.target_yaw_rate = float(spec.command[2])
        self._pre_settle = _PreCommandSettleTracker(
            onset_s=self.cmd_onset_s,
            num_envs=self.num_envs,
            lin_tol=spec.settle_lin_tol_m_s,
            yaw_tol=spec.settle_yaw_tol_rad_s,
        )
        self._landings = _ActiveLandingCounter(self.num_envs, step_dt=self.step_dt)

        self._prev_pos_xy: np.ndarray | None = None
        self._prev_heading: np.ndarray | None = None
        self._origin_xy = np.full((self.num_envs, 2), np.nan, dtype=np.float64)
        self._turn_entered = np.zeros(self.num_envs, dtype=bool)
        self._net_yaw_rad = np.zeros(self.num_envs, dtype=np.float64)
        self._max_drift_m = np.zeros(self.num_envs, dtype=np.float64)
        self._signed_yaw_err_sum = np.zeros(self.num_envs, dtype=np.float64)
        self._abs_yaw_err_sum = np.zeros(self.num_envs, dtype=np.float64)
        self._active_samples = np.zeros(self.num_envs, dtype=np.int64)
        self._samples = np.zeros(self.num_envs, dtype=np.int64)
        self._steady_signed_yaw_err_sum = np.zeros(self.num_envs, dtype=np.float64)
        self._steady_abs_yaw_err_sum = np.zeros(self.num_envs, dtype=np.float64)
        self._steady_yaw_rate_sum = np.zeros(self.num_envs, dtype=np.float64)
        self._steady_roll_pitch_sq_sum = np.zeros(self.num_envs, dtype=np.float64)
        self._steady_effective_landings = np.zeros(self.num_envs, dtype=np.int64)
        self._prev_steady_landing_yaw = np.full(self.num_envs, np.nan, dtype=np.float64)
        self._steady_step_yaw_deltas: list[list[float]] = [[] for _ in range(self.num_envs)]
        self._steady_samples = np.zeros(self.num_envs, dtype=np.int64)
        self._fell = np.zeros(self.num_envs, dtype=bool)
        self._terminated_bad = np.zeros(self.num_envs, dtype=bool)

    def bind_initial_state(self, initial_state: dict[str, Any]) -> None:
        self._prev_pos_xy = np.asarray(array(initial_state["base_position"]), dtype=np.float64)[:, :2].copy()
        self._prev_heading = heading_angle(array(initial_state["base_quaternion"])).astype(np.float64, copy=True)

    def __call__(
        self,
        *,
        step: int,
        time_s: float,
        command: np.ndarray,
        physical: dict[str, np.ndarray],
        alive: np.ndarray,
        terminated: np.ndarray,
        truncated: np.ndarray,
        reason: np.ndarray,
    ) -> None:
        del step
        active = np.asarray(alive, dtype=bool)
        if not active.any():
            return
        pos_xy = np.asarray(physical["base_position"], dtype=np.float64)[:, :2]
        heading = heading_angle(physical["base_quaternion"]).astype(np.float64)
        vel_xy = np.asarray(physical["base_linear_velocity_body"], dtype=np.float64)[:, :2]
        speed = np.linalg.norm(vel_xy, axis=1)
        ang_vel = np.asarray(physical["base_angular_velocity_body"], dtype=np.float64)
        yaw_rate = ang_vel[:, 2]
        rp_sq = ang_vel[:, 0] ** 2 + ang_vel[:, 1] ** 2
        step_fell = _episode_fell_step(terminated, reason)
        step_bad = _episode_failed_step(terminated, truncated, reason)

        self._samples[active] += 1
        self._fell |= active & step_fell
        self._terminated_bad |= active & step_bad

        if time_s < self.cmd_onset_s - 1e-9:
            self._pre_settle.update(
                time_s=time_s,
                speed=speed,
                yaw_abs=np.abs(yaw_rate),
                active=active,
                step_fell=step_fell,
                step_bad=step_bad,
            )
            self._landings.update(physical, active, count_now=False)
            self._prev_pos_xy = pos_xy.copy()
            self._prev_heading = heading.copy()
            return

        effective = self._landings.update(physical, active, count_now=True)
        entering = active & (~self._turn_entered)
        if entering.any():
            origin = self._prev_pos_xy if self._prev_pos_xy is not None else pos_xy
            self._origin_xy[entering] = origin[entering]
            self._turn_entered[entering] = True

        if self._prev_heading is None:
            self._prev_heading = heading.copy()

        delta_heading = heading - self._prev_heading
        unwrapped = np.arctan2(np.sin(delta_heading), np.cos(delta_heading))
        in_turn = active & self._turn_entered
        self._net_yaw_rad[in_turn] += unwrapped[in_turn]
        self._prev_heading = heading.copy()
        self._prev_pos_xy = pos_xy.copy()

        drift = np.linalg.norm(pos_xy - self._origin_xy, axis=1)
        self._max_drift_m[in_turn] = np.maximum(self._max_drift_m[in_turn], drift[in_turn])

        yaw_diff = yaw_rate - float(command[2])
        self._signed_yaw_err_sum[in_turn] += yaw_diff[in_turn]
        self._abs_yaw_err_sum[in_turn] += np.abs(yaw_diff)[in_turn]
        self._active_samples[in_turn] += 1

        if time_s >= self.steady_start_abs_s - 1e-9:
            self._steady_signed_yaw_err_sum[in_turn] += yaw_diff[in_turn]
            self._steady_abs_yaw_err_sum[in_turn] += np.abs(yaw_diff)[in_turn]
            self._steady_yaw_rate_sum[in_turn] += yaw_rate[in_turn]
            self._steady_roll_pitch_sq_sum[in_turn] += rp_sq[in_turn]
            self._steady_samples[in_turn] += 1
            if effective is not None:
                n_eff = effective.sum(axis=1)
                landed = in_turn & (n_eff > 0)
                if landed.any():
                    for env_i in np.nonzero(landed)[0].tolist():
                        k = int(n_eff[env_i])
                        self._steady_effective_landings[env_i] += k
                        cur_yaw = float(self._net_yaw_rad[env_i])
                        prev_yaw = self._prev_steady_landing_yaw[env_i]
                        if np.isfinite(prev_yaw):
                            delta_per_step = (cur_yaw - float(prev_yaw)) / k
                            self._steady_step_yaw_deltas[env_i].extend([delta_per_step] * k)
                        self._prev_steady_landing_yaw[env_i] = cur_yaw

    def finalize(self) -> dict[str, Any]:
        episodes: list[dict[str, Any]] = []
        signed_all: list[float | None] = []
        abs_all: list[float | None] = []
        steady_signed: list[float | None] = []
        steady_abs: list[float | None] = []
        steady_rate: list[float | None] = []
        steady_rp_sqs: list[float | None] = []
        steady_eff_rates: list[float | None] = []
        steady_yaw_per_steps_rad: list[float | None] = []
        steady_yaw_per_steps_deg: list[float | None] = []
        yaw_ratios: list[float | None] = []
        drifts: list[float | None] = []
        net_yaw_degs: list[float | None] = []
        pre_lin_speeds: list[float | None] = []
        pre_yaw_rates: list[float | None] = []
        pre_settled_flags: list[bool] = []
        active_landings: list[float] = []
        failed_list: list[bool] = []

        for idx in range(self.num_envs):
            n_active = int(self._active_samples[idx])
            n_steady = int(self._steady_samples[idx])
            fell = bool(self._fell[idx])
            failed = bool(self._terminated_bad[idx] or not self._turn_entered[idx] or n_steady == 0)
            pre_lin, pre_yaw, pre_settled, pre_fell = self._pre_settle.episode_metrics(idx)
            foot_stats = self._landings.episode_metrics(idx)
            landings = foot_stats["active_landings"]

            s_all = float(self._signed_yaw_err_sum[idx] / n_active) if n_active > 0 else None
            a_all = float(self._abs_yaw_err_sum[idx] / n_active) if n_active > 0 else None
            s_st = float(self._steady_signed_yaw_err_sum[idx] / n_steady) if n_steady > 0 else None
            a_st = float(self._steady_abs_yaw_err_sum[idx] / n_steady) if n_steady > 0 else None
            r_st = float(self._steady_yaw_rate_sum[idx] / n_steady) if n_steady > 0 else None
            rp_sq_st = float(self._steady_roll_pitch_sq_sum[idx] / n_steady) if n_steady > 0 else None
            eff_rate = (
                float(self._steady_effective_landings[idx] / (n_steady * self.step_dt))
                if n_steady > 0
                else None
            )
            step_deltas = self._steady_step_yaw_deltas[idx]
            yps_rad = float(np.mean(step_deltas)) if step_deltas else None
            yps_deg = float(np.rad2deg(yps_rad)) if yps_rad is not None else None
            ratio = (
                float(r_st / self.target_yaw_rate)
                if r_st is not None and abs(self.target_yaw_rate) > 1e-6
                else None
            )
            drift = float(self._max_drift_m[idx]) if n_active > 0 else None
            net_deg = float(np.rad2deg(self._net_yaw_rad[idx])) if n_active > 0 else None

            signed_all.append(s_all)
            abs_all.append(a_all)
            steady_signed.append(s_st)
            steady_abs.append(a_st)
            steady_rate.append(r_st)
            steady_rp_sqs.append(rp_sq_st)
            steady_eff_rates.append(eff_rate)
            steady_yaw_per_steps_rad.append(yps_rad)
            steady_yaw_per_steps_deg.append(yps_deg)
            yaw_ratios.append(ratio)
            drifts.append(drift)
            net_yaw_degs.append(net_deg)
            pre_lin_speeds.append(pre_lin)
            pre_yaw_rates.append(pre_yaw)
            if pre_settled is not None:
                pre_settled_flags.append(pre_settled)
            active_landings.append(float(landings))
            failed_list.append(failed)

            episodes.append(
                {
                    "env_id": idx,
                    "duration_s": float(self._samples[idx] * self.step_dt),
                    "pre_cmd_fell": pre_fell,
                    "pre_cmd_settled": pre_settled,
                    "pre_cmd_lin_speed_m_s": pre_lin,
                    "pre_cmd_yaw_rate_abs_rad_s": pre_yaw,
                    "fell": fell,
                    "failed": failed,
                    **foot_stats,
                    "signed_yaw_error_rad_s": s_all,
                    "abs_yaw_error_rad_s": a_all,
                    "steady_samples": n_steady,
                    "steady_state_signed_yaw_error_rad_s": s_st,
                    "steady_state_abs_yaw_error_rad_s": a_st,
                    "steady_state_yaw_rate_rad_s": r_st,
                    "steady_roll_pitch_ang_vel_sq_rad2_s2": rp_sq_st,
                    "steady_effective_landings_per_s": eff_rate,
                    "steady_yaw_per_step_rad": yps_rad,
                    "steady_yaw_per_step_deg": yps_deg,
                    "yaw_tracking_ratio": ratio,
                    "net_yaw_deg": net_deg,
                    "max_translation_drift_m": drift,
                }
            )

        return {
            "summary": {
                "episodes": self.num_envs,
                "cmd_onset_s": float(self.cmd_onset_s),
                "target_yaw_rate_rad_s": self.target_yaw_rate,
                "steady_start_s": float(self.spec.steady_start_s),
                "steady_start_abs_s": float(self.steady_start_abs_s),
                "pre_cmd_settled_rate": float(np.mean(pre_settled_flags)) if pre_settled_flags else None,
                "pre_cmd_lin_speed_m_s": _finite_stats(pre_lin_speeds),
                "pre_cmd_yaw_rate_abs_rad_s": _finite_stats(pre_yaw_rates),
                "fall_rate": float(np.mean(self._fell)),
                "failed_rate": float(np.mean(failed_list)),
                "episode_invalid_or_fell_rate": float(np.mean(failed_list)),
                **self._landings.summary_metrics(),
                "signed_yaw_error_rad_s": _finite_stats(signed_all),
                "abs_yaw_error_rad_s": _finite_stats(abs_all),
                "steady_state_signed_yaw_error_rad_s": _finite_stats(steady_signed),
                "steady_state_abs_yaw_error_rad_s": _finite_stats(steady_abs),
                "steady_state_yaw_rate_rad_s": _finite_stats(steady_rate),
                "steady_roll_pitch_ang_vel_sq_rad2_s2": _finite_stats(steady_rp_sqs),
                "steady_effective_landings_per_s": _finite_stats(steady_eff_rates),
                "steady_yaw_per_step_rad": _finite_stats(steady_yaw_per_steps_rad),
                "steady_yaw_per_step_deg": _finite_stats(steady_yaw_per_steps_deg),
                "yaw_tracking_ratio": _finite_stats(yaw_ratios),
                "net_yaw_deg": _finite_stats(net_yaw_degs),
                "max_translation_drift_m": _finite_stats(drifts),
            },
            "episodes": episodes,
        }


class CurveTurnDiagnosticObserver:
    """Measure pre-turn forward speed, in-turn forward speed, and yaw tracking during walking turns."""

    def __init__(self, spec: DiagnosticScenarioSpec, num_envs: int, step_dt: float) -> None:
        self.spec = spec
        self.num_envs = int(num_envs)
        self.step_dt = float(step_dt)
        (
            self.walk_onset_s,
            walk_cmd,
            self.turn_onset_s,
            turn_cmd,
        ) = self._resolve_curve_phases(spec.sequence)
        self.steady_start_abs_s = self.turn_onset_s + float(spec.steady_start_s)
        self.rollout_warmup_s = self.steady_start_abs_s
        walk_xy = np.asarray(walk_cmd[:2], dtype=np.float64)
        self.pre_turn_target_speed = float(np.linalg.norm(walk_xy))
        self.walk_direction = walk_xy / self.pre_turn_target_speed
        turn_xy = np.asarray(turn_cmd[:2], dtype=np.float64)
        self.turn_target_speed = float(np.linalg.norm(turn_xy))
        self.turn_direction = turn_xy / self.turn_target_speed
        self.target_yaw_rate = float(turn_cmd[2])
        pre_turn_window_s = min(1.0, max(self.step_dt, self.turn_onset_s - self.walk_onset_s))
        self.pre_turn_window_start_s = max(self.walk_onset_s, self.turn_onset_s - pre_turn_window_s)

        self._pre_settle = _PreCommandSettleTracker(
            onset_s=self.walk_onset_s,
            num_envs=self.num_envs,
            lin_tol=spec.settle_lin_tol_m_s,
            yaw_tol=spec.settle_yaw_tol_rad_s,
        )
        self._landings = _ActiveLandingCounter(self.num_envs, step_dt=self.step_dt)

        self._prev_heading: np.ndarray | None = None
        self._turn_entered = np.zeros(self.num_envs, dtype=bool)
        self._pre_turn_speed_sum = np.zeros(self.num_envs, dtype=np.float64)
        self._pre_turn_yaw_sum = np.zeros(self.num_envs, dtype=np.float64)
        self._pre_turn_samples = np.zeros(self.num_envs, dtype=np.int64)
        self._in_turn_speed_sum = np.zeros(self.num_envs, dtype=np.float64)
        self._in_turn_vel_err_sum = np.zeros(self.num_envs, dtype=np.float64)
        self._in_turn_yaw_rate_sum = np.zeros(self.num_envs, dtype=np.float64)
        self._in_turn_signed_yaw_err_sum = np.zeros(self.num_envs, dtype=np.float64)
        self._in_turn_abs_yaw_err_sum = np.zeros(self.num_envs, dtype=np.float64)
        self._in_turn_samples = np.zeros(self.num_envs, dtype=np.int64)
        self._net_yaw_rad = np.zeros(self.num_envs, dtype=np.float64)
        self._steady_speed_sum = np.zeros(self.num_envs, dtype=np.float64)
        self._steady_vel_err_sum = np.zeros(self.num_envs, dtype=np.float64)
        self._steady_yaw_rate_sum = np.zeros(self.num_envs, dtype=np.float64)
        self._steady_signed_yaw_err_sum = np.zeros(self.num_envs, dtype=np.float64)
        self._steady_abs_yaw_err_sum = np.zeros(self.num_envs, dtype=np.float64)
        self._steady_roll_pitch_sq_sum = np.zeros(self.num_envs, dtype=np.float64)
        self._steady_effective_landings = np.zeros(self.num_envs, dtype=np.int64)
        self._prev_steady_landing_yaw = np.full(self.num_envs, np.nan, dtype=np.float64)
        self._steady_step_yaw_deltas: list[list[float]] = [[] for _ in range(self.num_envs)]
        self._steady_samples = np.zeros(self.num_envs, dtype=np.int64)
        self._samples = np.zeros(self.num_envs, dtype=np.int64)
        self._pre_turn_fell = np.zeros(self.num_envs, dtype=bool)
        self._in_turn_fell = np.zeros(self.num_envs, dtype=bool)
        self._fell = np.zeros(self.num_envs, dtype=bool)
        self._terminated_bad = np.zeros(self.num_envs, dtype=bool)

    @staticmethod
    def _resolve_curve_phases(
        sequence: Sequence[tuple[float, tuple[float, float, float]]] | None,
    ) -> tuple[float, tuple[float, float, float], float, tuple[float, float, float]]:
        if not sequence:
            raise ValueError("curve_turn observer requires a command sequence")
        ordered = sorted(sequence, key=lambda item: float(item[0]))
        walk_onset: float | None = None
        walk_cmd: tuple[float, float, float] | None = None
        for begin, cmd in ordered:
            lin = float(np.linalg.norm(np.asarray(cmd[:2], dtype=np.float64)))
            yaw = abs(float(cmd[2]))
            if walk_onset is None:
                if lin >= 1e-6 and yaw < 1e-6:
                    walk_onset = float(begin)
                    walk_cmd = cmd
            elif float(begin) > walk_onset and lin >= 1e-6 and yaw >= 1e-6:
                assert walk_cmd is not None
                return walk_onset, walk_cmd, float(begin), cmd
        raise ValueError("curve_turn sequence must include a straight-walk segment followed by a combined linear+yaw segment")

    def bind_initial_state(self, initial_state: dict[str, Any]) -> None:
        self._prev_heading = heading_angle(array(initial_state["base_quaternion"])).astype(np.float64, copy=True)

    def __call__(
        self,
        *,
        step: int,
        time_s: float,
        command: np.ndarray,
        physical: dict[str, np.ndarray],
        alive: np.ndarray,
        terminated: np.ndarray,
        truncated: np.ndarray,
        reason: np.ndarray,
    ) -> None:
        del step
        active = np.asarray(alive, dtype=bool)
        if not active.any():
            return
        vel_xy = np.asarray(physical["base_linear_velocity_body"], dtype=np.float64)[:, :2]
        speed = np.linalg.norm(vel_xy, axis=1)
        ang_vel = np.asarray(physical["base_angular_velocity_body"], dtype=np.float64)
        yaw_rate = ang_vel[:, 2]
        rp_sq = ang_vel[:, 0] ** 2 + ang_vel[:, 1] ** 2
        heading = heading_angle(physical["base_quaternion"]).astype(np.float64)
        step_fell = _episode_fell_step(terminated, reason)
        step_bad = _episode_failed_step(terminated, truncated, reason)

        self._samples[active] += 1
        self._fell |= active & step_fell
        self._terminated_bad |= active & step_bad

        if time_s < self.walk_onset_s - 1e-9:
            self._pre_settle.update(
                time_s=time_s,
                speed=speed,
                yaw_abs=np.abs(yaw_rate),
                active=active,
                step_fell=step_fell,
                step_bad=step_bad,
            )
            self._pre_turn_fell |= active & step_fell
            self._landings.update(physical, active, count_now=False)
            self._prev_heading = heading.copy()
            return

        if time_s < self.turn_onset_s - 1e-9:
            self._pre_turn_fell |= active & step_fell
            self._landings.update(physical, active, count_now=False)
            if time_s >= self.pre_turn_window_start_s - 1e-9:
                along_walk = vel_xy @ self.walk_direction
                self._pre_turn_speed_sum[active] += along_walk[active]
                self._pre_turn_yaw_sum[active] += yaw_rate[active]
                self._pre_turn_samples[active] += 1
            self._prev_heading = heading.copy()
            return

        effective = self._landings.update(physical, active, count_now=True)
        entering = active & (~self._turn_entered)
        if entering.any():
            self._turn_entered[entering] = True

        if self._prev_heading is None:
            self._prev_heading = heading.copy()

        in_turn = active & self._turn_entered
        self._in_turn_fell |= in_turn & step_fell
        delta_heading = heading - self._prev_heading
        unwrapped = np.arctan2(np.sin(delta_heading), np.cos(delta_heading))
        self._net_yaw_rad[in_turn] += unwrapped[in_turn]
        self._prev_heading = heading.copy()

        cmd_xy = np.asarray(command[:2], dtype=np.float64)
        along_turn = vel_xy @ self.turn_direction
        vel_err = np.linalg.norm(vel_xy - cmd_xy[None, :], axis=1)
        yaw_diff = yaw_rate - float(command[2])

        self._in_turn_speed_sum[in_turn] += along_turn[in_turn]
        self._in_turn_vel_err_sum[in_turn] += vel_err[in_turn]
        self._in_turn_yaw_rate_sum[in_turn] += yaw_rate[in_turn]
        self._in_turn_signed_yaw_err_sum[in_turn] += yaw_diff[in_turn]
        self._in_turn_abs_yaw_err_sum[in_turn] += np.abs(yaw_diff)[in_turn]
        self._in_turn_samples[in_turn] += 1

        if time_s >= self.steady_start_abs_s - 1e-9:
            self._steady_speed_sum[in_turn] += along_turn[in_turn]
            self._steady_vel_err_sum[in_turn] += vel_err[in_turn]
            self._steady_yaw_rate_sum[in_turn] += yaw_rate[in_turn]
            self._steady_signed_yaw_err_sum[in_turn] += yaw_diff[in_turn]
            self._steady_abs_yaw_err_sum[in_turn] += np.abs(yaw_diff)[in_turn]
            self._steady_roll_pitch_sq_sum[in_turn] += rp_sq[in_turn]
            self._steady_samples[in_turn] += 1
            if effective is not None:
                n_eff = effective.sum(axis=1)
                landed = in_turn & (n_eff > 0)
                if landed.any():
                    for env_i in np.nonzero(landed)[0].tolist():
                        k = int(n_eff[env_i])
                        self._steady_effective_landings[env_i] += k
                        cur_yaw = float(self._net_yaw_rad[env_i])
                        prev_yaw = self._prev_steady_landing_yaw[env_i]
                        if np.isfinite(prev_yaw):
                            delta_per_step = (cur_yaw - float(prev_yaw)) / k
                            self._steady_step_yaw_deltas[env_i].extend([delta_per_step] * k)
                        self._prev_steady_landing_yaw[env_i] = cur_yaw

    def finalize(self) -> dict[str, Any]:
        episodes: list[dict[str, Any]] = []
        pre_walk_lins: list[float | None] = []
        pre_walk_yaws: list[float | None] = []
        pre_walk_settled_flags: list[bool] = []
        pre_turn_speeds: list[float | None] = []
        pre_turn_yaws: list[float | None] = []
        steady_speeds: list[float | None] = []
        steady_speed_drops: list[float | None] = []
        steady_vel_errs: list[float | None] = []
        steady_yaw_rates: list[float | None] = []
        steady_signed_yaws: list[float | None] = []
        steady_abs_yaws: list[float | None] = []
        steady_rp_sqs: list[float | None] = []
        steady_eff_rates: list[float | None] = []
        steady_yaw_per_steps_rad: list[float | None] = []
        steady_yaw_per_steps_deg: list[float | None] = []
        net_yaw_degs: list[float | None] = []
        active_landings: list[float] = []
        failed_list: list[bool] = []

        for idx in range(self.num_envs):
            n_pre = int(self._pre_turn_samples[idx])
            n_in = int(self._in_turn_samples[idx])
            n_st = int(self._steady_samples[idx])
            pre_lin, pre_yaw, pre_settled, pre_walk_fell = self._pre_settle.episode_metrics(idx)
            pre_turn_v = float(self._pre_turn_speed_sum[idx] / n_pre) if n_pre > 0 else None
            pre_turn_w = float(self._pre_turn_yaw_sum[idx] / n_pre) if n_pre > 0 else None
            st_v = float(self._steady_speed_sum[idx] / n_st) if n_st > 0 else None
            st_drop = (pre_turn_v - st_v) if (pre_turn_v is not None and st_v is not None) else None
            st_verr = float(self._steady_vel_err_sum[idx] / n_st) if n_st > 0 else None
            st_w = float(self._steady_yaw_rate_sum[idx] / n_st) if n_st > 0 else None
            st_sw = float(self._steady_signed_yaw_err_sum[idx] / n_st) if n_st > 0 else None
            st_aw = float(self._steady_abs_yaw_err_sum[idx] / n_st) if n_st > 0 else None
            rp_sq_st = float(self._steady_roll_pitch_sq_sum[idx] / n_st) if n_st > 0 else None
            eff_rate = (
                float(self._steady_effective_landings[idx] / (n_st * self.step_dt))
                if n_st > 0
                else None
            )
            step_deltas = self._steady_step_yaw_deltas[idx]
            yps_rad = float(np.mean(step_deltas)) if step_deltas else None
            yps_deg = float(np.rad2deg(yps_rad)) if yps_rad is not None else None
            net_deg = float(np.rad2deg(self._net_yaw_rad[idx])) if n_in > 0 else None
            foot_stats = self._landings.episode_metrics(idx)
            landings = foot_stats["active_landings"]
            fell = bool(self._fell[idx])
            failed = bool(self._terminated_bad[idx] or not self._turn_entered[idx] or n_st == 0)

            pre_walk_lins.append(pre_lin)
            pre_walk_yaws.append(pre_yaw)
            if pre_settled is not None:
                pre_walk_settled_flags.append(pre_settled)
            pre_turn_speeds.append(pre_turn_v)
            pre_turn_yaws.append(pre_turn_w)
            steady_speeds.append(st_v)
            steady_speed_drops.append(st_drop)
            steady_vel_errs.append(st_verr)
            steady_yaw_rates.append(st_w)
            steady_signed_yaws.append(st_sw)
            steady_abs_yaws.append(st_aw)
            steady_rp_sqs.append(rp_sq_st)
            steady_eff_rates.append(eff_rate)
            steady_yaw_per_steps_rad.append(yps_rad)
            steady_yaw_per_steps_deg.append(yps_deg)
            net_yaw_degs.append(net_deg)
            active_landings.append(float(landings))
            failed_list.append(failed)

            episodes.append(
                {
                    "env_id": idx,
                    "duration_s": float(self._samples[idx] * self.step_dt),
                    "pre_walk_fell": pre_walk_fell,
                    "pre_walk_settled": pre_settled,
                    "pre_walk_lin_speed_m_s": pre_lin,
                    "pre_walk_yaw_rate_abs_rad_s": pre_yaw,
                    "pre_turn_fell": bool(self._pre_turn_fell[idx]),
                    "in_turn_fell": bool(self._in_turn_fell[idx]),
                    "fell": fell,
                    "failed": failed,
                    "pre_turn_forward_speed_m_s": pre_turn_v,
                    "pre_turn_yaw_rate_rad_s": pre_turn_w,
                    **foot_stats,
                    "steady_samples": n_st,
                    "steady_state_forward_speed_m_s": st_v,
                    "steady_state_forward_speed_drop_m_s": st_drop,
                    "steady_state_vel_error_m_s": st_verr,
                    "steady_state_yaw_rate_rad_s": st_w,
                    "steady_state_signed_yaw_error_rad_s": st_sw,
                    "steady_state_abs_yaw_error_rad_s": st_aw,
                    "steady_roll_pitch_ang_vel_sq_rad2_s2": rp_sq_st,
                    "steady_effective_landings_per_s": eff_rate,
                    "steady_yaw_per_step_rad": yps_rad,
                    "steady_yaw_per_step_deg": yps_deg,
                    "net_yaw_deg": net_deg,
                }
            )

        return {
            "summary": {
                "episodes": self.num_envs,
                "walk_onset_s": float(self.walk_onset_s),
                "turn_onset_s": float(self.turn_onset_s),
                "target_forward_speed_m_s": float(self.turn_target_speed),
                "target_yaw_rate_rad_s": float(self.target_yaw_rate),
                "steady_start_s": float(self.spec.steady_start_s),
                "steady_start_abs_s": float(self.steady_start_abs_s),
                "pre_walk_settled_rate": float(np.mean(pre_walk_settled_flags)) if pre_walk_settled_flags else None,
                "pre_walk_lin_speed_m_s": _finite_stats(pre_walk_lins),
                "pre_walk_yaw_rate_abs_rad_s": _finite_stats(pre_walk_yaws),
                "pre_turn_fall_rate": float(np.mean(self._pre_turn_fell)),
                "in_turn_fall_rate": float(np.mean(self._in_turn_fell)),
                "fall_rate": float(np.mean(self._fell)),
                "failed_rate": float(np.mean(failed_list)),
                "pre_turn_forward_speed_m_s": _finite_stats(pre_turn_speeds),
                "pre_turn_yaw_rate_rad_s": _finite_stats(pre_turn_yaws),
                **self._landings.summary_metrics(),
                "steady_state_forward_speed_m_s": _finite_stats(steady_speeds),
                "steady_state_forward_speed_drop_m_s": _finite_stats(steady_speed_drops),
                "steady_state_vel_error_m_s": _finite_stats(steady_vel_errs),
                "steady_state_yaw_rate_rad_s": _finite_stats(steady_yaw_rates),
                "steady_state_signed_yaw_error_rad_s": _finite_stats(steady_signed_yaws),
                "steady_state_abs_yaw_error_rad_s": _finite_stats(steady_abs_yaws),
                "steady_roll_pitch_ang_vel_sq_rad2_s2": _finite_stats(steady_rp_sqs),
                "steady_effective_landings_per_s": _finite_stats(steady_eff_rates),
                "steady_yaw_per_step_rad": _finite_stats(steady_yaw_per_steps_rad),
                "steady_yaw_per_step_deg": _finite_stats(steady_yaw_per_steps_deg),
                "net_yaw_deg": _finite_stats(net_yaw_degs),
            },
            "episodes": episodes,
        }


class StopTransitionDiagnosticObserver:
    """Measure braking distance, settling time, and fall rate from raw zero-command onset."""

    def __init__(self, spec: DiagnosticScenarioSpec, num_envs: int, step_dt: float) -> None:
        self.spec = spec
        self.num_envs = int(num_envs)
        self.step_dt = float(step_dt)
        self.stop_cmd_time_s, pre_cmd = self._resolve_stop_onset(spec.sequence)
        pre_xy = np.asarray(pre_cmd[:2], dtype=np.float64)
        norm = float(np.linalg.norm(pre_xy))
        self.target_pre_stop_speed_m_s = float(norm)
        self.direction = pre_xy / norm if norm > 1e-6 else np.array([1.0, 0.0], dtype=np.float64)
        self.pre_stop_window_start_s = max(0.0, self.stop_cmd_time_s - 0.5)
        self.settle_hold_steps = max(1, int(math.ceil(spec.settle_hold_s / max(self.step_dt, 1e-9))))

        self._prev_pos_xy: np.ndarray | None = None
        self._prev_speed = np.zeros(self.num_envs, dtype=np.float64)
        self._pre_win_fwd_sum = np.zeros(self.num_envs, dtype=np.float64)
        self._pre_win_lin_sum = np.zeros(self.num_envs, dtype=np.float64)
        self._pre_win_samples = np.zeros(self.num_envs, dtype=np.int64)
        self._stop_entered = np.zeros(self.num_envs, dtype=bool)
        self._stop_origin_xy = np.full((self.num_envs, 2), np.nan, dtype=np.float64)
        self._pre_stop_speed = np.full(self.num_envs, np.nan, dtype=np.float64)
        self._max_along_dist = np.full(self.num_envs, np.nan, dtype=np.float64)
        self._max_euclid_dist = np.full(self.num_envs, np.nan, dtype=np.float64)
        self._settle_streak = np.zeros(self.num_envs, dtype=np.int64)
        self._settled = np.zeros(self.num_envs, dtype=bool)
        self._settling_time_s = np.full(self.num_envs, np.nan, dtype=np.float64)
        self._samples = np.zeros(self.num_envs, dtype=np.int64)
        self._pre_stop_fell = np.zeros(self.num_envs, dtype=bool)
        self._post_stop_fell = np.zeros(self.num_envs, dtype=bool)
        self._pre_stop_bad = np.zeros(self.num_envs, dtype=bool)
        self._post_stop_bad = np.zeros(self.num_envs, dtype=bool)
        self._post_stop_foot_spacing_m = np.full(self.num_envs, np.nan, dtype=np.float64)

    @staticmethod
    def _resolve_stop_onset(
        sequence: Sequence[tuple[float, tuple[float, float, float]]] | None,
    ) -> tuple[float, tuple[float, float, float]]:
        if not sequence:
            raise ValueError("stop_transition observer requires a command sequence")
        ordered = sorted(sequence, key=lambda item: float(item[0]))
        prev_cmd = ordered[0][1]
        for begin, cmd in ordered:
            if float(np.linalg.norm(np.asarray(cmd, dtype=np.float64))) < 1e-6 and float(begin) > 0.0:
                return float(begin), prev_cmd
            prev_cmd = cmd
        raise ValueError("stop_transition sequence must include a zero command at t > 0")

    def bind_initial_state(self, initial_state: dict[str, Any]) -> None:
        self._prev_pos_xy = np.asarray(array(initial_state["base_position"]), dtype=np.float64)[:, :2].copy()

    def __call__(
        self,
        *,
        step: int,
        time_s: float,
        command: np.ndarray,
        physical: dict[str, np.ndarray],
        alive: np.ndarray,
        terminated: np.ndarray,
        truncated: np.ndarray,
        reason: np.ndarray,
    ) -> None:
        del step, command
        active = np.asarray(alive, dtype=bool)
        if not active.any():
            return
        pos_xy = np.asarray(physical["base_position"], dtype=np.float64)[:, :2]
        vel_xy = np.asarray(physical["base_linear_velocity_body"], dtype=np.float64)[:, :2]
        speed = np.linalg.norm(vel_xy, axis=1)
        yaw_abs = np.abs(np.asarray(physical["base_angular_velocity_body"], dtype=np.float64)[:, 2])

        self._samples[active] += 1
        step_fell = _episode_fell_step(terminated, reason)
        step_bad = _episode_failed_step(terminated, truncated, reason)

        if time_s < self.stop_cmd_time_s - 1e-9:
            self._pre_stop_fell |= active & step_fell
            self._pre_stop_bad |= active & step_bad
            if time_s >= self.pre_stop_window_start_s - 1e-9:
                fwd_speed = vel_xy @ self.direction
                self._pre_win_fwd_sum[active] += fwd_speed[active]
                self._pre_win_lin_sum[active] += speed[active]
                self._pre_win_samples[active] += 1
            self._prev_pos_xy = pos_xy.copy()
            self._prev_speed = speed.copy()
            return

        entering = active & (~self._stop_entered)
        if entering.any():
            origin = self._prev_pos_xy if self._prev_pos_xy is not None else pos_xy
            self._stop_origin_xy[entering] = origin[entering]
            self._pre_stop_speed[entering] = self._prev_speed[entering]
            self._max_along_dist[entering] = 0.0
            self._max_euclid_dist[entering] = 0.0
            self._stop_entered[entering] = True

        in_stop = active & self._stop_entered
        disp = pos_xy - self._stop_origin_xy
        along = disp @ self.direction
        euclid = np.linalg.norm(disp, axis=1)
        self._max_along_dist[in_stop] = np.maximum(self._max_along_dist[in_stop], along[in_stop])
        self._max_euclid_dist[in_stop] = np.maximum(self._max_euclid_dist[in_stop], euclid[in_stop])

        self._post_stop_fell |= in_stop & step_fell
        self._post_stop_bad |= in_stop & step_bad
        foot_pos = physical.get("foot_position")
        if foot_pos is not None:
            fp = np.asarray(foot_pos, dtype=np.float64)
            if fp.ndim == 3 and fp.shape[1] >= 2:
                spacing = np.linalg.norm(fp[:, 0, :2] - fp[:, 1, :2], axis=1)
                self._post_stop_foot_spacing_m[in_stop & (~step_bad)] = spacing[in_stop & (~step_bad)]

        # A step that ends in a fall/failure cannot count toward settling.
        calm = (
            in_stop
            & (~step_bad)
            & (~self._settled)
            & (speed <= self.spec.settle_lin_tol_m_s)
            & (yaw_abs <= self.spec.settle_yaw_tol_rad_s)
        )
        not_calm = in_stop & (~self._settled) & (~calm)
        self._settle_streak[calm] += 1
        self._settle_streak[not_calm] = 0
        just_settled = calm & (self._settle_streak >= self.settle_hold_steps)
        if just_settled.any():
            self._settled[just_settled] = True
            # Measure settling onset relative to raw zero-command onset time.
            onset_time = max(
                self.stop_cmd_time_s,
                float(time_s) - (self.settle_hold_steps - 1) * self.step_dt,
            )
            self._settling_time_s[just_settled] = onset_time - self.stop_cmd_time_s

        self._prev_pos_xy = pos_xy.copy()
        self._prev_speed = speed.copy()

    def finalize(self) -> dict[str, Any]:
        episodes: list[dict[str, Any]] = []
        along_dists: list[float | None] = []
        euclid_dists: list[float | None] = []
        settling_times: list[float | None] = []
        pre_speeds: list[float | None] = []
        pre_win_fwd_speeds: list[float | None] = []
        pre_win_lin_speeds: list[float | None] = []
        foot_spacings: list[float | None] = []
        fell_any: list[bool] = []
        failed_list: list[bool] = []
        success_list: list[bool] = []

        for idx in range(self.num_envs):
            entered = bool(self._stop_entered[idx])
            pre_fell = bool(self._pre_stop_fell[idx])
            post_fell = bool(self._post_stop_fell[idx])
            fell = pre_fell or post_fell
            pre_bad = bool(self._pre_stop_bad[idx])
            post_bad = bool(self._post_stop_bad[idx])
            # Falling after briefly settling still counts as a failed stop episode.
            settled = bool(self._settled[idx] and not pre_bad and not post_bad)
            failed = bool(pre_bad or post_bad or not entered or not settled)

            d_along = float(self._max_along_dist[idx]) if entered and not pre_bad else None
            d_euclid = float(self._max_euclid_dist[idx]) if entered and not pre_bad else None
            t_settle = float(self._settling_time_s[idx]) if settled else None
            v_pre = float(self._pre_stop_speed[idx]) if entered and not pre_bad else None
            n_pre_win = int(self._pre_win_samples[idx])
            v_pre_win_fwd = (
                float(self._pre_win_fwd_sum[idx] / n_pre_win)
                if entered and not pre_bad and n_pre_win > 0
                else None
            )
            v_pre_win_lin = (
                float(self._pre_win_lin_sum[idx] / n_pre_win)
                if entered and not pre_bad and n_pre_win > 0
                else None
            )

            along_dists.append(d_along)
            euclid_dists.append(d_euclid)
            settling_times.append(t_settle)
            pre_speeds.append(v_pre)
            pre_win_fwd_speeds.append(v_pre_win_fwd)
            pre_win_lin_speeds.append(v_pre_win_lin)
            spacing_val = (
                float(self._post_stop_foot_spacing_m[idx])
                if entered and not pre_bad and not post_bad and np.isfinite(self._post_stop_foot_spacing_m[idx])
                else None
            )
            foot_spacings.append(spacing_val)
            fell_any.append(fell)
            failed_list.append(failed)
            success_list.append(not failed)

            episodes.append(
                {
                    "env_id": idx,
                    "duration_s": float(self._samples[idx] * self.step_dt),
                    "entered_stop": entered,
                    "pre_stop_fell": pre_fell,
                    "post_stop_fell": post_fell,
                    "fell": fell,
                    "settled": settled,
                    "failed": failed,
                    "pre_stop_speed_m_s": v_pre,
                    "pre_stop_window_forward_speed_m_s": v_pre_win_fwd,
                    "pre_stop_window_lin_speed_m_s": v_pre_win_lin,
                    "stopping_distance_along_m": d_along,
                    "stopping_distance_euclidean_m": d_euclid,
                    "settling_time_s": t_settle,
                    "post_stop_foot_spacing_m": spacing_val,
                }
            )

        return {
            "summary": {
                "episodes": self.num_envs,
                "stop_cmd_time_s": float(self.stop_cmd_time_s),
                "target_pre_stop_speed_m_s": float(self.target_pre_stop_speed_m_s),
                "pre_stop_fall_rate": float(np.mean(self._pre_stop_fell)),
                "post_stop_fall_rate": float(np.mean(self._post_stop_fell)),
                "fall_rate": float(np.mean(fell_any)),
                "settled_rate": float(np.mean(success_list)),
                "unsettled_or_failed_rate": float(np.mean(failed_list)),
                "pre_stop_speed_m_s": _finite_stats(pre_speeds),
                "pre_stop_window_forward_speed_m_s": _finite_stats(pre_win_fwd_speeds),
                "pre_stop_window_lin_speed_m_s": _finite_stats(pre_win_lin_speeds),
                "stopping_distance_along_m": _finite_stats(along_dists),
                "stopping_distance_euclidean_m": _finite_stats(euclid_dists),
                "settling_time_s": _finite_stats(settling_times),
                "post_stop_foot_spacing_m": _finite_stats(foot_spacings),
            },
            "episodes": episodes,
        }


class RunTransitionDiagnosticObserver:
    """Measure run-boundary speed/yaw tracking, gait-clock resume latency, and post-stop foot spacing."""

    def __init__(self, spec: DiagnosticScenarioSpec, num_envs: int, step_dt: float) -> None:
        self.spec = spec
        self.num_envs = int(num_envs)
        self.step_dt = float(step_dt)
        ordered = sorted(spec.sequence or (), key=lambda item: float(item[0]))
        if not ordered:
            raise ValueError("run_transition observer requires a command sequence")
        self.target_onset_s = float(ordered[-1][0])
        self.target_cmd = np.asarray(ordered[-1][1], dtype=np.float64)
        self.steady_start_abs_s = self.target_onset_s + float(spec.steady_start_s)
        self.rollout_warmup_s = self.steady_start_abs_s
        self._target_moving = bool(np.linalg.norm(self.target_cmd[:2]) + abs(self.target_cmd[2]) > 0.05)

        self._fell = np.zeros(self.num_envs, dtype=bool)
        self._bad = np.zeros(self.num_envs, dtype=bool)
        self._samples = np.zeros(self.num_envs, dtype=np.int64)
        self._target_steps = np.zeros(self.num_envs, dtype=np.int64)
        self._clock_on_steps = np.zeros(self.num_envs, dtype=np.int64)
        self._has_clock = False
        self._clock_resumed = np.zeros(self.num_envs, dtype=bool)
        self._clock_resume_latency_s = np.full(self.num_envs, np.nan, dtype=np.float64)
        self._steady_samples = np.zeros(self.num_envs, dtype=np.int64)
        self._steady_vx_sum = np.zeros(self.num_envs, dtype=np.float64)
        self._steady_wz_sum = np.zeros(self.num_envs, dtype=np.float64)
        self._steady_vel_err_sum = np.zeros(self.num_envs, dtype=np.float64)
        self._steady_yaw_err_sum = np.zeros(self.num_envs, dtype=np.float64)
        self._final_foot_spacing_m = np.full(self.num_envs, np.nan, dtype=np.float64)
        self._landings = _ActiveLandingCounter(self.num_envs, step_dt=self.step_dt)

    def __call__(
        self,
        *,
        step: int,
        time_s: float,
        command: np.ndarray,
        physical: dict[str, np.ndarray],
        alive: np.ndarray,
        terminated: np.ndarray,
        truncated: np.ndarray,
        reason: np.ndarray,
    ) -> None:
        del step, command
        active = np.asarray(alive, dtype=bool)
        if not active.any():
            return
        self._samples[active] += 1
        step_fell = _episode_fell_step(terminated, reason)
        step_bad = _episode_failed_step(terminated, truncated, reason)
        self._fell |= active & step_fell
        self._bad |= active & step_bad
        in_target = time_s >= self.target_onset_s - 1e-9
        self._landings.update(physical, active, count_now=in_target)
        if not in_target:
            return
        self._target_steps[active] += 1
        gait_weight = physical.get("gait_weight")
        if gait_weight is not None:
            self._has_clock = True
            gw = np.asarray(gait_weight, dtype=np.float64).reshape(self.num_envs)
            on = active & (gw > 0.5)
            self._clock_on_steps[on] += 1
            just_resumed = on & (~self._clock_resumed)
            if just_resumed.any():
                self._clock_resumed[just_resumed] = True
                self._clock_resume_latency_s[just_resumed] = max(0.0, float(time_s) - self.target_onset_s)

        vel_xy = np.asarray(physical["base_linear_velocity_body"], dtype=np.float64)[:, :2]
        wz = np.asarray(physical["base_angular_velocity_body"], dtype=np.float64)[:, 2]
        if time_s >= self.steady_start_abs_s - 1e-9:
            self._steady_samples[active] += 1
            self._steady_vx_sum[active] += vel_xy[active, 0]
            self._steady_wz_sum[active] += wz[active]
            self._steady_vel_err_sum[active] += np.linalg.norm(vel_xy[active] - self.target_cmd[:2], axis=1)
            self._steady_yaw_err_sum[active] += np.abs(wz[active] - self.target_cmd[2])

        foot_pos = physical.get("foot_position")
        if foot_pos is not None:
            fp = np.asarray(foot_pos, dtype=np.float64)
            if fp.ndim == 3 and fp.shape[1] >= 2:
                spacing = np.linalg.norm(fp[:, 0, :2] - fp[:, 1, :2], axis=1)
                self._final_foot_spacing_m[active & (~step_bad)] = spacing[active & (~step_bad)]

    def finalize(self) -> dict[str, Any]:
        episodes: list[dict[str, Any]] = []
        vxs: list[float | None] = []
        wzs: list[float | None] = []
        vel_errs: list[float | None] = []
        yaw_errs: list[float | None] = []
        clock_fracs: list[float | None] = []
        resume_lats: list[float | None] = []
        non_resumed: list[bool] = []
        spacings: list[float | None] = []
        failed_list: list[bool] = []

        for idx in range(self.num_envs):
            n_steady = int(self._steady_samples[idx])
            n_target = int(self._target_steps[idx])
            vx = float(self._steady_vx_sum[idx] / n_steady) if n_steady > 0 else None
            wz = float(self._steady_wz_sum[idx] / n_steady) if n_steady > 0 else None
            verr = float(self._steady_vel_err_sum[idx] / n_steady) if n_steady > 0 else None
            yerr = float(self._steady_yaw_err_sum[idx] / n_steady) if n_steady > 0 else None
            c_frac = float(self._clock_on_steps[idx] / n_target) if self._has_clock and n_target > 0 else None
            lat = (
                float(self._clock_resume_latency_s[idx])
                if self._has_clock and np.isfinite(self._clock_resume_latency_s[idx])
                else None
            )
            not_resumed = bool(self._has_clock and not self._clock_resumed[idx])
            spacing = (
                float(self._final_foot_spacing_m[idx])
                if not self._bad[idx] and np.isfinite(self._final_foot_spacing_m[idx])
                else None
            )
            failed = bool(self._bad[idx] or n_steady == 0)
            vxs.append(vx)
            wzs.append(wz)
            vel_errs.append(verr)
            yaw_errs.append(yerr)
            clock_fracs.append(c_frac)
            resume_lats.append(lat)
            non_resumed.append(not_resumed)
            spacings.append(spacing)
            failed_list.append(failed)
            episodes.append(
                {
                    "env_id": idx,
                    "duration_s": float(self._samples[idx] * self.step_dt),
                    "fell": bool(self._fell[idx]),
                    "failed": failed,
                    "steady_state_vx_m_s": vx,
                    "steady_state_wz_rad_s": wz,
                    "steady_state_vel_error_m_s": verr,
                    "steady_state_abs_yaw_error_rad_s": yerr,
                    "clock_active_fraction": c_frac,
                    "clock_resume_latency_s": lat,
                    "clock_resumed": bool(self._clock_resumed[idx]) if self._has_clock else None,
                    "final_foot_spacing_m": spacing,
                    **self._landings.episode_metrics(idx),
                }
            )
        return {
            "summary": {
                "episodes": self.num_envs,
                "target_onset_s": float(self.target_onset_s),
                "fall_rate": float(np.mean(self._fell)),
                "failed_rate": float(np.mean(failed_list)),
                "steady_state_vx_m_s": _finite_stats(vxs),
                "steady_state_wz_rad_s": _finite_stats(wzs),
                "steady_state_vel_error_m_s": _finite_stats(vel_errs),
                "steady_state_abs_yaw_error_rad_s": _finite_stats(yaw_errs),
                "clock_active_fraction": _finite_stats(clock_fracs),
                "clock_resume_latency_s": _finite_stats(resume_lats),
                "clock_non_resume_rate": float(np.mean(non_resumed)) if self._has_clock else None,
                "final_foot_spacing_m": _finite_stats(spacings),
                **self._landings.summary_metrics(),
            },
            "episodes": episodes,
        }


def make_diagnostic_observer(spec: DiagnosticScenarioSpec, num_envs: int, step_dt: float):
    if spec.kind == "low_speed":
        return LowSpeedDiagnosticObserver(spec, num_envs, step_dt)
    if spec.kind == "turn_in_place":
        return TurnInPlaceDiagnosticObserver(spec, num_envs, step_dt)
    if spec.kind == "curve_turn":
        return CurveTurnDiagnosticObserver(spec, num_envs, step_dt)
    if spec.kind == "stop_transition":
        return StopTransitionDiagnosticObserver(spec, num_envs, step_dt)
    if spec.kind == "run_transition":
        return RunTransitionDiagnosticObserver(spec, num_envs, step_dt)
    raise ValueError(f"unsupported diagnostic kind {spec.kind!r}")


class OnnxDiagnosticPolicy:
    """Batch-compatible ONNX policy callable matching ``assessment.rollout``."""

    def __init__(self, policy_path: Path) -> None:
        import onnxruntime as ort
        from gobot.rl.policy import PolicyManifest, policy_manifest_from_onnx_metadata

        self.policy_path = Path(policy_path).resolve()
        self.session = ort.InferenceSession(str(self.policy_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        manifest = policy_manifest_from_onnx_metadata(self.session.get_modelmeta().custom_metadata_map)
        if manifest is None:
            sidecar = self.policy_path.with_name(self.policy_path.name + ".manifest.json")
            if sidecar.exists():
                manifest = PolicyManifest.from_json(sidecar.read_text(encoding="utf-8"))
        if manifest is None:
            raise ValueError(f"ONNX policy {self.policy_path} has no Gobot manifest metadata or sidecar")
        self.manifest = manifest

    def __call__(self, observation: Any) -> np.ndarray:
        obs = array(observation).astype(np.float32, copy=False)
        if obs.ndim == 1:
            obs = obs[None, :]
        return np.asarray(self.session.run(None, {self.input_name: obs})[0], dtype=np.float32)


def _git_head_short(repo_root: Path) -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo_root,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or None
    except Exception:
        return None


def _git_is_dirty(repo_root: Path) -> bool | None:
    try:
        out = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=repo_root,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return bool(out.strip())
    except Exception:
        return None


RESTORABLE_REWARD_KEYS: tuple[str, ...] = (
    "track_linear_velocity",
    "track_angular_velocity",
    "lin_vel_std",
    "ang_vel_std",
    "yaw_vel_std",
    "track_velocity_low_speed",
    "low_speed_lin_vel_std",
    "low_speed_ang_vel_std",
    "low_speed_min_command",
    "low_speed_max_command",
    "low_speed_combine",
    "stepping_gate_time",
    "stepping_gate_min_command",
    "stepping_gate_max_command",
    "stepping_gate_debounce_s",
    "stepping_gate_debounce_start_step",
    "gait_contact_match",
    "gait_stance_lift_penalty",
    "gait_swing_contact_penalty",
    "gait_swing_contact_grace",
    "gait_contact_use_debounced",
    "turn_in_place_anchor",
    "turn_in_place_anchor_deadband",
    "turn_in_place_anchor_saturation",
    "turn_in_place_anchor_braking_time",
    "turn_in_place_anchor_min_command",
    "turn_in_place_anchor_start_step",
    "straight_heading_anchor",
    "straight_heading_anchor_deadband",
    "straight_heading_anchor_saturation",
    "straight_heading_anchor_settling_time",
    "straight_heading_anchor_min_command",
    "straight_heading_anchor_start_step",
    "track_turn_in_place",
    "turn_in_place_lin_vel_std",
    "turn_in_place_ang_vel_std",
    "turn_in_place_min_command",
    "turn_in_place_max_command",
    "turn_in_place_combine",
    "track_velocity_cycle_mean",
    "cycle_mean_lin_vel_std",
    "cycle_mean_ang_vel_std",
    "cycle_mean_min_command",
    "cycle_mean_max_command",
    "cycle_mean_max_vx",
    "cycle_mean_combine",
    "cycle_mean_default_period_s",
    "cycle_mean_min_steps",
    "cycle_mean_max_steps",
)

TURN_ANCHOR_REWARD_KEYS: tuple[str, ...] = (
    "turn_in_place_anchor",
    "turn_in_place_anchor_deadband",
    "turn_in_place_anchor_saturation",
    "turn_in_place_anchor_braking_time",
    "turn_in_place_anchor_min_command",
    "turn_in_place_anchor_start_step",
)


def load_saved_checkpoint_reward_config(checkpoint_path: Path) -> tuple[dict[str, Any], int]:
    """Load saved task reward fields and runner ``num_steps_per_env`` beside a checkpoint."""
    cfg_json_path = Path(checkpoint_path).resolve().parent / "config.json"
    if not cfg_json_path.exists():
        return {}, 24
    raw = json.loads(cfg_json_path.read_text(encoding="utf-8"))
    saved_rewards = raw.get("task", {}).get("rewards", {})
    if not isinstance(saved_rewards, dict):
        saved_rewards = {}
    runner_cfg = raw.get("ppo", {}).get("runner", {})
    num_steps_per_env = int(runner_cfg.get("num_steps_per_env", 24)) if isinstance(runner_cfg, dict) else 24
    return dict(saved_rewards), num_steps_per_env


def checkpoint_training_step_counter(
    payload: Mapping[str, Any],
    *,
    num_steps_per_env: int = 24,
) -> int | None:
    """Return the exact ``common_step_counter`` recorded when a checkpoint was saved."""
    infos = payload.get("infos")
    if isinstance(infos, Mapping):
        rank_states = infos.get("rank_states")
        if isinstance(rank_states, (list, tuple)) and rank_states:
            rank0 = rank_states[0]
            if isinstance(rank0, Mapping):
                env_state = rank0.get("env_state")
                if isinstance(env_state, Mapping) and "common_step_counter" in env_state:
                    return int(env_state["common_step_counter"])
    ckpt_iter = payload.get("iter")
    if ckpt_iter is not None:
        return (int(ckpt_iter) + 1) * int(num_steps_per_env)
    return None


def restore_reward_config(cfg: Any, saved_rewards: Mapping[str, Any]) -> dict[str, Any]:
    """Restore saved reward fields onto ``cfg.rewards``, validate, and return anchor snapshot."""
    for key in RESTORABLE_REWARD_KEYS:
        if key in saved_rewards:
            setattr(cfg.rewards, key, saved_rewards[key])
    cfg.rewards.__post_init__()
    snapshot = {
        "turn_in_place_anchor": float(cfg.rewards.turn_in_place_anchor),
        "turn_in_place_anchor_deadband": float(cfg.rewards.turn_in_place_anchor_deadband),
        "turn_in_place_anchor_saturation": float(cfg.rewards.turn_in_place_anchor_saturation),
        "turn_in_place_anchor_braking_time": float(cfg.rewards.turn_in_place_anchor_braking_time),
        "turn_in_place_anchor_min_command": float(cfg.rewards.turn_in_place_anchor_min_command),
        "turn_in_place_anchor_start_step": int(cfg.rewards.turn_in_place_anchor_start_step),
    }
    for key in TURN_ANCHOR_REWARD_KEYS:
        if key in saved_rewards:
            expected = int(saved_rewards[key]) if key.endswith("_start_step") else float(saved_rewards[key])
            actual = snapshot[key]
            if isinstance(expected, int):
                if actual != expected:
                    raise RuntimeError(f"Restored reward field {key} mismatch: {actual} != {expected}")
            elif not math.isclose(actual, expected, rel_tol=0.0, abs_tol=1e-9):
                raise RuntimeError(f"Restored reward field {key} mismatch: {actual} != {expected}")
    return snapshot


class TurnAnchorFrameVerifier:
    """Frame-by-frame verifier for ``turn_in_place_anchor`` reward activation and parity."""

    def __init__(
        self,
        reward_cfg: Any,
        *,
        checkpoint_iteration: int | None = None,
        checkpoint_natural_steps: int | None = None,
        eval_step_counter_start: int | None = None,
    ) -> None:
        self.weight = float(reward_cfg.turn_in_place_anchor)
        self.deadband = float(reward_cfg.turn_in_place_anchor_deadband)
        self.saturation = float(reward_cfg.turn_in_place_anchor_saturation)
        self.braking_time = float(reward_cfg.turn_in_place_anchor_braking_time)
        self.min_command = float(reward_cfg.turn_in_place_anchor_min_command)
        self.start_step = int(reward_cfg.turn_in_place_anchor_start_step)
        self.checkpoint_iteration = checkpoint_iteration
        self.checkpoint_natural_steps = checkpoint_natural_steps
        self.eval_step_counter_start = eval_step_counter_start
        self.anchor_enabled = self.weight != 0.0
        self.checkpoint_trained_with_anchor = bool(
            self.anchor_enabled
            and (
                self.start_step <= 0
                or (
                    checkpoint_natural_steps is not None
                    and int(checkpoint_natural_steps) > self.start_step
                )
            )
        )
        self.eval_step_counter_forced = bool(
            eval_step_counter_start is not None
            and checkpoint_natural_steps is not None
            and int(eval_step_counter_start) != int(checkpoint_natural_steps)
        )
        self.anchor_active_at_eval = bool(
            self.anchor_enabled
            and (
                self.start_step <= 0
                or (
                    eval_step_counter_start is not None
                    and int(eval_step_counter_start) + 1 > self.start_step
                )
            )
        )
        self.anchor_forced_before_start_step = bool(
            self.anchor_active_at_eval and not self.checkpoint_trained_with_anchor
        )
        self._shadow = None
        self._anchor_idx: int | None = None
        self._expected_step_counter: int | None = None
        self._scenario_name: str | None = None
        self._cur: dict[str, Any] | None = None
        self.by_scenario: dict[str, dict[str, Any]] = {}

    def begin_scenario(self, env: Any, scenario_name: str) -> None:
        from ..terms import TurnInPlaceAnchorTracker

        inner_env = getattr(env, "env", env)
        if self.eval_step_counter_start is not None:
            env.set_training_progress(int(self.eval_step_counter_start))
            actual_counter = int(inner_env.common_step_counter)
            if actual_counter != int(self.eval_step_counter_start):
                raise RuntimeError(
                    f"set_training_progress failed to update inner common_step_counter: "
                    f"{actual_counter} != {int(self.eval_step_counter_start)}"
                )
        self._expected_step_counter = int(inner_env.common_step_counter)

        if self.anchor_enabled:
            if "turn_in_place_anchor" not in inner_env._reward_term_names:
                raise RuntimeError("turn_in_place_anchor enabled in config but missing from env._reward_term_names")
            if getattr(inner_env, "_turn_in_place_anchor", None) is None:
                raise RuntimeError("turn_in_place_anchor enabled in config but env._turn_in_place_anchor is None")
            self._anchor_idx = inner_env._reward_term_names.index("turn_in_place_anchor")
        else:
            self._anchor_idx = None

        self._shadow = TurnInPlaceAnchorTracker(int(env.num_envs), backend="numpy")
        self._scenario_name = str(scenario_name)
        self._cur = {
            "step_counter_start": int(self._expected_step_counter),
            "step_counter_end": int(self._expected_step_counter),
            "total_frames": 0,
            "active_step_frames": 0,
            "inactive_step_frames": 0,
            "anchored_exceed_deadband_frames": 0,
            "anchored_exceed_deadband_negative_frames": 0,
            "non_turn_frames": 0,
            "non_turn_zero_frames": 0,
            "inside_deadband_frames": 0,
            "inside_deadband_zero_frames": 0,
            "max_abs_parity_err": 0.0,
            "anchor_reward_sum": 0.0,
            "anchored_dist_sum": 0.0,
            "anchored_excess_sum": 0.0,
            "anchored_sat_frames": 0,
            "anchored_frames": 0,
        }

    def verify_step(self, env: Any, state: Any) -> dict[str, np.ndarray]:
        if self._shadow is None or self._cur is None or self._expected_step_counter is None:
            raise RuntimeError("TurnAnchorFrameVerifier.verify_step called before begin_scenario")
        inner_env = getattr(env, "env", env)
        self._expected_step_counter += 1
        actual_counter = int(inner_env.common_step_counter)
        if actual_counter != self._expected_step_counter:
            raise RuntimeError(
                f"Unexpected inner common_step_counter during {self._scenario_name}: "
                f"{actual_counter} != {self._expected_step_counter}"
            )
        self._cur["step_counter_end"] = actual_counter

        trans = state.info["transition_state"]
        pos_xy = array(trans["base_position"]).astype(np.float32)[:, :2]
        cmd = array(trans["command"]).astype(np.float32)

        was_fresh = self._shadow.fresh.copy()
        shadow_excess, _ = self._shadow.step(
            cmd,
            pos_xy,
            step_dt=float(env.step_dt),
            deadband=self.deadband,
            saturation=self.saturation,
            braking_time=self.braking_time,
            min_command=self.min_command,
            collect_stats=False,
        )
        brake_limit = self.braking_time - 1.0e-6
        braking = (~self._shadow.from_stand) & (self._shadow.turn_time < brake_limit)
        follow = (~self._shadow.was_turning) | was_fresh | braking
        anchored = self._shadow.was_turning & (~follow)
        distance = np.linalg.norm(pos_xy - self._shadow.anchor_xy, axis=1).astype(np.float32)

        if self._anchor_idx is not None:
            rterms = array(state.info["training_stats"]["reward_terms"]).astype(np.float32)
            actual_rew = rterms[:, self._anchor_idx]
        else:
            actual_rew = np.zeros((int(env.num_envs),), dtype=np.float32)

        step_active = bool(
            self.anchor_enabled and (self.start_step <= 0 or actual_counter > self.start_step)
        )
        expected_rew = (
            (np.float32(self.weight) * shadow_excess)
            if step_active
            else np.zeros_like(shadow_excess)
        )
        parity_err = float(np.max(np.abs(actual_rew - expected_rew))) if actual_rew.size else 0.0
        if parity_err > self._cur["max_abs_parity_err"]:
            self._cur["max_abs_parity_err"] = parity_err
        if parity_err > 1.0e-5:
            raise AssertionError(
                f"turn_in_place_anchor frame parity mismatch in {self._scenario_name} "
                f"at step {actual_counter}: max_abs_err={parity_err:.3e}"
            )

        n_envs = int(actual_rew.shape[0])
        self._cur["total_frames"] += n_envs
        if step_active:
            self._cur["active_step_frames"] += n_envs
            exceed_mask = anchored & (distance > self.deadband + 1.0e-6)
            non_turn_mask = ~anchored
            deadband_mask = anchored & (distance <= self.deadband)

            if self.weight < 0.0:
                if np.any(exceed_mask) and not bool(np.all(actual_rew[exceed_mask] < 0.0)):
                    raise AssertionError(
                        f"Expected strictly negative turn_in_place_anchor reward on anchored pure-turn "
                        f"frames exceeding deadband in {self._scenario_name} at step {actual_counter}"
                    )
                self._cur["anchored_exceed_deadband_frames"] += int(exceed_mask.sum())
                self._cur["anchored_exceed_deadband_negative_frames"] += int(
                    (actual_rew[exceed_mask] < 0.0).sum()
                )
            if np.any(non_turn_mask) and not bool(np.all(np.abs(actual_rew[non_turn_mask]) <= 1.0e-6)):
                raise AssertionError(
                    f"Expected zero turn_in_place_anchor reward on non-pure-turn/unanchored frames "
                    f"in {self._scenario_name} at step {actual_counter}"
                )
            if np.any(deadband_mask) and not bool(np.all(np.abs(actual_rew[deadband_mask]) <= 1.0e-6)):
                raise AssertionError(
                    f"Expected zero turn_in_place_anchor reward inside deadband "
                    f"in {self._scenario_name} at step {actual_counter}"
                )
            self._cur["non_turn_frames"] += int(non_turn_mask.sum())
            self._cur["non_turn_zero_frames"] += int((np.abs(actual_rew[non_turn_mask]) <= 1.0e-6).sum())
            self._cur["inside_deadband_frames"] += int(deadband_mask.sum())
            self._cur["inside_deadband_zero_frames"] += int(
                (np.abs(actual_rew[deadband_mask]) <= 1.0e-6).sum()
            )
        else:
            self._cur["inactive_step_frames"] += n_envs
            if not bool(np.all(np.abs(actual_rew) <= 1.0e-6)):
                raise AssertionError(
                    f"Expected zero turn_in_place_anchor reward when inactive "
                    f"in {self._scenario_name} at step {actual_counter}"
                )
            self._cur["non_turn_frames"] += int((~anchored).sum())
            self._cur["non_turn_zero_frames"] += int((np.abs(actual_rew[~anchored]) <= 1.0e-6).sum())
            inside_db = anchored & (distance <= self.deadband)
            self._cur["inside_deadband_frames"] += int(inside_db.sum())
            self._cur["inside_deadband_zero_frames"] += int((np.abs(actual_rew[inside_db]) <= 1.0e-6).sum())

        self._cur["anchor_reward_sum"] += float(actual_rew.sum())
        if np.any(anchored):
            self._cur["anchored_frames"] += int(anchored.sum())
            self._cur["anchored_dist_sum"] += float(distance[anchored].sum())
            self._cur["anchored_excess_sum"] += float(shadow_excess[anchored].sum())
            self._cur["anchored_sat_frames"] += int(
                (distance[anchored] >= self.deadband + self.saturation - 1.0e-6).sum()
            )

        done = array(state.terminated).astype(bool) | array(state.truncated).astype(bool)
        done_ids = np.flatnonzero(done)
        if done_ids.size > 0:
            self._shadow.reset(done_ids)

        return {
            "actual_reward": actual_rew,
            "expected_reward": expected_rew,
            "anchored": anchored,
            "distance": distance,
            "excess": shadow_excess,
        }

    def end_scenario(self) -> dict[str, Any]:
        if self._scenario_name is None or self._cur is None:
            raise RuntimeError("TurnAnchorFrameVerifier.end_scenario called without begin_scenario")
        out = dict(self._cur)
        anch = out["anchored_frames"]
        out["anchored_dist_mean_m"] = out["anchored_dist_sum"] / anch if anch else None
        out["anchored_excess_mean_m"] = out["anchored_excess_sum"] / anch if anch else None
        out["anchored_sat_fraction"] = out["anchored_sat_frames"] / anch if anch else None
        out["mean_anchor_reward_all_frames"] = (
            out["anchor_reward_sum"] / out["total_frames"] if out["total_frames"] else None
        )
        self.by_scenario[self._scenario_name] = out
        self._scenario_name = None
        self._cur = None
        return out

    def summary(self) -> dict[str, Any]:
        total_frames = sum(s["total_frames"] for s in self.by_scenario.values())
        active_frames = sum(s["active_step_frames"] for s in self.by_scenario.values())
        inactive_frames = sum(s["inactive_step_frames"] for s in self.by_scenario.values())
        exceed_frames = sum(s["anchored_exceed_deadband_frames"] for s in self.by_scenario.values())
        exceed_neg = sum(s["anchored_exceed_deadband_negative_frames"] for s in self.by_scenario.values())
        non_turn = sum(s["non_turn_frames"] for s in self.by_scenario.values())
        non_turn_zero = sum(s["non_turn_zero_frames"] for s in self.by_scenario.values())
        inside_db = sum(s["inside_deadband_frames"] for s in self.by_scenario.values())
        inside_db_zero = sum(s["inside_deadband_zero_frames"] for s in self.by_scenario.values())
        max_err = max((s["max_abs_parity_err"] for s in self.by_scenario.values()), default=0.0)
        return {
            "restored_anchor_cfg": {
                "turn_in_place_anchor": self.weight,
                "turn_in_place_anchor_deadband": self.deadband,
                "turn_in_place_anchor_saturation": self.saturation,
                "turn_in_place_anchor_braking_time": self.braking_time,
                "turn_in_place_anchor_min_command": self.min_command,
                "turn_in_place_anchor_start_step": self.start_step,
            },
            "checkpoint_iteration": self.checkpoint_iteration,
            "checkpoint_natural_steps": self.checkpoint_natural_steps,
            "eval_step_counter_start": self.eval_step_counter_start,
            "eval_step_counter_forced": self.eval_step_counter_forced,
            "anchor_enabled_in_config": self.anchor_enabled,
            "checkpoint_trained_with_anchor": self.checkpoint_trained_with_anchor,
            "anchor_active_at_eval": self.anchor_active_at_eval,
            "anchor_forced_before_start_step": self.anchor_forced_before_start_step,
            "total_frames": total_frames,
            "active_step_frames": active_frames,
            "inactive_step_frames": inactive_frames,
            "anchored_exceed_deadband_frames": exceed_frames,
            "anchored_exceed_deadband_negative_frames": exceed_neg,
            "non_turn_frames": non_turn,
            "non_turn_zero_frames": non_turn_zero,
            "inside_deadband_frames": inside_db,
            "inside_deadband_zero_frames": inside_db_zero,
            "max_abs_parity_err": max_err,
            "by_scenario": dict(self.by_scenario),
        }


def _build_env_cfg_for_manifest(
    manifest: Any,
    *,
    robot: str | None,
    terrain: str,
    experiment_info: dict[str, Any] | None = None,
    start_foot: str | None = None,
    scene_path: str | None = None,
):
    from ..manifest import apply_manifest_runtime_overrides
    from ..presets import Experiment, task_config

    if experiment_info is not None:
        exp = Experiment(**experiment_info)
        cfg = task_config(exp, play=True)
    else:
        robot_name = robot or str(manifest.extras.get("robot_name") or "g1")
        stage = "flat" if "flat" in str(manifest.task_name) else "rough"
        exp = Experiment(robot=robot_name, stage=stage)
        cfg = task_config(exp, play=True)

    # Preserve policy-expected observation layout, gait clock, and task name while switching terrain geometry.
    cfg.name = str(manifest.task_name)
    apply_manifest_runtime_overrides(cfg, manifest, play=True)
    if start_foot is not None and cfg.gait_clock.enabled:
        if start_foot not in ("left", "right"):
            raise ValueError(f"start_foot must be 'left' or 'right', got {start_foot!r}")
        cfg.gait_clock.default_start_foot = start_foot
        cfg.gait_clock.randomize_start_foot = False

    fixed_commands(cfg)
    cfg.episode_length_s = 1e9
    cfg.terrain_out_of_bounds = False
    cfg.spawn_jitter = 0.0
    cfg.scene_path = resolve_evaluation_scene_path(
        cfg, manifest, exp=exp, terrain=terrain, scene_path=scene_path
    )
    return exp, cfg


def run_diagnostic_scenario(
    env: Any,
    policy: Any,
    spec: DiagnosticScenarioSpec,
    *,
    seed: int = 71,
    training_step_counter: int | None = None,
    anchor_verifier: TurnAnchorFrameVerifier | None = None,
) -> dict[str, Any]:
    """Execute one diagnostic scenario through ``assessment.rollout`` and collect per-episode metrics."""
    observer = make_diagnostic_observer(spec, env.num_envs, env.step_dt)

    # Capture initial spawn state cleanly by wrapping reset once or reading on first step.
    original_reset = env.reset
    original_step = env.step

    def _reset_and_bind(*args, **kwargs):
        result = original_reset(*args, **kwargs)
        if anchor_verifier is not None:
            anchor_verifier.begin_scenario(env, spec.name)
        elif training_step_counter is not None:
            env.set_training_progress(int(training_step_counter))
            inner_env = getattr(env, "env", env)
            if int(inner_env.common_step_counter) != int(training_step_counter):
                raise RuntimeError(
                    f"set_training_progress failed to update inner common_step_counter: "
                    f"{inner_env.common_step_counter} != {int(training_step_counter)}"
                )
        if hasattr(observer, "bind_initial_state"):
            observer.bind_initial_state(env.locomotion_state())
        return result

    def _step_and_verify(*args, **kwargs):
        state = original_step(*args, **kwargs)
        if anchor_verifier is not None:
            anchor_verifier.verify_step(env, state)
        return state

    env.reset = _reset_and_bind
    if anchor_verifier is not None:
        env.step = _step_and_verify
    try:
        seq = [(float(t), tuple(float(x) for x in cmd)) for t, cmd in spec.sequence] if spec.sequence else None
        base = rollout(
            env,
            policy,
            command=spec.command,
            steps=spec.steps,
            route=False,
            seed=seed,
            sequence=seq,
            warmup_s=float(getattr(observer, "rollout_warmup_s", spec.steady_start_s)),
            step_observer=observer,
        )
    finally:
        env.reset = original_reset
        env.step = original_step
    if anchor_verifier is not None:
        anchor_verifier.end_scenario()

    diag = observer.finalize()
    return {
        "name": spec.name,
        "kind": spec.kind,
        "command": list(spec.command),
        "sequence": [[float(t), list(cmd)] for t, cmd in spec.sequence] if spec.sequence else None,
        "steps": int(spec.steps),
        "duration_s": float(spec.steps * env.step_dt),
        "summary": diag["summary"],
        "episodes": diag["episodes"],
        "rollout": {
            "admission": base["admission"],
            "survival": base["survival"],
            "fall_rate": base["fall_rate"],
            "velocity_error": base["velocity_error"],
            "yaw_error": base["yaw_error"],
            "yaw_rate_bias_rad_s": base["yaw_rate_bias_rad_s"],
            "foot_slip_m2_s2": base["foot_slip_m2_s2"],
            "minimum_base_clearance_m": base["minimum_base_clearance_m"],
            "gait": base["gait"],
            "failure_reasons": base["failure_reasons"],
        },
    }


def evaluate_diagnostics(
    policy_path: Path,
    output: Path | None = None,
    *,
    scenarios: Sequence[DiagnosticScenarioSpec] = DEFAULT_G1_DIAGNOSTIC_SCENARIOS,
    num_envs: int = 16,
    seed: int = 71,
    backend: str = "mujoco-warp",
    device: str = "cuda:0",
    terrain: str = "flat",
    scene_path: str | None = None,
    robot: str | None = None,
    allow_model_change: bool = False,
    start_foot: str | None = None,
    restore_saved_rewards: bool = False,
    training_step_counter: int | None = None,
    verify_turn_anchor: bool = False,
) -> dict[str, Any]:
    """Run the structured diagnostic suite for an ONNX policy or PPO checkpoint."""
    import torch
    from gobot.rl.checkpoint_policy import CheckpointPolicy
    from gobot.rl.locomotion import make_velocity_env
    from gobot.rl.locomotion.manifest import validate_policy
    from gobot.rl.locomotion.robot_model import robot_physics_digest
    from gobot.rl.policy import policy_manifest_from_checkpoint

    if num_envs < 1:
        raise ValueError(f"num_envs must be positive, got {num_envs}")
    if terrain not in {"flat", "rough"}:
        raise ValueError(f"diagnostic terrain must be 'flat' or 'rough', got {terrain!r}")

    policy_path = Path(policy_path).resolve()
    if policy_path.suffix.lower() == ".onnx":
        policy = OnnxDiagnosticPolicy(policy_path)
        manifest = policy.manifest
        policy_format = "onnx"
        experiment_info = None
        checkpoint_iter = None
    else:
        payload = torch.load(policy_path, map_location="cpu", weights_only=False)
        manifest = policy_manifest_from_checkpoint(payload)
        policy = CheckpointPolicy(payload["actor_state_dict"], manifest).eval().to(device)
        policy_format = "checkpoint"
        experiment_info = payload.get("infos", {}).get("experiment")
        checkpoint_iter = payload.get("iter")

    exp, cfg = _build_env_cfg_for_manifest(
        manifest,
        robot=robot,
        terrain=terrain,
        experiment_info=experiment_info,
        start_foot=start_foot,
        scene_path=scene_path,
    )
    source_scene_meta = describe_scene_terrain_resource(cfg.project_path, cfg.scene_path)
    checkpoint_natural_steps: int | None = None
    eval_step_counter: int | None = (
        int(training_step_counter) if training_step_counter is not None else None
    )
    anchor_verifier: TurnAnchorFrameVerifier | None = None
    if restore_saved_rewards or verify_turn_anchor:
        saved_rewards, num_steps_per_env = (
            load_saved_checkpoint_reward_config(policy_path)
            if policy_format == "checkpoint"
            else ({}, 24)
        )
        restore_reward_config(cfg, saved_rewards)
        if policy_format == "checkpoint":
            checkpoint_natural_steps = checkpoint_training_step_counter(
                payload, num_steps_per_env=num_steps_per_env
            )
        if eval_step_counter is None and checkpoint_natural_steps is not None:
            eval_step_counter = checkpoint_natural_steps
    if verify_turn_anchor:
        cfg.capture_transitions = True
        anchor_verifier = TurnAnchorFrameVerifier(
            cfg.rewards,
            checkpoint_iteration=checkpoint_iter,
            checkpoint_natural_steps=checkpoint_natural_steps,
            eval_step_counter_start=eval_step_counter,
        )
    max_steps = max(spec.steps for spec in scenarios)
    seconds = max_steps * float(manifest.physics_dt) * int(manifest.decimation)
    eval_root = Path(cfg.project_path) / "assets" / "evaluation"
    eval_root.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=eval_root, prefix="diag-") as directory:
        cfg.scene_path = evaluation_scene(
            cfg,
            directory,
            seed,
            continuous=(terrain == "flat"),
            speed=1.5,
            seconds=max(seconds, 12.0),
            slope=0.0,
        )
        eval_scene_meta = describe_scene_terrain_resource(cfg.project_path, cfg.scene_path)
        env = make_velocity_env(
            cfg,
            num_envs=num_envs,
            backend=backend,
            device=device,
            seed=seed,
            collect_step_extras=False,
            collect_training_stats=bool(verify_turn_anchor),
        )
        try:
            validate_policy(manifest, env, cfg, allow_model_change=allow_model_change)
            runtime_digest = robot_physics_digest(env.compiled_artifact, cfg.robot_name)
            rows, cols = env.terrain_grid_shape
            indices = np.arange(num_envs) % (rows * cols)
            env.set_terrain_assignments(indices // cols, indices % cols, fixed=True)

            results: list[dict[str, Any]] = []
            for spec in scenarios:
                cfg.spawn_offset_xy = (0.0, 0.0)
                results.append(
                    run_diagnostic_scenario(
                        env,
                        policy,
                        spec,
                        seed=seed,
                        training_step_counter=eval_step_counter,
                        anchor_verifier=anchor_verifier,
                    )
                )

            repo_root = Path(__file__).resolve().parents[5]
            report = {
                "schema_version": 2,
                "protocol": "locomotion_diagnostics_v2",
                "git_commit": _git_head_short(repo_root),
                "git_dirty": _git_is_dirty(repo_root),
                "policy_path": str(policy_path),
                "policy_format": policy_format,
                "checkpoint_iteration": checkpoint_iter,
                "robot": exp.robot,
                "task_name": str(cfg.name),
                "terrain": terrain,
                "source_scene_path": source_scene_meta["scene_path"],
                "source_scene_sha256": source_scene_meta["scene_sha256"],
                "terrain_resource_path": source_scene_meta["terrain_resource_path"],
                "terrain_resource_sha256": source_scene_meta["terrain_resource_sha256"],
                "evaluation_terrain_resource_sha256": eval_scene_meta["terrain_resource_sha256"],
                "backend": backend,
                "device": device,
                "seed": int(seed),
                "num_envs": int(num_envs),
                "step_dt": float(env.step_dt),
                "manifest_robot_digest": manifest.scene_digest,
                "runtime_robot_digest": runtime_digest,
                "model_changed": manifest.scene_digest != runtime_digest,
                "gait_clock_enabled": bool(cfg.gait_clock.enabled),
                "gait_clock_start_foot": (
                    str(cfg.gait_clock.default_start_foot) if cfg.gait_clock.enabled else None
                ),
                "scenarios": results,
            }
            if anchor_verifier is not None:
                report["turn_anchor_audit"] = anchor_verifier.summary()
            if output is not None:
                output_path = Path(output)
                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            return report
        finally:
            env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True, help="Path to .onnx policy or .pt checkpoint")
    parser.add_argument("--output", type=Path, required=True, help="Output JSON report path")
    parser.add_argument("--robot", choices=("g1", "go1"), default=None)
    parser.add_argument("--terrain", choices=("flat", "rough"), default="flat")
    parser.add_argument(
        "--scene-path",
        default=None,
        help="Explicit authored scene path (e.g. res://g1_scene.jscn); required for cross-stage flat->rough evaluation.",
    )
    parser.add_argument("--backend", choices=("mujoco-warp", "mujoco-cpu"), default="mujoco-warp")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument("--allow-model-change", action="store_true")
    parser.add_argument("--start-foot", choices=("left", "right"), default=None)
    parser.add_argument(
        "--suite",
        choices=("default", "run_transition", "all"),
        default="default",
        help="Scenario suite: 14-scenario default, 5-scenario run_transition, or all 19.",
    )
    args = parser.parse_args()

    if args.suite == "default":
        suite_scenarios = DEFAULT_G1_DIAGNOSTIC_SCENARIOS
    elif args.suite == "run_transition":
        suite_scenarios = RUN_TRANSITION_DIAGNOSTIC_SCENARIOS
    else:
        suite_scenarios = DEFAULT_G1_DIAGNOSTIC_SCENARIOS + RUN_TRANSITION_DIAGNOSTIC_SCENARIOS

    report = evaluate_diagnostics(
        args.policy,
        args.output,
        scenarios=suite_scenarios,
        num_envs=args.num_envs,
        seed=args.seed,
        backend=args.backend,
        device=args.device,
        terrain=args.terrain,
        scene_path=args.scene_path,
        robot=args.robot,
        allow_model_change=args.allow_model_change,
        start_foot=args.start_foot,
    )
    compact = [
        {"name": s["name"], "kind": s["kind"], "summary": s["summary"], "gait_landings": s["rollout"]["gait"].get("landings")}
        for s in report["scenarios"]
    ]
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
