"""Bipedal gait phase clock shared by Warp/CPU training and deployment.

Single source of truth for the 3D gait-clock observation
``(w * sin(2 * pi * phase), w * cos(2 * pi * phase), w)`` and the two-foot
swing/stance schedule ``(left, right)``.

Design follows ``mirax_mjlab``'s ``UniformVelocityCommand._update_gait`` and
``sim2sim_amp.GaitClock`` while supporting a single-step snapshot/restore
mechanism so external ``set_command()`` loops (playback, diagnostics, export
verification) advance identically to internal training loops without lag or
double-stepping.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Literal

import numpy as np


@dataclass
class BipedalGaitClockCfg:
    """Configuration for the bipedal phase clock.

    Default ``enabled=False`` preserves legacy observation layouts and training
    signatures. All scheduling fields (except ``randomize_start_foot`` and
    ``default_start_foot``) are recorded in ``PolicyManifest`` and validated at
    playback / export time.
    """

    enabled: bool = False
    period: float = 0.90
    fast_period: float | None = 0.80
    turn_period: float | None = None
    turn_fast_period: float | None = None
    turn_yaw_range: tuple[float, float] = (0.05, 0.25)
    period_magnitude_range: tuple[float, float] = (1.0, 2.4)
    fast_weight: float = 1.0
    swing_ratio: float = 0.30
    fast_swing_ratio: float | None = 0.40
    reference: tuple[float, float, float] = (0.25, 0.15, 0.60)
    amp_magnitude: float = 1.8
    blend_time_constant: float = 0.30
    stand_threshold: float = 0.05
    start_hold_time: float = 0.20
    finish_step_on_stop: bool = True
    closing_step_on_stop: bool = False
    run_speed: float | None = 1.2
    run_resume_time: float = 0.02
    run_launch_clock_s: float = 0.0
    require_feet_down_on_run_resume: bool = True
    randomize_start_foot: bool = True
    default_start_foot: Literal["left", "right"] = "left"

    def __post_init__(self) -> None:
        self.period_magnitude_range = (
            float(self.period_magnitude_range[0]),
            float(self.period_magnitude_range[1]),
        )
        self.turn_yaw_range = (
            float(self.turn_yaw_range[0]),
            float(self.turn_yaw_range[1]),
        )
        self.reference = (
            float(self.reference[0]),
            float(self.reference[1]),
            float(self.reference[2]),
        )
        if not math.isfinite(self.period) or self.period <= 0.0:
            raise ValueError("bipedal gait clock period must be finite and positive")
        if self.fast_period is not None and (
            not math.isfinite(self.fast_period) or self.fast_period <= 0.0
        ):
            raise ValueError("bipedal gait clock fast_period must be None or positive")
        if self.turn_period is not None and (
            not math.isfinite(self.turn_period) or self.turn_period <= 0.0
        ):
            raise ValueError("bipedal gait clock turn_period must be None or positive")
        if self.turn_fast_period is not None and (
            not math.isfinite(self.turn_fast_period) or self.turn_fast_period <= 0.0
        ):
            raise ValueError("bipedal gait clock turn_fast_period must be None or positive")
        low_y, high_y = self.turn_yaw_range
        if not (math.isfinite(low_y) and math.isfinite(high_y)) or high_y <= low_y or low_y < 0.0:
            raise ValueError("turn_yaw_range must satisfy 0 <= low < high")
        low_m, high_m = self.period_magnitude_range
        if not (math.isfinite(low_m) and math.isfinite(high_m)) or high_m <= low_m or low_m < 0.0:
            raise ValueError("period_magnitude_range must satisfy 0 <= low < high")
        if not math.isfinite(self.fast_weight) or not (0.0 <= self.fast_weight <= 1.0):
            raise ValueError("fast_weight must be in [0, 1]")
        if not math.isfinite(self.swing_ratio) or not (0.0 < self.swing_ratio < 0.5):
            raise ValueError("swing_ratio must be in (0, 0.5)")
        if self.fast_swing_ratio is not None and (
            not math.isfinite(self.fast_swing_ratio) or not (0.0 < self.fast_swing_ratio < 0.5)
        ):
            raise ValueError("fast_swing_ratio must be None or in (0, 0.5)")
        if any(not math.isfinite(v) or v <= 0.0 for v in self.reference):
            raise ValueError("reference scales must be three finite positive numbers")
        if not math.isfinite(self.amp_magnitude) or self.amp_magnitude <= 1.0:
            raise ValueError("amp_magnitude must be finite and > 1.0")
        if not math.isfinite(self.blend_time_constant) or self.blend_time_constant <= 0.0:
            raise ValueError("blend_time_constant must be finite and positive")
        if not math.isfinite(self.stand_threshold) or self.stand_threshold < 0.0:
            raise ValueError("stand_threshold must be finite and non-negative")
        if not math.isfinite(self.start_hold_time) or self.start_hold_time < 0.0:
            raise ValueError("start_hold_time must be finite and non-negative")
        if self.run_speed is not None and (
            not math.isfinite(self.run_speed) or self.run_speed <= 0.0
        ):
            raise ValueError("run_speed must be None or finite positive")
        if not math.isfinite(self.run_resume_time) or self.run_resume_time < 0.0:
            raise ValueError("run_resume_time must be finite and non-negative")
        if not math.isfinite(self.run_launch_clock_s) or self.run_launch_clock_s < 0.0:
            raise ValueError("run_launch_clock_s must be finite and non-negative")
        if self.default_start_foot not in ("left", "right"):
            raise ValueError(
                f"default_start_foot must be 'left' or 'right', got {self.default_start_foot!r}"
            )

    @property
    def has_turn_cadence(self) -> bool:
        return self.turn_period is not None or self.turn_fast_period is not None

    @classmethod
    def from_mapping(cls, data: dict[str, Any]) -> "BipedalGaitClockCfg":
        """Reconstruct a validated config from a serialized manifest dictionary."""
        kwargs = dict(data)
        if "period_magnitude_range" in kwargs and kwargs["period_magnitude_range"] is not None:
            kwargs["period_magnitude_range"] = tuple(float(v) for v in kwargs["period_magnitude_range"])
        if "turn_yaw_range" in kwargs and kwargs["turn_yaw_range"] is not None:
            kwargs["turn_yaw_range"] = tuple(float(v) for v in kwargs["turn_yaw_range"])
        if "reference" in kwargs and kwargs["reference"] is not None:
            kwargs["reference"] = tuple(float(v) for v in kwargs["reference"])
        return cls(**kwargs)

    def to_manifest_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict for PolicyManifest extras."""
        payload = asdict(self)
        payload["period_magnitude_range"] = list(self.period_magnitude_range)
        payload["reference"] = list(self.reference)
        if self.has_turn_cadence:
            payload["turn_yaw_range"] = list(self.turn_yaw_range)
        else:
            payload.pop("turn_period", None)
            payload.pop("turn_fast_period", None)
            payload.pop("turn_yaw_range", None)
        if float(self.run_launch_clock_s) == 0.0:
            payload.pop("run_launch_clock_s", None)
        return payload


MANIFEST_IGNORED_CLOCK_KEYS: frozenset[str] = frozenset(
    {"randomize_start_foot", "default_start_foot"}
)


def _as_np_float32_batch(value: Any, width: int, num_envs: int) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float32)
    if arr.ndim == 1:
        if arr.shape[0] != width:
            raise ValueError(f"expected width {width}, got {arr.shape}")
        return np.broadcast_to(arr[None, :], (num_envs, width)).copy()
    if arr.ndim == 2 and arr.shape == (num_envs, width):
        return arr
    raise ValueError(f"expected shape ({width},) or ({num_envs}, {width}), got {arr.shape}")


class NumpyBipedalGaitClock:
    """Float32 NumPy bipedal gait clock for CPU environments and standalone deployment."""

    def __init__(
        self,
        cfg: BipedalGaitClockCfg,
        *,
        num_envs: int = 1,
        step_dt: float = 0.02,
        seed: int = 42,
    ) -> None:
        cfg.__post_init__()
        self.cfg = cfg
        self.num_envs = int(num_envs)
        self.step_dt = float(step_dt)
        self._hold_steps = int(round(cfg.start_hold_time / self.step_dt)) if self.step_dt > 0.0 else 0
        self._reference = np.asarray(cfg.reference, dtype=np.float32)
        self._rng = np.random.default_rng(int(seed) + 7919)

        self.phase = np.zeros(self.num_envs, dtype=np.float32)
        self.weight = np.zeros(self.num_envs, dtype=np.float32)
        self.speed = np.zeros(self.num_envs, dtype=np.float32)
        self.turn_blend = np.zeros(self.num_envs, dtype=np.float32)
        self.frequency = np.full(self.num_envs, np.float32(1.0 / cfg.period), dtype=np.float32)
        self.active = np.zeros(self.num_envs, dtype=bool)
        self.hold = np.zeros(self.num_envs, dtype=np.int64)
        self.stop_swing_started = np.zeros(self.num_envs, dtype=bool)
        self.prev_double_support = np.ones(self.num_envs, dtype=bool)
        self.from_run = np.zeros(self.num_envs, dtype=bool)
        self.resume_time = np.zeros(self.num_envs, dtype=np.float32)
        self.run_launch_remaining = np.zeros(self.num_envs, dtype=np.float32)

    def reset_seed(self, seed: int) -> None:
        self._rng = np.random.default_rng(int(seed) + 7919)

    def reset(self, env_ids: np.ndarray | slice | None = None) -> None:
        idx = slice(None) if env_ids is None else np.asarray(env_ids, dtype=np.int64).reshape(-1)
        self.phase[idx] = np.float32(0.0)
        self.weight[idx] = np.float32(0.0)
        self.speed[idx] = np.float32(0.0)
        self.turn_blend[idx] = np.float32(0.0)
        self.frequency[idx] = np.float32(1.0 / self.cfg.period)
        self.active[idx] = False
        self.hold[idx] = 0
        self.stop_swing_started[idx] = False
        self.prev_double_support[idx] = True
        self.from_run[idx] = False
        self.resume_time[idx] = np.float32(0.0)
        self.run_launch_remaining[idx] = np.float32(0.0)

    def snapshot(self) -> dict[str, Any]:
        return {
            "phase": self.phase.copy(),
            "weight": self.weight.copy(),
            "speed": self.speed.copy(),
            "turn_blend": self.turn_blend.copy(),
            "frequency": self.frequency.copy(),
            "active": self.active.copy(),
            "hold": self.hold.copy(),
            "stop_swing_started": self.stop_swing_started.copy(),
            "prev_double_support": self.prev_double_support.copy(),
            "from_run": self.from_run.copy(),
            "resume_time": self.resume_time.copy(),
            "run_launch_remaining": self.run_launch_remaining.copy(),
            "rng_state": self._rng.bit_generator.state,
        }

    def restore(self, snap: dict[str, Any]) -> None:
        self.phase[...] = snap["phase"]
        self.weight[...] = snap["weight"]
        self.speed[...] = snap["speed"]
        if "turn_blend" in snap:
            self.turn_blend[...] = snap["turn_blend"]
        self.frequency[...] = snap["frequency"]
        self.active[...] = snap["active"]
        self.hold[...] = snap["hold"]
        self.stop_swing_started[...] = snap["stop_swing_started"]
        self.prev_double_support[...] = snap["prev_double_support"]
        self.from_run[...] = snap["from_run"]
        self.resume_time[...] = snap["resume_time"]
        if "run_launch_remaining" in snap:
            self.run_launch_remaining[...] = snap["run_launch_remaining"]
        else:
            self.run_launch_remaining[...] = np.float32(0.0)
        if "rng_state" in snap:
            self._rng.bit_generator.state = dict(snap["rng_state"])

    def state_dict(self) -> dict[str, Any]:
        return {"rng_state": self._rng.bit_generator.state}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if "rng_state" in state:
            self._rng.bit_generator.state = dict(state["rng_state"])

    def _command_moving(self, command: np.ndarray) -> np.ndarray:
        mag = np.linalg.norm(command[:, :2], axis=1) + np.abs(command[:, 2])
        return mag > np.float32(self.cfg.stand_threshold)

    def _swing_ratio(self, speed: np.ndarray) -> np.ndarray:
        cfg = self.cfg
        if cfg.fast_swing_ratio is None:
            return np.full_like(speed, np.float32(cfg.swing_ratio))
        return np.float32(cfg.swing_ratio) + speed * np.float32(
            cfg.fast_swing_ratio - cfg.swing_ratio
        )

    def _frequency(
        self, speed: np.ndarray, turn_blend: np.ndarray | None = None
    ) -> np.ndarray:
        cfg = self.cfg
        slow = np.float32(1.0 / cfg.period)
        if cfg.fast_period is None:
            straight = np.full_like(speed, slow)
        else:
            fast = np.float32(1.0 / cfg.fast_period)
            straight = slow + speed * (fast - slow)
        if not cfg.has_turn_cadence or turn_blend is None:
            return straight
        turn_period = cfg.turn_period if cfg.turn_period is not None else cfg.period
        turn_slow = np.float32(1.0 / turn_period)
        if cfg.turn_fast_period is not None:
            turn_fast = np.float32(1.0 / cfg.turn_fast_period)
            turn = turn_slow + speed * (turn_fast - turn_slow)
        elif cfg.turn_period is not None:
            turn = np.full_like(speed, turn_slow)
        else:
            turn = straight
        return straight + turn_blend * (turn - straight)

    def target_turn_blend(self, command: np.ndarray) -> np.ndarray:
        cfg = self.cfg
        if not cfg.has_turn_cadence:
            return np.zeros(command.shape[0], dtype=np.float32)
        yaw_mag = np.abs(command[:, 2]).astype(np.float32)
        low, high = cfg.turn_yaw_range
        x = np.clip(
            (yaw_mag - np.float32(low)) / np.float32(high - low),
            np.float32(0.0),
            np.float32(1.0),
        )
        return (x * x * (np.float32(3.0) - np.float32(2.0) * x)).astype(np.float32)

    def _base_target_weight(self, command: np.ndarray) -> np.ndarray:
        cfg = self.cfg
        normalized = np.linalg.norm(command / self._reference[None, :], axis=1).astype(np.float32)
        x = np.clip(
            (np.float32(cfg.amp_magnitude) - normalized) / np.float32(cfg.amp_magnitude - 1.0),
            np.float32(0.0),
            np.float32(1.0),
        )
        weight = x * x * (np.float32(3.0) - np.float32(2.0) * x)
        weight = np.float32(cfg.fast_weight) + np.float32(1.0 - cfg.fast_weight) * weight
        weight = np.where(self._command_moving(command), weight, np.float32(0.0))
        return weight.astype(np.float32)

    def target_weight(self, command: np.ndarray) -> np.ndarray:
        cfg = self.cfg
        weight = self._base_target_weight(command)
        if cfg.run_speed is not None:
            fade = (command[:, 0] <= np.float32(cfg.run_speed)).astype(np.float32)
            weight = weight * fade
        return weight.astype(np.float32)

    def target_speed(self, command: np.ndarray) -> np.ndarray:
        cfg = self.cfg
        if cfg.fast_period is None and cfg.turn_fast_period is None:
            return np.zeros(command.shape[0], dtype=np.float32)
        normalized = np.linalg.norm(command / self._reference[None, :], axis=1).astype(np.float32)
        low, high = cfg.period_magnitude_range
        x = np.clip(
            (normalized - np.float32(low)) / np.float32(high - low),
            np.float32(0.0),
            np.float32(1.0),
        )
        return (x * x * (np.float32(3.0) - np.float32(2.0) * x)).astype(np.float32)

    def advance(
        self,
        command: Any,
        dt: float | np.ndarray,
        *,
        intent: Any = None,
        feet_down: Any = None,
        slewing: Any = None,
        env_ids: np.ndarray | None = None,
    ) -> None:
        """Advance clock by ``dt`` seconds using this step's final command.

        Calling with ``dt = 0.0`` initializes ``stand -> moving`` starts (e.g.
        right after reset) without advancing phase, decrementing hold, or
        blending weight/speed.
        """
        cfg = self.cfg
        cmd = _as_np_float32_batch(command, 3, self.num_envs)
        intent_cmd = cmd if intent is None else _as_np_float32_batch(intent, 3, self.num_envs)
        dt_arr = (
            np.full(self.num_envs, np.float32(dt), dtype=np.float32)
            if np.ndim(dt) == 0
            else np.asarray(dt, dtype=np.float32).reshape(self.num_envs)
        )
        if env_ids is not None:
            sel = np.zeros(self.num_envs, dtype=bool)
            sel[np.asarray(env_ids, dtype=np.int64).reshape(-1)] = True
        else:
            sel = np.ones(self.num_envs, dtype=bool)
        if not np.any(sel):
            return

        if feet_down is None:
            feet_down_arr = np.ones(self.num_envs, dtype=bool)
        else:
            feet_down_arr = np.asarray(feet_down, dtype=bool).reshape(self.num_envs)
        if slewing is None:
            slewing_arr = np.zeros(self.num_envs, dtype=bool)
        else:
            slewing_arr = np.asarray(slewing, dtype=bool).reshape(self.num_envs)

        base_target = self._base_target_weight(cmd)
        if cfg.run_speed is not None:
            raw_target = (base_target * (cmd[:, 0] <= np.float32(cfg.run_speed)).astype(np.float32)).astype(np.float32)
        else:
            raw_target = base_target
        target = raw_target.copy()
        target_speed = self.target_speed(cmd)
        target_turn = self.target_turn_blend(cmd)
        moving = self._command_moving(cmd)
        was_active_with_weight = self.active & (self.weight > np.float32(0.0))
        starting = moving & (~self.active)

        double_support = np.remainder(self.phase, np.float32(0.5)) >= self._swing_ratio(self.speed)
        if cfg.finish_step_on_stop:
            finished = (~moving) & double_support
            if cfg.closing_step_on_stop:
                swing_began = self.prev_double_support & (~double_support)
                new_stop_swing = np.where(
                    moving | (~was_active_with_weight),
                    False,
                    self.stop_swing_started | swing_began,
                )
                finished = finished & new_stop_swing
            else:
                new_stop_swing = self.stop_swing_started
            new_active = moving | (was_active_with_weight & (~finished))
        else:
            new_stop_swing = self.stop_swing_started
            new_active = moving

        new_from_run = self.from_run.copy()
        new_resume_time = self.resume_time.copy()
        new_run_launch_remaining = np.zeros(self.num_envs, dtype=np.float32)
        if cfg.run_speed is not None:
            run_thr = np.float32(cfg.run_speed)
            rising = (intent_cmd[:, 0] > run_thr) | (cmd[:, 0] > run_thr)
            if cfg.run_launch_clock_s > 0.0:
                launch_start = (~self.active) & (~self.from_run) & rising & moving
                launch_cont_rem = np.where(
                    (self.run_launch_remaining > np.float32(1.0e-6)) & rising & moving,
                    self.run_launch_remaining - dt_arr,
                    np.float32(0.0),
                )
                new_run_launch_remaining = np.where(
                    launch_start,
                    np.float32(cfg.run_launch_clock_s),
                    np.where(
                        launch_cont_rem > np.float32(1.0e-6),
                        launch_cont_rem,
                        np.float32(0.0),
                    ),
                ).astype(np.float32)
                in_launch = new_run_launch_remaining > np.float32(1.0e-6)
            else:
                in_launch = np.zeros(self.num_envs, dtype=bool)
            new_from_run = new_from_run | (rising & (~in_launch))
            settled_stand = (~moving) & (~slewing_arr)
            new_from_run = new_from_run & (~settled_stand)
            blocked = new_from_run
            target = np.where(in_launch, base_target, target)
            target = np.where(blocked, np.float32(0.0), target)
            starting = starting & (~blocked)
            feet_ok = feet_down_arr if cfg.require_feet_down_on_run_resume else np.ones(self.num_envs, dtype=bool)
            settling = new_from_run & moving & (~slewing_arr) & (cmd[:, 0] <= run_thr) & feet_ok
            new_resume_time = np.where(settling, new_resume_time + dt_arr, np.float32(0.0))
            resume = settling & (new_resume_time + np.float32(1.0e-6) >= np.float32(cfg.run_resume_time))
            starting = starting | resume
            new_from_run = new_from_run & (~resume)
            new_resume_time = np.where(resume, np.float32(0.0), new_resume_time)
            target = np.where(resume, raw_target, target)

        restart = starting
        if cfg.randomize_start_foot:
            right_first = self._rng.random(self.num_envs) < 0.5
        else:
            right_first = np.full(self.num_envs, cfg.default_start_foot == "right", dtype=bool)
        start_ratio = self._swing_ratio(target_speed)
        start_phase = np.where(right_first, start_ratio, np.float32(0.5) + start_ratio).astype(np.float32)

        dt_pos = dt_arr > np.float32(0.0)
        new_hold = np.where(
            restart,
            self._hold_steps,
            np.where(
                new_active,
                np.where(dt_pos, np.maximum(self.hold - 1, 0), self.hold),
                0,
            ),
        )
        running = new_active & (~restart) & (new_hold == 0) & dt_pos
        new_phase = np.where(
            restart,
            start_phase,
            np.where(
                running,
                np.remainder(self.phase + dt_arr * self.frequency, np.float32(1.0)),
                self.phase,
            ),
        ).astype(np.float32)

        alpha = np.clip(dt_arr / np.float32(cfg.blend_time_constant), np.float32(0.0), np.float32(1.0))
        if cfg.run_speed is not None:
            blended_weight = target
        else:
            blended_weight = self.weight + alpha * (target - self.weight)
        new_weight = np.where(
            restart,
            target,
            np.where(
                moving,
                blended_weight,
                np.where(new_active, self.weight, np.float32(0.0)),
            ),
        ).astype(np.float32)

        blended_speed = self.speed + alpha * (target_speed - self.speed)
        new_speed = np.where(
            restart,
            target_speed,
            np.where(
                moving,
                blended_speed,
                np.where(new_active, self.speed, np.float32(0.0)),
            ),
        ).astype(np.float32)
        blended_turn = self.turn_blend + alpha * (target_turn - self.turn_blend)
        new_turn_blend = np.where(
            restart,
            target_turn,
            np.where(
                moving,
                blended_turn,
                np.where(new_active, self.turn_blend, np.float32(0.0)),
            ),
        ).astype(np.float32)
        new_frequency = self._frequency(new_speed, new_turn_blend).astype(np.float32)

        self.phase[sel] = new_phase[sel]
        self.weight[sel] = new_weight[sel]
        self.speed[sel] = new_speed[sel]
        self.turn_blend[sel] = new_turn_blend[sel]
        self.frequency[sel] = new_frequency[sel]
        self.active[sel] = new_active[sel]
        self.hold[sel] = new_hold[sel]
        self.stop_swing_started[sel] = new_stop_swing[sel]
        if cfg.finish_step_on_stop and cfg.closing_step_on_stop:
            self.prev_double_support[sel] = double_support[sel]
        self.from_run[sel] = new_from_run[sel]
        self.resume_time[sel] = new_resume_time[sel]
        self.run_launch_remaining[sel] = new_run_launch_remaining[sel]

    def observation(self) -> np.ndarray:
        """Return ``(N, 3)`` float32 ``(w * sin(2*pi*phase), w * cos(2*pi*phase), w)``."""
        angle = np.float32(math.tau) * self.phase
        return np.stack(
            (self.weight * np.sin(angle), self.weight * np.cos(angle), self.weight),
            axis=1,
        ).astype(np.float32, copy=False)

    def schedule(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(weight [N], desired_swing [N, 2], swing_progress [N, 2])``."""
        foot_phase = np.stack(
            (self.phase, np.remainder(self.phase - np.float32(0.5), np.float32(1.0))),
            axis=1,
        )
        ratio = self._swing_ratio(self.speed)[:, None]
        swing = foot_phase < ratio
        progress = np.clip(foot_phase / ratio, np.float32(0.0), np.float32(1.0))
        return self.weight, swing, progress


class BipedalGaitClock:
    """Torch (CUDA/CPU) bipedal gait clock mirroring ``NumpyBipedalGaitClock`` bit-for-bit."""

    def __init__(
        self,
        cfg: BipedalGaitClockCfg,
        *,
        num_envs: int,
        step_dt: float,
        device: Any,
        seed: int = 42,
    ) -> None:
        import torch

        cfg.__post_init__()
        self._torch = torch
        self.cfg = cfg
        self.num_envs = int(num_envs)
        self.step_dt = float(step_dt)
        self.device = torch.device(device)
        self._hold_steps = int(round(cfg.start_hold_time / self.step_dt)) if self.step_dt > 0.0 else 0
        self._reference = torch.tensor(cfg.reference, dtype=torch.float32, device=self.device)
        # Dedicated generator so start-foot randomization never perturbs command/DR RNG.
        self._generator = torch.Generator(device=self.device).manual_seed(int(seed) + 7919)

        self.phase = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self.weight = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self.speed = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self.turn_blend = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self.frequency = torch.full(
            (self.num_envs,), 1.0 / cfg.period, dtype=torch.float32, device=self.device
        )
        self.active = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.hold = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.stop_swing_started = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.prev_double_support = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self.from_run = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.resume_time = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self.run_launch_remaining = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)

    def reset_seed(self, seed: int) -> None:
        self._generator.manual_seed(int(seed) + 7919)

    def reset(self, env_ids: Any = None) -> None:
        torch = self._torch
        if env_ids is None:
            idx: Any = slice(None)
        else:
            idx = torch.as_tensor(env_ids, dtype=torch.long, device=self.device).reshape(-1)
            if idx.numel() == 0:
                return
        self.phase[idx] = 0.0
        self.weight[idx] = 0.0
        self.speed[idx] = 0.0
        self.turn_blend[idx] = 0.0
        self.frequency[idx] = 1.0 / self.cfg.period
        self.active[idx] = False
        self.hold[idx] = 0
        self.stop_swing_started[idx] = False
        self.prev_double_support[idx] = True
        self.from_run[idx] = False
        self.resume_time[idx] = 0.0
        self.run_launch_remaining[idx] = 0.0

    def snapshot(self) -> dict[str, Any]:
        # Always allocate normal (non-inference) tensors so subsequent reset()
        # calls outside torch.inference_mode() can safely update slices in place.
        with self._torch.inference_mode(False):
            return {
                "phase": self.phase.clone(),
                "weight": self.weight.clone(),
                "speed": self.speed.clone(),
                "turn_blend": self.turn_blend.clone(),
                "frequency": self.frequency.clone(),
                "active": self.active.clone(),
                "hold": self.hold.clone(),
                "stop_swing_started": self.stop_swing_started.clone(),
                "prev_double_support": self.prev_double_support.clone(),
                "from_run": self.from_run.clone(),
                "resume_time": self.resume_time.clone(),
                "run_launch_remaining": self.run_launch_remaining.clone(),
                "rng_state": self._generator.get_state().clone(),
            }

    def restore(self, snap: dict[str, Any]) -> None:
        self.phase.copy_(snap["phase"])
        self.weight.copy_(snap["weight"])
        self.speed.copy_(snap["speed"])
        if "turn_blend" in snap:
            self.turn_blend.copy_(snap["turn_blend"])
        self.frequency.copy_(snap["frequency"])
        self.active.copy_(snap["active"])
        self.hold.copy_(snap["hold"])
        self.stop_swing_started.copy_(snap["stop_swing_started"])
        self.prev_double_support.copy_(snap["prev_double_support"])
        self.from_run.copy_(snap["from_run"])
        self.resume_time.copy_(snap["resume_time"])
        if "run_launch_remaining" in snap:
            self.run_launch_remaining.copy_(snap["run_launch_remaining"])
        else:
            self.run_launch_remaining.zero_()
        if "rng_state" in snap:
            self._generator.set_state(snap["rng_state"])

    def state_dict(self) -> dict[str, Any]:
        return {"rng_state": self._generator.get_state().cpu()}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if "rng_state" in state:
            self._generator.set_state(state["rng_state"].cpu())

    def _command_moving(self, command: Any) -> Any:
        torch = self._torch
        mag = torch.linalg.vector_norm(command[:, :2], dim=1) + command[:, 2].abs()
        return mag > float(self.cfg.stand_threshold)

    def _swing_ratio(self, speed: Any) -> Any:
        torch = self._torch
        cfg = self.cfg
        if cfg.fast_swing_ratio is None:
            return torch.full_like(speed, float(cfg.swing_ratio))
        return float(cfg.swing_ratio) + speed * float(cfg.fast_swing_ratio - cfg.swing_ratio)

    def _frequency(self, speed: Any, turn_blend: Any = None) -> Any:
        torch = self._torch
        cfg = self.cfg
        slow = 1.0 / float(cfg.period)
        if cfg.fast_period is None:
            straight = torch.full_like(speed, slow)
        else:
            straight = slow + speed * (1.0 / float(cfg.fast_period) - slow)
        if not cfg.has_turn_cadence or turn_blend is None:
            return straight
        turn_period = cfg.turn_period if cfg.turn_period is not None else cfg.period
        turn_slow = 1.0 / float(turn_period)
        if cfg.turn_fast_period is not None:
            turn = turn_slow + speed * (1.0 / float(cfg.turn_fast_period) - turn_slow)
        elif cfg.turn_period is not None:
            turn = torch.full_like(speed, turn_slow)
        else:
            turn = straight
        return straight + turn_blend * (turn - straight)

    def target_turn_blend(self, command: Any) -> Any:
        torch = self._torch
        cfg = self.cfg
        if not cfg.has_turn_cadence:
            return torch.zeros(command.shape[0], dtype=torch.float32, device=self.device)
        yaw_mag = command[:, 2].abs()
        low, high = cfg.turn_yaw_range
        x = torch.clamp((yaw_mag - float(low)) / float(high - low), 0.0, 1.0)
        return x * x * (3.0 - 2.0 * x)

    def _base_target_weight(self, command: Any) -> Any:
        torch = self._torch
        cfg = self.cfg
        normalized = torch.linalg.vector_norm(command / self._reference.unsqueeze(0), dim=1)
        x = torch.clamp((float(cfg.amp_magnitude) - normalized) / float(cfg.amp_magnitude - 1.0), 0.0, 1.0)
        weight = x * x * (3.0 - 2.0 * x)
        weight = float(cfg.fast_weight) + (1.0 - float(cfg.fast_weight)) * weight
        weight = torch.where(self._command_moving(command), weight, torch.zeros_like(weight))
        return weight

    def target_weight(self, command: Any) -> Any:
        cfg = self.cfg
        weight = self._base_target_weight(command)
        if cfg.run_speed is not None:
            fade = (command[:, 0] <= float(cfg.run_speed)).to(dtype=weight.dtype)
            weight = weight * fade
        return weight

    def target_speed(self, command: Any) -> Any:
        torch = self._torch
        cfg = self.cfg
        if cfg.fast_period is None and cfg.turn_fast_period is None:
            return torch.zeros(command.shape[0], dtype=torch.float32, device=self.device)
        normalized = torch.linalg.vector_norm(command / self._reference.unsqueeze(0), dim=1)
        low, high = cfg.period_magnitude_range
        x = torch.clamp((normalized - float(low)) / float(high - low), 0.0, 1.0)
        return x * x * (3.0 - 2.0 * x)

    def advance(
        self,
        command: Any,
        dt: float | Any,
        *,
        intent: Any = None,
        feet_down: Any = None,
        slewing: Any = None,
        env_ids: Any = None,
    ) -> None:
        torch = self._torch
        cfg = self.cfg
        cmd = torch.as_tensor(command, dtype=torch.float32, device=self.device)
        if cmd.ndim == 1:
            cmd = cmd.unsqueeze(0).expand(self.num_envs, 3)
        intent_cmd = cmd if intent is None else torch.as_tensor(intent, dtype=torch.float32, device=self.device)
        if intent_cmd.ndim == 1:
            intent_cmd = intent_cmd.unsqueeze(0).expand(self.num_envs, 3)
        dt_t = torch.as_tensor(dt, dtype=torch.float32, device=self.device)
        if dt_t.ndim == 0:
            dt_t = dt_t.expand(self.num_envs)
        if env_ids is not None:
            ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device).reshape(-1)
            if ids.numel() == 0:
                return
            sel = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            sel[ids] = True
        else:
            sel = None

        if feet_down is None:
            feet_down_t = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        else:
            feet_down_t = torch.as_tensor(feet_down, dtype=torch.bool, device=self.device).reshape(self.num_envs)
        if slewing is None:
            slewing_t = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        else:
            slewing_t = torch.as_tensor(slewing, dtype=torch.bool, device=self.device).reshape(self.num_envs)

        base_target = self._base_target_weight(cmd)
        if cfg.run_speed is not None:
            raw_target = base_target * (cmd[:, 0] <= float(cfg.run_speed)).to(dtype=base_target.dtype)
        else:
            raw_target = base_target
        target = raw_target
        target_speed = self.target_speed(cmd)
        target_turn = self.target_turn_blend(cmd)
        moving = self._command_moving(cmd)
        was_active_with_weight = self.active & (self.weight > 0.0)
        starting = moving & (~self.active)

        double_support = torch.remainder(self.phase, 0.5) >= self._swing_ratio(self.speed)
        if cfg.finish_step_on_stop:
            finished = (~moving) & double_support
            if cfg.closing_step_on_stop:
                swing_began = self.prev_double_support & (~double_support)
                new_stop_swing = torch.where(
                    moving | (~was_active_with_weight),
                    torch.zeros_like(self.stop_swing_started),
                    self.stop_swing_started | swing_began,
                )
                finished = finished & new_stop_swing
            else:
                new_stop_swing = self.stop_swing_started
            new_active = moving | (was_active_with_weight & (~finished))
        else:
            new_stop_swing = self.stop_swing_started
            new_active = moving

        new_from_run = self.from_run
        new_resume_time = self.resume_time
        new_run_launch_remaining = torch.zeros_like(self.run_launch_remaining)
        if cfg.run_speed is not None:
            run_thr = float(cfg.run_speed)
            rising = (intent_cmd[:, 0] > run_thr) | (cmd[:, 0] > run_thr)
            if cfg.run_launch_clock_s > 0.0:
                launch_start = (~self.active) & (~self.from_run) & rising & moving
                launch_cont_rem = torch.where(
                    (self.run_launch_remaining > 1.0e-6) & rising & moving,
                    self.run_launch_remaining - dt_t,
                    torch.zeros_like(self.run_launch_remaining),
                )
                new_run_launch_remaining = torch.where(
                    launch_start,
                    torch.full_like(self.run_launch_remaining, float(cfg.run_launch_clock_s)),
                    torch.where(
                        launch_cont_rem > 1.0e-6,
                        launch_cont_rem,
                        torch.zeros_like(self.run_launch_remaining),
                    ),
                )
                in_launch = new_run_launch_remaining > 1.0e-6
            else:
                in_launch = torch.zeros_like(self.from_run)
            new_from_run = new_from_run | (rising & (~in_launch))
            settled_stand = (~moving) & (~slewing_t)
            new_from_run = new_from_run & (~settled_stand)
            blocked = new_from_run
            target = torch.where(in_launch, base_target, target)
            target = torch.where(blocked, torch.zeros_like(target), target)
            starting = starting & (~blocked)
            feet_ok = feet_down_t if cfg.require_feet_down_on_run_resume else torch.ones_like(feet_down_t)
            settling = new_from_run & moving & (~slewing_t) & (cmd[:, 0] <= run_thr) & feet_ok
            new_resume_time = torch.where(settling, new_resume_time + dt_t, torch.zeros_like(new_resume_time))
            resume = settling & (new_resume_time + 1.0e-6 >= float(cfg.run_resume_time))
            starting = starting | resume
            new_from_run = new_from_run & (~resume)
            new_resume_time = torch.where(resume, torch.zeros_like(new_resume_time), new_resume_time)
            target = torch.where(resume, raw_target, target)

        restart = starting
        if cfg.randomize_start_foot:
            right_first = torch.rand(self.num_envs, device=self.device, generator=self._generator) < 0.5
        else:
            right_first = torch.full(
                (self.num_envs,),
                cfg.default_start_foot == "right",
                dtype=torch.bool,
                device=self.device,
            )
        start_ratio = self._swing_ratio(target_speed)
        start_phase = torch.where(right_first, start_ratio, 0.5 + start_ratio)

        dt_pos = dt_t > 0.0
        new_hold = torch.where(
            restart,
            torch.full_like(self.hold, self._hold_steps),
            torch.where(
                new_active,
                torch.where(dt_pos, torch.clamp(self.hold - 1, min=0), self.hold),
                torch.zeros_like(self.hold),
            ),
        )
        running = new_active & (~restart) & (new_hold == 0) & dt_pos
        new_phase = torch.where(
            restart,
            start_phase,
            torch.where(
                running,
                torch.remainder(self.phase + dt_t * self.frequency, 1.0),
                self.phase,
            ),
        )

        alpha = torch.clamp(dt_t / float(cfg.blend_time_constant), 0.0, 1.0)
        if cfg.run_speed is not None:
            blended_weight = target
        else:
            blended_weight = self.weight + alpha * (target - self.weight)
        new_weight = torch.where(
            restart,
            target,
            torch.where(
                moving,
                blended_weight,
                torch.where(new_active, self.weight, torch.zeros_like(self.weight)),
            ),
        )

        blended_speed = self.speed + alpha * (target_speed - self.speed)
        new_speed = torch.where(
            restart,
            target_speed,
            torch.where(
                moving,
                blended_speed,
                torch.where(new_active, self.speed, torch.zeros_like(self.speed)),
            ),
        )
        blended_turn = self.turn_blend + alpha * (target_turn - self.turn_blend)
        new_turn_blend = torch.where(
            restart,
            target_turn,
            torch.where(
                moving,
                blended_turn,
                torch.where(new_active, self.turn_blend, torch.zeros_like(self.turn_blend)),
            ),
        )
        new_frequency = self._frequency(new_speed, new_turn_blend)

        if sel is None:
            self.phase.copy_(new_phase)
            self.weight.copy_(new_weight)
            self.speed.copy_(new_speed)
            self.turn_blend.copy_(new_turn_blend)
            self.frequency.copy_(new_frequency)
            self.active.copy_(new_active)
            self.hold.copy_(new_hold)
            self.stop_swing_started.copy_(new_stop_swing)
            if cfg.finish_step_on_stop and cfg.closing_step_on_stop:
                self.prev_double_support.copy_(double_support)
            self.from_run.copy_(new_from_run)
            self.resume_time.copy_(new_resume_time)
            self.run_launch_remaining.copy_(new_run_launch_remaining)
        else:
            self.phase.copy_(torch.where(sel, new_phase, self.phase))
            self.weight.copy_(torch.where(sel, new_weight, self.weight))
            self.speed.copy_(torch.where(sel, new_speed, self.speed))
            self.turn_blend.copy_(torch.where(sel, new_turn_blend, self.turn_blend))
            self.frequency.copy_(torch.where(sel, new_frequency, self.frequency))
            self.active.copy_(torch.where(sel, new_active, self.active))
            self.hold.copy_(torch.where(sel, new_hold, self.hold))
            self.stop_swing_started.copy_(torch.where(sel, new_stop_swing, self.stop_swing_started))
            if cfg.finish_step_on_stop and cfg.closing_step_on_stop:
                self.prev_double_support.copy_(torch.where(sel, double_support, self.prev_double_support))
            self.from_run.copy_(torch.where(sel, new_from_run, self.from_run))
            self.resume_time.copy_(torch.where(sel, new_resume_time, self.resume_time))
            self.run_launch_remaining.copy_(torch.where(sel, new_run_launch_remaining, self.run_launch_remaining))

    def observation(self) -> Any:
        torch = self._torch
        angle = math.tau * self.phase
        return torch.stack(
            (self.weight * torch.sin(angle), self.weight * torch.cos(angle), self.weight),
            dim=1,
        )

    def schedule(self) -> tuple[Any, Any, Any]:
        torch = self._torch
        foot_phase = torch.stack(
            (self.phase, torch.remainder(self.phase - 0.5, 1.0)),
            dim=1,
        )
        ratio = self._swing_ratio(self.speed).unsqueeze(1)
        swing = foot_phase < ratio
        progress = torch.clamp(foot_phase / ratio, 0.0, 1.0)
        return self.weight, swing, progress


__all__ = [
    "BipedalGaitClock",
    "BipedalGaitClockCfg",
    "MANIFEST_IGNORED_CLOCK_KEYS",
    "NumpyBipedalGaitClock",
]
