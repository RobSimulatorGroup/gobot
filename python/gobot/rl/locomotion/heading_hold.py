"""Opt-in outer-loop straight-motion heading hold for velocity policy playback and evaluation.

Disabled by default (``HeadingHoldCfg(enabled=False)``) so open-loop policy
evaluation and existing playback remain bit-for-bit unchanged unless explicitly
opted in. Operates purely on base yaw (or quaternion) without terrain truth,
immediately yields on any user yaw-rate command, clears locked state on reset,
and gracefully exits to open-loop on non-finite, invalid, or stale readings.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Literal, Mapping, Sequence

import numpy as np


def wrap_angle_rad(angle: np.ndarray | float) -> np.ndarray:
    """Wrap angle(s) in radians to ``[-pi, pi]``."""
    arr = np.asarray(angle, dtype=np.float64)
    return np.arctan2(np.sin(arr), np.cos(arr))


def yaw_from_quaternion(quaternion: Any) -> tuple[np.ndarray, np.ndarray]:
    """Extract world yaw (rad) and validity mask from ``wxyz`` quaternion(s).

    Accepts shape ``(4,)`` or ``(N, 4)``. Returns 1D arrays ``(yaw_rad, valid)``
    of length ``N`` where ``valid`` is ``False`` for non-finite entries or
    near-zero-norm quaternions.
    """
    q = np.asarray(quaternion, dtype=np.float64)
    if q.ndim == 1:
        if q.shape != (4,):
            raise ValueError(f"quaternion must have shape (4,) or (N, 4), got {q.shape}")
        q = q[None, :]
    elif q.ndim != 2 or q.shape[1] != 4:
        raise ValueError(f"quaternion must have shape (4,) or (N, 4), got {q.shape}")

    finite = np.all(np.isfinite(q), axis=1)
    safe_q = np.where(finite[:, None], q, 0.0)
    norm_sq = np.sum(safe_q * safe_q, axis=1)
    valid = finite & (norm_sq >= 1.0e-12)
    inv_norm = np.where(valid, 1.0 / np.sqrt(np.maximum(norm_sq, 1.0e-12)), 0.0)
    qn = safe_q * inv_norm[:, None]
    w, x, y, z = qn[:, 0], qn[:, 1], qn[:, 2], qn[:, 3]
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    yaw = np.where(valid, yaw, np.nan)
    return yaw, valid


def _check_finite_number(name: str, value: Any, *, allow_zero: bool = True, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if positive and out <= 0.0:
        raise ValueError(f"{name} must be positive, got {out}")
    if not allow_zero and out <= 0.0:
        raise ValueError(f"{name} must be positive, got {out}")
    if out < 0.0:
        raise ValueError(f"{name} must be non-negative, got {out}")
    return out


def _check_int_ge(name: str, value: Any, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return int(value)


@dataclass(frozen=True)
class HeadingHoldCfg:
    """Configuration for the opt-in straight-motion heading-hold outer loop."""

    enabled: bool = False
    kp: float = 1.5
    max_yaw_rate: float = 0.6
    deadband_rad: float = 0.0
    min_linear_speed: float = 0.05
    yaw_command_threshold: float = 1.0e-3
    lock_on_reset: bool = False
    max_stale_steps: int | None = 5
    reengage_valid_steps: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError(f"enabled must be bool, got {self.enabled!r}")
        if not isinstance(self.lock_on_reset, bool):
            raise ValueError(f"lock_on_reset must be bool, got {self.lock_on_reset!r}")
        _check_finite_number("kp", self.kp)
        _check_finite_number("max_yaw_rate", self.max_yaw_rate, positive=True)
        _check_finite_number("deadband_rad", self.deadband_rad)
        _check_finite_number("min_linear_speed", self.min_linear_speed)
        _check_finite_number("yaw_command_threshold", self.yaw_command_threshold)
        if self.max_stale_steps is not None:
            _check_int_ge("max_stale_steps", self.max_stale_steps, 1)
        _check_int_ge("reengage_valid_steps", self.reengage_valid_steps, 1)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "HeadingHoldCfg":
        return cls(**dict(data))


@dataclass(frozen=True)
class HeadingHoldStepInfo:
    """Per-environment diagnostics returned by ``HeadingHoldController.apply``."""

    active: np.ndarray
    locked: np.ndarray
    faulted: np.ndarray
    takeover: np.ndarray
    heading_error_rad: np.ndarray
    wz_correction: np.ndarray
    target_yaw_rad: np.ndarray
    measured_yaw_rad: np.ndarray


class HeadingHoldController:
    """Vectorized proportional outer-loop heading hold for straight walking/running.

    State is isolated per environment (works identically for ``num_envs=1`` playback
    and batched ``num_envs=N`` evaluation). Never mutates caller command buffers.
    """

    def __init__(self, cfg: HeadingHoldCfg | None = None, *, num_envs: int = 1) -> None:
        _check_int_ge("num_envs", num_envs, 1)
        self.cfg = cfg if cfg is not None else HeadingHoldCfg()
        self.num_envs = int(num_envs)
        self._enabled = bool(self.cfg.enabled)
        self._locked = np.zeros(self.num_envs, dtype=bool)
        self._target_yaw = np.full(self.num_envs, np.nan, dtype=np.float64)
        self._faulted = np.zeros(self.num_envs, dtype=bool)
        self._valid_streak = np.zeros(self.num_envs, dtype=np.int64)
        self._has_seq = np.zeros(self.num_envs, dtype=bool)
        self._last_seq = np.zeros(self.num_envs, dtype=np.int64)
        self._stale_steps = np.zeros(self.num_envs, dtype=np.int64)

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def locked(self) -> np.ndarray:
        return self._locked.copy()

    @property
    def target_yaw(self) -> np.ndarray:
        return self._target_yaw.copy()

    @property
    def faulted(self) -> np.ndarray:
        return self._faulted.copy()

    def set_enabled(self, enabled: bool) -> bool:
        flag = bool(enabled)
        if flag != self._enabled:
            self._enabled = flag
            self.reset()
        return self._enabled

    def _resolve_env_ids(self, env_ids: Sequence[int] | np.ndarray | None) -> np.ndarray:
        if env_ids is None:
            return np.arange(self.num_envs, dtype=np.int64)
        ids = np.asarray(env_ids, dtype=np.int64).reshape(-1)
        if ids.size > 0 and (np.any(ids < 0) or np.any(ids >= self.num_envs)):
            raise ValueError(f"env_ids out of range for num_envs={self.num_envs}: {ids.tolist()}")
        return ids

    def _extract_yaw_and_valid(
        self,
        *,
        yaw: Any = None,
        quaternion: Any = None,
        valid: Any = None,
        expected_len: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        if (yaw is None) == (quaternion is None):
            raise ValueError("supply exactly one of 'yaw' or 'quaternion'")
        if quaternion is not None:
            measured_yaw, meas_valid = yaw_from_quaternion(quaternion)
            if measured_yaw.shape[0] == 1 and expected_len > 1:
                measured_yaw = np.broadcast_to(measured_yaw, (expected_len,)).copy()
                meas_valid = np.broadcast_to(meas_valid, (expected_len,)).copy()
            elif measured_yaw.shape[0] != expected_len:
                raise ValueError(
                    f"quaternion batch size ({measured_yaw.shape[0]}) does not match expected ({expected_len})"
                )
        else:
            raw_yaw = np.asarray(yaw, dtype=np.float64)
            if raw_yaw.ndim == 0:
                measured_yaw = np.full(expected_len, float(raw_yaw), dtype=np.float64)
            else:
                measured_yaw = raw_yaw.reshape(-1)
                if measured_yaw.shape[0] == 1 and expected_len > 1:
                    measured_yaw = np.broadcast_to(measured_yaw, (expected_len,)).copy()
                elif measured_yaw.shape[0] != expected_len:
                    raise ValueError(
                        f"yaw length ({measured_yaw.shape[0]}) does not match expected ({expected_len})"
                    )
            meas_valid = np.isfinite(measured_yaw)

        if valid is not None:
            valid_arr = np.asarray(valid, dtype=bool)
            if valid_arr.ndim == 0:
                meas_valid = meas_valid & bool(valid_arr)
            else:
                valid_1d = valid_arr.reshape(-1)
                if valid_1d.shape[0] == 1 and expected_len > 1:
                    valid_1d = np.broadcast_to(valid_1d, (expected_len,))
                elif valid_1d.shape[0] != expected_len:
                    raise ValueError(
                        f"valid mask length ({valid_1d.shape[0]}) does not match expected ({expected_len})"
                    )
                meas_valid = meas_valid & valid_1d

        measured_yaw = np.where(meas_valid, wrap_angle_rad(np.where(meas_valid, measured_yaw, 0.0)), np.nan)
        return measured_yaw, meas_valid

    def reset(
        self,
        env_ids: Sequence[int] | np.ndarray | None = None,
        *,
        initial_yaw: Any = None,
        initial_quaternion: Any = None,
        valid: Any = None,
    ) -> None:
        """Clear heading-hold state for ``env_ids`` (or all envs).

        When ``cfg.lock_on_reset`` is True and a valid initial yaw/quaternion is
        supplied, latches the post-reset heading cleanly for those environments.
        """
        ids = self._resolve_env_ids(env_ids)
        if ids.size == 0:
            return
        self._locked[ids] = False
        self._target_yaw[ids] = np.nan
        self._faulted[ids] = False
        self._valid_streak[ids] = 0
        self._has_seq[ids] = False
        self._last_seq[ids] = 0
        self._stale_steps[ids] = 0

        if self._enabled and self.cfg.lock_on_reset and (initial_yaw is not None or initial_quaternion is not None):
            init_yaw, init_valid = self._extract_yaw_and_valid(
                yaw=initial_yaw,
                quaternion=initial_quaternion,
                valid=valid,
                expected_len=ids.size,
            )
            good = init_valid
            if np.any(good):
                good_ids = ids[good]
                self._locked[good_ids] = True
                self._target_yaw[good_ids] = init_yaw[good]

    def set_target_heading(
        self,
        yaw: Any,
        env_ids: Sequence[int] | np.ndarray | None = None,
    ) -> None:
        """Explicitly latch target heading(s) in radians."""
        ids = self._resolve_env_ids(env_ids)
        if ids.size == 0:
            return
        target_yaw, target_valid = self._extract_yaw_and_valid(yaw=yaw, expected_len=ids.size)
        if not bool(np.all(target_valid)):
            raise ValueError("set_target_heading requires finite yaw values")
        self._locked[ids] = True
        self._target_yaw[ids] = target_yaw

    def apply(
        self,
        command: Any,
        *,
        yaw: Any = None,
        quaternion: Any = None,
        valid: Any = None,
        sample_seq: Any = None,
    ) -> tuple[np.ndarray, HeadingHoldStepInfo]:
        """Compute assisted velocity command(s) without mutating ``command``."""
        raw_cmd = np.asarray(command, dtype=np.float32)
        scalar_input = raw_cmd.ndim == 1
        if scalar_input:
            if raw_cmd.shape != (3,):
                raise ValueError(f"command must have shape (3,) or (num_envs, 3), got {raw_cmd.shape}")
            cmd_batch = np.broadcast_to(raw_cmd[None, :], (self.num_envs, 3)).copy()
        elif raw_cmd.ndim == 2 and raw_cmd.shape == (self.num_envs, 3):
            cmd_batch = raw_cmd.copy()
        else:
            raise ValueError(
                f"command must have shape (3,) or ({self.num_envs}, 3), got {raw_cmd.shape}"
            )

        if not self._enabled:
            zeros_b = np.zeros(self.num_envs, dtype=bool)
            zeros_f = np.zeros(self.num_envs, dtype=np.float64)
            info = HeadingHoldStepInfo(
                active=zeros_b,
                locked=self._locked.copy(),
                faulted=zeros_b,
                takeover=zeros_b,
                heading_error_rad=zeros_f,
                wz_correction=zeros_f,
                target_yaw_rad=self._target_yaw.copy(),
                measured_yaw_rad=np.full(self.num_envs, np.nan, dtype=np.float64),
            )
            return (cmd_batch[0] if (scalar_input and self.num_envs == 1) else cmd_batch), info

        measured_yaw, meas_valid = self._extract_yaw_and_valid(
            yaw=yaw,
            quaternion=quaternion,
            valid=valid,
            expected_len=self.num_envs,
        )

        # Optional staleness detection via monotonic sensor sequence counter.
        if sample_seq is not None:
            seq_arr = np.asarray(sample_seq, dtype=np.int64)
            if seq_arr.ndim == 0:
                seq_1d = np.full(self.num_envs, int(seq_arr), dtype=np.int64)
            else:
                seq_1d = seq_arr.reshape(-1)
                if seq_1d.shape[0] == 1 and self.num_envs > 1:
                    seq_1d = np.broadcast_to(seq_1d, (self.num_envs,))
                elif seq_1d.shape[0] != self.num_envs:
                    raise ValueError(
                        f"sample_seq length ({seq_1d.shape[0]}) does not match num_envs ({self.num_envs})"
                    )
            same_seq = self._has_seq & (seq_1d == self._last_seq)
            self._stale_steps = np.where(same_seq, self._stale_steps + 1, 0)
            self._last_seq = seq_1d.copy()
            self._has_seq[:] = True
            if self.cfg.max_stale_steps is not None:
                stale_fault = self._stale_steps >= int(self.cfg.max_stale_steps)
                meas_valid = meas_valid & (~stale_fault)

        # Sensor dropout & recovery handling: immediately yield to open-loop on fault.
        bad = ~meas_valid
        if np.any(bad):
            self._faulted[bad] = True
            self._locked[bad] = False
            self._target_yaw[bad] = np.nan
            self._valid_streak[bad] = 0
        if np.any(meas_valid):
            self._valid_streak[meas_valid] += 1
            recovered = meas_valid & self._faulted & (self._valid_streak >= int(self.cfg.reengage_valid_steps))
            if np.any(recovered):
                self._faulted[recovered] = False

        vx = cmd_batch[:, 0].astype(np.float64)
        vy = cmd_batch[:, 1].astype(np.float64)
        user_wz = cmd_batch[:, 2].astype(np.float64)
        lin_speed = np.hypot(vx, vy)
        is_turning = np.abs(user_wz) > float(self.cfg.yaw_command_threshold)
        is_straight = (lin_speed >= float(self.cfg.min_linear_speed)) & (~is_turning)
        is_standing = (~is_straight) & (~is_turning)

        # Steering takeover immediately releases heading hold without fighting user yaw.
        if np.any(is_turning):
            self._locked[is_turning] = False
            self._target_yaw[is_turning] = np.nan

        # Standing releases interactive heading lock unless lock_on_reset preserves a route reference.
        if (not self.cfg.lock_on_reset) and np.any(is_standing):
            self._locked[is_standing] = False
            self._target_yaw[is_standing] = np.nan

        eligible = is_straight & meas_valid & (~self._faulted)
        newly_locking = eligible & (~self._locked)
        if np.any(newly_locking):
            self._locked[newly_locking] = True
            self._target_yaw[newly_locking] = measured_yaw[newly_locking]

        heading_error = np.zeros(self.num_envs, dtype=np.float64)
        wz_corr = np.zeros(self.num_envs, dtype=np.float64)
        active = eligible & self._locked & np.isfinite(self._target_yaw)

        if np.any(active):
            err = wrap_angle_rad(measured_yaw[active] - self._target_yaw[active])
            heading_error[active] = err
            deadband = float(self.cfg.deadband_rad)
            abs_err = np.abs(err)
            eff_err = np.where(abs_err <= deadband, 0.0, np.sign(err) * (abs_err - deadband))
            corr = np.clip(
                -float(self.cfg.kp) * eff_err,
                -float(self.cfg.max_yaw_rate),
                float(self.cfg.max_yaw_rate),
            )
            wz_corr[active] = corr
            cmd_batch[active, 2] = corr.astype(np.float32)

        info = HeadingHoldStepInfo(
            active=active,
            locked=self._locked.copy(),
            faulted=self._faulted.copy(),
            takeover=is_turning,
            heading_error_rad=heading_error,
            wz_correction=wz_corr,
            target_yaw_rad=self._target_yaw.copy(),
            measured_yaw_rad=measured_yaw,
        )
        out_cmd = cmd_batch[0] if (scalar_input and self.num_envs == 1) else cmd_batch
        return out_cmd, info


@dataclass(frozen=True)
class HeadingPerturbationCfg:
    """Simulation-only yaw-sensor perturbation model for heading-hold stress tests."""

    yaw_bias_rad: float = 0.0
    post_lock_bias_rad: float = 0.0
    post_lock_bias_time_s: float = 0.0
    yaw_drift_rad_s: float = 0.0
    yaw_noise_std_rad: float = 0.0
    latency_steps: int = 0
    dropout_windows_s: tuple[tuple[float, float], ...] = ()
    dropout_mode: Literal["invalid", "nan", "frozen_stale"] = "invalid"
    seed: int = 0

    def __post_init__(self) -> None:
        for name in ("yaw_bias_rad", "post_lock_bias_rad", "yaw_drift_rad_s"):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise ValueError(f"{name} must be finite, got {val!r}")
        _check_finite_number("post_lock_bias_time_s", self.post_lock_bias_time_s)
        _check_finite_number("yaw_noise_std_rad", self.yaw_noise_std_rad)
        _check_int_ge("latency_steps", self.latency_steps, 0)
        if self.dropout_mode not in {"invalid", "nan", "frozen_stale"}:
            raise ValueError(f"unsupported dropout_mode {self.dropout_mode!r}")
        for window in self.dropout_windows_s:
            if len(window) != 2 or window[1] < window[0]:
                raise ValueError(f"invalid dropout window {window!r}")


class HeadingSensorPerturber:
    """Applies configurable bias, drift, noise, latency, and dropouts to true yaw readings."""

    def __init__(self, cfg: HeadingPerturbationCfg, *, num_envs: int = 1) -> None:
        _check_int_ge("num_envs", num_envs, 1)
        self.cfg = cfg
        self.num_envs = int(num_envs)
        self._rng = np.random.default_rng(int(cfg.seed))
        self._history: list[np.ndarray] = []
        self._seq = np.zeros(self.num_envs, dtype=np.int64)
        self._last_output_yaw = np.zeros(self.num_envs, dtype=np.float64)
        self._has_output = False

    @property
    def initial_measured_yaw(self) -> np.ndarray:
        return self._last_output_yaw.copy()

    def reset(self, *, initial_yaw: np.ndarray | None = None, seed: int | None = None) -> None:
        if seed is not None:
            self._rng = np.random.default_rng(int(seed))
        else:
            self._rng = np.random.default_rng(int(self.cfg.seed))
        self._history.clear()
        self._seq[:] = 0
        self._has_output = False
        if initial_yaw is not None:
            init = np.asarray(initial_yaw, dtype=np.float64).reshape(-1)
            if init.shape[0] != self.num_envs:
                raise ValueError(f"initial_yaw length ({init.shape[0]}) != num_envs ({self.num_envs})")
            biased = wrap_angle_rad(init + float(self.cfg.yaw_bias_rad))
            for _ in range(int(self.cfg.latency_steps) + 1):
                self._history.append(biased.copy())
            self._last_output_yaw = biased.copy()
            self._has_output = True

    def observe(
        self,
        true_yaw: np.ndarray,
        *,
        time_s: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(measured_yaw, valid_mask, sample_seq)`` at simulation time ``time_s``."""
        raw = np.asarray(true_yaw, dtype=np.float64).reshape(-1)
        if raw.shape[0] != self.num_envs:
            raise ValueError(f"true_yaw length ({raw.shape[0]}) != num_envs ({self.num_envs})")

        perturbed = raw + float(self.cfg.yaw_bias_rad) + float(self.cfg.yaw_drift_rad_s) * float(time_s)
        if float(self.cfg.post_lock_bias_rad) != 0.0 and float(time_s) >= float(self.cfg.post_lock_bias_time_s):
            perturbed = perturbed + float(self.cfg.post_lock_bias_rad)
        if float(self.cfg.yaw_noise_std_rad) > 0.0:
            perturbed = perturbed + self._rng.normal(0.0, float(self.cfg.yaw_noise_std_rad), size=self.num_envs)
        perturbed = wrap_angle_rad(perturbed)

        self._history.append(perturbed)
        max_len = int(self.cfg.latency_steps) + 1
        if len(self._history) > max_len:
            self._history.pop(0)
        delayed = self._history[0].copy()

        in_dropout = any(start <= float(time_s) < end for start, end in self.cfg.dropout_windows_s)
        if in_dropout:
            if self.cfg.dropout_mode == "invalid":
                return delayed, np.zeros(self.num_envs, dtype=bool), self._seq.copy()
            if self.cfg.dropout_mode == "nan":
                return np.full(self.num_envs, np.nan, dtype=np.float64), np.ones(self.num_envs, dtype=bool), self._seq.copy()
            # frozen_stale: sensor keeps repeating old angle with unchanging sample_seq.
            frozen = self._last_output_yaw.copy() if self._has_output else delayed
            return frozen, np.ones(self.num_envs, dtype=bool), self._seq.copy()

        self._seq += 1
        self._last_output_yaw = delayed.copy()
        self._has_output = True
        return delayed, np.ones(self.num_envs, dtype=bool), self._seq.copy()


__all__ = [
    "HeadingHoldCfg",
    "HeadingHoldController",
    "HeadingHoldStepInfo",
    "HeadingPerturbationCfg",
    "HeadingSensorPerturber",
    "wrap_angle_rad",
    "yaw_from_quaternion",
]
