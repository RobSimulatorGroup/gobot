"""Array-independent parameter resolution for velocity task terms."""
import math
import re
import numpy as np

def posture_std(names, mapping):
    """Resolve one explicit standard deviation per joint, without name conventions."""
    result = []
    for name in names:
        values = [value for pattern, value in mapping.items() if re.fullmatch(pattern, name)]
        if len(values) != 1 or not math.isfinite(values[0]) or values[0] <= 0:
            raise ValueError(f"posture std must match {name!r} exactly once with a finite positive value")
        result.append(values[0])
    return np.asarray(result, dtype=np.float32)


def locomotion_failure_mask(gravity_z, clearance, illegal_contacts, trunk_contacts, *,
                            fall_angle=None, min_clearance=None, terminate_on_trunk=False):
    """Physical failure predicate shared by NumPy and device tensors.

    Height is measured above the terrain under the pelvis. A low, upright
    seated body is a failure even when the orientation test alone passes.
    """
    import math
    failed = illegal_contacts > 0
    if fall_angle is not None:
        failed = failed | (gravity_z > -math.cos(fall_angle))
    if min_clearance is not None:
        failed = failed | (clearance < min_clearance)
    if terminate_on_trunk:
        failed = failed | (trunk_contacts > 0)
    return failed


def low_speed_velocity_tracking_kernel(
    xp,
    *,
    command,
    linear_velocity_body,
    angular_velocity_body,
    lin_std: float,
    yaw_std: float,
    min_command: float = 0.04,
    max_command: float = 0.8,
    combine: str = "product",
):
    """Sharp planar XY + yaw tracking kernel for slow moving commands (unweighted, in [0, 1]).

    Uses body-frame planar velocity (vx, vy) and yaw rate (wz) errors only,
    excluding vz, wx, and wy so normal stepping body bob/roll/pitch does not
    collapse the narrow kernel. Gated on executed command magnitude
    ``||cmd_xy|| + |cmd_wz|`` in ``(min_command, max_command]``. Supports
    NumPy and Torch with no device-to-host transfers.
    """
    lin_std2 = max(float(lin_std) ** 2, 1.0e-6)
    yaw_std2 = max(float(yaw_std) ** 2, 1.0e-6)
    diff_xy = command[:, :2] - linear_velocity_body[:, :2]
    lin_err = (diff_xy * diff_xy).sum(1)
    diff_yaw = command[:, 2] - angular_velocity_body[:, 2]
    yaw_err = diff_yaw * diff_yaw
    if combine == "product":
        kernel = xp.exp(-lin_err / lin_std2 - yaw_err / yaw_std2)
    elif combine == "mean":
        kernel = 0.5 * (xp.exp(-lin_err / lin_std2) + xp.exp(-yaw_err / yaw_std2))
    else:
        raise ValueError(
            f"Unknown low_speed_combine mode {combine!r}; expected 'product' or 'mean'"
        )
    cmd_xy_norm = (command[:, :2] * command[:, :2]).sum(1) ** 0.5
    command_speed = cmd_xy_norm + abs(command[:, 2])
    active = (command_speed > float(min_command)) & (command_speed <= float(max_command))
    if xp is np:
        return (kernel * active.astype(np.float32)).astype(np.float32)
    return kernel * active.to(dtype=kernel.dtype)


def turn_in_place_velocity_tracking_kernel(
    xp,
    *,
    command,
    linear_velocity_body,
    angular_velocity_body,
    lin_std: float,
    yaw_std: float,
    min_command: float = 0.04,
    max_command: float | None = None,
    combine: str = "product",
):
    """Sharp planar XY + yaw tracking kernel gated strictly to pure in-place turns.

    Active only when ``|cmd_vx| <= 1e-6``, ``|cmd_vy| <= 1e-6``, and
    ``|cmd_wz| > min_command`` (plus ``|cmd_wz| <= max_command`` when
    ``max_command`` is set). Scores body-frame planar velocity ``(vx, vy)``
    against zero and yaw rate ``wz`` against ``cmd_wz``, excluding ``vz``,
    ``wx``, and ``wy``. Mirror-invariant under ``(vy, wz) -> (-vy, -wz)``.
    Supports NumPy and Torch with no device-to-host transfers.
    """
    lin_std2 = max(float(lin_std) ** 2, 1.0e-6)
    yaw_std2 = max(float(yaw_std) ** 2, 1.0e-6)
    diff_xy = command[:, :2] - linear_velocity_body[:, :2]
    lin_err = (diff_xy * diff_xy).sum(1)
    diff_yaw = command[:, 2] - angular_velocity_body[:, 2]
    yaw_err = diff_yaw * diff_yaw
    if combine == "product":
        kernel = xp.exp(-lin_err / lin_std2 - yaw_err / yaw_std2)
    elif combine == "mean":
        kernel = 0.5 * (xp.exp(-lin_err / lin_std2) + xp.exp(-yaw_err / yaw_std2))
    else:
        raise ValueError(
            f"Unknown turn_in_place_combine mode {combine!r}; expected 'product' or 'mean'"
        )
    xy_zero = (abs(command[:, 0]) <= 1.0e-6) & (abs(command[:, 1]) <= 1.0e-6)
    abs_wz = abs(command[:, 2])
    active = xy_zero & (abs_wz > float(min_command))
    if max_command is not None:
        active = active & (abs_wz <= float(max_command))
    if xp is np:
        return (kernel * active.astype(np.float32)).astype(np.float32)
    return kernel * active.to(dtype=kernel.dtype)


def stepping_gate_factor(
    xp,
    *,
    command,
    foot_contact_time,
    gate_time: float | None,
    min_command: float = 0.05,
    max_command: float = 0.8,
):
    """Return 1.0 except 0.0 under a slow command when all feet stay planted past ``gate_time``.

    Matches ``mirax_mjlab`` ``_stepping_gate``: double-support duration is the
    minimum continuous contact time across feet, so lifting any foot resets it
    to 0 and immediately restores tracking rewards. Only commands with
    ``||cmd_xy|| + |cmd_wz|`` in ``(min_command, max_command]`` are gated;
    standing (``<= min_command``) and fast walking/curve-turn (``> max_command``)
    remain ungated. Supports NumPy and Torch with no device-to-host transfers.
    """
    if gate_time is None or foot_contact_time.shape[1] == 0:
        if xp is np:
            return np.ones((command.shape[0],), dtype=np.float32)
        return xp.ones((command.shape[0],), dtype=command.dtype, device=command.device)
    cmd_xy_norm = (command[:, :2] * command[:, :2]).sum(1) ** 0.5
    command_speed = cmd_xy_norm + abs(command[:, 2])
    slow = (command_speed > float(min_command)) & (command_speed <= float(max_command))
    if xp is np:
        double_support = np.min(foot_contact_time, axis=1)
        gated = slow & (double_support > float(gate_time))
        return (~gated).astype(np.float32)
    double_support = foot_contact_time.amin(dim=1)
    gated = slow & (double_support > float(gate_time))
    return (~gated).to(dtype=command.dtype)


def gait_contact_match_reward(
    xp,
    *,
    foot_contact_time,
    weight,
    swing,
    progress,
    stance_lift_penalty: float = 1.0,
    swing_contact_penalty: float = 0.5,
    swing_contact_grace: float = 0.20,
):
    """Phase-matched foot contact reward with wrong-lift and late-stance penalties.

    Matches ``mirax_mjlab`` ``gait_contact_match``:
    - ``contact != swing`` averages 1.0 when both feet follow the schedule;
    - ``~swing & ~contact`` penalizes lifting a stance foot (wrong-foot hop);
    - ``swing & contact & (progress > grace)`` penalizes staying planted past
      the swing grace window (double-support lockup or one-foot pivoting).
    """
    contact = foot_contact_time > 0.0
    if xp is np:
        reward = (contact != swing).astype(np.float32).mean(axis=1)
        if stance_lift_penalty > 0.0:
            wrong_lift = (~swing) & (~contact)
            reward = reward - np.float32(stance_lift_penalty) * wrong_lift.astype(np.float32).mean(axis=1)
        if swing_contact_penalty > 0.0:
            late = swing & contact & (progress > np.float32(swing_contact_grace))
            reward = reward - np.float32(swing_contact_penalty) * late.astype(np.float32).mean(axis=1)
        return (reward * weight).astype(np.float32)
    reward = (contact != swing).to(dtype=weight.dtype).mean(dim=1)
    if stance_lift_penalty > 0.0:
        wrong_lift = (~swing) & (~contact)
        reward = reward - float(stance_lift_penalty) * wrong_lift.to(dtype=weight.dtype).mean(dim=1)
    if swing_contact_penalty > 0.0:
        late = swing & contact & (progress > float(swing_contact_grace))
        reward = reward - float(swing_contact_penalty) * late.to(dtype=weight.dtype).mean(dim=1)
    return reward * weight


class TurnInPlaceAnchorTracker:
    """Stateful pelvis XY position anchor for pure in-place turns (NumPy or Torch).

    Matches ``mirax_mjlab`` ``turn_in_place_anchor`` semantics:
    - Outside pure turns (``|vx|<=1e-6 & |vy|<=1e-6 & |wz|>min_command``), on
      the first step after reset (``fresh``), or during the ``braking_time``
      window following a moving command, the anchor follows the pelvis XY and
      returns 0.
    - When entering a pure turn from a stand (previous step was standing and
      not fresh), the anchor locks immediately at the pre-turn pelvis XY so
      even the first steps are scored.
    - Returns ``clamp(||pos_xy - anchor_xy|| - deadband, 0, saturation)`` in
      metres on active pure-turn steps (and 0 otherwise).
    """

    def __init__(self, num_envs: int, *, backend: str = "numpy", device=None) -> None:
        self.num_envs = int(num_envs)
        self.backend = str(backend)
        if self.backend == "torch":
            import torch

            self._torch = torch
            self._device = device
            self.anchor_xy = torch.zeros((self.num_envs, 2), dtype=torch.float32, device=device)
            self.turn_time = torch.zeros((self.num_envs,), dtype=torch.float32, device=device)
            self.from_stand = torch.zeros((self.num_envs,), dtype=torch.bool, device=device)
            self.was_turning = torch.zeros((self.num_envs,), dtype=torch.bool, device=device)
            self.was_standing = torch.zeros((self.num_envs,), dtype=torch.bool, device=device)
            self.fresh = torch.ones((self.num_envs,), dtype=torch.bool, device=device)
        elif self.backend == "numpy":
            self._torch = None
            self._device = None
            self.anchor_xy = np.zeros((self.num_envs, 2), dtype=np.float32)
            self.turn_time = np.zeros((self.num_envs,), dtype=np.float32)
            self.from_stand = np.zeros((self.num_envs,), dtype=bool)
            self.was_turning = np.zeros((self.num_envs,), dtype=bool)
            self.was_standing = np.zeros((self.num_envs,), dtype=bool)
            self.fresh = np.ones((self.num_envs,), dtype=bool)
        else:
            raise ValueError(f"Unknown backend {backend!r}; expected 'numpy' or 'torch'")

    def reset(self, env_ids=None) -> None:
        if env_ids is None:
            idx = slice(None)
        elif self.backend == "torch":
            if env_ids.numel() == 0:
                return
            idx = env_ids
        else:
            idx = np.asarray(env_ids, dtype=np.int64).reshape(-1)
            if idx.size == 0:
                return
        self.anchor_xy[idx] = 0.0
        self.turn_time[idx] = 0.0
        self.from_stand[idx] = False
        self.was_turning[idx] = False
        self.was_standing[idx] = False
        self.fresh[idx] = True

    def step(
        self,
        command,
        base_pos_xy,
        *,
        step_dt: float,
        deadband: float = 0.02,
        saturation: float = 0.3,
        braking_time: float = 0.8,
        min_command: float = 0.04,
        collect_stats: bool = False,
    ):
        dt = float(step_dt)
        db = float(deadband)
        sat = float(saturation)
        brake_limit = float(braking_time) - 1.0e-6
        min_cmd = float(min_command)
        if self.backend == "torch":
            torch = self._torch
            pos = base_pos_xy.to(dtype=torch.float32)
            xy_zero = (command[:, 0].abs() <= 1.0e-6) & (command[:, 1].abs() <= 1.0e-6)
            cmd_xy_norm = (command[:, :2] * command[:, :2]).sum(dim=1).sqrt()
            cmd_mag = cmd_xy_norm + command[:, 2].abs()
            is_standing = cmd_mag <= min_cmd
            turning = xy_zero & (command[:, 2].abs() > min_cmd)
            entered = turning & (~self.was_turning)
            self.from_stand.copy_(
                torch.where(entered, self.was_standing & (~self.fresh), self.from_stand)
            )
            self.turn_time.copy_(
                torch.where(
                    turning & (~entered),
                    self.turn_time + dt,
                    torch.zeros_like(self.turn_time),
                )
            )
            braking = (~self.from_stand) & (self.turn_time < brake_limit)
            follow = (~turning) | self.fresh | braking
            self.anchor_xy.copy_(torch.where(follow.unsqueeze(1), pos, self.anchor_xy))
            self.was_turning.copy_(turning)
            self.was_standing.copy_(is_standing)
            self.fresh.fill_(False)
            distance = torch.linalg.vector_norm(pos - self.anchor_xy, dim=1)
            excess = torch.clamp(distance - db, min=0.0, max=sat) * turning.to(dtype=torch.float32)
            if not collect_stats:
                return excess, None
            anchored = turning & (~follow)
            anch_f = anchored.to(dtype=torch.float32)
            nonzero_penalty = anchored & (excess > 0.0)
            total_frames = torch.as_tensor(
                float(command.shape[0]), dtype=torch.float32, device=pos.device
            )
            stats = torch.stack((
                turning.to(dtype=torch.float32).sum(),
                anch_f.sum(),
                (distance * anch_f).sum(),
                (excess * anch_f).sum(),
                total_frames,
                nonzero_penalty.to(dtype=torch.float32).sum(),
            ))
            return excess, stats

        pos = np.asarray(base_pos_xy, dtype=np.float32)
        cmd = np.asarray(command, dtype=np.float32)
        xy_zero = (np.abs(cmd[:, 0]) <= 1.0e-6) & (np.abs(cmd[:, 1]) <= 1.0e-6)
        cmd_xy_norm = np.sqrt(np.sum(cmd[:, :2] * cmd[:, :2], axis=1))
        cmd_mag = cmd_xy_norm + np.abs(cmd[:, 2])
        is_standing = cmd_mag <= min_cmd
        turning = xy_zero & (np.abs(cmd[:, 2]) > min_cmd)
        entered = turning & (~self.was_turning)
        self.from_stand = np.where(entered, self.was_standing & (~self.fresh), self.from_stand)
        self.turn_time = np.where(
            turning & (~entered),
            self.turn_time + np.float32(dt),
            np.float32(0.0),
        ).astype(np.float32, copy=False)
        braking = (~self.from_stand) & (self.turn_time < brake_limit)
        follow = (~turning) | self.fresh | braking
        self.anchor_xy = np.where(follow[:, None], pos, self.anchor_xy).astype(np.float32, copy=False)
        self.was_turning = turning.copy()
        self.was_standing = is_standing.copy()
        self.fresh[:] = False
        distance = np.linalg.norm(pos - self.anchor_xy, axis=1).astype(np.float32)
        excess = (np.clip(distance - db, 0.0, sat) * turning.astype(np.float32)).astype(np.float32)
        if not collect_stats:
            return excess, None
        anchored = turning & (~follow)
        anch_f = anchored.astype(np.float32)
        nonzero_penalty = anchored & (excess > 0.0)
        stats = np.asarray(
            (
                float(turning.astype(np.float32).sum()),
                float(anch_f.sum()),
                float((distance * anch_f).sum()),
                float((excess * anch_f).sum()),
                float(cmd.shape[0]),
                float(nonzero_penalty.astype(np.float32).sum()),
            ),
            dtype=np.float32,
        )
        return excess, stats


def cycle_mean_window_steps(
    xp,
    *,
    frequency,
    step_dt: float,
    min_steps: int = 20,
    max_steps: int = 60,
):
    """Deterministic causal cycle window length in control steps (NumPy & Torch parity).

    Evaluates ``floor(1.0 / max(float64(frequency) * float64(step_dt), 1e-6) + 0.5 - 1e-6)``
    in float64 before clamping to ``[min_steps, max_steps]``. Subtracting ``1e-6``
    before ``floor`` deterministically breaks exact half-integer boundaries downward
    (e.g. ``0.65 s / 0.02 s = 32.5 -> 32`` and ``0.58 s / 0.02 s = 29.0 -> 29``)
    identically across NumPy float64, Torch CPU float32, and Torch CUDA float32.
    """
    dt = float(step_dt)
    lo = int(min_steps)
    hi = int(max_steps)
    if xp is np:
        freq64 = np.asarray(frequency, dtype=np.float64)
        denom = np.maximum(freq64 * dt, 1.0e-6)
        raw = np.floor(1.0 / denom + 0.5 - 1.0e-6).astype(np.int64)
        return np.clip(raw, lo, hi)
    freq64 = frequency.to(dtype=xp.float64)
    denom = xp.clamp(freq64 * dt, min=1.0e-6)
    raw = xp.floor(1.0 / denom + 0.5 - 1.0e-6).to(dtype=xp.long)
    return xp.clamp(raw, min=lo, max=hi)


class CausalCycleVelocityTracker:
    """Strictly causal past-only 1-gait-cycle velocity-tracking kernel (NumPy or Torch).

    Maintains a per-environment ring buffer of body-frame velocity tracking errors
    ``(vx - cmd_vx, vy - cmd_vy, wz - cmd_wz)``. Under a constant command over the
    past ``W`` steps this is algebraically identical to ``mean(v) - cmd``, while
    under continuously modulated commands (e.g. ``heading_command`` updating
    ``cmd_wz`` every step) it tracks the mean cycle error cleanly without lag or
    spurious history resets.

    History clears on ``reset(env_ids)`` (episode reset, internal command
    resampling, or external ``set_command`` changes) and optionally on step-to-step
    command changes when ``reset_on_command_change=True`` (external command mode).
    Outputs 0 during the first cycle while ``age < W`` (``warmup_zero``), then
    scores the full past-``W``-step mean error with a mirror-invariant Gaussian
    kernel gated by the command speed band and optional ``stepping_gate``.
    """

    def __init__(
        self,
        num_envs: int,
        *,
        capacity: int = 60,
        backend: str = "numpy",
        device=None,
    ) -> None:
        self.num_envs = int(num_envs)
        self.capacity = int(capacity)
        if self.capacity < 1:
            raise ValueError("capacity must be a positive integer")
        self.backend = str(backend)
        if self.backend == "torch":
            import torch

            self._torch = torch
            self._device = device
            self.error_buffer = torch.zeros(
                (self.num_envs, self.capacity, 3), dtype=torch.float32, device=device
            )
            self.write_idx = torch.zeros((self.num_envs,), dtype=torch.long, device=device)
            self.age = torch.zeros((self.num_envs,), dtype=torch.long, device=device)
            self.prev_command = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=device)
            self.has_prev_command = torch.zeros((self.num_envs,), dtype=torch.bool, device=device)
            self._env_arange = torch.arange(self.num_envs, dtype=torch.long, device=device)
            self._offsets = torch.arange(self.capacity, dtype=torch.long, device=device)
        elif self.backend == "numpy":
            self._torch = None
            self._device = None
            self.error_buffer = np.zeros((self.num_envs, self.capacity, 3), dtype=np.float32)
            self.write_idx = np.zeros((self.num_envs,), dtype=np.int64)
            self.age = np.zeros((self.num_envs,), dtype=np.int64)
            self.prev_command = np.zeros((self.num_envs, 3), dtype=np.float32)
            self.has_prev_command = np.zeros((self.num_envs,), dtype=bool)
            self._env_arange = np.arange(self.num_envs, dtype=np.int64)
            self._offsets = np.arange(self.capacity, dtype=np.int64)
        else:
            raise ValueError(f"Unknown backend {backend!r}; expected 'numpy' or 'torch'")

    def reset(self, env_ids=None) -> None:
        if env_ids is None:
            idx = slice(None)
        elif self.backend == "torch":
            if env_ids.numel() == 0:
                return
            idx = env_ids
        else:
            idx = np.asarray(env_ids, dtype=np.int64).reshape(-1)
            if idx.size == 0:
                return
        self.error_buffer[idx] = 0.0
        self.write_idx[idx] = 0
        self.age[idx] = 0
        self.prev_command[idx] = 0.0
        self.has_prev_command[idx] = False

    def step(
        self,
        command,
        linear_velocity_body,
        angular_velocity_body,
        *,
        step_dt: float,
        clock_frequency=None,
        default_period_s: float = 0.65,
        min_steps: int = 20,
        max_steps: int = 60,
        lin_std: float = 0.10,
        yaw_std: float = 0.15,
        min_command: float = 0.04,
        max_command: float = 0.8,
        max_vx: float | None = None,
        combine: str = "product",
        stepping_gate=None,
        reset_on_command_change: bool = False,
        command_change_tol: float = 1.0e-4,
        is_heading_env=None,
        collect_stats: bool = False,
    ):
        if int(max_steps) > self.capacity:
            raise ValueError(
                f"cycle_mean_max_steps ({max_steps}) exceeds tracker capacity ({self.capacity})"
            )
        lin_std2 = max(float(lin_std) ** 2, 1.0e-6)
        yaw_std2 = max(float(yaw_std) ** 2, 1.0e-6)
        min_cmd = float(min_command)
        max_cmd = float(max_command)
        default_freq = 1.0 / max(float(default_period_s), 1.0e-6)

        if self.backend == "torch":
            torch = self._torch
            cmd = command.to(dtype=torch.float32)
            lin = linear_velocity_body.to(dtype=torch.float32)
            ang = angular_velocity_body.to(dtype=torch.float32)
            if reset_on_command_change:
                delta_cmd = torch.linalg.vector_norm(cmd - self.prev_command, dim=1)
                changed = self.has_prev_command & (delta_cmd > float(command_change_tol))
                self.age.copy_(torch.where(changed, torch.zeros_like(self.age), self.age))
                self.write_idx.copy_(
                    torch.where(changed, torch.zeros_like(self.write_idx), self.write_idx)
                )
            self.prev_command.copy_(cmd)
            self.has_prev_command.fill_(True)

            err = torch.stack(
                (lin[:, 0] - cmd[:, 0], lin[:, 1] - cmd[:, 1], ang[:, 2] - cmd[:, 2]), dim=1
            )
            self.error_buffer[self._env_arange, self.write_idx] = err
            self.write_idx.copy_((self.write_idx + 1) % self.capacity)
            self.age.add_(1)

            if clock_frequency is None:
                freq = torch.full(
                    (self.num_envs,), default_freq, dtype=torch.float32, device=self._device
                )
            else:
                freq = clock_frequency.to(dtype=torch.float32)
            win = cycle_mean_window_steps(
                torch,
                frequency=freq,
                step_dt=step_dt,
                min_steps=min_steps,
                max_steps=max_steps,
            )

            idx = (self.write_idx.unsqueeze(1) - 1 - self._offsets.unsqueeze(0)) % self.capacity
            mask = (self._offsets.unsqueeze(0) < win.unsqueeze(1)).to(dtype=torch.float32)
            gathered = self.error_buffer[self._env_arange.unsqueeze(1), idx]
            mean_err = (gathered * mask.unsqueeze(2)).sum(dim=1) / win.to(dtype=torch.float32).unsqueeze(1)

            lin_err2 = mean_err[:, 0] * mean_err[:, 0] + mean_err[:, 1] * mean_err[:, 1]
            yaw_err2 = mean_err[:, 2] * mean_err[:, 2]
            if combine == "product":
                kernel = torch.exp(-lin_err2 / lin_std2 - yaw_err2 / yaw_std2)
            elif combine == "mean":
                kernel = 0.5 * (torch.exp(-lin_err2 / lin_std2) + torch.exp(-yaw_err2 / yaw_std2))
            else:
                raise ValueError(
                    f"Unknown cycle_mean_combine mode {combine!r}; expected 'product' or 'mean'"
                )

            cmd_xy_norm = (cmd[:, :2] * cmd[:, :2]).sum(dim=1).sqrt()
            cmd_speed = cmd_xy_norm + cmd[:, 2].abs()
            band_active = (cmd_speed > min_cmd) & (cmd_speed <= max_cmd)
            if max_vx is not None:
                band_active = band_active & (cmd[:, 0] <= float(max_vx))
            ready = self.age >= win
            active_ready = band_active & ready
            out = kernel * active_ready.to(dtype=torch.float32)
            if stepping_gate is not None:
                out = out * stepping_gate.to(dtype=torch.float32)

            if not collect_stats:
                return out, None

            xy_zero = (cmd[:, 0].abs() <= 1.0e-6) & (cmd[:, 1].abs() <= 1.0e-6)
            pure_turn = band_active & xy_zero & (cmd[:, 2].abs() > 1.0e-6)
            if is_heading_env is None:
                heading_mask = torch.zeros_like(band_active)
            else:
                heading_mask = band_active & (~pure_turn) & is_heading_env.to(dtype=torch.bool)
            straight = (
                band_active
                & (~pure_turn)
                & (~heading_mask)
                & (cmd[:, 0].abs() > 1.0e-6)
                & (cmd[:, 1].abs() <= 1.0e-6)
                & (cmd[:, 2].abs() <= 1.0e-6)
            )
            mixed = band_active & (~pure_turn) & (~heading_mask) & (~straight)
            band_f = band_active.to(dtype=torch.float32)
            ready_f = active_ready.to(dtype=torch.float32)
            stats = torch.stack((
                band_f.sum(),
                ready_f.sum(),
                (out * ready_f).sum(),
                pure_turn.to(dtype=torch.float32).sum(),
                (pure_turn & ready).to(dtype=torch.float32).sum(),
                straight.to(dtype=torch.float32).sum(),
                (straight & ready).to(dtype=torch.float32).sum(),
                heading_mask.to(dtype=torch.float32).sum(),
                (heading_mask & ready).to(dtype=torch.float32).sum(),
                mixed.to(dtype=torch.float32).sum(),
                (mixed & ready).to(dtype=torch.float32).sum(),
                (out * band_f).sum(),
            ))
            return out, stats

        cmd = np.asarray(command, dtype=np.float32)
        lin = np.asarray(linear_velocity_body, dtype=np.float32)
        ang = np.asarray(angular_velocity_body, dtype=np.float32)
        if reset_on_command_change:
            delta_cmd = np.linalg.norm(cmd - self.prev_command, axis=1)
            changed = self.has_prev_command & (delta_cmd > np.float32(command_change_tol))
            if np.any(changed):
                self.age[changed] = 0
                self.write_idx[changed] = 0
        self.prev_command[...] = cmd
        self.has_prev_command[...] = True

        err = np.stack(
            (lin[:, 0] - cmd[:, 0], lin[:, 1] - cmd[:, 1], ang[:, 2] - cmd[:, 2]), axis=1
        ).astype(np.float32, copy=False)
        self.error_buffer[self._env_arange, self.write_idx] = err
        self.write_idx = (self.write_idx + 1) % self.capacity
        self.age += 1

        if clock_frequency is None:
            freq = np.full((self.num_envs,), np.float32(default_freq), dtype=np.float32)
        else:
            freq = np.asarray(clock_frequency, dtype=np.float32)
        win = cycle_mean_window_steps(
            np,
            frequency=freq,
            step_dt=step_dt,
            min_steps=min_steps,
            max_steps=max_steps,
        )

        idx = (self.write_idx[:, None] - 1 - self._offsets[None, :]) % self.capacity
        mask = (self._offsets[None, :] < win[:, None]).astype(np.float32)
        gathered = self.error_buffer[self._env_arange[:, None], idx]
        mean_err = np.sum(gathered * mask[:, :, None], axis=1) / win.astype(np.float32)[:, None]

        lin_err2 = mean_err[:, 0] * mean_err[:, 0] + mean_err[:, 1] * mean_err[:, 1]
        yaw_err2 = mean_err[:, 2] * mean_err[:, 2]
        if combine == "product":
            kernel = np.exp(-lin_err2 / np.float32(lin_std2) - yaw_err2 / np.float32(yaw_std2)).astype(np.float32)
        elif combine == "mean":
            kernel = (
                np.float32(0.5)
                * (
                    np.exp(-lin_err2 / np.float32(lin_std2))
                    + np.exp(-yaw_err2 / np.float32(yaw_std2))
                )
            ).astype(np.float32)
        else:
            raise ValueError(
                f"Unknown cycle_mean_combine mode {combine!r}; expected 'product' or 'mean'"
            )

        cmd_xy_norm = np.sqrt(np.sum(cmd[:, :2] * cmd[:, :2], axis=1))
        cmd_speed = cmd_xy_norm + np.abs(cmd[:, 2])
        band_active = (cmd_speed > min_cmd) & (cmd_speed <= max_cmd)
        if max_vx is not None:
            band_active = band_active & (cmd[:, 0] <= float(max_vx))
        ready = self.age >= win
        active_ready = band_active & ready
        out = (kernel * active_ready.astype(np.float32)).astype(np.float32)
        if stepping_gate is not None:
            out = (out * np.asarray(stepping_gate, dtype=np.float32)).astype(np.float32)

        if not collect_stats:
            return out, None

        xy_zero = (np.abs(cmd[:, 0]) <= 1.0e-6) & (np.abs(cmd[:, 1]) <= 1.0e-6)
        pure_turn = band_active & xy_zero & (np.abs(cmd[:, 2]) > 1.0e-6)
        if is_heading_env is None:
            heading_mask = np.zeros_like(band_active)
        else:
            heading_mask = band_active & (~pure_turn) & np.asarray(is_heading_env, dtype=bool)
        straight = (
            band_active
            & (~pure_turn)
            & (~heading_mask)
            & (np.abs(cmd[:, 0]) > 1.0e-6)
            & (np.abs(cmd[:, 1]) <= 1.0e-6)
            & (np.abs(cmd[:, 2]) <= 1.0e-6)
        )
        mixed = band_active & (~pure_turn) & (~heading_mask) & (~straight)
        band_f = band_active.astype(np.float32)
        ready_f = active_ready.astype(np.float32)
        stats = np.asarray(
            (
                float(band_f.sum()),
                float(ready_f.sum()),
                float((out * ready_f).sum()),
                float(pure_turn.astype(np.float32).sum()),
                float((pure_turn & ready).astype(np.float32).sum()),
                float(straight.astype(np.float32).sum()),
                float((straight & ready).astype(np.float32).sum()),
                float(heading_mask.astype(np.float32).sum()),
                float((heading_mask & ready).astype(np.float32).sum()),
                float(mixed.astype(np.float32).sum()),
                float((mixed & ready).astype(np.float32).sum()),
                float((out * band_f).sum()),
            ),
            dtype=np.float32,
        )
        return out, stats


def heading_from_quat_numpy(quat: np.ndarray) -> np.ndarray:
    """Extract yaw heading (radians, float32) from a batch of WXYZ quaternions ``(N, 4)``."""
    q = np.asarray(quat, dtype=np.float32)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.arctan2(
        np.float32(2.0) * (w * z + x * y),
        np.float32(1.0) - np.float32(2.0) * (y * y + z * z),
    ).astype(np.float32, copy=False)


class StraightHeadingAnchorTracker:
    """Stateful world-yaw heading anchor for open-loop straight moving commands (NumPy or Torch).

    Exact yaw analogue of ``TurnInPlaceAnchorTracker`` for straight locomotion:
    - Active strictly on open-loop straight moving commands:
      ``(|cmd_wz| <= 1e-6) & (||cmd_xy|| > min_command) & (~is_heading_env)``.
      Standing, pure turns, curve turns, and ``is_heading_env=True`` frames
      always return 0.
    - When entering a straight segment from standing (previous step standing),
      fresh reset with seeded pre-step spawn heading, or a settled straight
      segment whose command resampled/changed, the anchor locks immediately at
      the pre-step heading so even step 1 yaw kick is scored.
    - When entering a straight segment from a non-standing, non-settled state
      (e.g. exiting a turn/curve or heading-controlled segment), the anchor
      follows the pelvis heading for ``settling_time`` seconds before locking.
    - Returns ``clamp(|wrap_to_pi(heading - anchor_yaw)| - deadband, 0, saturation)``
      in radians on active straight steps (0 otherwise). Mirror-invariant under
      ``(y, yaw, vy, wz) -> (-y, -yaw, -vy, -wz)``.
    """

    def __init__(self, num_envs: int, *, backend: str = "numpy", device=None) -> None:
        self.num_envs = int(num_envs)
        self.backend = str(backend)
        if self.backend == "torch":
            import torch

            self._torch = torch
            self._device = device
            self.anchor_yaw = torch.zeros((self.num_envs,), dtype=torch.float32, device=device)
            self.straight_time = torch.zeros((self.num_envs,), dtype=torch.float32, device=device)
            self.from_stand = torch.zeros((self.num_envs,), dtype=torch.bool, device=device)
            self.was_straight = torch.zeros((self.num_envs,), dtype=torch.bool, device=device)
            self.was_standing = torch.zeros((self.num_envs,), dtype=torch.bool, device=device)
            self.was_settling = torch.zeros((self.num_envs,), dtype=torch.bool, device=device)
            self.fresh = torch.ones((self.num_envs,), dtype=torch.bool, device=device)
            self.has_anchor_yaw = torch.zeros((self.num_envs,), dtype=torch.bool, device=device)
        elif self.backend == "numpy":
            self._torch = None
            self._device = None
            self.anchor_yaw = np.zeros((self.num_envs,), dtype=np.float32)
            self.straight_time = np.zeros((self.num_envs,), dtype=np.float32)
            self.from_stand = np.zeros((self.num_envs,), dtype=bool)
            self.was_straight = np.zeros((self.num_envs,), dtype=bool)
            self.was_standing = np.zeros((self.num_envs,), dtype=bool)
            self.was_settling = np.zeros((self.num_envs,), dtype=bool)
            self.fresh = np.ones((self.num_envs,), dtype=bool)
            self.has_anchor_yaw = np.zeros((self.num_envs,), dtype=bool)
        else:
            raise ValueError(f"Unknown backend {backend!r}; expected 'numpy' or 'torch'")

    def reset(self, env_ids=None) -> None:
        if env_ids is None:
            idx = slice(None)
        elif self.backend == "torch":
            if env_ids.numel() == 0:
                return
            idx = env_ids
        else:
            idx = np.asarray(env_ids, dtype=np.int64).reshape(-1)
            if idx.size == 0:
                return
        self.anchor_yaw[idx] = 0.0
        self.straight_time[idx] = 0.0
        self.from_stand[idx] = False
        self.was_straight[idx] = False
        self.was_standing[idx] = False
        self.was_settling[idx] = False
        self.fresh[idx] = True
        self.has_anchor_yaw[idx] = False

    def seed_heading(self, heading, env_ids=None) -> None:
        """Record exact pre-step spawn heading for freshly reset envs.

        ``heading`` must have shape ``(num_envs,)`` when ``env_ids is None`` or
        shape ``(len(env_ids),)`` matching ``env_ids``.
        """
        if env_ids is None:
            if self.backend == "torch":
                h = heading.to(device=self._device, dtype=self._torch.float32).reshape(-1)
                if h.numel() != self.num_envs:
                    raise ValueError(f"expected heading of length {self.num_envs}, got {h.numel()}")
                self.anchor_yaw.copy_(h)
                self.has_anchor_yaw.fill_(True)
            else:
                h = np.asarray(heading, dtype=np.float32).reshape(-1)
                if h.size != self.num_envs:
                    raise ValueError(f"expected heading of length {self.num_envs}, got {h.size}")
                self.anchor_yaw[:] = h
                self.has_anchor_yaw[:] = True
            return
        if self.backend == "torch":
            if env_ids.numel() == 0:
                return
            h = heading.to(device=self._device, dtype=self._torch.float32).reshape(-1)
            if h.numel() != env_ids.numel():
                raise ValueError(f"expected heading of length {env_ids.numel()}, got {h.numel()}")
            self.anchor_yaw[env_ids] = h
            self.has_anchor_yaw[env_ids] = True
        else:
            idx = np.asarray(env_ids, dtype=np.int64).reshape(-1)
            if idx.size == 0:
                return
            h = np.asarray(heading, dtype=np.float32).reshape(-1)
            if h.size != idx.size:
                raise ValueError(f"expected heading of length {idx.size}, got {h.size}")
            self.anchor_yaw[idx] = h
            self.has_anchor_yaw[idx] = True

    def on_command_change(self, env_ids, heading) -> None:
        """Start a fresh segment boundary on mid-episode command resample/change.

        ``heading`` must have shape ``(len(env_ids),)`` matching ``env_ids``.
        Envs that were standing, settled-straight, or freshly seeded can lock
        immediately at ``heading`` on the next straight step; envs exiting a
        turn/curve/heading segment or still settling retain the full settling
        grace window.
        """
        if self.backend == "torch":
            if env_ids.numel() == 0:
                return
            h = heading.to(device=self._device, dtype=self._torch.float32).reshape(-1)
            if h.numel() != env_ids.numel():
                raise ValueError(f"expected heading of length {env_ids.numel()}, got {h.numel()}")
            can_lock = (
                self.was_standing[env_ids]
                | (self.was_straight[env_ids] & (~self.was_settling[env_ids]))
                | (self.fresh[env_ids] & self.has_anchor_yaw[env_ids])
            )
            self.anchor_yaw[env_ids] = h
            self.has_anchor_yaw[env_ids] = True
            self.straight_time[env_ids] = 0.0
            self.from_stand[env_ids] = False
            self.was_straight[env_ids] = False
            self.was_settling[env_ids] = False
            self.was_standing[env_ids] = can_lock
            self.fresh[env_ids] = False
            return

        idx = np.asarray(env_ids, dtype=np.int64).reshape(-1)
        if idx.size == 0:
            return
        h = np.asarray(heading, dtype=np.float32).reshape(-1)
        if h.size != idx.size:
            raise ValueError(f"expected heading of length {idx.size}, got {h.size}")
        can_lock = (
            self.was_standing[idx]
            | (self.was_straight[idx] & (~self.was_settling[idx]))
            | (self.fresh[idx] & self.has_anchor_yaw[idx])
        )
        self.anchor_yaw[idx] = h
        self.has_anchor_yaw[idx] = True
        self.straight_time[idx] = 0.0
        self.from_stand[idx] = False
        self.was_straight[idx] = False
        self.was_settling[idx] = False
        self.was_standing[idx] = can_lock
        self.fresh[idx] = False

    def step(
        self,
        command,
        base_heading,
        *,
        is_heading_env=None,
        step_dt: float,
        deadband: float = 0.05,
        saturation: float = 0.80,
        settling_time: float = 0.5,
        min_command: float = 0.05,
        collect_stats: bool = False,
    ):
        dt = float(step_dt)
        db = float(deadband)
        sat = float(saturation)
        settle_limit = float(settling_time) - 1.0e-6
        min_cmd = float(min_command)
        if self.backend == "torch":
            torch = self._torch
            h = base_heading.to(device=self._device, dtype=torch.float32).reshape(-1)
            cmd_vx = command[:, 0]
            cmd_vy = command[:, 1]
            cmd_wz = command[:, 2]
            cmd_xy_norm = (cmd_vx * cmd_vx + cmd_vy * cmd_vy).sqrt()
            cmd_mag = cmd_xy_norm + cmd_wz.abs()
            is_standing = cmd_mag <= min_cmd
            if is_heading_env is None:
                heading_mask = torch.zeros_like(is_standing)
            else:
                heading_mask = is_heading_env.to(device=self._device, dtype=torch.bool).reshape(-1)
            straight = (cmd_wz.abs() <= 1.0e-6) & (cmd_xy_norm > min_cmd) & (~heading_mask)
            entered = straight & (~self.was_straight)
            immediate_entry = (self.was_standing & (~self.fresh)) | (
                self.fresh & self.has_anchor_yaw
            )
            self.from_stand.copy_(torch.where(entered, immediate_entry, self.from_stand))
            self.straight_time.copy_(
                torch.where(
                    straight & (~entered),
                    self.straight_time + dt,
                    torch.zeros_like(self.straight_time),
                )
            )
            settling = (~self.from_stand) & (self.straight_time < settle_limit)
            missing_anchor = self.fresh & (~self.has_anchor_yaw)
            follow = (~straight) | missing_anchor | settling
            self.anchor_yaw.copy_(torch.where(follow, h, self.anchor_yaw))
            self.has_anchor_yaw.fill_(True)
            self.was_straight.copy_(straight)
            self.was_standing.copy_(is_standing)
            self.was_settling.copy_(straight & settling)
            self.fresh.fill_(False)
            diff = h - self.anchor_yaw
            delta = torch.atan2(torch.sin(diff), torch.cos(diff))
            abs_yaw = delta.abs()
            excess = torch.clamp(abs_yaw - db, min=0.0, max=sat) * straight.to(dtype=torch.float32)
            if not collect_stats:
                return excess, None
            anchored = straight & (~follow)
            anch_f = anchored.to(dtype=torch.float32)
            nonzero_penalty = anchored & (excess > 0.0)
            vx_zero = cmd_vx.abs() <= 1.0e-6
            vy_zero = cmd_vy.abs() <= 1.0e-6
            fwd_straight = straight & (cmd_vx > 1.0e-6) & vy_zero
            bwd_straight = straight & (cmd_vx < -1.0e-6) & vy_zero
            lat_straight = straight & vx_zero & (~vy_zero)
            diag_straight = straight & (~vx_zero) & (~vy_zero)
            total_frames = torch.as_tensor(
                float(command.shape[0]), dtype=torch.float32, device=h.device
            )
            stats = torch.stack((
                straight.to(dtype=torch.float32).sum(),
                anch_f.sum(),
                (abs_yaw * anch_f).sum(),
                (excess * anch_f).sum(),
                total_frames,
                nonzero_penalty.to(dtype=torch.float32).sum(),
                fwd_straight.to(dtype=torch.float32).sum(),
                bwd_straight.to(dtype=torch.float32).sum(),
                lat_straight.to(dtype=torch.float32).sum(),
                diag_straight.to(dtype=torch.float32).sum(),
            ))
            return excess, stats

        h = np.asarray(base_heading, dtype=np.float32).reshape(-1)
        cmd = np.asarray(command, dtype=np.float32)
        cmd_vx = cmd[:, 0]
        cmd_vy = cmd[:, 1]
        cmd_wz = cmd[:, 2]
        cmd_xy_norm = np.sqrt(cmd_vx * cmd_vx + cmd_vy * cmd_vy)
        cmd_mag = cmd_xy_norm + np.abs(cmd_wz)
        is_standing = cmd_mag <= min_cmd
        if is_heading_env is None:
            heading_mask = np.zeros_like(is_standing)
        else:
            heading_mask = np.asarray(is_heading_env, dtype=bool).reshape(-1)
        straight = (np.abs(cmd_wz) <= 1.0e-6) & (cmd_xy_norm > min_cmd) & (~heading_mask)
        entered = straight & (~self.was_straight)
        immediate_entry = (self.was_standing & (~self.fresh)) | (
            self.fresh & self.has_anchor_yaw
        )
        self.from_stand = np.where(entered, immediate_entry, self.from_stand)
        self.straight_time = np.where(
            straight & (~entered),
            self.straight_time + np.float32(dt),
            np.float32(0.0),
        ).astype(np.float32, copy=False)
        settling = (~self.from_stand) & (self.straight_time < settle_limit)
        missing_anchor = self.fresh & (~self.has_anchor_yaw)
        follow = (~straight) | missing_anchor | settling
        self.anchor_yaw = np.where(follow, h, self.anchor_yaw).astype(np.float32, copy=False)
        self.has_anchor_yaw[:] = True
        self.was_straight = straight.copy()
        self.was_standing = is_standing.copy()
        self.was_settling = (straight & settling).copy()
        self.fresh[:] = False
        diff = h - self.anchor_yaw
        delta = np.arctan2(np.sin(diff), np.cos(diff)).astype(np.float32, copy=False)
        abs_yaw = np.abs(delta).astype(np.float32, copy=False)
        excess = (np.clip(abs_yaw - db, 0.0, sat) * straight.astype(np.float32)).astype(np.float32)
        if not collect_stats:
            return excess, None
        anchored = straight & (~follow)
        anch_f = anchored.astype(np.float32)
        nonzero_penalty = anchored & (excess > 0.0)
        vx_zero = np.abs(cmd_vx) <= 1.0e-6
        vy_zero = np.abs(cmd_vy) <= 1.0e-6
        fwd_straight = straight & (cmd_vx > 1.0e-6) & vy_zero
        bwd_straight = straight & (cmd_vx < -1.0e-6) & vy_zero
        lat_straight = straight & vx_zero & (~vy_zero)
        diag_straight = straight & (~vx_zero) & (~vy_zero)
        stats = np.asarray(
            (
                float(straight.astype(np.float32).sum()),
                float(anch_f.sum()),
                float((abs_yaw * anch_f).sum()),
                float((excess * anch_f).sum()),
                float(cmd.shape[0]),
                float(nonzero_penalty.astype(np.float32).sum()),
                float(fwd_straight.astype(np.float32).sum()),
                float(bwd_straight.astype(np.float32).sum()),
                float(lat_straight.astype(np.float32).sum()),
                float(diag_straight.astype(np.float32).sum()),
            ),
            dtype=np.float32,
        )
        return excess, stats
