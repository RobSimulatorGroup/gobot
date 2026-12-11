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
            stats = torch.stack((
                turning.to(dtype=torch.float32).sum(),
                anch_f.sum(),
                (distance * anch_f).sum(),
                (excess * anch_f).sum(),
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
        stats = np.asarray(
            (
                float(turning.astype(np.float32).sum()),
                float(anch_f.sum()),
                float((distance * anch_f).sum()),
                float((excess * anch_f).sum()),
            ),
            dtype=np.float32,
        )
        return excess, stats
