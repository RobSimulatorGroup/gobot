"""Training statistics and console output, independent of PPO and physics state."""
from datetime import timedelta
import math

import torch


def step_statistics(xp, *, momentum, foot_velocity, contact, first_contact, peak_height,
                    foot_force, linear_velocity, angular_velocity, command):
    """Per-world sums and counts, sampled before reset with the reward state.

    Columns: angular momentum, landing peak height, contact slip speed, landing
    force, landing count, contact count, velocity error, yaw error, sample count.
    Supports NumPy and Torch; no device-to-host transfers.
    """
    norm = lambda x: (x * x).sum(-1) ** .5
    contacts = contact > 0
    landings = first_contact > 0
    angular = norm(momentum)
    return xp.stack((angular, (peak_height * landings).sum(-1),
                     (norm(foot_velocity[..., :2]) * contacts).sum(-1),
                     (norm(foot_force) * landings).sum(-1),
                     landings.sum(-1), contacts.sum(-1),
                     norm(linear_velocity[:, :2] - command[:, :2]),
                     abs(angular_velocity[:, 2] - command[:, 2]),
                     xp.ones_like(angular)), 1)


def command_step_statistics(xp, *, command, high_yaw_threshold: float = 0.45):
    """Per-world command exposure indicators sampled before reset.

    Columns: standing, pure-turn left low (0 < wz < thr), pure-turn left high
    (wz >= thr), pure-turn right low (-thr < wz < 0), pure-turn right high
    (wz <= -thr), moving with non-trivial yaw (||v_xy|| > 1e-6 and |wz| >= 0.1).
    Supports NumPy and Torch; no device-to-host transfers.
    """
    xy_zero = (abs(command[:, 0]) <= 1.0e-6) & (abs(command[:, 1]) <= 1.0e-6)
    wz = command[:, 2]
    yaw_zero = abs(wz) <= 1.0e-6
    standing = xy_zero & yaw_zero
    pure_turn = xy_zero & (~yaw_zero)
    left_low = pure_turn & (wz > 0.0) & (wz < high_yaw_threshold)
    left_high = pure_turn & (wz >= high_yaw_threshold)
    right_low = pure_turn & (wz < 0.0) & (wz > -high_yaw_threshold)
    right_high = pure_turn & (wz <= -high_yaw_threshold)
    moving_turn = (~xy_zero) & (abs(wz) >= 0.1)
    if xp is torch:
        return torch.stack((standing, left_low, left_high, right_low, right_high, moving_turn), dim=1).to(torch.float32)
    return xp.stack((standing, left_low, left_high, right_low, right_high, moving_turn), axis=1).astype(xp.float32)


def command_band_statistics(xp, *, command):
    """Per-step command speed-band frame counts sampled before reset.

    Returns a 5-element float32 vector:
    ``(total_frames, low08_frames, spd_gt_1_2_frames, vx_gt_1_2_frames, vx_gt_2_0_frames)``
    where ``spd = ||cmd_xy|| + |cmd_wz|``, ``low08`` is ``0.04 < spd <= 0.80``,
    ``spd_gt_1_2`` is ``spd > 1.2``, ``vx_gt_1_2`` is ``cmd_vx > 1.2``, and
    ``vx_gt_2_0`` is ``cmd_vx > 2.0``.
    Supports NumPy and Torch with no device-to-host transfers.
    """
    xy_norm = (command[:, :2] * command[:, :2]).sum(1) ** 0.5
    spd = xy_norm + abs(command[:, 2])
    vx = command[:, 0]
    low08 = (spd > 0.04) & (spd <= 0.80)
    spd_gt_1_2 = spd > 1.2
    vx_gt_1_2 = vx > 1.2
    vx_gt_2_0 = vx > 2.0
    if xp is torch:
        total = torch.ones_like(vx, dtype=torch.float32).sum()
        return torch.stack((
            total,
            low08.to(torch.float32).sum(),
            spd_gt_1_2.to(torch.float32).sum(),
            vx_gt_1_2.to(torch.float32).sum(),
            vx_gt_2_0.to(torch.float32).sum(),
        ))
    total = xp.float32(command.shape[0])
    return xp.asarray((
        total,
        low08.astype(xp.float32).sum(),
        spd_gt_1_2.astype(xp.float32).sum(),
        vx_gt_1_2.astype(xp.float32).sum(),
        vx_gt_2_0.astype(xp.float32).sum(),
    ), dtype=xp.float32)


def low_speed_straight_statistics(
    xp,
    *,
    command,
    min_vx: float = 0.05,
    max_vx: float = 0.25,
    max_vy: float = 0.05,
    max_wz: float = 0.05,
):
    """Per-step count of envs executing low-speed straight commands (0.05 <= |vx| <= 0.25)."""
    abs_vx = abs(command[:, 0])
    mask = (
        (abs_vx >= float(min_vx))
        & (abs_vx <= float(max_vx))
        & (abs(command[:, 1]) <= float(max_vy))
        & (abs(command[:, 2]) <= float(max_wz))
    )
    if xp is torch:
        return mask.to(torch.float32).sum()
    return xp.asarray(mask.astype(xp.float32).sum(), dtype=xp.float32)


def low_speed_straight_signed_statistics(
    xp,
    *,
    command,
    min_vx: float = 0.05,
    max_vx: float = 0.25,
    max_vy: float = 0.05,
    max_wz: float = 0.05,
):
    """Per-step signed counts ``(pos_count, neg_count)`` of low-speed straight commands."""
    vx = command[:, 0]
    abs_vx = abs(vx)
    base = (
        (abs_vx >= float(min_vx))
        & (abs_vx <= float(max_vx))
        & (abs(command[:, 1]) <= float(max_vy))
        & (abs(command[:, 2]) <= float(max_wz))
    )
    pos = base & (vx > 0.0)
    neg = base & (vx < 0.0)
    if xp is torch:
        return torch.stack((pos.to(torch.float32).sum(), neg.to(torch.float32).sum()))
    return xp.asarray(
        (pos.astype(xp.float32).sum(), neg.astype(xp.float32).sum()),
        dtype=xp.float32,
    )


def exact_low_speed_mode_statistics(
    xp,
    *,
    command,
    min_speed: float = 0.05,
    max_speed: float = 0.30,
):
    """Per-step counts of exact zero-cross-axis slow commands: ``(slow_fwd, slow_bwd, slow_lat)``."""
    vx = command[:, 0]
    vy = command[:, 1]
    wz = command[:, 2]
    vx_zero = abs(vx) <= 1.0e-6
    vy_zero = abs(vy) <= 1.0e-6
    wz_zero = abs(wz) <= 1.0e-6
    slow_fwd = (vx >= float(min_speed)) & (vx <= float(max_speed)) & vy_zero & wz_zero
    slow_bwd = (vx <= -float(min_speed)) & (vx >= -float(max_speed)) & vy_zero & wz_zero
    slow_lat = vx_zero & (abs(vy) >= float(min_speed)) & (abs(vy) <= float(max_speed)) & wz_zero
    if xp is torch:
        return torch.stack((
            slow_fwd.to(torch.float32).sum(),
            slow_bwd.to(torch.float32).sum(),
            slow_lat.to(torch.float32).sum(),
        ))
    return xp.asarray(
        (
            slow_fwd.astype(xp.float32).sum(),
            slow_bwd.astype(xp.float32).sum(),
            slow_lat.astype(xp.float32).sum(),
        ),
        dtype=xp.float32,
    )


LOW_SPEED_KERNEL_TIERS: tuple[str, ...] = (
    "turn_left_low",
    "turn_left_high",
    "turn_right_low",
    "turn_right_high",
    "low_speed_linear",
)


def low_speed_kernel_statistics(
    xp,
    *,
    command,
    kernel,
    min_command: float = 0.04,
    max_command: float = 0.8,
    high_yaw_threshold: float = 0.45,
):
    """Per-tier sufficient statistics for the unweighted low-speed narrow kernel.

    Returns ``(sums, maxima)`` with shapes ``(20,)`` and ``(5,)`` over the 5
    disjoint active tiers inside ``(min_command, max_command]``:
    ``turn_left_low``, ``turn_left_high``, ``turn_right_low``,
    ``turn_right_high``, and ``low_speed_linear``. Each tier stores 4 sums:
    ``(count, kernel_sum, count_gt_005, count_gt_025)``.
    Supports NumPy and Torch with no device-to-host transfers.
    """
    xy_norm = (command[:, :2] * command[:, :2]).sum(1) ** 0.5
    wz = command[:, 2]
    command_speed = xy_norm + abs(wz)
    active = (command_speed > float(min_command)) & (command_speed <= float(max_command))
    xy_zero = (abs(command[:, 0]) <= 1.0e-6) & (abs(command[:, 1]) <= 1.0e-6)
    pure_turn = active & xy_zero & (abs(wz) > 1.0e-6)
    masks = (
        pure_turn & (wz > 0.0) & (wz < high_yaw_threshold),
        pure_turn & (wz >= high_yaw_threshold),
        pure_turn & (wz < 0.0) & (wz > -high_yaw_threshold),
        pure_turn & (wz <= -high_yaw_threshold),
        active & (~xy_zero),
    )
    gt_005 = kernel > 0.05
    gt_025 = kernel > 0.25
    sum_parts = []
    max_parts = []
    if xp is torch:
        zero = kernel.new_zeros(())
        for mask in masks:
            m = mask.to(torch.float32)
            masked_kernel = kernel * m
            sum_parts.extend((
                m.sum(),
                masked_kernel.sum(),
                (gt_005 & mask).to(torch.float32).sum(),
                (gt_025 & mask).to(torch.float32).sum(),
            ))
            max_parts.append(masked_kernel.max() if masked_kernel.numel() > 0 else zero)
        return torch.stack(sum_parts), torch.stack(max_parts)
    for mask in masks:
        m = mask.astype(xp.float32)
        masked_kernel = kernel * m
        sum_parts.extend((
            m.sum(),
            masked_kernel.sum(),
            (gt_005 & mask).astype(xp.float32).sum(),
            (gt_025 & mask).astype(xp.float32).sum(),
        ))
        max_parts.append(masked_kernel.max() if masked_kernel.size > 0 else xp.float32(0.0))
    return xp.asarray(sum_parts, dtype=xp.float32), xp.asarray(max_parts, dtype=xp.float32)


def stepping_gate_statistics(
    xp,
    *,
    command,
    foot_contact_time,
    gate_time: float,
    min_command: float = 0.05,
    max_command: float = 0.8,
    stepping_gate=None,
):
    """Per-step counts of slow commands and stepping-gate activations.

    Returns a 6-element float32 vector ``(slow_count, slow_gated,
    pure_turn_count, pure_turn_gated, low_speed_linear_count,
    low_speed_linear_gated)``. When ``stepping_gate`` is supplied, reuses that
    exact reward gate mask directly so telemetry cannot diverge from reward
    gating. Supports NumPy and Torch with no device-to-host transfers.
    """
    xy_norm = (command[:, :2] * command[:, :2]).sum(1) ** 0.5
    wz = command[:, 2]
    command_speed = xy_norm + abs(wz)
    slow = (command_speed > float(min_command)) & (command_speed <= float(max_command))
    xy_zero = (abs(command[:, 0]) <= 1.0e-6) & (abs(command[:, 1]) <= 1.0e-6)
    pure_turn = slow & xy_zero & (abs(wz) > 1.0e-6)
    linear = slow & (~xy_zero)
    if xp is torch:
        if stepping_gate is not None:
            gated = slow & (stepping_gate < 0.5)
        elif foot_contact_time.shape[1] == 0:
            gated = torch.zeros_like(slow)
        else:
            gated = slow & (foot_contact_time.amin(dim=1) > float(gate_time))
        return torch.stack((
            slow.to(torch.float32).sum(),
            gated.to(torch.float32).sum(),
            pure_turn.to(torch.float32).sum(),
            (pure_turn & gated).to(torch.float32).sum(),
            linear.to(torch.float32).sum(),
            (linear & gated).to(torch.float32).sum(),
        ))
    if stepping_gate is not None:
        gated = slow & (stepping_gate < 0.5)
    elif foot_contact_time.shape[1] == 0:
        gated = xp.zeros_like(slow)
    else:
        gated = slow & (xp.min(foot_contact_time, axis=1) > float(gate_time))
    return xp.asarray((
        slow.astype(xp.float32).sum(),
        gated.astype(xp.float32).sum(),
        pure_turn.astype(xp.float32).sum(),
        (pure_turn & gated).astype(xp.float32).sum(),
        linear.astype(xp.float32).sum(),
        (linear & gated).astype(xp.float32).sum(),
    ), dtype=xp.float32)


def pure_turn_tracking_statistics(
    xp,
    *,
    command,
    angular_velocity_body,
    track_angular_reward,
):
    """Per-direction pure-turn telemetry: ``wz``, ``wx^2+wy^2``, and gated angular reward.

    Returns an 8-element float32 vector
    ``(pos_count, pos_wz_sum, pos_rp_sq_sum, pos_rew_sum,
       neg_count, neg_wz_sum, neg_rp_sq_sum, neg_rew_sum)``
    for pure in-place turn commands (``|vx|<=1e-6``, ``|vy|<=1e-6``, ``|wz|>1e-6``).
    Supports NumPy and Torch with no device-to-host transfers.
    """
    xy_zero = (abs(command[:, 0]) <= 1.0e-6) & (abs(command[:, 1]) <= 1.0e-6)
    cmd_wz = command[:, 2]
    pos = xy_zero & (cmd_wz > 1.0e-6)
    neg = xy_zero & (cmd_wz < -1.0e-6)
    wz = angular_velocity_body[:, 2]
    rp_sq = angular_velocity_body[:, 0] * angular_velocity_body[:, 0] + (
        angular_velocity_body[:, 1] * angular_velocity_body[:, 1]
    )
    if xp is torch:
        mp = pos.to(torch.float32)
        mn = neg.to(torch.float32)
        return torch.stack((
            mp.sum(),
            (wz * mp).sum(),
            (rp_sq * mp).sum(),
            (track_angular_reward * mp).sum(),
            mn.sum(),
            (wz * mn).sum(),
            (rp_sq * mn).sum(),
            (track_angular_reward * mn).sum(),
        ))
    mp = pos.astype(xp.float32)
    mn = neg.astype(xp.float32)
    return xp.asarray((
        mp.sum(),
        (wz * mp).sum(),
        (rp_sq * mp).sum(),
        (track_angular_reward * mp).sum(),
        mn.sum(),
        (wz * mn).sum(),
        (rp_sq * mn).sum(),
        (track_angular_reward * mn).sum(),
    ), dtype=xp.float32)


def turn_in_place_kernel_statistics(
    xp,
    *,
    command,
    linear_velocity_body,
    kernel,
    min_command: float = 0.04,
    max_command: float | None = None,
):
    """Per-direction pure-turn kernel and planar-speed-squared telemetry.

    Returns a 6-element float32 vector
    ``(pos_count, pos_kernel_sum, pos_lin_sq_sum,
       neg_count, neg_kernel_sum, neg_lin_sq_sum)``
    over active pure-turn frames. Supports NumPy and Torch with no device-to-host transfers.
    """
    xy_zero = (abs(command[:, 0]) <= 1.0e-6) & (abs(command[:, 1]) <= 1.0e-6)
    cmd_wz = command[:, 2]
    abs_wz = abs(cmd_wz)
    active = xy_zero & (abs_wz > float(min_command))
    if max_command is not None:
        active = active & (abs_wz <= float(max_command))
    pos = active & (cmd_wz > 0.0)
    neg = active & (cmd_wz < 0.0)
    lin_sq = (
        linear_velocity_body[:, 0] * linear_velocity_body[:, 0]
        + linear_velocity_body[:, 1] * linear_velocity_body[:, 1]
    )
    if xp is torch:
        mp = pos.to(torch.float32)
        mn = neg.to(torch.float32)
        return torch.stack((
            mp.sum(),
            (kernel * mp).sum(),
            (lin_sq * mp).sum(),
            mn.sum(),
            (kernel * mn).sum(),
            (lin_sq * mn).sum(),
        ))
    mp = pos.astype(xp.float32)
    mn = neg.astype(xp.float32)
    return xp.asarray((
        mp.sum(),
        (kernel * mp).sum(),
        (lin_sq * mp).sum(),
        mn.sum(),
        (kernel * mn).sum(),
        (lin_sq * mn).sum(),
    ), dtype=xp.float32)


class TrainingStatistics:
    """Accumulate episode statistics across rollouts, then reduce sums across ranks."""

    def __init__(self, count, actions, reward_names, cfg, device):
        self.reward_names = tuple(reward_names)
        self.reward_enabled = [float(getattr(cfg.rewards, name)) != 0 for name in reward_names]
        self.dt = cfg.physics_dt * cfg.decimation
        self.episode_seconds = cfg.episode_length_s
        self.action_clip = cfg.action_clip
        # Return, step count, weighted reward integrals, action acceleration, velocity/yaw error.
        self.episodes = torch.zeros(count, 2 + len(reward_names) + 3, device=device)
        self.previous_action = torch.zeros(count, actions, device=device)
        self.previous_previous_action = torch.zeros_like(self.previous_action)
        self.completed = torch.zeros(self.episodes.shape[1], device=device)
        self.step_sums = torch.zeros(9, device=device)
        self.terminations = torch.zeros(4, device=device)
        self.command_step_sums = torch.zeros(6, device=device)
        self.command_event_sums = torch.zeros(3, device=device)
        self.command_band_sums = torch.zeros(5, device=device)
        self.low_speed_straight_sum = torch.zeros(1, device=device)
        self.low_speed_straight_signed_sums = torch.zeros(2, device=device)
        self.exact_low_speed_sums = torch.zeros(3, device=device)
        self.stand_exit_detail_sums = torch.zeros(7, device=device)
        self._has_command_stats = False
        self._has_command_band_stats = False
        self._has_low_speed_straight_stats = False
        self._has_low_speed_straight_signed_stats = False
        self._has_exact_low_speed_stats = False
        self._has_stand_exit_detail_stats = False
        self.low_speed_sums = torch.zeros(len(LOW_SPEED_KERNEL_TIERS) * 4, device=device)
        self.low_speed_max = torch.zeros(len(LOW_SPEED_KERNEL_TIERS), device=device)
        self._has_low_speed_stats = False
        self.stepping_gate_sums = torch.zeros(6, device=device)
        self._has_stepping_gate_stats = False
        self.pure_turn_tracking_sums = torch.zeros(8, device=device)
        self._has_pure_turn_tracking_stats = False
        self.turn_anchor_sums = torch.zeros(6, device=device)
        self._has_turn_anchor_stats = False
        self.heading_anchor_sums = torch.zeros(10, device=device)
        self._has_heading_anchor_stats = False
        self.turn_in_place_kernel_sums = torch.zeros(6, device=device)
        self._has_turn_in_place_kernel_stats = False
        self.cycle_mean_kernel_sums = torch.zeros(12, device=device)
        self._has_cycle_mean_kernel_stats = False
        self.run_launch_clock_sums = torch.zeros(6, device=device)
        self._has_run_launch_clock_stats = False
        self.begin_update()

    def begin_update(self):
        self.completed.zero_()
        self.step_sums.zero_()
        self.terminations.zero_()
        self.command_step_sums.zero_()
        self.command_event_sums.zero_()
        self.command_band_sums.zero_()
        self.low_speed_straight_sum.zero_()
        self.low_speed_straight_signed_sums.zero_()
        self.exact_low_speed_sums.zero_()
        self.stand_exit_detail_sums.zero_()
        self._has_command_stats = False
        self._has_command_band_stats = False
        self._has_low_speed_straight_stats = False
        self._has_low_speed_straight_signed_stats = False
        self._has_exact_low_speed_stats = False
        self._has_stand_exit_detail_stats = False
        self.low_speed_sums.zero_()
        self.low_speed_max.zero_()
        self._has_low_speed_stats = False
        self.stepping_gate_sums.zero_()
        self._has_stepping_gate_stats = False
        self.pure_turn_tracking_sums.zero_()
        self._has_pure_turn_tracking_stats = False
        self.turn_anchor_sums.zero_()
        self._has_turn_anchor_stats = False
        self.heading_anchor_sums.zero_()
        self._has_heading_anchor_stats = False
        self.turn_in_place_kernel_sums.zero_()
        self._has_turn_in_place_kernel_stats = False
        self.cycle_mean_kernel_sums.zero_()
        self._has_cycle_mean_kernel_stats = False
        self.run_launch_clock_sums.zero_()
        self._has_run_launch_clock_stats = False

    def record(self, action, reward, done, stats):
        action = action.detach()
        if self.action_clip is not None:
            action = action.clamp(-self.action_clip, self.action_clip)
        acceleration = (action - 2 * self.previous_action + self.previous_previous_action).abs().mean(-1)
        self.previous_previous_action.copy_(self.previous_action)
        self.previous_action.copy_(action)
        self.episodes[:, 0].add_(reward)
        self.episodes[:, 1].add_(1)
        self.episodes[:, 2:-3].add_(stats['reward_terms'] * self.dt)
        self.episodes[:, -3].add_(acceleration)
        self.episodes[:, -2:].add_(stats['metrics'][:, 6:8])
        self.step_sums.add_(stats['metrics'].sum(0))
        if 'command_metrics' in stats and stats['command_metrics'] is not None:
            self._has_command_stats = True
            self.command_step_sums.add_(torch.as_tensor(stats['command_metrics'], device=self.command_step_sums.device, dtype=torch.float32).sum(0))
        if 'command_events' in stats and stats['command_events'] is not None:
            self._has_command_stats = True
            self.command_event_sums.add_(torch.as_tensor(stats['command_events'], device=self.command_event_sums.device, dtype=torch.float32))
        if 'command_band_sums' in stats and stats['command_band_sums'] is not None:
            self._has_command_band_stats = True
            self.command_band_sums.add_(torch.as_tensor(stats['command_band_sums'], device=self.command_band_sums.device, dtype=torch.float32))
        if 'command_low_speed_straight' in stats and stats['command_low_speed_straight'] is not None:
            self._has_low_speed_straight_stats = True
            self.low_speed_straight_sum.add_(
                torch.as_tensor(stats['command_low_speed_straight'], device=self.low_speed_straight_sum.device, dtype=torch.float32).reshape(1)
            )
        if 'command_low_speed_straight_signed' in stats and stats['command_low_speed_straight_signed'] is not None:
            self._has_low_speed_straight_signed_stats = True
            self.low_speed_straight_signed_sums.add_(
                torch.as_tensor(
                    stats['command_low_speed_straight_signed'],
                    device=self.low_speed_straight_signed_sums.device,
                    dtype=torch.float32,
                ).reshape(2)
            )
        if 'exact_low_speed_frames' in stats and stats['exact_low_speed_frames'] is not None:
            self._has_exact_low_speed_stats = True
            self.exact_low_speed_sums.add_(
                torch.as_tensor(
                    stats['exact_low_speed_frames'],
                    device=self.exact_low_speed_sums.device,
                    dtype=torch.float32,
                ).reshape(3)
            )
        if 'stand_exit_detail_events' in stats and stats['stand_exit_detail_events'] is not None:
            self._has_stand_exit_detail_stats = True
            raw_sed = torch.as_tensor(
                stats['stand_exit_detail_events'],
                device=self.stand_exit_detail_sums.device,
                dtype=torch.float32,
            ).reshape(-1)
            if raw_sed.numel() == 6:
                self.stand_exit_detail_sums[:6].add_(raw_sed)
            else:
                self.stand_exit_detail_sums.add_(raw_sed.reshape(7))
        if 'low_speed_kernel_sums' in stats and stats['low_speed_kernel_sums'] is not None:
            self._has_low_speed_stats = True
            self.low_speed_sums.add_(torch.as_tensor(stats['low_speed_kernel_sums'], device=self.low_speed_sums.device, dtype=torch.float32))
        if 'low_speed_kernel_max' in stats and stats['low_speed_kernel_max'] is not None:
            self._has_low_speed_stats = True
            self.low_speed_max.copy_(
                torch.maximum(
                    self.low_speed_max,
                    torch.as_tensor(stats['low_speed_kernel_max'], device=self.low_speed_max.device, dtype=torch.float32),
                )
            )
        if 'stepping_gate_sums' in stats and stats['stepping_gate_sums'] is not None:
            self._has_stepping_gate_stats = True
            self.stepping_gate_sums.add_(
                torch.as_tensor(stats['stepping_gate_sums'], device=self.stepping_gate_sums.device, dtype=torch.float32)
            )
        if 'pure_turn_tracking_sums' in stats and stats['pure_turn_tracking_sums'] is not None:
            self._has_pure_turn_tracking_stats = True
            self.pure_turn_tracking_sums.add_(
                torch.as_tensor(
                    stats['pure_turn_tracking_sums'],
                    device=self.pure_turn_tracking_sums.device,
                    dtype=torch.float32,
                )
            )
        if 'turn_anchor_sums' in stats and stats['turn_anchor_sums'] is not None:
            self._has_turn_anchor_stats = True
            raw_ta = torch.as_tensor(
                stats['turn_anchor_sums'],
                device=self.turn_anchor_sums.device,
                dtype=torch.float32,
            ).reshape(-1)
            if raw_ta.numel() == 4:
                self.turn_anchor_sums[:4].add_(raw_ta)
            else:
                self.turn_anchor_sums.add_(raw_ta.reshape(6))
        if 'heading_anchor_sums' in stats and stats['heading_anchor_sums'] is not None:
            self._has_heading_anchor_stats = True
            self.heading_anchor_sums.add_(
                torch.as_tensor(
                    stats['heading_anchor_sums'],
                    device=self.heading_anchor_sums.device,
                    dtype=torch.float32,
                ).reshape(10)
            )
        if 'turn_in_place_kernel_sums' in stats and stats['turn_in_place_kernel_sums'] is not None:
            self._has_turn_in_place_kernel_stats = True
            self.turn_in_place_kernel_sums.add_(
                torch.as_tensor(
                    stats['turn_in_place_kernel_sums'],
                    device=self.turn_in_place_kernel_sums.device,
                    dtype=torch.float32,
                )
            )
        if 'cycle_mean_kernel_sums' in stats and stats['cycle_mean_kernel_sums'] is not None:
            self._has_cycle_mean_kernel_stats = True
            self.cycle_mean_kernel_sums.add_(
                torch.as_tensor(
                    stats['cycle_mean_kernel_sums'],
                    device=self.cycle_mean_kernel_sums.device,
                    dtype=torch.float32,
                )
            )
        if 'run_launch_clock_sums' in stats and stats['run_launch_clock_sums'] is not None:
            self._has_run_launch_clock_stats = True
            self.run_launch_clock_sums.add_(
                torch.as_tensor(
                    stats['run_launch_clock_sums'],
                    device=self.run_launch_clock_sums.device,
                    dtype=torch.float32,
                )
            )
        finished = self.episodes[done].clone()
        finished[:, -3:] /= finished[:, 1:2].clamp(min=1)
        self.completed.add_(finished.sum(0))
        reasons = stats['reset_reason']
        # First entry is the total; the remaining entries are mutually exclusive reasons.
        self.terminations.add_(torch.stack((done.sum(), *((done & (reasons == code)).sum() for code in range(1, 4)))))
        self.episodes[done] = 0
        self.previous_action[done] = 0
        self.previous_previous_action[done] = 0

    def summarize(self, distributed, env):
        device = self.episodes.device
        levels, types = (torch.as_tensor(a, device=device) for a in env.terrain_assignments)
        names = env.terrain_type_names
        terrain_sums = torch.zeros(len(names), device=device).scatter_add_(0, types.long(), levels.float())
        terrain_counts = torch.bincount(types.long(), minlength=len(names))
        packed = torch.cat((self.completed, self.step_sums, self.terminations, terrain_sums, terrain_counts))
        values = distributed.reduce(packed)
        end = len(self.completed)
        completed, steps, terminations = values[:end], values[end:end+9], values[end+9:end+13]
        sums, counts = values[end+13:end+13+len(names)], values[end+13+len(names):]
        episodes = int(terminations[0])
        mean = lambda value, count: value / count if count else None
        log = {
            'Metrics/angular_momentum_mean': mean(steps[0], steps[8]),
            'Metrics/peak_height_mean': mean(steps[1], steps[4]),
            'Metrics/slip_velocity_mean': mean(steps[2], steps[5]),
            'Metrics/landing_force_mean': mean(steps[3], steps[4]),
        }
        for i, name in enumerate(self.reward_names):
            if self.reward_enabled[i]:
                log[f'Episode_Reward/{name}'] = mean(completed[2+i], episodes * self.episode_seconds)
        log['Episode_Metrics/mean_action_acc'] = mean(completed[-3], episodes)
        log['Curriculum/terrain_levels/mean'] = mean(sum(sums), sum(counts))
        log['Curriculum/terrain_levels/max'] = distributed.reduce([float(levels.max())], maximum=True)[0]
        for name, total, count in zip(names, sums, counts, strict=True):
            log[f'Curriculum/terrain_levels/{name}'] = mean(total, count)
        ranges = env.cfg_obj.command.ranges
        for name in ('lin_vel_x', 'lin_vel_y', 'ang_vel_z'):
            low, high = getattr(ranges, name)
            log[f'Curriculum/command_vel/{name}_min'] = low
            log[f'Curriculum/command_vel/{name}_max'] = high
        log['Metrics/twist/error_vel_xy'] = mean(completed[-2], episodes)
        log['Metrics/twist/error_vel_yaw'] = mean(completed[-1], episodes)
        for code, name in ((2, 'time_out'), (1, 'fell_over'), (3, 'out_of_terrain_bounds')):
            log[f'Episode_Termination/{name}'] = int(terminations[code])
        if self._has_command_stats:
            cmd_values = distributed.reduce(torch.cat((self.command_step_sums, self.command_event_sums)))
            cmd_steps, cmd_events = cmd_values[:6], cmd_values[6:9]
            log['Command/stand_exit_eligible'] = int(round(cmd_events[0]))
            log['Command/stand_exit_turn_left'] = int(round(cmd_events[1]))
            log['Command/stand_exit_turn_right'] = int(round(cmd_events[2]))
            log['Command/standing_s'] = float(cmd_steps[0] * self.dt)
            log['Command/turn_in_place_left_low_s'] = float(cmd_steps[1] * self.dt)
            log['Command/turn_in_place_left_high_s'] = float(cmd_steps[2] * self.dt)
            log['Command/turn_in_place_right_low_s'] = float(cmd_steps[3] * self.dt)
            log['Command/turn_in_place_right_high_s'] = float(cmd_steps[4] * self.dt)
            log['Command/moving_turn_s'] = float(cmd_steps[5] * self.dt)
        if self._has_command_band_stats:
            cb = distributed.reduce(self.command_band_sums)
            cb_total = float(cb[0])
            log['Command/low08_frames'] = int(round(cb[1]))
            log['Command/low08_fraction'] = mean(cb[1], cb_total)
            log['Command/spd_gt_1_2_frames'] = int(round(cb[2]))
            log['Command/spd_gt_1_2_fraction'] = mean(cb[2], cb_total)
            log['Command/vx_gt_1_2_frames'] = int(round(cb[3]))
            log['Command/vx_gt_1_2_fraction'] = mean(cb[3], cb_total)
            log['Command/vx_gt_2_0_frames'] = int(round(cb[4]))
            log['Command/vx_gt_2_0_fraction'] = mean(cb[4], cb_total)
        if self._has_low_speed_straight_stats:
            lss = distributed.reduce(self.low_speed_straight_sum)
            log['Command/low_speed_straight_s'] = float(lss[0] * self.dt)
        if self._has_low_speed_straight_signed_stats:
            lss_signed = distributed.reduce(self.low_speed_straight_signed_sums)
            log['Command/low_speed_straight_pos_s'] = float(lss_signed[0] * self.dt)
            log['Command/low_speed_straight_neg_s'] = float(lss_signed[1] * self.dt)
        if self._has_exact_low_speed_stats:
            els = distributed.reduce(self.exact_low_speed_sums)
            log['Command/exact_slow_fwd_s'] = float(els[0] * self.dt)
            log['Command/exact_slow_bwd_s'] = float(els[1] * self.dt)
            log['Command/exact_slow_lat_s'] = float(els[2] * self.dt)
        if self._has_stand_exit_detail_stats:
            sed = distributed.reduce(self.stand_exit_detail_sums)
            log['Command/stand_exit_turn_low'] = int(round(sed[0]))
            log['Command/stand_exit_turn_high'] = int(round(sed[1]))
            log['Command/stand_exit_slow_fwd'] = int(round(sed[2]))
            log['Command/stand_exit_slow_bwd'] = int(round(sed[3]))
            log['Command/stand_exit_slow_lat'] = int(round(sed[4]))
            log['Command/stand_exit_run'] = int(round(sed[5]))
            log['Command/stand_exit_pure_run'] = int(round(sed[6]))
        if self._has_low_speed_stats:
            ls_sums = distributed.reduce(self.low_speed_sums)
            ls_max = distributed.reduce(self.low_speed_max, maximum=True)
            for idx, tier in enumerate(LOW_SPEED_KERNEL_TIERS):
                base = idx * 4
                count = float(ls_sums[base])
                log[f'LowSpeedKernel/{tier}_mean'] = mean(ls_sums[base + 1], count)
                log[f'LowSpeedKernel/{tier}_gt005'] = mean(ls_sums[base + 2], count)
                log[f'LowSpeedKernel/{tier}_gt025'] = mean(ls_sums[base + 3], count)
                log[f'LowSpeedKernel/{tier}_max'] = float(ls_max[idx]) if count > 0 else None
        if self._has_stepping_gate_stats:
            sg = distributed.reduce(self.stepping_gate_sums)
            log['SteppingGate/low_speed_gated_fraction'] = mean(sg[1], sg[0])
            log['SteppingGate/pure_turn_gated_fraction'] = mean(sg[3], sg[2])
            log['SteppingGate/low_speed_linear_gated_fraction'] = mean(sg[5], sg[4])
        if self._has_pure_turn_tracking_stats:
            pt = distributed.reduce(self.pure_turn_tracking_sums)
            log['PureTurn/pos_wz_mean'] = mean(pt[1], pt[0])
            log['PureTurn/pos_roll_pitch_sq_mean'] = mean(pt[2], pt[0])
            log['PureTurn/pos_track_ang_vel_mean'] = mean(pt[3], pt[0])
            log['PureTurn/neg_wz_mean'] = mean(pt[5], pt[4])
            log['PureTurn/neg_roll_pitch_sq_mean'] = mean(pt[6], pt[4])
            log['PureTurn/neg_track_ang_vel_mean'] = mean(pt[7], pt[4])
        if self._has_turn_anchor_stats:
            ta = distributed.reduce(self.turn_anchor_sums)
            log['TurnAnchor/anchored_fraction'] = mean(ta[1], ta[0])
            log['TurnAnchor/mean_dist_m'] = mean(ta[2], ta[1])
            log['TurnAnchor/mean_excess_m'] = mean(ta[3], ta[1])
            log['TurnAnchor/pure_turn_frames'] = int(round(ta[0]))
            log['TurnAnchor/anchored_frames'] = int(round(ta[1]))
            log['TurnAnchor/nonzero_penalty_frames'] = int(round(ta[5]))
            if ta[4] > 0:
                log['TurnAnchor/pure_turn_frame_fraction'] = mean(ta[0], ta[4])
                log['TurnAnchor/anchored_frame_fraction'] = mean(ta[1], ta[4])
                log['TurnAnchor/nonzero_penalty_frame_fraction'] = mean(ta[5], ta[4])
            log['TurnAnchor/nonzero_penalty_of_anchored'] = mean(ta[5], ta[1])
        if self._has_heading_anchor_stats:
            ha = distributed.reduce(self.heading_anchor_sums)
            log['HeadingAnchor/anchored_fraction'] = mean(ha[1], ha[0])
            mean_abs_rad = mean(ha[2], ha[1])
            log['HeadingAnchor/mean_abs_yaw_deg'] = (
                None if mean_abs_rad is None else mean_abs_rad * (180.0 / math.pi)
            )
            log['HeadingAnchor/mean_excess_rad'] = mean(ha[3], ha[1])
            log['HeadingAnchor/straight_frames'] = int(round(ha[0]))
            log['HeadingAnchor/anchored_frames'] = int(round(ha[1]))
            log['HeadingAnchor/nonzero_penalty_frames'] = int(round(ha[5]))
            if ha[4] > 0:
                log['HeadingAnchor/straight_frame_fraction'] = mean(ha[0], ha[4])
                log['HeadingAnchor/anchored_frame_fraction'] = mean(ha[1], ha[4])
                log['HeadingAnchor/nonzero_penalty_frame_fraction'] = mean(ha[5], ha[4])
                log['HeadingAnchor/fwd_frame_fraction'] = mean(ha[6], ha[4])
                log['HeadingAnchor/bwd_frame_fraction'] = mean(ha[7], ha[4])
                log['HeadingAnchor/lat_frame_fraction'] = mean(ha[8], ha[4])
                log['HeadingAnchor/diag_frame_fraction'] = mean(ha[9], ha[4])
            log['HeadingAnchor/nonzero_penalty_of_anchored'] = mean(ha[5], ha[1])
        if self._has_turn_in_place_kernel_stats:
            tp = distributed.reduce(self.turn_in_place_kernel_sums)
            log['TurnInPlaceKernel/pos_mean'] = mean(tp[1], tp[0])
            log['TurnInPlaceKernel/pos_rms_lin_m_s'] = math.sqrt(max(tp[2] / tp[0], 0.0)) if tp[0] else None
            log['TurnInPlaceKernel/neg_mean'] = mean(tp[4], tp[3])
            log['TurnInPlaceKernel/neg_rms_lin_m_s'] = math.sqrt(max(tp[5] / tp[3], 0.0)) if tp[3] else None
        if self._has_cycle_mean_kernel_stats:
            cm = distributed.reduce(self.cycle_mean_kernel_sums)
            log['CycleMeanKernel/active_ready_fraction'] = mean(cm[1], cm[0])
            log['CycleMeanKernel/pure_turn_ready_fraction'] = mean(cm[4], cm[3])
            log['CycleMeanKernel/straight_ready_fraction'] = mean(cm[6], cm[5])
            log['CycleMeanKernel/heading_ready_fraction'] = mean(cm[8], cm[7])
            log['CycleMeanKernel/mixed_ready_fraction'] = mean(cm[10], cm[9])
            log['CycleMeanKernel/ready_mean'] = mean(cm[2], cm[1])
            log['CycleMeanKernel/active_mean'] = mean(cm[11], cm[0])
        if self._has_run_launch_clock_stats:
            rlc = distributed.reduce(self.run_launch_clock_sums)
            log['RunLaunchClock/active_frames'] = int(round(rlc[2]))
            log['RunLaunchClock/active_frame_fraction'] = mean(rlc[2], rlc[0])
            log['RunLaunchClock/active_of_run_fraction'] = mean(rlc[2], rlc[1])
            log['RunLaunchClock/gait_contact_match_weighted_mean'] = mean(rlc[3], rlc[2])
            log['RunLaunchClock/gait_contact_match_unweighted_mean'] = mean(rlc[5], rlc[2])
            log['RunLaunchClock/gait_contact_match_global_contrib'] = mean(rlc[3], rlc[0])
            log['RunLaunchClock/gait_contact_match_share_of_total'] = mean(rlc[3], rlc[4])
        return {'episode_reward': mean(completed[0], episodes),
                'episode_steps': mean(completed[1], episodes), 'episodes_completed': episodes,
                'terrain_level': log['Curriculum/terrain_levels/mean'], 'log': log}


def format_training_log(metrics, *, target_iteration, remaining_iterations, average_iteration_s):
    """Render one global PPO update. Iteration numbering matches saved checkpoints."""
    rows = []

    def add(label, value, spec='.4f', suffix=''):
        rows.append((label, '—' if value is None else format(value, spec) + suffix))

    add('Total steps', metrics['total_steps'], ',d')
    add('Steps per second', metrics['steps_per_second'], '.0f')
    add('Collection time', metrics['collection_s'], '.3f', 's')
    add('Learning time', metrics['learning_s'], '.3f', 's')
    for key, label in (('value', 'Mean value loss'), ('surrogate', 'Mean surrogate loss'),
                       ('entropy', 'Mean entropy'), ('episode_reward', 'Mean reward'),
                       ('episode_steps', 'Mean episode length (steps)'), ('action_std', 'Mean action std')):
        add(label, metrics.get(key))
    if metrics.get('explained_variance') is not None:
        add('Mean explained variance', metrics.get('explained_variance'))
    add('Learning rate', metrics['learning_rate'], '.6g')
    add('GPUs', metrics['world_size'], 'd')
    add('Environments', metrics['total_num_envs'], ',d')
    add('Completed episodes', metrics['episodes_completed'], 'd')
    for key, value in metrics['log'].items():
        suffix = {'Metrics/twist/error_vel_xy': ' m/s', 'Metrics/twist/error_vel_yaw': ' rad/s'}.get(key, '')
        spec = '.4f'
        if key.startswith('Episode_Termination/'):
            suffix = ' episodes/update'
            spec = 'd'
        elif key.startswith('Command/stand_exit_') or (
            (
                key.startswith('Command/')
                or key.startswith('TurnAnchor/')
                or key.startswith('HeadingAnchor/')
                or key.startswith('RunLaunchClock/')
            )
            and key.endswith('_frames')
        ):
            spec = 'd'
        elif key.startswith('Command/') and key.endswith('_s'):
            suffix = ' s'
            spec = '.2f'
        add(key, value, spec, suffix)
    if 'action_abs_max' in metrics:
        add('Maximum sampled action', metrics['action_abs_max'])
    add('Action clip fraction', metrics['action_clip_fraction'])
    add('Joint effort saturation fraction', metrics['joint_effort_saturation_fraction'])
    width = max(40, *(len(label) for label, _ in rows))
    line_width = max(80, width + 22)
    lines = ['#' * line_width,
             f"Learning iteration {metrics['iteration']}/{target_iteration}".center(line_width), '']
    lines.extend(f'{label:>{width}}: {value}' for label, value in rows)
    lines.append('-' * line_width)
    lines.append(f"{'Iteration time':>{width}}: {metrics['iteration_s']:.2f}s")
    lines.append(f"{'Time elapsed':>{width}}: {timedelta(seconds=int(metrics['elapsed_s']))}")
    eta = int(average_iteration_s * remaining_iterations)
    lines.append(f"{'ETA':>{width}}: {timedelta(seconds=eta)}")
    return '\n'.join(lines)
