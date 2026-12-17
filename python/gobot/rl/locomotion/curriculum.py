"""Command-displacement and velocity/terrain curriculum rules shared by NumPy and Torch.

Adapted from mjlab dcdf6ce5 (Apache-2.0). Inputs retain their array backend.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence


def command_displacement_step(command, quaternion, dt, xp):
    """Integrate the held planar command using the robot's current heading."""
    w, x, y, z = (quaternion[..., i] for i in range(4))
    heading = xp.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    cosine, sine = xp.cos(heading), xp.sin(heading)
    vx, vy = command[..., 0], command[..., 1]
    velocity = xp.stack((cosine * vx - sine * vy, sine * vx + cosine * vy), axis=-1)
    return velocity * dt[..., None]


def displacement_masks(distance, commanded_displacement, command, remaining_time, patch_length):
    """mjlab terrain promotion: traveled distance versus the full episode's command."""
    required = (commanded_displacement ** 2).sum(-1) ** .5
    required += (command[..., :2] ** 2).sum(-1) ** .5 * remaining_time.clip(min=0.)
    up = (distance > (.8 * required).clip(max=patch_length / 2)) & (required >= 1.)
    down = (distance < .5 * required) & ~up
    return up, down


def apply_command_curriculum(
    command_cfg: Any,
    command_curriculum: Sequence[Any],
    run_command_curriculum: Sequence[Any],
    *,
    common_step_counter: int,
    profile_step_counter: int,
) -> tuple[int, int]:
    """Advance velocity and run-command curriculum ranges in place, returning active stage indices."""
    ranges = command_cfg.ranges
    progress = int(common_step_counter)
    current_stage = 0
    for index, stage in enumerate(command_curriculum):
        if progress < int(stage.step):
            continue
        current_stage = index
        if stage.lin_vel_x is not None:
            ranges.lin_vel_x = stage.lin_vel_x
        if stage.lin_vel_y is not None:
            ranges.lin_vel_y = stage.lin_vel_y
        if stage.ang_vel_z is not None:
            ranges.ang_vel_z = stage.ang_vel_z
    run_stage = 0
    profile_progress = int(profile_step_counter)
    for index, stage in enumerate(run_command_curriculum):
        if profile_progress < int(stage.step):
            continue
        run_stage = index
        if stage.run_velocity_x is not None:
            command_cfg.run_velocity_x = stage.run_velocity_x
    return (current_stage, run_stage)


def running_terrain_allowed_mask(
    types: Any,
    levels: Any,
    *,
    allowed_types: Sequence[int],
    max_running_level: int,
):
    """Return a backend-native boolean mask of cells permitted to run above walking speed."""
    allowed = types != types
    for kind in allowed_types:
        allowed = allowed | (types == kind)
    return allowed & ((types == 0) | (levels <= max_running_level))


def next_terrain_level_scalar(
    current_level: int,
    move_up: bool,
    move_down: bool,
    *,
    rows: int,
    max_terrain_level: int | None,
    common_step_counter: int,
    sample_random_level: Callable[[], int],
) -> int:
    """Compute one environment's next terrain row, invoking ``sample_random_level`` only on overflow."""
    if common_step_counter == 0:
        move_up = move_down = False
    level = int(current_level) + (1 if move_up else 0) - (1 if move_down else 0)
    if level >= rows:
        level = int(sample_random_level())
    if max_terrain_level is not None:
        level = min(level, int(max_terrain_level))
    return max(0, min(level, max(int(rows) - 1, 0)))


def next_terrain_levels_batch(
    current_levels: Any,
    move_up: Any,
    move_down: Any,
    random_levels: Any,
    *,
    rows: int,
    max_terrain_level: int | None,
    common_step_counter: int,
):
    """Compute batched next terrain rows on the input tensor's backend/device without RNG side effects."""
    if common_step_counter == 0:
        move_up = move_up & False
        move_down = move_down & False
    levels = current_levels + move_up.to(current_levels.dtype) - move_down.to(current_levels.dtype)
    levels = random_levels.where(levels >= rows, levels.clamp(min=0))
    if max_terrain_level is not None:
        levels = levels.clamp(max=max_terrain_level)
    return levels


__all__ = [
    "apply_command_curriculum",
    "command_displacement_step",
    "displacement_masks",
    "next_terrain_level_scalar",
    "next_terrain_levels_batch",
    "running_terrain_allowed_mask",
]
