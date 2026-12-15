"""Velocity command configuration shared by locomotion backends."""

from __future__ import annotations

from dataclasses import dataclass, field
import math


@dataclass
class UniformVelocityCommandRanges:
    lin_vel_x: tuple[float, float] = (-1.0, 1.0)
    lin_vel_y: tuple[float, float] = (-1.0, 1.0)
    ang_vel_z: tuple[float, float] = (-0.5, 0.5)
    heading: tuple[float, float] | None = (-math.pi, math.pi)


@dataclass
class UniformVelocityCommandCfg:
    # Forward, turn, stand, reverse, strafe, run. None uses mjlab's uniform sampling.
    mode_probabilities: tuple[float, ...] | None = None
    source: str = "sampled"
    minimum_forward_velocity: float = .3
    minimum_moving_velocity: float = .1
    resampling_time_range: tuple[float, float] = (3.0, 8.0)
    rel_standing_envs: float = 0.1
    rel_heading_envs: float = 0.3
    rel_world_envs: float = 0.0
    rel_forward_envs: float = 0.2
    rel_run_envs: float = 0.0
    rel_turn_in_place_envs: float = 0.0
    stand_exit_turn_in_place_prob: float = 0.0
    stand_exit_run_prob: float = 0.0
    stand_exit_run_velocity_x: tuple[float, float] = (1.2, 2.2)
    stand_exit_run_start_step: int = 0
    turn_in_place_deadband: float = 0.2
    rel_low_speed_straight_envs: float = 0.0
    low_speed_straight_speed_range: tuple[float, float] = (0.08, 0.25)
    low_speed_straight_start_step: int = 0
    rel_low_speed_envs: float = 0.0
    low_speed_start_step: int = 0
    # Mode split over eligible moving commands: (straight, turn, lateral, mixed).
    low_speed_mode_probabilities: tuple[float, float, float, float] = (0.40, 0.40, 0.10, 0.10)
    low_speed_straight_range: tuple[float, float] = (0.08, 0.30)
    low_speed_straight_backward_prob: float = 0.5
    low_speed_turn_range: tuple[float, float] = (0.18, 0.65)
    low_speed_lateral_range: tuple[float, float] = (0.15, 0.28)
    low_speed_mixed_lin_vel_x: tuple[float, float] = (-0.30, 0.40)
    low_speed_mixed_lin_vel_y: tuple[float, float] = (-0.20, 0.20)
    low_speed_mixed_ang_vel_z: tuple[float, float] = (-0.40, 0.40)
    low_speed_min_magnitude: float = 0.10
    run_velocity_x: tuple[float, float] = (1.5, 2.5)
    heading_command: bool = True
    heading_control_stiffness: float = 0.5
    zero_small_xy_threshold: float = 0.0
    ranges: UniformVelocityCommandRanges = field(default_factory=UniformVelocityCommandRanges)

    def __post_init__(self):
        if self.source not in {"sampled", "external"}:
            raise ValueError("command source must be sampled or external")
        if self.mode_probabilities is not None:
            p = self.mode_probabilities
            if len(p) != 6 or any(not math.isfinite(v) or v < 0 for v in p) or not math.isclose(sum(p),1.,abs_tol=1e-6):
                raise ValueError("six command probabilities must sum to one")
        if min(self.minimum_forward_velocity,self.minimum_moving_velocity) <= 0:
            raise ValueError("minimum command speeds must be positive")
        for name in (
            "rel_turn_in_place_envs",
            "stand_exit_turn_in_place_prob",
            "stand_exit_run_prob",
            "rel_low_speed_straight_envs",
            "rel_low_speed_envs",
            "low_speed_straight_backward_prob",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0.0 or value > 1.0:
                raise ValueError(f"{name} must be finite and within [0, 1]")
        if not math.isfinite(self.turn_in_place_deadband) or self.turn_in_place_deadband < 0.0:
            raise ValueError("turn_in_place_deadband must be finite and nonnegative")
        if len(self.low_speed_straight_speed_range) != 2:
            raise ValueError("low_speed_straight_speed_range must contain exactly two speeds")
        low_s, high_s = (
            float(self.low_speed_straight_speed_range[0]),
            float(self.low_speed_straight_speed_range[1]),
        )
        if not (math.isfinite(low_s) and math.isfinite(high_s)) or low_s <= 0.0 or high_s < low_s:
            raise ValueError("low_speed_straight_speed_range must satisfy 0 < min <= max")
        self.low_speed_straight_speed_range = (low_s, high_s)
        if (
            isinstance(self.low_speed_straight_start_step, bool)
            or not isinstance(self.low_speed_straight_start_step, int)
            or self.low_speed_straight_start_step < 0
        ):
            raise ValueError("low_speed_straight_start_step must be a non-negative integer")
        if (
            isinstance(self.low_speed_start_step, bool)
            or not isinstance(self.low_speed_start_step, int)
            or self.low_speed_start_step < 0
        ):
            raise ValueError("low_speed_start_step must be a non-negative integer")
        if (
            isinstance(self.stand_exit_run_start_step, bool)
            or not isinstance(self.stand_exit_run_start_step, int)
            or self.stand_exit_run_start_step < 0
        ):
            raise ValueError("stand_exit_run_start_step must be a non-negative integer")
        if len(self.low_speed_mode_probabilities) != 4:
            raise ValueError("low_speed_mode_probabilities must contain four probabilities")
        mode_probs = tuple(float(v) for v in self.low_speed_mode_probabilities)
        if any(not math.isfinite(v) or v < 0.0 for v in mode_probs) or not math.isclose(
            sum(mode_probs), 1.0, abs_tol=1e-6
        ):
            raise ValueError("low_speed_mode_probabilities must be finite, nonnegative and sum to one")
        self.low_speed_mode_probabilities = mode_probs
        for name in (
            "stand_exit_run_velocity_x",
            "low_speed_straight_range",
            "low_speed_turn_range",
            "low_speed_lateral_range",
        ):
            raw = getattr(self, name)
            if len(raw) != 2:
                raise ValueError(f"{name} must contain exactly two speeds")
            lo_v, hi_v = float(raw[0]), float(raw[1])
            if not (math.isfinite(lo_v) and math.isfinite(hi_v)) or lo_v <= 0.0 or hi_v < lo_v:
                raise ValueError(f"{name} must satisfy 0 < min <= max")
            setattr(self, name, (lo_v, hi_v))
        for name in (
            "low_speed_mixed_lin_vel_x",
            "low_speed_mixed_lin_vel_y",
            "low_speed_mixed_ang_vel_z",
        ):
            raw = getattr(self, name)
            if len(raw) != 2:
                raise ValueError(f"{name} must contain exactly two bounds")
            lo_v, hi_v = float(raw[0]), float(raw[1])
            if not (math.isfinite(lo_v) and math.isfinite(hi_v)) or hi_v < lo_v:
                raise ValueError(f"{name} must satisfy min <= max")
            setattr(self, name, (lo_v, hi_v))
        if not math.isfinite(self.low_speed_min_magnitude) or self.low_speed_min_magnitude < 0.0:
            raise ValueError("low_speed_min_magnitude must be finite and nonnegative")


def sample_categorical_commands(cfg, count, uniform, device):
    """Vectorized named-intent sampling; no overlapping heading/world masks."""
    import torch
    command = torch.zeros(count,3,device=device)
    if cfg.source == "external":
        return command, torch.full((count,),7,dtype=torch.long,device=device)
    probabilities = torch.tensor(cfg.mode_probabilities,device=device)
    modes = torch.searchsorted(probabilities.cumsum(0),uniform((count,),0.,1.)).clamp_max(5)
    r=cfg.ranges;minimum=cfg.minimum_moving_velocity
    forward=uniform((count,),cfg.minimum_forward_velocity,max(cfg.minimum_forward_velocity,r.lin_vel_x[1]))
    reverse=-uniform((count,),minimum,max(minimum,-r.lin_vel_x[0]))
    turn=uniform((count,),minimum,max(minimum,*map(abs,r.ang_vel_z)))
    side=uniform((count,),minimum,max(minimum,*map(abs,r.lin_vel_y)))
    turn *= torch.where(uniform((count,),0.,1.)<.5,-1.,1.)
    side *= torch.where(uniform((count,),0.,1.)<.5,-1.,1.)
    run=uniform((count,),*cfg.run_velocity_x)
    command[:,0]=torch.where(modes==0,forward,torch.where(modes==3,reverse,torch.where(modes==5,run,0.)))
    command[:,1]=torch.where(modes==4,side,0.)
    command[:,2]=torch.where(modes==1,turn,0.)
    return command,modes


@dataclass
class VelocityCommandStage:
    step: int
    lin_vel_x: tuple[float, float] | None = None
    lin_vel_y: tuple[float, float] | None = None
    ang_vel_z: tuple[float, float] | None = None
    run_velocity_x: tuple[float, float] | None = None


__all__ = [
    "UniformVelocityCommandCfg",
    "UniformVelocityCommandRanges",
    "VelocityCommandStage",
]
