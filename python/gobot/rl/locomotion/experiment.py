"""Robot-independent settings for bounded locomotion training runs."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

@dataclass
class RunConfig:
    recipe: str = "baseline"
    stage: str = "rough"
    seed: int = 42
    num_envs: int = 1024
    iterations: int = 10000
    hours: float = .75
    budget_hours: float = 24.
    learning_rate: float = 1.e-3
    entropy_coef: float = .01
    save_interval: int = 50
    eval_interval: int = 500
    eval_envs: int = 64
    eval_steps: int = 600
    reference_reset_probability: float = 0.
    initial_action_std: float = 1.
    minimum_action_std: float | None = None
    maximum_action_std_schedule: tuple[tuple[int, float], ...] | None = None
    action_std_bounds_start_iteration: int = 0
    use_symmetry_augmentation: bool = False
    symmetry_mirror_loss_coeff: float = 0.0
    motion_dataset: str | None = None
    style_weight: float = 2.
    eval_seed: int = 71

    def __post_init__(self):
        if self.recipe not in {"baseline", "amp", "gait"} or self.stage not in {"flat", "rough", "mixed"}:
            raise ValueError("unknown training recipe or terrain")
        if self.recipe == "baseline" and self.stage == "mixed":
            raise ValueError("standard velocity PPO uses flat or rough terrain; mixed is an explicit gait/AMP extension")
        for name in ("num_envs", "iterations", "save_interval", "eval_interval", "eval_envs", "eval_steps"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("hours", "budget_hours", "learning_rate", "initial_action_std"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not math.isfinite(self.entropy_coef) or self.entropy_coef < 0:
            raise ValueError("entropy_coef must be finite and nonnegative")
        if not 0 <= self.reference_reset_probability <= 1:
            raise ValueError("invalid reference reset probability")
        if self.recipe == "amp" and not self.motion_dataset:
            raise ValueError("AMP requires an explicit motion_dataset")
        if self.reference_reset_probability and self.recipe != "amp":
            raise ValueError("reference-state reset belongs to the AMP recipe")
        if (
            isinstance(self.action_std_bounds_start_iteration, bool)
            or not isinstance(self.action_std_bounds_start_iteration, int)
            or self.action_std_bounds_start_iteration < 0
        ):
            raise ValueError("action_std_bounds_start_iteration must be a non-negative integer")
        if self.minimum_action_std is not None:
            if (
                isinstance(self.minimum_action_std, bool)
                or not isinstance(self.minimum_action_std, (int, float))
                or not math.isfinite(self.minimum_action_std)
                or float(self.minimum_action_std) < 1.0e-6
            ):
                raise ValueError("minimum_action_std must be None or a finite number >= 1e-6")
            self.minimum_action_std = float(self.minimum_action_std)
        if not isinstance(self.use_symmetry_augmentation, bool):
            raise ValueError("use_symmetry_augmentation must be a boolean")
        if (
            isinstance(self.symmetry_mirror_loss_coeff, bool)
            or not isinstance(self.symmetry_mirror_loss_coeff, (int, float))
            or not math.isfinite(self.symmetry_mirror_loss_coeff)
            or float(self.symmetry_mirror_loss_coeff) < 0.0
        ):
            raise ValueError("symmetry_mirror_loss_coeff must be a finite non-negative number")
        self.symmetry_mirror_loss_coeff = float(self.symmetry_mirror_loss_coeff)
        if self.maximum_action_std_schedule is not None:
            if not isinstance(self.maximum_action_std_schedule, (tuple, list)) or not self.maximum_action_std_schedule:
                raise ValueError("maximum_action_std_schedule must be None or a non-empty sequence of (iteration, max_std) pairs")
            normalized: list[tuple[int, float]] = []
            prev_iter = -1
            for item in self.maximum_action_std_schedule:
                if not isinstance(item, (tuple, list)) or len(item) != 2:
                    raise ValueError("each maximum_action_std_schedule entry must be an (iteration, max_std) pair")
                knot_iter, knot_std = item
                if isinstance(knot_iter, bool) or not isinstance(knot_iter, int) or knot_iter < 0:
                    raise ValueError("maximum_action_std_schedule iterations must be non-negative integers")
                if knot_iter <= prev_iter:
                    raise ValueError("maximum_action_std_schedule iterations must be strictly increasing")
                if (
                    isinstance(knot_std, bool)
                    or not isinstance(knot_std, (int, float))
                    or not math.isfinite(knot_std)
                    or float(knot_std) < 1.0e-6
                ):
                    raise ValueError("maximum_action_std_schedule values must be finite numbers >= 1e-6")
                knot_std_f = float(knot_std)
                if self.minimum_action_std is not None and knot_std_f < self.minimum_action_std:
                    raise ValueError("maximum_action_std_schedule values must be >= minimum_action_std")
                normalized.append((int(knot_iter), knot_std_f))
                prev_iter = int(knot_iter)
            self.maximum_action_std_schedule = tuple(normalized)

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text()))

    def metadata(self):
        return asdict(self)
