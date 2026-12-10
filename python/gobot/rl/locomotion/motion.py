"""Named robot motion features and validated, clip-bounded reference sampling."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import json
import math
import numpy as np
import torch
from gobot.rl.common.motion_io import sha256_file, validate_unique_names
from gobot.rl.common.rotations import quat_rotate_inverse


@dataclass(frozen=True)
class MotionDatasetCfg:
    path: str
    history_dt: float | None = None


CONDITIONAL_AMP_LABEL_NAMES: tuple[str, ...] = ("walk", "run", "turn", "side", "stand")
CONDITIONAL_AMP_NUM_CLASSES: int = len(CONDITIONAL_AMP_LABEL_NAMES)
CONDITIONAL_AMP_MODE_TO_ID: dict[str, int] = {
    name: idx for idx, name in enumerate(CONDITIONAL_AMP_LABEL_NAMES)
}


def classify_conditional_amp_mode(
    commands,
    *,
    stand_threshold: float = 0.05,
    run_speed: float = 1.2,
    turn_max_lin_speed: float = 0.15,
    side_min_vy: float = 0.15,
    side_max_vx: float = 0.25,
):
    """Map velocity commands ``(..., 3)`` ``(vx, vy, wz)`` to 5-class AMP mode IDs.

    Class IDs follow ``CONDITIONAL_AMP_LABEL_NAMES``:
    ``0=walk, 1=run, 2=turn, 3=side, 4=stand``.
    Works identically on both NumPy arrays and Torch tensors.
    """
    is_torch = isinstance(commands, torch.Tensor)
    if is_torch:
        if commands.shape[-1] != 3:
            raise ValueError(f"expected (..., 3) commands, got {tuple(commands.shape)}")
        vx = commands[..., 0]
        vy = commands[..., 1]
        wz = commands[..., 2]
        lin_speed = torch.hypot(vx, vy)
        cmd_speed = lin_speed + wz.abs()
        is_stand = cmd_speed <= float(stand_threshold)
        is_run = (~is_stand) & (vx > float(run_speed))
        is_turn = (~is_stand) & (~is_run) & (lin_speed < float(turn_max_lin_speed)) & (wz.abs() > float(stand_threshold))
        is_side = (
            (~is_stand)
            & (~is_run)
            & (~is_turn)
            & (vy.abs() > vx.abs())
            & (vy.abs() >= float(side_min_vy))
            & (vx.abs() < float(side_max_vx))
        )
        modes = torch.zeros(commands.shape[:-1], dtype=torch.long, device=commands.device)
        modes = torch.where(is_side, torch.full_like(modes, 3), modes)
        modes = torch.where(is_turn, torch.full_like(modes, 2), modes)
        modes = torch.where(is_run, torch.full_like(modes, 1), modes)
        modes = torch.where(is_stand, torch.full_like(modes, 4), modes)
        return modes

    arr = np.asarray(commands, dtype=np.float32)
    if arr.shape[-1] != 3:
        raise ValueError(f"expected (..., 3) commands, got {arr.shape}")
    vx = arr[..., 0]
    vy = arr[..., 1]
    wz = arr[..., 2]
    lin_speed = np.hypot(vx, vy)
    cmd_speed = lin_speed + np.abs(wz)
    is_stand = cmd_speed <= float(stand_threshold)
    is_run = (~is_stand) & (vx > float(run_speed))
    is_turn = (~is_stand) & (~is_run) & (lin_speed < float(turn_max_lin_speed)) & (np.abs(wz) > float(stand_threshold))
    is_side = (
        (~is_stand)
        & (~is_run)
        & (~is_turn)
        & (np.abs(vy) > np.abs(vx))
        & (np.abs(vy) >= float(side_min_vy))
        & (np.abs(vx) < float(side_max_vx))
    )
    modes = np.zeros(arr.shape[:-1], dtype=np.int64)
    modes = np.where(is_side, 3, modes)
    modes = np.where(is_turn, 2, modes)
    modes = np.where(is_run, 1, modes)
    modes = np.where(is_stand, 4, modes)
    return modes


def resolve_conditional_amp_conditioning(
    command: torch.Tensor,
    *,
    actual_velocity: torch.Tensor,
    pre_stop_command: torch.Tensor | None = None,
    stop_time: torch.Tensor | None = None,
    gait_active: torch.Tensor | None = None,
    gait_weight: torch.Tensor | None = None,
    stand_threshold: float = 0.05,
    run_speed: float = 1.2,
    stop_label_hold_time: float = 0.6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute ``(mode_ids, match_commands, braking_mask)`` decoupling braking mode from expert speed lookup.

    During active braking (standing command immediately after a moving command,
    while within ``stop_label_hold_time`` or while an active gait clock is
    finishing its closing step), the discriminator retains the pre-stop mode
    label so the policy is not penalized as static standing, while expert
    velocity lookup uses the actual body velocity projected onto the pre-stop
    direction and clamped to ``[0, |pre_stop_command|]`` so decelerating
    transitions are never forced to match cruising-speed expert frames.
    """
    if command.ndim != 2 or command.shape[1] != 3:
        raise ValueError(f"expected (N, 3) command tensor, got {tuple(command.shape)}")
    if actual_velocity.shape != command.shape:
        raise ValueError(
            f"actual_velocity shape {tuple(actual_velocity.shape)} differs from command {tuple(command.shape)}"
        )
    cmd_speed = torch.hypot(command[:, 0], command[:, 1]) + command[:, 2].abs()
    is_standing = cmd_speed <= float(stand_threshold)
    if pre_stop_command is not None:
        pre_speed = torch.hypot(pre_stop_command[:, 0], pre_stop_command[:, 1]) + pre_stop_command[:, 2].abs()
        has_moving_pre = pre_speed > float(stand_threshold)
    else:
        has_moving_pre = torch.zeros_like(is_standing)

    in_hold = torch.zeros_like(is_standing)
    if stop_time is not None and float(stop_label_hold_time) > 0.0:
        in_hold = (stop_time >= 0.0) & (stop_time < float(stop_label_hold_time))

    clock_closing = torch.zeros_like(is_standing)
    if gait_active is not None and gait_weight is not None:
        clock_closing = gait_active.bool() & (gait_weight > 0.0)

    braking = is_standing & has_moving_pre & (in_hold | clock_closing)
    if pre_stop_command is not None:
        label_cmd = torch.where(braking.unsqueeze(-1), pre_stop_command, command)
        pre_sign = torch.sign(pre_stop_command)
        projected_mag = (actual_velocity * pre_sign).clamp(min=0.0)
        projected_mag = torch.minimum(projected_mag, pre_stop_command.abs())
        braking_match = pre_sign * projected_mag
        match_cmd = torch.where(braking.unsqueeze(-1), braking_match, command)
    else:
        label_cmd = command
        match_cmd = command

    mode_ids = classify_conditional_amp_mode(
        label_cmd,
        stand_threshold=stand_threshold,
        run_speed=run_speed,
    )
    return mode_ids, match_cmd, braking


@dataclass(frozen=True)
class MotionPriorCfg:
    dataset: str
    weight: float = 2.0
    fall_penalty: float = 2.0
    learning_rate: float = 1e-4
    gradient_penalty: float = 10.0
    replay_capacity: int = 200_000
    batch_size: int = 1024
    updates_per_iteration: int = 1
    warmup_updates: int = 500
    speed_tolerance: float = .25
    lateral_tolerance: float = .15
    yaw_tolerance: float = .35
    seed: int = 42
    run_blend_start: float = 1.4
    run_blend_end: float = 1.8
    prior_mode: str = "legacy_two_head"
    hidden_dims: tuple[int, ...] = (512, 256)
    activation: str = "elu"
    trunk_weight_decay: float = 0.0
    head_weight_decay: float = 0.0
    terminal_value_bootstrap: bool = True
    terrain_level_scaling: bool = True
    step_dt: float | None = None
    stand_threshold: float = 0.05
    run_speed: float = 1.2
    stop_label_hold_time: float = 0.6
    mirror_discriminator_batches: bool = False

    def __post_init__(self):
        if self.weight < 0 or self.fall_penalty < 0 or self.learning_rate <= 0:
            raise ValueError("motion weights must be nonnegative and learning rate positive")
        if min(self.replay_capacity, self.batch_size, self.updates_per_iteration) < 1:
            raise ValueError("motion replay, batch and update counts must be positive")
        if self.run_blend_end <= self.run_blend_start:
            raise ValueError("running transition must have a positive speed interval")
        if self.prior_mode not in {"legacy_two_head", "conditional_v1"}:
            raise ValueError(f"unsupported motion prior_mode {self.prior_mode!r}")
        dims = tuple(int(v) for v in self.hidden_dims)
        if not dims or any(v < 1 for v in dims):
            raise ValueError("motion discriminator hidden_dims must be non-empty positive integers")
        object.__setattr__(self, "hidden_dims", dims)
        if self.activation not in {"elu", "relu"}:
            raise ValueError(f"unsupported motion discriminator activation {self.activation!r}")
        if self.trunk_weight_decay < 0 or self.head_weight_decay < 0:
            raise ValueError("motion discriminator weight decays must be nonnegative")
        if self.step_dt is not None and (not math.isfinite(self.step_dt) or self.step_dt <= 0):
            raise ValueError("motion step_dt must be finite and positive when specified")
        if not math.isfinite(self.stand_threshold) or self.stand_threshold < 0:
            raise ValueError("stand_threshold must be finite and nonnegative")
        if not math.isfinite(self.run_speed) or self.run_speed <= 0:
            raise ValueError("run_speed must be finite and positive")
        if not math.isfinite(self.stop_label_hold_time) or self.stop_label_hold_time < 0:
            raise ValueError("stop_label_hold_time must be finite and nonnegative")


def quat_inverse_apply(q, vector):
    return quat_rotate_inverse(q, vector)


@dataclass(frozen=True)
class MotionFeatureSpec:
    """Named layout shared by reference conversion and runtime feature extraction."""

    joint_names: tuple[str, ...]
    link_names: tuple[str, ...]

    def __post_init__(self):
        for field in ("joint_names", "link_names"):
            value = getattr(self, field)
            names = validate_unique_names(value, label=f"motion {field}")
            object.__setattr__(self, field, names)
        if not self.joint_names:
            raise ValueError("motion feature layout requires named joints")

    @property
    def fields(self):
        return (("joint_position", len(self.joint_names)),
                ("joint_velocity", len(self.joint_names)),
                ("base_linear_velocity_body", 3),
                ("base_angular_velocity_body", 3),
                ("projected_gravity", 3),
                ("link_position_body", 3 * len(self.link_names)))

    @property
    def dim(self):
        return sum(size for _, size in self.fields)

    def section(self, name):
        start = 0
        for key, size in self.fields:
            if key == name:
                return slice(start, start + size)
            start += size
        raise KeyError(name)

    @property
    def velocity_indices(self):
        linear = self.section("base_linear_velocity_body").start
        yaw = self.section("base_angular_velocity_body").start + 2
        return (linear, linear + 1, yaw)

    def metadata(self):
        return {"schema": "gobot_motion_features_v1", "joint_names": list(self.joint_names),
                "link_names": list(self.link_names)}

    @classmethod
    def from_metadata(cls, value):
        if not isinstance(value, dict) or value.get("schema") != "gobot_motion_features_v1":
            raise ValueError("motion dataset requires a named feature_spec")
        return cls(value["joint_names"], value["link_names"])


def motion_features(state, *, spec: MotionFeatureSpec, device="cpu"):
    """Joint state, base twist/gravity and named link positions in the base frame."""
    def t(key):
        value = state[key]
        if isinstance(value, np.ndarray) and not value.flags.writeable:
            value = value.copy()
        return torch.as_tensor(value, dtype=torch.float32, device=device)

    position, q = t("base_position"), t("base_quaternion")
    joints, velocities = t("joint_position"), t("joint_velocity")
    links = t("link_position")
    linear, angular = t("base_linear_velocity_body"), t("base_angular_velocity_body")
    count = len(position)
    expected = {"base_position": (position, (count, 3)), "base_quaternion": (q, (count, 4)),
                "joint_position": (joints, (count, len(spec.joint_names))),
                "joint_velocity": (velocities, (count, len(spec.joint_names))),
                "link_position": (links, (count, len(spec.link_names), 3)),
                "base_linear_velocity_body": (linear, (count, 3)),
                "base_angular_velocity_body": (angular, (count, 3))}
    for name, (value, shape) in expected.items():
        if tuple(value.shape) != shape:
            raise ValueError(f"motion {name} shape {tuple(value.shape)} differs from feature layout {shape}")
    gravity = torch.zeros_like(position)
    gravity[..., 2] = -1
    relative = quat_inverse_apply(q[:, None], links - position[:, None]).flatten(1)
    return torch.cat((joints, velocities, linear, angular,
                      quat_inverse_apply(q, gravity), relative), dim=-1)


class VelocityReferenceIndex:
    """Precomputed, ragged velocity buckets; GPU sampling has no per-environment search."""
    origin = np.array([-3.2, -1., -1.2], np.float32)
    spacing = np.array([.2, .1, .2], np.float32)
    shape = np.array([33, 21, 13], np.int64)

    def __init__(self, pairs, labels, *, feature_spec: MotionFeatureSpec, device, tolerances=(.25,.15,.35)):
        from itertools import product
        indices = np.asarray(feature_spec.velocity_indices)
        if pairs.ndim != 2 or pairs.shape[1] != 2 * feature_spec.dim:
            raise ValueError("motion transition width differs from feature layout")
        first = pairs[:, indices]
        last = pairs[:, indices + feature_spec.dim]
        center=np.rint(((first+last)*.5-self.origin)/self.spacing).astype(np.int64)
        moving=(np.linalg.norm(first[:,:2],axis=1)>=.2)&(np.linalg.norm(last[:,:2],axis=1)>=.2)
        tolerance=np.asarray(tolerances,np.float32)
        offsets=np.ceil(tolerance/self.spacing).astype(int)
        keys=[];indices=[];cells=int(np.prod(self.shape))
        for shift in product(*(range(-int(n),int(n)+1) for n in offsets)):
            bins=center+shift
            target=self.origin+bins*self.spacing
            valid=moving & ((bins>=0)&(bins<self.shape)).all(1)
            valid &= (np.abs(first-target)<=tolerance+1e-6).all(1)&(np.abs(last-target)<=tolerance+1e-6).all(1)
            valid &= (np.abs(target[:,0])<.05)|((first[:,0]*target[:,0]>0)&(last[:,0]*target[:,0]>0))
            ids=np.flatnonzero(valid)
            key=labels[ids]*cells+(bins[ids,0]*self.shape[1]+bins[ids,1])*self.shape[2]+bins[ids,2]
            keys.append(key);indices.append(ids)
        keys=np.concatenate(keys);indices=np.concatenate(indices)
        counts=np.bincount(keys,minlength=2*cells)
        order=np.argsort(keys,kind='stable')
        self.indices=torch.as_tensor(indices[order],device=device)
        self.counts=torch.as_tensor(counts,device=device)
        self.offsets=torch.as_tensor(np.r_[0,np.cumsum(counts[:-1])],device=device)
        self.first=torch.as_tensor(first,device=device);self.last=torch.as_tensor(last,device=device)
        self.tolerance=torch.tensor(tolerances,device=device)
        self._origin=torch.as_tensor(self.origin,device=device);self._spacing=torch.as_tensor(self.spacing,device=device)
        self._shape=torch.as_tensor(self.shape,device=device);self.cells=cells
        self.signature={'schema':'directional_motion_v3','tolerances':list(tolerances),
                        'feature_spec':feature_spec.metadata()}

    def commands(self, value):
        if value.ndim==1:return torch.stack((value,torch.zeros_like(value),torch.zeros_like(value)),1)
        if value.shape[-1]!=3:raise ValueError('reference commands require vx, vy, yaw rate')
        return value

    def lookup(self, labels, commands):
        commands=self.commands(commands)
        bins=((commands-self._origin)/self._spacing).round().long()
        valid=((bins>=0)&(bins<self._shape)).all(1)&(commands[:,:2].norm(dim=1)>=.2)
        bins=torch.minimum(bins.clamp_min(0),self._shape-1)
        keys=labels*self.cells+(bins[:,0]*self.shape[1]+bins[:,1])*self.shape[2]+bins[:,2]
        return keys,valid&(self.counts[keys]>0)

    def sample(self, labels, commands, generator):
        commands=self.commands(commands)
        keys,available=self.lookup(labels,commands)
        chosen=torch.zeros_like(labels);supported=torch.zeros_like(available)
        if not len(self.indices):return chosen,supported
        for _ in range(4):
            draw=(torch.rand(len(labels),device=labels.device,generator=generator)*self.counts[keys]).long()
            ids=self.indices[(self.offsets[keys]+draw).clamp_max(len(self.indices)-1)]
            valid=available & ((self.first[ids]-commands).abs()<=self.tolerance+1e-6).all(1)
            valid &= ((self.last[ids]-commands).abs()<=self.tolerance+1e-6).all(1)
            valid &= (commands[:,0].abs()<.05)|((self.first[ids,0]*commands[:,0]>0)&(self.last[ids,0]*commands[:,0]>0))
            use=valid&~supported;chosen[use]=ids[use];supported|=valid
        return chosen,supported


class ConditionalVelocityReferenceIndex:
    """Per-mode 3D velocity bucket index for 5-class conditional AMP.

    Unlike ``VelocityReferenceIndex``, there is no ``||v_xy|| >= 0.2`` cutoff,
    so in-place turning, slow walking, backward walking, sidestepping, and
    standing all resolve to exact mode- and sign-consistent reference pools.
    """

    origin = np.array([-2.2, -1.2, -1.6], np.float32)
    spacing = np.array([0.1, 0.1, 0.1], np.float32)
    shape = np.array([55, 25, 33], np.int64)
    num_classes = CONDITIONAL_AMP_NUM_CLASSES
    stand_class_id = CONDITIONAL_AMP_MODE_TO_ID["stand"]

    def __init__(self, pairs, labels, *, feature_spec: MotionFeatureSpec, device, tolerances=(0.25, 0.15, 0.25)):
        from itertools import product

        indices = np.asarray(feature_spec.velocity_indices)
        if pairs.ndim != 2 or pairs.shape[1] != 2 * feature_spec.dim:
            raise ValueError("motion transition width differs from feature layout")
        first = pairs[:, indices].astype(np.float32, copy=False)
        last = pairs[:, indices + feature_spec.dim].astype(np.float32, copy=False)
        labels_np = np.asarray(labels, dtype=np.int64)
        tolerance = np.asarray(tolerances, dtype=np.float32)
        offsets = np.ceil(tolerance / self.spacing).astype(int)
        cells = int(np.prod(self.shape))

        stand_ids = np.flatnonzero(labels_np == self.stand_class_id).astype(np.int64)
        non_stand_mask = labels_np != self.stand_class_id
        center = np.rint(((first + last) * 0.5 - self.origin) / self.spacing).astype(np.int64)

        keys_list = []
        ids_list = []
        for shift in product(*(range(-int(n), int(n) + 1) for n in offsets)):
            bins = center + shift
            target = self.origin + bins * self.spacing
            valid = non_stand_mask & ((bins >= 0) & (bins < self.shape)).all(1)
            valid &= (np.abs(first - target) <= tolerance + 1e-6).all(1)
            valid &= (np.abs(last - target) <= tolerance + 1e-6).all(1)
            valid &= self._sign_consistent_np(labels_np, first, last, target)
            matched = np.flatnonzero(valid)
            if len(matched) == 0:
                continue
            key = (
                labels_np[matched] * cells
                + (bins[matched, 0] * self.shape[1] + bins[matched, 1]) * self.shape[2]
                + bins[matched, 2]
            )
            keys_list.append(key)
            ids_list.append(matched)

        if keys_list:
            keys = np.concatenate(keys_list)
            matched_ids = np.concatenate(ids_list)
            counts = np.bincount(keys, minlength=self.num_classes * cells)
            order = np.argsort(keys, kind="stable")
            ordered_ids = matched_ids[order]
        else:
            counts = np.zeros(self.num_classes * cells, dtype=np.int64)
            ordered_ids = np.zeros(0, dtype=np.int64)

        self.indices = torch.as_tensor(ordered_ids, dtype=torch.long, device=device)
        self.counts = torch.as_tensor(counts, dtype=torch.long, device=device)
        self.offsets = torch.as_tensor(np.r_[0, np.cumsum(counts[:-1])], dtype=torch.long, device=device)
        self.stand_indices = torch.as_tensor(stand_ids, dtype=torch.long, device=device)
        self.first = torch.as_tensor(first, dtype=torch.float32, device=device)
        self.last = torch.as_tensor(last, dtype=torch.float32, device=device)
        self.tolerance = torch.tensor(tolerances, dtype=torch.float32, device=device)
        self._origin = torch.as_tensor(self.origin, dtype=torch.float32, device=device)
        self._spacing = torch.as_tensor(self.spacing, dtype=torch.float32, device=device)
        self._shape = torch.as_tensor(self.shape, dtype=torch.long, device=device)
        self.cells = cells
        self.signature = {
            "schema": "conditional_motion_v1",
            "tolerances": [float(v) for v in tolerances],
            "num_classes": self.num_classes,
            "feature_spec": feature_spec.metadata(),
        }

    @staticmethod
    def _sign_consistent_np(labels, first, last, target):
        ok = np.ones(len(labels), dtype=bool)
        is_turn = labels == 2
        is_side = labels == 3
        is_walk_or_run = (labels == 0) | (labels == 1)
        if np.any(is_turn):
            turn_ok = (
                (np.abs(target[:, 2]) > 0.05)
                & (first[:, 2] * target[:, 2] > 0.0)
                & (last[:, 2] * target[:, 2] > 0.0)
            )
            ok &= (~is_turn) | turn_ok
        if np.any(is_side):
            side_ok = (
                (np.abs(target[:, 1]) > 0.05)
                & (first[:, 1] * target[:, 1] > 0.0)
                & (last[:, 1] * target[:, 1] > 0.0)
            )
            ok &= (~is_side) | side_ok
        if np.any(is_walk_or_run):
            vx_ok = (np.abs(target[:, 0]) < 0.05) | (
                (first[:, 0] * target[:, 0] > 0.0) & (last[:, 0] * target[:, 0] > 0.0)
            )
            vy_ok = (np.abs(target[:, 1]) < 0.15) | (
                (first[:, 1] * target[:, 1] > 0.0) & (last[:, 1] * target[:, 1] > 0.0)
            )
            wz_ok = (np.abs(target[:, 2]) < 0.15) | (
                (first[:, 2] * target[:, 2] > 0.0) & (last[:, 2] * target[:, 2] > 0.0)
            )
            ok &= (~is_walk_or_run) | (vx_ok & vy_ok & wz_ok)
        return ok

    @staticmethod
    def _sign_consistent_torch(labels, first, last, commands):
        ok = torch.ones(len(labels), dtype=torch.bool, device=labels.device)
        is_turn = labels == 2
        is_side = labels == 3
        is_walk_or_run = (labels == 0) | (labels == 1)
        turn_ok = (
            (commands[:, 2].abs() > 0.05)
            & (first[:, 2] * commands[:, 2] > 0.0)
            & (last[:, 2] * commands[:, 2] > 0.0)
        )
        side_ok = (
            (commands[:, 1].abs() > 0.05)
            & (first[:, 1] * commands[:, 1] > 0.0)
            & (last[:, 1] * commands[:, 1] > 0.0)
        )
        vx_ok = (commands[:, 0].abs() < 0.05) | (
            (first[:, 0] * commands[:, 0] > 0.0) & (last[:, 0] * commands[:, 0] > 0.0)
        )
        vy_ok = (commands[:, 1].abs() < 0.15) | (
            (first[:, 1] * commands[:, 1] > 0.0) & (last[:, 1] * commands[:, 1] > 0.0)
        )
        wz_ok = (commands[:, 2].abs() < 0.15) | (
            (first[:, 2] * commands[:, 2] > 0.0) & (last[:, 2] * commands[:, 2] > 0.0)
        )
        ok &= (~is_turn) | turn_ok
        ok &= (~is_side) | side_ok
        ok &= (~is_walk_or_run) | (vx_ok & vy_ok & wz_ok)
        return ok

    def commands(self, value):
        if value.ndim == 1:
            return torch.stack((value, torch.zeros_like(value), torch.zeros_like(value)), 1)
        if value.shape[-1] != 3:
            raise ValueError("reference commands require vx, vy, yaw rate")
        return value

    def lookup(self, labels, commands):
        commands = self.commands(commands)
        labels = labels.long()
        is_stand = labels == self.stand_class_id
        bins = ((commands - self._origin) / self._spacing).round().long()
        in_bounds = ((bins >= 0) & (bins < self._shape)).all(1)
        bins_clamped = torch.minimum(bins.clamp_min(0), self._shape - 1)
        safe_labels = labels.clamp(0, self.num_classes - 1)
        keys = safe_labels * self.cells + (bins_clamped[:, 0] * self.shape[1] + bins_clamped[:, 1]) * self.shape[2] + bins_clamped[:, 2]
        non_stand_ok = in_bounds & (self.counts[keys] > 0)
        # Ensure sign requirement is satisfiable for the exact query command.
        non_stand_ok &= (~(labels == 2)) | (commands[:, 2].abs() > 0.05)
        non_stand_ok &= (~(labels == 3)) | (commands[:, 1].abs() > 0.05)
        stand_ok = torch.full_like(is_stand, len(self.stand_indices) > 0)
        available = torch.where(is_stand, stand_ok, non_stand_ok)
        return keys, available

    def bucket_counts(self, labels, commands):
        """Return candidate expert counts for each ``(label, command)`` query."""
        keys, available = self.lookup(labels, commands)
        is_stand = labels.long() == self.stand_class_id
        stand_count = torch.full_like(keys, len(self.stand_indices))
        counts = torch.where(is_stand, stand_count, self.counts[keys])
        return torch.where(available, counts, torch.zeros_like(counts))

    def sample(self, labels, commands, generator):
        commands = self.commands(commands)
        labels = labels.long()
        keys, available = self.lookup(labels, commands)
        chosen = torch.zeros_like(labels)
        supported = torch.zeros_like(available)
        is_stand = labels == self.stand_class_id
        if len(self.stand_indices) > 0 and bool((is_stand & available).any()):
            stand_mask = is_stand & available
            draw = torch.randint(
                len(self.stand_indices),
                (int(stand_mask.sum()),),
                device=labels.device,
                generator=generator,
            )
            chosen[stand_mask] = self.stand_indices[draw]
            supported |= stand_mask
        non_stand_avail = available & (~is_stand)
        if len(self.indices) == 0 or not bool(non_stand_avail.any()):
            return chosen, supported
        for _ in range(16):
            draw = (torch.rand(len(labels), device=labels.device, generator=generator) * self.counts[keys]).long()
            ids = self.indices[(self.offsets[keys] + draw).clamp_max(len(self.indices) - 1)]
            valid = non_stand_avail & ((self.first[ids] - commands).abs() <= self.tolerance + 1e-6).all(1)
            valid &= ((self.last[ids] - commands).abs() <= self.tolerance + 1e-6).all(1)
            valid &= self._sign_consistent_torch(labels, self.first[ids], self.last[ids], commands)
            use = valid & ~supported
            chosen[use] = ids[use]
            supported |= valid
            if bool((~non_stand_avail | supported).all()):
                break
        return chosen, supported


class MotionDataset:
    def __init__(self, path, *, device='cpu', seed=42, split='train', tolerances=(.25, .15, .35)):
        cfg = path if isinstance(path, MotionDatasetCfg) else MotionDatasetCfg(str(path))
        path = Path(cfg.path)
        self.digest = sha256_file(path)
        pairs, labels, roots, joints = [], [], [], []
        with np.load(path, allow_pickle=False) as data:
            self.metadata = json.loads(str(data['metadata']))
            self.schema = str(self.metadata.get('schema', ''))
            if self.schema not in ('gobot_motion_v2', 'gobot_motion_v3'):
                raise ValueError('unsupported motion schema; regenerate data with a named feature layout')
            self.feature_spec = MotionFeatureSpec.from_metadata(self.metadata.get('feature_spec'))
            self.dt = float(self.metadata['dt'])
            if not math.isfinite(self.dt) or self.dt <= 0:
                raise ValueError('motion control period must be finite and positive')
            if cfg.history_dt is not None and not math.isclose(cfg.history_dt, self.dt):
                raise ValueError('motion dataset control period differs from the requested history_dt')
            for i, clip in enumerate(self.metadata['clips']):
                # Splits are data provenance. Dataset-specific subject names belong in converters.
                if clip['split'] != split:
                    continue
                features = data[f'features_{i}']
                valid = data[f'valid_{i}'].astype(bool)
                if (features.ndim != 2 or features.shape[1] != self.feature_spec.dim
                        or valid.shape != (len(features),) or not np.isfinite(features[valid]).all()):
                    raise ValueError(f'invalid reference clip {clip["name"]}')
                if self.schema == 'gobot_motion_v2':
                    gait = clip['gait']
                    if isinstance(gait, bool) or not isinstance(gait, int) or gait not in (0, 1):
                        raise ValueError('velocity motion prior requires gait labels 0 (walking) or 1 (running)')
                    adjacent = valid[:-1] & valid[1:]
                    if not adjacent.any():
                        continue
                    pairs.append(np.concatenate((features[:-1], features[1:]), axis=1)[adjacent])
                    labels.append(np.full(int(adjacent.sum()), gait, np.int64))
                else:
                    pair_mode = np.asarray(data[f'pair_mode_{i}'], dtype=np.int64)
                    if pair_mode.shape != (max(len(features) - 1, 0),):
                        raise ValueError(f'invalid pair_mode length in clip {clip["name"]}')
                    if np.any((pair_mode < -1) | (pair_mode >= CONDITIONAL_AMP_NUM_CLASSES)):
                        raise ValueError(f'out-of-range pair_mode in clip {clip["name"]}')
                    adjacent = valid[:-1] & valid[1:] & (pair_mode >= 0)
                    if not adjacent.any():
                        continue
                    pairs.append(np.concatenate((features[:-1], features[1:]), axis=1)[adjacent])
                    labels.append(pair_mode[adjacent])
                has_root, has_joints = f'root_{i}' in data, f'joint_{i}' in data
                if has_root != has_joints:
                    raise ValueError(f'incomplete reset state in reference clip {clip["name"]}')
                if has_root:
                    root, joint = data[f'root_{i}'], data[f'joint_{i}']
                    if (root.shape != (len(features), 13)
                            or joint.shape != (len(features), 2 * len(self.feature_spec.joint_names))
                            or not np.isfinite(root[valid]).all() or not np.isfinite(joint[valid]).all()):
                        raise ValueError(f'invalid reset state in reference clip {clip["name"]}')
                    roots.append(root[:-1][adjacent])
                    joints.append(joint[:-1][adjacent])
        if not pairs:
            raise ValueError('no usable reference transitions')
        if roots and len(roots) != len(pairs):
            raise ValueError('reset states must be supplied for all selected reference clips')
        raw, gaits = np.asarray(np.concatenate(pairs), dtype=np.float32), np.concatenate(labels)
        self.pairs = torch.as_tensor(raw, device=device)
        self.labels = torch.as_tensor(gaits, device=device)
        linear = self.feature_spec.section('base_linear_velocity_body').start
        self.speeds = self.pairs[:, linear:linear + 2].norm(dim=1)
        self.root = torch.as_tensor(np.concatenate(roots), device=device) if roots else None
        self.joints = torch.as_tensor(np.concatenate(joints), device=device) if joints else None
        self.generator = torch.Generator(device=device).manual_seed(seed)
        if self.schema == 'gobot_motion_v2':
            self.num_classes = 2
            self.groups = tuple(torch.where(self.labels == i)[0] for i in range(2))
            if any(len(group) == 0 for group in self.groups):
                raise ValueError('both walking and running references are required')
            self.mean, self.std = self.pairs.mean(0), self.pairs.std(0).clamp_min(.05)
            self.index = VelocityReferenceIndex(raw, gaits, feature_spec=self.feature_spec,
                                                device=device, tolerances=tolerances)
        else:
            self.num_classes = CONDITIONAL_AMP_NUM_CLASSES
            self.groups = tuple(torch.where(self.labels == i)[0] for i in range(self.num_classes))
            frames = self.pairs.reshape(-1, self.feature_spec.dim)
            self.mean, self.std = frames.mean(0), frames.std(0).clamp_min(.05)
            self.index = ConditionalVelocityReferenceIndex(raw, gaits, feature_spec=self.feature_spec,
                                                           device=device, tolerances=tolerances)
        self.sampler_signature = {**self.index.signature, 'dataset': self.digest, 'split': split, 'dt': self.dt}

    def sample(self, count):
        non_empty = [i for i, group in enumerate(self.groups) if len(group) > 0]
        if len(non_empty) == self.num_classes:
            labels = torch.randint(self.num_classes, (count,), generator=self.generator, device=self.pairs.device)
        else:
            choice = torch.randint(len(non_empty), (count,), generator=self.generator, device=self.pairs.device)
            labels = torch.tensor(non_empty, device=self.pairs.device, dtype=torch.long)[choice]
        indices = torch.zeros_like(labels)
        for gait, group in enumerate(self.groups):
            if len(group) == 0:
                continue
            mask = labels == gait
            if bool(mask.any()):
                indices[mask] = group[torch.randint(len(group), (int(mask.sum()),), generator=self.generator, device=self.pairs.device)]
        return self.pairs[indices], labels

    def sample_matching(self, labels, commands, tolerance=None):
        if tolerance is not None and abs(tolerance - float(self.index.tolerance[0])) > 1e-6:
            raise ValueError('set matching tolerances when constructing the dataset')
        ids, supported = self.index.sample(labels, commands, self.generator)
        return self.pairs[ids], supported

    def supported_for(self, labels, commands):
        return self.index.lookup(labels, commands)[1]

    def supported_heads(self, commands):
        commands = self.index.commands(commands)
        return torch.stack([
            self.index.lookup(torch.full((len(commands),), i, device=commands.device, dtype=torch.long), commands)[1]
            for i in range(self.num_classes)
        ], 1)


class ReferenceStateInitializer:
    """Reference resets and AMP share identical gait/direction sampling and split rules."""
    def __init__(self,path,*,device,probability=.5,max_speed=None):
        if not 0<=probability<=1:raise ValueError('reference reset probability must be in [0,1]')
        self.probability=probability;self.max_speed=max_speed
        self.dataset=path if isinstance(path,MotionDataset) else MotionDataset(path,device=device)
        if self.dataset.root is None:raise ValueError('reference reset requires physical root and joint states')
        self.root=self.dataset.root;self.joints=self.dataset.joints;self.speed=self.dataset.speeds

    def sample(self,count,generator,commands=None):
        selected=torch.rand(count,device=self.root.device,generator=generator)<self.probability
        if commands is None:
            indices=torch.randint(len(self.root),(count,),device=self.root.device,generator=generator)
        else:
            labels=(commands[:,:2].norm(dim=1)>=1.6).long()
            indices,supported=self.dataset.index.sample(labels,commands,generator)
            selected &= supported
        if self.max_speed is not None:selected &= self.speed[indices]<=self.max_speed
        return selected,self.root[indices],self.joints[indices]
