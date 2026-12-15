"""Left-right sagittal symmetry augmentation for bipedal locomotion PPO/AMP.

All joint permutations, axis signs, foot swaps, and height-scan flips are
derived from the environment's observation schemas and robot specification
(verified against compiled MuJoCo joint axes when available), so the same
augmentation works across single-frame (v1/v2/v3) and history-stacked
(history_v2/v3) velocity and AMP policies.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from tensordict import TensorDict

from gobot.rl.spec import ObservationSpec
from .observation import observation_field_slices, proprioception_fields


_POLAR_SIGN = (1.0, -1.0, 1.0)
_AXIAL_SIGN = (-1.0, 1.0, -1.0)
_COMMAND_SIGN = (1.0, -1.0, -1.0)
# Mirroring swaps left and right feet, shifting gait phase by half a period:
# (w * sin(phi + pi), w * cos(phi + pi), w) = (-w * sin(phi), -w * cos(phi), w).
_GAIT_CLOCK_SIGN = (-1.0, -1.0, 1.0)


def _mirror_side_name(name: str) -> str:
    if name.startswith("left_"):
        return "right_" + name[5:]
    if name.startswith("right_"):
        return "left_" + name[6:]
    if name == "left":
        return "right"
    if name == "right":
        return "left"
    if name.startswith("FL_"):
        return "FR_" + name[3:]
    if name.startswith("FR_"):
        return "FL_" + name[3:]
    if name.startswith("RL_"):
        return "RR_" + name[3:]
    if name.startswith("RR_"):
        return "RL_" + name[3:]
    if name in ("FL", "FR", "RL", "RR"):
        return {"FL": "FR", "FR": "FL", "RL": "RR", "RR": "RL"}[name]
    return name


def _fallback_joint_mirror_sign(name: str) -> float:
    low = name.lower()
    if any(token in low for token in ("pitch", "knee", "elbow", "thigh", "calf")):
        return 1.0
    if any(token in low for token in ("roll", "yaw", "hip_abduction", "hip")):
        return -1.0
    raise ValueError(
        f"cannot infer sagittal mirror sign for joint {name!r} without compiled MuJoCo axes"
    )


def _resolve_mj_joint_axis(mj_model: Any, joint_name: str) -> np.ndarray | None:
    if mj_model is None:
        return None
    for candidate in (joint_name, f"g1_{joint_name}"):
        try:
            jid = mj_model.joint(candidate).id
            return np.asarray(mj_model.jnt_axis[jid], dtype=np.float64)
        except Exception:
            pass
    # Fallback: match unique suffix "_<joint_name>"
    suffix = f"_{joint_name}"
    matches = []
    for jid in range(int(mj_model.njnt)):
        mj_name = mj_model.joint(jid).name
        if mj_name == joint_name or mj_name.endswith(suffix):
            matches.append(jid)
    if len(matches) == 1:
        return np.asarray(mj_model.jnt_axis[matches[0]], dtype=np.float64)
    return None


def derive_joint_mirror_map(
    joint_names: Sequence[str],
    *,
    mj_model: Any = None,
    default_joint_pos: Sequence[float] | None = None,
) -> tuple[tuple[int, ...], tuple[float, ...]]:
    """Return ``(mirror_index, mirror_sign)`` for sagittal reflection across XZ."""
    names = tuple(str(n) for n in joint_names)
    name_to_idx = {name: idx for idx, name in enumerate(names)}
    indices: list[int] = []
    signs: list[float] = []
    for name in names:
        partner = _mirror_side_name(name)
        if partner not in name_to_idx:
            raise ValueError(
                f"joint {name!r} has no left-right mirror partner {partner!r} in joint list"
            )
        indices.append(name_to_idx[partner])
        axis = _resolve_mj_joint_axis(mj_model, name)
        paxis = _resolve_mj_joint_axis(mj_model, partner)
        if axis is not None and paxis is not None:
            # Axial vector reflects across XZ plane (y -> -y) as (-ax, +ay, -az).
            reflected = np.array([-axis[0], axis[1], -axis[2]], dtype=np.float64)
            dot = float(np.dot(reflected, paxis))
            if abs(abs(dot) - 1.0) > 1.0e-4:
                raise ValueError(
                    f"joint {name!r} axis {axis.tolist()} and partner {partner!r} axis "
                    f"{paxis.tolist()} are not aligned under XZ sagittal reflection"
                )
            signs.append(1.0 if dot > 0.0 else -1.0)
        else:
            signs.append(_fallback_joint_mirror_sign(name))

    idx_arr = np.asarray(indices, dtype=np.int64)
    sign_arr = np.asarray(signs, dtype=np.float64)
    if not np.array_equal(idx_arr[idx_arr], np.arange(len(names), dtype=np.int64)):
        raise ValueError("derived joint mirror permutation is not an involution")
    if not np.allclose(sign_arr[idx_arr] * sign_arr, 1.0):
        raise ValueError("derived joint mirror signs are not self-inverse")
    if default_joint_pos is not None:
        dpos = np.asarray(default_joint_pos, dtype=np.float64).reshape(-1)
        if dpos.size == len(names) and float(np.max(np.abs(dpos - dpos[idx_arr] * sign_arr))) > 1.0e-4:
            raise ValueError(
                "default_joint_pos is not symmetric under derived sagittal mirror map"
            )
    return tuple(indices), tuple(signs)


def derive_foot_mirror_map(foot_names: Sequence[str]) -> tuple[int, ...]:
    names = tuple(str(n) for n in foot_names)
    name_to_idx = {name: idx for idx, name in enumerate(names)}
    indices: list[int] = []
    for name in names:
        partner = _mirror_side_name(name)
        if partner not in name_to_idx:
            raise ValueError(f"foot {name!r} has no left-right mirror partner {partner!r}")
        indices.append(name_to_idx[partner])
    idx_arr = np.asarray(indices, dtype=np.int64)
    if not np.array_equal(idx_arr[idx_arr], np.arange(len(names), dtype=np.int64)):
        raise ValueError("derived foot mirror permutation is not an involution")
    return tuple(indices)


def derive_link_mirror_map(link_names: Sequence[str]) -> tuple[int, ...]:
    """Return left-right index permutation for named robot links across the XZ plane."""
    names = tuple(str(n) for n in link_names)
    name_to_idx = {name: idx for idx, name in enumerate(names)}
    indices: list[int] = []
    for name in names:
        partner = _mirror_side_name(name)
        if partner not in name_to_idx:
            raise ValueError(f"link {name!r} has no left-right mirror partner {partner!r}")
        indices.append(name_to_idx[partner])
    idx_arr = np.asarray(indices, dtype=np.int64)
    if not np.array_equal(idx_arr[idx_arr], np.arange(len(names), dtype=np.int64)):
        raise ValueError("derived link mirror permutation is not an involution")
    return tuple(indices)


@dataclass(frozen=True)
class MotionFeatureMirrorSpec:
    """Exact sagittal-plane (XZ) reflection operator for ``MotionFeatureSpec`` vectors."""

    feature_spec: Any
    joint_mirror_index: tuple[int, ...]
    joint_mirror_sign: tuple[float, ...]
    link_mirror_index: tuple[int, ...]

    @classmethod
    def from_feature_spec(
        cls,
        feature_spec: Any,
        *,
        mj_model: Any = None,
        default_joint_pos: Sequence[float] | None = None,
    ) -> "MotionFeatureMirrorSpec":
        joint_idx, joint_sign = derive_joint_mirror_map(
            feature_spec.joint_names,
            mj_model=mj_model,
            default_joint_pos=default_joint_pos,
        )
        link_idx = derive_link_mirror_map(feature_spec.link_names)
        return cls(
            feature_spec=feature_spec,
            joint_mirror_index=joint_idx,
            joint_mirror_sign=joint_sign,
            link_mirror_index=link_idx,
        )

    def _torch_cache(self, device: torch.device, dtype: torch.dtype) -> dict[str, torch.Tensor]:
        cache: dict[tuple[torch.device, torch.dtype], dict[str, torch.Tensor]] = getattr(
            self, "_tensor_cache", {}
        )
        key = (device, dtype)
        tensors = cache.get(key)
        if tensors is None:
            tensors = {
                "j_idx": torch.tensor(self.joint_mirror_index, dtype=torch.long, device=device),
                "j_sign": torch.tensor(self.joint_mirror_sign, dtype=dtype, device=device),
                "l_idx": torch.tensor(self.link_mirror_index, dtype=torch.long, device=device),
                "polar": torch.tensor(_POLAR_SIGN, dtype=dtype, device=device),
                "axial": torch.tensor(_AXIAL_SIGN, dtype=dtype, device=device),
                "command": torch.tensor(_COMMAND_SIGN, dtype=dtype, device=device),
            }
            cache[key] = tensors
            object.__setattr__(self, "_tensor_cache", cache)
        return tensors

    def mirror_features(self, features: torch.Tensor | np.ndarray):
        """Reflect single-frame motion features ``(..., D)`` across the sagittal XZ plane."""
        dim = int(self.feature_spec.dim)
        if features.shape[-1] != dim:
            raise ValueError(f"expected motion feature width {dim}, got {features.shape[-1]}")
        jp = self.feature_spec.section("joint_position")
        jv = self.feature_spec.section("joint_velocity")
        lin = self.feature_spec.section("base_linear_velocity_body")
        ang = self.feature_spec.section("base_angular_velocity_body")
        grav = self.feature_spec.section("projected_gravity")
        links = self.feature_spec.section("link_position_body")
        num_links = len(self.link_mirror_index)

        if isinstance(features, torch.Tensor):
            t = self._torch_cache(features.device, features.dtype)
            out = features.clone()
            out[..., jp] = features[..., jp][..., t["j_idx"]] * t["j_sign"]
            out[..., jv] = features[..., jv][..., t["j_idx"]] * t["j_sign"]
            out[..., lin] = features[..., lin] * t["polar"]
            out[..., ang] = features[..., ang] * t["axial"]
            out[..., grav] = features[..., grav] * t["polar"]
            if num_links > 0:
                rel = features[..., links].reshape(*features.shape[:-1], num_links, 3)
                rel = rel[..., t["l_idx"], :] * t["polar"]
                out[..., links] = rel.reshape(*features.shape[:-1], 3 * num_links)
            return out

        arr = np.asarray(features)
        out = arr.copy()
        j_idx = np.asarray(self.joint_mirror_index, dtype=np.int64)
        j_sign = np.asarray(self.joint_mirror_sign, dtype=arr.dtype)
        l_idx = np.asarray(self.link_mirror_index, dtype=np.int64)
        polar = np.asarray(_POLAR_SIGN, dtype=arr.dtype)
        axial = np.asarray(_AXIAL_SIGN, dtype=arr.dtype)
        out[..., jp] = arr[..., jp][..., j_idx] * j_sign
        out[..., jv] = arr[..., jv][..., j_idx] * j_sign
        out[..., lin] = arr[..., lin] * polar
        out[..., ang] = arr[..., ang] * axial
        out[..., grav] = arr[..., grav] * polar
        if num_links > 0:
            rel = arr[..., links].reshape(*arr.shape[:-1], num_links, 3)
            rel = rel[..., l_idx, :] * polar
            out[..., links] = rel.reshape(*arr.shape[:-1], 3 * num_links)
        return out

    def mirror_pair(self, pairs: torch.Tensor | np.ndarray):
        """Reflect transition motion pairs ``(..., 2*D)`` across the sagittal XZ plane."""
        dim = int(self.feature_spec.dim)
        if pairs.shape[-1] != 2 * dim:
            raise ValueError(f"expected motion pair width {2 * dim}, got {pairs.shape[-1]}")
        first = self.mirror_features(pairs[..., :dim])
        second = self.mirror_features(pairs[..., dim:])
        if isinstance(pairs, torch.Tensor):
            return torch.cat((first, second), dim=-1)
        return np.concatenate((first, second), axis=-1)

    def mirror_command(self, commands: torch.Tensor | np.ndarray):
        """Reflect velocity commands ``(vx, vy, wz) -> (vx, -vy, -wz)``."""
        if commands.shape[-1] != 3:
            raise ValueError(f"expected command width 3, got {commands.shape[-1]}")
        if isinstance(commands, torch.Tensor):
            t = self._torch_cache(commands.device, commands.dtype)
            return commands * t["command"]
        arr = np.asarray(commands)
        return arr * np.asarray(_COMMAND_SIGN, dtype=arr.dtype)


def derive_height_scan_mirror_map(local_offsets: Sequence[Sequence[float]]) -> tuple[int, ...]:
    """Derive exact index permutation mirroring yaw-aligned ray offsets ``(x, y, z) -> (x, -y, z)``."""
    pts = np.asarray(local_offsets, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"expected (M, 3) height-scan offsets, got {pts.shape}")
    mirrored = pts * np.array([1.0, -1.0, 1.0], dtype=np.float64)
    diff = np.linalg.norm(pts[None, :, :] - mirrored[:, None, :], axis=-1)
    idx = np.argmin(diff, axis=1)
    max_err = float(np.max(diff[np.arange(len(pts)), idx]))
    if max_err > 1.0e-4:
        raise ValueError(
            f"height-scan ray offsets are not left-right symmetric (max mismatch {max_err:.6f} m)"
        )
    if not np.array_equal(idx[idx], np.arange(len(pts), dtype=np.int64)):
        raise ValueError("derived height-scan mirror permutation is not an involution")
    return tuple(int(v) for v in idx.tolist())


@dataclass(frozen=True)
class LocomotionSymmetrySpec:
    """Compiled sagittal-mirror specification for a locomotion environment."""

    actor_spec: ObservationSpec
    critic_spec: ObservationSpec
    actor_frame_spec: ObservationSpec
    history_length: int
    joint_mirror_index: tuple[int, ...]
    joint_mirror_sign: tuple[float, ...]
    foot_mirror_index: tuple[int, ...]
    height_scan_mirror_index: tuple[int, ...] | None = None

    def _device_cache(self, device: torch.device, dtype: torch.dtype) -> dict[str, torch.Tensor]:
        cache: dict[tuple[torch.device, torch.dtype], dict[str, torch.Tensor]] = getattr(
            self, "_tensor_cache", {}
        )
        key = (device, dtype)
        tensors = cache.get(key)
        if tensors is None:
            tensors = {
                "j_idx": torch.tensor(self.joint_mirror_index, dtype=torch.long, device=device),
                "j_sign": torch.tensor(self.joint_mirror_sign, dtype=dtype, device=device),
                "f_idx": torch.tensor(self.foot_mirror_index, dtype=torch.long, device=device),
                "polar": torch.tensor(_POLAR_SIGN, dtype=dtype, device=device),
                "axial": torch.tensor(_AXIAL_SIGN, dtype=dtype, device=device),
                "command": torch.tensor(_COMMAND_SIGN, dtype=dtype, device=device),
                "gait_clock": torch.tensor(_GAIT_CLOCK_SIGN, dtype=dtype, device=device),
            }
            if self.height_scan_mirror_index is not None:
                tensors["h_idx"] = torch.tensor(
                    self.height_scan_mirror_index, dtype=torch.long, device=device
                )
            cache[key] = tensors
            object.__setattr__(self, "_tensor_cache", cache)
        return tensors

    def mirror_actions(self, actions: torch.Tensor) -> torch.Tensor:
        if actions.shape[-1] != len(self.joint_mirror_index):
            raise ValueError(
                f"expected action width {len(self.joint_mirror_index)}, got {actions.shape[-1]}"
            )
        t = self._device_cache(actions.device, actions.dtype)
        return actions[..., t["j_idx"]] * t["j_sign"]

    def _mirror_field(
        self,
        name: str,
        value: torch.Tensor,
        tensors: Mapping[str, torch.Tensor],
    ) -> torch.Tensor:
        if name in ("base_lin_vel_b", "projected_gravity"):
            return value * tensors["polar"]
        if name == "base_ang_vel_b":
            return value * tensors["axial"]
        if name in ("joint_pos_rel", "joint_vel", "last_action"):
            return value[..., tensors["j_idx"]] * tensors["j_sign"]
        if name == "command":
            return value * tensors["command"]
        if name == "gait_clock":
            return value * tensors["gait_clock"]
        if name == "height_scan":
            if "h_idx" not in tensors:
                raise ValueError("height_scan present in observation but no height_scan_mirror_index derived")
            return value[..., tensors["h_idx"]]
        if name in ("foot_height", "foot_air_time", "foot_contact"):
            return value[..., tensors["f_idx"]]
        if name == "foot_contact_forces_log":
            num_feet = len(self.foot_mirror_index)
            forces = value.reshape(*value.shape[:-1], num_feet, 3)
            # World-frame contact force reflects across world XZ plane as (Fx, -Fy, Fz)
            # with left/right feet swapped, matching heading psi -> -psi for any psi.
            # Because sign(f) * log1p(|f|) is odd, applying (1, -1, 1) after log is exact.
            forces = forces[..., tensors["f_idx"], :] * tensors["polar"]
            return forces.reshape_as(value)
        raise ValueError(f"unsupported observation field for sagittal mirroring: {name!r}")

    def _mirror_by_spec(self, obs: torch.Tensor, spec: ObservationSpec) -> torch.Tensor:
        if obs.shape[-1] != spec.dim:
            raise ValueError(
                f"observation width {obs.shape[-1]} does not match spec {spec.version!r} dim {spec.dim}"
            )
        tensors = self._device_cache(obs.device, obs.dtype)
        slices = observation_field_slices(spec)
        out = obs.clone()
        for field in spec.fields:
            sl = slices[field.name]
            if field.name == "proprio_history":
                proprio_fields = proprioception_fields(self.actor_frame_spec)
                proprio_dim = sum(f.dim for f in proprio_fields)
                if field.dim != self.history_length * proprio_dim:
                    raise ValueError(
                        f"proprio_history dim {field.dim} != history_length({self.history_length}) * proprio_dim({proprio_dim})"
                    )
                frames = obs[..., sl].reshape(*obs.shape[:-1], self.history_length, proprio_dim)
                frames_out = frames.clone()
                offset = 0
                for pf in proprio_fields:
                    end = offset + pf.dim
                    frames_out[..., offset:end] = self._mirror_field(
                        pf.name, frames[..., offset:end], tensors
                    )
                    offset = end
                out[..., sl] = frames_out.reshape(*obs.shape[:-1], field.dim)
            else:
                out[..., sl] = self._mirror_field(field.name, obs[..., sl], tensors)
        return out

    def mirror_actor_obs(self, obs: torch.Tensor) -> torch.Tensor:
        return self._mirror_by_spec(obs, self.actor_spec)

    def mirror_critic_obs(self, obs: torch.Tensor) -> torch.Tensor:
        return self._mirror_by_spec(obs, self.critic_spec)


def _authored_height_scan_offsets(robot: Any, sensor_name: str) -> tuple[tuple[float, float, float], ...] | None:
    """Derive yaw-aligned grid/sample ray offsets from an authored robot node (for CPU envs)."""
    if robot is None:
        return None
    import gobot
    from gobot.rl.common.scene_utils import find_node_by_name

    node = find_node_by_name(robot, sensor_name)
    if node is None:
        return None
    if getattr(node, "pattern_mode", None) == gobot.RayPatternMode.Grid:
        size = tuple(float(v) for v in node.grid_size)
        res = float(node.grid_resolution)
        x = np.arange(-size[0] / 2.0, size[0] / 2.0 + res * 0.5, res)
        y = np.arange(-size[1] / 2.0, size[1] / 2.0 + res * 0.5, res)
        grid_x, grid_y = np.meshgrid(x, y, indexing="xy")
        return tuple(
            (float(px), float(py), 0.0)
            for px, py in zip(grid_x.reshape(-1), grid_y.reshape(-1), strict=True)
        )
    sample_offsets = getattr(node, "sample_offsets", None)
    if sample_offsets:
        return tuple(tuple(float(v) for v in pt) for pt in sample_offsets)
    return None


def _unwrap_locomotion_env(env: Any) -> tuple[Any, Any]:
    """Return ``(obs_env, core_env)`` stripping RslRlVecEnvWrapper and HistoryVelocityEnv."""
    cur = env
    while hasattr(cur, "env") and not hasattr(cur, "observation_spec"):
        cur = cur.env
    obs_env = cur
    core = obs_env
    while hasattr(core, "env") and not hasattr(core, "cfg_obj"):
        core = core.env
    return obs_env, core


def symmetry_spec_from_env(env: Any) -> LocomotionSymmetrySpec:
    """Build or retrieve a cached ``LocomotionSymmetrySpec`` from a locomotion env."""
    obs_env, core = _unwrap_locomotion_env(env)
    cached = getattr(obs_env, "_locomotion_symmetry_spec", None)
    if isinstance(cached, LocomotionSymmetrySpec):
        return cached

    cfg = getattr(core, "cfg_obj", None)
    if cfg is None:
        raise ValueError("environment does not expose cfg_obj required for symmetry specification")

    actor_spec = getattr(obs_env, "observation_spec", None) or getattr(obs_env, "actor_obs_schema", None)
    critic_spec = getattr(obs_env, "critic_observation_spec", None) or getattr(
        obs_env, "critic_obs_schema", None
    )
    if actor_spec is None or critic_spec is None:
        raise ValueError("environment does not expose actor/critic observation_spec")
    frame_spec = getattr(obs_env, "frame_observation_spec", actor_spec)
    history_length = int(getattr(obs_env, "length", 1))

    provider = getattr(core, "provider", None)
    mj_model = getattr(provider, "_mj_model", None) if provider is not None else None
    joint_idx, joint_sign = derive_joint_mirror_map(
        cfg.robot.joint_names,
        mj_model=mj_model,
        default_joint_pos=cfg.robot.default_joint_pos,
    )
    foot_idx = derive_foot_mirror_map([foot.name for foot in cfg.robot.feet])

    height_idx: tuple[int, ...] | None = None
    needs_height = (
        "height_scan" in observation_field_slices(actor_spec)
        or "height_scan" in observation_field_slices(critic_spec)
    )
    if needs_height:
        sensor_name = str(cfg.observations.height_scan_sensor)
        runtimes = getattr(provider, "_raycast_runtimes", None) if provider is not None else None
        if isinstance(runtimes, Mapping) and sensor_name in runtimes:
            height_idx = derive_height_scan_mirror_map(runtimes[sensor_name].spec.local_offsets)
        else:
            authored_offsets = _authored_height_scan_offsets(getattr(core, "robot", None), sensor_name)
            if authored_offsets is not None:
                height_idx = derive_height_scan_mirror_map(authored_offsets)
            else:
                raise ValueError(
                    f"height_scan is present in observations but {sensor_name!r} raycast offsets "
                    "are unavailable to derive an exact sagittal flip"
                )

    spec = LocomotionSymmetrySpec(
        actor_spec=actor_spec,
        critic_spec=critic_spec,
        actor_frame_spec=frame_spec,
        history_length=history_length,
        joint_mirror_index=joint_idx,
        joint_mirror_sign=joint_sign,
        foot_mirror_index=foot_idx,
        height_scan_mirror_index=height_idx,
    )
    setattr(obs_env, "_locomotion_symmetry_spec", spec)
    return spec


def locomotion_symmetry_augmentation(
    env: Any,
    obs: TensorDict | None = None,
    actions: torch.Tensor | None = None,
) -> tuple[TensorDict | None, torch.Tensor | None]:
    """RSL-RL ``Symmetry`` data augmentation callback appending sagittally mirrored samples."""
    if obs is None and actions is None:
        return None, None
    spec = symmetry_spec_from_env(env)

    obs_aug: TensorDict | None = None
    if obs is not None:
        mirrored: dict[str, torch.Tensor] = {}
        for key, value in obs.items():
            if key in ("actor", "policy"):
                mirrored[key] = spec.mirror_actor_obs(value)
            elif key == "critic":
                mirrored[key] = spec.mirror_critic_obs(value)
            else:
                raise ValueError(f"unsupported observation group for symmetry augmentation: {key!r}")
        obs_aug = TensorDict(
            {key: torch.cat((obs[key], mirrored[key]), dim=0) for key in obs.keys()},
            batch_size=[2 * int(obs.batch_size[0])],
            device=obs.device,
        )

    actions_aug: torch.Tensor | None = None
    if actions is not None:
        actions_aug = torch.cat((actions, spec.mirror_actions(actions)), dim=0)

    return obs_aug, actions_aug


__all__ = [
    "LocomotionSymmetrySpec",
    "MotionFeatureMirrorSpec",
    "derive_foot_mirror_map",
    "derive_height_scan_mirror_map",
    "derive_joint_mirror_map",
    "derive_link_mirror_map",
    "locomotion_symmetry_augmentation",
    "symmetry_spec_from_env",
]
