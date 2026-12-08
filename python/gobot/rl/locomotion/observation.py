"""Observation schema, slicing, and deployment builders for velocity locomotion."""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from gobot.rl.spec import ObservationSpec, SpecField, validate_spec_metadata


VELOCITY_OBS_SCHEMA_VERSION = "gobot_velocity_v1"
VELOCITY_DEPLOYABLE_OBS_SCHEMA_VERSION = "gobot_velocity_v2"


def velocity_actor_observation_schema(
    action_dim: int,
    height_scan_dim: int,
    *,
    include_base_lin_vel: bool = True,
) -> ObservationSpec:
    version = (
        VELOCITY_OBS_SCHEMA_VERSION
        if include_base_lin_vel
        else VELOCITY_DEPLOYABLE_OBS_SCHEMA_VERSION
    )
    return ObservationSpec(
        version=version,
        fields=(
            *((SpecField("base_lin_vel_b", 3, "m/s"),) if include_base_lin_vel else ()),
            SpecField("base_ang_vel_b", 3, "rad/s"),
            SpecField("projected_gravity", 3),
            SpecField("joint_pos_rel", int(action_dim), "rad"),
            SpecField("joint_vel", int(action_dim), "rad/s"),
            SpecField("last_action", int(action_dim)),
            SpecField("command", 3),
            *((SpecField("height_scan", int(height_scan_dim), "normalized"),) if height_scan_dim else ()),
        ),
    )


def velocity_critic_observation_schema(
    action_dim: int,
    height_scan_dim: int,
    foot_count: int,
) -> ObservationSpec:
    """Privileged critic observation layout, independent of actor privilege omissions."""
    return ObservationSpec(
        version=VELOCITY_OBS_SCHEMA_VERSION,
        fields=(
            SpecField("base_lin_vel_b", 3, "m/s"),
            SpecField("base_ang_vel_b", 3, "rad/s"),
            SpecField("projected_gravity", 3),
            SpecField("joint_pos_rel", int(action_dim), "rad"),
            SpecField("joint_vel", int(action_dim), "rad/s"),
            SpecField("last_action", int(action_dim)),
            SpecField("command", 3),
            *((SpecField("height_scan", int(height_scan_dim), "normalized"),) if height_scan_dim else ()),
            SpecField("foot_height", int(foot_count)),
            SpecField("foot_air_time", int(foot_count)),
            SpecField("foot_contact", int(foot_count)),
            SpecField("foot_contact_forces_log", int(foot_count) * 3),
        ),
    )


def observation_spec_from_metadata(metadata: Mapping[str, Any]) -> ObservationSpec:
    """Reconstruct an ``ObservationSpec`` from serialized manifest metadata."""
    version = str(metadata["version"])
    fields = tuple(
        SpecField(str(item["name"]), int(item["dim"]), str(item.get("units", "")))
        for item in metadata["fields"]
    )
    dtype = metadata.get("dtype", np.float32)
    return ObservationSpec(version=version, fields=fields, dtype=dtype)


def observation_field_slices(spec: ObservationSpec) -> dict[str, slice]:
    """Return contiguous column slices keyed by field name."""
    slices: dict[str, slice] = {}
    offset = 0
    for field in spec.fields:
        end = offset + field.dim
        slices[field.name] = slice(offset, end)
        offset = end
    return slices


def proprioception_fields(spec: ObservationSpec) -> tuple[SpecField, ...]:
    """Return per-frame proprioceptive fields preceding ``command``."""
    for index, field in enumerate(spec.fields):
        if field.name == "command":
            return spec.fields[:index]
    raise ValueError(f"observation spec {spec.version!r} has no 'command' field")


def tail_observation_fields(spec: ObservationSpec) -> tuple[SpecField, ...]:
    """Return non-history tail fields starting at ``command``."""
    for index, field in enumerate(spec.fields):
        if field.name == "command":
            return spec.fields[index:]
    raise ValueError(f"observation spec {spec.version!r} has no 'command' field")


def proprioception_dim(spec: ObservationSpec) -> int:
    """Return the width of the proprioceptive prefix stacked by history wrappers."""
    return sum(field.dim for field in proprioception_fields(spec))


def build_velocity_actor_observation(
    *,
    base_ang_vel_b: Iterable[float],
    projected_gravity: Iterable[float],
    joint_pos_rel: Iterable[float],
    joint_vel: Iterable[float],
    last_action: Iterable[float],
    command: Iterable[float],
    base_lin_vel_b: Iterable[float] | None = None,
    height_scan: Iterable[float] | None = (),
    include_base_lin_vel: bool | None = None,
    include_height_scan: bool | None = None,
) -> np.ndarray:
    use_lin_vel = (base_lin_vel_b is not None) if include_base_lin_vel is None else bool(include_base_lin_vel)
    if use_lin_vel and base_lin_vel_b is None:
        raise ValueError("base_lin_vel_b is required when include_base_lin_vel is enabled")
    parts: list[Iterable[float]] = []
    if use_lin_vel:
        parts.append(base_lin_vel_b)  # type: ignore[arg-type]
    parts.extend(
        (
            base_ang_vel_b,
            projected_gravity,
            joint_pos_rel,
            joint_vel,
            last_action,
            command,
        )
    )
    height_arr = (
        np.zeros((0,), dtype=np.float32)
        if height_scan is None
        else np.asarray(height_scan, dtype=np.float32).reshape(-1)
    )
    use_height = (height_arr.size > 0) if include_height_scan is None else bool(include_height_scan)
    if use_height:
        if height_arr.size == 0:
            raise ValueError("height_scan is required when include_height_scan is enabled")
        parts.append(height_arr)
    return np.concatenate([np.asarray(part, dtype=np.float32).reshape(-1) for part in parts])


class VelocityActorObservationAssembler:
    """Deployment-side actor observation & history assembler driven by explicit schema metadata."""

    def __init__(
        self,
        frame_spec: ObservationSpec,
        *,
        default_joint_pos: Sequence[float],
        history_length: int = 1,
        height_scan_max_distance: float = 5.0,
        expected_spec: ObservationSpec | None = None,
    ) -> None:
        if int(history_length) < 1:
            raise ValueError("history_length must be positive")
        self.frame_spec = frame_spec
        self.frame_slices = observation_field_slices(frame_spec)
        self.default_joint_pos = np.asarray(default_joint_pos, dtype=np.float32).reshape(-1)
        self.action_dim = int(self.default_joint_pos.size)
        if self.frame_slices["joint_pos_rel"].stop - self.frame_slices["joint_pos_rel"].start != self.action_dim:
            raise ValueError("default_joint_pos length does not match frame_spec joint_pos_rel dimension")
        self.history_length = int(history_length)
        self.height_scan_max_distance = max(float(height_scan_max_distance), 1.0e-6)
        self.include_base_lin_vel = "base_lin_vel_b" in self.frame_slices
        self.include_height_scan = "height_scan" in self.frame_slices
        self.height_scan_dim = (
            self.frame_slices["height_scan"].stop - self.frame_slices["height_scan"].start
            if self.include_height_scan
            else 0
        )
        self.proprio_dim = proprioception_dim(frame_spec)
        self.expected_spec = expected_spec
        self._history: np.ndarray | None = None

    @classmethod
    def from_manifest(cls, manifest: Any) -> "VelocityActorObservationAssembler":
        """Construct an assembler from a ``PolicyManifest`` without dimension guessing."""
        obs_meta = manifest.observation_spec
        expected_spec = observation_spec_from_metadata(obs_meta)
        extras = manifest.extras or {}
        history_length = int(extras.get("history_length", 1))
        default_joint_pos = manifest.control["default_joint_position"]
        height_scan_max_distance = float(extras.get("height_scan_max_distance", 5.0))

        frame_meta = extras.get("actor_frame_observation_spec")
        if frame_meta is not None:
            frame_spec = observation_spec_from_metadata(frame_meta)
        elif history_length == 1:
            frame_spec = expected_spec
        elif expected_spec.version == "gobot_velocity_history_v2":
            action_dim = int(manifest.action_spec["dim"])
            slices = observation_field_slices(expected_spec)
            height_dim = (
                slices["height_scan"].stop - slices["height_scan"].start
                if "height_scan" in slices
                else 0
            )
            frame_spec = velocity_actor_observation_schema(
                action_dim,
                height_dim,
                include_base_lin_vel=True,
            )
            proprio_field = slices["proprio_history"]
            if proprio_field.stop - proprio_field.start != history_length * proprioception_dim(frame_spec):
                raise ValueError("legacy history manifest proprio_history dimension mismatch")
        else:
            raise ValueError(
                f"history manifest {expected_spec.version!r} requires extras['actor_frame_observation_spec']"
            )

        assembler = cls(
            frame_spec,
            default_joint_pos=default_joint_pos,
            history_length=history_length,
            height_scan_max_distance=height_scan_max_distance,
            expected_spec=expected_spec,
        )
        if history_length == 1:
            validate_spec_metadata(obs_meta, frame_spec, kind="observation")
        return assembler

    def reset(self) -> None:
        self._history = None

    def _to_batch(self, value: Any, width: int, name: str, batch_size: int | None) -> tuple[np.ndarray, bool]:
        arr = np.asarray(value, dtype=np.float32)
        if arr.ndim == 1:
            if arr.shape[0] != width:
                raise ValueError(f"{name} expected width {width}, got {arr.shape}")
            if batch_size is not None and batch_size != 1:
                raise ValueError(f"{name} batch mismatch: expected {batch_size}, got 1")
            return arr.reshape(1, width), True
        if arr.ndim == 2:
            if arr.shape[1] != width:
                raise ValueError(f"{name} expected width {width}, got {arr.shape}")
            if batch_size is not None and arr.shape[0] != batch_size:
                raise ValueError(f"{name} batch mismatch: expected {batch_size}, got {arr.shape[0]}")
            return arr, False
        raise ValueError(f"{name} must be 1D or 2D, got shape {arr.shape}")

    def assemble_frame(
        self,
        *,
        base_ang_vel_b: Any,
        projected_gravity: Any,
        joint_pos: Any,
        joint_vel: Any,
        last_action: Any,
        command: Any,
        base_lin_vel_b: Any = None,
        height_scan: Any = None,
        height_scan_normalized: bool = False,
    ) -> tuple[np.ndarray, bool]:
        ang_vel, single = self._to_batch(base_ang_vel_b, 3, "base_ang_vel_b", None)
        batch_size = ang_vel.shape[0]
        gravity, _ = self._to_batch(projected_gravity, 3, "projected_gravity", batch_size)
        qpos, _ = self._to_batch(joint_pos, self.action_dim, "joint_pos", batch_size)
        qvel, _ = self._to_batch(joint_vel, self.action_dim, "joint_vel", batch_size)
        prev_act, _ = self._to_batch(last_action, self.action_dim, "last_action", batch_size)
        cmd, _ = self._to_batch(command, 3, "command", batch_size)

        frame = np.empty((batch_size, self.frame_spec.dim), dtype=np.float32)
        if self.include_base_lin_vel:
            if base_lin_vel_b is None:
                raise ValueError("base_lin_vel_b is required by this observation schema")
            lin_vel, _ = self._to_batch(base_lin_vel_b, 3, "base_lin_vel_b", batch_size)
            frame[:, self.frame_slices["base_lin_vel_b"]] = lin_vel
        frame[:, self.frame_slices["base_ang_vel_b"]] = ang_vel
        frame[:, self.frame_slices["projected_gravity"]] = gravity
        frame[:, self.frame_slices["joint_pos_rel"]] = qpos - self.default_joint_pos[None, :]
        frame[:, self.frame_slices["joint_vel"]] = qvel
        frame[:, self.frame_slices["last_action"]] = prev_act
        frame[:, self.frame_slices["command"]] = cmd
        if self.include_height_scan:
            if height_scan is None:
                raise ValueError("height_scan is required by this observation schema")
            scan, _ = self._to_batch(height_scan, self.height_scan_dim, "height_scan", batch_size)
            if not height_scan_normalized:
                scan = scan / self.height_scan_max_distance
            frame[:, self.frame_slices["height_scan"]] = scan
        return frame, single

    def _format_output(self, obs_2d: np.ndarray, single: bool) -> np.ndarray:
        if self.expected_spec is not None and obs_2d.shape[1] != self.expected_spec.dim:
            raise ValueError(
                f"assembled actor observation width {obs_2d.shape[1]} != expected {self.expected_spec.dim}"
            )
        return obs_2d[0].copy() if single else obs_2d.copy()

    def _render_with_history(self, history: np.ndarray, frame: np.ndarray) -> np.ndarray:
        batch_size = frame.shape[0]
        return np.concatenate(
            (history.reshape(batch_size, self.history_length * self.proprio_dim), frame[:, self.proprio_dim:]),
            axis=1,
        ).astype(np.float32, copy=False)

    def assemble(
        self,
        *,
        base_ang_vel_b: Any,
        projected_gravity: Any,
        joint_pos: Any,
        joint_vel: Any,
        last_action: Any,
        command: Any,
        base_lin_vel_b: Any = None,
        height_scan: Any = None,
        height_scan_normalized: bool = False,
        reset_mask: Any = None,
        advance_history: bool = True,
    ) -> np.ndarray:
        """Assemble the actor vector (updating history when ``history_length > 1``)."""
        frame, single = self.assemble_frame(
            base_ang_vel_b=base_ang_vel_b,
            projected_gravity=projected_gravity,
            joint_pos=joint_pos,
            joint_vel=joint_vel,
            last_action=last_action,
            command=command,
            base_lin_vel_b=base_lin_vel_b,
            height_scan=height_scan,
            height_scan_normalized=height_scan_normalized,
        )
        if self.history_length == 1:
            return self._format_output(frame, single)

        batch_size = frame.shape[0]
        proprio = frame[:, : self.proprio_dim]
        if self._history is None or self._history.shape[0] != batch_size:
            self._history = np.repeat(proprio[:, None, :], self.history_length, axis=1)
        elif advance_history:
            self._history[:, :-1] = self._history[:, 1:]
            self._history[:, -1] = proprio
            if reset_mask is not None:
                mask = np.asarray(reset_mask, dtype=bool).reshape(-1)
                if mask.size != batch_size:
                    raise ValueError(f"reset_mask length {mask.size} != batch size {batch_size}")
                if np.any(mask):
                    self._history[mask] = proprio[mask, None, :]
        return self._format_output(self._render_with_history(self._history, frame), single)

    def assemble_terminal(
        self,
        *,
        base_ang_vel_b: Any,
        projected_gravity: Any,
        joint_pos: Any,
        joint_vel: Any,
        last_action: Any,
        command: Any,
        base_lin_vel_b: Any = None,
        height_scan: Any = None,
        height_scan_normalized: bool = False,
    ) -> np.ndarray:
        """Assemble the pre-reset terminal observation without mutating history."""
        frame, single = self.assemble_frame(
            base_ang_vel_b=base_ang_vel_b,
            projected_gravity=projected_gravity,
            joint_pos=joint_pos,
            joint_vel=joint_vel,
            last_action=last_action,
            command=command,
            base_lin_vel_b=base_lin_vel_b,
            height_scan=height_scan,
            height_scan_normalized=height_scan_normalized,
        )
        if self.history_length == 1:
            return self._format_output(frame, single)
        if self._history is None or self._history.shape[0] != frame.shape[0]:
            raise RuntimeError("history must be initialized before assembling a terminal observation")
        terminal_history = np.concatenate(
            (self._history[:, 1:], frame[:, None, : self.proprio_dim]),
            axis=1,
        )
        return self._format_output(self._render_with_history(terminal_history, frame), single)


__all__ = [
    "VELOCITY_DEPLOYABLE_OBS_SCHEMA_VERSION",
    "VELOCITY_OBS_SCHEMA_VERSION",
    "VelocityActorObservationAssembler",
    "build_velocity_actor_observation",
    "observation_field_slices",
    "observation_spec_from_metadata",
    "proprioception_dim",
    "proprioception_fields",
    "tail_observation_fields",
    "velocity_actor_observation_schema",
    "velocity_critic_observation_schema",
]
