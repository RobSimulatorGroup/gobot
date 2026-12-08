"""Shared startup domain-randomization helpers for locomotion environments."""

from __future__ import annotations

import math
from typing import Any, Callable, Sequence

MIN_BODY_MASS: float = 1.0e-15

# Derived Warp model fields written per world by ``mjw.set_const_0`` when
# body inertial geometry (e.g. ``body_ipos`` or ``body_mass``) changes.
# ``mujoco_warp`` launches ``set_const_0`` kernels with each output array's
# leading dimension, so leaving these at ``shape[0] == 1`` causes worlds 1..N
# to silently share world 0's inverse inertia and unit-actuator acceleration.
COM_DERIVED_WARP_FIELDS: tuple[str, ...] = (
    "body_invweight0",
    "dof_invweight0",
    "actuator_acc0",
)

# Additional derived field written per world by ``mjw.set_const_fixed`` when
# ``body_mass`` changes.
MASS_DERIVED_WARP_FIELDS: tuple[str, ...] = (
    "body_subtreemass",
    *COM_DERIVED_WARP_FIELDS,
)


def validate_range(
    name: str,
    bounds: tuple[float, float],
    *,
    min_value: float | None = None,
) -> tuple[float, float]:
    """Validate a finite ``(low, high)`` sampling range."""
    if len(bounds) != 2:
        raise ValueError(f"{name} must be a 2-tuple (low, high), got {bounds!r}")
    low, high = float(bounds[0]), float(bounds[1])
    if not (math.isfinite(low) and math.isfinite(high)):
        raise ValueError(f"{name} bounds must be finite, got {bounds!r}")
    if low > high:
        raise ValueError(f"{name} low bound must be <= high bound, got {bounds!r}")
    if min_value is not None and low < min_value:
        raise ValueError(f"{name} bounds must be >= {min_value}, got {bounds!r}")
    return low, high


def validate_position_actuators(
    actuator_modes: Sequence[str],
    *,
    context: str,
) -> None:
    """Ensure every controlled joint uses a MuJoCo position actuator."""
    if not actuator_modes:
        raise ValueError(f"{context} requires at least one controlled actuator")
    invalid = sorted({str(mode) for mode in actuator_modes if mode != "position"})
    if invalid:
        raise ValueError(
            f"{context} requires position actuators; layout also contains "
            + ", ".join(invalid)
        )


def required_warp_dr_fields(dr_cfg: Any) -> tuple[str, ...]:
    """Return ordered, deduplicated Warp model fields to expand for startup DR."""
    if not dr_cfg.enabled:
        return ()
    fields: list[str] = []

    def _add(name: str) -> None:
        if name not in fields:
            fields.append(name)

    if dr_cfg.random_com:
        _add("body_ipos")
        for derived in COM_DERIVED_WARP_FIELDS:
            _add(derived)
    if dr_cfg.randomize_foot_friction:
        _add("geom_friction")
    if dr_cfg.randomize_base_mass:
        _add("body_mass")
        for derived in MASS_DERIVED_WARP_FIELDS:
            _add(derived)
    if dr_cfg.randomize_kp:
        _add("actuator_gainprm")
        _add("actuator_biasprm")
    if dr_cfg.randomize_kd:
        _add("actuator_biasprm")
    return tuple(fields)


def apply_warp_startup_domain_randomization(
    *,
    dr_cfg: Any,
    provider: Any,
    num_envs: int,
    device: Any,
    encoder_bias: Any,
    foot_geom_ids: Any,
    torso_body_id: int,
    actuator_ids: Any,
    actuator_modes: Sequence[str],
    sample_uniform: Callable[[Sequence[int], float, float], Any],
    sample_log_uniform: Callable[[Sequence[int], float, float], Any],
) -> None:
    """Apply startup domain randomization to a MuJoCo Warp locomotion environment.

    Preserves the exact RNG draw order of ``dr_cfg.startup_order`` first
    (``foot_friction``, ``encoder_bias``, ``body_com``), followed by
    ``base_mass``, ``kp``, and ``kd`` in CPU backend order. Disabled
    randomizers consume no random numbers and expand no model fields.
    """
    if not dr_cfg.enabled:
        encoder_bias.zero_()
        return

    mass_bounds: tuple[float, float] | None = None
    kp_bounds: tuple[float, float] | None = None
    kd_bounds: tuple[float, float] | None = None
    if dr_cfg.randomize_base_mass:
        mass_bounds = validate_range("added_mass_range", dr_cfg.added_mass_range)
    if dr_cfg.randomize_kp:
        kp_bounds = validate_range("kp_multiplier_range", dr_cfg.kp_multiplier_range, min_value=0.0)
        validate_position_actuators(actuator_modes, context="randomize_kp")
    if dr_cfg.randomize_kd:
        kd_bounds = validate_range("kd_multiplier_range", dr_cfg.kd_multiplier_range, min_value=0.0)
        validate_position_actuators(actuator_modes, context="randomize_kd")

    fields = required_warp_dr_fields(dr_cfg)
    if fields:
        provider.expand_model_fields(fields)

    import torch

    needs_set_const = False
    for event in dr_cfg.startup_order:
        if event == "foot_friction":
            if dr_cfg.randomize_foot_friction:
                friction = provider.model_array("geom_friction")
                defaults = provider.model_constant("geom_friction").to(dtype=friction.dtype)
                friction.copy_(defaults.unsqueeze(0).expand_as(friction))
                slide = sample_uniform((num_envs, 1, 1), *dr_cfg.foot_friction_slide_range).flatten()
                spin = sample_log_uniform((num_envs,), *dr_cfg.foot_friction_spin_range)
                roll = sample_log_uniform((num_envs,), *dr_cfg.foot_friction_roll_range)
                sampled = torch.stack((slide, spin, roll), dim=-1)
                friction[:, foot_geom_ids, :] = sampled[:, None, :]
        elif event == "encoder_bias":
            encoder_bias.copy_(sample_uniform(encoder_bias.shape, *dr_cfg.encoder_bias_range))
        elif event == "body_com":
            if dr_cfg.random_com:
                body_ipos = provider.model_array("body_ipos")
                defaults = provider.model_constant("body_ipos").to(dtype=body_ipos.dtype)
                body_ipos.copy_(defaults.unsqueeze(0).expand_as(body_ipos))
                offsets = torch.zeros((num_envs, 3), dtype=body_ipos.dtype, device=device)
                offsets[:, 0] = sample_uniform((num_envs, 1, 1), *dr_cfg.com_offset_x).flatten()
                if dr_cfg.com_offset_y is not None:
                    offsets[:, 1] = sample_uniform((num_envs, 1, 1), *dr_cfg.com_offset_y).flatten()
                if dr_cfg.com_offset_z is not None:
                    offsets[:, 2] = sample_uniform((num_envs, 1, 1), *dr_cfg.com_offset_z).flatten()
                body_ipos[:, torso_body_id] += offsets
                needs_set_const = True

    if mass_bounds is not None:
        body_mass = provider.model_array("body_mass")
        default_mass = provider.model_constant("body_mass").to(dtype=body_mass.dtype)
        body_mass.copy_(default_mass.unsqueeze(0).expand_as(body_mass))
        mass_delta = sample_uniform((num_envs,), *mass_bounds).to(dtype=body_mass.dtype)
        body_mass[:, torso_body_id] = (default_mass[torso_body_id] + mass_delta).clamp_min(MIN_BODY_MASS)
        needs_set_const = True

    if needs_set_const:
        provider.recompute_constants("set_const")

    if kp_bounds is not None or kd_bounds is not None:
        biasprm = provider.model_array("actuator_biasprm")
        default_biasprm = provider.model_constant("actuator_biasprm").to(dtype=biasprm.dtype)
        biasprm.copy_(default_biasprm.unsqueeze(0).expand_as(biasprm))

        if kp_bounds is not None:
            gainprm = provider.model_array("actuator_gainprm")
            default_gainprm = provider.model_constant("actuator_gainprm").to(dtype=gainprm.dtype)
            gainprm.copy_(default_gainprm.unsqueeze(0).expand_as(gainprm))
            kp_scale = sample_uniform((num_envs, 1), *kp_bounds).to(dtype=gainprm.dtype)
            scaled_kp = default_gainprm[actuator_ids, 0].unsqueeze(0) * kp_scale
            gainprm[:, actuator_ids, 0] = scaled_kp
            biasprm[:, actuator_ids, 1] = -scaled_kp

        if kd_bounds is not None:
            kd_scale = sample_uniform((num_envs, 1), *kd_bounds).to(dtype=biasprm.dtype)
            scaled_neg_kd = default_biasprm[actuator_ids, 2].unsqueeze(0) * kd_scale
            biasprm[:, actuator_ids, 2] = scaled_neg_kd
