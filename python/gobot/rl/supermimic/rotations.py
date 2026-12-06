# Adapted from HybridRobotics/supermimic, abc124c1bd5976341034668af3d12c087f2f1f55.
# Copyright 2026 The SuperMimic Authors. SPDX-License-Identifier: Apache-2.0
# See LICENSE-SuperMimic. Gobot adaptation: backend-neutral tensor interfaces.
"""Compatibility re-exports of differentiable rotation helpers from ``gobot.rl.common``."""

from __future__ import annotations

from gobot.rl.common.rotations import (
    euler_quat,
    matrix_from_quat,
    quat_apply,
    quat_integrate,
    quat_inv,
    quat_mul,
    quat_to_rot6d,
    rotation_error_magnitude,
    small_matmul,
    subtract_frame_transforms,
)

__all__ = [
    "euler_quat",
    "matrix_from_quat",
    "quat_apply",
    "quat_integrate",
    "quat_inv",
    "quat_mul",
    "quat_to_rot6d",
    "rotation_error_magnitude",
    "small_matmul",
    "subtract_frame_transforms",
]
