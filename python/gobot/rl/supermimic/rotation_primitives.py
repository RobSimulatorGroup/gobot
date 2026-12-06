# Copyright (c) 2022-2025, The Isaac Lab Project Developers. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# Extracted from mjlab 8bb2bc9, src/mjlab/utils/lab_api/math.py.
# See LICENSE-IsaacLab for redistribution terms.
"""Compatibility re-exports of tensor rotation primitives from ``gobot.rl.common``."""

from __future__ import annotations

from gobot.rl.common.rotation_primitives import (
    axis_angle_from_quat,
    matrix_from_quat,
    normalize,
    quat_apply,
    quat_apply_inverse,
    quat_box_minus,
    quat_conjugate,
    quat_error_magnitude,
    quat_from_angle_axis,
    quat_from_euler_xyz,
    quat_inv,
    quat_mul,
    yaw_quat,
)

__all__ = [
    "axis_angle_from_quat",
    "matrix_from_quat",
    "normalize",
    "quat_apply",
    "quat_apply_inverse",
    "quat_box_minus",
    "quat_conjugate",
    "quat_error_magnitude",
    "quat_from_angle_axis",
    "quat_from_euler_xyz",
    "quat_inv",
    "quat_mul",
    "yaw_quat",
]
