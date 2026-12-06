# Adapted in part from:
# - HybridRobotics/supermimic, abc124c1bd5976341034668af3d12c087f2f1f55
#   (Copyright 2026 The SuperMimic Authors, SPDX-License-Identifier: Apache-2.0,
#    see python/gobot/rl/supermimic/LICENSE-SuperMimic)
# - Motphys/Uni-SuperMimic, faf7818e8abac3ec6abb8f00e6e904d3577f800b
#   (SPDX-License-Identifier: Apache-2.0)
"""Shared WXYZ rotation and geometry helpers relocated with exact semantics."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .rotation_primitives import (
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


def small_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``a @ b`` without TF32 rounding, fusable by ``torch.compile``."""
    return (a.unsqueeze(-1) * b.unsqueeze(-3)).sum(-2)


def rotation_error_magnitude(mat1: torch.Tensor, mat2: torch.Tensor) -> torch.Tensor:
    """Angular distance between two rotation matrices, in radians.

    The clamp keeps ``cos_angle`` away from the +-1 acos singularity so the
    gradient stays finite for identical or 180-degree-apart inputs.
    """
    tr = torch.sum(mat1 * mat2, dim=(-2, -1))
    cos_angle = torch.clamp((tr - 1.0) / 2.0, -1.0 + 1e-7, 1.0 - 1e-7)
    return torch.acos(cos_angle)


def quat_to_rot6d(quat: torch.Tensor) -> torch.Tensor:
    """Convert WXYZ quaternions to 6D rotation representation (first two columns)."""
    mat = matrix_from_quat(quat)  # (..., 3, 3)
    return mat[..., :2].flatten(-2, -1)  # (..., 6)


def quat_integrate(
    quat: torch.Tensor, ang_vel: torch.Tensor, dt: float
) -> torch.Tensor:
    """Integrate WXYZ quaternion by world-frame angular velocity over ``dt``."""
    omega = ang_vel * dt
    norm_sq = (omega * omega).sum(dim=-1, keepdim=True)
    norm_safe = torch.sqrt(norm_sq + 1e-8)
    half_angle = norm_safe / 2
    axis = omega / norm_safe
    delta_q = torch.cat([torch.cos(half_angle), torch.sin(half_angle) * axis], dim=-1)
    q_next = quat_mul(delta_q, quat)
    return q_next / torch.norm(q_next, dim=-1, keepdim=True)


def subtract_frame_transforms(root_pos, root_quat, target_pos, target_quat):
    """Express ``(target_pos, target_quat)`` in the frame of ``(root_pos, root_quat)``."""
    inverse = quat_inv(root_quat)
    return quat_apply(inverse, target_pos - root_pos), quat_mul(inverse, target_quat)


def euler_quat(angles: torch.Tensor) -> torch.Tensor:
    """XYZ Euler angles of shape ``(N, 3)`` to a WXYZ quaternion."""
    half = angles * 0.5
    c, s = half.cos(), half.sin()
    return torch.stack(
        (
            c[:, 0] * c[:, 1] * c[:, 2] + s[:, 0] * s[:, 1] * s[:, 2],
            s[:, 0] * c[:, 1] * c[:, 2] - c[:, 0] * s[:, 1] * s[:, 2],
            c[:, 0] * s[:, 1] * c[:, 2] + s[:, 0] * c[:, 1] * s[:, 2],
            c[:, 0] * c[:, 1] * s[:, 2] - s[:, 0] * s[:, 1] * c[:, 2],
        ),
        -1,
    )


def mat_to_quat(m: torch.Tensor) -> torch.Tensor:
    """Convert rotation matrices ``(..., 3, 3)`` to canonical ``w >= 0`` WXYZ quaternions."""
    m00, m01, m02 = m[..., 0, 0], m[..., 0, 1], m[..., 0, 2]
    m10, m11, m12 = m[..., 1, 0], m[..., 1, 1], m[..., 1, 2]
    m20, m21, m22 = m[..., 2, 0], m[..., 2, 1], m[..., 2, 2]
    qw = torch.sqrt(torch.clamp(1 + m00 + m11 + m22, min=1e-10)) / 2
    qx = torch.sqrt(torch.clamp(1 + m00 - m11 - m22, min=1e-10)) / 2
    qy = torch.sqrt(torch.clamp(1 - m00 + m11 - m22, min=1e-10)) / 2
    qz = torch.sqrt(torch.clamp(1 - m00 - m11 + m22, min=1e-10)) / 2
    candidates = torch.stack(
        (
            torch.stack(
                (
                    qw,
                    (m21 - m12) / (4 * qw),
                    (m02 - m20) / (4 * qw),
                    (m10 - m01) / (4 * qw),
                ),
                -1,
            ),
            torch.stack(
                (
                    (m21 - m12) / (4 * qx),
                    qx,
                    (m01 + m10) / (4 * qx),
                    (m02 + m20) / (4 * qx),
                ),
                -1,
            ),
            torch.stack(
                (
                    (m02 - m20) / (4 * qy),
                    (m01 + m10) / (4 * qy),
                    qy,
                    (m12 + m21) / (4 * qy),
                ),
                -1,
            ),
            torch.stack(
                (
                    (m10 - m01) / (4 * qz),
                    (m02 + m20) / (4 * qz),
                    (m12 + m21) / (4 * qz),
                    qz,
                ),
                -1,
            ),
        ),
        dim=-2,
    )
    indices = torch.stack((qw, qx, qy, qz), -1).argmax(-1)
    q = torch.gather(
        candidates, -2, indices[..., None, None].expand(indices.shape + (1, 4))
    ).squeeze(-2)
    q = F.normalize(q, dim=-1)
    return q * torch.where(q[..., :1] < 0, -1.0, 1.0)


def quat_rotate(quat: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    """Apply a unit WXYZ quaternion rotation to ``vec``, supporting broadcasting."""
    xyz, vector = torch.broadcast_tensors(quat[..., 1:4], vec)
    scalar = quat[..., 0:1]
    cross = 2.0 * torch.linalg.cross(xyz, vector, dim=-1)
    return vector + scalar * cross + torch.linalg.cross(xyz, cross, dim=-1)


def quat_rotate_inverse(quat: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    """Apply an inverse unit WXYZ quaternion rotation to ``vec``, supporting broadcasting."""
    xyz, vector = torch.broadcast_tensors(quat[..., 1:4], vec)
    scalar = quat[..., 0:1]
    cross = 2.0 * torch.linalg.cross(xyz, vector, dim=-1)
    return vector - scalar * cross + torch.linalg.cross(xyz, cross, dim=-1)


def quat_from_yaw(yaw: torch.Tensor) -> torch.Tensor:
    """Construct pure-yaw WXYZ quaternions from tensor yaw angles in radians."""
    half = 0.5 * yaw
    result = torch.zeros((*yaw.shape, 4), dtype=yaw.dtype, device=yaw.device)
    result[..., 0] = torch.cos(half)
    result[..., 3] = torch.sin(half)
    return result


def wrap_to_pi(angle: torch.Tensor) -> torch.Tensor:
    """Wrap angles in radians to ``[-pi, pi)``."""
    return torch.remainder(angle + math.pi, 2.0 * math.pi) - math.pi


def quaternion_to_yaw(quaternion: Sequence[float] | np.ndarray) -> float:
    """Extract scalar yaw (radians) from a single WXYZ quaternion."""
    w, x, y, z = quaternion
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def quaternion_from_yaw(yaw: float) -> np.ndarray:
    """Create a single float32 WXYZ pure-yaw quaternion from scalar yaw (radians)."""
    half_yaw = yaw * 0.5
    return np.array(
        [np.cos(half_yaw), 0.0, 0.0, np.sin(half_yaw)],
        dtype=np.float32,
    )


__all__ = [
    "axis_angle_from_quat",
    "euler_quat",
    "mat_to_quat",
    "matrix_from_quat",
    "normalize",
    "quat_apply",
    "quat_apply_inverse",
    "quat_box_minus",
    "quat_conjugate",
    "quat_error_magnitude",
    "quat_from_angle_axis",
    "quat_from_euler_xyz",
    "quat_from_yaw",
    "quat_integrate",
    "quat_inv",
    "quat_mul",
    "quat_rotate",
    "quat_rotate_inverse",
    "quat_to_rot6d",
    "quaternion_from_yaw",
    "quaternion_to_yaw",
    "rotation_error_magnitude",
    "small_matmul",
    "subtract_frame_transforms",
    "wrap_to_pi",
    "yaw_quat",
]
