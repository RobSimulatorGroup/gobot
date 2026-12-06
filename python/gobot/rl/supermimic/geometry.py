# Adapted from Motphys/Uni-SuperMimic, faf7818e8abac3ec6abb8f00e6e904d3577f800b.
# SPDX-License-Identifier: Apache-2.0
"""Compatibility re-export of matrix-to-quaternion conversion from ``gobot.rl.common``."""

from gobot.rl.common.rotations import mat_to_quat

__all__ = ["mat_to_quat"]
