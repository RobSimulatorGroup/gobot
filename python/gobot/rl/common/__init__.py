"""Shared foundation primitives for Gobot RL subpackages.

Dependency boundary: modules in ``gobot.rl.common`` may depend only on the Python
standard library, NumPy, PyTorch, and core ``gobot`` APIs. They must not import
``rsl_rl``, ``gobot.rl.training``, or any task-specific RL subpackage
(``locomotion``, ``tracking``, ``supermimic``, ``motion_amp``).
"""

from __future__ import annotations

from . import distributed, io, motion_io, rotation_primitives, rotations, scene_utils

__all__ = [
    "distributed",
    "io",
    "motion_io",
    "rotation_primitives",
    "rotations",
    "scene_utils",
]
