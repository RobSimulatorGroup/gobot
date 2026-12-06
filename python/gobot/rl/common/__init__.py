"""Shared foundation primitives for Gobot RL subpackages.

Dependency boundary: modules in ``gobot.rl.common`` may depend only on the Python
standard library, NumPy, PyTorch, and core ``gobot`` APIs. They must not import
``rsl_rl``, ``gobot.rl.training``, or any task-specific RL subpackage
(``locomotion``, ``tracking``, ``supermimic``, ``motion_amp``).
"""

from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "distributed",
    "io",
    "motion_io",
    "rotation_primitives",
    "rotations",
    "scene_utils",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        module = importlib.import_module(f".{name}", __name__)
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
