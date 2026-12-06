"""Protocol-agnostic motion archive validation and indexing primitives."""

from __future__ import annotations

from typing import Any, Iterable, Sequence

import numpy as np

from .io import sha256_file


def validate_unique_names(
    names: Any,
    *,
    label: str = "names",
    require_nonempty: bool = False,
) -> tuple[str, ...]:
    """Validate an iterable of unique non-empty strings (rejecting bare str/bytes)."""
    if isinstance(names, (str, bytes)) or not isinstance(names, Iterable):
        raise ValueError(f"{label} must be a sequence of unique nonempty names")
    result = tuple(names)
    if any(not isinstance(name, str) or not name for name in result) or len(
        set(result)
    ) != len(result):
        raise ValueError(f"{label} must contain unique nonempty names")
    if require_nonempty and not result:
        raise ValueError(f"{label} must not be empty")
    return result


def resolve_name_indices(
    source: Sequence[str],
    desired: Sequence[str],
    *,
    label: str = "motion names",
) -> list[int]:
    """Map ``desired`` names to indices in ``source``, raising on missing entries."""
    missing = set(desired) - set(source)
    if missing:
        raise ValueError(f"missing {label}: {sorted(missing)}")
    index_by_name: dict[str, int] = {}
    for idx, name in enumerate(source):
        index_by_name.setdefault(name, idx)
    return [index_by_name[name] for name in desired]


def validate_finite_array(
    array: Any,
    expected_shape: tuple[int, ...],
    *,
    label: str,
    dtype: Any = None,
) -> np.ndarray:
    """Convert ``array`` and verify its exact shape and finiteness."""
    arr = np.asarray(array, dtype=dtype) if dtype is not None else np.asarray(array)
    if arr.shape != expected_shape or not np.isfinite(arr).all():
        raise ValueError(f"{label} must be finite with shape {expected_shape}")
    return arr


def validate_unit_quaternions(
    quaternions: np.ndarray,
    *,
    label: str = "quaternion",
    atol: float = 1e-3,
) -> None:
    """Validate that quaternions have unit L2 norm without modifying them."""
    norms = np.linalg.norm(quaternions, axis=-1, keepdims=True)
    if not np.allclose(norms, 1.0, atol=atol):
        raise ValueError(f"{label} must contain unit wxyz quaternions")


__all__ = [
    "resolve_name_indices",
    "sha256_file",
    "validate_finite_array",
    "validate_unique_names",
    "validate_unit_quaternions",
]
