"""Checkpoint helpers for locomotion terrain curriculum and environment training state."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np


TERRAIN_CURRICULUM_STATE_VERSION = 1
ENV_TRAINING_STATE_VERSION = 3


@dataclass(frozen=True)
class RestoredEnvTrainingState:
    """Validated environment progress and terrain assignments restored from a checkpoint."""

    common_step_counter: int
    profile_step_counter: int
    levels: np.ndarray
    terrain_types: np.ndarray
    mean_terrain_level: float


def build_terrain_curriculum_state(
    levels: Any,
    terrain_types: Any,
    *,
    rows: int,
    cols: int,
) -> dict[str, Any]:
    levels_np = np.asarray(levels, dtype=np.int64).reshape(-1)
    types_np = np.asarray(terrain_types, dtype=np.int64).reshape(-1)
    _validate_assignments(levels_np, types_np, rows=rows, cols=cols)
    return {
        "version": TERRAIN_CURRICULUM_STATE_VERSION,
        "rows": int(rows),
        "cols": int(cols),
        "num_envs": int(levels_np.size),
        "levels": levels_np.copy(),
        "types": types_np.copy(),
    }


def restore_terrain_curriculum_assignments(
    state: Mapping[str, Any],
    current_levels: Any,
    current_types: Any,
    *,
    rows: int,
    cols: int,
) -> tuple[np.ndarray, np.ndarray]:
    version = int(state.get("version", 0))
    if version != TERRAIN_CURRICULUM_STATE_VERSION:
        raise RuntimeError(f"unsupported terrain curriculum checkpoint version {version}")
    saved_rows = int(state.get("rows", -1))
    saved_cols = int(state.get("cols", -1))
    if (saved_rows, saved_cols) != (int(rows), int(cols)):
        raise RuntimeError(
            "terrain curriculum checkpoint grid does not match the current scene: "
            f"saved={saved_rows}x{saved_cols}, current={int(rows)}x{int(cols)}"
        )

    current_levels_np = np.asarray(current_levels, dtype=np.int64).reshape(-1)
    current_types_np = np.asarray(current_types, dtype=np.int64).reshape(-1)
    _validate_assignments(current_levels_np, current_types_np, rows=rows, cols=cols)

    saved_levels = np.asarray(state.get("levels", ()), dtype=np.int64).reshape(-1)
    saved_types = np.asarray(state.get("types", ()), dtype=np.int64).reshape(-1)
    if saved_levels.size != current_levels_np.size or saved_types.size != current_types_np.size:
        raise RuntimeError("terrain curriculum checkpoint environment count does not match")
    _validate_assignments(saved_levels, saved_types, rows=rows, cols=cols)
    return saved_levels.copy(), saved_types.copy()


def _validate_assignments(
    levels: np.ndarray,
    terrain_types: np.ndarray,
    *,
    rows: int,
    cols: int,
) -> None:
    if int(rows) <= 0 or int(cols) <= 0:
        raise RuntimeError(f"terrain curriculum grid must be positive, got {rows}x{cols}")
    if levels.size != terrain_types.size:
        raise RuntimeError(
            "terrain curriculum level/type assignment lengths differ: "
            f"{levels.size} != {terrain_types.size}"
        )
    if np.any((levels < 0) | (levels >= int(rows))):
        raise RuntimeError("terrain curriculum checkpoint contains an out-of-range level")
    if np.any((terrain_types < 0) | (terrain_types >= int(cols))):
        raise RuntimeError("terrain curriculum checkpoint contains an out-of-range terrain type")


def build_env_training_state(
    *,
    backend: str,
    num_envs: int,
    common_step_counter: int,
    training_profile: str,
    profile_step_counter: int,
    levels: Any,
    terrain_types: Any,
    rows: int,
    cols: int,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize shared environment training-state header, terrain curriculum, and backend extras."""
    state: dict[str, Any] = {
        "version": ENV_TRAINING_STATE_VERSION,
        "backend": str(backend),
        "num_envs": int(num_envs),
        "common_step_counter": int(common_step_counter),
        "training_profile": str(training_profile),
        "profile_step_counter": int(profile_step_counter),
        "terrain_curriculum": build_terrain_curriculum_state(
            levels,
            terrain_types,
            rows=rows,
            cols=cols,
        ),
    }
    if extra:
        state.update(extra)
    return state


def restore_env_training_state(
    state: Mapping[str, Any],
    *,
    backend: str,
    num_envs: int,
    training_profile: str,
    current_levels: Any,
    current_types: Any,
    rows: int,
    cols: int,
) -> RestoredEnvTrainingState:
    """Validate environment training-state metadata and restore terrain assignments."""
    for key, expected in (
        ("version", ENV_TRAINING_STATE_VERSION),
        ("backend", backend),
        ("num_envs", num_envs),
        ("training_profile", training_profile),
    ):
        if state.get(key) != expected:
            raise RuntimeError(f"checkpoint {key} does not match the environment")
    terrain_state = state["terrain_curriculum"]
    if not isinstance(terrain_state, Mapping):
        raise ValueError("checkpoint requires terrain curriculum state")

    levels, terrain_types = restore_terrain_curriculum_assignments(
        terrain_state,
        current_levels,
        current_types,
        rows=rows,
        cols=cols,
    )
    return RestoredEnvTrainingState(
        common_step_counter=int(state["common_step_counter"]),
        profile_step_counter=int(state["profile_step_counter"]),
        levels=levels,
        terrain_types=terrain_types,
        mean_terrain_level=float(np.mean(levels)),
    )


def env_training_restore_summary(
    restored: RestoredEnvTrainingState,
    *,
    mean_terrain_level: float | None = None,
) -> dict[str, Any]:
    """Format the standard restore summary dictionary returned by velocity environments."""
    return {
        "common_step_counter": int(restored.common_step_counter),
        "profile_curriculum": "exact",
        "terrain_curriculum": "exact",
        "mean_terrain_level": float(
            restored.mean_terrain_level if mean_terrain_level is None else mean_terrain_level
        ),
    }


__all__ = [
    "ENV_TRAINING_STATE_VERSION",
    "RestoredEnvTrainingState",
    "TERRAIN_CURRICULUM_STATE_VERSION",
    "build_env_training_state",
    "build_terrain_curriculum_state",
    "env_training_restore_summary",
    "restore_env_training_state",
    "restore_terrain_curriculum_assignments",
]
