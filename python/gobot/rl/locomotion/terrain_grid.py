"""Backend-agnostic terrain grid geometry, assignment, and validation helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Mapping, Sequence

import numpy as np


def infer_spawn_grid_shape(origins: np.ndarray) -> tuple[int, int]:
    """Infer ``(rows, cols)`` from unique rounded X/Y spawn origin coordinates."""
    origins_np = np.asarray(origins, dtype=np.float64)
    unique_x = np.unique(np.round(origins_np[:, 0], 6))
    unique_y = np.unique(np.round(origins_np[:, 1], 6))
    if unique_x.size * unique_y.size == origins_np.shape[0]:
        return (int(unique_x.size), int(unique_y.size))
    return (int(origins_np.shape[0]), 1)


def parse_terrain_patch_size(
    terrain_config: Mapping[str, Any],
    *,
    require_finite: bool = True,
) -> tuple[float, float]:
    """Parse ``(patch_x, patch_y)`` from terrain generator properties."""
    patch_size = np.asarray(
        terrain_config.get("patch_size", (8.0, 8.0)),
        dtype=np.float64,
    ).reshape(-1)
    if patch_size.size != 2 or (require_finite and not np.all(np.isfinite(patch_size))):
        raise RuntimeError("Gobot scene terrain generator has an invalid patch_size")
    return (float(patch_size[0]), float(patch_size[1]))


def proportional_counts(count: int, proportions: Sequence[float]) -> np.ndarray:
    """Allocate ``count`` slots across columns using largest-remainder rounding."""
    values = np.asarray(proportions, dtype=np.float64).reshape(-1)
    if values.size == 0:
        return np.zeros((0,), dtype=np.int64)
    values = np.maximum(values, 0.0)
    if not np.any(values > 0.0):
        values[:] = 1.0
    values /= np.sum(values)
    if count >= values.size:
        counts = np.ones(values.size, dtype=np.int64)
        remaining = int(count) - values.size
    else:
        counts = np.zeros(values.size, dtype=np.int64)
        remaining = int(count)
    if remaining > 0:
        ideal = values * remaining
        floor = np.floor(ideal).astype(np.int64)
        counts += floor
        leftover = remaining - int(np.sum(floor))
        if leftover > 0:
            order = np.argsort(-(ideal - floor))
            counts[order[:leftover]] += 1
    return counts


def assign_curriculum_terrain_types(
    num_envs: int,
    cols: int,
    terrain_config: Mapping[str, Any],
    *,
    fallback: Literal["proportional", "floor"] = "proportional",
    proportions: Sequence[float] | None = None,
) -> np.ndarray:
    """Assign initial curriculum terrain columns while preserving backend fallback semantics."""
    if proportions is not None:
        override = list(proportions)
        if len(override) != cols:
            raise ValueError(
                f"terrain_type_proportions length ({len(override)}) must match terrain columns ({cols})"
            )
        override_arr = np.asarray(override, dtype=np.float64)
        if not np.all(np.isfinite(override_arr)) or np.any(override_arr < 0.0) or not np.any(override_arr > 0.0):
            raise ValueError("terrain_type_proportions must be finite, non-negative, and sum to > 0")
        counts = proportional_counts(num_envs, override_arr)
        types = np.repeat(np.arange(cols, dtype=np.int64), counts)
        if types.size != num_envs:
            raise RuntimeError(
                f"terrain type assignment produced {types.size} entries for {num_envs} environments"
            )
        return types

    sub_terrains = terrain_config.get("sub_terrains", [])
    resolved_proportions = [
        float(entry.get("proportion", 1.0))
        for entry in sub_terrains[:cols]
        if isinstance(entry, Mapping)
    ]
    if len(resolved_proportions) == cols:
        counts = proportional_counts(num_envs, resolved_proportions)
        types = np.repeat(np.arange(cols, dtype=np.int64), counts)
    elif fallback == "proportional":
        counts = proportional_counts(num_envs, [1.0] * cols)
        types = np.repeat(np.arange(cols, dtype=np.int64), counts)
    elif fallback == "floor":
        types = np.floor(
            np.arange(num_envs, dtype=np.float64) / (num_envs / cols)
        ).astype(np.int64)
    else:
        raise ValueError(f"unsupported terrain type fallback {fallback!r}")

    if fallback == "proportional":
        if types.size < num_envs:
            types = np.pad(types, (0, num_envs - types.size), mode="wrap")
        return types[:num_envs]

    if types.size != num_envs:
        raise RuntimeError(
            f"terrain type assignment produced {types.size} entries for {num_envs} environments"
        )
    return types


def spawn_difficulty_scores(rows: int, cols: int, num_origins: int) -> np.ndarray:
    """Return per-origin row difficulty index for regular terrain grids."""
    if rows > 0 and cols > 0 and rows * cols == num_origins:
        return np.repeat(np.arange(rows, dtype=np.float32), cols)
    return np.zeros(num_origins, dtype=np.float32)


def terrain_bounds_limits(
    rows: int,
    cols: int,
    patch_size: tuple[float, float],
    border_width: float,
    distance_buffer: float,
) -> tuple[float, float]:
    """Compute half-extent ``(limit_x, limit_y)`` for terrain out-of-bounds checks."""
    patch_x, patch_y = patch_size
    border = float(border_width)
    margin = float(distance_buffer)
    limit_x = max(0.0, 0.5 * rows * patch_x + border - margin)
    limit_y = max(0.0, 0.5 * cols * patch_y + border - margin)
    return (limit_x, limit_y)


def validate_terrain_assignments(
    levels: Any,
    types: Any,
    *,
    num_envs: int,
    rows: int,
    cols: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate manual per-environment ``(levels, types)`` grid indices."""
    if hasattr(levels, "detach"):
        levels = levels.detach().cpu().numpy()
    if hasattr(types, "detach"):
        types = types.detach().cpu().numpy()
    levels_np = np.asarray(levels, dtype=np.int64)
    types_np = np.asarray(types, dtype=np.int64)
    if (
        levels_np.shape != (num_envs,)
        or types_np.shape != levels_np.shape
        or np.any((levels_np < 0) | (levels_np >= rows))
        or np.any((types_np < 0) | (types_np >= cols))
    ):
        raise ValueError("terrain assignments must contain one valid cell per environment")
    return levels_np, types_np


@dataclass(frozen=True)
class TerrainGridSpec:
    """Immutable view of scene terrain grid metadata shared by CPU and Warp envs."""

    rows: int
    cols: int
    border_width: float
    type_names: tuple[str, ...]
    origins: np.ndarray
    terrain_config: Mapping[str, Any]

    @classmethod
    def from_terrain_data(
        cls,
        terrain_config: Mapping[str, Any],
        spawn_origins: np.ndarray,
    ) -> "TerrainGridSpec":
        origins_np = np.asarray(spawn_origins, dtype=np.float64)
        rows, cols = infer_spawn_grid_shape(origins_np)
        sub_terrains = terrain_config.get("sub_terrains", ())
        type_names = tuple(
            entry["name"]
            for entry in sub_terrains
            if isinstance(entry, Mapping) and "name" in entry
        )
        return cls(
            rows=rows,
            cols=cols,
            border_width=float(terrain_config.get("border_width", 0.0)),
            type_names=type_names,
            origins=origins_np,
            terrain_config=dict(terrain_config),
        )

    def patch_size(self, *, require_finite: bool = True) -> tuple[float, float]:
        return parse_terrain_patch_size(self.terrain_config, require_finite=require_finite)

    def bounds_limits(
        self,
        distance_buffer: float,
        *,
        require_finite: bool = True,
    ) -> tuple[float, float]:
        return terrain_bounds_limits(
            self.rows,
            self.cols,
            self.patch_size(require_finite=require_finite),
            self.border_width,
            distance_buffer,
        )

    def difficulty_scores(self) -> np.ndarray:
        return spawn_difficulty_scores(self.rows, self.cols, int(self.origins.shape[0]))

    def assign_curriculum_types(
        self,
        num_envs: int,
        *,
        fallback: Literal["proportional", "floor"] = "proportional",
        proportions: Sequence[float] | None = None,
    ) -> np.ndarray:
        return assign_curriculum_terrain_types(
            num_envs,
            self.cols,
            self.terrain_config,
            fallback=fallback,
            proportions=proportions,
        )


__all__ = [
    "TerrainGridSpec",
    "assign_curriculum_terrain_types",
    "infer_spawn_grid_shape",
    "parse_terrain_patch_size",
    "proportional_counts",
    "spawn_difficulty_scores",
    "terrain_bounds_limits",
    "validate_terrain_assignments",
]
