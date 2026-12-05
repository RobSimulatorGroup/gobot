from dataclasses import dataclass
from typing import Any, Literal

from .._core import TerrainColorMode

Vector2 = tuple[float, float]
Vector3 = tuple[float, float, float]
TerrainKind = Literal[
    "flat",
    "pyramid_stairs",
    "random_grid",
    "hf_pyramid_slope",
    "random_rough",
    "wave",
    "perlin_noise",
    "discrete_obstacles",
    "box_random_grid",
    "random_spread_boxes",
    "open_stairs",
    "random_stairs",
    "stepping_stones",
    "narrow_beams",
    "nested_rings",
    "tilted_grid",
    "radial_mound",
    "radial_pit",
]

@dataclass(slots=True)
class SubTerrainCfg:
    kind: TerrainKind
    proportion: float = 1.0
    kwargs: dict[str, Any] = ...

@dataclass(slots=True)
class TerrainGeneratorCfg:
    size: Vector2 = (8.0, 8.0)
    num_rows: int = 1
    num_cols: int = 1
    border_width: float = 0.0
    seed: int | None = None
    curriculum: bool = False
    difficulty_range: Vector2 = (0.0, 1.0)
    origin_row: int | None = None
    origin_sub_terrain: str | None = None
    sub_terrains: dict[str, SubTerrainCfg] = ...
    horizontal_scale: float = 0.1
    base_thickness: float = 0.1
    surface_color: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    color_mode: TerrainColorMode = ...
    height_low_color: tuple[float, float, float, float] = (0.10, 0.34, 0.30, 1.0)
    height_high_color: tuple[float, float, float, float] = (0.62, 0.44, 0.25, 1.0)
    height_range_min: float = 0.0
    height_range_max: float = 0.0
    generator_mode: Literal["standard", "mixed"] = "standard"
    merged_heightfield: bool = False

def flat(proportion: float = 1.0) -> SubTerrainCfg: ...
def pyramid_stairs(
    *,
    proportion: float = 1.0,
    step_height: float = 0.08,
    step_height_range: Vector2 | None = None,
    step_width: float = 0.35,
    platform_width: float = 1.0,
    border_width: float = 0.0,
    inverted: bool = False,
) -> SubTerrainCfg: ...
def random_grid(
    *,
    proportion: float = 1.0,
    grid_width: float = 0.5,
    height_range: Vector2 = (-0.05, 0.18),
    platform_width: float = 1.0,
) -> SubTerrainCfg: ...
def hf_pyramid_slope(
    *,
    proportion: float = 1.0,
    slope: float = 0.65,
    slope_range: Vector2 | None = None,
    platform_width: float = 1.0,
    border_width: float = 0.0,
    inverted: bool = False,
) -> SubTerrainCfg: ...
def random_rough(
    *,
    proportion: float = 1.0,
    noise_range: Vector2 = (-0.05, 0.05),
    noise_step: float = 0.01,
    downsampled_scale: float | None = 0.3,
    border_width: float = 0.0,
    scale_by_difficulty: bool = True,
) -> SubTerrainCfg: ...
def wave(**kwargs: Any) -> SubTerrainCfg: ...
def perlin_noise(
    *,
    proportion: float = 1.0,
    amplitude: float = 0.08,
    frequency: float = 2.0,
    octaves: int = 3,
) -> SubTerrainCfg: ...
def pyramid_stairs_inv(**kwargs: Any) -> SubTerrainCfg: ...
def hf_pyramid_slope_inv(**kwargs: Any) -> SubTerrainCfg: ...
def wave_terrain(
    *,
    proportion: float = 1.0,
    amplitude: float = 0.08,
    amplitude_range: Vector2 | None = None,
    num_waves: float = 2.0,
    border_width: float = 0.0,
) -> SubTerrainCfg: ...
def discrete_obstacles(
    *,
    proportion: float = 1.0,
    obstacle_count: int = 20,
    obstacle_size: Vector2 = (0.35, 0.9),
    height_range: Vector2 = (0.05, 0.35),
    platform_width: float = 1.0,
) -> SubTerrainCfg: ...
def box_random_grid(
    *,
    proportion: float = 1.0,
    grid_width: float = 0.5,
    height_range: Vector2 = (-0.05, 0.18),
    platform_width: float = 1.0,
) -> SubTerrainCfg: ...
def random_spread_boxes(**kwargs: Any) -> SubTerrainCfg: ...
def open_stairs(
    *,
    proportion: float = 1.0,
    step_width: float = 0.4,
    step_height: float = 0.08,
    platform_width: float = 1.0,
) -> SubTerrainCfg: ...
def random_stairs(
    *,
    proportion: float = 1.0,
    step_width: float = 0.4,
    height_range: Vector2 = (-0.08, 0.16),
    platform_width: float = 1.0,
) -> SubTerrainCfg: ...
def stepping_stones(
    *,
    proportion: float = 1.0,
    stone_size: float = 0.55,
    stone_distance: float = 0.25,
    height_range: Vector2 = (-0.04, 0.08),
    platform_width: float = 1.0,
) -> SubTerrainCfg: ...
def narrow_beams(
    *,
    proportion: float = 1.0,
    beam_width: float = 0.18,
    gap: float = 0.45,
    height: float = 0.08,
) -> SubTerrainCfg: ...
def nested_rings(
    *,
    proportion: float = 1.0,
    ring_width: float = 0.35,
    step_height: float = 0.08,
    platform_width: float = 1.0,
) -> SubTerrainCfg: ...
def tilted_grid(
    *,
    proportion: float = 1.0,
    tile_size: float = 0.65,
    gap: float = 0.08,
    tilt_range: Vector2 = (-12.0, 12.0),
    height_range: Vector2 = (-0.04, 0.08),
    platform_width: float = 1.0,
) -> SubTerrainCfg: ...
def radial_mound(
    *,
    proportion: float = 1.0,
    height: float = 0.55,
    radius: float = 1.15,
    flat_radius: float = 0.25,
) -> SubTerrainCfg: ...
def radial_pit(
    *,
    proportion: float = 1.0,
    depth: float = 0.55,
    radius: float = 1.15,
    flat_radius: float = 0.25,
) -> SubTerrainCfg: ...
def brand_ramp(value: float) -> tuple[float, float, float, float]: ...
def darken_rgba(color: tuple[float, float, float, float], amount: float = 0.72) -> tuple[float, float, float, float]: ...
def showcase_terrains() -> dict[str, SubTerrainCfg]: ...
def go1_rough_terrain_cfg(*, seed: int = 42, curriculum: bool = True) -> TerrainGeneratorCfg: ...
def create_terrain_node(cfg: TerrainGeneratorCfg, name: str = "terrain"): ...

ROUGH_TERRAINS_CFG: dict[str, SubTerrainCfg]

__all__: list[str]
