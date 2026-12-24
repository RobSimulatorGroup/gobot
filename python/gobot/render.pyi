from dataclasses import dataclass
from typing import Any, Literal, Mapping, Sequence

import numpy as np

from ._core import (
    ObservationSnapshot as ObservationSnapshot,
    RenderBuffer as RenderBuffer,
    RenderFrame as RenderFrame,
    RenderProduct as RenderProduct,
    StereoCameraFrame as StereoCameraFrame,
)

Vector3Like = Sequence[float]
ColorLike = Sequence[float]

@dataclass(frozen=True)
class DebugArrow:
    start: Vector3Like
    vector: Vector3Like
    color: ColorLike = (1.0, 1.0, 1.0, 1.0)
    scale: float = 1.0
    label: str = ""
    show_head: bool = True

    def to_dict(self) -> dict[str, object]: ...

@dataclass(frozen=True)
class RasterSettings:
    frustum_culling: bool = True
    anti_aliasing: Literal["disabled", "fxaa"] = "fxaa"
    shadow_quality: Literal["disabled", "low", "medium", "high"] = "medium"
    shadow_distance: float = 50.0
    def to_dict(self) -> dict[str, object]: ...

DebugArrowLike = DebugArrow | Mapping[str, Any]

class CameraSensor:
    camera: Any
    root: Any | None
    def __init__(
        self,
        camera: Any,
        *,
        root: Any | None = None,
        width: int | None = None,
        height: int | None = None,
        outputs: Sequence[str] = ("rgb",),
        device: str = "auto",
        mode: str = "minimal",
        frame_slots: int = 3,
    ) -> None: ...
    @property
    def render_product(self) -> RenderProduct: ...
    def capture(self, snapshot: ObservationSnapshot | None = None) -> RenderFrame: ...


class StereoCameraSensor:
    camera: Any
    right_camera: Any | None
    root: Any | None
    def __init__(
        self,
        camera: Any,
        right_camera: Any | None = None,
        *,
        root: Any | None = None,
        width: int | None = None,
        height: int | None = None,
        baseline: float | None = None,
        outputs: Sequence[str] = ("rgb",),
        device: str = "auto",
        mode: str = "minimal",
        frame_slots: int = 3,
    ) -> None: ...
    @property
    def left_render_product(self) -> RenderProduct: ...
    @property
    def right_render_product(self) -> RenderProduct: ...
    def capture(self, snapshot: ObservationSnapshot | None = None) -> StereoCameraFrame: ...


def capture_observation_snapshot(
    *,
    root: Any | None = None,
    simulation_time: float = 0.0,
    simulation_tick: int = 0,
    simulation_epoch: int = 0,
    environment_id: int = 0,
    has_simulation_state: bool = False,
    environment_epoch: int = 0,
) -> ObservationSnapshot: ...

def capture_rgb(
    *,
    root: Any | None = None,
    width: int = 640,
    height: int = 480,
    eye: Vector3Like = (2.4, -3.0, 1.6),
    target: Vector3Like = (0.0, 0.0, 0.5),
    up: Vector3Like = (0.0, 0.0, 1.0),
    fov_y: float = 60.0,
    z_near: float = 0.05,
    z_far: float = 200.0,
    debug_arrows: Sequence[DebugArrowLike] | None = None,
) -> np.ndarray: ...

def get_raster_settings() -> RasterSettings: ...
def set_raster_settings(settings: RasterSettings) -> None: ...

def set_debug_arrows(debug_arrows: Sequence[DebugArrowLike]) -> None: ...
def clear_debug_arrows() -> None: ...
def shutdown() -> None: ...
