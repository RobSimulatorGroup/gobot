"""Rendering helpers for Gobot Python workflows."""

from __future__ import annotations

import atexit
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Any, Literal, Mapping, Sequence

if TYPE_CHECKING:
    import numpy as np

    from ._core import (
        ObservationSnapshot,
        RenderBuffer,
        RenderFrame,
        RenderProduct,
        StereoCameraFrame,
    )

from . import _core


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

    def to_dict(self) -> dict[str, object]:
        return {
            "start": tuple(float(value) for value in self.start),
            "vector": tuple(float(value) for value in self.vector),
            "color": tuple(float(value) for value in self.color),
            "scale": float(self.scale),
            "label": self.label,
            "show_head": self.show_head,
        }


@dataclass(frozen=True)
class RasterSettings:
    frustum_culling: bool = True
    anti_aliasing: Literal["disabled", "fxaa"] = "fxaa"
    shadow_quality: Literal["disabled", "low", "medium", "high"] = "medium"
    shadow_distance: float = 50.0

    def __post_init__(self) -> None:
        if self.anti_aliasing not in {"disabled", "fxaa"}:
            raise ValueError(f"unknown raster anti_aliasing mode: {self.anti_aliasing!r}")
        if self.shadow_quality not in {"disabled", "low", "medium", "high"}:
            raise ValueError(f"unknown raster shadow_quality: {self.shadow_quality!r}")
        if not math.isfinite(self.shadow_distance) or self.shadow_distance <= 0.0:
            raise ValueError("shadow_distance must be finite and positive")

    def to_dict(self) -> dict[str, object]:
        return {
            "frustum_culling": bool(self.frustum_culling),
            "anti_aliasing": self.anti_aliasing,
            "shadow_quality": self.shadow_quality,
            "shadow_distance": float(self.shadow_distance),
        }


DebugArrowLike = DebugArrow | Mapping[str, Any]

_NATIVE_RENDER_TYPES = {
    "ObservationSnapshot",
    "RenderBuffer",
    "RenderFrame",
    "RenderProduct",
    "StereoCameraFrame",
}


def __getattr__(name: str) -> Any:
    if name in _NATIVE_RENDER_TYPES:
        try:
            return getattr(_core, name)
        except AttributeError as error:
            raise AttributeError(
                f"gobot.render.{name} requires a Gobot native module with RenderProduct support"
            ) from error
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _resolve_camera_resolution(camera: Any, width: int | None, height: int | None) -> tuple[int, int]:
    resolved_w = width if width is not None else int(getattr(camera, "image_width", 640))
    resolved_h = height if height is not None else int(getattr(camera, "image_height", 480))
    return resolved_w, resolved_h


class CameraSensor:
    """Synchronous pinhole camera backed by a reusable render product."""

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
    ) -> None:
        self.camera = camera
        self.root = root
        sensor_type = getattr(_core, "_CameraSensor", None)
        if sensor_type is None:
            raise RuntimeError(
                "gobot.render.CameraSensor requires a Gobot native module with RenderProduct support"
            )
        resolved_w, resolved_h = _resolve_camera_resolution(camera, width, height)
        self._impl = sensor_type(
            camera,
            root,
            resolved_w,
            resolved_h,
            tuple(outputs),
            device,
            mode,
            frame_slots,
        )

    @property
    def render_product(self) -> RenderProduct:
        return self._impl.render_product

    def capture(self, snapshot: ObservationSnapshot | None = None) -> RenderFrame:
        return self._impl.capture(snapshot)


class StereoCameraSensor:
    """Synchronized stereo camera sensor rendering left/right eyes from one snapshot."""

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
    ) -> None:
        self.camera = camera
        self.right_camera = right_camera
        self.root = root
        sensor_type = getattr(_core, "_StereoCameraSensor", None)
        if sensor_type is None:
            raise RuntimeError(
                "gobot.render.StereoCameraSensor requires a Gobot native module with RenderProduct support"
            )
        resolved_w, resolved_h = _resolve_camera_resolution(camera, width, height)
        self._impl = sensor_type(
            camera,
            right_camera,
            root,
            resolved_w,
            resolved_h,
            -1.0 if baseline is None else float(baseline),
            tuple(outputs),
            device,
            mode,
            frame_slots,
        )

    @property
    def left_render_product(self) -> RenderProduct:
        return self._impl.left_render_product

    @property
    def right_render_product(self) -> RenderProduct:
        return self._impl.right_render_product

    def capture(self, snapshot: ObservationSnapshot | None = None) -> StereoCameraFrame:
        return self._impl.capture(snapshot)


def capture_observation_snapshot(
    *,
    root: Any | None = None,
    simulation_time: float = 0.0,
    simulation_tick: int = 0,
    simulation_epoch: int = 0,
    environment_id: int = 0,
    has_simulation_state: bool = False,
    environment_epoch: int = 0,
) -> ObservationSnapshot:
    """Capture a single immutable ObservationSnapshot shared across cameras."""
    return _core._capture_observation_snapshot(
        root,
        float(simulation_time),
        int(simulation_tick),
        int(simulation_epoch),
        int(environment_id),
        bool(has_simulation_state),
        int(environment_epoch),
    )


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
) -> np.ndarray:
    """Capture an RGB uint8 image through a one-output CPU render product."""

    return _core._capture_rgb(
        root,
        width,
        height,
        eye,
        target,
        up,
        fov_y,
        z_near,
        z_far,
        _debug_arrows_to_core(debug_arrows),
    )


def get_raster_settings() -> RasterSettings:
    return RasterSettings(**_core._get_raster_settings())


def set_raster_settings(settings: RasterSettings) -> None:
    if not isinstance(settings, RasterSettings):
        raise TypeError("settings must be a gobot.render.RasterSettings instance")
    _core._set_raster_settings(settings.to_dict())


def _debug_arrows_to_core(debug_arrows: Sequence[DebugArrowLike] | None) -> list[dict[str, object]] | None:
    if debug_arrows is None:
        return None
    result: list[dict[str, object]] = []
    for arrow in debug_arrows:
        if isinstance(arrow, DebugArrow):
            result.append(arrow.to_dict())
        else:
            result.append(dict(arrow))
    return result


def set_debug_arrows(debug_arrows: Sequence[DebugArrowLike]) -> None:
    _core._set_debug_arrows(_debug_arrows_to_core(debug_arrows) or [])


def clear_debug_arrows() -> None:
    _core._clear_debug_arrows()


def _shutdown_headless_render_context() -> None:
    _core._shutdown_headless_render_context()


atexit.register(_shutdown_headless_render_context)


def shutdown() -> None:
    """Release owned offscreen rendering resources before shutting down GPU runtimes."""
    _shutdown_headless_render_context()


__all__ = [
    "CameraSensor",
    "StereoCameraSensor",
    "DebugArrow",
    "ObservationSnapshot",
    "RasterSettings",
    "RenderBuffer",
    "RenderFrame",
    "RenderProduct",
    "StereoCameraFrame",
    "capture_observation_snapshot",
    "capture_rgb",
    "shutdown",
    "clear_debug_arrows",
    "set_debug_arrows",
    "get_raster_settings",
    "set_raster_settings",
]
