from __future__ import annotations

from ._core import Robot3D


def create_cartpole_scene(
    name: str = "cartpole",
    cart_mass: float = 1.0,
    cart_size: tuple[float, float, float] = (0.35, 0.22, 0.18),
    pole_mass: float = 0.3,
    pole_length: float = 0.3,
    pole_radius: float = 0.03,
    slider_range: float = 2.4,
    slider_effort: float = 20.0,
    slider_damping: float = 1.0,
    hinge_damping: float = 0.05,
) -> Robot3D: ...


def save_cartpole_scene(path: str = "res://cartpole.jscn", **kwargs: object) -> Robot3D: ...


__all__: list[str]
