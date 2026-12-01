"""Generate the dual-robot SuperMimic showcase presentation scene."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import tempfile

import gobot


def _walk(root):
    yield root
    for child in root.children:
        yield from _walk(child)


def build_play_scene(
    project_dir: Path,
    *,
    source_scene: str = "res://g1_29dof_flat_scene.jscn",
    checkpoint: str = "res://assets/supermimic/policy.pt",
    library: str = "res://assets/supermimic/demo_motions",
    device: str = "auto",
) -> tuple[Path, Path]:
    """Create portable world.jscn (Policy blue vs Reference green) and play.json."""
    project_dir = Path(project_dir).resolve()
    profile = json.loads(
        (project_dir / "assets/supermimic/robot_profile.json").read_text(encoding="utf-8")
    )
    robot_name = profile["robot_name"]
    base_link = profile["base_link"]
    control_dt = float(profile["physics_dt"]) * int(profile["decimation"])

    with tempfile.TemporaryDirectory(prefix="gobot-supermimic-scene-") as tmp:
        stage = Path(tmp)
        robot_path = stage / "robot.jscn"
        context = gobot.app.create_context()
        try:
            context.set_project_path(str(project_dir))
            root = context.load_scene(source_scene)
            robot = next(
                node
                for node in _walk(root)
                if node.type_name == "Robot3D" and node.name == robot_name
            )
            snapshot = context.compile_physics_scene_snapshot()
            spec = next(entry for entry in snapshot["robots"] if entry["name"] == robot_name)
            reachable = {base_link}
            while True:
                children = {
                    joint["child_link"]
                    for joint in spec["joints"]
                    if joint["parent_link"] in reachable
                }
                if children <= reachable:
                    break
                reachable.update(children)
            link_names = [
                link["name"]
                for link in spec["links"]
                if link["name"] in reachable and link.get("role") != "virtual_root"
            ]
            gobot.save_scene(robot, str(robot_path))
        finally:
            context.clear_scene()

        model = json.loads(robot_path.read_text(encoding="utf-8"))
        # Keep mesh resources as portable res:// paths relative to project_dir.
        scene = deepcopy(model)
        scene["__EXT_RESOURCES__"].append(
            {"__ID__": "play", "__TYPE__": "PythonScript", "__PATH__": "res://play.py"}
        )
        scene["__NODES__"] = [
            {
                "type": "Node3D",
                "name": "SuperMimic",
                "parent": -1,
                "properties": {"script": "ExtResource(play)"},
            }
        ]
        for name, color in (("Policy", (0.035, 0.24, 0.8)), ("Reference", (0.025, 0.55, 0.12))):
            scene["__SUB_RESOURCES__"].append(
                {
                    "__ID__": name,
                    "__TYPE__": "PBRMaterial3D",
                    "albedo": dict(zip(("red", "green", "blue", "alpha"), (*color, 1.0))),
                    "roughness": 0.65,
                    "metallic": 0.0,
                }
            )
            start = len(scene["__NODES__"])
            nodes = deepcopy(model["__NODES__"])
            for node in nodes:
                node["parent"] = 0 if node["parent"] == -1 else start + node["parent"]
                node["properties"]["script"] = None
                if node["type"] == "Robot3D":
                    node["name"] = name
                    node["properties"]["mode"] = "Motion"
                elif node["type"] == "MeshInstance3D":
                    node["properties"]["material"] = f"SubResource({name})"
                elif node["type"] == "CollisionShape3D":
                    node["properties"]["disabled"] = True
            scene["__NODES__"].extend(nodes)

        world_path = project_dir / "world.jscn"
        world_path.write_text(json.dumps(scene, indent=2) + "\n", encoding="utf-8")

        # Add clean floor visual and re-save via Gobot serializer for canonical formatting.
        context = gobot.app.create_context()
        try:
            context.set_project_path(str(project_dir))
            root = context.load_scene("res://world.jscn")
            root.find("Policy").position = (-1.1, 0.0, 0.0)
            root.find("Reference").position = (1.1, 0.0, 0.0)
            floor = gobot.create_box_visual("Floor", (14.0, 14.0, 0.08), (0.0, 0.0, -0.04))
            floor.surface_color = (0.16, 0.19, 0.24, 1.0)
            root.add_child(floor)
            gobot.save_scene(root, str(world_path))
        finally:
            context.clear_scene()

    play_json_path = project_dir / "play.json"
    play_json_path.write_text(
        json.dumps(
            {
                "link_names": link_names,
                "control_dt": control_dt,
                "runtime": {
                    "checkpoint": checkpoint,
                    "library": library,
                    "project_path": "res://",
                    "scene": source_scene,
                    "device": device,
                    "auto_cycle": True,
                    "hold_seconds": 0.4,
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return world_path, play_json_path
