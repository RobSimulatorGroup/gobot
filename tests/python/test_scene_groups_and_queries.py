"""Regression suite for P3-2c Python Node/AppContext groups and type queries."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import gobot
from gobot.rl.common.scene_utils import node_names_by_type


def _make_clean_project(tmp_path: Path) -> gobot.AppContext:
    gobot.app.context().set_project_path(str(tmp_path))
    ctx = gobot.app.create_context()
    ctx.set_project_path(str(tmp_path))
    ctx.clear_scene()
    return ctx


def test_node_groups_undo_redo_dual_flags_and_queries(tmp_path: Path) -> None:
    ctx = _make_clean_project(tmp_path)

    world = gobot.create_node("Node3D", "World")
    gobot.save_scene(world, "res://world.jscn")
    root = ctx.load_scene("res://world.jscn")

    robot = gobot.create_node("Robot3D", "HeroBot")
    joint = gobot.create_node("Joint3D", "HipJoint")
    light = gobot.create_node("PointLight3D", "KeyLight")
    plain = gobot.create_node("Node3D", "Helper")
    root.add_child(robot)
    robot.add_child(joint)
    root.add_child(light)
    root.add_child(plain)
    ctx.mark_scene_clean()
    assert not ctx.scene_dirty

    # 1. Runtime-only group does not dirty scene or push undo history.
    robot.add_to_group("live_tag", persistent=False)
    assert not ctx.scene_dirty
    assert robot.is_in_group("live_tag") is True
    assert robot.groups == ["live_tag"]
    assert robot.persistent_groups == []
    assert ctx.has_group("live_tag") is True
    assert ctx.groups() == ["live_tag"]

    # 2. Promoting runtime-only -> persistent routes through SceneCommandStack; Undo restores runtime-only.
    robot.add_to_group("live_tag", persistent=True)
    assert ctx.scene_dirty
    assert ctx.undo_name == "Add Group 'live_tag'"
    assert robot.persistent_groups == ["live_tag"]
    assert robot.groups == ["live_tag"]

    # Duplicate persistent add is idempotent (does not push a second undo step).
    robot.add_to_group("live_tag", persistent=True)
    assert ctx.undo_name == "Add Group 'live_tag'"

    assert ctx.undo() is True
    assert not ctx.scene_dirty
    assert robot.persistent_groups == []
    assert robot.is_in_group("live_tag") is True
    assert ctx.has_group("live_tag") is True

    assert ctx.redo() is True
    assert robot.persistent_groups == ["live_tag"]

    # 3. Dual-flag remove_from_group clears BOTH persistent and runtime flags; Undo restores persistent.
    assert robot.remove_from_group("live_tag") is True
    assert robot.is_in_group("live_tag") is False
    assert robot.groups == []
    assert robot.persistent_groups == []
    assert ctx.has_group("live_tag") is False
    assert robot.remove_from_group("live_tag") is False

    assert ctx.undo() is True
    assert robot.persistent_groups == ["live_tag"]
    assert robot.is_in_group("live_tag") is True

    # 4. Runtime-only removal does not dirty scene.
    plain.add_to_group("rt_only", persistent=False)
    ctx.mark_scene_clean()
    assert plain.remove_from_group("rt_only") is True
    assert not ctx.scene_dirty
    assert plain.is_in_group("rt_only") is False

    # 5. Pre-order DFS ordering and type queries (derived vs exact).
    robot.add_to_group("robots", persistent=True)
    joint.add_to_group("robots", persistent=True)
    assert [n.name for n in ctx.nodes_in_group("robots")] == ["HeroBot", "HipJoint"]
    assert [n.name for n in root.find_nodes_in_group("robots")] == ["HeroBot", "HipJoint"]
    assert [n.name for n in robot.find_nodes_in_group("robots")] == ["HeroBot", "HipJoint"]
    assert [n.name for n in plain.find_nodes_in_group("robots")] == []

    assert [n.name for n in ctx.nodes_by_type("Node3D", include_derived=True)] == [
        "World",
        "HeroBot",
        "HipJoint",
        "KeyLight",
        "Helper",
    ]
    assert [n.name for n in ctx.nodes_by_type("Node3D", include_derived=False)] == [
        "World",
        "Helper",
    ]
    assert [n.name for n in ctx.nodes_by_type("Light3D", include_derived=True)] == ["KeyLight"]
    assert [n.name for n in ctx.nodes_by_type("Light3D", include_derived=False)] == []
    assert [n.name for n in ctx.nodes_by_type("NonExistentType")] == []
    assert [n.name for n in root.find_nodes_by_type("Joint3D")] == ["HipJoint"]

    # 6. scene_utils.node_names_by_type uses exact type match on live nodes and supports duck-typed mocks.
    assert node_names_by_type(root, "Node3D") == ["World", "Helper"]
    assert node_names_by_type(root, "Joint3D") == ["HipJoint"]

    class _MockNode:
        def __init__(self, name: str, type_name: str, children: tuple = ()) -> None:
            self.name = name
            self.type = type_name
            self.children = children

    mock_root = _MockNode("R", "Node3D", (_MockNode("J1", "Joint3D"), _MockNode("L1", "Link3D")))
    assert node_names_by_type(mock_root, "Joint3D") == ["J1"]
    assert node_names_by_type(None, "Joint3D") == []

    # 7. Null-root safety after clear_scene(): never leaks whole-tree or crashes.
    ctx.clear_scene()
    assert ctx.root is None
    assert ctx.groups() == []
    assert ctx.has_group("robots") is False
    assert ctx.nodes_in_group("robots") == []
    assert ctx.nodes_by_type("Node") == []


def test_reflective_groups_property_and_str_bytes_guards(tmp_path: Path) -> None:
    ctx = _make_clean_project(tmp_path)
    world = gobot.create_node("Node3D", "World")
    gobot.save_scene(world, "res://world.jscn")
    root = ctx.load_scene("res://world.jscn")

    node = gobot.create_node("Node3D", "Unit")
    root.add_child(node)
    node.add_to_group("original", persistent=True)
    node.add_to_group("rt_keep", persistent=False)
    ctx.mark_scene_clean()

    # str / bytes / bytearray MUST NOT be unpacked as character/byte sequences.
    with pytest.raises(ValueError):
        node.set("groups", "robots")
    with pytest.raises(ValueError):
        node.set("groups", b"robots")
    with pytest.raises(ValueError):
        node.set("groups", bytearray(b"robots"))
    with pytest.raises(TypeError):
        node.set("groups", [b"robots"])

    # Invalid group names in list must fail without mutating state or dirtying scene.
    with pytest.raises(RuntimeError):
        node.set("groups", ["ok", " bad"])
    with pytest.raises(RuntimeError):
        node.set("groups", [""])
    with pytest.raises(ValueError):
        node.add_to_group(" bad", persistent=True)
    with pytest.raises(ValueError):
        node.add_to_group("", persistent=False)
    with pytest.raises(TypeError):
        node.add_to_group(b"robots", persistent=True)  # type: ignore[arg-type]

    assert not ctx.scene_dirty
    assert node.get("groups") == ["original"]
    assert node.persistent_groups == ["original"]
    assert node.is_in_group("rt_keep") is True

    # Valid uncanonicalized list canonicalizes, updates tree, preserves runtime group, and is undoable.
    node.set("groups", ["zeta", "alpha", "alpha"])
    assert ctx.scene_dirty
    assert node.get("groups") == ["alpha", "zeta"]
    assert node.persistent_groups == ["alpha", "zeta"]
    assert node.groups == ["alpha", "rt_keep", "zeta"]
    assert [n.name for n in ctx.nodes_in_group("alpha")] == ["Unit"]
    assert ctx.has_group("original") is False

    assert ctx.undo() is True
    assert node.get("groups") == ["original"]
    assert node.is_in_group("rt_keep") is True

    # Explicit empty list clears persistent groups while keeping runtime group intact.
    node.set("groups", [])
    assert node.get("groups") == []
    assert node.groups == ["rt_keep"]


def test_scene_instance_groups_persistence_and_detached_scene_isolation(tmp_path: Path) -> None:
    ctx = _make_clean_project(tmp_path)

    # Save prefab with persistent groups.
    prefab_root = gobot.create_node("Robot3D", "BotPrefab")
    prefab_root.add_to_group("robots", persistent=True)
    prefab_arm = gobot.create_node("Link3D", "Arm")
    prefab_arm.add_to_group("manipulator", persistent=True)
    prefab_root.add_child(prefab_arm)
    gobot.save_scene(prefab_root, "res://bot.jscn")

    # Author world scene instancing prefab.
    world_src = gobot.create_node("Node3D", "World")
    gobot.save_scene(world_src, "res://world.jscn")
    root = ctx.load_scene("res://world.jscn")
    inst = root.add_scene_instance("res://bot.jscn")
    arm = inst.find("Arm")
    assert arm is not None

    assert inst.persistent_groups == ["robots"]
    assert arm.persistent_groups == ["manipulator"]
    assert [n.name for n in ctx.nodes_in_group("manipulator")] == ["Arm"]

    # Author explicit empty override on Arm and add custom group on instance root.
    arm.set("groups", [])
    inst.add_to_group("team_a", persistent=True)
    assert arm.persistent_groups == []
    assert inst.persistent_groups == ["robots", "team_a"]
    assert ctx.has_group("manipulator") is False

    gobot.save_scene(root, "res://world_authored.jscn")
    ctx.mark_scene_clean()
    undo_before = ctx.undo_name

    # Reload as detached PyScene: queries match in-tree parity and mutations do NOT dirty active ctx!
    detached = gobot.load_scene("res://world_authored.jscn")
    det_inst = detached.root.find("BotPrefab")
    det_arm = detached.root.find("BotPrefab/Arm")
    assert det_inst is not None and det_arm is not None
    assert det_inst.persistent_groups == ["robots", "team_a"]
    assert det_arm.persistent_groups == []
    assert [n.name for n in detached.root.find_nodes_in_group("team_a")] == ["BotPrefab"]
    assert [n.name for n in detached.root.find_nodes_by_type("Link3D")] == ["Arm"]

    det_inst.add_to_group("detached_extra", persistent=True)
    assert det_inst.persistent_groups == ["detached_extra", "robots", "team_a"]
    assert det_inst.remove_from_group("team_a") is True
    assert det_inst.persistent_groups == ["detached_extra", "robots"]
    assert not ctx.scene_dirty
    assert ctx.undo_name == undo_before

    # Revert explicit empty override on ctx instance restores inherited "manipulator".
    inst.delete_property_override("Arm", "groups")
    assert arm.persistent_groups == ["manipulator"]
    assert [n.name for n in ctx.nodes_in_group("manipulator")] == ["Arm"]


def test_core_pyi_stubs_match_live_group_and_query_bindings() -> None:
    stub_path = Path(__file__).resolve().parents[2] / "python" / "gobot" / "_core.pyi"
    tree = ast.parse(stub_path.read_text(encoding="utf-8"))

    classes: dict[str, set[str]] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.ClassDef):
            members: set[str] = set()
            for item in stmt.body:
                if isinstance(item, ast.FunctionDef):
                    members.add(item.name)
                elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                    members.add(item.target.id)
            classes[stmt.name] = members

    expected_node_members = {
        "groups",
        "persistent_groups",
        "add_to_group",
        "remove_from_group",
        "is_in_group",
        "find_nodes_in_group",
        "find_nodes_by_type",
    }
    expected_ctx_members = {
        "groups",
        "has_group",
        "nodes_in_group",
        "nodes_by_type",
    }

    assert expected_node_members <= classes["Node"]
    assert expected_ctx_members <= classes["AppContext"]
    for member in expected_node_members:
        assert hasattr(gobot.Node, member), f"gobot.Node missing {member}"
    for member in expected_ctx_members:
        assert hasattr(gobot.AppContext, member), f"gobot.AppContext missing {member}"
