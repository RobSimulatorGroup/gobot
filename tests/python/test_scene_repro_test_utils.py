from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np

from scene_repro_test_utils import (
    DERIVED_TRANSFORM_TOL,
    assert_authored_scene_matches,
)


ROOT = Path(__file__).resolve().parents[2]
FR3_SCENE = ROOT / "examples" / "libuipc" / "fr3_brick_grasp.jscn"
ROPE_SCENE = ROOT / "examples" / "dual_arm_rope_twist" / "dual_arm_rope_twist.jscn"
CONVEYOR_SCENE = ROOT / "examples" / "conveyor_packages" / "conveyor_packages.jscn"


def _expect_fails(fn, *, label: str) -> None:
    try:
        fn()
    except AssertionError:
        return
    raise AssertionError(f"Expected AssertionError for negative control: {label}")


def _vec3(x: float, y: float, z: float) -> dict:
    return {"matrix_data": {"rows": 3, "cols": 1, "storage": [x, y, z]}}


def _make_minimal_scene(
    *,
    mass: float = 1.25,
    friction: float = 0.6,
    lower_limit: float = -3.3161,
    upper_limit: float = 0.17453,
    mrp: float = -1.570785,
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
    rotation_degrees: tuple[float, float, float] = (0.0, 0.0, 0.0),
    euler_order: str | None = None,
) -> dict:
    link_props: dict = {
        "mass": mass,
        "scale": _vec3(*scale),
        "rotation_degrees": _vec3(*rotation_degrees),
    }
    if euler_order is not None:
        link_props["euler_order"] = euler_order
    return {
        "__VERSION__": 1,
        "__EXT_RESOURCES__": [
            {"__ID__": "mat_0", "__PATH__": "res://assets/material.tres", "__TYPE__": "Material"}
        ],
        "__SUB_RESOURCES__": [
            {"__ID__": "phys_0", "__TYPE__": "PhysicsMaterial", "sliding_friction": friction}
        ],
        "__NODES__": [
            {
                "name": "root",
                "type": "Node3D",
                "parent": -1,
                "properties": {"visible": True, "collision_layer": 1},
            },
            {
                "name": "link1",
                "type": "Link3D",
                "parent": 0,
                "properties": link_props,
            },
            {
                "name": "openarm_left_joint2",
                "type": "Joint3D",
                "parent": 1,
                "properties": {
                    "lower_limit": lower_limit,
                    "upper_limit": upper_limit,
                    "motion_reference_position": mrp,
                },
            },
        ],
    }


def test_precision_contract_ordinary_floats_and_strict_types() -> None:
    expected = _make_minimal_scene(
        mass=float(np.float32(-0.9)),
        friction=float(np.float32(0.6)),
        lower_limit=float(np.float32(-3.3161)),
        upper_limit=float(np.float32(0.17453)),
        mrp=float(np.float32(-1.570785)),
    )
    actual = _make_minimal_scene(
        mass=-0.9,
        friction=0.6,
        lower_limit=-3.3161,
        upper_limit=0.17453,
        mrp=-1.570785,
    )

    # f64 accepts exact float32 quantization equivalence on ordinary floats.
    assert_authored_scene_matches(actual, expected, build_precision="f64")

    # f32 strict mode rejects non-identical ordinary floats.
    _expect_fails(
        lambda: assert_authored_scene_matches(actual, expected, build_precision="f32"),
        label="f32 strict ordinary float diff",
    )

    # f64 rejects even a 1-ULP float32 shift on an ordinary float.
    one_ulp_mass = copy.deepcopy(actual)
    one_ulp_mass["__NODES__"][1]["properties"]["mass"] = float(
        np.nextafter(np.float32(-0.9), np.float32(np.inf))
    )
    _expect_fails(
        lambda: assert_authored_scene_matches(one_ulp_mass, expected, build_precision="f64"),
        label="f64 1-ULP shift on ordinary float mass",
    )

    # Strict type checking rejects bool-vs-int and int-vs-float in both precisions.
    for precision in ("f32", "f64"):
        bool_as_int = copy.deepcopy(expected)
        bool_as_int["__NODES__"][0]["properties"]["visible"] = 1
        _expect_fails(
            lambda s=bool_as_int, p=precision: assert_authored_scene_matches(
                s, expected, build_precision=p
            ),
            label=f"{precision} bool vs int",
        )

        int_as_float = copy.deepcopy(expected)
        int_as_float["__NODES__"][0]["properties"]["collision_layer"] = 1.0
        _expect_fails(
            lambda s=int_as_float, p=precision: assert_authored_scene_matches(
                s, expected, build_precision=p
            ),
            label=f"{precision} int vs float",
        )

    # Unknown build precision fails closed.
    _expect_fails(
        lambda: assert_authored_scene_matches(expected, expected, build_precision="f16"),
        label="unknown build precision",
    )


def test_non_finite_overflow_and_underflow_are_rejected() -> None:
    base = _make_minimal_scene()
    for bad in (float("nan"), float("inf"), float("-inf")):
        for precision in ("f32", "f64"):
            bad_actual = copy.deepcopy(base)
            bad_actual["__NODES__"][1]["properties"]["mass"] = bad
            _expect_fails(
                lambda s=bad_actual, p=precision: assert_authored_scene_matches(
                    s, base, build_precision=p
                ),
                label=f"{precision} actual={bad}",
            )
            bad_expected = copy.deepcopy(base)
            bad_expected["__NODES__"][1]["properties"]["mass"] = bad
            _expect_fails(
                lambda s=bad_expected, p=precision: assert_authored_scene_matches(
                    base, s, build_precision=p
                ),
                label=f"{precision} expected={bad}",
            )

    # Quantization overflow (double finite -> float32 inf) is rejected.
    overflow_actual = copy.deepcopy(base)
    overflow_expected = copy.deepcopy(base)
    overflow_actual["__NODES__"][1]["properties"]["mass"] = 1.0e40
    overflow_expected["__NODES__"][1]["properties"]["mass"] = float(
        np.finfo(np.float32).max
    )
    _expect_fails(
        lambda: assert_authored_scene_matches(
            overflow_actual, overflow_expected, build_precision="f64"
        ),
        label="f64 quantization overflow",
    )

    # Non-zero double that underflows to 0.0 in float32 is rejected even against 0.0.
    underflow_actual = copy.deepcopy(base)
    underflow_expected = copy.deepcopy(base)
    underflow_actual["__NODES__"][1]["properties"]["mass"] = 1.0e-50
    underflow_expected["__NODES__"][1]["properties"]["mass"] = 0.0
    _expect_fails(
        lambda: assert_authored_scene_matches(
            underflow_actual, underflow_expected, build_precision="f64"
        ),
        label="f64 non-zero underflow to zero",
    )


def test_derived_scale_rotation_and_joint_midpoint_rules() -> None:
    expected = _make_minimal_scene(
        scale=(1.0, 1.0, 1.0),
        rotation_degrees=(0.0, 90.0, 0.0),
        lower_limit=float(np.float32(-3.3161)),
        upper_limit=float(np.float32(0.17453)),
        mrp=-1.5707849264144897,
    )

    # Scale within 8 * eps_f32 and gimbal-lock equivalent SXYZ rotation (35, 90, 35)
    # plus exact 1-ULP URDF midpoint motion_reference_position are accepted in f64
    # when opted in.
    actual = _make_minimal_scene(
        scale=(1.0 + 2.0 * float(np.finfo(np.float32).eps), 1.0, 1.0),
        rotation_degrees=(35.0, 90.0, 35.0),
        lower_limit=-3.3161,
        upper_limit=0.17453,
        mrp=-1.570785,
    )
    assert_authored_scene_matches(
        actual,
        expected,
        build_precision="f64",
        f64_derived_joint_midpoint_properties=frozenset({"motion_reference_position"}),
    )

    # Mirror right-arm midpoint (+1.570785 vs +1.5707849264144897) also passes.
    right_expected = _make_minimal_scene(
        lower_limit=float(np.float32(-0.17453)),
        upper_limit=float(np.float32(3.3161)),
        mrp=1.5707849264144897,
    )
    right_actual = _make_minimal_scene(
        lower_limit=-0.17453,
        upper_limit=3.3161,
        mrp=1.570785,
    )
    assert_authored_scene_matches(
        right_actual,
        right_expected,
        build_precision="f64",
        f64_derived_joint_midpoint_properties=frozenset({"motion_reference_position"}),
    )

    # Without explicit opt-in, even 1-ULP motion_reference_position is rejected.
    _expect_fails(
        lambda: assert_authored_scene_matches(actual, expected, build_precision="f64"),
        label="unopted motion_reference_position 1-ULP",
    )

    # 2-ULP drift on URDF midpoint is rejected even when opted in.
    two_ulp_expected = copy.deepcopy(expected)
    q_mrp = np.float32(-1.570785)
    two_ulp_expected["__NODES__"][2]["properties"]["motion_reference_position"] = float(
        np.nextafter(np.nextafter(q_mrp, np.float32(np.inf)), np.float32(np.inf))
    )
    _expect_fails(
        lambda: assert_authored_scene_matches(
            actual,
            two_ulp_expected,
            build_precision="f64",
            f64_derived_joint_midpoint_properties=frozenset({"motion_reference_position"}),
        ),
        label="2-ULP drift on URDF midpoint",
    )

    # Non-midpoint authored motion_reference_position does NOT get 1-ULP leeway.
    authored_actual = _make_minimal_scene(
        lower_limit=-3.3161,
        upper_limit=0.17453,
        mrp=-0.5,
    )
    authored_expected = _make_minimal_scene(
        lower_limit=float(np.float32(-3.3161)),
        upper_limit=float(np.float32(0.17453)),
        mrp=float(np.nextafter(np.float32(-0.5), np.float32(np.inf))),
    )
    _expect_fails(
        lambda: assert_authored_scene_matches(
            authored_actual,
            authored_expected,
            build_precision="f64",
            f64_derived_joint_midpoint_properties=frozenset({"motion_reference_position"}),
        ),
        label="1-ULP shift on authored non-midpoint motion_reference_position",
    )

    # Scale drift beyond 8 * eps_f32 and sign flip are rejected.
    bad_scale = copy.deepcopy(actual)
    bad_scale["__NODES__"][1]["properties"]["scale"] = _vec3(
        1.0 + 2.0 * DERIVED_TRANSFORM_TOL, 1.0, 1.0
    )
    _expect_fails(
        lambda: assert_authored_scene_matches(
            bad_scale,
            expected,
            build_precision="f64",
            f64_derived_joint_midpoint_properties=frozenset({"motion_reference_position"}),
        ),
        label="scale beyond 8*eps_f32",
    )

    flipped_scale = copy.deepcopy(actual)
    flipped_scale["__NODES__"][1]["properties"]["scale"] = _vec3(-1.0, 1.0, 1.0)
    _expect_fails(
        lambda: assert_authored_scene_matches(
            flipped_scale,
            expected,
            build_precision="f64",
            f64_derived_joint_midpoint_properties=frozenset({"motion_reference_position"}),
        ),
        label="scale sign flip",
    )

    # Genuine rotation drift (0.001 deg) is rejected by SO(3) matrix comparison.
    bad_rot = copy.deepcopy(actual)
    bad_rot["__NODES__"][1]["properties"]["rotation_degrees"] = _vec3(35.0, 90.0, 35.001)
    _expect_fails(
        lambda: assert_authored_scene_matches(
            bad_rot,
            expected,
            build_precision="f64",
            f64_derived_joint_midpoint_properties=frozenset({"motion_reference_position"}),
        ),
        label="0.001 deg rotation drift",
    )

    # Mismatched EulerOrder is rejected even if angles match.
    order_a = _make_minimal_scene(rotation_degrees=(10.0, 20.0, 30.0), euler_order="SXYZ")
    order_b = _make_minimal_scene(rotation_degrees=(10.0, 20.0, 30.0), euler_order="RZYX")
    _expect_fails(
        lambda: assert_authored_scene_matches(order_a, order_b, build_precision="f64"),
        label="mismatched euler_order",
    )


def test_real_checked_in_scenes_reject_physics_and_topology_tampering() -> None:
    # 1. Mass tampering on fr3_brick_grasp.jscn
    fr3_base = json.loads(FR3_SCENE.read_text(encoding="utf-8"))
    fr3_mass_tampered = copy.deepcopy(fr3_base)
    link_node = next(
        n
        for n in fr3_mass_tampered["__NODES__"]
        if n["type"] == "Link3D" and "mass" in n.get("properties", {})
    )
    link_node["properties"]["mass"] = float(link_node["properties"]["mass"]) + 1.0e-3
    for precision in ("f32", "f64"):
        _expect_fails(
            lambda p=precision: assert_authored_scene_matches(
                fr3_mass_tampered,
                fr3_base,
                build_precision=p,
                f32_float_tol=1.0e-7,
            ),
            label=f"fr3 mass tamper ({precision})",
        )

    # 2. Friction tampering on dual_arm_rope_twist.jscn
    rope_base = json.loads(ROPE_SCENE.read_text(encoding="utf-8"))
    rope_friction_tampered = copy.deepcopy(rope_base)
    phys_mat = next(
        r
        for r in rope_friction_tampered["__SUB_RESOURCES__"]
        if "sliding_friction" in r
    )
    phys_mat["sliding_friction"] = float(phys_mat["sliding_friction"]) + 0.05
    for precision in ("f32", "f64"):
        _expect_fails(
            lambda p=precision: assert_authored_scene_matches(
                rope_friction_tampered,
                rope_base,
                build_precision=p,
                f32_derived_node_properties=frozenset({"scale", "rotation_degrees"}),
            ),
            label=f"rope friction tamper ({precision})",
        )

    # 3. Joint limit tampering & topology tampering on conveyor_packages.jscn
    conveyor_base = json.loads(CONVEYOR_SCENE.read_text(encoding="utf-8"))

    conveyor_limit_tampered = copy.deepcopy(conveyor_base)
    joint_node = next(
        n
        for n in conveyor_limit_tampered["__NODES__"]
        if n["name"] == "openarm_left_joint2"
    )
    joint_node["properties"]["lower_limit"] = (
        float(joint_node["properties"]["lower_limit"]) - 1.0e-4
    )
    for precision in ("f32", "f64"):
        _expect_fails(
            lambda p=precision: assert_authored_scene_matches(
                conveyor_limit_tampered,
                conveyor_base,
                build_precision=p,
                f32_derived_node_properties=frozenset(
                    {"position", "rotation_degrees", "scale", "initial_position", "joint_position"}
                ),
                f32_rotation_use_matrix=True,
                f64_derived_joint_midpoint_properties=frozenset({"motion_reference_position"}),
            ),
            label=f"conveyor joint limit tamper ({precision})",
        )

    # Topology tamper: reparent a node, drop a node, and alter an external resource path.
    conveyor_parent_tampered = copy.deepcopy(conveyor_base)
    child_node = next(n for n in conveyor_parent_tampered["__NODES__"] if n["parent"] > 0)
    child_node["parent"] = 0

    conveyor_missing_node = copy.deepcopy(conveyor_base)
    conveyor_missing_node["__NODES__"].pop()

    conveyor_ext_tampered = copy.deepcopy(conveyor_base)
    conveyor_ext_tampered["__EXT_RESOURCES__"][0]["__PATH__"] += ".tampered"

    for label, mutated in (
        ("reparent", conveyor_parent_tampered),
        ("missing_node", conveyor_missing_node),
        ("ext_resource_path", conveyor_ext_tampered),
    ):
        for precision in ("f32", "f64"):
            _expect_fails(
                lambda m=mutated, p=precision: assert_authored_scene_matches(
                    m,
                    conveyor_base,
                    build_precision=p,
                    f32_derived_node_properties=frozenset(
                        {"position", "rotation_degrees", "scale", "initial_position", "joint_position"}
                    ),
                    f32_rotation_use_matrix=True,
                    f64_derived_joint_midpoint_properties=frozenset(
                        {"motion_reference_position"}
                    ),
                ),
                label=f"conveyor topology tamper {label} ({precision})",
            )


def test_derived_joint_state_opt_in_is_strictly_scoped() -> None:
    expected = _make_minimal_scene()
    expected["__NODES__"].append(
        {
            "name": "openarm_left_joint6",
            "type": "Joint3D",
            "parent": 1,
            "properties": {
                "initial_position": -0.018419338390231133,
                "joint_position": -0.018419338390231133,
            },
        }
    )
    expected["__NODES__"].append(
        {
            "name": "left_index_MCP_FE",
            "type": "Joint3D",
            "parent": 1,
            "properties": {
                "initial_position": 0.25,
                "joint_position": 0.25,
            },
        }
    )
    expected["__NODES__"][1]["properties"]["initial_position"] = -0.018419338390231133

    # Positive: cross-runner SciPy/BLAS IK shift (~5.17e-9 rad) on opted-in arm Joint3D passes.
    arm_shifted = copy.deepcopy(expected)
    arm_shifted["__NODES__"][3]["properties"]["initial_position"] = -0.0184193332201008
    arm_shifted["__NODES__"][3]["properties"]["joint_position"] = -0.0184193332201008
    assert_authored_scene_matches(
        arm_shifted,
        expected,
        build_precision="f64",
        f64_derived_joint_state_properties=frozenset({"initial_position", "joint_position"}),
        f64_derived_joint_state_node_names=frozenset({"openarm_left_joint6"}),
    )

    # Negative 1: same shift fails without explicit opt-in.
    _expect_fails(
        lambda: assert_authored_scene_matches(arm_shifted, expected, build_precision="f64"),
        label="unopted IK joint_state shift",
    )

    # Negative 2: same shift on a non-whitelisted Joint3D (e.g. finger joint) fails.
    finger_shifted = copy.deepcopy(expected)
    finger_shifted["__NODES__"][4]["properties"]["initial_position"] = 0.25 + 5.0e-7
    _expect_fails(
        lambda: assert_authored_scene_matches(
            finger_shifted,
            expected,
            build_precision="f64",
            f64_derived_joint_state_properties=frozenset({"initial_position", "joint_position"}),
            f64_derived_joint_state_node_names=frozenset({"openarm_left_joint6"}),
        ),
        label="non-whitelisted finger joint shift",
    )

    # Negative 3: shift on a non-Joint3D node fails even if property name matches.
    link_shifted = copy.deepcopy(expected)
    link_shifted["__NODES__"][1]["properties"]["initial_position"] = -0.0184193332201008
    _expect_fails(
        lambda: assert_authored_scene_matches(
            link_shifted,
            expected,
            build_precision="f64",
            f64_derived_joint_state_properties=frozenset({"initial_position"}),
            f64_derived_joint_state_node_names=frozenset({"link1", "openarm_left_joint6"}),
        ),
        label="non-Joint3D node with initial_position shift",
    )

    # Negative 4: drift exceeding 8 * eps_f32 on opted-in arm Joint3D fails.
    too_far = copy.deepcopy(expected)
    too_far["__NODES__"][3]["properties"]["initial_position"] = (
        -0.018419338390231133 + 10.0 * DERIVED_TRANSFORM_TOL
    )
    _expect_fails(
        lambda: assert_authored_scene_matches(
            too_far,
            expected,
            build_precision="f64",
            f64_derived_joint_state_properties=frozenset({"initial_position", "joint_position"}),
            f64_derived_joint_state_node_names=frozenset({"openarm_left_joint6"}),
        ),
        label="IK joint_state drift exceeding bound",
    )

    # Negative 5: NaN, Inf, and non-zero float32 underflow fail even when opted in.
    for bad in (float("nan"), float("inf"), 1.0e-50):
        bad_scene = copy.deepcopy(expected)
        bad_scene["__NODES__"][3]["properties"]["initial_position"] = bad
        _expect_fails(
            lambda s=bad_scene: assert_authored_scene_matches(
                s,
                expected,
                build_precision="f64",
                f64_derived_joint_state_properties=frozenset({"initial_position"}),
                f64_derived_joint_state_node_names=frozenset({"openarm_left_joint6"}),
            ),
            label=f"IK joint_state invalid value {bad!r}",
        )


def main() -> int:
    test_precision_contract_ordinary_floats_and_strict_types()
    test_non_finite_overflow_and_underflow_are_rejected()
    test_derived_scale_rotation_and_joint_midpoint_rules()
    test_derived_joint_state_opt_in_is_strictly_scoped()
    test_real_checked_in_scenes_reject_physics_and_topology_tampering()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
