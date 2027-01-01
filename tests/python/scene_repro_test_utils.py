from __future__ import annotations

import math
from typing import Any

import numpy as np


DERIVED_TRANSFORM_TOL = 8.0 * float(np.finfo(np.float32).eps)

_EULER_ORDER_AXES: dict[str, tuple[str, str, str, bool]] = {
    # (axis0, axis1, axis2, intrinsic) matching include/gobot/core/math/geometry.hpp
    "RXYZ": ("x", "y", "z", True),
    "RYZX": ("y", "z", "x", True),
    "RZYX": ("z", "y", "x", True),
    "RXZY": ("x", "z", "y", True),
    "RXZX": ("x", "z", "x", True),
    "RYXZ": ("y", "x", "z", True),
    "SXYZ": ("x", "y", "z", False),
    "SYZX": ("y", "z", "x", False),
    "SZYX": ("z", "y", "x", False),
    "SXZY": ("x", "z", "y", False),
    "SXZX": ("x", "z", "x", False),
    "SYXZ": ("y", "x", "z", False),
}


def _axis_rotation_matrix(axis: str, angle_rad: float) -> np.ndarray:
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    if axis == "x":
        return np.array(((1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c)), dtype=np.float64)
    if axis == "y":
        return np.array(((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c)), dtype=np.float64)
    if axis == "z":
        return np.array(((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0)), dtype=np.float64)
    raise AssertionError(f"Unsupported rotation axis: {axis!r}")


def euler_degrees_to_rotation_matrix(
    degrees: list[float] | tuple[float, float, float],
    euler_order: str = "SXYZ",
) -> np.ndarray:
    if euler_order not in _EULER_ORDER_AXES:
        raise AssertionError(f"Unsupported EulerOrder {euler_order!r}")
    a0, a1, a2, intrinsic = _EULER_ORDER_AXES[euler_order]
    r0, r1, r2 = (math.radians(float(angle)) for angle in degrees)
    m0 = _axis_rotation_matrix(a0, r0)
    m1 = _axis_rotation_matrix(a1, r1)
    m2 = _axis_rotation_matrix(a2, r2)
    return (m0 @ m1 @ m2) if intrinsic else (m2 @ m1 @ m0)


def _resolve_build_precision(build_precision: str | None) -> str:
    if build_precision is None:
        import gobot

        precision = str(gobot.get_build_real_precision())
    else:
        precision = build_precision
    if precision not in ("f32", "f64"):
        raise AssertionError(
            f"Unsupported build real precision {precision!r}; expected 'f32' or 'f64'"
        )
    return precision


def _assert_finite_float(value: Any, path: str, label: str) -> float:
    if type(value) is not float:
        raise AssertionError(
            f"{path}: expected {label} to be float, got {type(value).__name__} ({value!r})"
        )
    if not math.isfinite(value):
        raise AssertionError(f"{path}: non-finite {label} float value {value!r}")
    return value


def _assert_valid_float32_quantization(value: float, path: str) -> np.float32:
    _assert_finite_float(value, path, "actual")
    with np.errstate(over="ignore", under="ignore"):
        quantized = np.float32(value)
    quantized_float = float(quantized)
    if not math.isfinite(quantized_float):
        raise AssertionError(
            f"{path}: float32 quantization overflow for value {value!r}"
        )
    if value != 0.0 and quantized_float == 0.0:
        raise AssertionError(
            f"{path}: non-zero value {value!r} underflows to 0.0 in float32"
        )
    return quantized


def _assert_f64_ordinary_float_matches(actual: Any, expected: Any, path: str) -> None:
    a = _assert_finite_float(actual, path, "actual")
    b = _assert_finite_float(expected, path, "expected")
    if a == b:
        return
    quantized = float(_assert_valid_float32_quantization(a, path))
    if quantized != b:
        raise AssertionError(
            f"{path}: f64 float mismatch (actual={a!r}, float32(actual)={quantized!r}, expected={b!r})"
        )


def _assert_vec3_matrix_data(
    actual: Any, expected: Any, path: str
) -> tuple[list[float], list[float]]:
    if type(actual) is not dict or type(expected) is not dict:
        raise AssertionError(
            f"{path}: expected matrix_data dicts, got {type(actual).__name__} vs {type(expected).__name__}"
        )
    if actual.keys() != expected.keys() or actual.keys() != {"matrix_data"}:
        raise AssertionError(
            f"{path}: unexpected matrix wrapper keys {actual.keys()!r} vs {expected.keys()!r}"
        )
    md_a = actual["matrix_data"]
    md_b = expected["matrix_data"]
    if type(md_a) is not dict or type(md_b) is not dict:
        raise AssertionError(f"{path}/matrix_data: expected dicts")
    if md_a.keys() != md_b.keys() or md_a.keys() != {"rows", "cols", "storage"}:
        raise AssertionError(
            f"{path}/matrix_data: unexpected keys {md_a.keys()!r} vs {md_b.keys()!r}"
        )
    for dim_key, expected_dim in (("rows", 3), ("cols", 1)):
        if (
            type(md_a[dim_key]) is not int
            or type(md_b[dim_key]) is not int
            or md_a[dim_key] != expected_dim
            or md_b[dim_key] != expected_dim
        ):
            raise AssertionError(
                f"{path}/matrix_data/{dim_key}: expected {expected_dim}, got {md_a[dim_key]!r} vs {md_b[dim_key]!r}"
            )
    lhs = md_a["storage"]
    rhs = md_b["storage"]
    if type(lhs) is not list or type(rhs) is not list or len(lhs) != 3 or len(rhs) != 3:
        raise AssertionError(
            f"{path}/matrix_data/storage: expected 3-element lists, got {lhs!r} vs {rhs!r}"
        )
    out_lhs = [_assert_finite_float(v, f"{path}[{i}]", "actual") for i, v in enumerate(lhs)]
    out_rhs = [_assert_finite_float(v, f"{path}[{i}]", "expected") for i, v in enumerate(rhs)]
    return out_lhs, out_rhs


def _assert_derived_scale_matches(
    actual: Any, expected: Any, path: str, *, check_f32_quantization: bool
) -> None:
    lhs, rhs = _assert_vec3_matrix_data(actual, expected, path)
    for index, (a, b) in enumerate(zip(lhs, rhs, strict=True)):
        elem_path = f"{path}[{index}]"
        if check_f32_quantization:
            _assert_valid_float32_quantization(a, elem_path)
        if (a == 0.0) != (b == 0.0) or (a != 0.0 and (a > 0.0) != (b > 0.0)):
            raise AssertionError(
                f"{elem_path}: scale sign/zero mismatch (actual={a!r}, expected={b!r})"
            )
        if not math.isclose(a, b, rel_tol=DERIVED_TRANSFORM_TOL, abs_tol=DERIVED_TRANSFORM_TOL):
            raise AssertionError(
                f"{elem_path}: scale diff exceeds {DERIVED_TRANSFORM_TOL:.3e} "
                f"(actual={a!r}, expected={b!r}, diff={abs(a - b):.3e})"
            )


def _assert_derived_rotation_matches(
    actual: Any,
    expected: Any,
    path: str,
    *,
    euler_order: str,
    check_f32_quantization: bool,
    use_matrix: bool,
) -> None:
    lhs, rhs = _assert_vec3_matrix_data(actual, expected, path)
    if check_f32_quantization:
        for index, a in enumerate(lhs):
            _assert_valid_float32_quantization(a, f"{path}[{index}]")
    if use_matrix:
        rot_a = euler_degrees_to_rotation_matrix(lhs, euler_order)
        rot_b = euler_degrees_to_rotation_matrix(rhs, euler_order)
        max_err = float(np.max(np.abs(rot_a - rot_b)))
        if not math.isfinite(max_err) or max_err > DERIVED_TRANSFORM_TOL:
            raise AssertionError(
                f"{path}: rotation matrix diff {max_err:.3e} exceeds {DERIVED_TRANSFORM_TOL:.3e} "
                f"(actual_deg={lhs!r}, expected_deg={rhs!r}, euler_order={euler_order!r})"
            )
    else:
        for index, (a, b) in enumerate(zip(lhs, rhs, strict=True)):
            if not math.isclose(
                a, b, rel_tol=DERIVED_TRANSFORM_TOL, abs_tol=DERIVED_TRANSFORM_TOL
            ):
                raise AssertionError(
                    f"{path}[{index}]: rotation_degrees diff exceeds {DERIVED_TRANSFORM_TOL:.3e} "
                    f"(actual={a!r}, expected={b!r})"
                )


def _is_urdf_derived_joint_midpoint(actual_node: dict[str, Any], value: float) -> bool:
    if actual_node.get("type") != "Joint3D":
        return False
    props = actual_node.get("properties")
    if type(props) is not dict:
        return False
    lower = props.get("lower_limit")
    upper = props.get("upper_limit")
    if (
        type(lower) is not float
        or type(upper) is not float
        or not math.isfinite(lower)
        or not math.isfinite(upper)
        or not (lower < upper)
    ):
        return False
    midpoint = (lower + upper) * 0.5
    return math.isclose(value, midpoint, rel_tol=1.0e-12, abs_tol=1.0e-12)


def _assert_derived_joint_midpoint_one_ulp_matches(
    actual_node: dict[str, Any], actual: Any, expected: Any, path: str
) -> None:
    a = _assert_finite_float(actual, path, "actual")
    b = _assert_finite_float(expected, path, "expected")
    if not _is_urdf_derived_joint_midpoint(actual_node, a):
        _assert_f64_ordinary_float_matches(a, b, path)
        return
    if a == b:
        return
    q = _assert_valid_float32_quantization(a, path)
    if (a == 0.0) != (b == 0.0) or (a != 0.0 and (a > 0.0) != (b > 0.0)):
        raise AssertionError(
            f"{path}: derived joint midpoint sign/zero mismatch (actual={a!r}, expected={b!r})"
        )
    prev_ulp = float(np.nextafter(q, np.float32(-np.inf)))
    next_ulp = float(np.nextafter(q, np.float32(np.inf)))
    if b not in (float(q), prev_ulp, next_ulp):
        raise AssertionError(
            f"{path}: derived joint midpoint differs by >1 float32 ULP "
            f"(actual={a!r}, float32(actual)={float(q)!r}, expected={b!r})"
        )


def _assert_derived_joint_state_matches(
    actual_node: dict[str, Any],
    actual: Any,
    expected: Any,
    path: str,
    *,
    allowed_node_names: frozenset[str] | None,
) -> None:
    a = _assert_finite_float(actual, path, "actual")
    b = _assert_finite_float(expected, path, "expected")
    node_name = actual_node.get("name")
    if actual_node.get("type") != "Joint3D" or (
        allowed_node_names is not None and node_name not in allowed_node_names
    ):
        _assert_f64_ordinary_float_matches(a, b, path)
        return
    if a == b:
        return
    _assert_valid_float32_quantization(a, path)
    if not math.isclose(
        a, b, rel_tol=DERIVED_TRANSFORM_TOL, abs_tol=DERIVED_TRANSFORM_TOL
    ):
        raise AssertionError(
            f"{path}: derived joint state diff exceeds {DERIVED_TRANSFORM_TOL:.3e} "
            f"(actual={a!r}, expected={b!r}, diff={abs(a - b):.3e})"
        )


def _assert_f32_derived_node_property_matches(
    key: str,
    actual: Any,
    expected: Any,
    path: str,
    *,
    euler_order: str,
    rotation_use_matrix: bool,
) -> None:
    if key == "rotation_degrees":
        _assert_derived_rotation_matches(
            actual,
            expected,
            path,
            euler_order=euler_order,
            check_f32_quantization=False,
            use_matrix=rotation_use_matrix,
        )
        return
    if key == "scale":
        _assert_derived_scale_matches(
            actual, expected, path, check_f32_quantization=False
        )
        return
    if type(actual) is dict or type(expected) is dict:
        lhs, rhs = _assert_vec3_matrix_data(actual, expected, path)
        for index, (a, b) in enumerate(zip(lhs, rhs, strict=True)):
            if not math.isclose(
                a, b, rel_tol=DERIVED_TRANSFORM_TOL, abs_tol=DERIVED_TRANSFORM_TOL
            ):
                raise AssertionError(
                    f"{path}[{index}]: f32 derived vector diff exceeds {DERIVED_TRANSFORM_TOL:.3e} "
                    f"(actual={a!r}, expected={b!r})"
                )
        return
    a = _assert_finite_float(actual, path, "actual")
    b = _assert_finite_float(expected, path, "expected")
    if not math.isclose(a, b, rel_tol=DERIVED_TRANSFORM_TOL, abs_tol=DERIVED_TRANSFORM_TOL):
        raise AssertionError(
            f"{path}: f32 derived scalar diff exceeds {DERIVED_TRANSFORM_TOL:.3e} "
            f"(actual={a!r}, expected={b!r})"
        )


def assert_authored_scene_matches(
    actual: Any,
    expected: Any,
    *,
    build_precision: str | None = None,
    f32_float_tol: float | None = None,
    f32_derived_node_properties: frozenset[str] = frozenset(),
    f32_rotation_use_matrix: bool = False,
    f64_derived_transform_properties: frozenset[str] = frozenset(
        {"scale", "rotation_degrees"}
    ),
    f64_derived_joint_midpoint_properties: frozenset[str] = frozenset(),
    f64_derived_joint_state_properties: frozenset[str] = frozenset(),
    f64_derived_joint_state_node_names: frozenset[str] | None = None,
) -> None:
    """Compare a generated .jscn document against a checked-in f32 baseline.

    - Topology, node ordering, resource paths, property sets, ints, bools, and
      strings are always checked for strict type and value equality.
    - Under f32 builds, preserves existing test semantics (strict equality by
      default, or the test's explicit f32 tolerances), while rejecting NaN/Inf
      and type mismatches.
    - Under f64 builds, ordinary floats require exact equality or exact float32
      quantization equivalence ``float(np.float32(actual)) == expected`` (with
      NaN, Inf, float32 overflow, and non-zero underflow to zero rejected).
      Only derived node ``scale`` (bounded ``8 * eps_f32``), ``rotation_degrees``
      (SO(3) matrix equivalence within ``8 * eps_f32``), opted-in URDF joint
      limit midpoint fields (at most 1 float32 ULP), and explicitly scoped
      solver-derived ``Joint3D`` state fields (bounded ``8 * eps_f32`` for
      cross-runner BLAS/SciPy IK roundoff) receive derived handling.
    """
    precision = _resolve_build_precision(build_precision)

    def compare_value(a: Any, b: Any, path: str) -> None:
        if type(a) is not type(b):
            raise AssertionError(
                f"{path}: type mismatch ({type(a).__name__} {a!r} vs {type(b).__name__} {b!r})"
            )
        if type(a) is dict:
            if a.keys() != b.keys():
                raise AssertionError(
                    f"{path}: key mismatch (extra={a.keys() - b.keys()!r}, missing={b.keys() - a.keys()!r})"
                )
            for key in a:
                compare_value(a[key], b[key], f"{path}/{key}")
        elif type(a) is list:
            if len(a) != len(b):
                raise AssertionError(
                    f"{path}: list length mismatch ({len(a)} vs {len(b)})"
                )
            for index, (lhs, rhs) in enumerate(zip(a, b, strict=True)):
                compare_value(lhs, rhs, f"{path}[{index}]")
        elif type(a) is float:
            _assert_finite_float(a, path, "actual")
            _assert_finite_float(b, path, "expected")
            if precision == "f64":
                _assert_f64_ordinary_float_matches(a, b, path)
            elif f32_float_tol is not None:
                if not math.isclose(a, b, rel_tol=f32_float_tol, abs_tol=f32_float_tol):
                    raise AssertionError(
                        f"{path}: float diff exceeds {f32_float_tol:.3e} (actual={a!r}, expected={b!r})"
                    )
            else:
                if a != b:
                    raise AssertionError(
                        f"{path}: exact float mismatch (actual={a!r}, expected={b!r})"
                    )
        else:
            if a != b:
                raise AssertionError(f"{path}: value mismatch ({a!r} != {b!r})")

    def compare_node(node_a: Any, node_b: Any, path: str) -> None:
        if type(node_a) is not dict or type(node_b) is not dict:
            compare_value(node_a, node_b, path)
            return
        if node_a.keys() != node_b.keys():
            raise AssertionError(
                f"{path}: node key mismatch (extra={node_a.keys() - node_b.keys()!r}, "
                f"missing={node_b.keys() - node_a.keys()!r})"
            )
        node_label = f"{path}({node_a.get('name', '?')})"
        for key in node_a:
            if key != "properties":
                compare_value(node_a[key], node_b[key], f"{node_label}/{key}")
                continue
            props_a = node_a["properties"]
            props_b = node_b["properties"]
            if type(props_a) is not dict or type(props_b) is not dict:
                compare_value(props_a, props_b, f"{node_label}/properties")
                continue
            if props_a.keys() != props_b.keys():
                raise AssertionError(
                    f"{node_label}/properties: key mismatch "
                    f"(extra={props_a.keys() - props_b.keys()!r}, missing={props_b.keys() - props_a.keys()!r})"
                )
            euler_order_a = props_a.get("euler_order", "SXYZ")
            euler_order_b = props_b.get("euler_order", "SXYZ")
            compare_value(euler_order_a, euler_order_b, f"{node_label}/properties/euler_order")
            if type(euler_order_a) is not str:
                raise AssertionError(
                    f"{node_label}/properties/euler_order: expected str, got {type(euler_order_a).__name__}"
                )
            for prop_key in props_a:
                prop_path = f"{node_label}/properties/{prop_key}"
                val_a = props_a[prop_key]
                val_b = props_b[prop_key]
                if precision == "f64":
                    if prop_key == "scale" and "scale" in f64_derived_transform_properties:
                        _assert_derived_scale_matches(
                            val_a, val_b, prop_path, check_f32_quantization=True
                        )
                    elif (
                        prop_key == "rotation_degrees"
                        and "rotation_degrees" in f64_derived_transform_properties
                    ):
                        _assert_derived_rotation_matches(
                            val_a,
                            val_b,
                            prop_path,
                            euler_order=euler_order_a,
                            check_f32_quantization=True,
                            use_matrix=True,
                        )
                    elif prop_key in f64_derived_joint_midpoint_properties:
                        _assert_derived_joint_midpoint_one_ulp_matches(
                            node_a, val_a, val_b, prop_path
                        )
                    elif prop_key in f64_derived_joint_state_properties:
                        _assert_derived_joint_state_matches(
                            node_a,
                            val_a,
                            val_b,
                            prop_path,
                            allowed_node_names=f64_derived_joint_state_node_names,
                        )
                    else:
                        compare_value(val_a, val_b, prop_path)
                else:
                    if prop_key in f32_derived_node_properties:
                        _assert_f32_derived_node_property_matches(
                            prop_key,
                            val_a,
                            val_b,
                            prop_path,
                            euler_order=euler_order_a,
                            rotation_use_matrix=f32_rotation_use_matrix,
                        )
                    else:
                        compare_value(val_a, val_b, prop_path)

    if type(actual) is not dict or type(expected) is not dict:
        compare_value(actual, expected, "scene")
        return
    if actual.keys() != expected.keys():
        raise AssertionError(
            f"scene: top-level key mismatch (extra={actual.keys() - expected.keys()!r}, "
            f"missing={expected.keys() - actual.keys()!r})"
        )
    for key in actual:
        if key == "__NODES__":
            nodes_a = actual["__NODES__"]
            nodes_b = expected["__NODES__"]
            if type(nodes_a) is not list or type(nodes_b) is not list:
                compare_value(nodes_a, nodes_b, "scene/__NODES__")
                continue
            if len(nodes_a) != len(nodes_b):
                raise AssertionError(
                    f"scene/__NODES__: node count mismatch ({len(nodes_a)} vs {len(nodes_b)})"
                )
            for index, (na, nb) in enumerate(zip(nodes_a, nodes_b, strict=True)):
                compare_node(na, nb, f"scene/__NODES__[{index}]")
        else:
            compare_value(actual[key], expected[key], f"scene/{key}")
