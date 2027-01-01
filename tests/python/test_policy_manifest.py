from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np

from gobot.rl.policy import (
    LEGACY_F32_QUANTIZED_SNAPSHOT_KEYS,
    POLICY_MANIFEST_KEY,
    PolicyManifest,
    SNAPSHOT_PRECISION_KEY,
    SUPPORTED_SNAPSHOT_PRECISIONS,
    current_build_snapshot_precision,
    policy_manifest_from_checkpoint,
    read_policy_manifest_sidecar,
    resolve_snapshot_legacy_f32_quantization,
    scene_bundle_digest,
    validate_physics_snapshot,
    validate_snapshot_precision,
    write_policy_manifest_sidecar,
)
from gobot.rl.spec import ActionSpec, ObservationSpec, SpecField


def make_specs() -> tuple[ObservationSpec, ActionSpec]:
    observation = ObservationSpec(
        version="test_obs_v1",
        fields=(SpecField("command", 3), SpecField("joint", 2)),
    )
    action = ActionSpec(
        version="test_action_v1",
        fields=(SpecField("left", 1), SpecField("right", 1)),
    )
    return observation, action


def make_manifest() -> PolicyManifest:
    observation, action = make_specs()
    return PolicyManifest(
        task_name="test_velocity",
        observation_spec=observation.metadata(),
        action_spec=action.metadata(),
        joint_names=("left", "right"),
        physics_dt=0.005,
        decimation=4,
        control={
            "mode": "position_offset",
            "default_joint_position": np.asarray([0.1, -0.1], dtype=np.float32),
            "action_scale": (0.25, 0.25),
        },
        scene_path="res://scene.jscn",
        scene_digest="sha256:test",
    )


def test_manifest_round_trip_and_runtime_validation() -> None:
    manifest = make_manifest()
    restored = PolicyManifest.from_json(manifest.to_json())
    assert restored == manifest
    assert restored.policy_dt == 0.02

    observation, action = make_specs()
    restored.validate_runtime(
        observation_spec=observation,
        action_spec=action,
        joint_names=("left", "right"),
        physics_dt=0.005,
        decimation=4,
        task_name="test_velocity",
        scene_digest="sha256:test",
    )

    try:
        restored.validate_runtime(
            observation_spec=observation,
            action_spec=action,
            joint_names=("right", "left"),
            physics_dt=0.005,
            decimation=4,
        )
    except RuntimeError as error:
        assert "joint order mismatch" in str(error)
    else:
        raise AssertionError("joint order mismatch was not rejected")


def test_checkpoint_and_sidecar_transport() -> None:
    manifest = make_manifest()
    checkpoint = {"infos": {POLICY_MANIFEST_KEY: manifest.metadata()}}
    assert policy_manifest_from_checkpoint(checkpoint) == manifest

    with tempfile.TemporaryDirectory() as temporary_directory:
        policy_path = Path(temporary_directory) / "policy.onnx"
        policy_path.touch()
        sidecar = write_policy_manifest_sidecar(policy_path, manifest)
        assert sidecar.name == "policy.onnx.manifest.json"
        assert read_policy_manifest_sidecar(policy_path) == manifest


def test_scene_bundle_digest_tracks_transitive_resources() -> None:
    with tempfile.TemporaryDirectory() as temporary_directory:
        project = Path(temporary_directory)
        asset = project / "asset.bin"
        asset.write_bytes(b"first")
        child = project / "child.jscn"
        child.write_text(
            json.dumps(
                {
                    "__EXT_RESOURCES__": [
                        {"__ID__": "asset", "__PATH__": "res://asset.bin", "__TYPE__": "Resource"}
                    ],
                    "__NODES__": [
                        {
                            "type": "Link3D",
                            "name": "base",
                            "parent": -1,
                            "properties": {
                                "mass": 1.0,
                                "source_path": "res://source.xml",
                                "visible": True,
                                "visualize_debug": True,
                            },
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        root = project / "root.jscn"
        script = project / "playback.py"
        script.write_text("COMMAND = 1\n", encoding="utf-8")
        root.write_text(
            json.dumps(
                {
                    "__EXT_RESOURCES__": [
                        {"__ID__": "child", "__PATH__": "res://child.jscn", "__TYPE__": "PackedScene"},
                        {"__ID__": "script", "__PATH__": "res://playback.py", "__TYPE__": "PythonScript"},
                    ],
                    "__NODES__": [],
                }
            ),
            encoding="utf-8",
        )

        first = scene_bundle_digest(project, "res://root.jscn")
        script.write_text("COMMAND = 2\n", encoding="utf-8")
        script_only_change = scene_bundle_digest(project, "res://root.jscn")
        child_data = json.loads(child.read_text(encoding="utf-8"))
        child_data["__NODES__"][0]["properties"].update(
            source_path="res://moved.xml",
            visible=False,
            visualize_debug=False,
        )
        child.write_text(json.dumps(child_data, indent=4), encoding="utf-8")
        editor_only_change = scene_bundle_digest(project, "res://root.jscn")
        child_data["__NODES__"][0]["properties"]["mass"] = 2.0
        child.write_text(json.dumps(child_data), encoding="utf-8")
        physics_change = scene_bundle_digest(project, "res://root.jscn")
        asset.write_bytes(b"second")
        second = scene_bundle_digest(project, "res://root.jscn")
        assert first.startswith("sha256:")
        assert first == script_only_change
        assert first == editor_only_change
        assert first != physics_change
        assert physics_change != second


def _assert_raises_value_error(fn, match: str) -> None:
    try:
        fn()
    except ValueError as error:
        assert match in str(error), f"expected {match!r} in {str(error)!r}"
    else:
        raise AssertionError(f"expected ValueError matching {match!r}")


def test_validate_physics_snapshot_whitelist_and_orientation_bounds() -> None:
    from copy import deepcopy

    assert LEGACY_F32_QUANTIZED_SNAPSHOT_KEYS == frozenset(
        {"limit_impedance", "contact_impedance", "armature", "gravity"}
    )
    assert SUPPORTED_SNAPSHOT_PRECISIONS == frozenset({"f32", "f64"})

    actual = {
        "gravity": [0.0, 0.0, -9.81],
        "stable_id": 101,
        "links": [
            {
                "name": "pelvis",
                "stable_id": 102,
                "mass": 3.813,
                "inertia_diagonal": [0.01, 0.02, 0.03],
                "inertia_off_diagonal": [0.0, 0.0, 0.0],
                "center_of_mass": [0.0, 0.0, 0.0],
                "inertia_orientation": [1.0, 0.0, 0.0, 0.0],
                "global_transform": {"matrix": [[1.0, 0.0], [0.0, 1.0]]},
                "shapes": [
                    {
                        "material": {
                            "friction": 0.6,
                            "sliding_friction": 0.6,
                            "rolling_friction": 0.0001,
                            "torsional_friction": 0.005,
                            "damping": 0.02,
                            "contact_impedance": [0.9, 0.95, 0.001, 0.5, 2.0],
                        },
                        "transform": {"position": [0.0, 0.0, 0.0]},
                    }
                ],
            }
        ],
        "joints": [
            {
                "name": "hip",
                "armature": 0.003609725,
                "damping": 2.0,
                "drive_stiffness": 100.0,
                "drive_damping": 5.0,
                "affine_actuator_control_gain": 1.0,
                "friction_loss": 0.1,
                "limit_stiffness": 0.0,
                "limit_impedance": [0.9, 0.95, 0.001, 0.5, 2.0],
            }
        ],
    }

    # Derived inertia_orientation permits <= 4 * eps_f32 rounding (matching transform).
    oriented = deepcopy(actual)
    oriented["links"][0]["inertia_orientation"][1] = 5.83e-8
    validate_physics_snapshot(oriented, actual)

    # Large / non-finite / wrong-type inertia_orientation changes are rejected.
    for bad in (1.0e-3, float("nan"), float("inf"), False, "0.0"):
        bad_orient = deepcopy(actual)
        bad_orient["links"][0]["inertia_orientation"][1] = bad
        _assert_raises_value_error(
            lambda: validate_physics_snapshot(actual, bad_orient),
            "inertia_orientation/1",
        )

    # Legacy f32 quantized expected values for the 4 audited fields.
    legacy_expected = deepcopy(actual)
    legacy_expected["gravity"][2] = float(np.float32(-9.81))
    legacy_expected["joints"][0]["armature"] = float(np.float32(0.003609725))
    legacy_expected["joints"][0]["limit_impedance"] = [
        float(np.float32(v)) for v in actual["joints"][0]["limit_impedance"]
    ]
    legacy_expected["links"][0]["shapes"][0]["material"]["contact_impedance"] = [
        float(np.float32(v))
        for v in actual["links"][0]["shapes"][0]["material"]["contact_impedance"]
    ]
    legacy_expected["links"][0]["inertia_orientation"][1] = 5.83e-8

    # Default mode (legacy_f32_quantization=False) MUST reject legacy f32 quantization.
    _assert_raises_value_error(
        lambda: validate_physics_snapshot(legacy_expected, actual),
        "gravity/2",
    )

    # Opt-in legacy_f32_quantization=True accepts exact 0-ULP f32 matches on the 4 audited fields.
    validate_physics_snapshot(legacy_expected, actual, legacy_f32_quantization=True)

    # Non-bool legacy_f32_quantization is rejected.
    try:
        validate_physics_snapshot(actual, actual, legacy_f32_quantization="f32")
    except TypeError:
        pass
    else:
        raise AssertionError("non-bool legacy_f32_quantization was not rejected")

    # 1-ULP-off float32 tampering on any of the 4 whitelisted fields is rejected.
    tampered_gravity = deepcopy(legacy_expected)
    tampered_gravity["gravity"][2] = float(
        np.nextafter(np.float32(-9.81), np.float32(0.0))
    )
    _assert_raises_value_error(
        lambda: validate_physics_snapshot(tampered_gravity, actual, legacy_f32_quantization=True),
        "gravity/2",
    )

    tampered_armature = deepcopy(legacy_expected)
    tampered_armature["joints"][0]["armature"] = float(
        np.nextafter(np.float32(0.003609725), np.float32(1.0))
    )
    _assert_raises_value_error(
        lambda: validate_physics_snapshot(tampered_armature, actual, legacy_f32_quantization=True),
        "armature",
    )

    # Float32 underflow-to-zero (expected=0.0 vs actual=1e-50) and overflow are rejected.
    underflow_actual = deepcopy(actual)
    underflow_actual["gravity"][0] = 1.0e-50
    _assert_raises_value_error(
        lambda: validate_physics_snapshot(legacy_expected, underflow_actual, legacy_f32_quantization=True),
        "gravity/0",
    )
    overflow_actual = deepcopy(actual)
    overflow_actual["gravity"][2] = 1.0e100
    _assert_raises_value_error(
        lambda: validate_physics_snapshot(legacy_expected, overflow_actual, legacy_f32_quantization=True),
        "gravity/2",
    )

    # Even in legacy_f32_quantization=True, mass, inertia, friction, gains, and all other
    # fields remain strictly exact (1e-8 perturbation that rounds to same float32 MUST fail).
    strict_perturbations = [
        ("mass", lambda s: s["links"][0].__setitem__("mass", 1.0), lambda s: s["links"][0].__setitem__("mass", 1.0 + 1.0e-8)),
        ("inertia_diagonal", lambda s: s["links"][0]["inertia_diagonal"].__setitem__(0, 1.0), lambda s: s["links"][0]["inertia_diagonal"].__setitem__(0, 1.0 + 1.0e-8)),
        ("friction", lambda s: s["links"][0]["shapes"][0]["material"].__setitem__("friction", 1.0), lambda s: s["links"][0]["shapes"][0]["material"].__setitem__("friction", 1.0 + 1.0e-8)),
        ("drive_stiffness", lambda s: s["joints"][0].__setitem__("drive_stiffness", 100.0), lambda s: s["joints"][0].__setitem__("drive_stiffness", 100.0 + 1.0e-6)),
        ("drive_damping", lambda s: s["joints"][0].__setitem__("drive_damping", 5.0), lambda s: s["joints"][0].__setitem__("drive_damping", 5.0 + 1.0e-8)),
        ("damping", lambda s: s["joints"][0].__setitem__("damping", 2.0), lambda s: s["joints"][0].__setitem__("damping", 2.0 + 1.0e-8)),
        ("affine_actuator_control_gain", lambda s: s["joints"][0].__setitem__("affine_actuator_control_gain", 1.0), lambda s: s["joints"][0].__setitem__("affine_actuator_control_gain", 1.0 + 1.0e-8)),
    ]
    for field_name, set_exp, set_act in strict_perturbations:
        exp_copy = deepcopy(legacy_expected)
        act_copy = deepcopy(actual)
        set_exp(exp_copy)
        set_act(act_copy)
        _assert_raises_value_error(
            lambda: validate_physics_snapshot(exp_copy, act_copy, legacy_f32_quantization=True),
            field_name,
        )

    # Generic validate_physics_snapshot MUST NOT silently strip stable_id.
    changed_id = deepcopy(actual)
    changed_id["stable_id"] = 999
    _assert_raises_value_error(
        lambda: validate_physics_snapshot(actual, changed_id, legacy_f32_quantization=True),
        "stable_id",
    )

    # Bool vs numeric mismatch is strictly rejected.
    bool_mismatch = deepcopy(actual)
    bool_mismatch["gravity"][0] = False
    _assert_raises_value_error(
        lambda: validate_physics_snapshot(legacy_expected, bool_mismatch, legacy_f32_quantization=True),
        "gravity/0",
    )


def test_snapshot_precision_marker_resolution_fail_closed() -> None:
    assert validate_snapshot_precision({}) is None
    assert validate_snapshot_precision({SNAPSHOT_PRECISION_KEY: "f32"}) == "f32"
    assert validate_snapshot_precision({SNAPSHOT_PRECISION_KEY: "f64"}) == "f64"

    for invalid in ("f16", "fp32", "float64", "", None, 32, 64, True):
        _assert_raises_value_error(
            lambda bad=invalid: validate_snapshot_precision({SNAPSHOT_PRECISION_KEY: bad}),
            "unsupported snapshot_precision",
        )
        _assert_raises_value_error(
            lambda bad=invalid: resolve_snapshot_legacy_f32_quantization(
                {SNAPSHOT_PRECISION_KEY: bad},
                scene_digest_verified=False,
                legacy_format_supported=False,
            ),
            "unsupported snapshot_precision",
        )

    # f64 snapshots NEVER downgrade into legacy f32 quantization.
    assert (
        resolve_snapshot_legacy_f32_quantization(
            {SNAPSHOT_PRECISION_KEY: "f64"},
            scene_digest_verified=True,
            legacy_format_supported=True,
        )
        is False
    )

    # Explicit f32 marker permits legacy quantization ONLY when scene digest is verified.
    assert (
        resolve_snapshot_legacy_f32_quantization(
            {SNAPSHOT_PRECISION_KEY: "f32"},
            scene_digest_verified=True,
            legacy_format_supported=False,
        )
        is True
    )
    assert (
        resolve_snapshot_legacy_f32_quantization(
            {SNAPSHOT_PRECISION_KEY: "f32"},
            scene_digest_verified=False,
            legacy_format_supported=True,
        )
        is False
    )

    # Absent marker requires BOTH verified scene digest AND supported legacy format.
    assert (
        resolve_snapshot_legacy_f32_quantization(
            {},
            scene_digest_verified=True,
            legacy_format_supported=True,
        )
        is True
    )
    assert (
        resolve_snapshot_legacy_f32_quantization(
            {},
            scene_digest_verified=False,
            legacy_format_supported=True,
        )
        is False
    )
    assert (
        resolve_snapshot_legacy_f32_quantization(
            {},
            scene_digest_verified=True,
            legacy_format_supported=False,
        )
        is False
    )

    import gobot

    assert current_build_snapshot_precision() == gobot.get_build_real_precision()
    assert current_build_snapshot_precision() in SUPPORTED_SNAPSHOT_PRECISIONS


def main() -> None:
    test_manifest_round_trip_and_runtime_validation()
    test_checkpoint_and_sidecar_transport()
    test_scene_bundle_digest_tracks_transitive_resources()
    test_validate_physics_snapshot_whitelist_and_orientation_bounds()
    test_snapshot_precision_marker_resolution_fail_closed()


if __name__ == "__main__":
    main()
