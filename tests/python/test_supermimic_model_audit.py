"""Unit and fault-injection tests for hardened SuperMimic physics model auditing."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import struct
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest

from gobot.rl.policy import scene_bundle_digest
from gobot.rl.supermimic import evaluate as supermimic_evaluate
from gobot.rl.supermimic import model_audit
from gobot.rl.supermimic.model_audit import (
    AUDIT_CHECKS_VERSION,
    AUDIT_SCHEMA_VERSION,
    MODEL_PROTOCOL,
    OFFICIAL_LEGACY_V1_ATTESTATIONS,
    REQUIRED_V2_AUDIT_FIELDS,
    TOLERANCE_POLICIES,
    audit_model,
    build_official_audit_report,
    expected_audit_fields,
    verify_checkpoint_scene_compatibility,
    verify_compiled_scene_audit,
    verify_official_scene_integrity,
    verify_reference_files,
)
from gobot.rl.supermimic.training import source_identity

ROOT = Path(__file__).resolve().parents[2]
G1_FIXTURE_XML = ROOT / "tests/fixtures/mjlab_g1.xml"

SYNTHETIC_XML = """\
<mujoco model="toy">
  <option timestep="0.005" integrator="implicitfast" solver="Newton" iterations="10" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1" contype="1" conaffinity="1"/>
    <body name="base" pos="0 0 1.0">
      <freejoint name="root_joint"/>
      <inertial pos="0 0 0" mass="5.0" diaginertia="0.1 0.1 0.1"/>
      <geom name="base_col" type="box" size="0.1 0.1 0.1" contype="1" conaffinity="1"/>
      <body name="arm" pos="0 0 0.2">
        <joint name="hinge_a" type="hinge" axis="0 1 0" range="-1.5 1.5" limited="true" damping="0.1" armature="0.02"/>
        <inertial pos="0 0 0.1" mass="1.0" diaginertia="0.01 0.01 0.01"/>
        <geom name="arm_col" type="capsule" fromto="0 0 0 0 0 0.2" size="0.03" contype="1" conaffinity="1"/>
        <body name="forearm" pos="0 0 0.2">
          <joint name="hinge_b" type="hinge" axis="0 1 0" range="-1.0 1.0" limited="true" damping="0.05" armature="0.01"/>
          <inertial pos="0 0 0.1" mass="0.8" diaginertia="0.008 0.008 0.008"/>
          <geom name="forearm_col" type="capsule" fromto="0 0 0 0 0 0.2" size="0.025" contype="1" conaffinity="1"/>
        </body>
      </body>
    </body>
  </worldbody>
  <contact>
    <exclude body1="base" body2="forearm"/>
  </contact>
  <actuator>
    <general name="act_a" joint="hinge_a" gainprm="40" biasprm="0 -40 -2" forcelimited="true" forcerange="-50 50"/>
    <general name="act_b" joint="hinge_b" gainprm="20" biasprm="0 -20 -1" forcelimited="true" forcerange="-25 25"/>
  </actuator>
</mujoco>
"""


def _artifact_from_xml(xml: str, digest_value: str = "fnv1a64:0123456789abcdef") -> dict:
    return {"content": xml, "content_digest": digest_value}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _minimal_binary_stl() -> bytes:
    """Return a valid 4-face binary STL tetrahedron accepted by MuJoCo."""
    header = b"gobot synthetic tetrahedron".ljust(80, b"\x00")
    triangles = (
        ((0.0, 0.0, -1.0), (0.0, 0.0, 0.0), (0.1, 0.0, 0.0), (0.0, 0.1, 0.0)),
        ((0.0, -1.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.1), (0.1, 0.0, 0.0)),
        ((-1.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.1, 0.0), (0.0, 0.0, 0.1)),
        ((1.0, 1.0, 1.0), (0.1, 0.0, 0.0), (0.0, 0.0, 0.1), (0.0, 0.1, 0.0)),
    )
    chunks = [header, struct.pack("<I", len(triangles))]
    for normal, v0, v1, v2 in triangles:
        chunks.append(struct.pack("<12fH", *normal, *v0, *v1, *v2, 0))
    return b"".join(chunks)


def _compile_real_g1_fixture_artifact():
    import gobot
    from examples.g1_velocity.config import g1_velocity_cfg
    from gobot.rl.locomotion.scene import configure_robot_drives

    project = ROOT / "examples/g1_velocity"
    cfg = g1_velocity_cfg(project_path=project)
    ctx = gobot.app.create_context()
    try:
        ctx.set_project_path(str(project))
        ctx.load_scene("res://g1.jscn")
        configure_robot_drives(ctx.root, cfg)
        return ctx.compile_scene_artifact(gobot.PhysicsBackendType.MuJoCoCpu)
    finally:
        ctx.clear_scene()


def _mutate_xml(xml: str, mutator) -> str:
    root = ET.fromstring(xml)
    mutator(root)
    return ET.tostring(root, encoding="unicode")


def _make_synthetic_project(tmp_path: Path, *, schema_version: int = AUDIT_SCHEMA_VERSION):
    project = tmp_path / "project"
    assets = project / "assets/supermimic"
    meshes = assets / "assets"
    meshes.mkdir(parents=True)

    stl_bytes = _minimal_binary_stl()
    (meshes / "tetra.STL").write_bytes(stl_bytes)

    world_xml = """\
<mujoco model="toy_mesh">
  <compiler meshdir="assets"/>
  <option timestep="0.005" integrator="implicitfast" solver="Newton" iterations="10" gravity="0 0 -9.81"/>
  <asset>
    <mesh name="tetra_mesh" file="tetra.STL"/>
  </asset>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1" contype="1" conaffinity="1"/>
    <body name="pelvis" pos="0 0 1.0">
      <freejoint name="root_joint"/>
      <inertial pos="0 0 0" mass="5.0" diaginertia="0.1 0.1 0.1"/>
      <geom name="pelvis_col" type="mesh" mesh="tetra_mesh" contype="1" conaffinity="1"/>
      <body name="child" pos="0 0 0.2">
        <joint name="j0" type="hinge" axis="0 1 0" range="-1.5 1.5" limited="true"/>
        <inertial pos="0 0 0.1" mass="1.0" diaginertia="0.01 0.01 0.01"/>
        <geom name="child_col" type="sphere" size="0.05" contype="1" conaffinity="1"/>
      </body>
    </body>
  </worldbody>
  <contact>
    <exclude body1="pelvis" body2="child"/>
  </contact>
  <actuator>
    <general name="act_j0" joint="j0" gainprm="40" biasprm="0 -40 -2" forcelimited="true" forcerange="-50 50"/>
  </actuator>
</mujoco>
"""
    (assets / "world.xml").write_text(world_xml, encoding="utf-8")
    (assets / "scene.xml").write_text(world_xml, encoding="utf-8")

    # Self-contained compiled XML with absolute mesh file path so from_xml_string works anywhere.
    compiled_xml = world_xml.replace(
        '<compiler meshdir="assets"/>',
        f'<compiler meshdir="{meshes.as_posix()}"/>',
    )
    artifact = _artifact_from_xml(compiled_xml, "fnv1a64:1111222233334444")

    scene_doc = {
        "__VERSION__": 1,
        "__EXT_RESOURCES__": [
            {"__ID__": "1", "__PATH__": "res://assets/supermimic/assets/tetra.STL"}
        ],
        "__NODES__": [{"name": "Root", "type": "Node3D", "properties": {"mass": 5.0}}],
    }
    (project / "g1_29dof_flat_scene.jscn").write_text(
        json.dumps(scene_doc, indent=2) + "\n", encoding="utf-8"
    )

    files = {
        "assets/tetra.STL": _sha256_bytes(stl_bytes),
        "scene.xml": _sha256_bytes((assets / "scene.xml").read_bytes()),
        "world.xml": _sha256_bytes((assets / "world.xml").read_bytes()),
    }
    profile = {
        "schema_version": 3,
        "protocol": MODEL_PROTOCOL,
        "robot_name": "",
        "base_link": "pelvis",
        "anchor_link": "pelvis",
        "joint_names": [f"j{i}" for i in range(29)],
        "tracked_links": ["pelvis"],
        "files": files,
    }
    profile_path = assets / "robot_profile.json"
    profile_path.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")

    report = build_official_audit_report(
        project,
        "res://g1_29dof_flat_scene.jscn",
        profile_path,
        artifact,
        "",
        compare_options=True,
    )
    assert report["passed"], report["failed_checks"]
    if schema_version != AUDIT_SCHEMA_VERSION:
        report["schema_version"] = schema_version
    (assets / "world_physics_audit.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return project, profile_path, artifact, compiled_xml


def test_audit_model_passes_with_unique_fields_on_real_g1_fixture():
    reference = mujoco.MjModel.from_xml_path(str(G1_FIXTURE_XML))
    artifact = _compile_real_g1_fixture_artifact()
    report = audit_model(reference, artifact, "g1_")
    assert report["passed"], report["failed_checks"]
    assert report["schema_version"] == AUDIT_SCHEMA_VERSION
    assert report["audit_checks_version"] == AUDIT_CHECKS_VERSION

    fields = [row["field"] for row in report["checks"]]
    assert len(fields) == len(set(fields)), "duplicate audit check fields detected"
    assert set(fields) == expected_audit_fields(reference, compare_options=False)
    assert report["numeric_tolerance"] == TOLERANCE_POLICIES
    for required in (
        "nq",
        "nv",
        "nu",
        "nbody",
        "njnt",
        "nexclude",
        "npair",
        "neq",
        "ntendon",
        "collision_excludes",
        "explicit_contact_pairs",
        "option/disableflags",
        "option/enableflags",
        "option/disableactuator",
        "actuator_mapping_bijection",
        "collision_count",
        "initial/ncon",
        "initial/qacc_finite",
    ):
        assert required in fields


def test_audit_model_rejects_explicit_contact_pairs_overriding_friction():
    # 1. Synthetic scene: explicit floor-to-link pair overriding friction to 0.0001.
    ref_syn = mujoco.MjModel.from_xml_string(SYNTHETIC_XML)
    assert ref_syn.npair == 0

    def add_low_friction_pair(root: ET.Element) -> None:
        contact = root.find("contact")
        if contact is None:
            contact = ET.SubElement(root, "contact")
        ET.SubElement(
            contact,
            "pair",
            {
                "geom1": "floor",
                "geom2": "forearm_col",
                "friction": "0.0001 0.0001 0.0001 0.0001 0.0001",
            },
        )

    syn_pair_xml = _mutate_xml(SYNTHETIC_XML, add_low_friction_pair)
    syn_pair_model = mujoco.MjModel.from_xml_string(syn_pair_xml)
    assert syn_pair_model.npair == 1
    assert syn_pair_model.pair_friction[0, 0] == pytest.approx(0.0001)

    for compare_options in (False, True):
        report = audit_model(
            ref_syn,
            _artifact_from_xml(syn_pair_xml),
            "",
            compare_options=compare_options,
        )
        assert not report["passed"]
        failed = {row["field"] for row in report["failed_checks"]}
        assert {"npair", "explicit_contact_pairs"} <= failed

    # Even if both reference and candidate declare npair == 1 with differing friction,
    # audit_model must fail closed rather than silently skipping pair parameter checks.
    def add_high_friction_pair(root: ET.Element) -> None:
        contact = root.find("contact")
        if contact is None:
            contact = ET.SubElement(root, "contact")
        ET.SubElement(
            contact,
            "pair",
            {
                "geom1": "floor",
                "geom2": "forearm_col",
                "friction": "0.9 0.9 0.005 0.0001 0.0001",
            },
        )

    ref_with_pair = mujoco.MjModel.from_xml_string(
        _mutate_xml(SYNTHETIC_XML, add_high_friction_pair)
    )
    assert ref_with_pair.npair == 1
    both_pair_report = audit_model(
        ref_with_pair, _artifact_from_xml(syn_pair_xml), "", compare_options=True
    )
    assert not both_pair_report["passed"]
    assert "explicit_contact_pairs" in {
        row["field"] for row in both_pair_report["failed_checks"]
    }

    # 2. Real G1 fixture + terrain plane: explicit foot-to-ground contact pair
    # overriding foot friction (0.6 -> 0.0001) must be rejected.
    def add_terrain_plane(root: ET.Element) -> None:
        wb = root.find("worldbody")
        assert wb is not None
        ET.SubElement(
            wb,
            "geom",
            {
                "name": "terrain",
                "type": "plane",
                "size": "5 5 0.1",
                "contype": "1",
                "conaffinity": "1",
            },
        )

    g1_ref_xml = _mutate_xml(G1_FIXTURE_XML.read_text(encoding="utf-8"), add_terrain_plane)
    g1_ref = mujoco.MjModel.from_xml_string(g1_ref_xml)
    artifact = _compile_real_g1_fixture_artifact()
    g1_compiled_xml = _mutate_xml(artifact["content"], add_terrain_plane)

    baseline_g1 = audit_model(
        g1_ref, _artifact_from_xml(g1_compiled_xml), "g1_", compare_options=False
    )
    assert baseline_g1["passed"], baseline_g1["failed_checks"]

    def add_foot_ground_pair(root: ET.Element) -> None:
        contact = root.find("contact")
        if contact is None:
            contact = ET.SubElement(root, "contact")
        ET.SubElement(
            contact,
            "pair",
            {
                "geom1": "g1_left_foot1_collision",
                "geom2": "terrain",
                "friction": "0.0001 0.0001 0.0001 0.0001 0.0001",
            },
        )

    g1_pair_xml = _mutate_xml(g1_compiled_xml, add_foot_ground_pair)
    g1_pair_model = mujoco.MjModel.from_xml_string(g1_pair_xml)
    assert g1_pair_model.npair == 1
    assert g1_pair_model.pair_friction[0, 0] == pytest.approx(0.0001)

    for compare_options in (False, True):
        report_g1 = audit_model(
            g1_ref,
            _artifact_from_xml(g1_pair_xml),
            "g1_",
            compare_options=compare_options,
        )
        assert not report_g1["passed"]
        failed_g1 = {row["field"] for row in report_g1["failed_checks"]}
        assert {"npair", "explicit_contact_pairs"} <= failed_g1


def test_audit_model_enforces_field_semantic_tolerances():
    base_xml = _mutate_xml(
        SYNTHETIC_XML,
        lambda root: (
            root.find(".//body[@name='forearm']/inertial").set(
                "diaginertia", "8.245e-06 7.079e-06 6.339e-06"
            ),
            root.find(".//geom[@name='forearm_col']").set(
                "friction", "0.6 0.005 0.0001"
            ),
            root.find(".//joint[@name='hinge_a']").set("damping", "0.0"),
        ),
    )
    ref = mujoco.MjModel.from_xml_string(base_xml)
    assert ref.opt.timestep == pytest.approx(0.005)
    assert ref.opt.tolerance == pytest.approx(1.0e-8)

    # Known float32 representation rounding of options must still pass.
    def apply_f32_option_rounding(root: ET.Element) -> None:
        opt = root.find("option")
        assert opt is not None
        opt.set("timestep", repr(float(np.float32(0.005))))
        opt.set("tolerance", repr(float(np.float32(1.0e-8))))
        opt.set("ls_tolerance", repr(float(np.float32(0.01))))
        opt.set("noslip_tolerance", repr(float(np.float32(1.0e-6))))
        opt.set("ccd_tolerance", repr(float(np.float32(1.0e-6))))
        opt.set("gravity", f"0 0 {float(np.float32(-9.81))!r}")

    f32_opt_report = audit_model(
        ref,
        _artifact_from_xml(_mutate_xml(base_xml, apply_f32_option_rounding)),
        "",
        compare_options=True,
    )
    assert f32_opt_report["passed"], f32_opt_report["failed_checks"]

    # Material perturbations that blanket atol=1e-5 previously masked MUST fail.
    regressions = [
        (
            "option/timestep",
            lambda r: r.find("option").set("timestep", "0.005009"),
        ),
        (
            "option/tolerance",
            lambda r: r.find("option").set("tolerance", "9e-6"),
        ),
        (
            "option/tolerance",
            lambda r: r.find("option").set("tolerance", "2e-8"),
        ),
        (
            "option/noslip_tolerance",
            lambda r: r.find("option").set("noslip_tolerance", "5e-6"),
        ),
        (
            "option/ccd_tolerance",
            lambda r: r.find("option").set("ccd_tolerance", "5e-6"),
        ),
        (
            "option/ls_tolerance",
            lambda r: r.find("option").set("ls_tolerance", "0.0101"),
        ),
        (
            "forearm/body_inertia",
            lambda r: r.find(".//body[@name='forearm']/inertial").set(
                "diaginertia", "8.245e-06 7.079e-06 1.5e-05"
            ),
        ),
        (
            "forearm_col/geom_friction",
            lambda r: r.find(".//geom[@name='forearm_col']").set(
                "friction", "0.6 0.005 0.000105"
            ),
        ),
        (
            "hinge_a/dof_damping",
            lambda r: r.find(".//joint[@name='hinge_a']").set("damping", "1e-6"),
        ),
    ]
    for expected_field, mutator in regressions:
        report = audit_model(
            ref,
            _artifact_from_xml(_mutate_xml(base_xml, mutator)),
            "",
            compare_options=True,
        )
        assert not report["passed"], f"expected {expected_field} mutation to fail"
        assert expected_field in {row["field"] for row in report["failed_checks"]}


def test_audit_model_rejects_actuator_dynamics_and_nonlinear_joint_poly_mutations():
    reference = mujoco.MjModel.from_xml_path(str(G1_FIXTURE_XML))
    artifact = _compile_real_g1_fixture_artifact()
    joint_name = "left_hip_pitch_joint"
    prefixed_joint = f"g1_{joint_name}"

    def probe_qacc(xml: str, *, qpos_offset: float, qvel_val: float, ctrl_val: float) -> float:
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, prefixed_joint)
        assert jid >= 0
        qadr = int(model.jnt_qposadr[jid])
        dadr = int(model.jnt_dofadr[jid])
        matches = np.flatnonzero(
            (model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT)
            & (model.actuator_trnid[:, 0] == jid)
        )
        assert len(matches) == 1
        aid = int(matches[0])
        data.qpos[qadr] += qpos_offset
        data.qvel[dadr] = qvel_val
        data.ctrl[aid] = ctrl_val
        mujoco.mj_forward(model, data)
        return float(data.qacc[dadr])

    def find_hip_actuator(root: ET.Element) -> ET.Element:
        for el in root.findall(".//actuator/*"):
            if el.attrib.get("joint") == prefixed_joint:
                return el
        raise AssertionError(f"missing actuator for {prefixed_joint}")

    def find_hip_joint(root: ET.Element) -> ET.Element:
        el = root.find(f".//joint[@name='{prefixed_joint}']")
        assert el is not None
        return el

    base_act_qacc = probe_qacc(
        artifact["content"], qpos_offset=0.0, qvel_val=1.0, ctrl_val=0.5
    )
    base_jnt_qacc = probe_qacc(
        artifact["content"], qpos_offset=0.5, qvel_val=1.0, ctrl_val=0.5
    )

    cases = [
        (
            "actuator_damping",
            lambda r: find_hip_actuator(r).set("damping", "10"),
            {f"{joint_name}/actuator_damping"},
            (0.0, 1.0, 0.5),
            base_act_qacc,
        ),
        (
            "actuator_dampingpoly",
            lambda r: find_hip_actuator(r).set("damping", "0 10 0"),
            {f"{joint_name}/actuator_dampingpoly"},
            (0.0, 1.0, 0.5),
            base_act_qacc,
        ),
        (
            "actuator_armature",
            lambda r: find_hip_actuator(r).set("armature", "1"),
            {f"{joint_name}/actuator_armature"},
            (0.0, 1.0, 0.5),
            base_act_qacc,
        ),
        (
            "actuator_delay_and_history",
            lambda r: (
                find_hip_actuator(r).set("delay", "0.02"),
                find_hip_actuator(r).set("nsample", "10"),
            ),
            {f"{joint_name}/actuator_delay", f"{joint_name}/actuator_history"},
            (0.0, 1.0, 0.5),
            base_act_qacc,
        ),
        (
            "joint_dof_dampingpoly",
            lambda r: find_hip_joint(r).set("damping", "0 10 0"),
            {f"{joint_name}/dof_dampingpoly"},
            (0.5, 1.0, 0.5),
            base_jnt_qacc,
        ),
        (
            "joint_stiffnesspoly",
            lambda r: find_hip_joint(r).set("stiffness", "0 10 0"),
            {f"{joint_name}/jnt_stiffnesspoly"},
            (0.5, 1.0, 0.5),
            base_jnt_qacc,
        ),
    ]

    for label, mutator, expected_failed, (dq, dqdot, u), baseline_qacc in cases:
        mutated_xml = _mutate_xml(artifact["content"], mutator)
        mutated_qacc = probe_qacc(
            mutated_xml, qpos_offset=dq, qvel_val=dqdot, ctrl_val=u
        )
        assert abs(mutated_qacc - baseline_qacc) > 10.0, (
            f"{label} did not produce expected dynamics divergence: "
            f"{baseline_qacc} vs {mutated_qacc}"
        )
        for compare_options in (False, True):
            report = audit_model(
                reference,
                _artifact_from_xml(mutated_xml),
                "g1_",
                compare_options=compare_options,
            )
            assert not report["passed"], f"{label} should fail audit"
            failed = {row["field"] for row in report["failed_checks"]}
            assert expected_failed <= failed, (
                f"{label} expected {expected_failed} in {failed}"
            )


def test_audit_model_rejects_disabled_contacts_and_flag_mutations_on_real_g1():
    reference = mujoco.MjModel.from_xml_path(str(G1_FIXTURE_XML))
    artifact = _compile_real_g1_fixture_artifact()

    def disable_contact(root: ET.Element) -> None:
        opt = root.find("option")
        if opt is None:
            opt = ET.SubElement(root, "option")
        ET.SubElement(opt, "flag", {"contact": "disable"})

    no_contact_xml = _mutate_xml(artifact["content"], disable_contact)
    no_contact_model = mujoco.MjModel.from_xml_string(no_contact_xml)
    assert no_contact_model.opt.disableflags != reference.opt.disableflags

    for compare_options in (False, True):
        report = audit_model(
            reference,
            _artifact_from_xml(no_contact_xml),
            "g1_",
            compare_options=compare_options,
        )
        assert not report["passed"]
        failed = {row["field"] for row in report["failed_checks"]}
        assert "option/disableflags" in failed

    def enable_energy(root: ET.Element) -> None:
        opt = root.find("option")
        if opt is None:
            opt = ET.SubElement(root, "option")
        ET.SubElement(opt, "flag", {"energy": "enable"})

    report_enable = audit_model(
        reference, _artifact_from_xml(_mutate_xml(artifact["content"], enable_energy)), "g1_"
    )
    assert not report_enable["passed"]
    assert "option/enableflags" in {r["field"] for r in report_enable["failed_checks"]}

    def disable_actuator_group(root: ET.Element) -> None:
        opt = root.find("option")
        if opt is None:
            opt = ET.SubElement(root, "option")
        opt.set("actuatorgroupdisable", "0")

    report_act = audit_model(
        reference,
        _artifact_from_xml(_mutate_xml(artifact["content"], disable_actuator_group)),
        "g1_",
    )
    assert not report_act["passed"]
    assert "option/disableactuator" in {r["field"] for r in report_act["failed_checks"]}


def test_audit_model_rejects_replaced_or_duplicated_collision_exclude_pair_on_real_g1():
    reference = mujoco.MjModel.from_xml_path(str(G1_FIXTURE_XML))
    artifact = _compile_real_g1_fixture_artifact()

    # Replace one excluded body pair while keeping nexclude == 4 unchanged.
    def replace_exclude(root: ET.Element) -> None:
        contact = root.find("contact")
        assert contact is not None
        excludes = contact.findall("exclude")
        assert len(excludes) == 4
        excludes[0].set("body1", "g1_pelvis")
        excludes[0].set("body2", "g1_torso_link")

    replaced_xml = _mutate_xml(artifact["content"], replace_exclude)
    replaced_model = mujoco.MjModel.from_xml_string(replaced_xml)
    assert replaced_model.nexclude == reference.nexclude == 4
    report = audit_model(reference, _artifact_from_xml(replaced_xml), "g1_")
    assert not report["passed"]
    failed = {row["field"] for row in report["failed_checks"]}
    assert "collision_excludes" in failed
    assert "nexclude" not in failed

    # Duplicate an existing pair while dropping another (nexclude still == 4).
    def duplicate_exclude(root: ET.Element) -> None:
        contact = root.find("contact")
        assert contact is not None
        excludes = contact.findall("exclude")
        excludes[0].set("body1", excludes[1].attrib["body1"])
        excludes[0].set("body2", excludes[1].attrib["body2"])

    dup_report = audit_model(
        reference,
        _artifact_from_xml(_mutate_xml(artifact["content"], duplicate_exclude)),
        "g1_",
    )
    assert not dup_report["passed"]
    assert "collision_excludes" in {r["field"] for r in dup_report["failed_checks"]}


def test_audit_model_rejects_actuator_joint_and_initial_state_mutations():
    ref = mujoco.MjModel.from_xml_string(SYNTHETIC_XML)
    baseline = audit_model(ref, _artifact_from_xml(SYNTHETIC_XML), "", compare_options=True)
    assert baseline["passed"], baseline["failed_checks"]
    fields = [r["field"] for r in baseline["checks"]]
    assert len(fields) == len(set(fields))

    # 1. Unexpected ctrlrange clamping on an actuator.
    def clamp_ctrl(root: ET.Element) -> None:
        act = root.find(".//actuator/general[@name='act_a']")
        act.set("ctrllimited", "true")
        act.set("ctrlrange", "-0.2 0.2")

    r_ctrl = audit_model(ref, _artifact_from_xml(_mutate_xml(SYNTHETIC_XML, clamp_ctrl)), "", compare_options=True)
    assert not r_ctrl["passed"]
    assert {"hinge_a/actuator_ctrllimited", "hinge_a/actuator_ctrlrange"} <= {
        r["field"] for r in r_ctrl["failed_checks"]
    }

    # 2. Both reference and candidate ctrllimited=true, but ctrlrange values differ.
    ref_clamped_xml = _mutate_xml(SYNTHETIC_XML, clamp_ctrl)
    ref_clamped = mujoco.MjModel.from_xml_string(ref_clamped_xml)

    def widen_ctrl(root: ET.Element) -> None:
        act = root.find(".//actuator/general[@name='act_a']")
        act.set("ctrlrange", "-0.5 0.5")

    r_ctrl_range = audit_model(
        ref_clamped,
        _artifact_from_xml(_mutate_xml(ref_clamped_xml, widen_ctrl)),
        "",
        compare_options=True,
    )
    assert not r_ctrl_range["passed"]
    assert "hinge_a/actuator_ctrlrange" in {r["field"] for r in r_ctrl_range["failed_checks"]}

    # 3. Joint actuatorfrcrange tighter than actuator forcerange must fail.
    def tighten_jnt_frc(root: ET.Element) -> None:
        jnt = root.find(".//joint[@name='hinge_a']")
        jnt.set("actuatorfrclimited", "true")
        jnt.set("actuatorfrcrange", "-10 10")

    r_jnt_frc = audit_model(
        ref, _artifact_from_xml(_mutate_xml(SYNTHETIC_XML, tighten_jnt_frc)), "", compare_options=True
    )
    assert not r_jnt_frc["passed"]
    assert "hinge_a/effective_actfrcrange" in {r["field"] for r in r_jnt_frc["failed_checks"]}

    # Matching joint actuatorfrcrange == actuator forcerange is physically equivalent.
    def mirror_jnt_frc(root: ET.Element) -> None:
        jnt = root.find(".//joint[@name='hinge_a']")
        jnt.set("actuatorfrclimited", "true")
        jnt.set("actuatorfrcrange", "-50 50")

    r_mirror = audit_model(
        ref, _artifact_from_xml(_mutate_xml(SYNTHETIC_XML, mirror_jnt_frc)), "", compare_options=True
    )
    assert r_mirror["passed"], r_mirror["failed_checks"]

    # 4. Swapped actuator-to-joint mapping fails gains/forcerange checks.
    def swap_actuators(root: ET.Element) -> None:
        a = root.find(".//actuator/general[@name='act_a']")
        b = root.find(".//actuator/general[@name='act_b']")
        a.set("joint", "hinge_b")
        b.set("joint", "hinge_a")

    r_swap = audit_model(
        ref, _artifact_from_xml(_mutate_xml(SYNTHETIC_XML, swap_actuators)), "", compare_options=True
    )
    assert not r_swap["passed"]
    assert "hinge_a/actuator_gainprm" in {r["field"] for r in r_swap["failed_checks"]}

    # 5. Shifted initial rest configuration qpos0 fails.
    def shift_qpos0(root: ET.Element) -> None:
        body = root.find(".//body[@name='base']")
        body.set("pos", "0 0 1.25")

    r_qpos = audit_model(
        ref, _artifact_from_xml(_mutate_xml(SYNTHETIC_XML, shift_qpos0)), "", compare_options=True
    )
    assert not r_qpos["passed"]
    assert "root_joint/qpos0" in {r["field"] for r in r_qpos["failed_checks"]}

    # 6. Collider moved to a different body fails geom body ownership.
    def move_collider(root: ET.Element) -> None:
        arm = root.find(".//body[@name='arm']")
        forearm = root.find(".//body[@name='forearm']")
        col = forearm.find("geom[@name='forearm_col']")
        forearm.remove(col)
        arm.append(col)

    r_geom_body = audit_model(
        ref, _artifact_from_xml(_mutate_xml(SYNTHETIC_XML, move_collider)), "", compare_options=True
    )
    assert not r_geom_body["passed"]
    assert "forearm_col/body" in {r["field"] for r in r_geom_body["failed_checks"]}

    # 7. Adding an equality constraint fails neq.
    def add_equality(root: ET.Element) -> None:
        eq = ET.SubElement(root, "equality")
        ET.SubElement(eq, "joint", {"joint1": "hinge_a", "joint2": "hinge_b"})

    r_eq = audit_model(
        ref, _artifact_from_xml(_mutate_xml(SYNTHETIC_XML, add_equality)), "", compare_options=True
    )
    assert not r_eq["passed"]
    assert "neq" in {r["field"] for r in r_eq["failed_checks"]}


def test_verify_reference_files_rejects_tampering_traversal_and_unlisted_mesh(tmp_path):
    project, profile_path, _, _ = _make_synthetic_project(tmp_path)
    assets = profile_path.parent
    profile = json.loads(profile_path.read_text(encoding="utf-8"))

    info = verify_reference_files(assets, profile)
    assert info["file_count"] == 3

    # Tampered STL hash fails.
    stl_path = assets / "assets/tetra.STL"
    orig_stl = stl_path.read_bytes()
    stl_path.write_bytes(orig_stl + b" ")
    with pytest.raises(ValueError, match="hash mismatch"):
        verify_reference_files(assets, profile)
    stl_path.write_bytes(orig_stl)

    # Missing file fails.
    scene_xml = assets / "scene.xml"
    orig_scene = scene_xml.read_bytes()
    scene_xml.unlink()
    with pytest.raises(ValueError, match="missing official reference file"):
        verify_reference_files(assets, profile)
    scene_xml.write_bytes(orig_scene)

    # Path traversal fails.
    bad_profile = deepcopy(profile)
    bad_profile["files"]["../escape.xml"] = "0" * 64
    with pytest.raises(ValueError, match="unsafe reference file path"):
        verify_reference_files(assets, bad_profile)

    # Symlink escaping assets directory fails.
    outside = tmp_path / "outside.xml"
    outside.write_text("<mujoco/>", encoding="utf-8")
    link = assets / "escape_link.xml"
    link.symlink_to(outside)
    sym_profile = deepcopy(profile)
    sym_profile["files"]["escape_link.xml"] = _sha256_bytes(outside.read_bytes())
    with pytest.raises(ValueError, match="escapes assets directory"):
        verify_reference_files(assets, sym_profile)
    link.unlink()

    # Mesh referenced by world.xml but omitted from profile["files"] fails.
    omitted_profile = deepcopy(profile)
    omitted_profile["files"].pop("assets/tetra.STL")
    with pytest.raises(ValueError, match="missing from robot_profile.json files manifest"):
        verify_reference_files(assets, omitted_profile)


def test_verify_reference_files_enforces_nested_mjcf_includes(tmp_path):
    # 1. Nested include chain world.xml -> a.xml -> b.xml where b.xml is unlisted.
    assets = tmp_path / "nested_flat"
    assets.mkdir()
    (assets / "b.xml").write_text(
        '<mujoco><option gravity="0 0 -1"/></mujoco>\n', encoding="utf-8"
    )
    (assets / "a.xml").write_text(
        '<mujoco><include file="b.xml"/></mujoco>\n', encoding="utf-8"
    )
    (assets / "world.xml").write_text(
        '<mujoco><include file="a.xml"/><worldbody>'
        '<body name="pelvis"><geom name="p" type="sphere" size="0.1"/></body>'
        "</worldbody></mujoco>\n",
        encoding="utf-8",
    )
    incomplete_profile = {
        "files": {
            "world.xml": _sha256_bytes((assets / "world.xml").read_bytes()),
            "a.xml": _sha256_bytes((assets / "a.xml").read_bytes()),
        }
    }
    with pytest.raises(ValueError, match="b\\.xml.*missing from robot_profile\\.json"):
        verify_reference_files(assets, incomplete_profile)

    # Registering b.xml passes, and mutating b.xml gravity (-1 -> -8) fails SHA-256.
    complete_profile = {
        "files": {
            **incomplete_profile["files"],
            "b.xml": _sha256_bytes((assets / "b.xml").read_bytes()),
        }
    }
    info = verify_reference_files(assets, complete_profile)
    assert info["file_count"] == 3
    m_before = mujoco.MjModel.from_xml_path(str(assets / "world.xml"))
    assert m_before.opt.gravity[2] == pytest.approx(-1.0)

    (assets / "b.xml").write_text(
        '<mujoco><option gravity="0 0 -8"/></mujoco>\n', encoding="utf-8"
    )
    with pytest.raises(ValueError, match="hash mismatch: b\\.xml"):
        verify_reference_files(assets, complete_profile)

    # 2. Subdirectory nested include: world.xml -> sub/a.xml -> b.xml (sub/b.xml)
    # plus <asset><include file="sub/meshes.xml"/> (<mujocoinclude><mesh .../>).
    sub_assets = tmp_path / "nested_sub"
    (sub_assets / "sub").mkdir(parents=True)
    (sub_assets / "meshes").mkdir()
    stl_bytes = _minimal_binary_stl()
    (sub_assets / "meshes/tetra.STL").write_bytes(stl_bytes)
    (sub_assets / "sub/b.xml").write_text(
        '<mujoco><option gravity="0 0 -9.81"/></mujoco>\n', encoding="utf-8"
    )
    (sub_assets / "sub/a.xml").write_text(
        '<mujoco><include file="b.xml"/></mujoco>\n', encoding="utf-8"
    )
    (sub_assets / "sub/meshes.xml").write_text(
        '<mujocoinclude><mesh name="t" file="tetra.STL"/></mujocoinclude>\n',
        encoding="utf-8",
    )
    (sub_assets / "world.xml").write_text(
        '<mujoco><compiler meshdir="meshes"/>'
        '<include file="sub/a.xml"/>'
        '<asset><include file="sub/meshes.xml"/></asset>'
        '<worldbody><body name="pelvis"><geom type="mesh" mesh="t"/></body></worldbody>'
        "</mujoco>\n",
        encoding="utf-8",
    )
    sub_files = {
        "world.xml": _sha256_bytes((sub_assets / "world.xml").read_bytes()),
        "sub/a.xml": _sha256_bytes((sub_assets / "sub/a.xml").read_bytes()),
        "sub/b.xml": _sha256_bytes((sub_assets / "sub/b.xml").read_bytes()),
        "sub/meshes.xml": _sha256_bytes((sub_assets / "sub/meshes.xml").read_bytes()),
        "meshes/tetra.STL": _sha256_bytes(stl_bytes),
    }
    assert verify_reference_files(sub_assets, {"files": sub_files})["file_count"] == 5

    for omitted_key in ("sub/b.xml", "meshes/tetra.STL"):
        partial = dict(sub_files)
        partial.pop(omitted_key)
        with pytest.raises(ValueError, match="missing from robot_profile\\.json"):
            verify_reference_files(sub_assets, {"files": partial})

    # 3. Cyclic includes, directory escape, included <compiler>, strippath, and <model> fail closed.
    cyc = tmp_path / "cyclic"
    cyc.mkdir()
    (cyc / "world.xml").write_text('<mujoco><include file="a.xml"/></mujoco>\n', encoding="utf-8")
    (cyc / "a.xml").write_text('<mujoco><include file="b.xml"/></mujoco>\n', encoding="utf-8")
    (cyc / "b.xml").write_text('<mujoco><include file="a.xml"/></mujoco>\n', encoding="utf-8")
    cyc_files = {
        name: _sha256_bytes((cyc / name).read_bytes())
        for name in ("world.xml", "a.xml", "b.xml")
    }
    with pytest.raises(ValueError, match="cyclic MJCF include"):
        verify_reference_files(cyc, {"files": cyc_files})

    esc_outside = tmp_path / "outside_inc.xml"
    esc_outside.write_text("<mujoco/>\n", encoding="utf-8")
    esc = tmp_path / "escape_inc"
    esc.mkdir()
    (esc / "world.xml").write_text('<mujoco><include file="a.xml"/></mujoco>\n', encoding="utf-8")
    (esc / "a.xml").write_text('<mujoco><include file="../outside_inc.xml"/></mujoco>\n', encoding="utf-8")
    esc_files = {
        name: _sha256_bytes((esc / name).read_bytes())
        for name in ("world.xml", "a.xml")
    }
    with pytest.raises(ValueError, match="escapes assets directory"):
        verify_reference_files(esc, {"files": esc_files})

    comp_inc = tmp_path / "compiler_in_include"
    comp_inc.mkdir()
    (comp_inc / "world.xml").write_text('<mujoco><include file="a.xml"/></mujoco>\n', encoding="utf-8")
    (comp_inc / "a.xml").write_text('<mujoco><compiler meshdir="other"/></mujoco>\n', encoding="utf-8")
    comp_files = {
        name: _sha256_bytes((comp_inc / name).read_bytes())
        for name in ("world.xml", "a.xml")
    }
    with pytest.raises(ValueError, match="unsupported <compiler> override"):
        verify_reference_files(comp_inc, {"files": comp_files})

    strip_dir = tmp_path / "strippath_test"
    strip_dir.mkdir()
    (strip_dir / "world.xml").write_text('<mujoco><compiler strippath="true"/></mujoco>\n', encoding="utf-8")
    with pytest.raises(ValueError, match="strippath='true' is not supported"):
        verify_reference_files(
            strip_dir,
            {"files": {"world.xml": _sha256_bytes((strip_dir / "world.xml").read_bytes())}},
        )

    attach_dir = tmp_path / "attach_model_test"
    attach_dir.mkdir()
    (attach_dir / "ext.xml").write_text("<mujoco/>\n", encoding="utf-8")
    (attach_dir / "world.xml").write_text(
        '<mujoco><asset><model name="m" file="ext.xml"/></asset></mujoco>\n',
        encoding="utf-8",
    )
    attach_files = {
        name: _sha256_bytes((attach_dir / name).read_bytes())
        for name in ("world.xml", "ext.xml")
    }
    with pytest.raises(ValueError, match="unsupported external <model> attachment"):
        verify_reference_files(attach_dir, {"files": attach_files})


def test_schema_v2_fast_path_still_enforces_reference_and_scene_integrity(
    tmp_path, monkeypatch
):
    project, profile_path, artifact, compiled_xml = _make_synthetic_project(tmp_path)
    assets = profile_path.parent
    audit_path = assets / "world_physics_audit.json"
    orig_audit = json.loads(audit_path.read_text(encoding="utf-8"))

    # 1. Valid Schema v2 + matching artifact_digest takes fast_path_v2 without re-running audit_model.
    called = []
    real_audit_model = model_audit.audit_model

    def spy_audit_model(*args, **kwargs):
        called.append(True)
        return real_audit_model(*args, **kwargs)

    monkeypatch.setattr(model_audit, "audit_model", spy_audit_model)
    preflight = verify_official_scene_integrity(
        project, "res://g1_29dof_flat_scene.jscn", profile_path
    )
    verif, live_report = verify_compiled_scene_audit(preflight, artifact)
    assert verif["mode"] == "fast_path_v2"
    assert verif["live_audit_ran"] is False
    assert verif["reference_file_count"] == 3
    assert live_report is None
    assert not called

    # 2. Tampering a reference STL breaks fast path BEFORE compilation.
    stl_path = assets / "assets/tetra.STL"
    orig_stl = stl_path.read_bytes()
    stl_path.write_bytes(orig_stl + b"\n")
    with pytest.raises(ValueError, match="hash mismatch"):
        verify_official_scene_integrity(
            project, "res://g1_29dof_flat_scene.jscn", profile_path
        )
    stl_path.write_bytes(orig_stl)

    # 3. Tampering the authored .jscn (1e-8) breaks fast path via scene_bundle_digest.
    jscn_path = project / "g1_29dof_flat_scene.jscn"
    orig_jscn = jscn_path.read_text(encoding="utf-8")
    edited_doc = json.loads(orig_jscn)
    edited_doc["__NODES__"][0]["properties"]["mass"] = 5.0 + 1e-8
    jscn_path.write_text(json.dumps(edited_doc), encoding="utf-8")
    with pytest.raises(ValueError, match="scene_bundle_digest"):
        verify_official_scene_integrity(
            project, "res://g1_29dof_flat_scene.jscn", profile_path
        )
    jscn_path.write_text(orig_jscn, encoding="utf-8")

    # 4. Unknown audit schema_version, outdated audit_checks_version (including R1 v2 and R2 v3),
    # truncated checks (only REQUIRED_V2_AUDIT_FIELDS or 1 deleted topology check),
    # unexpected fields, loosened numeric_tolerance, or invalid max_error fail closed.
    for mutation in (
        lambda a: a.update(schema_version=99),
        lambda a: a.update(schema_version=True),
        lambda a: a.pop("schema_version"),
        lambda a: a.update(audit_checks_version=1),
        lambda a: a.update(audit_checks_version=2),
        lambda a: a.update(audit_checks_version=3),
        lambda a: a.pop("scene_bundle_digest"),
        lambda a: a.update(reference_file_count=2),
        lambda a: a.update(checks=[{"field": "nq", "passed": True}]),
        lambda a: a.update(
            checks=[
                row for row in a["checks"] if row["field"] in REQUIRED_V2_AUDIT_FIELDS
            ]
        ),
        lambda a: a.update(
            checks=[row for row in a["checks"] if row["field"] != "pelvis/body_mass"]
        ),
        lambda a: a.update(
            checks=[row for row in a["checks"] if row["field"] != "j0/jnt_range"]
        ),
        lambda a: a.update(
            checks=[row for row in a["checks"] if row["field"] != "j0/jnt_stiffnesspoly"]
        ),
        lambda a: a.update(
            checks=[row for row in a["checks"] if row["field"] != "j0/dof_dampingpoly"]
        ),
        lambda a: a.update(
            checks=[row for row in a["checks"] if row["field"] != "j0/actuator_gainprm"]
        ),
        lambda a: a.update(
            checks=[row for row in a["checks"] if row["field"] != "j0/actuator_damping"]
        ),
        lambda a: a.update(
            checks=[row for row in a["checks"] if row["field"] != "j0/actuator_delay"]
        ),
        lambda a: a.update(
            checks=[row for row in a["checks"] if row["field"] != "j0/actuator_history"]
        ),
        lambda a: a.update(
            checks=[
                row for row in a["checks"] if row["field"] != "pelvis_col/geom_friction"
            ]
        ),
        lambda a: a["checks"].append({"field": "bogus/extra_field", "passed": True}),
        lambda a: a["checks"].append({"field": "nq", "passed": True}),
        lambda a: a.update(numeric_tolerance={"atol": 1.0e-5, "rtol": 1.0e-5}),
        lambda a: a["numeric_tolerance"]["timestep"].update(atol=1.0e-5),
        lambda a: a["checks"][0].update(max_error=-1.0),
        lambda a: a["checks"][0].update(max_error=True),
    ):
        broken = deepcopy(orig_audit)
        mutation(broken)
        audit_path.write_text(json.dumps(broken), encoding="utf-8")
        with pytest.raises(ValueError):
            verify_official_scene_integrity(
                project, "res://g1_29dof_flat_scene.jscn", profile_path
            )
    audit_path.write_text(json.dumps(orig_audit), encoding="utf-8")

    # 5. Cross-precision v2 path (different artifact_digest, same scene_bundle_digest & reference files)
    # runs live hardened audit_model and rejects physics tampering.
    other_digest_artifact = _artifact_from_xml(compiled_xml, "fnv1a64:9999888877776666")
    preflight = verify_official_scene_integrity(
        project, "res://g1_29dof_flat_scene.jscn", profile_path
    )
    verif_live, live_report = verify_compiled_scene_audit(preflight, other_digest_artifact)
    assert verif_live["mode"] == "live_reference_audit_v2"
    assert verif_live["live_audit_ran"] is True
    assert len(called) == 1
    assert live_report is not None and live_report["passed"] is True

    def disable_contact(root: ET.Element) -> None:
        opt = root.find("option")
        ET.SubElement(opt, "flag", {"contact": "disable"})

    bad_artifact = _artifact_from_xml(
        _mutate_xml(compiled_xml, disable_contact), "fnv1a64:9999888877776666"
    )
    with pytest.raises(ValueError, match="option/disableflags"):
        verify_compiled_scene_audit(preflight, bad_artifact)

    # 6. Unattested legacy v1 audit fails closed even when artifact_digest matches.
    v1_audit = deepcopy(orig_audit)
    v1_audit["schema_version"] = 1
    v1_audit.pop("scene_bundle_digest", None)
    audit_path.write_text(json.dumps(v1_audit), encoding="utf-8")
    with pytest.raises(ValueError, match="unattested legacy v1"):
        verify_official_scene_integrity(
            project, "res://g1_29dof_flat_scene.jscn", profile_path
        )


def test_verify_checkpoint_scene_compatibility_enforces_identities_and_live_audit():
    att = OFFICIAL_LEGACY_V1_ATTESTATIONS[0]
    live_calls = []

    def make_env(*, live_audit_fails: bool = False):
        def ensure_live():
            live_calls.append(True)
            if live_audit_fails:
                raise ValueError("live physical equivalence audit failed")
            return {"passed": True}

        return SimpleNamespace(
            profile_digest=att.profile_sha256,
            scene_bundle_digest=att.scene_bundle_digest,
            batch=SimpleNamespace(
                artifact=SimpleNamespace(content_digest="fnv1a64:29891f84d7b0e5b3")
            ),
            audit_verification={
                "reference_world_xml_sha256": att.reference_world_xml_sha256,
            },
            ensure_live_reference_audit=ensure_live,
        )

    env = make_env()

    # 1. Profile mismatch always rejected.
    with pytest.raises(ValueError, match="profile differs"):
        verify_checkpoint_scene_compatibility(
            {"profile": "0" * 64, "scene": "fnv1a64:29891f84d7b0e5b3"}, env
        )

    # 2. New v2 checkpoint with scene_bundle_digest works across f32/f64 compiled digests.
    res_v2 = verify_checkpoint_scene_compatibility(
        {
            "profile": att.profile_sha256,
            "scene": "fnv1a64:ad21826bfc0d08f4",
            "scene_bundle_digest": att.scene_bundle_digest,
        },
        env,
    )
    assert res_v2["mode"] == "scene_bundle_digest"

    with pytest.raises(ValueError, match="scene differs"):
        verify_checkpoint_scene_compatibility(
            {
                "profile": att.profile_sha256,
                "scene": "fnv1a64:29891f84d7b0e5b3",
                "scene_bundle_digest": "sha256:" + "f" * 64,
            },
            env,
        )

    # 3. Legacy v1 checkpoint with exact live artifact digest passes.
    res_exact = verify_checkpoint_scene_compatibility(
        {"profile": att.profile_sha256, "scene": "fnv1a64:29891f84d7b0e5b3"}, env
    )
    assert res_exact["mode"] == "exact_artifact_digest"

    # 4. Legacy v1 checkpoint with unattested scene digest fails closed.
    with pytest.raises(ValueError, match="scene differs"):
        verify_checkpoint_scene_compatibility(
            {"profile": att.profile_sha256, "scene": "different scene"}, env
        )

    # 5. Official attested legacy v1 checkpoint requires BOTH attestation AND live audit.
    live_calls.clear()
    res_legacy = verify_checkpoint_scene_compatibility(
        {"profile": att.profile_sha256, "scene": att.legacy_artifact_digest}, env
    )
    assert res_legacy["mode"] == "legacy_attested_live_audit"
    assert res_legacy["attested_release"] == att.release_id
    assert len(live_calls) == 1

    # If live audit fails, attestation alone MUST NOT allow loading.
    failing_env = make_env(live_audit_fails=True)
    with pytest.raises(ValueError, match="live physical equivalence audit failed"):
        verify_checkpoint_scene_compatibility(
            {"profile": att.profile_sha256, "scene": att.legacy_artifact_digest},
            failing_env,
        )


def test_model_audit_reexport_and_source_identity_contract():
    from examples.g1_supermimic.model_audit import audit_model as legacy_import

    assert legacy_import is audit_model
    ident = source_identity()
    assert "model_audit.py" in ident
    assert not any(name.startswith("play") for name in ident)
    eval_sources = supermimic_evaluate.shared_sources()
    assert "gobot.rl.supermimic.model_audit" in eval_sources
