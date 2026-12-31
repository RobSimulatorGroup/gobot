"""Hardened physics model audit and official scene/checkpoint compatibility checks.

Scoped to physical compatibility verification of official G1 SuperMimic models
against pinned reference exports rather than general arbitrary-MuJoCo equivalence.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path, PurePosixPath
from typing import Any, Mapping
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from gobot.rl.policy import scene_bundle_digest
from .motion import digest

MODEL_PROTOCOL = "gobot_supermimic_official_model_v1"
LEGACY_AUDIT_SCHEMA_VERSION = 1
AUDIT_SCHEMA_VERSION = 2
AUDIT_CHECKS_VERSION = 4
SUPPORTED_AUDIT_SCHEMA_VERSIONS = frozenset(
    {LEGACY_AUDIT_SCHEMA_VERSION, AUDIT_SCHEMA_VERSION}
)

# Field-semantic numeric tolerance tiers anchored to the reference model values.
# Keeps float32 scene representation and 6-significant-digit MJCF export compatible
# without masking timestep, solver-tolerance, inertia, or friction regressions.
TOLERANCE_POLICIES: dict[str, dict[str, float]] = {
    "exact": {"atol": 0.0, "rtol": 0.0},
    "timestep": {"atol": 1.0e-12, "rtol": 1.0e-6},
    "solver_tolerance": {"atol": 1.0e-15, "rtol": 1.0e-6},
    "option_scalar": {"atol": 1.0e-12, "rtol": 1.0e-6},
    "physical_param": {"atol": 1.0e-12, "rtol": 1.0e-5},
    "geometry_and_pose": {"atol": 1.0e-5, "rtol": 1.0e-5},
    "initial_dynamics": {"atol": 1.0e-5, "rtol": 1.0e-5},
}

_TOPOLOGY_COUNT_FIELDS = (
    "nq",
    "nv",
    "nu",
    "nbody",
    "njnt",
    "nexclude",
    "npair",
    "neq",
    "ntendon",
)
_ALWAYS_OPTION_EXACT_FIELDS = ("disableflags", "enableflags", "disableactuator")
_OPTION_EXACT_FIELDS = (
    "integrator",
    "cone",
    "solver",
    "jacobian",
    "iterations",
    "ls_iterations",
    "noslip_iterations",
    "ccd_iterations",
)
_OPTION_TOLERANCE_FIELDS = (
    "tolerance",
    "ls_tolerance",
    "noslip_tolerance",
    "ccd_tolerance",
)
_OPTION_SCALAR_FIELDS = (
    "gravity",
    "wind",
    "magnetic",
    "density",
    "viscosity",
    "impratio",
    "o_margin",
    "o_solref",
    "o_solimp",
    "o_friction",
)
_BODY_PHYSICAL_FIELDS = ("body_mass", "body_inertia", "body_gravcomp")
_BODY_GEOMETRY_FIELDS = ("body_ipos",)
_BODY_EXACT_FIELDS = ("body_jntnum", "body_dofnum")
_BODY_POSE_FIELDS = ("xpos", "xmat", "ximat")
_JOINT_EXACT_FIELDS = ("jnt_type", "jnt_limited")
_JOINT_GEOMETRY_FIELDS = ("jnt_axis", "jnt_pos")
_JOINT_PHYSICAL_FIELDS = (
    "jnt_range",
    "jnt_stiffness",
    "jnt_stiffnesspoly",
    "jnt_margin",
    "jnt_solref",
    "jnt_solimp",
    "jnt_actgravcomp",
)
_JOINT_QPOS_FIELDS = ("qpos0", "qpos_spring")
_DOF_PHYSICAL_FIELDS = (
    "dof_armature",
    "dof_damping",
    "dof_dampingpoly",
    "dof_frictionloss",
    "dof_solref",
    "dof_solimp",
)
_ACTUATOR_EXACT_FIELDS = (
    "actuator_trntype",
    "actuator_dyntype",
    "actuator_gaintype",
    "actuator_biastype",
    "actuator_ctrllimited",
    "actuator_forcelimited",
    "actuator_actlimited",
    "actuator_actnum",
    "actuator_actearly",
    "actuator_history",
)
_ACTUATOR_PHYSICAL_FIELDS = (
    "actuator_dynprm",
    "actuator_gainprm",
    "actuator_biasprm",
    "actuator_gear",
    "actuator_forcerange",
    "actuator_damping",
    "actuator_dampingpoly",
    "actuator_armature",
    "actuator_delay",
)
_GEOM_EXACT_FIELDS = (
    "geom_type",
    "geom_contype",
    "geom_conaffinity",
    "geom_condim",
    "geom_priority",
)
_GEOM_PHYSICAL_FIELDS = (
    "geom_friction",
    "geom_solref",
    "geom_solimp",
    "geom_margin",
    "geom_gap",
    "geom_solmix",
)

REQUIRED_V2_AUDIT_FIELDS = frozenset(
    {
        *_TOPOLOGY_COUNT_FIELDS,
        "collision_excludes",
        "explicit_contact_pairs",
        "collision_count",
        "actuator_mapping_bijection",
        *(f"option/{name}" for name in _ALWAYS_OPTION_EXACT_FIELDS),
        *(f"option/{name}" for name in _OPTION_EXACT_FIELDS),
        "option/timestep",
        *(f"option/{name}" for name in _OPTION_TOLERANCE_FIELDS),
        *(f"option/{name}" for name in _OPTION_SCALAR_FIELDS),
        "initial/ncon",
        "initial/qacc_finite",
    }
)


@dataclass(frozen=True)
class OfficialLegacyAuditAttestation:
    """Pinned identity for an unmodified official release shipped with Audit Schema v1."""

    release_id: str
    profile_sha256: str
    audit_sha256: str
    legacy_artifact_digest: str
    reference_world_xml_sha256: str
    scene_bundle_digest: str


# Official releases shipped before Audit Schema v2. Attestation NEVER bypasses
# physics verification: every attested legacy v1 scene/checkpoint must also pass
# full reference-file SHA-256 verification and the hardened live MuJoCo audit.
OFFICIAL_LEGACY_V1_ATTESTATIONS: tuple[OfficialLegacyAuditAttestation, ...] = (
    OfficialLegacyAuditAttestation(
        release_id="g1-supermimic-assets-v2",
        profile_sha256="037c453dbdd83541bddaf654cd6b929014a9c73fc2b6c797f113b4e983b9645b",
        audit_sha256="ba5f60b5a51090b0784a8cd3cea17d53627774df94c629e89d4db94f14613bea",
        legacy_artifact_digest="fnv1a64:e8762beadb2a7331",
        reference_world_xml_sha256="8ac4c089ccd20d23785bb95d427e42286e3ea6e240535454729df62812443cd8",
        scene_bundle_digest="sha256:ed8611ed7968c2d038789fdbf9ae673853d05909b72e092b4d1dab7ddea20cfa",
    ),
)

_HEX_DIGITS = frozenset("0123456789abcdef")


def _is_strict_int(value: Any) -> bool:
    return type(value) is int


def _is_nonneg_finite_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value >= 0.0


def _is_sha256_hex(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(ch in _HEX_DIGITS for ch in value)
    )


def _extract_artifact_xml_and_digest(artifact: Any) -> tuple[str, str]:
    if isinstance(artifact, Mapping):
        xml = artifact.get("content")
        content_digest = artifact.get("content_digest")
    else:
        xml = getattr(artifact, "content", None)
        content_digest = getattr(artifact, "content_digest", None)
    if not isinstance(xml, str) or not xml:
        raise ValueError("compiled scene artifact is missing XML content")
    if not isinstance(content_digest, str) or not content_digest:
        raise ValueError("compiled scene artifact is missing content_digest")
    return xml, content_digest


def _body_name_without_prefix(model: mujoco.MjModel, body_id: int, prefix: str) -> str:
    if body_id < 0 or body_id >= model.nbody:
        raise ValueError(f"invalid MuJoCo body id: {body_id}")
    name = model.body(body_id).name
    if body_id != 0 and prefix and name.startswith(prefix):
        return name.removeprefix(prefix)
    return name


def _excluded_body_pairs(
    model: mujoco.MjModel, prefix: str
) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for idx in range(model.nexclude):
        signature = int(model.exclude_signature[idx])
        body1 = signature >> 16
        body2 = signature & 0xFFFF
        name1 = _body_name_without_prefix(model, body1, prefix)
        name2 = _body_name_without_prefix(model, body2, prefix)
        pairs.append((name1, name2) if name1 <= name2 else (name2, name1))
    pairs.sort()
    return pairs


def _joint_qpos_width(joint_type: int) -> int:
    if joint_type == mujoco.mjtJoint.mjJNT_FREE:
        return 7
    if joint_type == mujoco.mjtJoint.mjJNT_BALL:
        return 4
    return 1


def _joint_dof_width(joint_type: int) -> int:
    if joint_type == mujoco.mjtJoint.mjJNT_FREE:
        return 6
    if joint_type == mujoco.mjtJoint.mjJNT_BALL:
        return 3
    return 1


def _actuator_audit_name(reference: mujoco.MjModel, idx: int) -> str:
    if int(reference.actuator_trntype[idx]) == mujoco.mjtTrn.mjTRN_JOINT:
        return reference.joint(int(reference.actuator_trnid[idx, 0])).name
    return f"actuator_{idx}_{reference.actuator(idx).name}"


def expected_audit_fields(
    reference: mujoco.MjModel, *, compare_options: bool = True
) -> frozenset[str]:
    """Derive the complete set of passing audit check fields from model topology."""
    fields: set[str] = {
        *_TOPOLOGY_COUNT_FIELDS,
        "collision_excludes",
        "explicit_contact_pairs",
        *(f"option/{name}" for name in _ALWAYS_OPTION_EXACT_FIELDS),
        "actuator_mapping_bijection",
        "collision_count",
        "initial/ncon",
        "initial/qacc_finite",
    }
    if compare_options:
        fields.update(f"option/{name}" for name in _OPTION_EXACT_FIELDS)
        fields.add("option/timestep")
        fields.update(f"option/{name}" for name in _OPTION_TOLERANCE_FIELDS)
        fields.update(f"option/{name}" for name in _OPTION_SCALAR_FIELDS)

    for i in range(1, reference.nbody):
        name = reference.body(i).name
        for field in (
            *_BODY_PHYSICAL_FIELDS,
            *_BODY_GEOMETRY_FIELDS,
            *_BODY_EXACT_FIELDS,
            *_BODY_POSE_FIELDS,
        ):
            fields.add(f"{name}/{field}")
        fields.add(f"{name}/parent")

    for i in range(reference.njnt):
        name = reference.joint(i).name
        fields.add(f"{name}/body")
        for field in (
            *_JOINT_EXACT_FIELDS,
            *_JOINT_GEOMETRY_FIELDS,
            *_JOINT_PHYSICAL_FIELDS,
            *_JOINT_QPOS_FIELDS,
            *_DOF_PHYSICAL_FIELDS,
        ):
            fields.add(f"{name}/{field}")
        fields.add(f"{name}/effective_actfrcrange")
        if compare_options:
            fields.add(f"initial/{name}/qacc")

    for i in range(reference.nu):
        name = _actuator_audit_name(reference, i)
        for field in (*_ACTUATOR_EXACT_FIELDS, *_ACTUATOR_PHYSICAL_FIELDS):
            fields.add(f"{name}/{field}")
        fields.add(f"{name}/actuator_trnid_secondary")
        fields.add(f"{name}/actuator_ctrlrange")
        fields.add(f"{name}/actuator_actrange")

    colliders = np.flatnonzero(reference.geom_contype | reference.geom_conaffinity)
    for i in colliders:
        name = reference.geom(int(i)).name
        fields.add(f"{name}/body")
        for field in (*_GEOM_EXACT_FIELDS, *_GEOM_PHYSICAL_FIELDS):
            fields.add(f"{name}/{field}")
        if reference.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH:
            fields.add(f"{name}/convex_support")
        else:
            if reference.geom_type[i] != mujoco.mjtGeom.mjGEOM_PLANE:
                fields.add(f"{name}/size")
            fields.add(f"{name}/position")
            fields.add(f"{name}/rotation")

    return frozenset(fields)


def audit_model(reference, artifact, prefix, *, compare_options=False):
    """Compare authored compiled physics with the pinned reference MuJoCo model."""
    xml_content, content_digest = _extract_artifact_xml_and_digest(artifact)
    actual = mujoco.MjModel.from_xml_string(xml_content)
    before, after = mujoco.MjData(reference), mujoco.MjData(actual)
    mujoco.mj_forward(reference, before)
    mujoco.mj_forward(actual, after)
    checks: list[dict[str, Any]] = []
    display_differences: list[dict[str, Any]] = []

    # Field-semantic comparison anchored to reference values (`abs(left)`),
    # so inflating candidate values can never widen the allowed tolerance.
    def compare(name, left, right, *, policy="physical_param"):
        bounds = TOLERANCE_POLICIES[policy]
        atol = bounds["atol"]
        rtol = bounds["rtol"]
        left_arr = np.asarray(left, dtype=np.float64)
        right_arr = np.asarray(right, dtype=np.float64)
        same_shape = left_arr.shape == right_arr.shape
        finite = bool(np.isfinite(left_arr).all() and np.isfinite(right_arr).all())
        passed = False
        max_error = None
        if same_shape and finite:
            diff = np.abs(left_arr - right_arr)
            passed = bool(np.all(diff <= (atol + rtol * np.abs(left_arr))))
            max_error = float(np.max(diff)) if diff.size else 0.0
        checks.append(
            {
                "field": name,
                "passed": passed,
                "max_error": max_error,
            }
        )

    def compare_exact(name, left, right):
        compare(name, left, right, policy="exact")

    # 1. Model topology dimensions, collision exclusions, and explicit contact pairs.
    for name in _TOPOLOGY_COUNT_FIELDS:
        compare_exact(name, getattr(reference, name), getattr(actual, name))

    ref_excludes = _excluded_body_pairs(reference, "")
    act_excludes = _excluded_body_pairs(actual, prefix)
    checks.append(
        {
            "field": "collision_excludes",
            "passed": ref_excludes == act_excludes,
            "expected": [list(pair) for pair in ref_excludes],
            "actual": [list(pair) for pair in act_excludes],
        }
    )

    ref_npair = int(reference.npair)
    act_npair = int(actual.npair)
    pair_entry: dict[str, Any] = {
        "field": "explicit_contact_pairs",
        "passed": ref_npair == 0 and act_npair == 0,
        "expected": ref_npair,
        "actual": act_npair,
    }
    if not pair_entry["passed"]:
        pair_entry["reason"] = (
            "explicit MuJoCo contact pairs are not supported in official model audit"
        )
    checks.append(pair_entry)

    # 2. Physics-critical MuJoCo flags are always enforced; full solver/ambient
    # options are additionally enforced when compare_options=True.
    for name in _ALWAYS_OPTION_EXACT_FIELDS:
        compare_exact(
            "option/" + name,
            getattr(reference.opt, name),
            getattr(actual.opt, name),
        )
    if compare_options:
        for name in _OPTION_EXACT_FIELDS:
            compare_exact(
                "option/" + name,
                getattr(reference.opt, name),
                getattr(actual.opt, name),
            )
        compare(
            "option/timestep",
            reference.opt.timestep,
            actual.opt.timestep,
            policy="timestep",
        )
        for name in _OPTION_TOLERANCE_FIELDS:
            compare(
                "option/" + name,
                getattr(reference.opt, name),
                getattr(actual.opt, name),
                policy="solver_tolerance",
            )
        for name in _OPTION_SCALAR_FIELDS:
            compare(
                "option/" + name,
                getattr(reference.opt, name),
                getattr(actual.opt, name),
                policy="option_scalar",
            )

    # 3. Bodies (bijective mapping, inertial parameters, rest kinematics, parent).
    matched_bodies: set[int] = set()
    for i in range(1, reference.nbody):
        name = reference.body(i).name
        j = mujoco.mj_name2id(actual, mujoco.mjtObj.mjOBJ_BODY, prefix + name)
        if j <= 0 or j in matched_bodies:
            checks.append(
                {
                    "field": f"body/{name}",
                    "passed": False,
                    "reason": "duplicate" if j in matched_bodies else "missing",
                }
            )
            continue
        matched_bodies.add(int(j))
        for field in _BODY_PHYSICAL_FIELDS:
            compare(
                f"{name}/{field}",
                getattr(reference, field)[i],
                getattr(actual, field)[j],
                policy="physical_param",
            )
        for field in _BODY_GEOMETRY_FIELDS:
            compare(
                f"{name}/{field}",
                getattr(reference, field)[i],
                getattr(actual, field)[j],
                policy="geometry_and_pose",
            )
        for field in _BODY_EXACT_FIELDS:
            compare_exact(
                f"{name}/{field}",
                getattr(reference, field)[i],
                getattr(actual, field)[j],
            )
        for field in _BODY_POSE_FIELDS:
            compare(
                f"{name}/{field}",
                getattr(before, field)[i],
                getattr(after, field)[j],
                policy="geometry_and_pose",
            )
        expected_parent = reference.body(int(reference.body_parentid[i])).name
        actual_parent = _body_name_without_prefix(
            actual, int(actual.body_parentid[j]), prefix
        )
        checks.append(
            {
                "field": f"{name}/parent",
                "passed": actual_parent == expected_parent,
                "expected": expected_parent,
                "actual": actual_parent,
            }
        )

    # 4. Joints (bijective mapping, body ownership, limits, rest qpos0, DOF params,
    # effective actuator force limits, and initial forward acceleration).
    matched_joints: set[int] = set()
    for i in range(reference.njnt):
        name = reference.joint(i).name
        j = mujoco.mj_name2id(actual, mujoco.mjtObj.mjOBJ_JOINT, prefix + name)
        if j < 0 or j in matched_joints:
            checks.append(
                {
                    "field": f"joint/{name}",
                    "passed": False,
                    "reason": "duplicate" if j in matched_joints else "missing",
                }
            )
            continue
        matched_joints.add(int(j))
        expected_body = reference.body(int(reference.jnt_bodyid[i])).name
        actual_body = _body_name_without_prefix(
            actual, int(actual.jnt_bodyid[j]), prefix
        )
        checks.append(
            {
                "field": f"{name}/body",
                "passed": actual_body == expected_body,
                "expected": expected_body,
                "actual": actual_body,
            }
        )
        for field in _JOINT_EXACT_FIELDS:
            compare_exact(
                f"{name}/{field}",
                getattr(reference, field)[i],
                getattr(actual, field)[j],
            )
        for field in _JOINT_GEOMETRY_FIELDS:
            compare(
                f"{name}/{field}",
                getattr(reference, field)[i],
                getattr(actual, field)[j],
                policy="geometry_and_pose",
            )
        for field in _JOINT_PHYSICAL_FIELDS:
            compare(
                f"{name}/{field}",
                getattr(reference, field)[i],
                getattr(actual, field)[j],
                policy="physical_param",
            )
        qi, qj = int(reference.jnt_qposadr[i]), int(actual.jnt_qposadr[j])
        q_count = _joint_qpos_width(int(reference.jnt_type[i]))
        q_actual_count = _joint_qpos_width(int(actual.jnt_type[j]))
        for field in _JOINT_QPOS_FIELDS:
            compare(
                f"{name}/{field}",
                getattr(reference, field)[qi : qi + q_count],
                getattr(actual, field)[qj : qj + q_actual_count],
                policy="geometry_and_pose",
            )
        di, dj = int(reference.jnt_dofadr[i]), int(actual.jnt_dofadr[j])
        d_count = _joint_dof_width(int(reference.jnt_type[i]))
        d_actual_count = _joint_dof_width(int(actual.jnt_type[j]))
        for field in _DOF_PHYSICAL_FIELDS:
            compare(
                f"{name}/{field}",
                getattr(reference, field)[di : di + d_count],
                getattr(actual, field)[dj : dj + d_actual_count],
                policy="physical_param",
            )
        # Joint-level actuator force clamping is physically equivalent either when
        # both models match directly, or when the compiler mirrors a single
        # force-limited joint actuator's exact forcerange onto the joint.
        ref_jnt_limited = bool(reference.jnt_actfrclimited[i])
        act_jnt_limited = bool(actual.jnt_actfrclimited[j])
        if ref_jnt_limited:
            if not act_jnt_limited:
                checks.append(
                    {
                        "field": f"{name}/effective_actfrcrange",
                        "passed": False,
                        "reason": "actual joint missing actuator force limit",
                    }
                )
            else:
                compare(
                    f"{name}/effective_actfrcrange",
                    reference.jnt_actfrcrange[i],
                    actual.jnt_actfrcrange[j],
                    policy="physical_param",
                )
        elif act_jnt_limited:
            ref_joint_actuators = np.flatnonzero(
                (reference.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT)
                & (reference.actuator_trnid[:, 0] == i)
            )
            if (
                len(ref_joint_actuators) == 1
                and bool(reference.actuator_forcelimited[int(ref_joint_actuators[0])])
            ):
                ai = int(ref_joint_actuators[0])
                compare(
                    f"{name}/effective_actfrcrange",
                    reference.actuator_forcerange[ai],
                    actual.jnt_actfrcrange[j],
                    policy="physical_param",
                )
            else:
                checks.append(
                    {
                        "field": f"{name}/effective_actfrcrange",
                        "passed": False,
                        "reason": "actual joint imposes extra actuator force limit",
                    }
                )
        else:
            checks.append(
                {
                    "field": f"{name}/effective_actfrcrange",
                    "passed": True,
                    "max_error": 0.0,
                }
            )
        if compare_options:
            compare(
                f"initial/{name}/qacc",
                before.qacc[di : di + d_count],
                after.qacc[dj : dj + d_actual_count],
                policy="initial_dynamics",
            )

    # 5. Actuators (transmission type, joint mapping bijection, gains, bias, limits).
    matched_actuators: set[int] = set()
    for i in range(reference.nu):
        trntype = int(reference.actuator_trntype[i])
        name = _actuator_audit_name(reference, i)
        if trntype == mujoco.mjtTrn.mjTRN_JOINT:
            jid = mujoco.mj_name2id(actual, mujoco.mjtObj.mjOBJ_JOINT, prefix + name)
            matches = (
                np.flatnonzero(
                    (actual.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT)
                    & (actual.actuator_trnid[:, 0] == jid)
                )
                if jid >= 0
                else np.empty(0, dtype=np.int64)
            )
            if len(matches) != 1 or int(matches[0]) in matched_actuators:
                checks.append(
                    {
                        "field": f"{name}/actuator",
                        "passed": False,
                        "reason": "ambiguous_or_missing_joint_actuator",
                    }
                )
                continue
            j = int(matches[0])
        else:
            act_name = reference.actuator(i).name
            j = mujoco.mj_name2id(actual, mujoco.mjtObj.mjOBJ_ACTUATOR, prefix + act_name)
            if j < 0:
                j = mujoco.mj_name2id(actual, mujoco.mjtObj.mjOBJ_ACTUATOR, act_name)
            if j < 0 or j in matched_actuators:
                checks.append(
                    {
                        "field": f"{name}/actuator",
                        "passed": False,
                        "reason": "missing_or_duplicate_actuator",
                    }
                )
                continue
            j = int(j)
        matched_actuators.add(j)
        for field in _ACTUATOR_EXACT_FIELDS:
            compare_exact(
                f"{name}/{field}",
                getattr(reference, field)[i],
                getattr(actual, field)[j],
            )
        compare_exact(
            f"{name}/actuator_trnid_secondary",
            reference.actuator_trnid[i, 1],
            actual.actuator_trnid[j, 1],
        )
        for field in _ACTUATOR_PHYSICAL_FIELDS:
            compare(
                f"{name}/{field}",
                getattr(reference, field)[i],
                getattr(actual, field)[j],
                policy="physical_param",
            )
        if bool(reference.actuator_ctrllimited[i]) or bool(
            actual.actuator_ctrllimited[j]
        ):
            compare(
                f"{name}/actuator_ctrlrange",
                reference.actuator_ctrlrange[i],
                actual.actuator_ctrlrange[j],
                policy="physical_param",
            )
        else:
            checks.append(
                {
                    "field": f"{name}/actuator_ctrlrange",
                    "passed": True,
                    "max_error": 0.0,
                }
            )
        if bool(reference.actuator_actlimited[i]) or bool(
            actual.actuator_actlimited[j]
        ):
            compare(
                f"{name}/actuator_actrange",
                reference.actuator_actrange[i],
                actual.actuator_actrange[j],
                policy="physical_param",
            )
        else:
            checks.append(
                {
                    "field": f"{name}/actuator_actrange",
                    "passed": True,
                    "max_error": 0.0,
                }
            )
    checks.append(
        {
            "field": "actuator_mapping_bijection",
            "passed": len(matched_actuators) == reference.nu == actual.nu,
            "expected": int(reference.nu),
            "actual": len(matched_actuators),
        }
    )

    # 6. Colliders (bijective mapping, body ownership, contact materials, shapes).
    colliders = np.flatnonzero(reference.geom_contype | reference.geom_conaffinity)
    compare_exact("collision_count", len(colliders), actual.ngeom)
    directions = np.random.default_rng(71).normal(size=(32, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)

    def support(model, data, geom):
        mesh = model.geom_dataid[geom]
        vertices = model.mesh_vert[
            model.mesh_vertadr[mesh] : model.mesh_vertadr[mesh]
            + model.mesh_vertnum[mesh]
        ]
        world = vertices @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
        return (world @ directions.T).max(0)

    matched_geoms: set[int] = set()
    for i in colliders:
        name = reference.geom(i).name
        j = mujoco.mj_name2id(actual, mujoco.mjtObj.mjOBJ_GEOM, prefix + name)
        if j < 0 and reference.geom_bodyid[i] == 0:
            candidates = np.flatnonzero(
                (actual.geom_bodyid == 0) & (actual.geom_type == reference.geom_type[i])
            )
            if len(candidates) == 1:
                j = int(candidates[0])
        if j < 0 or int(j) in matched_geoms:
            checks.append(
                {
                    "field": f"geom/{name}",
                    "passed": False,
                    "reason": "duplicate" if int(j) in matched_geoms else "missing",
                }
            )
            continue
        j = int(j)
        matched_geoms.add(j)
        expected_geom_body = reference.body(int(reference.geom_bodyid[i])).name
        actual_geom_body = _body_name_without_prefix(
            actual, int(actual.geom_bodyid[j]), prefix
        )
        checks.append(
            {
                "field": f"{name}/body",
                "passed": actual_geom_body == expected_geom_body,
                "expected": expected_geom_body,
                "actual": actual_geom_body,
            }
        )
        for field in _GEOM_EXACT_FIELDS:
            compare_exact(
                f"{name}/{field}",
                getattr(reference, field)[i],
                getattr(actual, field)[j],
            )
        for field in _GEOM_PHYSICAL_FIELDS:
            compare(
                f"{name}/{field}",
                getattr(reference, field)[i],
                getattr(actual, field)[j],
                policy="physical_param",
            )
        if (
            reference.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH
            and actual.geom_type[j] == mujoco.mjtGeom.mjGEOM_MESH
        ):
            compare(
                f"{name}/convex_support",
                support(reference, before, i),
                support(actual, after, j),
                policy="geometry_and_pose",
            )
        else:
            if (
                reference.geom_type[i]
                == actual.geom_type[j]
                == mujoco.mjtGeom.mjGEOM_PLANE
            ):
                # MuJoCo planes collide as infinite planes. All three size
                # components control rendering (the third is grid spacing).
                if not np.array_equal(reference.geom_size[i], actual.geom_size[j]):
                    display_differences.append(
                        {
                            "field": f"{name}/plane_display_size",
                            "reference": reference.geom_size[i].tolist(),
                            "candidate": actual.geom_size[j].tolist(),
                            "reason": "MJCF plane size controls rendering, not collision geometry",
                        }
                    )
            else:
                compare(
                    f"{name}/size",
                    reference.geom_size[i],
                    actual.geom_size[j],
                    policy="physical_param",
                )
            compare(
                f"{name}/position",
                before.geom_xpos[i],
                after.geom_xpos[j],
                policy="geometry_and_pose",
            )
            compare(
                f"{name}/rotation",
                before.geom_xmat[i],
                after.geom_xmat[j],
                policy="geometry_and_pose",
            )

    # 7. Initial forward state sanity checks.
    compare_exact("initial/ncon", before.ncon, after.ncon)
    checks.append(
        {
            "field": "initial/qacc_finite",
            "passed": bool(
                np.isfinite(before.qacc).all() and np.isfinite(after.qacc).all()
            ),
        }
    )

    seen_fields: set[str] = set()
    for row in checks:
        field_name = row["field"]
        if field_name in seen_fields:
            raise RuntimeError(f"duplicate audit check field: {field_name}")
        seen_fields.add(field_name)

    passed = all(row["passed"] for row in checks)
    if passed:
        expected_fields = expected_audit_fields(
            reference, compare_options=compare_options
        )
        if seen_fields != expected_fields:
            raise RuntimeError(
                "internal audit field mismatch between audit_model and expected_audit_fields"
            )

    return {
        "schema_version": AUDIT_SCHEMA_VERSION,
        "audit_checks_version": AUDIT_CHECKS_VERSION,
        "passed": passed,
        "numeric_tolerance": {
            tier: dict(bounds) for tier, bounds in TOLERANCE_POLICIES.items()
        },
        "reference_version": mujoco.__version__,
        "artifact_digest": content_digest,
        "checks": checks,
        "display_differences": display_differences,
        "failed_checks": [row for row in checks if not row["passed"]],
    }


_TEXTURE_FILE_ATTRS = (
    "file",
    "filefront",
    "fileback",
    "fileright",
    "fileleft",
    "fileup",
    "filedown",
)


def _verify_world_xml_asset_coverage(
    assets_dir: Path, world_xml_path: Path, profile_files: Mapping[str, str]
) -> None:
    """Ensure every external file referenced by world.xml (including nested includes) is hashed."""
    root_resolved = assets_dir.resolve()
    world_resolved = world_xml_path.resolve()
    try:
        root_tree = ET.parse(world_resolved)
    except ET.ParseError as exc:
        raise ValueError(f"invalid reference world.xml: {exc}") from exc
    root_el = root_tree.getroot()

    top_compilers = root_el.findall("compiler")
    if len(root_el.findall(".//compiler")) != len(top_compilers):
        raise ValueError(
            "reference world.xml contains unsupported nested <compiler> element"
        )
    assetdir = ""
    meshdir_override: str | None = None
    texturedir_override: str | None = None
    for compiler in top_compilers:
        if compiler.attrib.get("strippath", "").strip().lower() == "true":
            raise ValueError(
                "reference world.xml compiler strippath='true' is not supported"
            )
        if "assetdir" in compiler.attrib:
            assetdir = compiler.attrib["assetdir"]
        if "meshdir" in compiler.attrib:
            meshdir_override = compiler.attrib["meshdir"]
        if "texturedir" in compiler.attrib:
            texturedir_override = compiler.attrib["texturedir"]
    meshdir = assetdir if meshdir_override is None else meshdir_override
    texturedir = assetdir if texturedir_override is None else texturedir_override

    for dir_label, dir_value in (
        ("assetdir", assetdir),
        ("meshdir", meshdir),
        ("texturedir", texturedir),
    ):
        if dir_value:
            raw_dir = Path(dir_value)
            if raw_dir.is_absolute():
                raise ValueError(
                    f"reference world.xml uses absolute compiler {dir_label}: {dir_value}"
                )
            resolved_dir = (world_resolved.parent / raw_dir).resolve()
            if not resolved_dir.is_relative_to(root_resolved):
                raise ValueError(
                    f"reference world.xml compiler {dir_label} escapes assets directory: {dir_value}"
                )

    normalized_keys = {
        PurePosixPath(key).as_posix(): key for key in profile_files
    }

    def check_ref(base_path: Path, rel_file: str, *, source_name: str) -> Path:
        raw = Path(rel_file)
        if raw.is_absolute():
            raise ValueError(
                f"reference XML {source_name!r} uses absolute asset path: {rel_file}"
            )
        resolved = (base_path / raw).resolve()
        if not resolved.is_relative_to(root_resolved):
            raise ValueError(
                f"reference XML {source_name!r} asset escapes assets directory: {rel_file}"
            )
        rel_posix = resolved.relative_to(root_resolved).as_posix()
        if rel_posix not in normalized_keys:
            raise ValueError(
                f"reference XML asset {rel_posix!r} (referenced by {source_name!r}) "
                "is missing from robot_profile.json files manifest"
            )
        if not resolved.is_file():
            raise ValueError(
                f"reference XML asset {rel_posix!r} (referenced by {source_name!r}) does not exist"
            )
        return resolved

    mesh_base = (world_resolved.parent / meshdir) if meshdir else world_resolved.parent
    asset_base = (
        (world_resolved.parent / assetdir) if assetdir else world_resolved.parent
    )
    texture_base = (
        (world_resolved.parent / texturedir) if texturedir else world_resolved.parent
    )

    visited: set[Path] = set()

    def scan_xml(xml_path: Path, parsed_root: ET.Element | None, active_stack: set[Path]) -> None:
        resolved_xml = xml_path.resolve()
        rel_xml = resolved_xml.relative_to(root_resolved).as_posix()
        if resolved_xml in active_stack:
            raise ValueError(f"cyclic MJCF include detected: {rel_xml!r}")
        if resolved_xml in visited:
            return
        if parsed_root is None:
            try:
                parsed_root = ET.parse(resolved_xml).getroot()
            except ET.ParseError as exc:
                raise ValueError(f"invalid included reference XML {rel_xml!r}: {exc}") from exc
            if parsed_root.findall(".//compiler"):
                raise ValueError(
                    f"included reference XML {rel_xml!r} contains unsupported <compiler> override"
                )

        if parsed_root.findall(".//model"):
            raise ValueError(
                f"reference XML {rel_xml!r} contains unsupported external <model> attachment"
            )

        for tag, base_path in (
            (".//mesh", mesh_base),
            (".//hfield", asset_base),
            (".//skin", asset_base),
        ):
            for element in parsed_root.findall(tag):
                file_attr = element.attrib.get("file")
                if file_attr:
                    check_ref(base_path, file_attr, source_name=rel_xml)

        for element in parsed_root.findall(".//texture"):
            for attr in _TEXTURE_FILE_ATTRS:
                file_attr = element.attrib.get(attr)
                if file_attr:
                    check_ref(texture_base, file_attr, source_name=rel_xml)

        next_stack = active_stack | {resolved_xml}
        for include_el in parsed_root.findall(".//include"):
            file_attr = include_el.attrib.get("file")
            if not file_attr:
                raise ValueError(
                    f"reference XML {rel_xml!r} contains <include> without a file attribute"
                )
            included_path = check_ref(
                resolved_xml.parent, file_attr, source_name=rel_xml
            )
            scan_xml(included_path, None, next_stack)

        visited.add(resolved_xml)

    scan_xml(world_resolved, root_el, set())


def verify_reference_files(
    assets_dir: Path, profile: Mapping[str, Any]
) -> dict[str, Any]:
    """Verify every file listed in robot_profile.json['files'] by exact SHA-256."""
    files = profile.get("files")
    if not isinstance(files, Mapping) or not files:
        raise ValueError("official robot_profile.json must declare a non-empty files manifest")
    if "world.xml" not in files:
        raise ValueError("official robot_profile.json files manifest must include world.xml")

    root_resolved = Path(assets_dir).resolve()
    for rel_name, expected_sha in files.items():
        if not isinstance(rel_name, str) or not rel_name:
            raise ValueError("robot_profile.json contains an empty reference file path")
        if Path(rel_name).is_absolute() or ".." in PurePosixPath(rel_name).parts:
            raise ValueError(
                f"robot_profile.json contains an unsafe reference file path: {rel_name}"
            )
        if not _is_sha256_hex(expected_sha):
            raise ValueError(f"robot_profile.json contains an invalid SHA-256 for {rel_name}")
        candidate = (root_resolved / rel_name).resolve()
        if not candidate.is_relative_to(root_resolved):
            raise ValueError(f"reference file escapes assets directory: {rel_name}")
        if not candidate.is_file():
            raise ValueError(f"missing official reference file: {rel_name}")
        actual_sha = digest(candidate)
        if actual_sha != expected_sha:
            raise ValueError(f"official reference file hash mismatch: {rel_name}")

    world_xml_path = (root_resolved / "world.xml").resolve()
    _verify_world_xml_asset_coverage(root_resolved, world_xml_path, files)
    return {
        "file_count": len(files),
        "world_xml_path": world_xml_path,
        "world_xml_sha256": files["world.xml"],
    }


def build_official_audit_report(
    project: str | Path,
    scene: str,
    profile_path: str | Path,
    artifact: Any,
    prefix: str,
    *,
    compare_options: bool = True,
) -> dict[str, Any]:
    """Build a complete Audit Schema v2 report bound to profile, assets, and scene."""
    profile_path = Path(profile_path).resolve()
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    if profile.get("protocol") != MODEL_PROTOCOL:
        raise ValueError("unexpected SuperMimic robot_profile.json protocol")
    ref_info = verify_reference_files(profile_path.parent, profile)
    reference_model = mujoco.MjModel.from_xml_path(str(ref_info["world_xml_path"]))
    report = audit_model(
        reference_model, artifact, prefix, compare_options=compare_options
    )
    report.update(
        protocol=profile["protocol"],
        profile_sha256=digest(profile_path),
        scene_bundle_digest=scene_bundle_digest(project, scene),
        reference_world_xml_sha256=ref_info["world_xml_sha256"],
        reference_file_count=ref_info["file_count"],
    )
    return report


def _validate_tolerance_policies(recorded: Any) -> None:
    if not isinstance(recorded, Mapping):
        raise ValueError("official Schema v2 audit is missing numeric_tolerance policy map")
    if set(recorded.keys()) != set(TOLERANCE_POLICIES.keys()):
        raise ValueError(
            "official Schema v2 audit numeric_tolerance policy tiers do not match current audit policy"
        )
    for tier, expected_bounds in TOLERANCE_POLICIES.items():
        entry = recorded.get(tier)
        if not isinstance(entry, Mapping) or set(entry.keys()) != {"atol", "rtol"}:
            raise ValueError(
                f"official Schema v2 audit has invalid numeric_tolerance tier {tier!r}"
            )
        for key in ("atol", "rtol"):
            val = entry.get(key)
            if not _is_nonneg_finite_number(val) or float(val) != expected_bounds[key]:
                raise ValueError(
                    f"official Schema v2 audit numeric_tolerance[{tier!r}][{key!r}] mismatch"
                )


def _validate_v2_audit_record(
    audit: Mapping[str, Any],
    *,
    profile_digest: str,
    live_scene_bundle_digest: str,
    world_xml_path: Path,
    world_xml_sha256: str,
    reference_file_count: int,
) -> None:
    checks_version = audit.get("audit_checks_version")
    if not _is_strict_int(checks_version) or checks_version != AUDIT_CHECKS_VERSION:
        raise ValueError(
            f"unsupported SuperMimic audit_checks_version {checks_version!r}; "
            f"expected {AUDIT_CHECKS_VERSION}"
        )
    if audit.get("profile_sha256") != profile_digest:
        raise ValueError("official scene audit profile_sha256 mismatch")
    recorded_bundle = audit.get("scene_bundle_digest")
    if not isinstance(recorded_bundle, str) or not recorded_bundle:
        raise ValueError("official Schema v2 audit is missing scene_bundle_digest")
    if recorded_bundle != live_scene_bundle_digest:
        raise ValueError(
            "authored scene differs from the audited scene_bundle_digest; re-audit scene changes"
        )
    recorded_world_sha = audit.get("reference_world_xml_sha256")
    if not _is_sha256_hex(recorded_world_sha) or recorded_world_sha != world_xml_sha256:
        raise ValueError("official Schema v2 audit reference_world_xml_sha256 mismatch")
    recorded_file_count = audit.get("reference_file_count")
    if (
        not _is_strict_int(recorded_file_count)
        or recorded_file_count != reference_file_count
    ):
        raise ValueError("official Schema v2 audit reference_file_count mismatch")
    _validate_tolerance_policies(audit.get("numeric_tolerance"))
    checks = audit.get("checks")
    failed_checks = audit.get("failed_checks")
    if not isinstance(checks, list) or not checks:
        raise ValueError("official Schema v2 audit is missing checks list")
    if not isinstance(failed_checks, list) or failed_checks:
        raise ValueError("official Schema v2 audit contains failed checks")
    seen: set[str] = set()
    for row in checks:
        if not isinstance(row, Mapping) or row.get("passed") is not True:
            raise ValueError("official Schema v2 audit contains a non-passing check entry")
        field = row.get("field")
        if not isinstance(field, str) or not field or field in seen:
            raise ValueError("official Schema v2 audit contains invalid or duplicate check fields")
        if "max_error" in row and row["max_error"] is not None:
            if not _is_nonneg_finite_number(row["max_error"]):
                raise ValueError(
                    f"official Schema v2 audit check {field!r} has invalid max_error"
                )
        seen.add(field)
    missing_required = REQUIRED_V2_AUDIT_FIELDS - seen
    if missing_required:
        raise ValueError(
            "official Schema v2 audit is missing required check fields: "
            + ", ".join(sorted(missing_required))
        )
    reference_model = mujoco.MjModel.from_xml_path(str(world_xml_path))
    expected_fields = expected_audit_fields(reference_model, compare_options=True)
    missing_topology = expected_fields - seen
    if missing_topology:
        preview = ", ".join(sorted(missing_topology)[:8])
        suffix = (
            f" (+{len(missing_topology) - 8} more)"
            if len(missing_topology) > 8
            else ""
        )
        raise ValueError(
            "official Schema v2 audit is missing topology check fields "
            f"({len(missing_topology)}): {preview}{suffix}"
        )
    unexpected_fields = seen - expected_fields
    if unexpected_fields:
        preview = ", ".join(sorted(unexpected_fields)[:8])
        suffix = (
            f" (+{len(unexpected_fields) - 8} more)"
            if len(unexpected_fields) > 8
            else ""
        )
        raise ValueError(
            "official Schema v2 audit contains unexpected check fields "
            f"({len(unexpected_fields)}): {preview}{suffix}"
        )


def _find_legacy_v1_attestation(
    *,
    profile_sha256: str,
    legacy_artifact_digest: str,
    reference_world_xml_sha256: str,
    live_scene_bundle_digest: str,
    audit_sha256: str | None = None,
) -> OfficialLegacyAuditAttestation | None:
    for entry in OFFICIAL_LEGACY_V1_ATTESTATIONS:
        if (
            entry.profile_sha256 == profile_sha256
            and entry.legacy_artifact_digest == legacy_artifact_digest
            and entry.reference_world_xml_sha256 == reference_world_xml_sha256
            and entry.scene_bundle_digest == live_scene_bundle_digest
            and (audit_sha256 is None or entry.audit_sha256 == audit_sha256)
        ):
            return entry
    return None


def verify_official_scene_integrity(
    project: str | Path, scene: str, profile_path: str | Path
) -> dict[str, Any]:
    """Validate profile, reference files, scene_bundle_digest, and audit metadata.

    Runs unconditionally on BOTH fast path and live-audit path before compilation.
    """
    profile_path = Path(profile_path)
    if not profile_path.is_file():
        raise FileNotFoundError(f"missing official SuperMimic profile: {profile_path}")
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    if (
        not isinstance(profile, Mapping)
        or profile.get("protocol") != MODEL_PROTOCOL
        or profile.get("anchor_link") != "pelvis"
    ):
        raise ValueError(
            "prepare an audited official G1 scene; reproduced profiles are not interchangeable"
        )
    joint_names = profile.get("joint_names")
    tracked_links = profile.get("tracked_links")
    if (
        not isinstance(joint_names, list)
        or len(joint_names) != 29
        or len(set(joint_names)) != 29
        or not isinstance(tracked_links, list)
        or not tracked_links
        or tracked_links[0] != "pelvis"
    ):
        raise ValueError("official GenCoord requires pelvis first and 29 named joints")

    profile_digest = digest(profile_path)
    ref_info = verify_reference_files(profile_path.parent, profile)
    live_bundle = scene_bundle_digest(project, scene)

    audit_path = profile_path.with_name("world_physics_audit.json")
    if not audit_path.is_file():
        raise FileNotFoundError(f"missing official physics audit: {audit_path}")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if not isinstance(audit, Mapping):
        raise ValueError("official scene audit must be a JSON object")
    if (
        audit.get("protocol") != MODEL_PROTOCOL
        or audit.get("passed") is not True
        or audit.get("profile_sha256") != profile_digest
    ):
        raise ValueError("official scene profile must have a passing static model audit")
    audited_artifact_digest = audit.get("artifact_digest")
    if not isinstance(audited_artifact_digest, str) or not audited_artifact_digest:
        raise ValueError("official scene audit is missing artifact_digest")

    schema_version = audit.get("schema_version")
    if (
        not _is_strict_int(schema_version)
        or schema_version not in SUPPORTED_AUDIT_SCHEMA_VERSIONS
    ):
        raise ValueError(
            f"unsupported SuperMimic physics audit schema_version: {schema_version!r}"
        )

    audit_sha256 = digest(audit_path)
    attested: OfficialLegacyAuditAttestation | None = None
    if schema_version == AUDIT_SCHEMA_VERSION:
        _validate_v2_audit_record(
            audit,
            profile_digest=profile_digest,
            live_scene_bundle_digest=live_bundle,
            world_xml_path=ref_info["world_xml_path"],
            world_xml_sha256=ref_info["world_xml_sha256"],
            reference_file_count=ref_info["file_count"],
        )
    else:
        attested = _find_legacy_v1_attestation(
            profile_sha256=profile_digest,
            audit_sha256=audit_sha256,
            legacy_artifact_digest=audited_artifact_digest,
            reference_world_xml_sha256=ref_info["world_xml_sha256"],
            live_scene_bundle_digest=live_bundle,
        )
        if attested is None:
            raise ValueError(
                "unattested legacy v1 physics audit or modified authored scene; "
                "re-audit with prepare_scene.py to generate a Schema v2 audit"
            )

    return {
        "profile": dict(profile),
        "profile_digest": profile_digest,
        "audit": dict(audit),
        "audit_sha256": audit_sha256,
        "audit_schema_version": schema_version,
        "audited_artifact_digest": audited_artifact_digest,
        "scene_bundle_digest": live_bundle,
        "reference_world_xml_path": ref_info["world_xml_path"],
        "reference_world_xml_sha256": ref_info["world_xml_sha256"],
        "reference_file_count": ref_info["file_count"],
        "attested_release": attested.release_id if attested is not None else None,
    }


def run_live_reference_audit(
    preflight: Mapping[str, Any], artifact: Any
) -> dict[str, Any]:
    """Execute the hardened live MuJoCo audit against the verified reference world.xml."""
    robot_name = preflight["profile"]["robot_name"]
    prefix = (
        artifact.robot_prefix(robot_name)
        if hasattr(artifact, "robot_prefix")
        else (f"{robot_name}_" if robot_name else "")
    )
    reference_model = mujoco.MjModel.from_xml_path(
        str(preflight["reference_world_xml_path"])
    )
    report = audit_model(reference_model, artifact, prefix, compare_options=True)
    if report.get("passed") is not True:
        failed_fields = [
            row.get("field", "<unknown>") for row in report.get("failed_checks", ())
        ]
        preview = ", ".join(failed_fields[:8])
        suffix = f" (+{len(failed_fields) - 8} more)" if len(failed_fields) > 8 else ""
        raise ValueError(
            f"compiled official scene failed live physical equivalence audit "
            f"({len(failed_fields)} failed checks: {preview}{suffix})"
        )
    return report


def verify_compiled_scene_audit(
    preflight: Mapping[str, Any], artifact: Any
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Verify compiled scene physics via v2 fast path or hardened live MuJoCo audit."""
    _, live_artifact_digest = _extract_artifact_xml_and_digest(artifact)
    schema_version = preflight["audit_schema_version"]
    audited_digest = preflight["audited_artifact_digest"]

    # Fast path is permitted ONLY for Schema v2 (which already passed profile,
    # all reference files SHA-256, scene_bundle_digest, and AUDIT_CHECKS_VERSION
    # checks in verify_official_scene_integrity) when artifact_digest matches.
    if schema_version == AUDIT_SCHEMA_VERSION and live_artifact_digest == audited_digest:
        return (
            {
                "mode": "fast_path_v2",
                "schema_version": schema_version,
                "audit_checks_version": AUDIT_CHECKS_VERSION,
                "audited_artifact_digest": audited_digest,
                "live_artifact_digest": live_artifact_digest,
                "scene_bundle_digest": preflight["scene_bundle_digest"],
                "reference_world_xml_sha256": preflight["reference_world_xml_sha256"],
                "reference_file_count": preflight["reference_file_count"],
                "live_audit_ran": False,
                "live_audit_check_count": None,
                "attested_release": None,
            },
            None,
        )

    # Legacy v1 audits NEVER take the fast path; v2 audits with cross-precision or
    # compiler-format artifact digest changes also run the full live audit.
    report = run_live_reference_audit(preflight, artifact)
    mode = (
        "live_reference_audit_legacy_attested"
        if schema_version == LEGACY_AUDIT_SCHEMA_VERSION
        else "live_reference_audit_v2"
    )
    return (
        {
            "mode": mode,
            "schema_version": schema_version,
            "audit_checks_version": AUDIT_CHECKS_VERSION,
            "audited_artifact_digest": audited_digest,
            "live_artifact_digest": live_artifact_digest,
            "scene_bundle_digest": preflight["scene_bundle_digest"],
            "reference_world_xml_sha256": preflight["reference_world_xml_sha256"],
            "reference_file_count": preflight["reference_file_count"],
            "live_audit_ran": True,
            "live_audit_check_count": len(report["checks"]),
            "attested_release": preflight["attested_release"],
        },
        report,
    )


def verify_checkpoint_scene_compatibility(
    checkpoint_identity: Any, env: Any, *, context: str = "checkpoint"
) -> dict[str, Any]:
    """Verify that a SuperMimic checkpoint matches the loaded official scene/profile.

    Distinguishes three identities:
    - ``scene_bundle_digest``: authoring scene & asset identity (post-S4.7d.3a checkpoints)
    - ``scene`` (``artifact.content_digest``): compiled artifact provenance
    - ``signature`` (in training.py): strict training resume identity (unchanged)
    """
    if not isinstance(checkpoint_identity, Mapping):
        raise ValueError(f"{context}: checkpoint identity is missing or invalid")
    if checkpoint_identity.get("profile") != env.profile_digest:
        raise ValueError(f"{context}: profile differs from checkpoint")
    ck_scene = checkpoint_identity.get("scene")
    if not isinstance(ck_scene, str) or not ck_scene:
        raise ValueError(f"{context}: checkpoint scene digest is missing")

    if "scene_bundle_digest" in checkpoint_identity:
        ck_bundle = checkpoint_identity.get("scene_bundle_digest")
        if not isinstance(ck_bundle, str) or ck_bundle != env.scene_bundle_digest:
            raise ValueError(
                f"{context}: scene differs from checkpoint (scene_bundle_digest mismatch)"
            )
        return {
            "mode": "scene_bundle_digest",
            "scene_bundle_digest": ck_bundle,
            "checkpoint_scene_digest": ck_scene,
        }

    # Legacy v1 checkpoint without scene_bundle_digest.
    if ck_scene == env.batch.artifact.content_digest:
        return {
            "mode": "exact_artifact_digest",
            "scene_bundle_digest": env.scene_bundle_digest,
            "checkpoint_scene_digest": ck_scene,
        }

    attested = _find_legacy_v1_attestation(
        profile_sha256=env.profile_digest,
        legacy_artifact_digest=ck_scene,
        reference_world_xml_sha256=env.audit_verification["reference_world_xml_sha256"],
        live_scene_bundle_digest=env.scene_bundle_digest,
    )
    if attested is None:
        raise ValueError(f"{context}: scene differs from checkpoint")

    # Never allow legacy attestation alone: require a passing hardened live
    # reference physics audit on the current runtime artifact.
    env.ensure_live_reference_audit()
    return {
        "mode": "legacy_attested_live_audit",
        "attested_release": attested.release_id,
        "scene_bundle_digest": env.scene_bundle_digest,
        "checkpoint_scene_digest": ck_scene,
    }
