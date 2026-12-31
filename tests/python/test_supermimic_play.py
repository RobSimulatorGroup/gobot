"""Tests for SuperMimic policy stripping and Editor Play showcase runtime."""
from __future__ import annotations

import json
import os
from pathlib import Path
import time

import numpy as np
import pytest
import torch

from examples.g1_supermimic.export_policy import FORMAT, export_policy
from gobot.rl.supermimic.play.playback import (
    create as create_playback,
    resolve_device_and_backend,
)
from gobot.rl.supermimic.training import source_identity

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT / "examples/g1_supermimic"


def test_play_subpackage_does_not_alter_supermimic_source_identity():
    ident = source_identity()
    assert "replay.py" in ident
    assert not any(
        name.startswith("play") or "editor_play" in name or "playback" in name
        for name in ident
    )


def test_example_play_script_is_self_contained():
    play_script = (PROJECT / "play.py").read_text(encoding="utf-8")
    assert "class Script(gobot.NodeScript):" in play_script
    assert "editor_play" not in play_script
    assert not (ROOT / "python/gobot/rl/supermimic/play/editor_play.py").exists()


def test_resolve_device_and_backend_prefers_cpu_for_single_env_auto():
    assert resolve_device_and_backend("auto") == ("cpu", "mujoco-cpu")
    assert resolve_device_and_backend("cpu") == ("cpu", "mujoco-cpu")
    assert resolve_device_and_backend("cuda:0") == ("cuda:0", "mujoco-warp")
    assert resolve_device_and_backend("cuda:0", "mujoco-cpu") == ("cuda:0", "mujoco-cpu")


def test_export_policy_strips_training_state_and_preserves_actor_weights(tmp_path):
    src = tmp_path / "latest.pt"
    out = tmp_path / "policy.pt"
    actor = {
        "layer.weight": torch.randn(8, 4),
        "layer.bias": torch.randn(8),
    }
    full = {
        "format": FORMAT,
        "signature": "training-only-signature",
        "config": {"actor_obs": "rep_state", "history_length": 1},
        "identity": {"scene": "fnv1a64:deadbeef", "profile": "0" * 64},
        "counters": {"control_steps": 100000},
        "actor": actor,
        "critic": {"v.weight": torch.randn(1, 8)},
        "dynamics": {"d.weight": torch.randn(8, 8)},
        "actor_optimizers": [{"step": 100}],
        "rank_states": [{"rank": 0}],
    }
    torch.save(full, src)

    summary = export_policy(src, out)
    assert summary["actor_tensors"] == 2
    assert summary["output_bytes"] < summary["source_bytes"]

    stripped = torch.load(out, map_location="cpu", weights_only=True)
    assert stripped["format"] == FORMAT
    assert stripped["policy_only"] is True
    assert stripped["source_checkpoint_sha256"] == summary["source_checkpoint_sha256"]
    assert "signature" not in stripped
    assert "critic" not in stripped
    assert "dynamics" not in stripped
    assert "actor_optimizers" not in stripped
    assert "rank_states" not in stripped
    for key, tensor in actor.items():
        assert torch.equal(stripped["actor"][key], tensor)

    with pytest.raises(FileExistsError):
        export_policy(src, out)


@pytest.mark.skipif(
    not (PROJECT / "assets/supermimic/policy.pt").is_file()
    or not (PROJECT / "assets/supermimic/demo_motions/manifest.json").is_file(),
    reason="local SuperMimic showcase assets not installed",
)
def test_supermimic_showcase_playback_and_editor_scene_smoke():
    import gobot

    # 1. Verify portable presentation scene loads cleanly with Policy & Reference robots.
    play_cfg = json.loads((PROJECT / "play.json").read_text(encoding="utf-8"))
    ctx = gobot.app.create_context()
    try:
        ctx.set_project_path(str(PROJECT))
        root = ctx.load_scene("res://world.jscn")
        assert root is not None
        assert root.find("Policy") is not None
        assert root.find("Reference") is not None
        assert len(play_cfg["link_names"]) == 30
    finally:
        ctx.clear_scene()

    # 2. Verify SuperMimicPolicy provider runs real steps on CPU and transitions clips cleanly.
    provider = create_playback(
        PROJECT / "assets/supermimic/policy.pt",
        PROJECT / "assets/supermimic/demo_motions",
        PROJECT,
        device="cpu",
        backend="mujoco-cpu",
        clip_index=0,
        auto_cycle=True,
        hold_seconds=0.04,
    )
    try:
        assert provider.num_clips == 8
        assert provider.arrays["policy"].shape == (1, 30, 7)
        assert provider.arrays["reference"].shape == (1, 30, 7)
        assert np.isfinite(provider.arrays["policy"]).all()
        assert np.isfinite(provider.arrays["reference"]).all()

        provider.step(nsteps=5)
        status = provider.arrays["status"][0]
        assert int(status[0]) == 0
        assert int(status[2]) == 5
        assert status[5] < 0.25  # pelvis tracking error bounded
        assert status[8] == 0.0  # not failed
        assert np.isfinite(provider.arrays["policy"]).all()

        # Verify CPU playback publishes non-empty, finite contact force snapshots.
        contact_snap = provider.contact_snapshot((0,))
        assert contact_snap is not None
        assert contact_snap["pairs"].ndim == 2 and contact_snap["pairs"].shape[1] == 16
        assert contact_snap["pairs"].shape[0] > 0
        assert np.isfinite(contact_snap["pairs"]).all()
    finally:
        provider.close()

    # 3. Verify AsyncSimulationSession works end-to-end with the worker factory.
    recipe = gobot.sim.SimulationRuntimeSpec(
        "gobot.rl.supermimic.play.playback:create",
        {
            "checkpoint": str(PROJECT / "assets/supermimic/policy.pt"),
            "library": str(PROJECT / "assets/supermimic/demo_motions"),
            "project_path": str(PROJECT),
            "scene": "res://g1_29dof_flat_scene.jscn",
            "device": "cpu",
            "backend": "mujoco-cpu",
        },
    )
    session = gobot.sim.AsyncSimulationSession(
        recipe,
        fields=("policy", "reference", "status"),
        environments=(0,),
        max_hz=50,
    )
    try:
        deadline = time.monotonic() + 30.0
        while not session.ready and time.monotonic() < deadline:
            session.poll()
            time.sleep(0.02)
        assert session.ready, "AsyncSimulationSession failed to become ready"
        assert session.submit(nsteps=2)
        snapshot = None
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            completion = session.poll()
            if completion is not None and completion.snapshot is not None:
                snap = completion.snapshot
                if "status" in snap.fields and int(np.asarray(snap.buffer("status"))[0, 2]) >= 2:
                    snapshot = snap
                    break
            time.sleep(0.02)
        assert snapshot is not None
        assert np.asarray(snapshot.buffer("policy")).shape == (1, 30, 7)
        assert np.asarray(snapshot.buffer("reference")).shape == (1, 30, 7)
        assert len(snapshot.contacts) > 0
        foot_fz = sum(
            float(c.force[2]) for c in snapshot.contacts if "ankle_roll" in c.body.link_name
        )
        assert foot_fz > 50.0  # G1 standing weight supported by upward ground contact force
        assert all(
            c.body.robot_name == "g1_29dof" and np.isfinite(c.force).all() and c.normal_impulse >= 0.0
            for c in snapshot.contacts
        )
    finally:
        session.shutdown()


def _official_v2_project_dir() -> Path:
    override = os.environ.get("GOBOT_SUPERMIMIC_TEST_PROJECT")
    return Path(override) if override else PROJECT


def _has_official_v2_assets() -> bool:
    project = _official_v2_project_dir()
    return (
        (project / "assets/supermimic/policy.pt").is_file()
        and (project / "assets/supermimic/demo_motions/manifest.json").is_file()
        and (project / "assets/supermimic/world.xml").is_file()
    )


def test_supermimic_official_v2_live_audit_schema_v2_and_tamper_rejection(tmp_path):
    if not _has_official_v2_assets():
        pytest.skip("local SuperMimic showcase assets not installed")
    import shutil
    import xml.etree.ElementTree as ET
    import mujoco
    from gobot.rl.supermimic.config import Config
    from gobot.rl.supermimic.env import TrackingEnv
    from gobot.rl.supermimic.model_audit import (
        AUDIT_CHECKS_VERSION,
        AUDIT_SCHEMA_VERSION,
        REQUIRED_V2_AUDIT_FIELDS,
        audit_model,
        build_official_audit_report,
    )

    # 1. Untouched official g1-supermimic-assets-v2 passes via live hardened audit
    # with all 37 reference files verified and zero monkeypatching.
    project_src = _official_v2_project_dir()
    project_copy = tmp_path / "official_v2"
    shutil.copytree(project_src, project_copy)
    cfg = Config(
        project=project_copy,
        scene="res://g1_29dof_flat_scene.jscn",
        library=project_copy / "assets/supermimic/demo_motions",
        backend="mujoco-cpu",
        device="cpu",
        num_envs=1,
        domain_randomization=False,
        reset_noise=False,
        sampling_mode="start",
        compile=False,
        capture_graphs=False,
        capture_updates=False,
        verify_data=True,
    )
    env = TrackingEnv(cfg)
    try:
        verif = env.audit_verification
        assert verif["mode"] == "live_reference_audit_legacy_attested"
        assert verif["schema_version"] == 1
        assert verif["live_audit_ran"] is True
        assert verif["reference_file_count"] == 37
        assert verif["attested_release"] == "g1-supermimic-assets-v2"
        assert verif["live_audit_check_count"] > 1200
        compiled_artifact = env.batch.artifact
    finally:
        env.close()

    # 2. Tamper controls on untouched legacy v1 official project must ALL fail closed.
    # 2a. 1e-8 edit to authored .jscn breaks scene_bundle_digest / legacy attestation.
    jscn_path = project_copy / "g1_29dof_flat_scene.jscn"
    orig_jscn = jscn_path.read_text(encoding="utf-8")
    doc = json.loads(orig_jscn)
    mutated = False
    for node in doc["__NODES__"]:
        props = node.get("properties", {})
        if isinstance(props.get("mass"), (int, float)):
            props["mass"] = float(props["mass"]) + 1e-8
            mutated = True
            break
    assert mutated
    jscn_path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="unattested legacy v1"):
        TrackingEnv(cfg)
    jscn_path.write_text(orig_jscn, encoding="utf-8")

    # 2b. 1-byte edit to any of the 35 reference STLs fails closed.
    pelvis_stl = project_copy / "assets/supermimic/assets/pelvis.STL"
    orig_stl = pelvis_stl.read_bytes()
    pelvis_stl.write_bytes(orig_stl[:-1] + bytes([orig_stl[-1] ^ 1]))
    with pytest.raises(ValueError, match="hash mismatch"):
        TrackingEnv(cfg)
    pelvis_stl.write_bytes(orig_stl)

    # 2c. Edit to reference world.xml fails closed.
    world_xml = project_copy / "assets/supermimic/world.xml"
    orig_xml = world_xml.read_bytes()
    world_xml.write_bytes(orig_xml + b"\n")
    with pytest.raises(ValueError, match="hash mismatch"):
        TrackingEnv(cfg)
    world_xml.write_bytes(orig_xml)

    # 2d. Edit to legacy v1 world_physics_audit.json fails closed (audit_sha256 mismatch).
    audit_path = project_copy / "assets/supermimic/world_physics_audit.json"
    orig_audit = audit_path.read_bytes()
    audit_path.write_bytes(orig_audit + b"\n")
    with pytest.raises(ValueError, match="unattested legacy v1"):
        TrackingEnv(cfg)
    audit_path.write_bytes(orig_audit)

    # 2e. Wrong checkpoint scene or profile digest fails closed in SuperMimicPolicy.
    policy_path = project_copy / "assets/supermimic/policy.pt"
    ck = torch.load(policy_path, map_location="cpu", weights_only=True)
    bad_scene_ck = dict(ck)
    bad_scene_ck["identity"] = dict(ck["identity"], scene="fnv1a64:0000000000000000")
    bad_scene_path = tmp_path / "bad_scene_policy.pt"
    torch.save(bad_scene_ck, bad_scene_path)
    with pytest.raises(ValueError, match="scene differs"):
        create_playback(
            bad_scene_path,
            project_copy / "assets/supermimic/demo_motions",
            project_copy,
            device="cpu",
            backend="mujoco-cpu",
        )

    bad_profile_ck = dict(ck)
    bad_profile_ck["identity"] = dict(ck["identity"], profile="0" * 64)
    bad_profile_path = tmp_path / "bad_profile_policy.pt"
    torch.save(bad_profile_ck, bad_profile_path)
    with pytest.raises(ValueError, match="profile differs"):
        create_playback(
            bad_profile_path,
            project_copy / "assets/supermimic/demo_motions",
            project_copy,
            device="cpu",
            backend="mujoco-cpu",
        )

    # 3. Upgrade project_copy to Audit Schema v2:
    # - Matching artifact_digest hits fast_path_v2 (still verifies all 37 files & scene_bundle_digest).
    # - Official legacy v1 policy.pt still loads and triggers ensure_live_reference_audit().
    # - Cross-precision digest change triggers live_reference_audit_v2 and passes.
    v2_report = build_official_audit_report(
        project_copy,
        "res://g1_29dof_flat_scene.jscn",
        project_copy / "assets/supermimic/robot_profile.json",
        compiled_artifact,
        "g1_29dof_",
        compare_options=True,
    )
    assert v2_report["passed"] is True
    assert v2_report["schema_version"] == AUDIT_SCHEMA_VERSION
    assert v2_report["audit_checks_version"] == AUDIT_CHECKS_VERSION
    assert v2_report["reference_file_count"] == 37
    audit_path.write_text(json.dumps(v2_report, indent=2) + "\n", encoding="utf-8")

    env_v2 = TrackingEnv(cfg)
    try:
        assert env_v2.audit_verification["mode"] == "fast_path_v2"
        assert env_v2.audit_verification["live_audit_ran"] is False
        assert env_v2.audit_verification["reference_file_count"] == 37
    finally:
        env_v2.close()

    # Official v1 policy.pt on v2 project runs live audit before accepting legacy checkpoint.
    provider_v2 = create_playback(
        policy_path,
        project_copy / "assets/supermimic/demo_motions",
        project_copy,
        device="cpu",
        backend="mujoco-cpu",
        clip_index=0,
    )
    try:
        assert provider_v2.env._live_audit_report is not None
        assert provider_v2.env._live_audit_report["passed"] is True
        provider_v2.step(nsteps=2)
        assert np.isfinite(provider_v2.arrays["policy"]).all()
        assert provider_v2.arrays["status"][0, 8] == 0.0
    finally:
        provider_v2.close()

    # Fast path MUST still reject reference STL tampering.
    pelvis_stl.write_bytes(orig_stl[:-1] + bytes([orig_stl[-1] ^ 1]))
    with pytest.raises(ValueError, match="hash mismatch"):
        TrackingEnv(cfg)
    pelvis_stl.write_bytes(orig_stl)

    # Fast path MUST reject truncated Schema v2 reports (only REQUIRED_V2_AUDIT_FIELDS
    # or even 1 deleted check) and older audit_checks_version=2 reports.
    v2_only_global = dict(
        v2_report,
        checks=[
            row for row in v2_report["checks"] if row["field"] in REQUIRED_V2_AUDIT_FIELDS
        ],
    )
    audit_path.write_text(json.dumps(v2_only_global, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing topology check fields"):
        TrackingEnv(cfg)

    v2_missing_one = dict(
        v2_report,
        checks=[row for row in v2_report["checks"] if row["field"] != "pelvis/body_mass"],
    )
    audit_path.write_text(json.dumps(v2_missing_one, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing topology check fields"):
        TrackingEnv(cfg)

    for old_checks_version in (2, 3):
        v2_old_checks = dict(v2_report, audit_checks_version=old_checks_version)
        audit_path.write_text(
            json.dumps(v2_old_checks, indent=2) + "\n", encoding="utf-8"
        )
        with pytest.raises(
            ValueError, match="unsupported SuperMimic audit_checks_version"
        ):
            TrackingEnv(cfg)

    # Live hardened audit on official compiled G1 scene rejects explicit foot-ground
    # contact pair friction override, timestep drift, and solver tolerance loosening.
    ref_world = mujoco.MjModel.from_xml_path(
        str(project_copy / "assets/supermimic/world.xml")
    )

    def _mutate_official(fn):
        root = ET.fromstring(compiled_artifact.content)
        fn(root)
        return {
            "content": ET.tostring(root, encoding="unicode"),
            "content_digest": compiled_artifact.content_digest,
        }

    def _add_foot_ground_pair(root: ET.Element) -> None:
        plane_geom = next(
            g for g in root.findall(".//geom") if g.attrib.get("type") == "plane"
        )
        ET.SubElement(
            root.find("contact"),
            "pair",
            {
                "geom1": "g1_29dof_left_foot1_collision",
                "geom2": plane_geom.attrib["name"],
                "friction": "0.0001 0.0001 0.0001 0.0001 0.0001",
            },
        )

    pair_artifact = _mutate_official(_add_foot_ground_pair)
    pair_rep = audit_model(ref_world, pair_artifact, "g1_29dof_", compare_options=True)
    assert not pair_rep["passed"]
    assert {"npair", "explicit_contact_pairs"} <= {
        row["field"] for row in pair_rep["failed_checks"]
    }

    dt_artifact = _mutate_official(lambda r: r.find("option").set("timestep", "0.005009"))
    dt_rep = audit_model(ref_world, dt_artifact, "g1_29dof_", compare_options=True)
    assert not dt_rep["passed"]
    assert "option/timestep" in {row["field"] for row in dt_rep["failed_checks"]}

    tol_artifact = _mutate_official(lambda r: r.find("option").set("tolerance", "9e-6"))
    tol_rep = audit_model(ref_world, tol_artifact, "g1_29dof_", compare_options=True)
    assert not tol_rep["passed"]
    assert "option/tolerance" in {row["field"] for row in tol_rep["failed_checks"]}

    # Six dynamics/poly injections on official compiled G1 left_hip_pitch_joint.
    hip_joint = "g1_29dof_left_hip_pitch_joint"

    def _find_hip_act(root: ET.Element) -> ET.Element:
        return next(
            el
            for el in root.findall(".//actuator/*")
            if el.attrib.get("joint") == hip_joint
        )

    def _find_hip_jnt(root: ET.Element) -> ET.Element:
        el = root.find(f".//joint[@name='{hip_joint}']")
        assert el is not None
        return el

    for mutator, expected_fields in (
        (lambda r: _find_hip_act(r).set("damping", "10"), {"left_hip_pitch_joint/actuator_damping"}),
        (lambda r: _find_hip_act(r).set("damping", "0 10 0"), {"left_hip_pitch_joint/actuator_dampingpoly"}),
        (lambda r: _find_hip_act(r).set("armature", "1"), {"left_hip_pitch_joint/actuator_armature"}),
        (
            lambda r: (
                _find_hip_act(r).set("delay", "0.02"),
                _find_hip_act(r).set("nsample", "10"),
            ),
            {"left_hip_pitch_joint/actuator_delay", "left_hip_pitch_joint/actuator_history"},
        ),
        (lambda r: _find_hip_jnt(r).set("damping", "0 10 0"), {"left_hip_pitch_joint/dof_dampingpoly"}),
        (lambda r: _find_hip_jnt(r).set("stiffness", "0 10 0"), {"left_hip_pitch_joint/jnt_stiffnesspoly"}),
    ):
        dyn_rep = audit_model(
            ref_world, _mutate_official(mutator), "g1_29dof_", compare_options=True
        )
        assert not dyn_rep["passed"]
        assert expected_fields <= {row["field"] for row in dyn_rep["failed_checks"]}

    # Cross-precision v2 audit (different artifact_digest, identical scene_bundle_digest) runs live audit.
    v2_cross = dict(v2_report, artifact_digest="fnv1a64:deadbeefdeadbeef")
    audit_path.write_text(json.dumps(v2_cross, indent=2) + "\n", encoding="utf-8")
    env_cross = TrackingEnv(cfg)
    try:
        assert env_cross.audit_verification["mode"] == "live_reference_audit_v2"
        assert env_cross.audit_verification["live_audit_ran"] is True
        assert env_cross.audit_verification["live_audit_check_count"] == len(v2_report["checks"])
    finally:
        env_cross.close()
