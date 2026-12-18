"""Tests for SHA-256-verified example asset download hooks."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
from zipfile import ZipFile

import numpy as np
import pytest

from examples.g1_supermimic import download_assets as supermimic_dl
from examples.g1_track import prepare as g1_track_prepare
from examples.g1_velocity.mimickit import download_assets as motion_amp_dl

ROOT = Path(__file__).resolve().parents[2]


def _make_zip(path: Path, files: dict[str, bytes]) -> str:
    with ZipFile(path, "w") as bundle:
        for name, data in files.items():
            bundle.writestr(name, data)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _supermimic_fixture_files(
    mesh_bytes: bytes = b"solid pelvis\nendsolid pelvis\n",
    *,
    scene_version: int = 1,
) -> dict[str, bytes]:
    scene = {
        "__VERSION__": scene_version,
        "__EXT_RESOURCES__": [
            {"__ID__": "1", "__PATH__": "res://assets/supermimic/assets/pelvis.STL"}
        ],
    }
    return {
        "g1_29dof_flat_scene.jscn": json.dumps(scene).encode(),
        "assets/supermimic/robot_profile.json": json.dumps(
            {"protocol": supermimic_dl.MODEL_PROTOCOL}
        ).encode(),
        "assets/supermimic/world_physics_audit.json": json.dumps({"passed": True}).encode(),
        "assets/supermimic/LICENSE-G1.txt": b"BSD 3-Clause License\n",
        "assets/supermimic/assets/pelvis.STL": mesh_bytes,
        "assets/supermimic/policy.pt": b"policy-bytes",
        "assets/supermimic/demo_motions/manifest.json": json.dumps({"complete": True}).encode(),
    }


def _motion_amp_fixture_files(
    mesh_bytes: bytes = b"solid pelvis\nendsolid pelvis\n",
    *,
    scene_version: int = 1,
) -> dict[str, bytes]:
    scene = {
        "__VERSION__": scene_version,
        "__EXT_RESOURCES__": [
            {"__ID__": "1", "__PATH__": "res://motion_amp/source/meshes/pelvis.STL"}
        ],
    }
    return {
        "project.gobot": b"{}\n",
        "world.jscn": json.dumps(scene).encode(),
        "motion_amp/motions.npz": b"PK\x05\x06" + b"\x00" * 18,
        "motion_amp/profile.json": json.dumps(
            {"schema": motion_amp_dl.PROFILE_SCHEMA}
        ).encode(),
        "motion_amp/LICENSE-G1.txt": b"BSD 3-Clause License\n",
        "motion_amp/source/meshes/pelvis.STL": mesh_bytes,
        "policies/actor_eval.pt": b"checkpoint-bytes",
    }


MODULES = [
    (supermimic_dl, _supermimic_fixture_files, "GOBOT_G1_SUPERMIMIC_ASSETS_SHA256"),
    (motion_amp_dl, _motion_amp_fixture_files, "GOBOT_G1_MOTION_AMP_ASSETS_SHA256"),
]


@pytest.mark.parametrize("module,files_fn,_env", MODULES)
def test_download_verify_and_digest_aware_offline_reuse(tmp_path, module, files_fn, _env):
    archive_v1 = tmp_path / "assets_v1.zip"
    digest_v1 = _make_zip(archive_v1, files_fn(b"solid v1\nendsolid v1\n"))
    archive_v2 = tmp_path / "assets_v2.zip"
    digest_v2 = _make_zip(archive_v2, files_fn(b"solid v2\nendsolid v2\n"))
    assert digest_v1 != digest_v2
    target = tmp_path / "installed"

    installed = module.ensure_assets(target, url=archive_v1.as_uri(), sha256=digest_v1)
    assert installed == target
    assert module.is_installed(target, expected_sha256=digest_v1)

    # Matching digest succeeds offline without re-downloading.
    assert module.ensure_assets(target, url="", sha256=digest_v1) == target

    # Switching to a new digest must NOT silently reuse the old archive.
    assert not module.is_installed(target, expected_sha256=digest_v2)
    with pytest.raises(FileExistsError):
        module.ensure_assets(target, archive=archive_v2, sha256=digest_v2)

    # Explicit --force replaces v1 with v2 and updates the recorded digest.
    module.ensure_assets(target, archive=archive_v2, sha256=digest_v2, force=True)
    assert module.is_installed(target, expected_sha256=digest_v2)


@pytest.mark.parametrize("module,files_fn,env_var", MODULES)
def test_rejects_empty_or_invalid_sha256(tmp_path, monkeypatch, module, files_fn, env_var):
    archive = tmp_path / "assets.zip"
    _make_zip(archive, files_fn())
    target = tmp_path / "out"

    with pytest.raises(ValueError, match="64-character hex"):
        module.ensure_assets(target, archive=archive, sha256="")

    monkeypatch.setenv(env_var, "")
    with pytest.raises(ValueError, match="64-character hex"):
        module.ensure_assets(target, archive=archive)

    with pytest.raises(ValueError, match="64-character hex"):
        module.ensure_assets(target, archive=archive, sha256="not-a-digest")
    assert not target.exists()


@pytest.mark.parametrize("module,files_fn,_env", MODULES)
def test_rejects_bad_sha256_and_path_traversal(tmp_path, module, files_fn, _env):
    archive = tmp_path / "assets.zip"
    _make_zip(archive, files_fn())
    target = tmp_path / "bad_sha"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        module.ensure_assets(target, archive=archive, sha256="0" * 64)
    assert not target.exists()

    malicious = tmp_path / "traversal.zip"
    bad_files = {**files_fn(), "../escape.txt": b"nope"}
    bad_digest = _make_zip(malicious, bad_files)
    escaped_target = tmp_path / "escaped"
    with pytest.raises(ValueError, match="Invalid archive member path"):
        module.ensure_assets(escaped_target, archive=malicious, sha256=bad_digest)
    assert not escaped_target.exists()
    assert not (tmp_path / "escape.txt").exists()


@pytest.mark.parametrize("module,files_fn,_env", MODULES)
def test_concurrent_publish_preserves_existing_directory_and_rolls_back_on_error(
    tmp_path, monkeypatch, module, files_fn, _env
):
    archive = tmp_path / "assets.zip"
    digest = _make_zip(archive, files_fn())
    target = tmp_path / "raced"

    # Case 1: another process finishes installing the exact same digest mid-extract.
    orig_extract = module._extract_checked

    def racing_same_install(arc, dest):
        orig_extract(arc, dest)
        if not target.exists():
            target.mkdir()
            orig_extract(arc, target)
            (target / module.DIGEST_FILENAME).write_text(f"{digest}\n", encoding="utf-8")
            (target / "concurrent_marker.txt").write_text("winner\n", encoding="utf-8")

    monkeypatch.setattr(module, "_extract_checked", racing_same_install)
    module.ensure_assets(target, archive=archive, sha256=digest, force=False)
    assert (target / "concurrent_marker.txt").read_text(encoding="utf-8") == "winner\n"

    # Case 2: another process creates an unrelated directory mid-extract without --force.
    other_target = tmp_path / "raced_other"

    def racing_other_install(arc, dest):
        orig_extract(arc, dest)
        if not other_target.exists():
            other_target.mkdir()
            (other_target / "keep.txt").write_text("do-not-delete\n", encoding="utf-8")

    monkeypatch.setattr(module, "_extract_checked", racing_other_install)
    with pytest.raises(FileExistsError):
        module.ensure_assets(other_target, archive=archive, sha256=digest, force=False)
    assert (other_target / "keep.txt").read_text(encoding="utf-8") == "do-not-delete\n"

    # Case 3: --force swap restores previous directory if publishing the new one fails.
    monkeypatch.setattr(module, "_extract_checked", orig_extract)
    orig_rename = Path.rename

    def failing_publish_rename(self, dest):
        if self.name == "project" and Path(dest) == target:
            raise OSError("simulated rename failure")
        return orig_rename(self, dest)

    monkeypatch.setattr(Path, "rename", failing_publish_rename)
    with pytest.raises(OSError, match="simulated rename failure"):
        module.ensure_assets(target, archive=archive, sha256=digest, force=True)
    assert (target / "concurrent_marker.txt").read_text(encoding="utf-8") == "winner\n"
    assert not list(tmp_path.glob(f".{target.name}-backup-*"))

    # Case 4: if both install and rollback fail, backup survives outside TemporaryDirectory and
    # the raised RuntimeError reports the exact recovery path.
    def double_failing_rename(self, dest):
        if Path(dest) == target:
            raise OSError("simulated persistent rename failure")
        return orig_rename(self, dest)

    monkeypatch.setattr(Path, "rename", double_failing_rename)
    with pytest.raises(RuntimeError, match="Previous assets were preserved at") as exc_info:
        module.ensure_assets(target, archive=archive, sha256=digest, force=True)
    monkeypatch.setattr(Path, "rename", orig_rename)
    backups = list(tmp_path.glob(f".{target.name}-backup-*/{target.name}"))
    assert len(backups) == 1
    assert str(backups[0]) in str(exc_info.value)
    assert (backups[0] / "concurrent_marker.txt").read_text(encoding="utf-8") == "winner\n"

    # Case 5: KeyboardInterrupt immediately after backup rename finishes must preserve the backup
    # (never rmtree) and report its recovery path.
    interrupt_target = tmp_path / "raced_interrupt"
    module.ensure_assets(interrupt_target, archive=archive, sha256=digest)
    (interrupt_target / "interrupt_marker.txt").write_text("survive-sigint\n", encoding="utf-8")

    def interrupt_after_backup_rename(self, dest):
        result = orig_rename(self, dest)
        if self == interrupt_target and f".{interrupt_target.name}-backup-" in str(dest):
            raise KeyboardInterrupt("simulated interrupt right after rename")
        return result

    monkeypatch.setattr(Path, "rename", interrupt_after_backup_rename)
    with pytest.raises(RuntimeError, match="Previous assets were preserved at") as sigint_exc:
        module.ensure_assets(interrupt_target, archive=archive, sha256=digest, force=True)
    monkeypatch.setattr(Path, "rename", orig_rename)
    assert isinstance(sigint_exc.value.__cause__, KeyboardInterrupt)
    int_backups = list(tmp_path.glob(f".{interrupt_target.name}-backup-*/{interrupt_target.name}"))
    assert len(int_backups) == 1
    assert str(int_backups[0]) in str(sigint_exc.value)
    assert (int_backups[0] / "interrupt_marker.txt").read_text(encoding="utf-8") == "survive-sigint\n"


def test_supermimic_project_load_hook_installs_in_place_without_touching_project_files(
    tmp_path, monkeypatch, capsys
):
    project = tmp_path / "g1_supermimic"
    project.mkdir()
    (project / "project.gobot").write_text(
        (ROOT / "examples/g1_supermimic/project.gobot").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (project / "sentinel.py").write_text("# keep me\n", encoding="utf-8")
    files = _supermimic_fixture_files()
    (project / "g1_29dof_flat_scene.jscn").write_bytes(files["g1_29dof_flat_scene.jscn"])
    archive = tmp_path / "sm.zip"
    digest = _make_zip(archive, files)

    monkeypatch.setenv("GOBOT_PROJECT_HOOK", "1")
    monkeypatch.setenv("GOBOT_PROJECT_DIR", str(project))
    monkeypatch.setenv("GOBOT_G1_SUPERMIMIC_ASSETS_URL", archive.as_uri())
    monkeypatch.setenv("GOBOT_G1_SUPERMIMIC_ASSETS_SHA256", digest)

    assert supermimic_dl.main([]) == 0
    out = capsys.readouterr().out
    assert "GOBOT_PROGRESS " in out
    assert supermimic_dl.is_installed(project, expected_sha256=digest)
    assert (project / "project.gobot").is_file()
    assert (project / "sentinel.py").read_text(encoding="utf-8") == "# keep me\n"

    # Second hook run succeeds offline without URL.
    monkeypatch.setenv("GOBOT_G1_SUPERMIMIC_ASSETS_URL", "")
    assert supermimic_dl.main([]) == 0

    # Upgrading to a newer release digest automatically replaces managed assets in-place.
    files_v2 = _supermimic_fixture_files(b"solid v2\nendsolid v2\n")
    archive_v2 = tmp_path / "sm_v2.zip"
    digest_v2 = _make_zip(archive_v2, files_v2)
    assert digest_v2 != digest
    monkeypatch.setenv("GOBOT_G1_SUPERMIMIC_ASSETS_URL", archive_v2.as_uri())
    monkeypatch.setenv("GOBOT_G1_SUPERMIMIC_ASSETS_SHA256", digest_v2)
    assert supermimic_dl.main([]) == 0
    assert supermimic_dl.is_installed(project, expected_sha256=digest_v2)
    assert (project / "assets/supermimic/assets/pelvis.STL").read_bytes() == b"solid v2\nendsolid v2\n"
    assert (project / "sentinel.py").read_text(encoding="utf-8") == "# keep me\n"


@pytest.mark.parametrize("module,files_fn,_env", MODULES)
def test_rejects_legacy_scene_format_version(tmp_path, module, files_fn, _env):
    archive_v3 = tmp_path / "legacy_v3.zip"
    digest_v3 = _make_zip(archive_v3, files_fn(scene_version=3))
    target = tmp_path / "legacy_out"
    with pytest.raises(ValueError, match="missing required project files"):
        module.ensure_assets(target, archive=archive_v3, sha256=digest_v3)
    assert not target.exists()


def test_bundled_g1_velocity_onnx_manifest_matches_v1_scenes():
    import hashlib
    import onnxruntime as ort
    from gobot.rl.locomotion import make_velocity_env
    from gobot.rl.locomotion.manifest import apply_manifest_runtime_overrides, validate_policy
    from gobot.rl.locomotion.presets import Experiment, task_config
    from gobot.rl.policy import policy_manifest_from_onnx_metadata, scene_bundle_digest

    project = ROOT / "examples/g1_velocity"
    onnx_path = project / "policies/g1_velocity.onnx"
    sidecar_path = project / "policies/g1_velocity.onnx.manifest.json"
    verif_path = project / "policies/g1_velocity.verification.json"

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    manifest = policy_manifest_from_onnx_metadata(session.get_modelmeta().custom_metadata_map)
    assert manifest is not None
    assert json.loads(sidecar_path.read_text(encoding="utf-8")) == manifest.metadata()
    assert manifest.scene_digest == scene_bundle_digest(
        project, manifest.extras["robot_resource_path"]
    )
    expected_scene_digest = scene_bundle_digest(project, manifest.scene_path)
    assert manifest.extras["training_scene_digest"] == expected_scene_digest
    verif = json.loads(verif_path.read_text(encoding="utf-8"))
    assert verif["source_scene_digest"] == expected_scene_digest
    release_meta = verif.get("release_metadata", {})
    if "deployed_onnx_sha256" in release_meta:
        assert release_meta["deployed_onnx_sha256"] == hashlib.sha256(onnx_path.read_bytes()).hexdigest()
    if "deployed_manifest_sha256" in release_meta:
        assert release_meta["deployed_manifest_sha256"] == hashlib.sha256(sidecar_path.read_bytes()).hexdigest()

    cfg = task_config(Experiment(robot="g1", recipe="baseline", stage="rough"), play=True)
    cfg.project_path = project
    apply_manifest_runtime_overrides(cfg, manifest, play=True, restore_scene_path=True)
    env = make_velocity_env(cfg, backend="mujoco-cpu", num_envs=1, device="cpu", collect_step_extras=False)
    try:
        validate_policy(manifest, env, cfg)
        env.reset(seed=1)
        obs = np.asarray(env.get_observations()["actor"], dtype=np.float32)
        assert obs.shape[-1] == manifest.observation_spec["dim"]
        action = session.run(None, {session.get_inputs()[0].name: obs})[0]
        assert np.isfinite(action).all()
        env.step(action)
    finally:
        env.close()


def test_bundled_go1_velocity_onnx_manifest_matches_v1_scenes():
    import onnxruntime as ort
    from gobot.rl.policy import policy_manifest_from_onnx_metadata, scene_bundle_digest

    project = ROOT / "examples/go1"
    onnx_path = project / "policies/go1_velocity.onnx"
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    manifest = policy_manifest_from_onnx_metadata(session.get_modelmeta().custom_metadata_map)
    assert manifest is not None
    assert manifest.scene_path == "res://go1_scene.jscn"
    assert manifest.scene_digest == scene_bundle_digest(project, manifest.scene_path)


def _g1_track_fixture_files(
    mesh_bytes: bytes = b"solid pelvis\nendsolid pelvis\n",
    *,
    scene_version: int = 1,
    policy_bytes: bytes = b"policy-bytes",
) -> dict[str, bytes]:
    return {
        "assets/policy/config.json": json.dumps(
            {"scene_path": "res://world.jscn", "motion_file": "motion.npz"}
        ).encode(),
        "assets/policy/policy.pt": policy_bytes,
        "assets/project/motion.npz": b"PK\x05\x06" + b"\x00" * 18,
        "assets/project/project.gobot": b"{}\n",
        "assets/project/world.jscn": json.dumps({"__VERSION__": scene_version}).encode(),
        "assets/project/assets/pelvis.STL": mesh_bytes,
    }


def _make_g1_track_project(project_dir: Path, *, outer_scene_version: int = 1) -> Path:
    project_dir.mkdir(parents=True, exist_ok=True)
    (project_dir / "project.gobot").write_text(
        json.dumps({"main_scene": "res://world.jscn", "project_load_hook": "res://prepare.py"}) + "\n",
        encoding="utf-8",
    )
    (project_dir / "world.jscn").write_text(
        json.dumps(
            {
                "__VERSION__": outer_scene_version,
                "__EXT_RESOURCES__": [
                    {"__ID__": "1", "__PATH__": "res://assets/project/assets/pelvis.STL"}
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return project_dir


def _write_files(root: Path, files: dict[str, bytes]) -> None:
    for rel, data in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def test_g1_track_rejects_legacy_install_preserves_assets_and_upgrades_with_force(
    tmp_path, monkeypatch
):
    project = _make_g1_track_project(tmp_path / "g1_track")
    v3_files = _g1_track_fixture_files(b"solid v3\nendsolid v3\n", scene_version=3)
    v2_files = _g1_track_fixture_files(b"solid v2\nendsolid v2\n", scene_version=1)
    v2b_files = _g1_track_fixture_files(b"solid v2b\nendsolid v2b\n", scene_version=1)

    v3_archive = tmp_path / "g1_track_v3.zip"
    v3_digest = _make_zip(v3_archive, v3_files)
    v2_archive = tmp_path / "g1_track_v2.zip"
    v2_digest = _make_zip(v2_archive, v2_files)
    v2b_archive = tmp_path / "g1_track_v2b.zip"
    v2b_digest = _make_zip(v2b_archive, v2b_files)

    # Simulate an existing legacy v3 installation plus a user sentinel file inside assets/.
    _write_files(project, v3_files)
    sentinel = project / "assets/user_marker.txt"
    sentinel.write_text("keep-until-explicit-reinstall\n", encoding="utf-8")

    # Non-force ensure_assets must reject legacy v3 assets and leave existing files untouched.
    with pytest.raises(ValueError, match=r"unsupported scene format.*--force"):
        g1_track_prepare.ensure_assets(project, v2_archive.as_uri(), v2_digest)
    assert json.loads((project / "assets/project/world.jscn").read_text())["__VERSION__"] == 3
    assert sentinel.read_text(encoding="utf-8") == "keep-until-explicit-reinstall\n"

    # Editor project hook mode also refuses to silently accept or clobber legacy assets.
    monkeypatch.setenv("GOBOT_PROJECT_HOOK", "1")
    monkeypatch.setenv("GOBOT_PROJECT_DIR", str(project))
    monkeypatch.setenv("GOBOT_G1_TRACK_URL", v2_archive.as_uri())
    monkeypatch.setenv("GOBOT_G1_TRACK_SHA256", v2_digest)
    with pytest.raises(ValueError, match=r"unsupported scene format.*--force"):
        g1_track_prepare.main([])
    assert json.loads((project / "assets/project/world.jscn").read_text())["__VERSION__"] == 3
    assert sentinel.read_text(encoding="utf-8") == "keep-until-explicit-reinstall\n"
    monkeypatch.delenv("GOBOT_PROJECT_HOOK")
    monkeypatch.delenv("GOBOT_PROJECT_DIR")

    # Failed --force attempts (bad checksum or legacy v3 archive) must still preserve assets/.
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        g1_track_prepare.ensure_assets(project, v2_archive.as_uri(), "0" * 64, force=True)
    assert sentinel.read_text(encoding="utf-8") == "keep-until-explicit-reinstall\n"

    with pytest.raises(ValueError, match="unsupported scene format"):
        g1_track_prepare.ensure_assets(project, v3_archive.as_uri(), v3_digest, force=True)
    assert sentinel.read_text(encoding="utf-8") == "keep-until-explicit-reinstall\n"

    # Explicit force=True upgrades cleanly to the v1 deployment and records its archive digest.
    g1_track_prepare.ensure_assets(project, v2_archive.as_uri(), v2_digest, force=True)
    assert json.loads((project / "assets/project/world.jscn").read_text())["__VERSION__"] == 1
    assert (project / "assets/project/assets/pelvis.STL").read_bytes() == b"solid v2\nendsolid v2\n"
    assert (project / "assets" / g1_track_prepare.DIGEST_FILENAME).read_text(encoding="utf-8").strip() == v2_digest

    # Matching digest succeeds offline without a URL.
    g1_track_prepare.ensure_assets(project, None, v2_digest)

    # Switching to another valid v1 archive digest requires explicit force=True.
    with pytest.raises(FileExistsError, match="--force"):
        g1_track_prepare.ensure_assets(project, v2b_archive.as_uri(), v2b_digest)
    assert (project / "assets/project/assets/pelvis.STL").read_bytes() == b"solid v2\nendsolid v2\n"

    # If atomic swap fails mid-rename under force=True, previous valid assets are rolled back.
    orig_rename = Path.rename

    def failing_swap(self, dest):
        if self.parent.name.startswith(".g1-download-") and Path(dest) == project / "assets":
            raise OSError("simulated swap failure")
        return orig_rename(self, dest)

    monkeypatch.setattr(Path, "rename", failing_swap)
    with pytest.raises(OSError, match="simulated swap failure"):
        g1_track_prepare.ensure_assets(project, v2b_archive.as_uri(), v2b_digest, force=True)
    monkeypatch.setattr(Path, "rename", orig_rename)
    assert (project / "assets/project/assets/pelvis.STL").read_bytes() == b"solid v2\nendsolid v2\n"
    assert not list(project.glob(".assets-backup-*"))

    # Explicit force=True with v2b replaces v2, updates the recorded digest, and cleans up backup.
    g1_track_prepare.ensure_assets(project, v2b_archive.as_uri(), v2b_digest, force=True)
    assert (project / "assets/project/assets/pelvis.STL").read_bytes() == b"solid v2b\nendsolid v2b\n"
    assert (project / "assets" / g1_track_prepare.DIGEST_FILENAME).read_text(encoding="utf-8").strip() == v2b_digest
    assert not list(project.glob(".assets-backup-*"))


def test_g1_track_force_upgrade_preserves_backup_when_install_and_rollback_both_fail(
    tmp_path, monkeypatch
):
    project = _make_g1_track_project(tmp_path / "double_fail")
    _write_files(project, _g1_track_fixture_files(b"solid old\nendsolid old\n", scene_version=3))
    custom_note = project / "assets/custom_training_notes.txt"
    custom_note.write_text("do-not-lose\n", encoding="utf-8")

    v2_archive = tmp_path / "g1_track_v2.zip"
    v2_digest = _make_zip(v2_archive, _g1_track_fixture_files(b"solid v2\nendsolid v2\n", scene_version=1))

    # Case 1: simulated persistent rename failure on both install and rollback.
    orig_rename = Path.rename

    def double_failing_rename(self, dest):
        if Path(dest) == project / "assets":
            raise PermissionError("simulated unwritable destination")
        return orig_rename(self, dest)

    monkeypatch.setattr(Path, "rename", double_failing_rename)
    with pytest.raises(RuntimeError, match="Previous assets were preserved at") as exc_info:
        g1_track_prepare.ensure_assets(project, v2_archive.as_uri(), v2_digest, force=True)
    monkeypatch.setattr(Path, "rename", orig_rename)

    backups = list(project.glob(".assets-backup-*/assets"))
    assert len(backups) == 1
    backup_path = backups[0]
    assert str(backup_path) in str(exc_info.value)
    assert not (project / "assets").exists()
    assert (backup_path / "custom_training_notes.txt").read_text(encoding="utf-8") == "do-not-lose\n"
    assert json.loads((backup_path / "project/world.jscn").read_text())["__VERSION__"] == 3

    # Case 2: real filesystem unwritable parent right after moving assets to backup (non-root POSIX).
    if hasattr(os, "geteuid") and os.geteuid() != 0:
        fs_project = _make_g1_track_project(tmp_path / "fs_double_fail")
        _write_files(fs_project, _g1_track_fixture_files(b"solid old\nendsolid old\n", scene_version=3))
        (fs_project / "assets/custom_fs_note.txt").write_text("survive-chmod\n", encoding="utf-8")

        def chmod_after_backup(self, dest):
            result = orig_rename(self, dest)
            if self == fs_project / "assets" and ".assets-backup-" in str(dest):
                fs_project.chmod(0o555)
            return result

        monkeypatch.setattr(Path, "rename", chmod_after_backup)
        try:
            with pytest.raises(RuntimeError, match="Previous assets were preserved at") as fs_exc:
                g1_track_prepare.ensure_assets(fs_project, v2_archive.as_uri(), v2_digest, force=True)
            fs_backups = list(fs_project.glob(".assets-backup-*/assets"))
            assert len(fs_backups) == 1
            assert str(fs_backups[0]) in str(fs_exc.value)
            assert (fs_backups[0] / "custom_fs_note.txt").read_text(encoding="utf-8") == "survive-chmod\n"
        finally:
            monkeypatch.setattr(Path, "rename", orig_rename)
            fs_project.chmod(0o755)

    # Case 3: KeyboardInterrupt immediately after backup rename completes must preserve the backup
    # and report its recovery path (never rmtree a non-empty backup container).
    int_project = _make_g1_track_project(tmp_path / "interrupt_after_backup")
    _write_files(int_project, _g1_track_fixture_files(b"solid old\nendsolid old\n", scene_version=3))
    (int_project / "assets/custom_interrupt_note.txt").write_text("survive-interrupt\n", encoding="utf-8")

    def interrupt_after_backup(self, dest):
        result = orig_rename(self, dest)
        if self == int_project / "assets" and ".assets-backup-" in str(dest):
            raise KeyboardInterrupt("simulated interrupt after rename")
        return result

    monkeypatch.setattr(Path, "rename", interrupt_after_backup)
    with pytest.raises(RuntimeError, match="Previous assets were preserved at") as int_exc:
        g1_track_prepare.ensure_assets(int_project, v2_archive.as_uri(), v2_digest, force=True)
    monkeypatch.setattr(Path, "rename", orig_rename)
    assert isinstance(int_exc.value.__cause__, KeyboardInterrupt)
    int_backups = list(int_project.glob(".assets-backup-*/assets"))
    assert len(int_backups) == 1
    assert str(int_backups[0]) in str(int_exc.value)
    assert (int_backups[0] / "custom_interrupt_note.txt").read_text(encoding="utf-8") == "survive-interrupt\n"

    # Case 4: Failure BEFORE backup rename completes removes only the empty backup container.
    pre_fail_project = _make_g1_track_project(tmp_path / "fail_before_backup")
    _write_files(pre_fail_project, _g1_track_fixture_files(b"solid old\nendsolid old\n", scene_version=3))
    (pre_fail_project / "assets/pre_fail_note.txt").write_text("still-at-origin\n", encoding="utf-8")

    def fail_before_backup(self, dest):
        if self == pre_fail_project / "assets" and ".assets-backup-" in str(dest):
            raise PermissionError("simulated pre-backup rename failure")
        return orig_rename(self, dest)

    monkeypatch.setattr(Path, "rename", fail_before_backup)
    with pytest.raises(PermissionError, match="simulated pre-backup rename failure"):
        g1_track_prepare.ensure_assets(pre_fail_project, v2_archive.as_uri(), v2_digest, force=True)
    monkeypatch.setattr(Path, "rename", orig_rename)
    assert not list(pre_fail_project.glob(".assets-backup-*"))
    assert (pre_fail_project / "assets/pre_fail_note.txt").read_text(encoding="utf-8") == "still-at-origin\n"


def test_g1_track_rejects_fresh_legacy_archive_and_preserves_custom_v1_install(tmp_path):
    fresh = _make_g1_track_project(tmp_path / "fresh")
    v3_archive = tmp_path / "legacy_v3.zip"
    v3_digest = _make_zip(v3_archive, _g1_track_fixture_files(scene_version=3))
    with pytest.raises(ValueError, match="unsupported scene format"):
        g1_track_prepare.ensure_assets(fresh, v3_archive.as_uri(), v3_digest)
    assert not (fresh / "assets").exists()

    # A custom user-prepared v1 deployment has no .asset_archive_sha256 marker and must be accepted
    # offline without being overwritten when ensure_assets runs with the default release digest.
    custom = _make_g1_track_project(tmp_path / "custom")
    _write_files(custom, _g1_track_fixture_files(scene_version=1, policy_bytes=b"custom-user-policy"))
    v2_archive = tmp_path / "official_v2.zip"
    v2_digest = _make_zip(v2_archive, _g1_track_fixture_files(scene_version=1, policy_bytes=b"official"))
    g1_track_prepare.ensure_assets(custom, v2_archive.as_uri(), v2_digest)
    assert (custom / "assets/policy/policy.pt").read_bytes() == b"custom-user-policy"


def test_g1_track_cli_force_upgrade_existing_output_dir(tmp_path):
    project = _make_g1_track_project(tmp_path / "existing_cli")
    _write_files(project, _g1_track_fixture_files(b"solid v3\nendsolid v3\n", scene_version=3))
    v2_archive = tmp_path / "g1_track_v2.zip"
    v2_digest = _make_zip(v2_archive, _g1_track_fixture_files(b"solid v2\nendsolid v2\n", scene_version=1))

    with pytest.raises(SystemExit):
        g1_track_prepare.main(
            ["--output", str(project), "--archive", str(v2_archive), "--sha256", v2_digest]
        )
    assert json.loads((project / "assets/project/world.jscn").read_text())["__VERSION__"] == 3

    g1_track_prepare.main(
        ["--output", str(project), "--archive", str(v2_archive), "--sha256", v2_digest, "--force"]
    )
    assert json.loads((project / "assets/project/world.jscn").read_text())["__VERSION__"] == 1
    assert (project / "assets/project/assets/pelvis.STL").read_bytes() == b"solid v2\nendsolid v2\n"


def _resolve_real_release_archive(filename: str) -> Path:
    dist_dir = Path(
        os.environ.get("GOBOT_EXAMPLE_ASSETS_DIST_DIR", str(ROOT / "dist/example-assets/v2"))
    )
    archive_path = dist_dir / filename
    require_archives = os.environ.get("GOBOT_REQUIRE_EXAMPLE_ASSET_ARCHIVES", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    if not archive_path.is_file():
        message = (
            f"Real release archive not found: {archive_path} "
            "(set GOBOT_EXAMPLE_ASSETS_DIST_DIR to the staged archive directory)"
        )
        if require_archives:
            pytest.fail(message)
        pytest.skip(message)
    return archive_path


def test_real_release_archive_resolver_skips_or_fails_when_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("GOBOT_EXAMPLE_ASSETS_DIST_DIR", str(tmp_path / "missing"))
    monkeypatch.delenv("GOBOT_REQUIRE_EXAMPLE_ASSET_ARCHIVES", raising=False)
    with pytest.raises(pytest.skip.Exception):
        _resolve_real_release_archive("g1-track-deployment.zip")

    monkeypatch.setenv("GOBOT_REQUIRE_EXAMPLE_ASSET_ARCHIVES", "1")
    with pytest.raises(pytest.fail.Exception):
        _resolve_real_release_archive("g1-track-deployment.zip")


@pytest.mark.parametrize(
    "archive_kind,archive_name",
    [
        pytest.param("supermimic", "g1-supermimic-assets.zip", id="g1_supermimic"),
        pytest.param("motion_amp", "g1-motion-amp-assets.zip", id="g1_motion_amp"),
        pytest.param("g1_track", "g1-track-deployment.zip", id="g1_track"),
    ],
)
def test_real_release_archive(tmp_path, archive_kind, archive_name):
    archive_path = _resolve_real_release_archive(archive_name)

    if archive_kind == "supermimic":
        sm_target = tmp_path / "supermimic"
        supermimic_dl.ensure_assets(sm_target, archive=archive_path)
        assert supermimic_dl.is_installed(sm_target, expected_sha256=supermimic_dl.ASSET_SHA256)
        assert (sm_target / "assets/supermimic/LICENSE-G1.txt").is_file()
        assert (sm_target / "assets/supermimic/NOTICE.txt").is_file()
        assert (sm_target / "assets/supermimic/policy.pt").is_file()
        assert (sm_target / "assets/supermimic/demo_motions/manifest.json").is_file()
        import gobot
        from gobot.rl.supermimic.play.playback import create as create_supermimic_playback

        scene_doc = json.loads((sm_target / "g1_29dof_flat_scene.jscn").read_text(encoding="utf-8"))
        assert scene_doc["__VERSION__"] == gobot.SCENE_DOCUMENT_VERSION
        ctx = gobot.app.create_context()
        try:
            ctx.set_project_path(str(sm_target))
            ctx.load_scene("res://g1_29dof_flat_scene.jscn")
            assert ctx.root is not None
        finally:
            ctx.clear_scene()
        provider = create_supermimic_playback(
            sm_target / "assets/supermimic/policy.pt",
            sm_target / "assets/supermimic/demo_motions",
            sm_target,
            device="cpu",
            backend="mujoco-cpu",
            clip_index=0,
        )
        try:
            provider.step(nsteps=2)
            assert np.isfinite(provider.arrays["policy"]).all()
            assert provider.arrays["status"][0, 8] == 0.0
        finally:
            provider.close()
        return

    if archive_kind == "motion_amp":
        amp_target = tmp_path / "motion_amp"
        motion_amp_dl.ensure_assets(amp_target, archive=archive_path)
        assert motion_amp_dl.is_installed(amp_target, expected_sha256=motion_amp_dl.ASSET_SHA256)
        import gobot
        import torch
        from gobot.rl.checkpoint_policy import CheckpointPolicy
        from gobot.rl.motion_amp import MotionAMPEnv
        from gobot.rl.motion_amp.training import validate_manifest
        from gobot.rl.policy import policy_manifest_from_checkpoint, scene_bundle_digest

        scene_doc = json.loads((amp_target / "world.jscn").read_text(encoding="utf-8"))
        assert scene_doc["__VERSION__"] == gobot.SCENE_DOCUMENT_VERSION
        ckpt = torch.load(amp_target / "policies/actor_eval.pt", map_location="cpu", weights_only=True)
        manifest = policy_manifest_from_checkpoint(ckpt)
        assert manifest is not None
        assert manifest.scene_digest == scene_bundle_digest(amp_target, "res://world.jscn")
        env = MotionAMPEnv(amp_target, num_envs=1, backend="mujoco-cpu", device="cpu", seed=1001)
        try:
            validated = validate_manifest(ckpt, env)
            policy = CheckpointPolicy(ckpt["actor_state_dict"], validated).eval()
            state = env.reset(seed=1001)
            with torch.no_grad():
                for _ in range(2):
                    action = policy(state.obs["actor"])
                    assert torch.isfinite(action).all()
                    state = env.step(action)
                    assert bool(state.info["transition_observation"]["valid"].all())
        finally:
            env.close()
        return

    assert archive_kind == "g1_track"
    trk_target = tmp_path / "g1_track"
    trk_target.mkdir()
    for name in g1_track_prepare.PROJECT_FILES:
        shutil.copy2(ROOT / "examples/g1_track" / name, trk_target / name)
    g1_track_prepare.ensure_assets(
        trk_target, archive_path.as_uri(), g1_track_prepare.DEPLOYMENT_SHA256
    )
    import gobot
    import torch
    from gobot.rl.tracking.inference import load_policy as load_tracking_policy

    scene_path = trk_target / "assets/project/world.jscn"
    scene_doc = json.loads(scene_path.read_text(encoding="utf-8"))
    assert scene_doc["__VERSION__"] == gobot.SCENE_DOCUMENT_VERSION
    env, wrapper, policy = load_tracking_policy(
        trk_target / "assets/policy/policy.pt",
        backend="mujoco-cpu",
        project_path=trk_target / "assets/project",
    )
    try:
        env.reset()
        with torch.no_grad():
            for _ in range(2):
                action = policy(wrapper.get_observations())
                assert torch.isfinite(action).all()
                env.step(action)
    finally:
        env.close()

    # Verify legacy v3 installation is rejected without --force and upgraded cleanly with --force.
    legacy_doc = dict(scene_doc)
    legacy_doc["__VERSION__"] = 3
    scene_path.write_text(json.dumps(legacy_doc), encoding="utf-8")
    (trk_target / "assets" / g1_track_prepare.DIGEST_FILENAME).unlink()
    with pytest.raises(ValueError, match=r"unsupported scene format.*--force"):
        g1_track_prepare.ensure_assets(
            trk_target, archive_path.as_uri(), g1_track_prepare.DEPLOYMENT_SHA256
        )
    assert json.loads(scene_path.read_text(encoding="utf-8"))["__VERSION__"] == 3

    g1_track_prepare.ensure_assets(
        trk_target, archive_path.as_uri(), g1_track_prepare.DEPLOYMENT_SHA256, force=True
    )
    assert json.loads(scene_path.read_text(encoding="utf-8"))["__VERSION__"] == gobot.SCENE_DOCUMENT_VERSION
    env, wrapper, policy = load_tracking_policy(
        trk_target / "assets/policy/policy.pt",
        backend="mujoco-cpu",
        project_path=trk_target / "assets/project",
    )
    try:
        env.reset()
        with torch.no_grad():
            action = policy(wrapper.get_observations())
            assert torch.isfinite(action).all()
    finally:
        env.close()
