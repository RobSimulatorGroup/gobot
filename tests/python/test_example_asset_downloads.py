"""Tests for SHA-256-verified example asset download hooks."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from examples.g1_supermimic import download_assets as supermimic_dl
from examples.g1_velocity.mimickit import download_assets as motion_amp_dl

ROOT = Path(__file__).resolve().parents[2]


def _make_zip(path: Path, files: dict[str, bytes]) -> str:
    with ZipFile(path, "w") as bundle:
        for name, data in files.items():
            bundle.writestr(name, data)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _supermimic_fixture_files(mesh_bytes: bytes = b"solid pelvis\nendsolid pelvis\n") -> dict[str, bytes]:
    scene = {
        "__EXT_RESOURCES__": [
            {"__ID__": "1", "__PATH__": "res://assets/supermimic/assets/pelvis.STL"}
        ]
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


def _motion_amp_fixture_files(mesh_bytes: bytes = b"solid pelvis\nendsolid pelvis\n") -> dict[str, bytes]:
    scene = {
        "__EXT_RESOURCES__": [
            {"__ID__": "1", "__PATH__": "res://motion_amp/source/meshes/pelvis.STL"}
        ]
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


def test_real_release_archives_if_present(tmp_path):
    sm_zip = ROOT / "dist/example-assets/g1-supermimic-assets.zip"
    if sm_zip.is_file():
        sm_target = tmp_path / "supermimic"
        supermimic_dl.ensure_assets(sm_target, archive=sm_zip)
        assert supermimic_dl.is_installed(sm_target, expected_sha256=supermimic_dl.ASSET_SHA256)
        assert (sm_target / "assets/supermimic/LICENSE-G1.txt").is_file()
        assert (sm_target / "assets/supermimic/NOTICE.txt").is_file()
        assert (sm_target / "assets/supermimic/policy.pt").is_file()
        assert (sm_target / "assets/supermimic/demo_motions/manifest.json").is_file()
        import gobot
        ctx = gobot.app.create_context()
        try:
            ctx.set_project_path(str(sm_target))
            ctx.load_scene("res://g1_29dof_flat_scene.jscn")
            assert ctx.root is not None
        finally:
            ctx.clear_scene()

    amp_zip = ROOT / "dist/example-assets/g1-motion-amp-assets.zip"
    if amp_zip.is_file():
        amp_target = tmp_path / "motion_amp"
        motion_amp_dl.ensure_assets(amp_target, archive=amp_zip)
        assert motion_amp_dl.is_installed(amp_target, expected_sha256=motion_amp_dl.ASSET_SHA256)
        import torch
        from gobot.rl.policy import policy_manifest_from_checkpoint, scene_bundle_digest
        ckpt = torch.load(amp_target / "policies/actor_eval.pt", map_location="cpu", weights_only=False)
        manifest = policy_manifest_from_checkpoint(ckpt)
        assert manifest is not None
        assert manifest.scene_digest == scene_bundle_digest(amp_target, "res://world.jscn")
