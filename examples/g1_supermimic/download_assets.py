"""Download and verify the pre-authored G1 SuperMimic Gobot scene project."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from urllib.request import Request, urlopen
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ASSET_URL = (
    "https://github.com/RobSimulatorGroup/gobot-example-assets/releases/download/"
    "g1-supermimic-assets-v2/g1-supermimic-assets.zip"
)
ASSET_SHA256 = "5acdb80c52ccac9651a07b8c548d8feb79bb057010a3f44d8bb32de45c5b054c"
MODEL_PROTOCOL = "gobot_supermimic_official_model_v1"
SCENE_FORMAT_VERSION = 1
DEFAULT_OUTPUT = HERE
DIGEST_FILENAME = "assets/supermimic/.asset_archive_sha256"


def _report_progress(current: int, total: int, message: str) -> None:
    if os.environ.get("GOBOT_PROJECT_HOOK") == "1":
        payload = json.dumps(
            {"current": current, "total": total, "message": message},
            separators=(",", ":"),
        )
        print(f"GOBOT_PROGRESS {payload}", flush=True)


def _normalize_sha256(value: str) -> str:
    digest = str(value).strip().lower()
    if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
        raise ValueError(
            "Expected SHA-256 digest must be a 64-character hex string; "
            "verification cannot be skipped."
        )
    return digest


def _resolve_expected_sha256(sha256: str | None) -> str:
    raw = sha256 if sha256 is not None else os.environ.get(
        "GOBOT_G1_SUPERMIMIC_ASSETS_SHA256", ASSET_SHA256
    )
    return _normalize_sha256(raw)


def is_installed(target: Path, *, expected_sha256: str | None = None) -> bool:
    """Check that target holds a complete, audited official SuperMimic project."""
    target = Path(target)
    scene_path = target / "g1_29dof_flat_scene.jscn"
    profile_path = target / "assets/supermimic/robot_profile.json"
    audit_path = target / "assets/supermimic/world_physics_audit.json"
    license_path = target / "assets/supermimic/LICENSE-G1.txt"
    policy_path = target / "assets/supermimic/policy.pt"
    demo_manifest_path = target / "assets/supermimic/demo_motions/manifest.json"
    if not (
        scene_path.is_file()
        and profile_path.is_file()
        and audit_path.is_file()
        and license_path.is_file()
        and policy_path.is_file()
        and demo_manifest_path.is_file()
    ):
        return False
    if expected_sha256 is not None:
        digest_path = target / DIGEST_FILENAME
        if not digest_path.is_file():
            return False
        try:
            recorded = digest_path.read_text(encoding="utf-8").strip().lower()
        except OSError:
            return False
        if recorded != expected_sha256.lower():
            return False
    try:
        profile = json.loads(profile_path.read_text(encoding="utf-8"))
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        scene = json.loads(scene_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if profile.get("protocol") != MODEL_PROTOCOL or audit.get("passed") is not True:
        return False
    scene_version = scene.get("__VERSION__")
    if type(scene_version) is not int or scene_version != SCENE_FORMAT_VERSION:
        return False
    for resource in scene.get("__EXT_RESOURCES__", ()):
        rel = str(resource.get("__PATH__", ""))
        if rel.startswith("res://"):
            if not (target / rel.removeprefix("res://")).is_file():
                return False
    return True


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _download(url: str, destination: Path) -> str:
    digest = hashlib.sha256()
    _report_progress(0, 0, "Connecting to G1 SuperMimic assets")
    request = Request(url, headers={"User-Agent": "Gobot asset downloader"})
    with urlopen(request, timeout=60) as response, destination.open("wb") as output:
        total = int(response.headers.get("Content-Length") or 0)
        received = 0
        while block := response.read(1024 * 1024):
            output.write(block)
            digest.update(block)
            received += len(block)
            _report_progress(received, total, "Downloading G1 SuperMimic assets")
    return digest.hexdigest()


def _extract_checked(archive: Path, destination: Path) -> None:
    root = destination.resolve()
    with ZipFile(archive) as bundle:
        members = [info for info in bundle.infolist() if not info.is_dir()]
        for info in members:
            member_path = Path(info.filename)
            if member_path.is_absolute() or ".." in member_path.parts:
                raise ValueError(f"Invalid archive member path: {info.filename}")
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError(f"Archive symlinks are not allowed: {info.filename}")
            target = (root / member_path).resolve()
            if not target.is_relative_to(root):
                raise ValueError(f"Archive member escapes target directory: {info.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(info) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output)


@contextmanager
def _install_lock(lock_path: Path):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _remove_empty_dir(path: Path) -> None:
    try:
        path.rmdir()
    except OSError:
        pass


def _swap_directory(
    source_dir: Path,
    dest_dir: Path,
    *,
    force: bool,
) -> None:
    if dest_dir.exists() or dest_dir.is_symlink():
        if not force:
            raise FileExistsError(
                f"Target already exists with different contents: {dest_dir}. "
                "Pass --force to replace it or choose another --output directory."
            )
        backup_container = Path(
            tempfile.mkdtemp(dir=dest_dir.parent, prefix=f".{dest_dir.name}-backup-")
        )
        backup_path = backup_container / dest_dir.name
        try:
            dest_dir.rename(backup_path)
        except BaseException as backup_error:
            if backup_path.exists() or backup_path.is_symlink():
                raise RuntimeError(
                    f"Interrupted while backing up '{dest_dir}' ({backup_error!r}). "
                    f"Previous assets were preserved at '{backup_path}'."
                ) from backup_error
            _remove_empty_dir(backup_container)
            raise
        try:
            source_dir.rename(dest_dir)
        except BaseException as install_error:
            if not dest_dir.exists() and not dest_dir.is_symlink():
                try:
                    backup_path.rename(dest_dir)
                except BaseException as rollback_error:
                    if backup_path.exists() or backup_path.is_symlink():
                        raise RuntimeError(
                            f"Failed to replace '{dest_dir}' ({install_error!r}) and rollback failed "
                            f"({rollback_error!r}). Previous assets were preserved at '{backup_path}'."
                        ) from install_error
                    _remove_empty_dir(backup_container)
                    raise
                _remove_empty_dir(backup_container)
                raise
            raise RuntimeError(
                f"Failed to replace '{dest_dir}' ({install_error!r}) and could not restore backup "
                f"because '{dest_dir}' already exists. Previous assets were preserved at '{backup_path}'."
            ) from install_error
        shutil.rmtree(backup_container)
    else:
        source_dir.rename(dest_dir)


def _publish_directory(
    unpacked: Path,
    target: Path,
    *,
    expected_sha: str,
    force: bool,
    in_place_project: bool,
) -> None:
    if in_place_project:
        assets_dest = target / "assets/supermimic"
        lock_path = target / "assets/.supermimic.lock"
        with _install_lock(lock_path):
            if not force and is_installed(target, expected_sha256=expected_sha):
                return
            _swap_directory(
                unpacked / "assets/supermimic",
                assets_dest,
                force=force,
            )
            scene_dest = target / "g1_29dof_flat_scene.jscn"
            if not scene_dest.is_file():
                shutil.copy2(unpacked / "g1_29dof_flat_scene.jscn", scene_dest)
        return

    lock_path = target.parent / f".{target.name}.lock"
    with _install_lock(lock_path):
        if not force and is_installed(target, expected_sha256=expected_sha):
            return
        _swap_directory(unpacked, target, force=force)


def ensure_assets(
    target: Path = DEFAULT_OUTPUT,
    *,
    url: str | None = None,
    sha256: str | None = None,
    archive: Path | None = None,
    force: bool = False,
) -> Path:
    """Install the G1 SuperMimic Gobot project into target with SHA-256 verification."""
    expected_sha = _resolve_expected_sha256(sha256)
    resolved_url = url if url is not None else os.environ.get(
        "GOBOT_G1_SUPERMIMIC_ASSETS_URL", ASSET_URL
    )
    target = Path(target).expanduser().resolve()
    in_place_project = (target / "project.gobot").is_file()
    conflict_path = target / "assets/supermimic" if in_place_project else target
    if not force:
        if is_installed(target, expected_sha256=expected_sha):
            return target
        if conflict_path.exists():
            raise FileExistsError(
                f"Target exists but does not match expected SuperMimic assets ({expected_sha[:12]}): "
                f"{conflict_path}. Pass --force to replace it or choose another --output directory."
            )

    stage_parent = target / "assets" if in_place_project else target.parent
    stage_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=stage_parent, prefix=".g1-supermimic-", ignore_cleanup_errors=True
    ) as tmp:
        stage_root = Path(tmp)
        if archive is not None:
            archive_path = Path(archive).expanduser().resolve()
            actual_sha = _sha256_file(archive_path)
        else:
            if not resolved_url:
                raise FileNotFoundError(
                    "G1 SuperMimic assets are missing. Set GOBOT_G1_SUPERMIMIC_ASSETS_URL "
                    "or pass --url / --archive."
                )
            archive_path = stage_root / "g1-supermimic-assets.zip"
            actual_sha = _download(resolved_url, archive_path)
        if actual_sha != expected_sha:
            raise ValueError(
                f"G1 SuperMimic asset SHA-256 mismatch: expected {expected_sha}, "
                f"got {actual_sha}"
            )
        unpacked = stage_root / "project"
        unpacked.mkdir()
        _extract_checked(archive_path, unpacked)
        digest_file = unpacked / DIGEST_FILENAME
        digest_file.parent.mkdir(parents=True, exist_ok=True)
        digest_file.write_text(f"{actual_sha}\n", encoding="utf-8")
        if not is_installed(unpacked, expected_sha256=expected_sha):
            raise ValueError("Downloaded SuperMimic archive is missing required project files")
        _publish_directory(
            unpacked,
            target,
            expected_sha=expected_sha,
            force=force,
            in_place_project=in_place_project,
        )
    return target


def main(argv: list[str] | None = None) -> int:
    if os.environ.get("GOBOT_PROJECT_HOOK") == "1":
        project_dir = Path(os.environ.get("GOBOT_PROJECT_DIR", str(HERE)))
        expected_sha = _resolve_expected_sha256(None)
        if is_installed(project_dir, expected_sha256=expected_sha):
            return 0
        managed_upgrade = (
            (project_dir / DIGEST_FILENAME).is_file()
            or (project_dir / "assets/supermimic/world_physics_audit.json").is_file()
        )
        ensure_assets(project_dir, sha256=expected_sha, force=managed_upgrade)
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Destination project directory (default: examples/g1_supermimic)",
    )
    parser.add_argument("--url", help="Override release archive URL")
    parser.add_argument("--sha256", help="Override expected SHA-256 digest")
    parser.add_argument("--archive", type=Path, help="Install from a local ZIP archive")
    parser.add_argument("--force", action="store_true", help="Replace existing assets or target")
    args = parser.parse_args(argv)
    installed = ensure_assets(
        args.output,
        url=args.url,
        sha256=args.sha256,
        archive=args.archive,
        force=args.force,
    )
    print(f"G1 SuperMimic assets ready: {installed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
