"""Download and verify the G1 motion-AMP Gobot project and evaluation weights."""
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

ASSET_URL = (
    "https://github.com/RobSimulatorGroup/gobot-example-assets/releases/download/"
    "g1-motion-amp-assets-v2/g1-motion-amp-assets.zip"
)
ASSET_SHA256 = "42d5d1ee6e5068940760523b2bc55d4488fb60ad654979f100f8d59ec8cc9419"
PROFILE_SCHEMA = "gobot_motion_amp_export_v1"
SCENE_FORMAT_VERSION = 1
DEFAULT_OUTPUT = Path("examples/g1_velocity/assets/mimickit/gobot")
DIGEST_FILENAME = ".asset_archive_sha256"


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
        "GOBOT_G1_MOTION_AMP_ASSETS_SHA256", ASSET_SHA256
    )
    return _normalize_sha256(raw)


def is_installed(target: Path, *, expected_sha256: str | None = None) -> bool:
    """Check that target holds a complete G1 motion-AMP project and assets."""
    target = Path(target)
    required = (
        target / "project.gobot",
        target / "world.jscn",
        target / "motion_amp/motions.npz",
        target / "motion_amp/profile.json",
        target / "motion_amp/LICENSE-G1.txt",
        target / "policies/actor_eval.pt",
    )
    if not all(path.is_file() for path in required):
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
        profile = json.loads((target / "motion_amp/profile.json").read_text(encoding="utf-8"))
        scene = json.loads((target / "world.jscn").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if profile.get("schema") != PROFILE_SCHEMA:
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
    _report_progress(0, 0, "Connecting to G1 motion-AMP assets")
    request = Request(url, headers={"User-Agent": "Gobot asset downloader"})
    with urlopen(request, timeout=60) as response, destination.open("wb") as output:
        total = int(response.headers.get("Content-Length") or 0)
        received = 0
        while block := response.read(1024 * 1024):
            output.write(block)
            digest.update(block)
            received += len(block)
            _report_progress(received, total, "Downloading G1 motion-AMP assets")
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
def _install_lock(target: Path):
    target.parent.mkdir(parents=True, exist_ok=True)
    lock_path = target.parent / f".{target.name}.lock"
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


def _publish_directory(
    unpacked: Path,
    target: Path,
    *,
    expected_sha: str,
    force: bool,
) -> None:
    with _install_lock(target):
        if not force and is_installed(target, expected_sha256=expected_sha):
            return
        if target.exists() or target.is_symlink():
            if not force:
                raise FileExistsError(
                    f"Target already exists with different contents: {target}. "
                    "Pass --force to replace it or choose another --output directory."
                )
            backup_container = Path(
                tempfile.mkdtemp(dir=target.parent, prefix=f".{target.name}-backup-")
            )
            backup_path = backup_container / target.name
            try:
                target.rename(backup_path)
            except BaseException as backup_error:
                if backup_path.exists() or backup_path.is_symlink():
                    raise RuntimeError(
                        f"Interrupted while backing up '{target}' ({backup_error!r}). "
                        f"Previous assets were preserved at '{backup_path}'."
                    ) from backup_error
                _remove_empty_dir(backup_container)
                raise
            try:
                unpacked.rename(target)
            except BaseException as install_error:
                if not target.exists() and not target.is_symlink():
                    try:
                        backup_path.rename(target)
                    except BaseException as rollback_error:
                        if backup_path.exists() or backup_path.is_symlink():
                            raise RuntimeError(
                                f"Failed to replace '{target}' ({install_error!r}) and rollback failed "
                                f"({rollback_error!r}). Previous assets were preserved at '{backup_path}'."
                            ) from install_error
                        _remove_empty_dir(backup_container)
                        raise
                    _remove_empty_dir(backup_container)
                    raise
                raise RuntimeError(
                    f"Failed to replace '{target}' ({install_error!r}) and could not restore backup "
                    f"because '{target}' already exists. Previous assets were preserved at '{backup_path}'."
                ) from install_error
            shutil.rmtree(backup_container)
        else:
            unpacked.rename(target)


def ensure_assets(
    target: Path = DEFAULT_OUTPUT,
    *,
    url: str | None = None,
    sha256: str | None = None,
    archive: Path | None = None,
    force: bool = False,
) -> Path:
    """Install the G1 motion-AMP project and evaluation actor with SHA-256 verification."""
    expected_sha = _resolve_expected_sha256(sha256)
    resolved_url = url if url is not None else os.environ.get(
        "GOBOT_G1_MOTION_AMP_ASSETS_URL", ASSET_URL
    )
    target = Path(target).expanduser().resolve()
    if not force:
        if is_installed(target, expected_sha256=expected_sha):
            return target
        if target.exists():
            raise FileExistsError(
                f"Target exists but does not match expected motion-AMP assets ({expected_sha[:12]}): "
                f"{target}. Pass --force to replace it or choose another --output directory."
            )

    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=target.parent, prefix=".g1-motion-amp-", ignore_cleanup_errors=True
    ) as tmp:
        stage_root = Path(tmp)
        if archive is not None:
            archive_path = Path(archive).expanduser().resolve()
            actual_sha = _sha256_file(archive_path)
        else:
            if not resolved_url:
                raise FileNotFoundError(
                    "G1 motion-AMP assets are missing. Set GOBOT_G1_MOTION_AMP_ASSETS_URL "
                    "or pass --url / --archive."
                )
            archive_path = stage_root / "g1-motion-amp-assets.zip"
            actual_sha = _download(resolved_url, archive_path)
        if actual_sha != expected_sha:
            raise ValueError(
                f"G1 motion-AMP asset SHA-256 mismatch: expected {expected_sha}, "
                f"got {actual_sha}"
            )
        unpacked = stage_root / "project"
        unpacked.mkdir()
        _extract_checked(archive_path, unpacked)
        (unpacked / DIGEST_FILENAME).write_text(f"{actual_sha}\n", encoding="utf-8")
        if not is_installed(unpacked, expected_sha256=expected_sha):
            raise ValueError("Downloaded motion-AMP archive is missing required project files")
        _publish_directory(
            unpacked, target, expected_sha=expected_sha, force=force
        )
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Destination project directory (default: examples/g1_velocity/assets/mimickit/gobot)",
    )
    parser.add_argument("--url", help="Override release archive URL")
    parser.add_argument("--sha256", help="Override expected SHA-256 digest")
    parser.add_argument("--archive", type=Path, help="Install from a local ZIP archive")
    parser.add_argument("--force", action="store_true", help="Replace an existing target directory")
    args = parser.parse_args(argv)
    installed = ensure_assets(
        args.output,
        url=args.url,
        sha256=args.sha256,
        archive=args.archive,
        force=args.force,
    )
    print(f"G1 motion-AMP assets ready: {installed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
