"""Install one exported tracking policy and its prepared motion project locally."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
try:
    import fcntl
except ImportError:  # pragma: no cover - POSIX lock helper
    fcntl = None
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile


HERE = Path(__file__).resolve().parent
DEPLOYMENT_URL = ("https://github.com/RobSimulatorGroup/gobot-example-assets/releases/download/"
                  "g1-track-dance2-v2/g1-track-deployment.zip")
DEPLOYMENT_SHA256 = "1b7dd2d3ce736a25f9115b155cb068d2cbe710040d0a2b25fc6a1e4b89121fc9"
SCENE_FORMAT_VERSION = 1
DIGEST_FILENAME = ".asset_archive_sha256"
PROJECT_FILES = ("world.jscn", "play.json", "play.py", "project.gobot", "prepare.py", "README.md")


def report_progress(current, total, message):
    if os.environ.get("GOBOT_PROJECT_HOOK") == "1":
        print("GOBOT_PROGRESS " + json.dumps(dict(current=current, total=total, message=message)),
              flush=True)


def _normalize_optional_sha256(sha256: str | None) -> str | None:
    if not sha256:
        return None
    digest = str(sha256).strip().lower()
    if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
        raise ValueError("Expected SHA-256 digest must be a 64-character hex string.")
    return digest


def _reinstall_hint(assets: Path) -> str:
    return (
        "Existing assets were preserved. Reinstall with --force "
        "(for example: 'python examples/g1_track/prepare.py --force' or "
        "'python -m gobot.examples.g1_track.prepare --force'), choose a fresh --output directory, "
        f"or remove {assets} and reopen the project."
    )


def _validate_scene_file(scene_path: Path, *, assets: Path | None = None) -> None:
    try:
        doc = json.loads(scene_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        if assets is not None:
            raise ValueError(
                f"Existing G1 Track scene '{scene_path}' is not valid JSON ({error}). "
                + _reinstall_hint(assets)
            ) from error
        raise ValueError(
            f"G1 tracking deployment scene '{scene_path.name}' is not valid JSON: {error}"
        ) from error
    if not isinstance(doc, dict):
        if assets is not None:
            raise ValueError(
                f"Existing G1 Track scene '{scene_path}' must be a JSON object. "
                + _reinstall_hint(assets)
            )
        raise ValueError(f"G1 tracking deployment scene '{scene_path.name}' must be a JSON object")
    version = doc.get("__VERSION__")
    if type(version) is not int or version != SCENE_FORMAT_VERSION:
        if assets is not None:
            raise ValueError(
                f"Existing G1 Track assets at {assets} use unsupported scene format "
                f"__VERSION__={version!r} in '{scene_path}' (expected {SCENE_FORMAT_VERSION}). "
                + _reinstall_hint(assets)
            )
        raise ValueError(
            f"G1 tracking deployment uses unsupported scene format "
            f"__VERSION__={version!r} in '{scene_path.name}' (expected {SCENE_FORMAT_VERSION})."
        )


def _resolve_scene_path(assets: Path, config: dict) -> Path:
    scene_rel = config.get("scene_path", "res://world.jscn")
    if not isinstance(scene_rel, str) or not scene_rel.startswith("res://"):
        raise ValueError(
            f"Existing G1 Track config at '{assets / 'policy/config.json'}' has invalid scene_path: "
            f"{scene_rel!r}. " + _reinstall_hint(assets)
        )
    project_root = (assets / "project").resolve()
    scene_path = (project_root / scene_rel.removeprefix("res://")).resolve()
    if not scene_path.is_relative_to(project_root):
        raise ValueError(
            f"Existing G1 Track config scene_path escapes project directory: {scene_rel!r}. "
            + _reinstall_hint(assets)
        )
    return scene_path


def _validate_existing_assets(
    project: Path,
    required: set[str],
    *,
    expected_sha256: str | None,
) -> None:
    assets = project / "assets"
    config_path = assets / "policy/config.json"
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(
            f"Existing G1 Track config '{config_path}' is not valid JSON ({error}). "
            + _reinstall_hint(assets)
        ) from error
    if not isinstance(config, dict) or not isinstance(config.get("motion_file"), str):
        raise ValueError(
            f"Existing G1 Track config '{config_path}' is missing a valid motion_file entry. "
            + _reinstall_hint(assets)
        )
    project_root = (assets / "project").resolve()
    motion = (project_root / config["motion_file"]).resolve()
    if not motion.is_relative_to(project_root):
        raise ValueError(
            f"Existing G1 Track config motion_file escapes project directory: {config['motion_file']!r}. "
            + _reinstall_hint(assets)
        )
    if not motion.is_file():
        raise FileNotFoundError(motion)
    scene_path = _resolve_scene_path(assets, config)
    if not scene_path.is_file():
        raise FileNotFoundError(scene_path)
    default_scene = (assets / "project/world.jscn").resolve()
    for name in required:
        if name == "assets/project/world.jscn" and scene_path != default_scene:
            continue
        if not (project / name).is_file():
            raise FileNotFoundError(project / name)
    _validate_scene_file(scene_path, assets=assets)
    digest_path = assets / DIGEST_FILENAME
    if expected_sha256 is not None and digest_path.is_file():
        try:
            recorded = digest_path.read_text(encoding="utf-8").strip().lower()
        except OSError as error:
            raise ValueError(
                f"Could not read G1 Track archive digest '{digest_path}': {error}. "
                + _reinstall_hint(assets)
            ) from error
        if recorded != expected_sha256:
            raise FileExistsError(
                f"Existing G1 Track assets at {assets} were installed from archive "
                f"{recorded[:12]}, which does not match expected SHA-256 {expected_sha256[:12]}. "
                + _reinstall_hint(assets)
            )


def _lock_path_for(project: Path) -> Path:
    project_hash = hashlib.sha256(str(project.resolve()).encode("utf-8")).hexdigest()[:16]
    uid = os.getuid() if hasattr(os, "getuid") else 0
    return Path(tempfile.gettempdir()) / f"gobot-g1-track-{uid}-{project_hash}.lock"


@contextmanager
def _install_lock(lock_path: Path):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as handle:
        if fcntl is not None:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if fcntl is not None:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _remove_empty_dir(path: Path) -> None:
    try:
        path.rmdir()
    except OSError:
        pass


def _replace_directory_with_backup(source_dir: Path, dest_dir: Path) -> None:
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


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def ensure_assets(project, url, sha256=None, *, archive=None, force=False):
    """Install just the assets referenced by the shipped G1 presentation."""
    project = Path(project)
    expected_sha256 = _normalize_optional_sha256(sha256)
    scene = json.loads((project / "world.jscn").read_text(encoding="utf-8"))
    if "__VERSION__" in scene:
        outer_version = scene["__VERSION__"]
        if type(outer_version) is not int or outer_version != SCENE_FORMAT_VERSION:
            raise ValueError(
                f"G1 Track project scene '{project / 'world.jscn'}' uses unsupported scene format "
                f"__VERSION__={outer_version!r} (expected {SCENE_FORMAT_VERSION}). "
                "Migrate the scene or prepare a fresh project with --output."
            )
    meshes = [r["__PATH__"].removeprefix("res://") for r in scene["__EXT_RESOURCES__"]
              if r["__PATH__"].startswith("res://assets/")]
    required = {"assets/policy/policy.pt", "assets/policy/config.json",
                "assets/project/world.jscn", *meshes}
    assets = project / "assets"
    if not force and assets.exists():
        _validate_existing_assets(project, required, expected_sha256=expected_sha256)
        return
    if archive is None and not url:
        raise FileNotFoundError("G1 Track assets are missing. Set GOBOT_G1_TRACK_URL to the "
                                "deployment ZIP URL and reopen the project.")

    # Extract only the files used by the packaged presentation. Publish the
    # directory after all members have been read and their ZIP CRCs checked.
    required.update(("assets/project/motion.npz", "assets/project/project.gobot"))
    with tempfile.TemporaryDirectory(
        dir=project, prefix=".g1-download-", ignore_cleanup_errors=True
    ) as tmp:
        stage = Path(tmp)
        if archive is not None:
            archive_path = Path(archive).expanduser().resolve()
            actual_sha256 = _sha256_file(archive_path)
            report_progress(1, 1, "Verifying G1 tracking deployment")
        else:
            archive_path = stage / "deployment.zip"
            print("Downloading G1 tracking deployment...", flush=True)
            digest = hashlib.sha256()
            report_progress(0, 0, "Connecting to G1 tracking deployment")
            with urlopen(url, timeout=60) as response, archive_path.open("wb") as output:
                total = int(response.headers.get("Content-Length") or 0)
                received = 0
                while block := response.read(1024 * 1024):
                    output.write(block)
                    digest.update(block)
                    received += len(block)
                    report_progress(received, total, "Downloading G1 tracking deployment")
            report_progress(received, received, "Verifying G1 tracking deployment")
            actual_sha256 = digest.hexdigest()
        if expected_sha256 and actual_sha256 != expected_sha256:
            raise ValueError("G1 tracking deployment SHA-256 mismatch")
        stage_assets = (stage / "assets").resolve()
        with ZipFile(archive_path) as bundle:
            unpacked = 0
            unpack_size = sum(bundle.getinfo(name).file_size for name in required)
            for name in sorted(required):
                info = bundle.getinfo(name)
                if (info.external_attr >> 16) & 0o170000 == 0o120000:
                    raise ValueError(f"Archive symlinks are not allowed: {name}")
                target = (stage / name).resolve()
                if not target.is_relative_to(stage_assets):
                    raise ValueError(f"Invalid project asset path: {name}")
                target.parent.mkdir(parents=True, exist_ok=True)
                with bundle.open(info) as source, target.open("wb") as output:
                    shutil.copyfileobj(source, output)
                unpacked += target.stat().st_size
                report_progress(unpacked, unpack_size, "Installing G1 tracking assets")
        config = json.loads((stage / "assets/policy/config.json").read_text(encoding="utf-8"))
        if config["motion_file"] != "motion.npz" or config["scene_path"] != "res://world.jscn":
            raise ValueError("Deployment does not match the packaged G1 tracking project")
        _validate_scene_file(stage / "assets/project/world.jscn")
        (stage / "assets" / DIGEST_FILENAME).write_text(f"{actual_sha256}\n", encoding="utf-8")
        with _install_lock(_lock_path_for(project)):
            if assets.exists() or assets.is_symlink():
                if not force:
                    _validate_existing_assets(project, required, expected_sha256=expected_sha256)
                    return
                _replace_directory_with_backup(stage / "assets", assets)
            else:
                (stage / "assets").rename(assets)


def prepare(checkpoint, project_path, *, output=HERE, device="cuda:0"):
    import torch
    from gobot.rl.policy import scene_bundle_digest
    from gobot.rl.tracking.play import prepare as prepare_player

    checkpoint, source, output = map(lambda path: Path(path).resolve(),
                                     (checkpoint, project_path, output))
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    deployment = payload.get("infos", {}).get("deployment", {})
    if deployment.get("schema") != "gobot_tracking_deployment_v1":
        raise ValueError("Export on the training host with python -m gobot.rl.tracking.export first")
    cfg = json.loads(checkpoint.with_name("config.json").read_text())
    if scene_bundle_digest(source, cfg["scene_path"]) != deployment["scene_bundle_digest"]:
        raise ValueError("source scene does not match the exported policy")
    output.mkdir(parents=True, exist_ok=True)
    if (output / "assets").exists():
        raise FileExistsError(f"{output / 'assets'} already exists; choose a fresh output directory")
    with tempfile.TemporaryDirectory(prefix="gobot-g1-track-") as temporary:
        stage = Path(temporary)
        assets = stage / "assets"
        shutil.copytree(source, assets / "project", ignore=shutil.ignore_patterns("__pycache__", "logs"))
        policy = assets / "policy"
        policy.mkdir()
        shutil.copy2(checkpoint, policy / "policy.pt")
        shutil.copy2(checkpoint.with_name("config.json"), policy / "config.json")
        player = prepare_player(policy / "policy.pt", stage / "player", assets / "project", device)
        scene = json.loads((player / "world.jscn").read_text())
        for resource in scene["__EXT_RESOURCES__"]:
            path = resource["__PATH__"]
            if Path(path).is_absolute():
                relative = Path(path).relative_to(assets / "project")
                resource["__PATH__"] = "res://assets/project/" + relative.as_posix()
        (player / "world.jscn").write_text(json.dumps(scene, indent=2) + "\n")
        settings = json.loads((player / "play.json").read_text())
        settings["runtime"].update(checkpoint="res://assets/policy/policy.pt", project_path="res://assets/project")
        (player / "play.json").write_text(json.dumps(settings, indent=2) + "\n")
        project = json.loads((player / "project.gobot").read_text())
        project["project_load_hook"] = "res://prepare.py"
        (player / "project.gobot").write_text(json.dumps(project, indent=2) + "\n")
        shutil.move(assets, output / "assets")
        for name in ("world.jscn", "play.json", "play.py", "project.gobot"):
            shutil.copy2(player / name, output / name)
        for name in ("prepare.py", "README.md"):
            if (HERE / name).resolve() != (output / name).resolve():
                shutil.copy2(HERE / name, output / name)
    return output


def main(argv=None):
    url = os.environ.get("GOBOT_G1_TRACK_URL", DEPLOYMENT_URL)
    sha256 = os.environ.get("GOBOT_G1_TRACK_SHA256", DEPLOYMENT_SHA256)
    if os.environ.get("GOBOT_PROJECT_HOOK") == "1":
        project_dir = Path(os.environ.get("GOBOT_PROJECT_DIR", str(HERE))).expanduser().resolve()
        ensure_assets(project_dir, url, sha256)
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, nargs="?")
    parser.add_argument("--project-path", type=Path)
    parser.add_argument("--download-url", default=url)
    parser.add_argument("--sha256", default=sha256)
    parser.add_argument("--archive", type=Path, help="Install from a local deployment ZIP archive")
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace an existing assets/ directory when installing a deployment archive",
    )
    args = parser.parse_args(argv)
    if args.checkpoint or args.project_path:
        if not (args.checkpoint and args.project_path):
            parser.error("local preparation requires both a checkpoint and --project-path")
        if args.force or args.archive is not None:
            parser.error("--force and --archive are only supported when installing a deployment archive")
        print(prepare(args.checkpoint, args.project_path, output=args.output, device=args.device))
    else:
        output = args.output.expanduser().resolve()
        if output == HERE:
            ensure_assets(output, args.download_url, args.sha256, archive=args.archive, force=args.force)
        elif output.exists():
            if args.force and (output / "world.jscn").is_file():
                ensure_assets(output, args.download_url, args.sha256, archive=args.archive, force=True)
            else:
                parser.error("--output must be a new directory (or an existing g1_track project with --force)")
        else:
            output.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
                stage = Path(tmp) / "g1_track"
                stage.mkdir()
                for name in PROJECT_FILES:
                    shutil.copy2(HERE / name, stage / name)
                ensure_assets(stage, args.download_url, args.sha256, archive=args.archive)
                stage.rename(output)
        print(output)


if __name__ == "__main__":
    main()
