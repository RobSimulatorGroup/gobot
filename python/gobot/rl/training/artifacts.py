"""Shared training source-archiving utilities."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import tarfile

_EXCLUDED_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "__pycache__",
        "logs",
        "build",
        "3rdparty",
        "node_modules",
        ".cache",
        "dist",
        "out",
    }
)

_ARCHIVE_SUFFIXES = frozenset({".py", ".jscn", ".jres", ".json"})

_CHECKOUT_SOURCE_PATHS = (
    "pyproject.toml",
    "uv.lock",
    "include/gobot/simulation/locomotion_command_runtime.hpp",
    "src/gobot/simulation/locomotion_command_runtime.cpp",
    "src/gobot/simulation/locomotion_batch_runtime.cpp",
    "include/gobot/simulation/locomotion_batch_runtime.hpp",
    "src/gobot/python/manual_bindings/manual_binding_app_context.cpp",
    "src/gobot/python/manual_bindings/manual_binding_app_context_batch.cpp",
    "src/gobot/python/manual_bindings/manual_binding_external_simulation.cpp",
    "src/gobot/python/manual_bindings/manual_binding_locomotion_batch.cpp",
)


def snapshot_sources(directory, project_path, source_files=()):
    """Archive the installed task sources, including optional checkout build inputs."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    package_root = Path(__file__).resolve().parents[2]
    project_root = Path(project_path).resolve()
    source_roots = [
        (package_root / "rl", Path("python/gobot/rl")),
        (package_root / "sim", Path("python/gobot/sim")),
        (project_root, Path("project")),
    ]
    files = {}
    output = directory.resolve()
    for source_root, archive_root in source_roots:
        for current, dirs, names in os.walk(source_root):
            current = Path(current)
            dirs[:] = [
                name
                for name in dirs
                if name not in _EXCLUDED_DIRS
                and not name.startswith(("build_", "cmake-build-"))
                and (current / name).resolve() != output
            ]
            for name in names:
                path = current / name
                if path.suffix in _ARCHIVE_SUFFIXES:
                    files[str(archive_root / path.relative_to(source_root))] = path
    for index, path in enumerate(source_files):
        path = Path(path).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        files[f"task_sources/{index}/{path.name}"] = path
    checkout_root = next(
        (p for p in package_root.parents if (p / "pyproject.toml").is_file()),
        package_root,
    )
    for name in _CHECKOUT_SOURCE_PATHS:
        path = checkout_root / name
        if path.is_file():
            files[name] = path
    digest = hashlib.sha256()
    with tarfile.open(directory / "sources.tar.gz", "w:gz") as archive:
        for name, path in sorted(files.items()):
            digest.update(name.encode())
            digest.update(path.read_bytes())
            archive.add(path, arcname=name)
    (directory / "sources.sha256").write_text(digest.hexdigest() + "\n")
    return digest.hexdigest()


__all__ = ["snapshot_sources"]
