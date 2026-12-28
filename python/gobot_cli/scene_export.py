"""Console entry point for the packaged ``gobot_scene_export`` CLI.

This module intentionally does not import :mod:`gobot` so the native ``_core``
extension is never loaded before the child process environment is prepared.
It preserves native stdout, stderr, and exit codes verbatim with zero banner
output, and never triggers implicit editable rebuilds.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import os
from pathlib import Path
import sys
import sysconfig

from gobot_cli import editor as _editor_cli

SCENE_EXPORT_EXECUTABLE_ENV = "GOBOT_SCENE_EXPORT_EXECUTABLE"
PYTHON_LIBRARY_ENV = _editor_cli.PYTHON_LIBRARY_ENV


def _find_libpython_file_in_dir(directory: Path) -> Path | None:
    for name in _editor_cli._libpython_names():
        candidate = directory / name
        if candidate.is_file():
            return candidate.resolve()
    return None


def _resolve_python_library_runtime(
    python_library: str | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> tuple[Path | None, list[Path]]:
    """Resolve ``(libpython_file, libpython_dirs)`` for the active interpreter.

    ``libpython_dirs`` is prepended to ``LD_LIBRARY_PATH`` (needed for standalone
    installs where ``libgobot.so`` keeps ``DT_NEEDED: libpython``), while
    ``libpython_file`` is prepended to ``LD_PRELOAD`` (needed for
    ``auditwheel``-repaired manylinux wheels where ``auditwheel`` strips
    ``DT_NEEDED: libpython`` from ``libgobot.so``).
    """
    source_env = os.environ if env is None else env
    explicit = python_library if python_library is not None else source_env.get(PYTHON_LIBRARY_ENV)
    if explicit:
        candidate = Path(explicit).expanduser()
        if candidate.is_file():
            resolved = candidate.resolve()
            return resolved, [resolved.parent]
        if candidate.is_dir():
            resolved_dir = candidate.resolve()
            return _find_libpython_file_in_dir(resolved_dir), [resolved_dir]
        raise RuntimeError(
            f"{PYTHON_LIBRARY_ENV} is set to '{explicit}', but that path does not exist."
        )

    try:
        discovered = _editor_cli._find_current_python_library()
    except RuntimeError:
        discovered = ""

    if discovered:
        path = Path(discovered).expanduser()
        if path.is_file():
            resolved = path.resolve()
            return resolved, [resolved.parent]
        if path.is_dir():
            resolved_dir = path.resolve()
            return _find_libpython_file_in_dir(resolved_dir), [resolved_dir]

    dirs: list[Path] = []
    for key in ("LIBDIR", "LIBPL"):
        value = sysconfig.get_config_var(key)
        if isinstance(value, str) and value:
            candidate = Path(value)
            if candidate.is_dir():
                dirs.append(candidate)

    deduped_dirs = [path for path in _editor_cli._dedupe_paths(dirs) if path.is_dir()]
    for directory in deduped_dirs:
        lib_file = _find_libpython_file_in_dir(directory)
        if lib_file is not None:
            return lib_file, [directory]
    return None, deduped_dirs


def _prepend_env_paths(env: dict[str, str], key: str, entries: Sequence[Path]) -> None:
    """Prepend valid paths to a colon-separated env var without empty entries."""
    existing_raw = env.get(key, "")
    existing_entries = [entry for entry in existing_raw.split(os.pathsep) if entry]

    merged: list[str] = []
    seen: set[str] = set()
    for item in entries:
        try:
            resolved = item.expanduser().resolve()
        except OSError:
            continue
        text = os.fspath(resolved)
        if text and text not in seen:
            seen.add(text)
            merged.append(text)

    for entry in existing_entries:
        if entry not in seen:
            seen.add(entry)
            merged.append(entry)

    if merged:
        env[key] = os.pathsep.join(merged)
    else:
        env.pop(key, None)


def _with_scene_export_environment(
    python_library: str | None = None,
    *,
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Return a child process environment copy prepared with active ``libpython``."""
    source_env = os.environ if base_env is None else base_env
    child_env = dict(source_env)
    lib_file, lib_dirs = _resolve_python_library_runtime(python_library, env=source_env)
    valid_dirs = [d for d in lib_dirs if d.is_dir()]
    _prepend_env_paths(child_env, "LD_LIBRARY_PATH", valid_dirs)
    if lib_file is not None and lib_file.is_file():
        _prepend_env_paths(child_env, "LD_PRELOAD", [lib_file])
    return child_env


def _find_scene_export_executable(
    *,
    env: Mapping[str, str] | None = None,
) -> Path:
    source_env = os.environ if env is None else env
    override = source_env.get(SCENE_EXPORT_EXECUTABLE_ENV)
    if override:
        executable = Path(override).expanduser()
        if executable.is_file():
            return executable.resolve()
        raise RuntimeError(
            f"{SCENE_EXPORT_EXECUTABLE_ENV} is set to '{override}', "
            "but that file does not exist."
        )

    packaged = _editor_cli._package_file("gobot/gobot_scene_export")
    if packaged is not None and packaged.is_file():
        return packaged.resolve()

    package_dir = _editor_cli._distribution_gobot_dir()
    if package_dir is not None:
        candidate = package_dir / "gobot_scene_export"
        if candidate.is_file():
            return candidate.resolve()

    raise RuntimeError(
        "Could not find the packaged gobot_scene_export executable. "
        "Reinstall the current gobot environment or set "
        f"{SCENE_EXPORT_EXECUTABLE_ENV} to the binary path."
    )


def main(argv: Sequence[str] | None = None) -> int:
    cli_args = list(sys.argv[1:] if argv is None else argv)
    try:
        executable = _find_scene_export_executable()
        child_env = _with_scene_export_environment()
    except RuntimeError as error:
        print(f"gobot-scene-export: {error}", file=sys.stderr)
        return 127

    exec_argv = [os.fspath(executable), *cli_args]
    try:
        os.execvpe(exec_argv[0], exec_argv, child_env)
    except OSError as error:
        print(f"gobot-scene-export: Failed to launch {exec_argv[0]}: {error}", file=sys.stderr)
        return 127

    return 127


if __name__ == "__main__":
    raise SystemExit(main())
