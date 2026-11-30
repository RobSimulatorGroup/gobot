"""Console entry point for the packaged Gobot editor executable.

This module intentionally does not import :mod:`gobot`. Console scripts import
their target module before running the function, and importing ``gobot`` loads
the native ``_core`` extension before the editor launcher has prepared the
Python embedding environment.
"""

from __future__ import annotations

import argparse
import errno
import json
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from importlib import metadata
from pathlib import Path
from urllib.parse import unquote, urlparse

PYTHON_LIBRARY_ENV = "GOBOT_PYTHON_LIBRARY"
PYTHON_LIBRARY_PRINTED_ENV = "GOBOT_PYTHON_LIBRARY_PRINTED"
PYTHON_EXECUTABLE_ENV = "GOBOT_PYTHON_EXECUTABLE"
PYTHON_HOME_ENV = "GOBOT_PYTHON_HOME"
EDITOR_EXECUTABLE_ENV = "GOBOT_EDITOR_EXECUTABLE"
DIST_NAME = "gobot"
CUDA_RUNTIME_DIST_NAME = "nvidia-cuda-runtime-cu12"
CUDA_RUNTIME_RELATIVE_PATH = Path(
    "nvidia/cuda_runtime/lib/libcudart.so.12"
)


def _dedupe_paths(paths: list[Path]) -> list[Path]:
    seen: set[str] = set()
    result: list[Path] = []
    for path in paths:
        try:
            resolved = path.expanduser().resolve()
        except OSError:
            continue
        key = os.fspath(resolved)
        if key in seen:
            continue
        seen.add(key)
        result.append(resolved)
    return result


def _libpython_names() -> list[str]:
    version = f"{sys.version_info.major}.{sys.version_info.minor}"
    candidates = [
        sysconfig.get_config_var("INSTSONAME"),
        sysconfig.get_config_var("LDLIBRARY"),
        sysconfig.get_config_var("LIBRARY"),
        f"libpython{version}.so.1.0",
        f"libpython{version}.so",
        f"libpython{sys.version_info.major}.so",
    ]
    names: list[str] = []
    for candidate in candidates:
        if not isinstance(candidate, str) or not candidate:
            continue
        name = Path(candidate).name
        if name.endswith(".a") or name in names:
            continue
        names.append(name)
    return names


def _current_environment_library_dirs() -> list[Path]:
    executable = Path(sys.executable).expanduser()
    roots = [
        executable.absolute().parent.parent,
        executable.resolve().parent.parent,
        Path(sys.prefix),
        Path(sys.exec_prefix),
    ]

    roots.extend([Path(sys.base_prefix), Path(sys.base_exec_prefix)])

    dirs = [root / "lib" for root in roots]
    for key in ("LIBDIR", "LIBPL"):
        value = sysconfig.get_config_var(key)
        if isinstance(value, str) and value:
            dirs.append(Path(value))
    return _dedupe_paths(dirs)


def _loaded_libpython_candidates() -> list[Path]:
    maps_path = Path("/proc/self/maps")
    if not maps_path.exists():
        return []

    prefix = f"libpython{sys.version_info.major}.{sys.version_info.minor}"
    candidates: list[Path] = []
    try:
        lines = maps_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return []

    for line in lines:
        path_text = line.rsplit(maxsplit=1)[-1]
        path = Path(path_text)
        if path.name.startswith(prefix) and path.is_file():
            candidates.append(path)
    return _dedupe_paths(candidates)


def _find_current_python_library() -> str:
    override = os.environ.get(PYTHON_LIBRARY_ENV)
    if override:
        return override

    for path in _loaded_libpython_candidates():
        return os.fspath(path)

    names = _libpython_names()
    for directory in _current_environment_library_dirs():
        for name in names:
            candidate = directory / name
            if candidate.is_file():
                return os.fspath(candidate.resolve())

    search_dirs = ", ".join(os.fspath(path) for path in _current_environment_library_dirs())
    search_names = ", ".join(names)
    raise RuntimeError(
        "Could not find libpython for the current Python environment. "
        f"Searched names [{search_names}] in [{search_dirs}]. "
        f"Set {PYTHON_LIBRARY_ENV} to the exact libpython path to override discovery."
    )


def _prepend_pythonpath(env: dict[str, str], paths: list[Path]) -> None:
    existing = env.get("PYTHONPATH")
    additions = [os.fspath(path) for path in _dedupe_paths(paths) if path.is_dir()]
    if not additions:
        return
    env["PYTHONPATH"] = os.pathsep.join([*additions, existing] if existing else additions)


def _find_current_cuda_runtime_library() -> Path | None:
    try:
        runtime_distribution = metadata.distribution(CUDA_RUNTIME_DIST_NAME)
    except metadata.PackageNotFoundError:
        return None

    candidate = Path(
        runtime_distribution.locate_file(CUDA_RUNTIME_RELATIVE_PATH)
    )
    return candidate.resolve() if candidate.is_file() else None


def _prepend_ld_preload(env: dict[str, str], library: Path) -> None:
    library_path = os.fspath(library)
    existing = env.get("LD_PRELOAD", "")
    if library_path in existing.split(os.pathsep):
        return
    env["LD_PRELOAD"] = (
        os.pathsep.join((library_path, existing)) if existing else library_path
    )


def _with_editor_python_environment(
    python_library: str,
    gobot_package_dir: Path | None = None,
) -> dict[str, str]:
    env = os.environ.copy()
    env[PYTHON_LIBRARY_ENV] = python_library
    env[PYTHON_LIBRARY_PRINTED_ENV] = "1"
    env[PYTHON_EXECUTABLE_ENV] = os.fspath(Path(sys.executable).expanduser().absolute())

    if sys.prefix == sys.base_prefix:
        env[PYTHON_HOME_ENV] = os.fspath(Path(sys.prefix).resolve())
    else:
        env.pop(PYTHON_HOME_ENV, None)

    package_dir = gobot_package_dir or _distribution_gobot_dir()
    if package_dir is not None:
        _prepend_pythonpath(env, [package_dir.parent])

    cuda_runtime = _find_current_cuda_runtime_library()
    if cuda_runtime is not None:
        _prepend_ld_preload(env, cuda_runtime)

    return env


def _project_history_path() -> Path:
    return Path.home() / ".gobot" / "projects.json"


def _distribution() -> metadata.Distribution | None:
    try:
        return metadata.distribution(DIST_NAME)
    except metadata.PackageNotFoundError:
        return None


def _editable_source_root() -> Path | None:
    dist = _distribution()
    if dist is None:
        return None

    direct_url = dist.read_text("direct_url.json")
    if direct_url is None:
        return None

    try:
        data = json.loads(direct_url)
    except json.JSONDecodeError:
        return None

    if not isinstance(data, dict):
        return None
    dir_info = data.get("dir_info")
    if not isinstance(dir_info, dict) or not dir_info.get("editable"):
        return None

    url = data.get("url")
    if not isinstance(url, str):
        return None
    parsed = urlparse(url)
    if parsed.scheme != "file":
        return None

    root = Path(unquote(parsed.path))
    return root if root.is_dir() else None


def _editable_source_examples() -> Path | None:
    root = _editable_source_root()
    if root is None:
        return None

    examples = root / "examples"
    return examples if examples.is_dir() else None


def _cmake_cache_value(build_dir: Path, key: str) -> str | None:
    try:
        lines = (build_dir / "CMakeCache.txt").read_text(
            encoding="utf-8", errors="ignore"
        ).splitlines()
    except OSError:
        return None

    prefix = f"{key}:"
    for line in lines:
        if line.startswith(prefix) and "=" in line:
            return line.split("=", 1)[1]
    return None


def _paths_match(first: str | None, second: Path) -> bool:
    if not first:
        return False
    try:
        return Path(first).expanduser().resolve() == second.expanduser().resolve()
    except OSError:
        return False


def _cached_executable_exists(value: str | None, environment: dict[str, str]) -> bool:
    if not value:
        return False
    path = Path(value).expanduser()
    if path.is_absolute():
        return path.is_file()
    return shutil.which(value, path=environment.get("PATH")) is not None


def _editable_build_needs_reconfigure(
    build_dir: Path, install_dir: Path, environment: dict[str, str]
) -> bool:
    if not _cached_executable_exists(
        _cmake_cache_value(build_dir, "CMAKE_COMMAND"), environment
    ):
        return True
    if not _paths_match(
        _cmake_cache_value(build_dir, "Python3_EXECUTABLE"), Path(sys.executable)
    ):
        return True
    if _cmake_cache_value(build_dir, "CMAKE_GENERATOR") == "Ninja" and not (
        _cached_executable_exists(
            _cmake_cache_value(build_dir, "CMAKE_MAKE_PROGRAM"), environment
        )
    ):
        return True
    return not _paths_match(
        _cmake_cache_value(build_dir, "CMAKE_INSTALL_PREFIX"), install_dir
    )


def _editable_reconfigure_command(
    source_root: Path,
    build_dir: Path,
    install_dir: Path,
    environment: dict[str, str],
) -> list[str]:
    python_executable = Path(sys.executable).expanduser().absolute()
    python_root = Path(sys.prefix).expanduser().absolute()
    command = [
        "cmake",
        "-S",
        os.fspath(source_root),
        "-B",
        os.fspath(build_dir),
        "-U",
        "PYTHON_EXECUTABLE",
        "-U",
        "Python*_EXECUTABLE",
        "-U",
        "Python*_NumPy_INCLUDE_DIR",
        "-U",
        "_Python*",
        f"-DPYTHON_EXECUTABLE:FILEPATH={python_executable}",
        f"-DPython_EXECUTABLE:FILEPATH={python_executable}",
        f"-DPython3_EXECUTABLE:FILEPATH={python_executable}",
        f"-DPython_ROOT_DIR:PATH={python_root}",
        f"-DPython3_ROOT_DIR:PATH={python_root}",
        f"-DCMAKE_PREFIX_PATH:PATH={install_dir}",
        f"-DCMAKE_INSTALL_PREFIX:PATH={install_dir}",
    ]
    if _cmake_cache_value(build_dir, "CMAKE_GENERATOR") == "Ninja":
        ninja = shutil.which("ninja", path=environment.get("PATH"))
        if ninja is None:
            raise RuntimeError(
                "The editable Gobot build uses Ninja, but the current environment "
                "does not provide it. Run 'uv sync --reinstall-package gobot'."
            )
        command.append(f"-DCMAKE_MAKE_PROGRAM:FILEPATH={ninja}")
    return command


def _run_native_rebuild_command(
    command: list[str], *, cwd: Path, environment: dict[str, str]
) -> None:
    try:
        result = subprocess.run(
            command,
            cwd=cwd,
            env=environment,
            stdout=sys.stderr,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    except OSError as error:
        raise RuntimeError(f"could not run editable native rebuild: {error}") from error
    if result.returncode != 0:
        raise RuntimeError(
            f"editable native rebuild command exited with code {result.returncode}"
        )


def _rebuild_stale_editable_gsplat(
    source_root: Path, build_dir: Path, environment: dict[str, str]
) -> None:
    if _cmake_cache_value(build_dir, "GOB_BUILD_GSPLAT_INFERENCE") != "ON":
        return

    install_value = _cmake_cache_value(build_dir, "GOB_GSPLAT_INFERENCE_ROOT")
    default_build_dir = source_root / "build" / "gsplat_inference"
    default_install_dir = default_build_dir / "install"
    if install_value is None or Path(install_value).resolve() != default_install_dir.resolve():
        return

    source_dir = source_root / "3rdparty" / "gsplat_inference"
    dependency_project = source_root / "cmake" / "GobotDependencies.cmake"
    if not source_dir.is_dir() or not dependency_project.is_file():
        return

    library_candidates = (
        default_install_dir / "lib" / "libgobot_gsplat_inference.a",
        default_install_dir / "lib64" / "libgobot_gsplat_inference.a",
    )
    library = next((candidate for candidate in library_candidates if candidate.is_file()), None)
    source_files = (
        path
        for path in source_dir.rglob("*")
        if path.is_file()
        and (path.suffix in {".cu", ".cpp", ".h", ".hpp", ".txt"} or path.name in {"LICENSE", "NOTICE"})
    )
    library_mtime = library.stat().st_mtime_ns if library is not None else -1
    if library is not None and not any(
        source.stat().st_mtime_ns > library_mtime for source in source_files
    ):
        return

    dependency_build_dir = source_root / "build" / "dependencies-gsplat"
    jobs = str(min(os.cpu_count() or 1, 4))
    _run_native_rebuild_command(
        [
            "cmake",
            "-S",
            os.fspath(source_root),
            "-B",
            os.fspath(dependency_build_dir),
            "-DGOB_BUILD_DEPENDENCIES_ONLY=ON",
            "-DGOB_DEPENDENCY_BUILD_LUISA=OFF",
            "-DGOB_DEPENDENCY_BUILD_GSPLAT=ON",
            "-DGOB_DEPENDENCY_BUILD_OPENUSD=OFF",
            f"-DGOB_DEPENDENCY_JOBS={jobs}",
            f"-DGOB_GSPLAT_BUILD_DIR={default_build_dir / 'sdk-build'}",
            f"-DGOB_GSPLAT_INSTALL_DIR={default_install_dir}",
        ],
        cwd=source_root,
        environment=environment,
    )
    _run_native_rebuild_command(
        [
            "cmake",
            "--build",
            os.fspath(dependency_build_dir),
            "--target",
            "gobot_gsplat_sdk",
            "--parallel",
            jobs,
        ],
        cwd=source_root,
        environment=environment,
    )


def _rebuild_editable_native_artifacts() -> None:
    source_root = _editable_source_root()
    if source_root is None:
        return

    loader = globals().get("__loader__")
    finder = getattr(loader, "_skbuild_finder", None)
    build_dir_value = getattr(finder, "path", None)
    install_dir_value = getattr(finder, "dir", None)
    if not build_dir_value or not install_dir_value:
        raise RuntimeError(
            "The editable Gobot install does not expose its persistent native build. "
            "Reinstall it with 'uv sync --reinstall-package gobot'."
        )

    build_dir = Path(build_dir_value)
    if not build_dir.is_dir():
        raise RuntimeError(
            f"The editable Gobot build directory '{build_dir}' does not exist. "
            "Reinstall it with 'uv sync --reinstall-package gobot'."
        )
    if not (build_dir / "CMakeCache.txt").is_file():
        raise RuntimeError(
            f"The editable Gobot build directory '{build_dir}' has no CMake cache. "
            "Reinstall it with 'uv sync --reinstall-package gobot'."
        )

    print(
        "[gobot] Preparing the editable native build; "
        "--no-rebuild launches the installed editor directly.",
        file=sys.stderr,
        flush=True,
    )

    environment_bin = os.fspath(Path(sys.executable).absolute().parent)
    environment = os.environ.copy()
    current_path = environment.get("PATH")
    environment["PATH"] = os.pathsep.join(
        [environment_bin, current_path] if current_path else [environment_bin]
    )

    build_options = list(getattr(finder, "build_options", ()) or ())
    if "--parallel" not in build_options and not any(
        option == "-j" or option.startswith("-j") for option in build_options
    ):
        if not environment.get("CMAKE_BUILD_PARALLEL_LEVEL"):
            build_options.extend(("--parallel", str(min(os.cpu_count() or 1, 4))))
    install_options = list(getattr(finder, "install_options", ()) or ())
    if "--component" not in install_options:
        install_options.extend(("--component", "python"))

    install_dir = Path(install_dir_value)
    if _editable_build_needs_reconfigure(build_dir, install_dir, environment):
        _run_native_rebuild_command(
            _editable_reconfigure_command(
                source_root, build_dir, install_dir, environment
            ),
            cwd=source_root,
            environment=environment,
        )

    _rebuild_stale_editable_gsplat(source_root, build_dir, environment)
    commands = (
        ["cmake", "--build", ".", *build_options],
        [
            "cmake",
            "--install",
            ".",
            "--prefix",
            os.fspath(install_dir_value),
            *install_options,
        ],
    )
    for command in commands:
        _run_native_rebuild_command(command, cwd=build_dir, environment=environment)


def _package_file(relative_path: str) -> Path | None:
    dist = _distribution()
    if dist is None:
        return None

    files = dist.files
    if files is None:
        return None

    for file in files:
        if file.as_posix() == relative_path:
            path = Path(dist.locate_file(file))
            return path if path.exists() else None
    return None


def _distribution_gobot_dir() -> Path | None:
    marker = _package_file("gobot/__init__.py")
    return marker.parent if marker is not None else None


def _packaged_gobot_dir() -> Path | None:
    editor_path = _package_file("gobot/gobot_editor")
    if editor_path is not None:
        return editor_path.parent

    package_dir = _distribution_gobot_dir()
    if package_dir is not None:
        candidate = package_dir / "gobot_editor"
        if candidate.exists():
            return package_dir

    return None


def _packaged_examples() -> Path | None:
    gobot_dir = _packaged_gobot_dir()
    if gobot_dir is None:
        return None

    examples = gobot_dir / "examples"
    return examples if examples.is_dir() else None


def _find_editor_executable() -> Path:
    override = os.environ.get(EDITOR_EXECUTABLE_ENV)
    if override:
        executable = Path(override).expanduser()
        if executable.is_file():
            return executable.resolve()
        raise RuntimeError(
            f"{EDITOR_EXECUTABLE_ENV} is set to '{override}', but that file does not exist."
        )

    packaged_dir = _packaged_gobot_dir()
    if packaged_dir is not None:
        executable = packaged_dir / "gobot_editor"
        if executable.is_file():
            return executable

    raise RuntimeError(
        "Could not find the packaged gobot_editor executable. "
        "Reinstall the current gobot environment before running this command."
    )


def _writable_download_projects(examples: Path) -> dict[Path, Path]:
    """Give project hooks a writable asset directory for system-wide wheels."""
    projects = {}
    for name in ("g1_track", "g1_supermimic", "gaussian_splatting"):
        source = examples / name
        if not source.is_dir() or os.access(source, os.W_OK):
            continue
        parent = _project_history_path().parent / "wheel-examples" / metadata.version(DIST_NAME)
        target = parent / name
        if not target.is_dir():
            parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=parent) as tmp:
                stage = Path(tmp) / name
                shutil.copytree(source, stage, ignore=shutil.ignore_patterns("__pycache__"))
                stage.chmod(stage.stat().st_mode | 0o700)
                if (stage / "assets").is_dir():
                    (stage / "assets").chmod((stage / "assets").stat().st_mode | 0o700)
                try:
                    stage.rename(target)
                except OSError as error:
                    if error.errno not in (errno.EEXIST, errno.ENOTEMPTY) or not target.is_dir():
                        raise
        projects[source.resolve()] = target
    return projects


def _register_packaged_examples() -> dict[Path, Path]:
    packaged = _packaged_examples()
    writable = _writable_download_projects(packaged) if packaged else {}
    candidate_examples = [
        path for path in (_editable_source_examples(), *{p.parent for p in writable.values()}, packaged)
        if path is not None
    ]
    existing_examples = [path for path in candidate_examples if path.is_dir()]
    if not existing_examples:
        return writable

    history_path = _project_history_path()
    data: dict[str, object] = {}
    if history_path.exists():
        try:
            loaded = json.loads(history_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                data = loaded
        except (OSError, json.JSONDecodeError):
            data = {}

    roots = data.get("example_roots")
    if not isinstance(roots, list):
        roots = []

    canonical_examples = [str(path.resolve()) for path in existing_examples]
    normalized_roots = [
        str(Path(root).expanduser().resolve())
        for root in roots
        if isinstance(root, str) and root and Path(root).expanduser().exists()
    ]
    normalized_roots = [root for root in normalized_roots if root not in canonical_examples]
    normalized_roots = [*canonical_examples, *normalized_roots]

    data["example_roots"] = normalized_roots
    projects = data.get("projects")
    if not isinstance(projects, list):
        data["projects"] = []

    try:
        history_path.parent.mkdir(parents=True, exist_ok=True)
        history_path.write_text(json.dumps(data, indent=4), encoding="utf-8")
    except OSError:
        pass
    return writable


def editor() -> int:
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--no-rebuild", action="store_true")
    options, editor_args = parser.parse_known_args(sys.argv[1:])
    if not options.no_rebuild:
        try:
            _rebuild_editable_native_artifacts()
        except RuntimeError as error:
            print(f"[gobot] {error}", file=sys.stderr)
            return 1

    writable_projects = _register_packaged_examples()
    arguments = iter(enumerate(editor_args))
    for index, argument in arguments:
        if argument == "--":
            break
        option, equals, value = argument.partition("=")
        if option != "--path":
            continue
        if not equals:
            index, value = next(arguments, (index, ""))
        if value and writable_projects:
            target = writable_projects.get(Path(value).expanduser().resolve())
            if target is not None:
                editor_args[index] = f"--path={target}" if equals else str(target)

    python_library = _find_current_python_library()
    print(f"[gobot] Python library: {python_library}", file=sys.stderr, flush=True)

    executable = _find_editor_executable()
    argv = [os.fspath(executable), *editor_args]
    try:
        os.execvpe(
            argv[0],
            argv,
            _with_editor_python_environment(python_library, _distribution_gobot_dir()),
        )
    except OSError as error:
        print(f"[gobot] Failed to launch {argv[0]}: {error}", file=sys.stderr)
        return 127

    return 127
