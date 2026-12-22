#!/usr/bin/env python3
"""End-to-end verification script for Gobot standalone `control` SDK (M1.1).

Verifies on Linux and macOS (zero external Python dependencies):
1. Curated Eigen 3.4.0 manifest contains zero excluded LGPL-2.1 files.
2. Static (`libgobot.a`) and shared (`libgobot.so` / `libgobot.dylib`) builds
   of `GOB_BUILD_PROFILE=control` pass CTest unit tests.
3. Installed CMake package (`GobotConfig.cmake`, `GobotTargets.cmake`) is
   relocatable (zero references to Gobot source/build paths) and ships licenses.
4. External consumer copied outside the Gobot source tree builds and runs via
   `find_package(Gobot CONFIG REQUIRED)` + `Gobot::gobot` for both static and
   shared installs with zero ambient LD_LIBRARY_PATH / DYLD_LIBRARY_PATH.
5. Dynamic dependency audit (`readelf -d` on Linux, `otool -L` on macOS) and
   exported symbol audit (`nm`) confirm zero forbidden libraries and zero leaked
   internal Eigen symbols.
"""

from __future__ import annotations

import argparse
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

FORBIDDEN_LIBS = (
    "libpython",
    "python3",
    "libcuda",
    "libcudart",
    "libmujoco",
    "libegl",
    "libgl.",
    "libopengl",
    "libsdl",
    "libgobot_editor_runtime",
    "libcoal",
    "libassimp",
    "libusd",
    "libtbb",
    "librttr",
    "libimgui",
)

FORBIDDEN_EIGEN_FILES = (
    "3rdparty/eigen/COPYING.LGPL",
    "3rdparty/eigen/unsupported/Eigen/src/IterativeSolvers/ConstrainedConjGrad.h",
    "3rdparty/eigen/unsupported/Eigen/src/IterativeSolvers/IterationController.h",
)


def run(cmd: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None) -> str:
    print(f"+ {' '.join(cmd)}", flush=True)
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if proc.returncode != 0:
        print(proc.stdout, file=sys.stderr)
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}")
    return proc.stdout


def audit_curated_eigen(repo_root: Path) -> None:
    eigen_core = repo_root / "3rdparty/eigen/Eigen/Core"
    if not eigen_core.is_file():
        raise AssertionError(f"Missing vendored Eigen header: {eigen_core}")
    for rel in FORBIDDEN_EIGEN_FILES:
        path = repo_root / rel
        if path.exists():
            raise AssertionError(f"Forbidden LGPL-2.1 file present: {path}")
    for required in (
        "3rdparty/eigen/COPYING.MPL2",
        "3rdparty/eigen/COPYING.BSD",
        "3rdparty/eigen/COPYING.README",
        "3rdparty/eigen/PROVENANCE.md",
    ):
        if not (repo_root / required).is_file():
            raise AssertionError(f"Missing required Eigen provenance/license file: {required}")
    print("[OK] Curated Eigen 3.4.0 MPL-2.0/BSD-only manifest verified.")


def check_dynamic_deps(binary: Path, system_name: str, *, expect_rpath_install_name: bool = False) -> None:
    if system_name == "Linux":
        out = run(["readelf", "-d", str(binary)])
        needed = re.findall(r"\(NEEDED\)\s+Shared library:\s+\[([^\]]+)\]", out)
        print(f"  DT_NEEDED({binary.name}): {needed}")
        for lib in needed:
            low = lib.lower()
            for bad in FORBIDDEN_LIBS:
                if bad in low:
                    raise AssertionError(f"Forbidden DT_NEEDED library '{lib}' in {binary}")
    elif system_name == "Darwin":
        out = run(["otool", "-L", str(binary)])
        lines = [line.strip().split()[0] for line in out.splitlines()[1:] if line.strip()]
        print(f"  otool -L({binary.name}): {lines}")
        if expect_rpath_install_name:
            if not lines or not lines[0].startswith("@rpath/libgobot"):
                raise AssertionError(f"Expected @rpath install name for {binary}, got {lines[:1]}")
            deps = lines[1:]
        else:
            deps = lines
        for lib in deps:
            low = lib.lower()
            for bad in FORBIDDEN_LIBS:
                if bad in low:
                    raise AssertionError(f"Forbidden dylib dependency '{lib}' in {binary}")
    else:
        raise AssertionError(f"Unsupported platform for dynamic dependency audit: {system_name}")


def check_shared_symbols(shared_lib: Path, system_name: str) -> None:
    if system_name == "Linux":
        out = run(["nm", "-D", "--defined-only", str(shared_lib)])
        exported: list[str] = []
        for line in out.splitlines():
            parts = line.split()
            if len(parts) >= 3 and parts[1] in {"T", "W", "D", "R", "B"}:
                exported.append(parts[2])
    elif system_name == "Darwin":
        out = run(["nm", "-gU", str(shared_lib)])
        exported = []
        for line in out.splitlines():
            parts = line.split()
            if len(parts) >= 3 and parts[1] in {"T", "S", "D", "R", "B"}:
                name = parts[2]
                if name.startswith("_"):
                    name = name[1:]
                exported.append(name)
    else:
        raise AssertionError(f"Unsupported platform for symbol audit: {system_name}")

    gobot_syms = [s for s in exported if s.startswith("gobot_")]
    leaked_eigen = [s for s in exported if "Eigen" in s or "eigen" in s]
    unexpected = [
        s for s in exported
        if not s.startswith("gobot_")
        and not s.startswith("_")
        and s not in {"__bss_start", "_edata", "_end", "_fini", "_init"}
    ]
    print(f"  Exported gobot_* symbols ({len(gobot_syms)}): {sorted(gobot_syms)}")
    if len(gobot_syms) < 6:
        raise AssertionError(f"Expected >= 6 exported gobot_* C ABI symbols, got {gobot_syms}")
    if leaked_eigen:
        raise AssertionError(f"Internal Eigen symbols leaked in {shared_lib}: {leaked_eigen[:10]}")
    if unexpected:
        raise AssertionError(f"Unexpected public symbols exported by {shared_lib}: {unexpected[:10]}")


def check_installed_cmake_relocatable(install_dir: Path, repo_root: Path, build_dir: Path) -> None:
    cmake_dir = install_dir / "lib" / "cmake" / "Gobot"
    if not cmake_dir.is_dir():
        cmake_dir = install_dir / "lib64" / "cmake" / "Gobot"
    if not cmake_dir.is_dir():
        raise AssertionError(f"Missing installed CMake config directory under {install_dir}")

    for filename in ("GobotConfig.cmake", "GobotConfigVersion.cmake", "GobotTargets.cmake"):
        path = cmake_dir / filename
        if not path.is_file():
            raise AssertionError(f"Missing installed CMake file: {path}")
    for path in sorted(cmake_dir.glob("*.cmake")):
        text = path.read_text(encoding="utf-8")
        for forbidden_path in (str(repo_root.resolve()), str(build_dir.resolve())):
            if forbidden_path in text:
                raise AssertionError(
                    f"Non-relocatable absolute path '{forbidden_path}' leaked into {path}"
                )

    for lic in (
        "share/licenses/gobot/LICENSE",
        "share/licenses/gobot/eigen/COPYING.MPL2",
        "share/licenses/gobot/eigen/COPYING.BSD",
        "share/licenses/gobot/eigen/COPYING.README",
        "share/licenses/gobot/eigen/PROVENANCE.md",
    ):
        if not (install_dir / lic).is_file():
            raise AssertionError(f"Missing installed license file: {install_dir / lic}")


def verify_mode(
    repo_root: Path,
    cmake_bin: str,
    ctest_bin: str,
    generator: str | None,
    build_type: str,
    shared: bool,
    tmp_root: Path,
) -> None:
    mode_name = "shared" if shared else "static"
    system_name = platform.system()
    print(f"\n=== Verifying GOB_BUILD_PROFILE=control ({mode_name}, {system_name}) ===", flush=True)

    build_dir = tmp_root / f"build-{mode_name}"
    install_dir = tmp_root / f"install-{mode_name}"
    consumer_src = tmp_root / f"consumer-src-{mode_name}"
    consumer_build = tmp_root / f"consumer-build-{mode_name}"

    cfg_cmd = [
        cmake_bin,
        "-S",
        str(repo_root),
        "-B",
        str(build_dir),
        f"-DCMAKE_BUILD_TYPE={build_type}",
        "-DGOB_BUILD_PROFILE=control",
        "-DGOB_BUILD_TESTS=ON",
        f"-DGOB_CONTROL_BUILD_SHARED={'ON' if shared else 'OFF'}",
    ]
    if generator:
        cfg_cmd.extend(["-G", generator])
    run(cfg_cmd)
    run([cmake_bin, "--build", str(build_dir), "--parallel"])
    run([ctest_bin, "--test-dir", str(build_dir), "--output-on-failure"])
    run([cmake_bin, "--install", str(build_dir), "--prefix", str(install_dir)])

    check_installed_cmake_relocatable(install_dir, repo_root, build_dir)

    lib_dir = install_dir / "lib"
    if not lib_dir.is_dir():
        lib_dir = install_dir / "lib64"
    if shared:
        if system_name == "Darwin":
            lib_candidates = sorted(lib_dir.glob("libgobot*.dylib"))
        else:
            lib_candidates = sorted(lib_dir.glob("libgobot.so*"))
        if not lib_candidates:
            raise AssertionError(f"No installed shared libgobot found under {lib_dir}")
        real_libs = [p for p in lib_candidates if not p.is_symlink()]
        shared_lib = real_libs[0] if real_libs else lib_candidates[0]
        check_dynamic_deps(shared_lib, system_name, expect_rpath_install_name=(system_name == "Darwin"))
        check_shared_symbols(shared_lib, system_name)
    else:
        static_lib = lib_dir / "libgobot.a"
        if not static_lib.is_file():
            raise AssertionError(f"Missing installed static library: {static_lib}")

    # Copy external consumer completely outside the Gobot source tree.
    shutil.copytree(repo_root / "tests/control/external_consumer", consumer_src)
    ext_cfg = [
        cmake_bin,
        "-S",
        str(consumer_src),
        "-B",
        str(consumer_build),
        f"-DCMAKE_BUILD_TYPE={build_type}",
        f"-DCMAKE_PREFIX_PATH={install_dir}",
    ]
    if generator:
        ext_cfg.extend(["-G", generator])
    run(ext_cfg)
    run([cmake_bin, "--build", str(consumer_build), "--parallel"])

    consumer_bin = consumer_build / "my_robot"
    clean_env = os.environ.copy()
    clean_env.pop("LD_LIBRARY_PATH", None)
    clean_env.pop("DYLD_LIBRARY_PATH", None)
    flag = "--expect-shared" if shared else "--expect-static"
    out = run([str(consumer_bin), flag], env=clean_env)
    print(f"  {out.strip()}")
    check_dynamic_deps(consumer_bin, system_name)
    print(f"[OK] {mode_name} install + external consumer + dynamic audit passed.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Gobot standalone control SDK (M1.1)")
    parser.add_argument("--cmake", default="cmake", help="CMake executable path")
    parser.add_argument("--ctest", default="ctest", help="CTest executable path")
    parser.add_argument("--generator", default=None, help="Optional CMake generator (e.g. Ninja)")
    parser.add_argument("--build-type", default="Release", help="CMake build type")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    audit_curated_eigen(repo_root)

    with tempfile.TemporaryDirectory(prefix="gobot-control-m11-") as tmp:
        tmp_root = Path(tmp)
        for shared in (False, True):
            verify_mode(
                repo_root=repo_root,
                cmake_bin=args.cmake,
                ctest_bin=args.ctest,
                generator=args.generator,
                build_type=args.build_type,
                shared=shared,
                tmp_root=tmp_root,
            )

    print("\nALL GOBOT CONTROL SDK M1.1 CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
