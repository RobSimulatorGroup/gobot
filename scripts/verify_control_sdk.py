#!/usr/bin/env python3
"""End-to-end verification script for Gobot standalone `control` SDK (M1.1).

Verifies on Linux and macOS (zero external Python dependencies):
1. Curated Eigen 3.4.0 manifest contains zero excluded LGPL-2.1 files.
2. Fast-math / FP-contraction flags (`-ffast-math`, `-Ofast`, etc.) and
   unimplemented `GOB_CONTROL_ALLOC_CHECK=ON` fail closed at configure time.
3. Vendored Eigen 3.4.0 strictly shadows ambient `-I` Eigen directories
   (verified with a synthetic poisoned `Eigen/` tree and, on Linux, system
   `/usr/include/eigen3` plus Ninja `.d` dependency inspection).
4. Static (`libgobot.a`) and shared (`libgobot.so` / `libgobot.dylib`) builds
   of `GOB_BUILD_PROFILE=control` pass CTest unit tests (including `dlopen`
   before/after subnormal FP-environment preservation in shared mode).
5. Installed CMake package (`GobotConfig.cmake`, `GobotTargets*.cmake`) is
   relocatable (zero references to Gobot source/build paths) and ships licenses.
6. External C++ consumer copied outside Gobot's source tree builds and runs via
   `find_package(Gobot CONFIG REQUIRED)` + `Gobot::gobot` WITHOUT setting
   `CXX_STANDARD` (and even with `-DCMAKE_CXX_STANDARD=14`), proving `Gobot::gobot`
   propagates `cxx_std_20`, AND a pure C11 (`LANGUAGES C`) external consumer
   builds and runs cleanly.
7. Dynamic dependency audit (`readelf -d` on Linux, `otool -L` on macOS) and
   symbol audits (`nm` / `readelf -sW`) confirm zero forbidden libraries, zero
   `set_fast_math` / `crtfastmath` constructor contamination, and zero leaked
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


def run(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    expect_fail: bool = False,
) -> str:
    print(f"+ {' '.join(cmd)}", flush=True)
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if expect_fail:
        if proc.returncode == 0:
            print(proc.stdout, file=sys.stderr)
            raise RuntimeError(f"Expected command to fail, but it succeeded: {' '.join(cmd)}")
        return proc.stdout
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


def verify_negative_configure_guards(
    repo_root: Path,
    cmake_bin: str,
    generator: str | None,
    tmp_root: Path,
) -> None:
    print("\n=== Verifying configure-time safety guards (P1-1 & P2-2) ===", flush=True)
    cases = [
        ("fast-math-cxxflags", {"CXXFLAGS": "-ffast-math -mfma"}, [], "forbids unsafe floating-point flag '-ffast-math'"),
        ("ofast-cxxflags", {"CXXFLAGS": "-Ofast"}, [], "forbids unsafe floating-point flag '-Ofast'"),
        ("fast-math-ldflags", {"LDFLAGS": "-ffast-math"}, [], "forbids unsafe floating-point flag '-ffast-math'"),
        ("fast-math-cmake-flag", {}, ["-DCMAKE_CXX_FLAGS=-funsafe-math-optimizations"], "forbids unsafe floating-point flag '-funsafe-math-optimizations'"),
        ("fp-contract-fast", {"CXXFLAGS": "-ffp-contract=fast"}, [], "forbids unsafe floating-point flag '-ffp-contract=fast'"),
        ("alloc-check-unimplemented", {}, ["-DGOB_CONTROL_ALLOC_CHECK=ON"], "GOB_CONTROL_ALLOC_CHECK=ON is not yet implemented"),
    ]
    for name, env_overrides, extra_args, expected_substr in cases:
        build_dir = tmp_root / f"neg-{name}"
        env = os.environ.copy()
        for k in ("CXXFLAGS", "CFLAGS", "LDFLAGS"):
            env.pop(k, None)
        env.update(env_overrides)
        cmd = [
            cmake_bin,
            "-S",
            str(repo_root),
            "-B",
            str(build_dir),
            "-DGOB_BUILD_PROFILE=control",
            *extra_args,
        ]
        if generator:
            cmd.extend(["-G", generator])
        out = run(cmd, env=env, expect_fail=True)
        normalized_out = " ".join(out.split())
        if expected_substr not in normalized_out:
            raise AssertionError(
                f"Negative guard '{name}' failed with unexpected output (expected {expected_substr!r}):\n{out}"
            )
    print("[OK] All fast-math and ALLOC_CHECK configure guards rejected invalid configs.")


def verify_eigen_priority(
    repo_root: Path,
    cmake_bin: str,
    ctest_bin: str,
    generator: str | None,
    build_type: str,
    tmp_root: Path,
) -> None:
    print("\n=== Verifying vendored Eigen 3.4.0 precedence over ambient -I (P2-1) ===", flush=True)
    poison_root = tmp_root / "poison_eigen3"
    (poison_root / "Eigen").mkdir(parents=True)
    for hdr in ("Core", "Cholesky"):
        (poison_root / "Eigen" / hdr).write_text(
            '#error "Ambient Eigen leaked over vendored 3rdparty/eigen!"\n',
            encoding="utf-8",
        )

    ambient_flags = [f"-I{poison_root}"]
    sys_eigen = Path("/usr/include/eigen3")
    if (sys_eigen / "Eigen" / "Core").is_file():
        ambient_flags.append(f"-I{sys_eigen}")

    build_dir = tmp_root / "build-eigen-prio"
    env = os.environ.copy()
    env["CXXFLAGS"] = " ".join(ambient_flags)
    cmd = [
        cmake_bin,
        "-S",
        str(repo_root),
        "-B",
        str(build_dir),
        f"-DCMAKE_BUILD_TYPE={build_type}",
        "-DGOB_BUILD_PROFILE=control",
        "-DGOB_BUILD_TESTS=ON",
    ]
    if generator:
        cmd.extend(["-G", generator])
    run(cmd, env=env)
    run([cmake_bin, "--build", str(build_dir), "--parallel"], env=env)
    run([ctest_bin, "--test-dir", str(build_dir), "--output-on-failure"], env=env)

    # Verify recorded compiler header dependencies when Ninja is available.
    if generator == "Ninja" and shutil.which("ninja"):
        deps_out = run(["ninja", "-C", str(build_dir), "-t", "deps"])
        eigen_deps: list[str] = []
        vendored_prefix = str((repo_root / "3rdparty" / "eigen").resolve())
        for line in deps_out.splitlines():
            stripped = line.strip()
            if "/Eigen/" in stripped or "\\Eigen\\" in stripped:
                resolved = str(Path(stripped).resolve())
                eigen_deps.append(resolved)
                if not resolved.startswith(vendored_prefix):
                    raise AssertionError(
                        f"Non-vendored Eigen header resolved during build: {resolved}"
                    )
        if not eigen_deps:
            raise AssertionError("Expected Eigen headers in ninja -t deps output, found none")
        print(f"  Verified {len(eigen_deps)} resolved Eigen headers all originate from {vendored_prefix}")
    print("[OK] Vendored Eigen 3.4.0 strictly shadows ambient -I directories.")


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
        # Also inspect full symbol table to prove crtfastmath.o (`set_fast_math`) is absent.
        sym_out = run(["readelf", "-sW", str(shared_lib)])
        if "set_fast_math" in sym_out or "crtfastmath" in sym_out:
            raise AssertionError(f"Detected crtfastmath / set_fast_math contamination in {shared_lib}")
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
        all_syms = run(["nm", str(shared_lib)])
        if "set_fast_math" in all_syms or "crtfastmath" in all_syms:
            raise AssertionError(f"Detected crtfastmath / set_fast_math contamination in {shared_lib}")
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

        # Also run the dlopen subnormal preservation test directly against the INSTALLED DSO.
        dlopen_bin = build_dir / "tests" / "control" / "test_control_dlopen_fp_env"
        if not dlopen_bin.is_file():
            raise AssertionError(f"Missing dlopen FP-env test binary: {dlopen_bin}")
        clean_env = os.environ.copy()
        clean_env.pop("LD_LIBRARY_PATH", None)
        clean_env.pop("DYLD_LIBRARY_PATH", None)
        run([str(dlopen_bin), str(shared_lib)], env=clean_env)
        print(f"  [OK] dlopen({shared_lib.name}) preserved subnormals (DBL_MIN * 0.5).")
    else:
        static_lib = lib_dir / "libgobot.a"
        if not static_lib.is_file():
            raise AssertionError(f"Missing installed static library: {static_lib}")

    clean_env = os.environ.copy()
    clean_env.pop("LD_LIBRARY_PATH", None)
    clean_env.pop("DYLD_LIBRARY_PATH", None)
    flag = "--expect-shared" if shared else "--expect-static"

    # 1. External C++ consumer with default C++ standard AND with explicit -DCMAKE_CXX_STANDARD=14
    #    (verifying Gobot::gobot propagates cxx_std_20 automatically — P3-1).
    for variant, extra_cmake_args in (
        ("default-std", []),
        ("cpp14-upgrade", ["-DCMAKE_CXX_STANDARD=14"]),
    ):
        consumer_src = tmp_root / f"consumer-src-{mode_name}-{variant}"
        consumer_build = tmp_root / f"consumer-build-{mode_name}-{variant}"
        shutil.copytree(repo_root / "tests/control/external_consumer", consumer_src)
        ext_cfg = [
            cmake_bin,
            "-S",
            str(consumer_src),
            "-B",
            str(consumer_build),
            f"-DCMAKE_BUILD_TYPE={build_type}",
            f"-DCMAKE_PREFIX_PATH={install_dir}",
            *extra_cmake_args,
        ]
        if generator:
            ext_cfg.extend(["-G", generator])
        run(ext_cfg)
        run([cmake_bin, "--build", str(consumer_build), "--parallel"])
        consumer_bin = consumer_build / "my_robot"
        out = run([str(consumer_bin), flag], env=clean_env)
        print(f"  [{variant}] {out.strip()}")
        check_dynamic_deps(consumer_bin, system_name)

    # 2. Pure C11 external consumer (`project(... LANGUAGES C)`) linking Gobot::gobot.
    c_src = tmp_root / f"c-consumer-src-{mode_name}"
    c_build = tmp_root / f"c-consumer-build-{mode_name}"
    shutil.copytree(repo_root / "tests/control/external_c_consumer", c_src)
    c_cfg = [
        cmake_bin,
        "-S",
        str(c_src),
        "-B",
        str(c_build),
        f"-DCMAKE_BUILD_TYPE={build_type}",
        f"-DCMAKE_PREFIX_PATH={install_dir}",
    ]
    if generator:
        c_cfg.extend(["-G", generator])
    run(c_cfg)
    run([cmake_bin, "--build", str(c_build), "--parallel"])
    c_bin = c_build / "my_c_robot"
    c_out = run([str(c_bin), flag], env=clean_env)
    print(f"  [pure-c11] {c_out.strip()}")
    check_dynamic_deps(c_bin, system_name)

    print(f"[OK] {mode_name} install + C++/C++14/C11 external consumers + dynamic/FP audit passed.")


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
        verify_negative_configure_guards(
            repo_root=repo_root,
            cmake_bin=args.cmake,
            generator=args.generator,
            tmp_root=tmp_root,
        )
        verify_eigen_priority(
            repo_root=repo_root,
            cmake_bin=args.cmake,
            ctest_bin=args.ctest,
            generator=args.generator,
            build_type=args.build_type,
            tmp_root=tmp_root,
        )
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
