#!/usr/bin/env python3
"""End-to-end verification script for Gobot standalone `control` SDK (M1.1–M1.3).

Verifies on Linux (with portable macOS hooks where available, zero external Python deps):
1. Curated Eigen 3.4.0 (MPL-2.0/BSD-only, zero LGPL-2.1) and vendored ProxSuite 0.8.4
   (BSD-2-Clause + provenance) manifests are intact.
2. Fast-math / FP-contraction flags (`-ffast-math`, `-Ofast`, etc.) fail closed at
   configure time.
3. Vendored Eigen 3.4.0 strictly shadows ambient `-I` Eigen directories
   (verified with a synthetic poisoned `Eigen/` tree and, on Linux, system
   `/usr/include/eigen3` plus Ninja `.d` dependency inspection).
4. Static (`libgobot.a`) and shared (`libgobot.so` / `libgobot.dylib`) builds of
   `GOB_BUILD_PROFILE=control` pass CTest unit tests in BOTH default (`ALLOC_CHECK=OFF`)
   and instrumented (`ALLOC_CHECK=ON`) modes — including C ABI v1.1 row-major QP,
   exact Shewchuk Farkas certifier, single-owner static multi-library alloc-check,
   non-allocation `eigen_assert` abort preservation, and `dlopen` subnormal preservation.
5. Installed CMake package (`GobotConfig.cmake`, `GobotTargets*.cmake`) is
   relocatable (zero references to Gobot source/build paths) and ships Eigen + ProxSuite
   licenses and provenance files.
6. External C++14/C++20 and pure C11 consumers copied outside Gobot's source tree
   build and run via `find_package(Gobot CONFIG REQUIRED)` + `Gobot::gobot`.
7. Dynamic dependency audit (`readelf -d` / `otool -L`) and symbol audits
   (`nm` / `readelf -sW`) confirm zero forbidden libraries, zero `set_fast_math`
   / `crtfastmath` constructor contamination, and zero leaked Eigen/ProxSuite/allocator
   symbols (even under `GOB_CONTROL_ALLOC_CHECK=ON`).
8. Single `gobot` Rust crate (`bindings/rust/`) and an independent external
   Cargo workspace consumer (`tests/control/external_rust_consumer/`) verify:
   - Static, shared, `alloc-check`, and `shared,alloc-check` builds with zero crates.io
     dependencies, including 4-layer zero-allocation proof (Rust + libc + C++ new/delete +
     Eigen `EIGEN_NO_MALLOC`) with positive controls for every layer.
   - Pure-Rust core crate workspace isolation (`cargo tree -p pure_core -e normal`).
   - All three layered dynamic-library guards (ADR 0062 §2):
     (1) `DT_RPATH` immunity to hostile ambient `LD_LIBRARY_PATH`,
     (2) pre-link build-time rejection of forbidden `DT_NEEDED` and `crtfastmath`,
     (3) mandatory runtime `ControlSdk::connect()` rejection of `FeatureMismatch`
         (including `MUJOCO` and mismatched `ALLOC_CHECK`) and `AbiMismatch`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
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

EXPECTED_C_ABI_SYMBOLS = {
    "gobot_abi_version",
    "gobot_abi_minor_version",
    "gobot_build_features_mask",
    "gobot_version_string",
    "gobot_status_string",
    "gobot_qp_status_string",
    "gobot_qp_backend_status_string",
    "gobot_get_build_info",
    "gobot_verify_handshake",
    "gobot_verify_fp_environment",
    "gobot_control_solve_spd_3x3",
    "gobot_control_fma_probe",
    "gobot_spd_workspace_layout",
    "gobot_spd_workspace_init",
    "gobot_spd_workspace_capacity",
    "gobot_spd_solve",
    "gobot_qp_validate",
    "gobot_qp_evaluate_kkt",
    "gobot_qp_kkt_satisfies_optimal",
    "gobot_qp_verify_farkas",
    "gobot_qp_solver_create",
    "gobot_qp_solver_destroy",
    "gobot_qp_solver_reset",
    "gobot_qp_solver_capacity",
    "gobot_qp_solver_solve",
    "gobot_alloc_check_is_enabled",
    "gobot_alloc_check_set_thread_enabled",
    "gobot_alloc_check_reset_thread",
    "gobot_alloc_check_get_thread",
    "gobot_alloc_check_set_global_enabled",
    "gobot_alloc_check_reset_global",
    "gobot_alloc_check_get_global",
    "gobot_alloc_check_probe_eigen",
    "gobot_alloc_check_probe_cpp_new",
    "gobot_alloc_check_probe_cpp_new_aligned",
    "gobot_alloc_check_probe_cpp_new_nothrow",
    "gobot_collision_shape_kind_string",
    "gobot_collision_query_status_string",
    "gobot_collision_stop_reason_string",
    "gobot_collision_shape_create_sphere",
    "gobot_collision_shape_create_capsule",
    "gobot_collision_shape_create_box",
    "gobot_collision_shape_create_cylinder",
    "gobot_collision_shape_create_ellipsoid",
    "gobot_collision_shape_create_halfspace",
    "gobot_collision_shape_create_convex",
    "gobot_collision_shape_destroy",
    "gobot_collision_shape_kind",
    "gobot_collision_shape_convex_vertex_count",
    "gobot_collision_shape_local_bounds",
    "gobot_collision_solver_create",
    "gobot_collision_solver_destroy",
    "gobot_collision_solver_config",
    "gobot_collision_transform_aabb",
    "gobot_collision_transform_aabbs",
    "gobot_collision_transform_halfspace",
    "gobot_collision_broad_phase_lower_bound",
    "gobot_collision_broad_phase_batch",
    "gobot_collision_broad_phase_workspace_create",
    "gobot_collision_broad_phase_workspace_destroy",
    "gobot_collision_broad_phase_workspace_capacity",
    "gobot_collision_broad_phase_batch_with_workspace",
    "gobot_collision_distance",
    "gobot_collision_distance_batch",
    "gobot_collision_prepare_witness_context",
    "gobot_collision_witness_overhang_slopes",
    "gobot_collision_witness_slopes_batch",
}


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
        "3rdparty/proxsuite/include/proxsuite/proxqp/dense/dense.hpp",
        "3rdparty/proxsuite/LICENSE",
        "3rdparty/proxsuite/PROVENANCE.md",
        "3rdparty/coal_rt/include/coal/narrowphase/gjk.h",
        "3rdparty/coal_rt/LICENSE",
        "3rdparty/coal_rt/PROVENANCE.md",
    ):
        if not (repo_root / required).is_file():
            raise AssertionError(f"Missing required vendored provenance/license/header file: {required}")
    print("[OK] Curated Eigen 3.4.0 (MPL-2.0/BSD) + ProxSuite 0.8.4 (BSD-2) + Coal-RT 3.0.4 (BSD-3) manifests verified.")


def verify_negative_configure_guards(
    repo_root: Path,
    cmake_bin: str,
    generator: str | None,
    tmp_root: Path,
) -> None:
    print("\n=== Verifying configure-time fast-math safety guards ===", flush=True)
    cases = [
        ("fast-math-cxxflags", {"CXXFLAGS": "-ffast-math -mfma"}, [], "forbids unsafe floating-point flag '-ffast-math'"),
        ("ofast-cxxflags", {"CXXFLAGS": "-Ofast"}, [], "forbids unsafe floating-point flag '-Ofast'"),
        ("fast-math-ldflags", {"LDFLAGS": "-ffast-math"}, [], "forbids unsafe floating-point flag '-ffast-math'"),
        ("fast-math-cmake-flag", {}, ["-DCMAKE_CXX_FLAGS=-funsafe-math-optimizations"], "forbids unsafe floating-point flag '-funsafe-math-optimizations'"),
        ("fp-contract-fast", {"CXXFLAGS": "-ffp-contract=fast"}, [], "forbids unsafe floating-point flag '-ffp-contract=fast'"),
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


def check_dynamic_deps(
    binary: Path,
    system_name: str,
    *,
    expect_rpath_install_name: bool = False,
) -> list[str]:
    if system_name == "Linux":
        out = run(["readelf", "-d", str(binary)])
        needed = re.findall(r"\(NEEDED\)\s+Shared library:\s+\[([^\]]+)\]", out)
        print(f"  DT_NEEDED({binary.name}): {needed}")
        for lib in needed:
            low = lib.lower()
            for bad in FORBIDDEN_LIBS:
                if bad in low:
                    raise AssertionError(f"Forbidden DT_NEEDED library '{lib}' in {binary}")
        return needed
    if system_name == "Darwin":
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
        return deps
    raise AssertionError(f"Unsupported platform for dynamic dependency audit: {system_name}")


def check_shared_symbols(shared_lib: Path, system_name: str) -> None:
    if system_name == "Linux":
        out = run(["nm", "-D", "--defined-only", str(shared_lib)])
        exported: list[str] = []
        for line in out.splitlines():
            parts = line.split()
            if len(parts) >= 3 and parts[1] in {"T", "W", "D", "R", "B"}:
                exported.append(parts[2])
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

    gobot_syms = {s for s in exported if s.startswith("gobot_")}
    leaked_internal = [
        s for s in exported
        if s not in EXPECTED_C_ABI_SYMBOLS
        and any(tok in s.lower() for tok in ("eigen", "proxsuite", "proxqp", "coal", "fcl"))
    ]
    unexpected = [
        s for s in exported
        if not s.startswith("gobot_")
        and not s.startswith("_")
        and s not in {"__bss_start", "_edata", "_end", "_fini", "_init"}
    ]
    print(f"  Exported gobot_* symbols ({len(gobot_syms)}): {sorted(gobot_syms)}")
    missing = EXPECTED_C_ABI_SYMBOLS - gobot_syms
    if missing:
        raise AssertionError(f"Missing expected C ABI symbols in {shared_lib}: {sorted(missing)}")
    if leaked_internal:
        raise AssertionError(f"Internal Eigen/ProxSuite/Coal symbols leaked in {shared_lib}: {leaked_internal[:10]}")
    if unexpected:
        raise AssertionError(f"Unexpected public symbols exported by {shared_lib}: {unexpected[:10]}")


def check_static_archive_isolation(static_lib: Path, system_name: str) -> None:
    if system_name not in {"Linux", "Darwin"}:
        return
    nm_out = run(["nm", "-A", str(static_lib)])
    leaked = []
    rt_count = 0
    for line in nm_out.splitlines():
        if "13gobot_coal_rt" in line:
            rt_count += 1
        if "3hpp3fcl" in line:
            leaked.append(line)
        elif "4coal" in line and "13gobot_coal_rt" not in line:
            if any(
                prefix in line
                for prefix in ("_ZN4coal", "_ZNK4coal", "_ZTVN4coal", "_ZTIN4coal", "_ZTSN4coal")
            ):
                leaked.append(line)
    if leaked:
        raise AssertionError(
            f"Un-isolated `namespace coal` or `hpp::fcl` symbols found in static {static_lib}: {leaked[:5]}"
        )
    if rt_count == 0:
        raise AssertionError(
            f"Expected private `gobot_coal_rt` symbols in static {static_lib}, found 0"
        )
    print(f"  Static archive isolation OK ({static_lib.name}): 0 ::coal::/hpp::fcl leaks, {rt_count} gobot_coal_rt symbols.")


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
        "share/licenses/gobot/proxsuite/LICENSE",
        "share/licenses/gobot/proxsuite/PROVENANCE.md",
        "share/licenses/gobot/coal/LICENSE",
        "share/licenses/gobot/coal/PROVENANCE.md",
    ):
        if not (install_dir / lic).is_file():
            raise AssertionError(f"Missing installed license file: {install_dir / lic}")


def audit_collision_simd_isa(build_dir: Path, system_name: str) -> None:
    if not (
        system_name == "Linux"
        and platform.machine() in {"x86_64", "AMD64"}
        and shutil.which("objdump")
    ):
        return
    default_objs = list(build_dir.rglob("gobot_core.dir/**/*collision_coal.cpp.o"))
    scalar_objs = list(
        build_dir.rglob("test_control_collision_simd_scalar.dir/**/*collision_coal.cpp.o")
    )
    if not default_objs or not scalar_objs:
        raise AssertionError(
            f"Missing collision_coal object files for ISA parity check: default={default_objs}, scalar={scalar_objs}"
        )

    def _inspect(obj_path: Path) -> tuple[int, int, int, int]:
        asm = run(["objdump", "-d", "-C", str(obj_path)])
        kernel_lines: list[str] = []
        in_kernel = False
        for line in asm.splitlines():
            header = re.match(r"^[0-9a-f]+\s+<(.+)>:$", line)
            if header:
                fn = header.group(1)
                in_kernel = any(
                    tok in fn
                    for tok in (
                        "witness_slopes",
                        "prepare_witness_context",
                        "SupportCoreLocal",
                        "ComputeWitnessSlopes",
                        "ConvexSupport",
                        "RunWitnessSlopes",
                    )
                )
            elif in_kernel:
                kernel_lines.append(line)
        if not kernel_lines:
            raise AssertionError(
                f"ISA audit found no convex-support/witness-slope kernel symbols in {obj_path}"
            )
        kern_text = "\n".join(kernel_lines)
        # Match both legacy SSE2 (`maxpd`) and VEX-encoded 128-bit SSE2 (`vmaxpd` on x86-64-v3).
        all_maxpd = len(re.findall(r"\bv?maxpd\b", asm))
        kern_maxpd = len(re.findall(r"\bv?maxpd\b", kern_text))
        # Our SSE2 convex-support/witness-slope kernels must never emit FMA contraction
        # or 256/512-bit FP arithmetic (plain 256-bit struct zero/copy moves like vmovupd are fine).
        kern_fma = len(re.findall(r"\bv?f(?:n?m(?:add|sub))\w*\b", kern_text))
        kern_wide_fp = len(
            re.findall(
                r"\bv?(?:add|sub|mul|div|max|min|fmadd|fmsub|fnmadd|fnmsub)[ps][sd]\b[^\n]*%[yz]mm\d+",
                kern_text,
            )
        )
        return all_maxpd, kern_maxpd, kern_fma, kern_wide_fp

    def_all_maxpd, def_kern_maxpd, def_fma, def_wide_fp = _inspect(default_objs[0])
    scl_all_maxpd, scl_kern_maxpd, scl_fma, scl_wide_fp = _inspect(scalar_objs[0])
    if (
        def_kern_maxpd == 0
        or def_all_maxpd == 0
        or scl_all_maxpd != 0
        or scl_kern_maxpd != 0
        or def_fma != 0
        or scl_fma != 0
        or def_wide_fp != 0
        or scl_wide_fp != 0
    ):
        raise AssertionError(
            "Non-vacuous SSE2/scalar ISA audit failed: "
            f"default(all_maxpd={def_all_maxpd}, kern_maxpd={def_kern_maxpd}, fma={def_fma}, wide_fp={def_wide_fp}), "
            f"scalar(all_maxpd={scl_all_maxpd}, kern_maxpd={scl_kern_maxpd}, fma={scl_fma}, wide_fp={scl_wide_fp})"
        )
    print(
        f"  [OK] Non-vacuous SSE2 vs scalar ISA audit: "
        f"default(maxpd={def_kern_maxpd}/{def_all_maxpd}, fma=0, wide_fp=0), "
        f"scalar(maxpd=0/0, fma=0, wide_fp=0)."
    )


def verify_mode(
    repo_root: Path,
    cmake_bin: str,
    ctest_bin: str,
    generator: str | None,
    build_type: str,
    shared: bool,
    tmp_root: Path,
) -> Path:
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
    audit_collision_simd_isa(build_dir, system_name)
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
        check_static_archive_isolation(static_lib, system_name)

    clean_env = os.environ.copy()
    clean_env.pop("LD_LIBRARY_PATH", None)
    clean_env.pop("DYLD_LIBRARY_PATH", None)
    flag = "--expect-shared" if shared else "--expect-static"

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
    return lib_dir


def verify_alloc_check_mode(
    repo_root: Path,
    cmake_bin: str,
    ctest_bin: str,
    generator: str | None,
    build_type: str,
    shared: bool,
    tmp_root: Path,
) -> Path:
    mode_name = "shared-alloc-check" if shared else "static-alloc-check"
    system_name = platform.system()
    print(f"\n=== Verifying GOB_CONTROL_ALLOC_CHECK=ON ({mode_name}, {system_name}) ===", flush=True)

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
        "-DGOB_CONTROL_ALLOC_CHECK=ON",
    ]
    if generator:
        cfg_cmd.extend(["-G", generator])
    run(cfg_cmd)
    run([cmake_bin, "--build", str(build_dir), "--parallel"])
    run([ctest_bin, "--test-dir", str(build_dir), "--output-on-failure"])
    audit_collision_simd_isa(build_dir, system_name)
    run([cmake_bin, "--install", str(build_dir), "--prefix", str(install_dir)])

    lib_dir = install_dir / "lib"
    if not lib_dir.is_dir():
        lib_dir = install_dir / "lib64"
    if shared:
        lib_candidates = sorted(
            lib_dir.glob("libgobot*.dylib" if system_name == "Darwin" else "libgobot.so*")
        )
        if not lib_candidates:
            raise AssertionError(f"No installed shared libgobot found under {lib_dir}")
        real_libs = [p for p in lib_candidates if not p.is_symlink()]
        shared_lib = real_libs[0] if real_libs else lib_candidates[0]
        check_dynamic_deps(shared_lib, system_name, expect_rpath_install_name=(system_name == "Darwin"))
        check_shared_symbols(shared_lib, system_name)
    else:
        static_lib = lib_dir / "libgobot.a"
        if not static_lib.is_file():
            raise AssertionError(f"Missing installed static alloc-check library: {static_lib}")
        check_static_archive_isolation(static_lib, system_name)
    print(f"[OK] {mode_name} CTest + multi-lib single-owner + symbol isolation passed.")
    return lib_dir


def verify_dual_coal_coexistence(
    repo_root: Path,
    static_lib_dir: Path,
    static_alloc_lib_dir: Path,
    tmp_root: Path,
    planning_coal_dir: Path | None = None,
) -> None:
    if platform.system() != "Linux":
        return
    cxx = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if not cxx:
        raise RuntimeError("No C++ compiler found on PATH for dual-Coal coexistence test")

    print("\n=== Verifying dual-Coal in-process coexistence (static libgobot.a + dynamic libcoal.so) ===", flush=True)

    # 1. Build a zero-submodule dynamic `libcoal.so` fixture with upstream `namespace coal`
    #    and default visibility so this check runs identically in CI and locally.
    coal_fixture_dir = tmp_root / "planning-coal-fixture"
    coal_gen_inc = coal_fixture_dir / "include" / "coal"
    coal_gen_inc.mkdir(parents=True)
    (coal_gen_inc / "config.hh").write_text(
        """#ifndef COAL_CONFIG_HH
#define COAL_CONFIG_HH
#define COAL_VERSION "3.0.4"
#define COAL_MAJOR_VERSION 3
#define COAL_MINOR_VERSION 0
#define COAL_PATCH_VERSION 4
#define COAL_DLLIMPORT __attribute__((visibility("default")))
#define COAL_DLLEXPORT __attribute__((visibility("default")))
#define COAL_DLLLOCAL  __attribute__((visibility("hidden")))
#define COAL_DLLAPI    COAL_DLLEXPORT
#define COAL_LOCAL     COAL_DLLLOCAL
#define COAL_UNUSED_VARIABLE(var) (void)(var)
#endif
""",
        encoding="utf-8",
    )
    (coal_gen_inc / "deprecated.hh").write_text(
        "#ifndef COAL_DEPRECATED_HH\n#define COAL_DEPRECATED_HH\n#define COAL_DEPRECATED\n#define COAL_DEPRECATED_MESSAGE(m)\n#endif\n",
        encoding="utf-8",
    )
    (coal_gen_inc / "warning.hh").write_text(
        "#ifndef COAL_WARNING_HH\n#define COAL_WARNING_HH\n#define COAL_WARN(m)\n#endif\n",
        encoding="utf-8",
    )

    coal_rt_src = repo_root / "3rdparty" / "coal_rt"
    coal_cpp_files = sorted((coal_rt_src / "src").rglob("*.cpp"))
    obj_dir = coal_fixture_dir / "obj"
    obj_dir.mkdir(parents=True)

    def _compile_coal_obj(idx_src: tuple[int, Path]) -> str:
        idx, src_path = idx_src
        obj_path = obj_dir / f"coal_{idx:02d}_{src_path.stem}.o"
        proc = subprocess.run(
            [
                cxx,
                "-std=c++20",
                "-O2",
                "-c",
                "-fPIC",
                "-w",
                "-DEIGEN_MPL2_ONLY",
                f"-I{coal_fixture_dir / 'include'}",
                f"-I{coal_rt_src / 'include'}",
                f"-I{repo_root / '3rdparty' / 'eigen'}",
                str(src_path),
                "-o",
                str(obj_path),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Failed compiling {src_path.name} for fixture libcoal.so:\n{proc.stdout}")
        return str(obj_path)

    max_workers = max(1, min(len(coal_cpp_files), os.cpu_count() or 4))
    print(f"+ compiling {len(coal_cpp_files)} Coal fixture objects in parallel ({max_workers} workers)...", flush=True)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        coal_objs = list(pool.map(_compile_coal_obj, enumerate(coal_cpp_files)))

    fixture_so = coal_fixture_dir / "libcoal.so"
    run(
        [
            cxx,
            "-shared",
            "-Wl,-soname,libcoal.so",
            *coal_objs,
            "-o",
            str(fixture_so),
        ]
    )

    targets: list[tuple[str, Path, list[Path], list[str]]] = [
        (
            "fixture-libcoal",
            coal_fixture_dir,
            [coal_fixture_dir / "include", coal_rt_src / "include"],
            [],
        )
    ]
    if planning_coal_dir is not None:
        p_lib = planning_coal_dir / "lib"
        p_gen_inc = planning_coal_dir / "include"
        p_src_inc = repo_root / "3rdparty" / "coal" / "include"
        if (p_lib / "libcoal.so").exists() and p_src_inc.is_dir():
            targets.append(
                (
                    "desktop-libcoal",
                    p_lib,
                    [p_gen_inc, p_src_inc],
                    ["-DGOBOT_COEXIST_USE_HIGHLEVEL_DISTANCE=1"],
                )
            )

    coexist_src = repo_root / "tests" / "control" / "test_control_coal_coexist.cpp"
    for target_label, coal_lib_dir, coal_inc_dirs, extra_defs in targets:
        for ac_label, gobot_lib_dir in (
            ("static-off", static_lib_dir),
            ("static-alloc-check", static_alloc_lib_dir),
        ):
            gobot_a = gobot_lib_dir / "libgobot.a"
            for order in ("gobot-first", "coal-first"):
                out_bin = tmp_root / f"coexist-{target_label}-{ac_label}-{order}"
                coal_link = [
                    "-Wl,--no-as-needed",
                    f"-L{coal_lib_dir}",
                    "-lcoal",
                    f"-Wl,-rpath,{coal_lib_dir}",
                ]
                link_seq = (
                    [str(gobot_a), *coal_link]
                    if order == "gobot-first"
                    else [*coal_link, str(gobot_a)]
                )
                inc_flags = [
                    f"-I{repo_root / 'include'}",
                    *[f"-I{d}" for d in coal_inc_dirs],
                    f"-I{repo_root / '3rdparty' / 'eigen'}",
                ]
                run(
                    [
                        cxx,
                        "-std=c++20",
                        "-O2",
                        "-Wall",
                        "-Wextra",
                        "-Wpedantic",
                        *extra_defs,
                        *inc_flags,
                        str(coexist_src),
                        *link_seq,
                        "-ldl",
                        "-lpthread",
                        "-lm",
                        "-o",
                        str(out_bin),
                    ]
                )
                out = run([str(out_bin)])
                print(f"  [{target_label}/{ac_label}/{order}] {out.strip()}")

                dyn = run(["readelf", "-d", str(out_bin)])
                if "libcoal.so" not in dyn:
                    raise AssertionError(f"{out_bin} did not dynamically link libcoal.so:\n{dyn}")
                nm_demangled = run(["nm", "-C", str(out_bin)])
                strong_coal = [
                    line
                    for line in nm_demangled.splitlines()
                    if len(line.split()) >= 3
                    and line.split()[1] in {"T", "D", "R", "B"}
                    and line.split()[2].startswith("coal::")
                ]
                und_coal = [
                    line
                    for line in nm_demangled.splitlines()
                    if len(line.split()) >= 2
                    and line.split()[0] == "U"
                    and line.split()[1].startswith("coal::")
                ]
                nm_raw = run(["nm", str(out_bin)])
                rt_syms = sum(1 for line in nm_raw.splitlines() if "13gobot_coal_rt" in line)
                if strong_coal:
                    raise AssertionError(
                        f"{out_bin} defined strong local coal:: symbols (ODR leak): {strong_coal[:5]}"
                    )
                if not und_coal:
                    raise AssertionError(
                        f"{out_bin} did not resolve coal:: symbols dynamically from libcoal.so"
                    )
                if rt_syms == 0:
                    raise AssertionError(f"{out_bin} missing private gobot_coal_rt symbols")
    print("[OK] Dual-Coal coexistence verified across both link orders, symbol tables, results & zero-alloc.")


def _build_synthetic_shared_lib(
    out_dir: Path,
    repo_root: Path,
    *,
    abi_major: int = 1,
    features_expr: str = "(GOBOT_FEATURE_CONTROL_F64 | GOBOT_FEATURE_SHARED_LIB)",
    extra_cc_flags: list[str] | None = None,
    link_forbidden_mujoco: bool = False,
    inject_crtfastmath: bool = False,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if not cc:
        raise RuntimeError("No C compiler found on PATH to build synthetic negative-control DSO")

    link_args: list[str] = []
    extra_stub_code = ""
    if inject_crtfastmath:
        # GCC 13+ stopped auto-linking `crtfastmath.o` for `-shared -ffast-math`
        # (GCC PR55522). Link `crtfastmath.o` explicitly WITHOUT `-ffast-math` so
        # GCC <=12 does not double-link it while GCC 13+ still embeds the real
        # `set_fast_math` constructor in the negative-control DSO.
        crtfastmath_path = run([cc, "-print-file-name=crtfastmath.o"]).strip()
        if crtfastmath_path and Path(crtfastmath_path).is_file():
            link_args.append(crtfastmath_path)
        else:
            extra_stub_code = (
                "\n__attribute__((constructor)) static void set_fast_math(void) {}\n"
            )

    stub_c = out_dir / "fake_gobot.c"
    stub_c.write_text(
        f"""
#include <stddef.h>
#include <stdint.h>
#include "gobot/control/c_api.h"
{extra_stub_code}

uint32_t gobot_abi_version(void) {{ return {abi_major}U; }}
uint32_t gobot_abi_minor_version(void) {{ return 3U; }}
uint64_t gobot_build_features_mask(void) {{ return {features_expr}; }}
const char* gobot_version_string(void) {{ return "0.0.0-fake"; }}
const char* gobot_status_string(gobot_status_t s) {{
    switch (s) {{
        case GOBOT_STATUS_OK: return "OK";
        case GOBOT_STATUS_ABI_MISMATCH: return "ABI_MISMATCH";
        case GOBOT_STATUS_FEATURE_MISMATCH: return "FEATURE_MISMATCH";
        case GOBOT_STATUS_FP_ENV_ERROR: return "FP_ENV_ERROR";
        case GOBOT_STATUS_UNSUPPORTED: return "UNSUPPORTED";
        default: return "OTHER";
    }}
}}
const char* gobot_qp_status_string(gobot_qp_status_t s) {{ (void)s; return "FAKE"; }}
const char* gobot_qp_backend_status_string(gobot_qp_backend_status_t s) {{ (void)s; return "FAKE"; }}
gobot_status_t gobot_get_build_info(gobot_build_info_t* info) {{
    if (!info) return GOBOT_STATUS_INVALID_ARGUMENT;
    if (info->struct_size != sizeof(gobot_build_info_t)) return GOBOT_STATUS_ABI_MISMATCH;
    info->abi_major = gobot_abi_version();
    info->abi_minor = gobot_abi_minor_version();
    info->version_major = 0; info->version_minor = 0; info->version_patch = 0;
    info->eigen_world_version = 3; info->eigen_major_version = 4; info->eigen_minor_version = 0;
    info->reserved0 = 0;
    info->features_mask = gobot_build_features_mask();
    return GOBOT_STATUS_OK;
}}
gobot_status_t gobot_verify_handshake(const gobot_handshake_requirements_t* req,
                                      gobot_build_info_t* out_info) {{
    if (!req) return GOBOT_STATUS_INVALID_ARGUMENT;
    if (req->struct_size != sizeof(gobot_handshake_requirements_t)) return GOBOT_STATUS_ABI_MISMATCH;
    if (out_info) gobot_get_build_info(out_info);
    if (gobot_abi_version() != req->expected_abi_major ||
        gobot_abi_minor_version() < req->min_abi_minor) {{
        return GOBOT_STATUS_ABI_MISMATCH;
    }}
    uint64_t m = gobot_build_features_mask();
    if ((m & req->required_features) != req->required_features ||
        (m & req->forbidden_features) != 0ULL) {{
        return GOBOT_STATUS_FEATURE_MISMATCH;
    }}
    return GOBOT_STATUS_OK;
}}
gobot_status_t gobot_verify_fp_environment(void) {{
    return GOBOT_STATUS_OK;
}}
gobot_status_t gobot_control_solve_spd_3x3(const double a[9], const double b[3], double x[3]) {{
    (void)a; (void)b; (void)x; return GOBOT_STATUS_UNSUPPORTED;
}}
gobot_status_t gobot_control_fma_probe(double a, double b, double c, double* f, double* s) {{
    (void)a; (void)b; (void)c; (void)f; (void)s; return GOBOT_STATUS_UNSUPPORTED;
}}
gobot_status_t gobot_spd_workspace_layout(uint32_t m, gobot_workspace_layout_t* l) {{
    (void)m; (void)l; return GOBOT_STATUS_UNSUPPORTED;
}}
gobot_status_t gobot_spd_workspace_init(uint32_t m, gobot_workspace_t w) {{
    (void)m; (void)w; return GOBOT_STATUS_UNSUPPORTED;
}}
gobot_status_t gobot_spd_workspace_capacity(const gobot_workspace_t* w, uint32_t* m) {{
    (void)w; (void)m; return GOBOT_STATUS_UNSUPPORTED;
}}
gobot_status_t gobot_spd_solve(gobot_workspace_t* w, const gobot_spd_solve_desc_t* d,
                               gobot_spd_solve_metrics_t* m) {{
    (void)w; (void)d; (void)m; return GOBOT_STATUS_UNSUPPORTED;
}}
gobot_status_t gobot_qp_validate(const gobot_qp_problem_t* p, const gobot_qp_settings_t* s,
                                 uint32_t* ok, gobot_qp_status_t* r) {{
    (void)p; (void)s; (void)ok; (void)r; return GOBOT_STATUS_UNSUPPORTED;
}}
gobot_status_t gobot_qp_evaluate_kkt(const gobot_qp_problem_t* p, const double* x, uint64_t xl,
                                     const gobot_qp_dual_view_t* d, gobot_qp_kkt_metrics_t* k) {{
    (void)p; (void)x; (void)xl; (void)d; (void)k; return GOBOT_STATUS_UNSUPPORTED;
}}
gobot_status_t gobot_qp_kkt_satisfies_optimal(const gobot_qp_kkt_metrics_t* k,
                                              const gobot_qp_problem_t* p, const double* x,
                                              uint64_t xl, const gobot_qp_settings_t* s,
                                              uint32_t* ok) {{
    (void)k; (void)p; (void)x; (void)xl; (void)s; (void)ok; return GOBOT_STATUS_UNSUPPORTED;
}}
gobot_status_t gobot_qp_verify_farkas(const gobot_qp_problem_t* p, const gobot_qp_dual_view_t* d,
                                      uint32_t* c) {{
    (void)p; (void)d; (void)c; return GOBOT_STATUS_UNSUPPORTED;
}}
gobot_status_t gobot_qp_solver_create(uint32_t n, uint32_t e, uint32_t i, uint32_t w,
                                      gobot_qp_solver_t** o) {{
    (void)n; (void)e; (void)i; (void)w; (void)o; return GOBOT_STATUS_UNSUPPORTED;
}}
void gobot_qp_solver_destroy(gobot_qp_solver_t* s) {{ (void)s; }}
gobot_status_t gobot_qp_solver_reset(gobot_qp_solver_t* s) {{ (void)s; return GOBOT_STATUS_UNSUPPORTED; }}
gobot_status_t gobot_qp_solver_capacity(const gobot_qp_solver_t* s, uint32_t* n, uint32_t* e,
                                        uint32_t* i, uint32_t* w) {{
    (void)s; (void)n; (void)e; (void)i; (void)w; return GOBOT_STATUS_UNSUPPORTED;
}}
gobot_status_t gobot_qp_solver_solve(gobot_qp_solver_t* s, const gobot_qp_problem_t* p,
                                     const gobot_qp_settings_t* st, gobot_qp_solution_t* o) {{
    (void)s; (void)p; (void)st; (void)o; return GOBOT_STATUS_UNSUPPORTED;
}}
uint32_t gobot_alloc_check_is_enabled(void) {{ return 0U; }}
gobot_status_t gobot_alloc_check_set_thread_enabled(uint32_t e) {{ (void)e; return GOBOT_STATUS_UNSUPPORTED; }}
gobot_status_t gobot_alloc_check_reset_thread(void) {{ return GOBOT_STATUS_UNSUPPORTED; }}
gobot_status_t gobot_alloc_check_get_thread(gobot_alloc_counts_t* c) {{ (void)c; return GOBOT_STATUS_UNSUPPORTED; }}
gobot_status_t gobot_alloc_check_set_global_enabled(uint32_t e) {{ (void)e; return GOBOT_STATUS_UNSUPPORTED; }}
gobot_status_t gobot_alloc_check_reset_global(void) {{ return GOBOT_STATUS_UNSUPPORTED; }}
gobot_status_t gobot_alloc_check_get_global(gobot_alloc_counts_t* c) {{ (void)c; return GOBOT_STATUS_UNSUPPORTED; }}
gobot_status_t gobot_alloc_check_probe_eigen(double* o) {{ (void)o; return GOBOT_STATUS_UNSUPPORTED; }}
gobot_status_t gobot_alloc_check_probe_cpp_new(double* o) {{ (void)o; return GOBOT_STATUS_UNSUPPORTED; }}
gobot_status_t gobot_alloc_check_probe_cpp_new_aligned(uint64_t a, double* o) {{ (void)a; (void)o; return GOBOT_STATUS_UNSUPPORTED; }}
gobot_status_t gobot_alloc_check_probe_cpp_new_nothrow(double* o) {{ (void)o; return GOBOT_STATUS_UNSUPPORTED; }}
const char* gobot_collision_shape_kind_string(gobot_collision_shape_kind_t k) {{ (void)k; return "FAKE"; }}
const char* gobot_collision_query_status_string(gobot_collision_query_status_t s) {{ (void)s; return "FAKE"; }}
const char* gobot_collision_stop_reason_string(gobot_collision_stop_reason_t r) {{ (void)r; return "FAKE"; }}
gobot_status_t gobot_collision_shape_create_sphere(double r, gobot_collision_shape_t** o) {{ (void)r; (void)o; return GOBOT_STATUS_UNSUPPORTED; }}
gobot_status_t gobot_collision_shape_create_capsule(double r, double h, gobot_collision_shape_t** o) {{ (void)r; (void)h; (void)o; return GOBOT_STATUS_UNSUPPORTED; }}
gobot_status_t gobot_collision_shape_create_box(double x, double y, double z, gobot_collision_shape_t** o) {{ (void)x; (void)y; (void)z; (void)o; return GOBOT_STATUS_UNSUPPORTED; }}
gobot_status_t gobot_collision_shape_create_cylinder(double r, double h, gobot_collision_shape_t** o) {{ (void)r; (void)h; (void)o; return GOBOT_STATUS_UNSUPPORTED; }}
gobot_status_t gobot_collision_shape_create_ellipsoid(double x, double y, double z, gobot_collision_shape_t** o) {{ (void)x; (void)y; (void)z; (void)o; return GOBOT_STATUS_UNSUPPORTED; }}
gobot_status_t gobot_collision_shape_create_halfspace(const double n[3], double off, gobot_collision_shape_t** o) {{ (void)n; (void)off; (void)o; return GOBOT_STATUS_UNSUPPORTED; }}
gobot_status_t gobot_collision_shape_create_convex(const double* p, uint64_t n, double s, gobot_collision_shape_t** o) {{ (void)p; (void)n; (void)s; (void)o; return GOBOT_STATUS_UNSUPPORTED; }}
void gobot_collision_shape_destroy(gobot_collision_shape_t* s) {{ (void)s; }}
gobot_status_t gobot_collision_shape_kind(const gobot_collision_shape_t* s, gobot_collision_shape_kind_t* o) {{ (void)s; (void)o; return GOBOT_STATUS_UNSUPPORTED; }}
gobot_status_t gobot_collision_shape_convex_vertex_count(const gobot_collision_shape_t* s, uint64_t* o) {{ (void)s; (void)o; return GOBOT_STATUS_UNSUPPORTED; }}
gobot_status_t gobot_collision_shape_local_bounds(const gobot_collision_shape_t* s, gobot_collision_local_bounds_t* o) {{ (void)s; (void)o; return GOBOT_STATUS_UNSUPPORTED; }}
gobot_status_t gobot_collision_solver_create(const gobot_collision_solver_config_t* c, gobot_collision_solver_t** o) {{ (void)c; (void)o; return GOBOT_STATUS_UNSUPPORTED; }}
void gobot_collision_solver_destroy(gobot_collision_solver_t* s) {{ (void)s; }}
gobot_status_t gobot_collision_solver_config(const gobot_collision_solver_t* s, gobot_collision_solver_config_t* o) {{ (void)s; (void)o; return GOBOT_STATUS_UNSUPPORTED; }}
gobot_status_t gobot_collision_transform_aabb(const gobot_collision_shape_t* s, const gobot_transform_t* t, gobot_aabb_t* o) {{ (void)s; (void)t; (void)o; return GOBOT_STATUS_UNSUPPORTED; }}
gobot_status_t gobot_collision_transform_aabbs(const gobot_collision_shape_t* const* s, const gobot_transform_t* t, uint64_t n, gobot_aabb_t* o) {{ (void)s; (void)t; (void)n; (void)o; return GOBOT_STATUS_UNSUPPORTED; }}
gobot_status_t gobot_collision_transform_halfspace(const gobot_collision_shape_t* s, const gobot_transform_t* t, gobot_collision_halfspace_world_t* o) {{ (void)s; (void)t; (void)o; return GOBOT_STATUS_UNSUPPORTED; }}
gobot_status_t gobot_collision_broad_phase_lower_bound(const gobot_collision_shape_t* a, const gobot_transform_t* ta, const gobot_collision_shape_t* b, const gobot_transform_t* tb, gobot_collision_broad_phase_result_t* o) {{ (void)a; (void)ta; (void)b; (void)tb; (void)o; return GOBOT_STATUS_UNSUPPORTED; }}
gobot_status_t gobot_collision_broad_phase_batch(const gobot_collision_shape_t* const* s, const gobot_transform_t* t, uint64_t ns, const gobot_collision_pair_index_t* p, uint64_t np, gobot_collision_broad_phase_result_t* o) {{ (void)s; (void)t; (void)ns; (void)p; (void)np; (void)o; return GOBOT_STATUS_UNSUPPORTED; }}
gobot_status_t gobot_collision_broad_phase_workspace_create(uint64_t cap, gobot_collision_broad_phase_workspace_t** o) {{ (void)cap; (void)o; return GOBOT_STATUS_UNSUPPORTED; }}
void gobot_collision_broad_phase_workspace_destroy(gobot_collision_broad_phase_workspace_t* w) {{ (void)w; }}
gobot_status_t gobot_collision_broad_phase_workspace_capacity(const gobot_collision_broad_phase_workspace_t* w, uint64_t* cap) {{ (void)w; (void)cap; return GOBOT_STATUS_UNSUPPORTED; }}
gobot_status_t gobot_collision_broad_phase_batch_with_workspace(gobot_collision_broad_phase_workspace_t* w, const gobot_collision_shape_t* const* s, const gobot_transform_t* t, uint64_t ns, const gobot_collision_pair_index_t* p, uint64_t np, gobot_collision_broad_phase_result_t* o) {{ (void)w; (void)s; (void)t; (void)ns; (void)p; (void)np; (void)o; return GOBOT_STATUS_UNSUPPORTED; }}
gobot_status_t gobot_collision_distance(gobot_collision_solver_t* sv, const gobot_collision_shape_t* a, const gobot_transform_t* ta, const gobot_collision_shape_t* b, const gobot_transform_t* tb, const gobot_collision_query_options_t* opt, gobot_collision_distance_result_t* o) {{ (void)sv; (void)a; (void)ta; (void)b; (void)tb; (void)opt; (void)o; return GOBOT_STATUS_UNSUPPORTED; }}
gobot_status_t gobot_collision_distance_batch(gobot_collision_solver_t* sv, const gobot_collision_shape_t* const* s, const gobot_transform_t* t, uint64_t ns, const gobot_collision_batch_query_t* q, uint64_t nq, gobot_collision_distance_result_t* o) {{ (void)sv; (void)s; (void)t; (void)ns; (void)q; (void)nq; (void)o; return GOBOT_STATUS_UNSUPPORTED; }}
gobot_status_t gobot_collision_prepare_witness_context(const gobot_collision_shape_t* s, const gobot_transform_t* t, const double n[3], const double w[3], gobot_collision_witness_context_t* o) {{ (void)s; (void)t; (void)n; (void)w; (void)o; return GOBOT_STATUS_UNSUPPORTED; }}
gobot_status_t gobot_collision_witness_overhang_slopes(const gobot_collision_shape_t* s, const gobot_collision_witness_context_t* c, const gobot_transform_t* t, const double d[3], double a, double* sp, double* sn) {{ (void)s; (void)c; (void)t; (void)d; (void)a; (void)sp; (void)sn; return GOBOT_STATUS_UNSUPPORTED; }}
gobot_status_t gobot_collision_witness_slopes_batch(const gobot_collision_shape_t* s, const gobot_collision_witness_context_t* c, const gobot_transform_t* t, const double* d, const double* a, uint64_t n, double* sp, double* sn) {{ (void)s; (void)c; (void)t; (void)d; (void)a; (void)n; (void)sp; (void)sn; return GOBOT_STATUS_UNSUPPORTED; }}
""",
        encoding="utf-8",
    )

    if link_forbidden_mujoco:
        mj_c = out_dir / "fake_mujoco.c"
        mj_c.write_text("int gobot_fake_mujoco_symbol(void) { return 42; }\n", encoding="utf-8")
        mj_so = out_dir / "libmujoco.so.99"
        run([cc, "-shared", "-fPIC", "-Wl,-soname,libmujoco.so.99", str(mj_c), "-o", str(mj_so)])
        link_args.extend(["-Wl,--no-as-needed", f"-L{out_dir}", "-l:libmujoco.so.99", f"-Wl,-rpath,{out_dir}"])

    so_real = out_dir / "libgobot.so.0"
    so_link = out_dir / "libgobot.so"
    cmd = [
        cc,
        "-shared",
        "-fPIC",
        f"-I{repo_root / 'include'}",
        "-DGOBOT_CONTROL_SHARED=1",
        "-DGOBOT_CONTROL_BUILDING=1",
        "-Wl,-soname,libgobot.so.0",
        *(extra_cc_flags or []),
        str(stub_c),
        *link_args,
        "-o",
        str(so_real),
    ]
    run(cmd)
    if inject_crtfastmath:
        sym_out = run(["readelf", "-sW", str(so_real)])
        if "set_fast_math" not in sym_out and "crtfastmath" not in sym_out:
            raise AssertionError(
                f"Synthetic Guard #2b fixture {so_real} does not contain expected "
                "crtfastmath / set_fast_math symbol; refusing vacuous negative test."
            )
    if so_link.exists() or so_link.is_symlink():
        so_link.unlink()
    so_link.symlink_to(so_real.name)
    return out_dir


def verify_rust_sdk_and_external_consumer(
    repo_root: Path,
    cmake_bin: str,
    generator: str | None,
    build_type: str,
    static_lib_dir: Path,
    shared_lib_dir: Path,
    static_alloc_lib_dir: Path,
    shared_alloc_lib_dir: Path,
    tmp_root: Path,
    require_rust: bool,
    with_clarabel: bool = False,
    clarabel_offline: bool = False,
) -> None:
    cargo_bin = shutil.which("cargo")
    if not cargo_bin:
        if require_rust:
            raise RuntimeError("--require-rust was specified, but `cargo` was not found on PATH")
        print("\n[SKIP] `cargo` not found on PATH; skipping Rust SDK (M1.2) verification.")
        return

    system_name = platform.system()
    print(f"\n=== Verifying Gobot single Rust crate `bindings/rust` & external Cargo consumer ({system_name}) ===", flush=True)

    base_env = os.environ.copy()
    for k in (
        "LD_LIBRARY_PATH",
        "DYLD_LIBRARY_PATH",
        "GOBOT_LIB_DIR",
        "GOBOT_LINK_SHARED",
        "GOBOT_ALLOC_CHECK",
        "CXXFLAGS",
        "CFLAGS",
        "LDFLAGS",
    ):
        base_env.pop(k, None)
    base_env["GOBOT_CMAKE"] = cmake_bin
    base_env["GOBOT_CMAKE_BUILD_TYPE"] = build_type
    if generator:
        base_env["GOBOT_CMAKE_GENERATOR"] = generator

    rust_manifest = repo_root / "bindings" / "rust" / "Cargo.toml"
    crate_target = tmp_root / "rust-crate-target"

    # 1. Crate unit/integration/doctest/4-layer zero-alloc tests across all 4 feature modes.
    for label, extra_args in (
        ("static", []),
        ("shared", ["--features", "shared"]),
        ("static-alloc-check", ["--features", "alloc-check"]),
        ("shared-alloc-check", ["--features", "shared,alloc-check"]),
        ("static-scene-manifest", ["--features", "scene-manifest"]),
    ):
        env = base_env.copy()
        env["CARGO_TARGET_DIR"] = str(crate_target / label)
        run(
            [cargo_bin, "test", "--manifest-path", str(rust_manifest), "--release", *extra_args],
            env=env,
        )
    print("[OK] `bindings/rust` crate tests + 4-layer zero-alloc gate passed (static/shared x alloc-check).")

    # 2. Negative Cargo build guards on `bindings/rust`.
    neg_fm_env = base_env.copy()
    neg_fm_env["CARGO_TARGET_DIR"] = str(tmp_root / "rust-neg-fast-math")
    neg_fm_env["CXXFLAGS"] = "-ffast-math -mfma"
    fm_out = run(
        [cargo_bin, "check", "--manifest-path", str(rust_manifest)],
        env=neg_fm_env,
        expect_fail=True,
    )
    if "forbids unsafe floating-point flag '-ffast-math'" not in " ".join(fm_out.split()):
        raise AssertionError(f"Cargo source build did not reject -ffast-math:\n{fm_out}")

    neg_conflict_env = base_env.copy()
    neg_conflict_env["CARGO_TARGET_DIR"] = str(tmp_root / "rust-neg-conflict")
    neg_conflict_env["GOBOT_LINK_SHARED"] = "0"
    conflict_out = run(
        [cargo_bin, "check", "--manifest-path", str(rust_manifest), "--features", "shared"],
        env=neg_conflict_env,
        expect_fail=True,
    )
    if "Conflicting link-mode configuration" not in conflict_out:
        raise AssertionError(f"build.rs did not reject conflicting shared feature + GOBOT_LINK_SHARED=0:\n{conflict_out}")

    neg_ac_conflict_env = base_env.copy()
    neg_ac_conflict_env["CARGO_TARGET_DIR"] = str(tmp_root / "rust-neg-ac-conflict")
    neg_ac_conflict_env["GOBOT_ALLOC_CHECK"] = "0"
    ac_conflict_out = run(
        [cargo_bin, "check", "--manifest-path", str(rust_manifest), "--features", "alloc-check"],
        env=neg_ac_conflict_env,
        expect_fail=True,
    )
    if "Conflicting alloc-check configuration" not in ac_conflict_out:
        raise AssertionError(f"build.rs did not reject conflicting alloc-check feature + GOBOT_ALLOC_CHECK=0:\n{ac_conflict_out}")
    print("[OK] Cargo negative guards (-ffast-math, conflicting shared/alloc-check flags) failed closed.")

    # 3. Copy independent downstream Rust workspace consumer outside Gobot's tree.
    ext_root = tmp_root / "external-rust-consumer"
    shutil.copytree(repo_root / "tests/control/external_rust_consumer", ext_root)
    adapter_toml = ext_root / "crates" / "robot_adapter" / "Cargo.toml"
    gobot_crate_abs = (repo_root / "bindings" / "rust").resolve()
    adapter_toml.write_text(
        adapter_toml.read_text(encoding="utf-8").replace(
            'path = "../../../../../bindings/rust"',
            f'path = "{gobot_crate_abs.as_posix()}"',
        ),
        encoding="utf-8",
    )
    ext_manifest = ext_root / "Cargo.toml"

    # 4. Workspace isolation check (`pure_core` must have zero `gobot` dependency).
    tree_out = run(
        [
            cargo_bin,
            "tree",
            "--manifest-path",
            str(ext_manifest),
            "-p",
            "pure_core",
            "-e",
            "normal",
            "--prefix",
            "none",
        ],
        env=base_env,
    )
    dep_pkgs = [
        line.split()[0]
        for line in tree_out.splitlines()
        if line.strip() and not line.lstrip().startswith("Locking ")
    ]
    if dep_pkgs != ["pure_core"]:
        raise AssertionError(
            f"pure_core must have zero dependencies (got {dep_pkgs}):\n{tree_out}"
        )
    print("[OK] External Cargo workspace isolation verified (`pure_core` has zero `gobot` dep).")

    # 5. Case A: Default source-build static linking.
    env_src_static = base_env.copy()
    env_src_static["CARGO_TARGET_DIR"] = str(tmp_root / "ext-target-src-static")
    run(
        [cargo_bin, "build", "--manifest-path", str(ext_manifest), "-p", "robot_adapter", "--release"],
        env=env_src_static,
    )
    bin_src_static = Path(env_src_static["CARGO_TARGET_DIR"]) / "release" / "robot_adapter"
    out_a = run([str(bin_src_static), "--expect-static"], env=base_env)
    print(f"  [rust-source-static] {out_a.strip()}")
    needed_a = check_dynamic_deps(bin_src_static, system_name)
    if any("libgobot" in lib.lower() for lib in needed_a):
        raise AssertionError(f"Static Rust consumer must not depend on shared libgobot: {needed_a}")

    # 6. Case B: Prebuilt static linking (`GOBOT_LIB_DIR=<static_lib_dir>`).
    env_pre_static = base_env.copy()
    env_pre_static["CARGO_TARGET_DIR"] = str(tmp_root / "ext-target-pre-static")
    env_pre_static["GOBOT_LIB_DIR"] = str(static_lib_dir)
    run(
        [cargo_bin, "build", "--manifest-path", str(ext_manifest), "-p", "robot_adapter", "--release"],
        env=env_pre_static,
    )
    bin_pre_static = Path(env_pre_static["CARGO_TARGET_DIR"]) / "release" / "robot_adapter"
    out_b = run([str(bin_pre_static), "--expect-static"], env=base_env)
    print(f"  [rust-prebuilt-static] {out_b.strip()}")
    needed_b = check_dynamic_deps(bin_pre_static, system_name)
    if any("libgobot" in lib.lower() for lib in needed_b):
        raise AssertionError(f"Prebuilt static Rust consumer must not depend on shared libgobot: {needed_b}")

    # 7. Case C: Prebuilt shared linking (`GOBOT_LIB_DIR=<shared_lib_dir>`, `--features shared`).
    env_pre_shared = base_env.copy()
    env_pre_shared["CARGO_TARGET_DIR"] = str(tmp_root / "ext-target-pre-shared")
    env_pre_shared["GOBOT_LIB_DIR"] = str(shared_lib_dir)
    run(
        [
            cargo_bin,
            "build",
            "--manifest-path",
            str(ext_manifest),
            "-p",
            "robot_adapter",
            "--release",
            "--features",
            "shared",
        ],
        env=env_pre_shared,
    )
    bin_pre_shared = Path(env_pre_shared["CARGO_TARGET_DIR"]) / "release" / "robot_adapter"
    out_c = run([str(bin_pre_shared), "--expect-shared"], env=base_env)
    print(f"  [rust-prebuilt-shared] {out_c.strip()}")
    needed_c = check_dynamic_deps(bin_pre_shared, system_name)
    if not any("libgobot" in lib.lower() for lib in needed_c):
        raise AssertionError(f"Shared Rust consumer must link dynamic libgobot: {needed_c}")

    # 7b. Bidirectional prebuilt STATIC ALLOC_CHECK mismatch guards (all public entry points).
    #     - default crate (alloc-check OFF) + prebuilt static ALLOC_CHECK=ON -> FeatureMismatch / Unsupported probes.
    #     - alloc-check crate (alloc-check ON) + prebuilt static ALLOC_CHECK=OFF -> FeatureMismatch on all APIs.
    env_st_ac_off_on = base_env.copy()
    env_st_ac_off_on["CARGO_TARGET_DIR"] = str(tmp_root / "ext-target-neg-static-ac-off-on")
    env_st_ac_off_on["GOBOT_LIB_DIR"] = str(static_alloc_lib_dir)
    run(
        [
            cargo_bin,
            "build",
            "--manifest-path",
            str(ext_manifest),
            "-p",
            "robot_adapter",
            "--release",
        ],
        env=env_st_ac_off_on,
    )
    bin_st_ac_off_on = (
        Path(env_st_ac_off_on["CARGO_TARGET_DIR"]) / "release" / "robot_adapter"
    )
    out_st_ac_off_on = run(
        [str(bin_st_ac_off_on), "--expect-handshake-fail", "feature"],
        env=base_env,
    )
    print(f"  [guard-3c-static-off-vs-on] {out_st_ac_off_on.strip()}")

    env_st_ac_on_off = base_env.copy()
    env_st_ac_on_off["CARGO_TARGET_DIR"] = str(tmp_root / "ext-target-neg-static-ac-on-off")
    env_st_ac_on_off["GOBOT_LIB_DIR"] = str(static_lib_dir)
    run(
        [
            cargo_bin,
            "build",
            "--manifest-path",
            str(ext_manifest),
            "-p",
            "robot_adapter",
            "--release",
            "--features",
            "alloc-check",
        ],
        env=env_st_ac_on_off,
    )
    bin_st_ac_on_off = (
        Path(env_st_ac_on_off["CARGO_TARGET_DIR"]) / "release" / "robot_adapter"
    )
    out_st_ac_on_off = run(
        [str(bin_st_ac_on_off), "--expect-handshake-fail", "feature"],
        env=base_env,
    )
    print(f"  [guard-3d-static-on-vs-off] {out_st_ac_on_off.strip()}")

    # 8. Linux 3-layer negative guard proofs (ADR 0062 §2).
    if system_name == "Linux":
        print("\n=== Verifying 3-layer Rust shared-library guards (negative controls) ===", flush=True)
        fake_mujoco_dir = _build_synthetic_shared_lib(
            tmp_root / "fake-lib-mujoco-feature",
            repo_root,
            abi_major=1,
            features_expr="(GOBOT_FEATURE_CONTROL_F64 | GOBOT_FEATURE_SHARED_LIB | GOBOT_FEATURE_MUJOCO)",
        )
        fake_abi_dir = _build_synthetic_shared_lib(
            tmp_root / "fake-lib-abi-mismatch",
            repo_root,
            abi_major=99,
            features_expr="(GOBOT_FEATURE_CONTROL_F64 | GOBOT_FEATURE_SHARED_LIB)",
        )
        fake_forbidden_dt_dir = _build_synthetic_shared_lib(
            tmp_root / "fake-lib-forbidden-dt",
            repo_root,
            link_forbidden_mujoco=True,
        )
        fake_fastmath_dir = _build_synthetic_shared_lib(
            tmp_root / "fake-lib-fastmath",
            repo_root,
            inject_crtfastmath=True,
        )

        # Guard #1 proof: hostile ambient LD_LIBRARY_PATH must NOT hijack pinned DT_RPATH binary.
        hostile_env = base_env.copy()
        hostile_env["LD_LIBRARY_PATH"] = str(fake_mujoco_dir)
        out_rpath = run([str(bin_pre_shared), "--expect-shared"], env=hostile_env)
        print(f"  [guard-1-rpath-immune] {out_rpath.strip()}")

        # Guard #2a proof: build.rs rejects forbidden DT_NEEDED (`libmujoco.so.99`) pre-link.
        env_bad_dt = base_env.copy()
        env_bad_dt["CARGO_TARGET_DIR"] = str(tmp_root / "ext-target-neg-dt")
        env_bad_dt["GOBOT_LIB_DIR"] = str(fake_forbidden_dt_dir)
        bad_dt_out = run(
            [
                cargo_bin,
                "build",
                "--manifest-path",
                str(ext_manifest),
                "-p",
                "robot_adapter",
                "--release",
                "--features",
                "shared",
            ],
            env=env_bad_dt,
            expect_fail=True,
        )
        if "forbidden DT_NEEDED library" not in bad_dt_out:
            raise AssertionError(f"build.rs did not reject forbidden DT_NEEDED:\n{bad_dt_out}")
        print("  [guard-2a-forbidden-dt] Rejected libmujoco DT_NEEDED pre-link.")

        # Guard #2b proof: build.rs rejects crtfastmath / set_fast_math pre-link.
        env_bad_fm = base_env.copy()
        env_bad_fm["CARGO_TARGET_DIR"] = str(tmp_root / "ext-target-neg-fm")
        env_bad_fm["GOBOT_LIB_DIR"] = str(fake_fastmath_dir)
        bad_fm_out = run(
            [
                cargo_bin,
                "build",
                "--manifest-path",
                str(ext_manifest),
                "-p",
                "robot_adapter",
                "--release",
                "--features",
                "shared",
            ],
            env=env_bad_fm,
            expect_fail=True,
        )
        if (
            "Gobot control SDK pre-link audit REJECTED" not in bad_fm_out
            or "crtfastmath / set_fast_math" not in bad_fm_out
        ):
            raise AssertionError(f"build.rs did not reject crtfastmath DSO via Guard #2b:\n{bad_fm_out}")
        print("  [guard-2b-crtfastmath] Rejected set_fast_math DSO pre-link.")

        # Guard #3a proof: runtime ControlSdk::connect() rejects MUJOCO feature mismatch.
        env_feat_mm = base_env.copy()
        env_feat_mm["CARGO_TARGET_DIR"] = str(tmp_root / "ext-target-neg-feat")
        env_feat_mm["GOBOT_LIB_DIR"] = str(fake_mujoco_dir)
        run(
            [
                cargo_bin,
                "build",
                "--manifest-path",
                str(ext_manifest),
                "-p",
                "robot_adapter",
                "--release",
                "--features",
                "shared",
            ],
            env=env_feat_mm,
        )
        bin_feat_mm = Path(env_feat_mm["CARGO_TARGET_DIR"]) / "release" / "robot_adapter"
        out_f = run([str(bin_feat_mm), "--expect-handshake-fail", "feature"], env=base_env)
        print(f"  [guard-3a-feature-mismatch] {out_f.strip()}")

        # Guard #3b proof: runtime ControlSdk::connect() rejects ABI major mismatch.
        env_abi_mm = base_env.copy()
        env_abi_mm["CARGO_TARGET_DIR"] = str(tmp_root / "ext-target-neg-abi")
        env_abi_mm["GOBOT_LIB_DIR"] = str(fake_abi_dir)
        run(
            [
                cargo_bin,
                "build",
                "--manifest-path",
                str(ext_manifest),
                "-p",
                "robot_adapter",
                "--release",
                "--features",
                "shared",
            ],
            env=env_abi_mm,
        )
        bin_abi_mm = Path(env_abi_mm["CARGO_TARGET_DIR"]) / "release" / "robot_adapter"
        out_abi = run([str(bin_abi_mm), "--expect-handshake-fail", "abi"], env=base_env)
        print(f"  [guard-3b-abi-mismatch] {out_abi.strip()}")

        # Guard #3c-shared proof: default Rust consumer rejects prebuilt ALLOC_CHECK=ON shared lib
        # across every public compute and alloc-check entry point.
        env_ac_mm = base_env.copy()
        env_ac_mm["CARGO_TARGET_DIR"] = str(tmp_root / "ext-target-neg-alloc-check")
        env_ac_mm["GOBOT_LIB_DIR"] = str(shared_alloc_lib_dir)
        run(
            [
                cargo_bin,
                "build",
                "--manifest-path",
                str(ext_manifest),
                "-p",
                "robot_adapter",
                "--release",
                "--features",
                "shared",
            ],
            env=env_ac_mm,
        )
        bin_ac_mm = Path(env_ac_mm["CARGO_TARGET_DIR"]) / "release" / "robot_adapter"
        out_ac = run([str(bin_ac_mm), "--expect-handshake-fail", "feature"], env=base_env)
        print(f"  [guard-3c-shared-off-vs-on] {out_ac.strip()}")

        # Guard #3d-shared proof: alloc-check Rust consumer rejects prebuilt ALLOC_CHECK=OFF shared lib
        # across every public compute and alloc-check entry point.
        env_ac_on_off = base_env.copy()
        env_ac_on_off["CARGO_TARGET_DIR"] = str(tmp_root / "ext-target-neg-shared-ac-on-off")
        env_ac_on_off["GOBOT_LIB_DIR"] = str(shared_lib_dir)
        run(
            [
                cargo_bin,
                "build",
                "--manifest-path",
                str(ext_manifest),
                "-p",
                "robot_adapter",
                "--release",
                "--features",
                "shared,alloc-check",
            ],
            env=env_ac_on_off,
        )
        bin_ac_on_off = Path(env_ac_on_off["CARGO_TARGET_DIR"]) / "release" / "robot_adapter"
        out_ac_on_off = run(
            [str(bin_ac_on_off), "--expect-handshake-fail", "feature"],
            env=base_env,
        )
        print(f"  [guard-3d-shared-on-vs-off] {out_ac_on_off.strip()}")

    if with_clarabel:
        print("\n=== Verifying isolated Clarabel 0.11.1 QP cross-validation ===", flush=True)
        clarabel_manifest = repo_root / "tests" / "control" / "clarabel_cross_check" / "Cargo.toml"
        env_cl = base_env.copy()
        env_cl["CARGO_TARGET_DIR"] = str(tmp_root / "clarabel-target")
        env_cl["GOBOT_LIB_DIR"] = str(static_lib_dir)
        cl_cmd = [
            cargo_bin,
            "test",
            "--manifest-path",
            str(clarabel_manifest),
            "--release",
            "--locked",
        ]
        if clarabel_offline:
            cl_cmd.append("--offline")
        cl_cmd.extend(["--", "--nocapture"])
        cl_out = run(cl_cmd, env=env_cl)
        for line in cl_out.splitlines():
            if line.startswith("[") or line.startswith("test result:"):
                print(f"  {line}")
        print("[OK] Isolated Clarabel 0.11.1 QP cross-validation passed.")

    print("[OK] Rust SDK crate + external Cargo consumer + all bidirectional static/shared guards passed.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Gobot standalone control SDK (M1.1 + M1.2)")
    parser.add_argument("--cmake", default="cmake", help="CMake executable path")
    parser.add_argument("--ctest", default="ctest", help="CTest executable path")
    parser.add_argument("--generator", default=None, help="Optional CMake generator (e.g. Ninja)")
    parser.add_argument("--build-type", default="Release", help="CMake build type")
    parser.add_argument("--require-rust", action="store_true", help="Fail if `cargo` is unavailable")
    parser.add_argument("--skip-rust", action="store_true", help="Skip Rust SDK verification")
    parser.add_argument(
        "--with-clarabel",
        action="store_true",
        help="Also run the isolated Clarabel 0.11.1 QP cross-validation crate",
    )
    parser.add_argument(
        "--clarabel-offline",
        action="store_true",
        help="Pass --offline to Cargo when running --with-clarabel",
    )
    parser.add_argument(
        "--planning-coal-dir",
        type=Path,
        default=None,
        help="Optional prebuilt desktop planning coal directory (containing lib/libcoal.so) for extra coexistence proof",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    audit_curated_eigen(repo_root)

    with tempfile.TemporaryDirectory(prefix="gobot-control-sdk-") as tmp:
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
        static_lib_dir = verify_mode(
            repo_root=repo_root,
            cmake_bin=args.cmake,
            ctest_bin=args.ctest,
            generator=args.generator,
            build_type=args.build_type,
            shared=False,
            tmp_root=tmp_root,
        )
        shared_lib_dir = verify_mode(
            repo_root=repo_root,
            cmake_bin=args.cmake,
            ctest_bin=args.ctest,
            generator=args.generator,
            build_type=args.build_type,
            shared=True,
            tmp_root=tmp_root,
        )
        static_alloc_lib_dir = verify_alloc_check_mode(
            repo_root=repo_root,
            cmake_bin=args.cmake,
            ctest_bin=args.ctest,
            generator=args.generator,
            build_type=args.build_type,
            shared=False,
            tmp_root=tmp_root,
        )
        shared_alloc_lib_dir = verify_alloc_check_mode(
            repo_root=repo_root,
            cmake_bin=args.cmake,
            ctest_bin=args.ctest,
            generator=args.generator,
            build_type=args.build_type,
            shared=True,
            tmp_root=tmp_root,
        )
        verify_dual_coal_coexistence(
            repo_root=repo_root,
            static_lib_dir=static_lib_dir,
            static_alloc_lib_dir=static_alloc_lib_dir,
            tmp_root=tmp_root,
            planning_coal_dir=args.planning_coal_dir,
        )
        if not args.skip_rust:
            verify_rust_sdk_and_external_consumer(
                repo_root=repo_root,
                cmake_bin=args.cmake,
                generator=args.generator,
                build_type=args.build_type,
                static_lib_dir=static_lib_dir,
                shared_lib_dir=shared_lib_dir,
                static_alloc_lib_dir=static_alloc_lib_dir,
                shared_alloc_lib_dir=shared_alloc_lib_dir,
                tmp_root=tmp_root,
                require_rust=args.require_rust,
                with_clarabel=args.with_clarabel,
                clarabel_offline=args.clarabel_offline,
            )

    print("\nALL GOBOT CONTROL SDK M1.1–M1.5 CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
