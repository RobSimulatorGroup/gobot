"""Guardrail ensuring every tests/python/test_*.py and GPU gate is accounted for in CI."""

from __future__ import annotations

import os
from pathlib import Path
import re
import shlex
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
TESTS_DIR = ROOT / "tests" / "python"
CMAKE_TESTS = ROOT / "tests" / "CMakeLists.txt"
GPU_CI = ROOT / ".github" / "workflows" / "gpu-ci.yml"

# Suites intentionally excluded from regular CPU CTest / GPU CI with explicit reasons.
EXPLICIT_NON_CI_SUITES: dict[str, str] = {
    "test_conveyor_sharpa.py": "long-running (>30s) workcell IK and motion-table contract",
    "test_distributed_ppo.py": "long-running (>30s) multi-process Gloo distributed PPO test",
    "test_editor_benchmark_failure.py": "requires interactive desktop display and GPU editor renderer",
    "test_locomotion_training.py": "manual end-to-end PPO/AMP training script requiring regenerated AMP motion layout",
}

# Additional backend, benchmark, and asset-dependent suites have separate entry points.
EXPLICIT_NON_GPU_CI_GATES: dict[tuple[str, str], str] = {
    ("test_conveyor_mujoco_ipc.py", "GOBOT_RUN_CONVEYOR_IPC_GPU_TEST"): "separate opt-in libuipc integration suite in CTest",
    ("test_dual_arm_rope_twist_gpu.py", "GOBOT_RUN_LIBUIPC_BATCH_GPU_TEST"): "separate opt-in libuipc integration suite in CTest",
    ("test_dual_arm_rope_twist_soak_gpu.py", "GOBOT_RUN_DUAL_ARM_ROPE_SOAK_GPU_TEST"): "long-running soak test requiring GOB_BUILD_LIBUIPC=ON",
    ("test_editor_benchmark_failure.py", "GOBOT_RUN_RENDER_GPU_TEST"): "requires interactive desktop display",
    ("test_ipc_articulation_ab.py", "GOBOT_RUN_IPC_ARTICULATION_GPU_TEST"): "requires separately built libgobot_ipc_articulation_probe target",
    ("test_libuipc_batch_gpu.py", "GOBOT_RUN_LIBUIPC_BATCH_GPU_TEST"): "separate opt-in libuipc integration suite in CTest",
    ("test_libuipc_gpu.py", "GOBOT_RUN_LIBUIPC_GPU_TEST"): "separate opt-in libuipc integration suite in CTest",
    ("test_motion_amp.py", "GOBOT_RUN_MOTION_AMP_GPU_TEST"): "requires optional MimicKit motion project assets not checked into git",
    ("test_tactile_gelsight.py", "GOBOT_RUN_TACTILE_GPU_TEST"): "requires GOB_BUILD_LIBUIPC=ON native tactile solver",
}


def _registered_in_cmake(cmake_text: str) -> set[str]:
    registered = set(re.findall(r"test_[a-zA-Z0-9_]+\.py", cmake_text))
    for match in re.finditer(r"foreach\s*\(\s*\w+\s+([^)]+)\)", cmake_text):
        body_end = cmake_text.find("endforeach", match.end())
        body = cmake_text[match.end() : body_end]
        if "python/test_${" in body:
            for token in match.group(1).split():
                registered.add(f"test_{token}.py")
    return registered


def _registered_in_gpu_ci(gpu_ci_text: str) -> set[str]:
    return set(re.findall(r"test_[a-zA-Z0-9_]+\.py", gpu_ci_text))


def _gpu_ci_enabled_gates(gpu_ci_text: str) -> set[tuple[str, str]]:
    enabled: set[tuple[str, str]] = set()
    for step in re.split(r"\n      - name:", gpu_ci_text):
        settings, _, commands = step.partition("        run:")
        gates = set(re.findall(r'(GOBOT_RUN_\w+):\s*["\']?1["\']?\s*$', settings, re.M))
        included_filters: dict[str, set[str]] = {}
        excluded_filters: dict[str, set[str]] = {}
        for line in commands.splitlines():
            if not line.strip().startswith("uv run --no-sync python tests/python/"):
                continue
            args = shlex.split(line)[4:]
            if args[:2] == ["tests/python/run_required_pytest.py", "-q"]:
                rest = args[2:]
                if (
                    len(rest) == 3
                    and re.fullmatch(r"tests/python/test_\w+\.py", rest[0])
                    and rest[1] == "-k"
                ):
                    suite_name = Path(rest[0]).name
                    expr = rest[2].strip()
                    if expr.startswith("not ") and re.fullmatch(r"not\s+\w+", expr):
                        excluded_filters.setdefault(suite_name, set()).add(expr.split()[1])
                    elif re.fullmatch(r"\w+", expr):
                        included_filters.setdefault(suite_name, set()).add(expr)
                    continue
                suites = rest
            elif len(args) == 1 and Path(args[0]).name in {
                "test_newton_provider.py", "test_newton_g1_gpu.py", "test_render_product_cuda.py",
            }:
                suites = args
            else:
                continue
            # A partial selection cannot account for every gated case in a module.
            if suites and all(re.fullmatch(r"tests/python/test_\w+\.py", arg) for arg in suites):
                enabled.update((Path(suite).name, gate) for suite in suites for gate in gates)
        # Complementary (-k "not X" and -k X) invocations in the same step cover the whole suite.
        for suite_name, excluded in excluded_filters.items():
            if excluded & included_filters.get(suite_name, set()):
                enabled.update((suite_name, gate) for gate in gates)
    return enabled


def test_filtered_gpu_command_does_not_cover_a_whole_suite():
    workflow = GPU_CI.read_text(encoding="utf-8")
    suite = "test_simulation_runtime_torch.py"
    filtered = workflow.replace(f"-q tests/python/{suite}",
                                f"-q tests/python/{suite} -k test_torch_first_import_on_worker_cuda")
    pair = (suite, "GOBOT_RUN_WARP_IPC_GPU_TEST")
    assert pair in _gpu_ci_enabled_gates(workflow)
    assert pair not in _gpu_ci_enabled_gates(filtered)

    # Complementary split in Newton VBD covers the whole suite, but dropping one half does not.
    newton_pair = ("test_newton_vbd_provider.py", "GOBOT_RUN_NEWTON_GPU_TEST")
    assert newton_pair in _gpu_ci_enabled_gates(workflow)
    half_only = "\n".join(
        line for line in workflow.splitlines()
        if "-k test_cuda_unattended_yellow_mailer_stays_quiet_after_initial_settling" not in line
    )
    assert newton_pair not in _gpu_ci_enabled_gates(half_only)


def test_all_python_tests_are_registered_or_explicitly_classified():
    all_files = {path.name for path in TESTS_DIR.glob("test_*.py")}
    cmake_registered = _registered_in_cmake(CMAKE_TESTS.read_text(encoding="utf-8"))
    gpu_ci_registered = _registered_in_gpu_ci(GPU_CI.read_text(encoding="utf-8"))
    covered = cmake_registered | gpu_ci_registered | set(EXPLICIT_NON_CI_SUITES)

    unaccounted = sorted(all_files - covered)
    assert not unaccounted, (
        "Unregistered tests/python/test_*.py files must be wired into tests/CMakeLists.txt, "
        ".github/workflows/gpu-ci.yml, or EXPLICIT_NON_CI_SUITES: " + ", ".join(unaccounted)
    )

    stale_manifest = sorted(set(EXPLICIT_NON_CI_SUITES) - all_files)
    assert not stale_manifest, f"Stale entries in EXPLICIT_NON_CI_SUITES: {stale_manifest}"


def test_gpu_gated_suites_are_wired_with_required_execution_or_explained():
    gpu_ci_text = GPU_CI.read_text(encoding="utf-8")
    enabled_gates = _gpu_ci_enabled_gates(gpu_ci_text)

    discovered_gates: set[tuple[str, str]] = set()
    for path in sorted(TESTS_DIR.glob("test_*.py")):
        if path.name == Path(__file__).name:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for gate in sorted(set(re.findall(r"GOBOT_RUN_[A-Z0-9_]+", text))):
            discovered_gates.add((path.name, gate))

    unwired: list[tuple[str, str]] = []
    for pair in sorted(discovered_gates):
        filename, gate = pair
        if pair in enabled_gates or pair in EXPLICIT_NON_GPU_CI_GATES:
            continue
        unwired.append((filename, gate))

    assert not unwired, (
        "GPU-gated test suites must either be enabled in .github/workflows/gpu-ci.yml "
        "or explicitly explained in EXPLICIT_NON_GPU_CI_GATES: " + str(unwired)
    )

    stale_gates = sorted(set(EXPLICIT_NON_GPU_CI_GATES) - discovered_gates)
    assert not stale_gates, f"Stale entries in EXPLICIT_NON_GPU_CI_GATES: {stale_gates}"


def test_run_required_pytest_rejects_all_skipped_and_accepts_passing(tmp_path):
    runner = TESTS_DIR / "run_required_pytest.py"
    skipped_test = tmp_path / "test_only_skip.py"
    skipped_test.write_text(
        "import pytest\n\n@pytest.mark.skip(reason='simulated missing gpu')\ndef test_skip():\n    pass\n",
        encoding="utf-8",
    )
    passing_test = tmp_path / "test_only_pass.py"
    passing_test.write_text("def test_ok():\n    assert True\n", encoding="utf-8")

    env = dict(os.environ)
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    flags = ["-S"] if sys.flags.no_site else []

    skipped_proc = subprocess.run(
        [sys.executable, *flags, str(runner), "-q", str(skipped_test)],
        env=env,
        capture_output=True,
        text=True,
    )
    assert skipped_proc.returncode != 0
    assert "expected at least one passing test" in skipped_proc.stderr

    passing_proc = subprocess.run(
        [sys.executable, *flags, str(runner), "-q", str(passing_test)],
        env=env,
        capture_output=True,
        text=True,
    )
    assert passing_proc.returncode == 0, passing_proc.stdout + passing_proc.stderr

    collection_skip = tmp_path / "test_collection_skip.py"
    collection_skip.write_text("import pytest\npytest.skip('missing dependency', allow_module_level=True)\n")
    mixed = subprocess.run(
        [sys.executable, *flags, str(runner), "-q", str(collection_skip), str(passing_test)],
        env=env, capture_output=True, text=True,
    )
    assert mixed.returncode == 3
    assert "skipped=1" in mixed.stderr
