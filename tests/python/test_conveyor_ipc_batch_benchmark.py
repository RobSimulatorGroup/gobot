from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture(scope="module")
def benchmark():
    pytest.importorskip("torch")
    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location("conveyor_ipc_batch_test", root / "benchmark/conveyor_ipc_batch.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_process_memory_matches_pid_and_normalizes_cuda_nvml_uuid(benchmark, monkeypatch):
    output = "42, 1024, GPU-abc\n99, 6000, GPU-abc\n42, 9000, GPU-other\n"
    monkeypatch.setattr(benchmark.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=output))
    sampler = benchmark.ProcessMemorySampler(42, "abc")
    sampler.sample()
    result = sampler.result()
    assert result["sampled_process_peak_bytes"] == 1024 ** 3
    assert result["other_compute_pids"] == [99]
    assert result["error"] is None


def test_unavailable_memory_is_not_reported_as_zero(benchmark, monkeypatch):
    sampler = benchmark.ProcessMemorySampler(42, "abc")
    assert sampler.result()["sampled_process_peak_bytes"] is None
    assert sampler.result()["error"]
    monkeypatch.setattr(benchmark.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout="42, N/A, GPU-abc\n"))
    sampler.sample()
    assert sampler.result()["error"]
    assert sampler.result()["sampled_process_peak_bytes"] is None


def test_memory_sampler_always_stops_when_trial_fails(benchmark, monkeypatch):
    monkeypatch.setattr(benchmark.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout="42, 2, GPU-abc\n"))
    sampler = benchmark.ProcessMemorySampler(42, "GPU-abc", interval=.001)
    with pytest.raises(RuntimeError):
        with sampler:
            raise RuntimeError("trial failed")
    assert not sampler.thread.is_alive()
    assert sampler.result()["sampled_process_peak_bytes"] == 2 * 1024 ** 2


def test_latency_summary_keeps_sample_count_and_tail(benchmark):
    result = benchmark.timing([1., 2., 3., 4., 10.])
    assert result["samples"] == 5
    assert result["median"] == 3.
    assert result["p95"] > result["median"]


def test_stage_profiles_sum_coupling_attempts_without_flattening_nested_scopes(benchmark):
    profile = {"name": "step", "duration": .01, "children": [
        {"name": "solve", "duration": .008, "children": [
            {"name": "PCG", "duration": .003}]}]}
    result = benchmark.stage_durations([profile, profile])
    assert result == {"/step": 20., "/step/solve": 16., "/step/solve/PCG": 6.}
    for profiles in ([], [{"error": "missing timer"}], [{"name": "step", "duration": float("nan")}]):
        with pytest.raises(ValueError):
            benchmark.stage_durations(profiles)


def test_cli_defaults_preserve_historical_baseline_and_forward_relaxation_and_shard_flags(benchmark, tmp_path):
    report = tmp_path / "bench.json"
    default_args = benchmark.build_parser().parse_args(["--report", str(report)])
    assert default_args.coupling_iterations == 2
    assert default_args.relaxation_mode is None
    assert default_args.relaxation_factor == 1.0
    assert default_args.environments_per_shard is None
    default_cmd = benchmark.build_worker_command(default_args, 4, tmp_path / "worker.json")
    assert "--coupling-iterations" in default_cmd and default_cmd[default_cmd.index("--coupling-iterations") + 1] == "2"
    assert "--relaxation-factor" in default_cmd and default_cmd[default_cmd.index("--relaxation-factor") + 1] == "1.0"
    assert "--relaxation-mode" not in default_cmd
    assert "--environments-per-shard" not in default_cmd

    explicit_args = benchmark.build_parser().parse_args([
        "--report", str(report),
        "--coupling-iterations", "2",
        "--relaxation-mode", "fixed",
        "--relaxation-factor", "0.5",
        "--environments-per-shard", "2",
        "--profile-stages",
    ])
    explicit_cmd = benchmark.build_worker_command(explicit_args, 4, tmp_path / "worker.json")
    assert explicit_cmd[explicit_cmd.index("--relaxation-mode") + 1] == "fixed"
    assert explicit_cmd[explicit_cmd.index("--relaxation-factor") + 1] == "0.5"
    assert explicit_cmd[explicit_cmd.index("--environments-per-shard") + 1] == "2"
    assert "--profile-stages" in explicit_cmd


def test_run_worker_rejects_non_divisible_environments_per_shard(benchmark, tmp_path):
    args = benchmark.build_parser().parse_args([
        "--num-envs", "3",
        "--environments-per-shard", "2",
        "--report", str(tmp_path / "bench.json"),
    ])
    with pytest.raises(ValueError, match="multiple of environments_per_shard"):
        benchmark.run_worker(args)


def test_summarize_convergence_window_tracks_tails_and_failures(benchmark):
    assert benchmark.summarize_convergence_window([]) == {"steps": 0}
    summary = benchmark.summarize_convergence_window([
        {
            "newton_iterations": 2,
            "pcg_iterations_total": 20,
            "pcg_iterations_max": 12,
            "line_search_iterations_total": 1,
            "line_search_iterations_max": 1,
            "minimum_step_length": 1.0,
            "linear_system_converged": True,
            "newton_converged": True,
            "max_contact_force_newtons": 5.0,
            "max_proxy_error_meters": 0.0002,
            "interface_residual": 1.0,
        },
        {
            "newton_iterations": 10,
            "pcg_iterations_total": 200,
            "pcg_iterations_max": 85,
            "line_search_iterations_total": 4,
            "line_search_iterations_max": 3,
            "minimum_step_length": 0.125,
            "linear_system_converged": False,
            "newton_converged": True,
            "max_contact_force_newtons": 19.5,
            "max_proxy_error_meters": 0.0006,
            "interface_residual": 5.5,
        },
    ])
    assert summary["steps"] == 2
    assert summary["newton_iterations"]["max"] == 10.0
    assert summary["pcg_iterations_total"]["max"] == 200.0
    assert summary["pcg_iterations_max"]["max"] == 85.0
    assert summary["line_search_iterations_total"]["max"] == 4.0
    assert summary["line_search_iterations_max"]["max"] == 3.0
    assert summary["minimum_step_length"] == pytest.approx(0.125)
    assert summary["linear_nonconverged_steps"] == 1
    assert summary["newton_nonconverged_steps"] == 0
    assert summary["maximum_contact_force_newtons"] == pytest.approx(19.5)
    assert summary["maximum_proxy_error_meters"] == pytest.approx(0.0006)
    assert summary["interface_residual"]["max"] == pytest.approx(5.5)
