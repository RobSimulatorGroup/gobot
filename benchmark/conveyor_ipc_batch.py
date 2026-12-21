"""Isolated-process 1/2/4/8 LEAP + mailer contact-stage throughput baseline."""
from __future__ import annotations

import argparse
import csv
from collections import deque
from dataclasses import asdict
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples/conveyor_packages"))
import conveyor_mujoco_ipc as trial


def process_memory_rows(output):
    rows = []
    for row in csv.reader(io.StringIO(output)):
        if not row:
            continue
        if len(row) != 3:
            raise ValueError("unexpected nvidia-smi process memory columns")
        pid, memory = int(row[0]), int(row[1])
        if pid <= 0 or memory < 0:
            raise ValueError("invalid process memory accounting")
        rows.append((pid, memory * 1024 ** 2, row[2].strip().removeprefix("GPU-").lower()))
    return rows


class ProcessMemorySampler:
    """Sample NVML's per-process accounting through nvidia-smi, not Torch's allocator."""
    def __init__(self, pid, gpu_uuid, interval=1.):
        self.pid, self.gpu_uuid, self.interval = pid, gpu_uuid.removeprefix("GPU-").lower(), interval
        self.peak = self.samples = 0
        self.other_pids = set()
        self.error = None
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def sample(self):
        try:
            result = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory,gpu_uuid",
                                     "--format=csv,noheader,nounits"], check=True,
                                    capture_output=True, text=True, timeout=5)
            values = process_memory_rows(result.stdout)
            own = [memory for pid, memory, uuid in values if pid == self.pid and uuid == self.gpu_uuid]
            if own:
                self.samples += 1
                self.peak = max(self.peak, max(own))
            self.other_pids.update(pid for pid, _, uuid in values if pid != self.pid and uuid == self.gpu_uuid)
        except Exception as error:
            self.error = str(error)

    def _loop(self):
        while not self.stop.wait(self.interval):
            self.sample()

    def __enter__(self):
        self.sample()
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        self.sample()

    def result(self):
        return {"sampled_process_peak_bytes": self.peak if self.samples else None,
                "samples": self.samples, "interval_seconds": self.interval,
                "pid": self.pid, "gpu_uuid": self.gpu_uuid,
                "other_compute_pids": sorted(self.other_pids),
                "error": self.error or (None if self.samples else "no matching GPU process samples"),
                "scope": "NVML compute-process memory, includes Warp/IPC/Torch/context; sampled, not an exact allocation peak."}


def timing(values):
    return {"samples": len(values), "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95))}


def _distribution(values):
    return {
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "max": float(np.max(values)),
    }


def summarize_convergence_window(samples):
    if not samples:
        return {"steps": 0}
    newton = [float(row["newton_iterations"]) for row in samples]
    pcg_total = [float(row["pcg_iterations_total"]) for row in samples]
    pcg_max = [float(row["pcg_iterations_max"]) for row in samples]
    ls_total = [float(row["line_search_iterations_total"]) for row in samples]
    ls_max = [float(row["line_search_iterations_max"]) for row in samples]
    alphas = [float(row["minimum_step_length"]) for row in samples if row.get("minimum_step_length") is not None]
    residuals = [float(row["interface_residual"]) for row in samples]
    forces = [float(row["max_contact_force_newtons"]) for row in samples]
    proxy_errors = [float(row["max_proxy_error_meters"]) for row in samples]
    return {
        "steps": len(samples),
        "newton_iterations": _distribution(newton),
        "pcg_iterations_total": _distribution(pcg_total),
        "pcg_iterations_max": _distribution(pcg_max),
        "line_search_iterations_total": _distribution(ls_total),
        "line_search_iterations_max": _distribution(ls_max),
        "minimum_step_length": float(min(alphas)) if alphas else None,
        "linear_nonconverged_steps": int(sum(not row["linear_system_converged"] for row in samples)),
        "newton_nonconverged_steps": int(sum(not row["newton_converged"] for row in samples)),
        "maximum_contact_force_newtons": float(max(forces)),
        "maximum_proxy_error_meters": float(max(proxy_errors)),
        "interface_residual": _distribution(residuals),
    }


def stage_durations(profiles):
    """Inclusive SDK seconds -> per-step ms, keyed by full path.

    Sum repeated coupling calls at the same path; never add nested scopes to
    their parents. A failed/missing profile is not a zero-duration sample.
    """
    result = {}
    def visit(node, parent=""):
        if "error" in node:
            raise ValueError(f"IPC profiling failed: {node['error']}")
        path = parent + "/" + node["name"]
        duration = float(node["duration"]) * 1000.
        if not np.isfinite(duration) or duration < 0:
            raise ValueError("invalid SDK stage duration")
        result[path] = result.get(path, 0.) + duration
        for child in node.get("children", []):
            visit(child, path)
    if not profiles:
        raise ValueError("missing IPC stage profiles")
    for profile in profiles:
        # The SDK root is a structural group, not a measured timer.
        if profile.get("name") == "Gobot IPC batch step":
            if not profile.get("children"):
                raise ValueError("empty IPC stage profile")
            for child in profile["children"]:
                visit(child, "/Gobot IPC batch step")
        else:
            visit(profile)
    return result


def run_worker(args):
    if (args.num_envs < 1 or args.steps < 1 or args.warmup_steps < 0
            or not np.isfinite(args.max_wall_seconds) or args.max_wall_seconds <= 0.):
        raise ValueError("invalid batch, sample count, warmup, or wall-time limit")
    count = args.num_envs
    environments_per_shard = (
        count if args.environments_per_shard is None else args.environments_per_shard
    )
    if environments_per_shard < 1 or count % environments_per_shard != 0:
        raise ValueError(
            f"num_envs ({count}) must be a positive multiple of "
            f"environments_per_shard ({environments_per_shard})"
        )
    coupling_config = trial.MuJoCoIpcConfig(
        num_envs=count,
        environments_per_shard=environments_per_shard,
        coupling_iterations=args.coupling_iterations,
        relaxation_mode=args.relaxation_mode,
        relaxation_factor=args.relaxation_factor,
    )
    report = {"schema_version": 1, "num_envs": count,
              "environments_per_shard": environments_per_shard,
              "shard_count": count // environments_per_shard,
              "requested_coupling_config": {
                  "coupling_iterations": args.coupling_iterations,
                  "relaxation_mode": args.relaxation_mode,
                  "relaxation_factor": args.relaxation_factor,
                  "environments_per_shard": environments_per_shard,
              },
              "coupling_config": asdict(coupling_config),
              "error": None, "benchmark_completed": False,
              "measurement_mode": "synchronized_stage_profile" if args.profile_stages else "throughput",
              "versions": {name: importlib.metadata.version(name) for name in ("mujoco", "mujoco-warp", "warp-lang", "torch")},
              "workload": "two_LEAP_blue_mailer_contact_acquisition", "grasp_acceptance_passed": False,
              "warmup_steps": args.warmup_steps, "requested_sample_steps": args.steps,
              "scene_sha256": hashlib.sha256(args.scene.read_bytes()).hexdigest(),
              "fixed_dt": trial.FIXED_DT, "source_sha256": {
                  path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (
                      Path(__file__), ROOT / "examples/conveyor_packages/conveyor_pinch_controller.py",
                      ROOT / "examples/conveyor_packages/conveyor_mujoco_ipc.py")}}
    report["source_revisions"] = {}
    for name, path in (("gobot", ROOT), ("libuipc", ROOT / "3rdparty/libuipc")):
        report["source_revisions"][name] = {
            "commit": subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip(),
            "working_diff_sha256": hashlib.sha256(subprocess.check_output(
                ["git", "-C", str(path), "diff", "--binary", "HEAD"])).hexdigest()}
    report["driver"] = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True).strip()
    context = provider = sampler = None
    provider_ms, total_ms = [], []
    stage_samples = []
    warmup_stage_tail = deque(maxlen=16)
    warmup_convergence = []
    measured_convergence = []
    completed_steps = 0
    with tempfile.TemporaryDirectory(prefix="gobot-conveyor-batch-") as workspace:
        try:
            context, artifact, triangles = trial.load_trial(args.scene)
            poses, fits = trial.contact_pinch_poses(artifact, .0025)
            normals = np.asarray([fit["fingertip_normals_world"] for fit in fits[-1]])
            report["artifact_digest"] = artifact.digest
            properties = torch.cuda.get_device_properties(0)
            report["gpu"] = properties.name
            report["device_total_bytes"] = properties.total_memory
            uuid = str(properties.uuid)
            sampler = ProcessMemorySampler(os.getpid(), uuid)
            with sampler:
                build_start = time.perf_counter()
                provider = trial.MuJoCoIpcProvider(artifact, config=coupling_config,
                    libuipc_config=trial.LibuipcBatchConfig(solver=trial.LibuipcConfig(
                        fixed_time_step=trial.FIXED_DT, workspace=workspace, module_path=args.module_path,
                        contact_activation_distance=.0008, friction_coefficient=1., kinematic_strength=100.),
                        environments_per_shard=environments_per_shard, newton_max_iterations=48,
                        line_search_max_iterations=16, strict_convergence=True,
                        enable_stage_profiling=args.profile_stages),
                    mujoco_options={"nconmax": 512, "njmax": 2048, "overflow_check_interval": 1})
                provider.synchronize()
                report["build_seconds"] = time.perf_counter() - build_start
                report["coupling_config"] = asdict(provider.config)
                report["solver_config"] = asdict(provider.ipc_solver.config)
                report["capabilities"] = asdict(provider.capabilities)
                arrays = provider.arrays
                views = [provider.create_robot_view(robot_name=name, base_link=base, joint_names=joints,
                                                   link_names=trial.LEAP_CONTACT_LINK_NAMES)
                         for name, base, joints in zip(trial.LEAP_ROBOT_NAMES, trial.HAND_BASE_LINK_NAMES,
                                                       trial.HAND_JOINT_NAMES_BY_SIDE, strict=True)]
                body = next(body for body in provider.ipc_solver.deformable_bodies
                            if str(body["path"]).endswith("/" + trial.PACKAGE_NAMES[0]))
                offset, size = int(body["element_offset"]), int(body["element_count"])
                shells = arrays["ipc_positions"][:, offset:offset + size].cpu().numpy().copy()
                settings = trial.PinchControlSettings(maximum_wait_steps=1000)
                controllers = [trial.ContactPinchController(poses, shell, triangles, trial.BLUE_SEGMENTS,
                               trial.FIXED_DT, settings, fingertip_normals=normals) for shell in shells]
                hand_ids = [m.ipc_body_index for m in artifact.coupled_bodies if m.robot_name in trial.LEAP_ROBOT_NAMES]
                tip_ids = [[next(m.ipc_body_index for m in artifact.coupled_bodies
                                 if m.robot_name == name and m.link_name == tip) for tip in trial.TIP_NAMES]
                           for name in trial.LEAP_ROBOT_NAMES]
                radii_map = trial.collision_link_radii(artifact)
                radii = np.asarray([radii_map[m.ipc_path] for m in artifact.coupled_bodies
                                    if m.robot_name in trial.LEAP_ROBOT_NAMES])
                command = torch.empty((count, 2, 22), device="cuda:0", dtype=arrays["ctrl"].dtype)
                contact_steps = np.zeros(count, dtype=int)
                pinch_steps = np.zeros(count, dtype=int)
                maximum_proxy_error_per_environment = np.zeros(count, dtype=float)
                maximum_proxy_error = 0.
                started = time.perf_counter()
                for tick in range(args.warmup_steps + args.steps):
                    if time.perf_counter() - started > args.max_wall_seconds:
                        raise TimeoutError("batch wall-time limit reached")
                    start = time.perf_counter()
                    commands = np.stack([controller.command(shell) for controller, shell in zip(controllers, shells)])
                    command.copy_(torch.from_numpy(commands))
                    for side, view in enumerate(views):
                        view.set_position_targets(command[:, side])
                    solve_start = time.perf_counter()
                    provider.step()
                    provider.synchronize()
                    completed_steps += 1
                    solve_ms = 1000. * (time.perf_counter() - solve_start)
                    shells = arrays["ipc_positions"][:, offset:offset + size].cpu().numpy()
                    forces = arrays["ipc_affine_contact_wrenches"].cpu().numpy()
                    targets = arrays["ipc_affine_targets"].cpu().numpy()
                    proxies = arrays["ipc_affine_transforms"].cpu().numpy()
                    if not all(bool(torch.isfinite(arrays[key]).all()) for key in ("qpos", "qvel", "ipc_positions", "ipc_velocities")):
                        raise RuntimeError("non-finite batch state")
                    step_max_proxy_error = 0.
                    step_max_contact_force = 0.
                    for environment, controller in enumerate(controllers):
                        error = trial.proxy_surface_error(targets[environment, hand_ids],
                                                         proxies[environment, hand_ids], radii)
                        step_max_proxy_error = max(step_max_proxy_error, float(error))
                        env_max_force = float(np.linalg.norm(forces[environment, hand_ids, :3], axis=1).max())
                        step_max_contact_force = max(step_max_contact_force, env_max_force)
                        controller.observe(forces[environment, tip_ids, :3], error)
                        if controller.failure:
                            raise RuntimeError(f"environment {environment}: {controller.failure}")
                        if tick >= args.warmup_steps:
                            maximum_proxy_error = max(maximum_proxy_error, error)
                            maximum_proxy_error_per_environment[environment] = max(
                                maximum_proxy_error_per_environment[environment], float(error)
                            )
                            contact_steps[environment] += env_max_force > .01
                            pinch_steps[environment] += all(controller.last_pinches)
                    if tick >= args.warmup_steps:
                        provider_ms.append(solve_ms)
                        total_ms.append(1000. * (time.perf_counter() - start))
                    ipc_diag = provider.ipc_solver.diagnostics
                    convergence_row = {
                        "newton_iterations": int(ipc_diag["newton_iterations"]),
                        "pcg_iterations_total": int(ipc_diag["pcg_iterations_total"]),
                        "pcg_iterations_max": int(ipc_diag["pcg_iterations_max"]),
                        "line_search_iterations_total": int(ipc_diag["line_search_iterations_total"]),
                        "line_search_iterations_max": int(ipc_diag["line_search_iterations_max"]),
                        "minimum_step_length": ipc_diag.get("minimum_step_length"),
                        "linear_system_converged": bool(ipc_diag["linear_system_converged"]),
                        "newton_converged": bool(ipc_diag["newton_converged"]),
                        "max_contact_force_newtons": step_max_contact_force,
                        "max_proxy_error_meters": step_max_proxy_error,
                        "interface_residual": float(provider.coupler.last_interface_residual),
                    }
                    (measured_convergence if tick >= args.warmup_steps else warmup_convergence).append(convergence_row)
                    if args.profile_stages:
                        profiles = provider.diagnostics["ipc_stage_profiles"]
                        sample = {"tick": tick + 1, "profiles": profiles,
                                  "inclusive_ms": stage_durations(profiles)}
                        (stage_samples if tick >= args.warmup_steps else warmup_stage_tail).append(sample)
                    if (tick + 1) % 100 == 0:
                        print(json.dumps({"num_envs": count, "step": tick + 1, "sample_steps": len(total_ms)}), flush=True)
                report.update(benchmark_completed=True, provider_step_ms=timing(provider_ms),
                              end_to_end_step_ms=timing(total_ms),
                              environment_steps_per_second=None if args.profile_stages else count * len(total_ms) * 1000. / sum(total_ms),
                              provider_environment_steps_per_second=None if args.profile_stages else count * len(provider_ms) * 1000. / sum(provider_ms),
                              contact_step_fraction_per_environment=(contact_steps / args.steps).tolist(),
                              bilateral_pinch_fraction_per_environment=(pinch_steps / args.steps).tolist(),
                              maximum_proxy_error_meters=maximum_proxy_error,
                              maximum_proxy_error_meters_per_environment=maximum_proxy_error_per_environment.tolist(),
                              all_environments_have_contact=bool(np.all(contact_steps > 0)),
                              controllers=[controller.diagnostics() for controller in controllers],
                              final_diagnostics=trial._jsonable(provider.diagnostics))
                report["benchmark_valid"] = bool(np.all(contact_steps == args.steps) and maximum_proxy_error <= .001)
        except Exception as error:
            report["error"] = str(error)
            report["benchmark_valid"] = False
            if provider_ms:
                report["partial_provider_step_ms"] = timing(provider_ms)
                report["partial_end_to_end_step_ms"] = timing(total_ms)
        finally:
            report["completed_physical_steps"] = completed_steps
            report["completed_sample_steps"] = len(provider_ms)
            report["convergence_summary"] = {
                "warmup": summarize_convergence_window(warmup_convergence),
                "measured": summarize_convergence_window(measured_convergence),
            }
            if args.profile_stages:
                report["stage_samples"] = stage_samples
                report["warmup_tail_stage_samples"] = list(warmup_stage_tail)
                paths = sorted({path for row in stage_samples for path in row["inclusive_ms"]})
                report["stage_inclusive_ms"] = {
                    path: timing([row["inclusive_ms"][path] for row in stage_samples if path in row["inclusive_ms"]])
                    for path in paths}
                report["profiling_note"] = "Scopes synchronize CUDA; nested inclusive durations overlap. Not a throughput baseline."
            if provider is not None:
                try:
                    report["final_diagnostics"] = trial._jsonable(provider.diagnostics)
                except Exception as error:
                    report["diagnostics_error"] = str(error)
            if sampler is not None:
                report["gpu_memory"] = sampler.result()
                report["memory_measurement_valid"] = bool(sampler.samples and sampler.peak and sampler.error is None)
                report["benchmark_valid"] = report.get("benchmark_valid", False) and report["memory_measurement_valid"]
            if provider is not None:
                provider.close()
            if context is not None:
                context.clear_scene()
    return trial._jsonable(report)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--counts", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--repeats", type=int, default=1, help="Fresh processes per environment count")
    parser.add_argument("--environments-per-shard", type=int, default=None,
                        help="Environments per libuipc shard (defaults to num_envs)")
    parser.add_argument("--coupling-iterations", type=int, default=2,
                        help="Coupling iterations per physics step")
    parser.add_argument("--relaxation-mode", choices=("fixed", "aitken"), default=None,
                        help="Coupling wrench relaxation mode (defaults to MuJoCoIpcConfig default)")
    parser.add_argument("--relaxation-factor", type=float, default=1.0,
                        help="Coupling wrench relaxation factor")
    parser.add_argument("--scene", type=Path, default=trial.HERE / trial.SCENE_NAME)
    parser.add_argument("--warmup-steps", type=int, default=800)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--max-wall-seconds", type=float, default=1200.)
    parser.add_argument("--module-path", default="")
    parser.add_argument("--profile-stages", action="store_true", help="Synchronized SDK stages; separate from throughput")
    parser.add_argument("--report", type=Path, required=True)
    return parser


def build_worker_command(args, count, report_path):
    command = [
        sys.executable, str(Path(__file__)),
        "--num-envs", str(count),
        "--coupling-iterations", str(args.coupling_iterations),
        "--relaxation-factor", str(args.relaxation_factor),
        "--warmup-steps", str(args.warmup_steps),
        "--steps", str(args.steps),
        "--max-wall-seconds", str(args.max_wall_seconds),
        "--scene", str(args.scene),
        "--report", str(report_path),
        "--module-path", args.module_path,
    ]
    if args.environments_per_shard is not None:
        command.extend(["--environments-per-shard", str(args.environments_per_shard)])
    if args.relaxation_mode is not None:
        command.extend(["--relaxation-mode", args.relaxation_mode])
    if args.profile_stages:
        command.append("--profile-stages")
    return command


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.environments_per_shard is not None and args.environments_per_shard < 1:
        parser.error("--environments-per-shard must be positive")
    if args.coupling_iterations < 1:
        parser.error("--coupling-iterations must be positive")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    if args.num_envs is not None:
        report = run_worker(args)
        okay = report.get("benchmark_valid", False)
    else:
        report = {
            "schema_version": 1,
            "benchmark_config": {
                "counts": list(args.counts),
                "repeats": args.repeats,
                "environments_per_shard": args.environments_per_shard,
                "coupling_iterations": args.coupling_iterations,
                "relaxation_mode": args.relaxation_mode,
                "relaxation_factor": args.relaxation_factor,
                "warmup_steps": args.warmup_steps,
                "steps": args.steps,
                "profile_stages": args.profile_stages,
                "scene": str(args.scene),
            },
            "runs": [],
            "scope": "Contact-stage scaling, not completed grasp throughput.",
        }
        for repetition, count in ((repeat, count) for repeat in range(1, args.repeats + 1) for count in args.counts):
            suffix = f"-{count}" + (f"-r{repetition}" if args.repeats > 1 else "")
            path = args.report.with_name(args.report.stem + suffix + ".json")
            command = build_worker_command(args, count, path)
            with path.with_suffix(".log").open("w") as log:
                result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
            row = json.loads(path.read_text()) if path.exists() else {"num_envs": count, "error": "worker produced no report"}
            row["returncode"] = result.returncode
            row["repetition"] = repetition
            report["runs"].append(row)
            args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            print(json.dumps({"num_envs": count, "returncode": result.returncode,
                              "error": row.get("error"), "report": str(path)}), flush=True)
        okay = all(row.get("benchmark_valid", False) and row["returncode"] == 0 for row in report["runs"])
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return 0 if okay else 1


if __name__ == "__main__":
    raise SystemExit(main())
