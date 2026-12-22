# Physics runtime follow-up

This iteration implements benchmark failure reporting, opt-in IPC stage
profiling, and asynchronous dual-FR3 rope Play. It does not admit a successful
bag/carton flip, independent composite reset, or production joint-space coupling.

## Editor benchmark correctness

The native executable and Python-launched editor now return exit code 2 when a
capture fails. JSON retains `status`, `failure_stage`, `error`, `exit_code`
and completed physics ticks in the measurement window. Starting Play can fail
before a physics world exists; this is distinct from `SimulationServer.faulted`.
Play script errors after startup, physics faults, incomplete frame windows,
missing worlds, and zero completed physics ticks cannot produce successful
captures. The report summarizer also rejects a stationary simulation clock.

`--benchmark-timeout SECONDS` defaults to 600 seconds. The deadline is checked
at editor iteration boundaries; it is not a preemptive cancellation mechanism
for a blocked synchronous SDK call or process shutdown. External capture
supervision should retain its process timeout.

## IPC stage profiling

`LibuipcBatchConfig(enable_stage_profiling=True)` enables synchronized SDK
timers only around native batch steps. Default execution leaves profiling off.
The SDK timer stack, enable state and synchronization callback are thread-local,
so one worker's diagnostics cannot consume another worker's scopes.
Batch module ABI is now 7; rebuild the native solver and Python extension
together. Old modules fail the version check.

Native diagnostics expose `last_stage_profile_json`. The composite provider
retains each coupling attempt under `ipc_stage_profiles`, including failed
attempts before rollback. Timings are hierarchical and inclusive, in seconds.
The root is an untimed grouping node. Named scopes cover contact candidate
search/filtering, system assembly, preconditioner assembly, PCG, and line search.
Do not sum children and parents. CUDA graph regions may appear as aggregate
scopes rather than per-kernel detail.

The contact benchmark converts timed scopes to milliseconds, sums repeated
coupling attempts at the same path, retains raw profiles and labels the run
`synchronized_stage_profile`. Such runs intentionally omit throughput rates:
the instrumentation synchronizes CUDA and changes execution overhead.
Missing/invalid profiling records fail the diagnostic capture.

Run normal latency/VRAM measurement first, in fresh sequential processes:

```bash
uv run --no-sync python benchmark/conveyor_ipc_batch.py \
  --counts 1 --repeats 3 --warmup-steps 800 --steps 100 \
  --report build/benchmarks/ipc-followup/throughput.json
uv run --no-sync python benchmark/conveyor_ipc_batch.py \
  --counts 1 --profile-stages --warmup-steps 800 --steps 100 \
  --report build/benchmarks/ipc-followup/stages.json
```

The same CLI supports `--counts 1 2 4 8`. Reports record dependency versions,
driver, scene/artifact identity, source revisions/diff hashes, synchronized
step latency, contact coverage and sampled per-process GPU memory. Physical
parameters, convergence limits, trajectory and asset geometry remain unchanged.
These windows measure contact acquisition, not successful flips.

## Rope worker ownership

`rope_twist_play.py` owns scene bindings, input and debug display.
`rope_twist_config.py` holds immutable configuration and sensor specifications.
`rope_twist_runtime.py` creates the SDK provider, controller and output exporter
on the physics worker. Only compiled data and settings cross the factory boundary.

The existing controller, gravity compensation, torque limits, timestep and
quality-specific solver settings are retained. Display snapshots are limited
to 60 Hz and environment 0. Robot poses and authored-local soft vertices use
the common scene snapshot service. Winding/slip/reaction metrics are compact
numeric fields. Contact output is subscribed only while contact arrows are
enabled; disabling it clears contact arrows immediately. The owner thread
never synchronizes CUDA or reads a provider tensor.

Reset restores the provider and controller on the worker. Automatic cycle
reset uses the controller's completed flag, including early stall completion.
Stop retires the worker without waiting for a solve on the UI thread.
The default installed native solver is used unless explicitly overridden by
`GOBOT_LIBUIPC_SOLVER_MODULE`; unrelated build directories are not searched.

## Validation

- Rebuilt the Release editor, Python extension, libuipc SDK and solver module;
  installed the Python component into the active editable environment.
- 68 Python tests passed across rope assets/control, coupling, snapshot/runtime
  contracts and benchmark reporting. The legacy scene fixture comparison now
  recognizes omitted volumetric defaults and float32 transform decomposition
  roundoff; geometry and materials remain exact and the authored scene is unchanged.
- 14 C++ IPC/session/worker contract tests passed.
- `gobot_ipc_timer_test` passed overlapping worker timer scopes, disabled
  instrumentation and exception cleanup without a CUDA device.
- Three real editor tests passed startup failure, runtime script failure and
  timeout, each with exit code 2 and the expected structured error.
- The real rope GPU worker test passed stepping, reset-to-initial-state,
  finite selected snapshots, contact subscription changes and shutdown.
- RTX 4070 editor smoke: 90 measured frames after 10 warmup frames, 63 physical
  ticks in the measurement window, `scheduling=worker`, ready and no error.
  Play returned in 419 ms; initial worker readiness took 124.5 s on that run.
  This is a startup/short-run check, not a full rope-twist physical acceptance.

Reproduce the optional GPU and editor checks:

```bash
GOBOT_RUN_WARP_IPC_GPU_TEST=1 uv run --no-sync --with pytest python -m pytest tests/python/test_rope_async_runtime.py -q
GOBOT_RUN_RENDER_GPU_TEST=1 uv run --no-sync --with pytest python -m pytest tests/python/test_editor_benchmark_failure.py -q
cmake --build build/cp313-cp313-linux_x86_64 --target gobot_ipc_timer_test
build/cp313-cp313-linux_x86_64/modules/libuipc_solver/gobot_ipc_timer_test
```

## Remaining architecture work

Independent composite environment reset/fault isolation, common compilation
snapshots, expanded revolute-joint coupling, geometric hand/bag intersection
checks and full task-success throughput remain separate subsequent work.
The composite provider still advertises full-batch reset and no persistent
user checkpoint or full-step CUDA Graph.

## RTX 4070 contact capture, 2026-09-22

Artifacts: `build/benchmarks/physics-refactor-20260922/contact-throughput.json`
and `contact-stages.json`, with individual process logs and JSON beside them.
Driver 580.178.04, MuJoCo/Warp 3.12.0, Warp 1.17.0, Torch 2.11.0+cu128.
No other compute processes were observed by the memory sampler.

All three uninstrumented one-environment trials failed strict Newton convergence
before completing the 800-step warmup:

| Trial | Completed steps | Failed step | Newton limit | Sampled process peak |
| --- | ---: | ---: | ---: | ---: |
| 1 | 731 | 732 | 48 | 1.234 GiB |
| 2 | 742 | 743 | 48 | 1.236 GiB |
| 3 | 737 | 738 | 48 | 1.236 GiB |

There are zero measured contact-window samples and therefore no accepted
median/p95 throughput baseline. The failures are not out-of-memory errors.
The scene hash and numerical solver configuration match the older benchmark
(excluding temporary workspace paths and the new disabled profiling flag),
but the compiled artifact digest differs. No speedup/regression ratio against
the historical 3.10 measurements is justified by these incomplete runs.

The separate synchronized profile completed 734 steps and failed at step 735.
Its last 16 successful warmup profiles (ticks 719–734) and the failed coupling
attempt are retained. The failed attempt had 48 Newton iterations and 5,170
PCG iterations; the last relative linear residual was 0.000993, with linear
convergence reported true and nonlinear convergence false.

| Failed-attempt scope | Inclusive time |
| --- | ---: |
| SDK pipeline | 1,101.59 ms |
| DCD candidate search, initial plus Newton iterations | 270.19 ms |
| Line search | 286.89 ms |
| Dynamic contact effect calculation | 180.55 ms |
| Linear system assembly | 136.15 ms |
| Linear solve | 225.04 ms |

Trajectory candidate search (228.50 ms) is already inside line search.
Preconditioner assembly (12.51 ms) is already inside linear system assembly.
These are one failed, instrumented attempt, not phase-average performance
claims. They prioritize nonlinear/contact convergence and repeated contact
work; linear acceleration alone would leave most of this attempt's cost.
Do not increase iteration limits or relax strict convergence solely to convert
this capture into a passing benchmark. Next investigate contact transitions,
nonlinear residuals/step lengths and repeated collision/assembly work under
the same authored scene before scaling environment count.

## Phase C: Contact stiffness contract, cross-shard rollback, and multi-env verification (2026-12-21)

Phase C resolves the strict Newton convergence failure above without modifying
authored scene assets, solver tolerances, `newton_max_iterations=48`,
`line_search_max_iterations=16`, `strict_convergence=True`, or Batch Module ABI
v7.

### Root-cause changes

1. **Cross-shard transactional rollback and fault latching** (`IpcBatchShardCoordinator`,
   `SimEngine::do_apply_recover`, `MuJoCoIpcProvider`):
   - `BatchSession` maintains a private transaction state across shards so
     partial `Capture`, `Step`, `Commit`, `Rewind`, `SetRuntimeOptions`, or
     `SetOutputFlags` failures latch the session (`Faulted`, `state_valid=False`)
     and reject further stepping until an explicit `Reset` (or valid `Rewind`
     when a complete cross-shard checkpoint exists), even if individual shards
     still report `IsValid()`.
   - `SimEngine::do_apply_recover()` clears stale solver failure state upon
     successful recovery.
   - `MuJoCoIpcProvider` preserves primary solver exceptions when rollback,
     checkpoint teardown, or retry-setup fails (recording secondary failures in
     `last_rollback_error`) and splits live `libuipc` diagnostics from
     pre-rollback `last_failure_libuipc`.
   - No implicit checkpoints are added to the checkpoint-free fast path
     (`coupling_iterations=1`, `convergence_policy.enabled=False`).
2. **Explicit contact stiffness contract** (`contact/adaptive/clamp_explicit_kappa`):
   - `3rdparty/libuipc` adds `contact/adaptive/clamp_explicit_kappa` (default `1`
     preserving upstream corridor clamping). Gobot's `Session` explicitly sets
     `0` so authored non-negative `contact_resistance` and disabled contact pairs
     are honored verbatim instead of being clamped upward by scene-wide static
     fixture masses (which previously inflated `1e9 Pa` to `~1.05e12 Pa` on the
     LEAP scene). Unset `default_model` fallback and negative adaptive `kappa < 0`
     paths remain intact.
3. **Post-step rigid kinematics refresh** (`SolverCoupledProxy`):
   - `SolverCoupledProxy._run_coupling_attempt()` invokes
     `rigid_solver.refresh_kinematics()` immediately after `rigid_solver.step()`
     so subsequent coupling iterations observe updated rigid transforms and
     velocities rather than pre-step state.
4. **Benchmark CLI and regression fixes**:
   - `benchmark/conveyor_ipc_batch.py` keeps its original defaults
     (`coupling_iterations=2`, `relaxation_mode=None -> aitken`,
     `relaxation_factor=1.0`, single shard) as the historical baseline and adds
     `--coupling-iterations`, `--relaxation-mode`, `--relaxation-factor`, and
     `--environments-per-shard`, recording active `coupling_config`, per-env
     proxy error, and separate warmup/measured convergence summaries.
   - `tests/python/test_conveyor_mujoco_ipc.py` builds a fresh LEAP scene into
     `tmp_path` for its real GPU smoke test (matching its CPU compilation test),
     and `examples/dual_arm_rope_twist/rope_twist_batch.py` restores the `"dist"`
     grip contact sensor field required by `rope_twist_metrics.py`.

### RTX 4070 unmodified LEAP contact-stage matrix (2026-12-21)

Fresh authored LEAP scene (`examples/conveyor_packages/build_scene.py --hand-model leap`,
SHA-256 `b66bbdc1b1caaa6f1f3f6c4c1bbf7790d94b13601e2bc10e94461743eeee0b1e`),
exact `contact_resistance = 1e9 Pa`, `newton_max_iterations = 48`,
`line_search_max_iterations = 16`, `strict_convergence = True`, `800` warmup +
`200` measured steps in isolated sequential processes.

Every configuration below completed all `1,000` steps with **0 solver failures,
0 retries, 0 linear/Newton non-converged steps, 0 non-finite states, and 100%
measured contact coverage**.

| Config | Envs (Shards × EPS) | Valid (`≤1.0 mm`) | Warmup Nt/PCG max | Measured Nt med/max | Measured PCG med/max | Max force (N) | Max res (N) | Max proxy (mm) | Pinch frac (per env) | E2E env-steps/s | Peak VRAM (MB) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| `x2 Aitken 1.0` (baseline) | 1 (1×1) | `false` | 16 / 5,140 | 13 / 31 | 1,243 / 3,520 | 42.65 | 64.89 | 2.248 | `0.00` | 13.09 | 544 |
| `x2 Fixed 0.5` | 1 (1×1) | `true` | 14 / 5,555 | 1 / 15 | 5 / 5,990 | 20.36 | 6.92 | 0.643 | `0.47` | 42.03 | 544 |
| `x2 Fixed 0.5` | 2 (1×2) | `true` | 13 / 5,010 | 1 / 8 | 5 / 2,065 | 20.23 | 6.11 | 0.697 | `0.59, 0.58` | 83.31 | 626 |
| `x2 Fixed 0.5` | 2 (2×1) | `true` | 15 / 4,770 | 2 / 10 | 123 / 4,210 | 20.21 | 8.87 | 0.916 | `0.50, 0.52` | 54.14 | 636 |
| `x2 Fixed 0.5` | 4 (1×4) | `true` | 19 / 9,080 | 1 / 17 | 5 / 6,885 | 18.52 | 5.49 | 0.672 | `0.60, 0.55, 0.59, 0.60` | 99.06 | 786 |
| `x2 Fixed 0.5` | 4 (2×2) | `false` | 15 / 5,820 | 3 / 12 | 705 / 3,800 | 27.81 | 10.04 | 1.276 | `0.00, 0.00, 0.63, 0.67` | 59.84 | 798 |
| `x2 Fixed 0.5` | 8 (1×8) | `false` | 16 / 5,200 | 3 / 14 | 563 / 8,540 | 20.60 | 10.64 | 1.063 | `0.53–0.62` (all 8) | 65.62 | 1,104 |
| `x2 Fixed 0.5` | 8 (2×4) | `true` | 15 / 4,720 | 3 / 16 | 923 / 6,885 | 20.75 | 6.75 | 0.777 | `0.55–0.63` (s0), `0.26–0.34` (s1) | 67.67 | 1,114 |

C-3b bounded `x2 Fixed 0.35` verification matrix (same unmodified LEAP scene
`b66bbdc1...`, identical solver artifact `sha256:2f960837...` and script hashes,
exact `1e9 Pa`, `48/16`, `strict_convergence = True`, `800 + 200` steps; `15`
isolated processes across all `7` topologies, `r1*` from C-3 diagnostic batch;
**0 solver failures, 0 retries, 0 linear/Newton non-converged steps, 0
non-finite states, and 100% measured contact coverage across all 15 runs / 77
environment instances**):

| Config | Envs (Shards × EPS) | Run | Valid (`≤1.0 mm`) | Warmup Nt/PCG max | Measured Nt med/max | Measured PCG med/max | Max force (N) | Max res (N) | Max proxy (mm) | Pinch frac (min–max) | E2E env-steps/s | Peak VRAM (MB) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| `x2 Fixed 0.35` | 1 (1×1) | r1 | `true` | 13 / 3,680 | 1 / 9 | 5 / 3,775 | 18.79 | 5.11 | 0.870 | `0.545` | 41.01 | 544 |
| `x2 Fixed 0.35` | 2 (1×2) | r1 | `true` | 16 / 5,290 | 1 / 5 | 5 / 2,180 | 18.98 | 3.20 | 0.705 | `0.675–0.690` | 100.75 | 628 |
| `x2 Fixed 0.35` | 2 (2×1) | r1 | `true` | 16 / 3,600 | 1 / 9 | 12 / 4,000 | 18.54 | 5.00 | 0.713 | `0.625–0.710` | 48.41 | 636 |
| `x2 Fixed 0.35` | 4 (1×4) | r1 | `true` | 16 / 6,860 | 1 / 14 | 5 / 7,155 | 18.59 | 2.94 | 0.692 | `0.505–0.555` | 66.53 | 774 |
| `x2 Fixed 0.35` | 4 (1×4) | r2 | `true` | 16 / 6,315 | 1 / 17 | 5 / 7,755 | 19.75 | 5.76 | 0.653 | `0.615–0.665` | 84.99 | 784 |
| `x2 Fixed 0.35` | 4 (1×4) | r3 | `true` | 14 / 4,595 | 1 / 12 | 5 / 5,825 | 18.53 | 3.60 | 0.676 | `0.530–0.555` | 74.74 | 786 |
| `x2 Fixed 0.35` | 4 (2×2) | r1* | `true` | 17 / 5,595 | 1 / 16 | 5 / 6,285 | 21.52 | 4.31 | 0.659 | `0.425–0.585` | 73.10 | 798 |
| `x2 Fixed 0.35` | 4 (2×2) | r2 | `true` | 16 / 6,295 | 2 / 15 | 162 / 5,355 | 20.08 | 5.18 | 0.723 | `0.555–0.670` | 76.11 | 798 |
| `x2 Fixed 0.35` | 4 (2×2) | r3 | `true` | 15 / 5,010 | 3 / 15 | 665 / 5,990 | 20.33 | 6.39 | 0.686 | `0.565–0.635` | 68.28 | 796 |
| `x2 Fixed 0.35` | 8 (1×8) | r1* | `true` | 18 / 5,260 | 1 / 17 | 5 / 4,810 | 19.34 | 3.96 | 0.625 | `0.705–0.715` | 106.10 | 1,082 |
| `x2 Fixed 0.35` | 8 (1×8) | r2 | `false` | 19 / 5,820 | 4 / 16 | 1,248 / 9,595 | 28.55 | 4.83 | 1.020 | `0.000–0.670` | 52.06 | 1,078 |
| `x2 Fixed 0.35` | 8 (1×8) | r3 | `true` | 19 / 6,305 | 1 / 11 | 5 / 3,645 | 18.91 | 9.16 | 0.689 | `0.650–0.660` | 107.17 | 1,082 |
| `x2 Fixed 0.35` | 8 (2×4) | r1* | `true` | 19 / 5,230 | 3 / 16 | 785 / 6,635 | 20.49 | 7.05 | 0.754 | `0.500–0.615` | 77.26 | 1,110 |
| `x2 Fixed 0.35` | 8 (2×4) | r2 | `true` | 18 / 6,250 | 1 / 15 | 10 / 7,340 | 20.95 | 5.76 | 0.864 | `0.440–0.565` | 82.63 | 1,110 |
| `x2 Fixed 0.35` | 8 (2×4) | r3 | `true` | 16 / 5,850 | 1 / 12 | 10 / 5,350 | 19.33 | 6.73 | 0.727 | `0.555–0.670` | 101.81 | 1,120 |

Observations and scope boundaries:

- **Numerical convergence vs. contact-tracking tail**: Strict Newton convergence
  is restored across all tested `1/2/4/8`-env single-shard and dual-shard
  topologies at exact `1e9 Pa` (`0` solver failures, `0` retries, `0`
  linear/Newton non-converged steps, `0` non-finite states, `100%` measured
  contact coverage across every run). Under `x2 Aitken 1.0`, the benchmark fails
  the `1.0 mm` proxy-error gate (`2.248 mm`, `0%` bilateral pinch). Under
  `x2 Fixed 0.5`, 5 of 7 topologies pass (`0.643–0.916 mm`), while run-to-run
  variance produces `>1.0 mm` tails in multi-env runs (`2×2` shard 0 reached
  `1.276 mm` with `0%` pinch; `1×8` env 2 reached `1.063 mm` with `55%` pinch;
  an earlier `1×4` run also reached `1.152 mm` while `2×2` passed at
  `0.819 mm`). Under the C-3b `x2 Fixed 0.35` repeat matrix, **14 of 15 runs**
  (**76 of 77 environment instances**) passed at `0.602–0.870 mm` (`1×1`, `1×2`,
  `2×1`, `1×4` 3/3, `2×2` 3/3, `2×4` 3/3, `1×8` 2/3, up to `107.17` E2E /
  `110.89` provider env-steps/s). The single exceedance occurred in `1×8 r2` on
  `env[5]` alone (`1.020 mm`, `+0.020 mm` above the `1.000 mm` gate), while its
  7 siblings in the same shard stayed at `0.635–0.670 mm` with `56.5–67.0%`
  bilateral pinch; `env[5]` diverged into deeper finger closure
  (`[0.580, 0.471]` vs `[0.240–0.274, 0.332–0.366]`), lower measured grasp
  centers (`z = 0.625 / 0.620 m` vs `0.634–0.635 / 0.632 m`), `0%` bilateral
  pinch, and a run-wide peak contact force of `28.55 N` (vs `18.5–21.5 N` in
  all 14 passing runs), with `interface_residual.max = 4.83 N` and full strict
  convergence (`Nt max = 16`, `LS max = 5`, `alpha_min = 0.03125`).
  Relaxation policy clearly governs coupling stability (note that the relaxed
  wrench guess also persists across steps via `_iteration_guess`), while the
  exact mechanism behind rare single-environment run-to-run divergence (which
  may involve parallel floating-point reduction order, deformable contact
  bifurcation, and controller/coupling feedback interaction) is not claimed as
  proven.
- **Frozen defaults and C-4 boundary**: Generic `MuJoCoIpcConfig`, benchmark,
  and example defaults remain frozen (`x2 Fixed 0.35` is documented as the
  candidate recommendation, and parameter sweeping was stopped upon observing
  the `1×8 r2` `1.020 mm` tail pending closeout-boundary review).
  `MuJoCoIpcProvider` continues to advertise `reset_scope = "full_batch_only"`.
  Independent per-`env_ids` composite partial reset / fault isolation
  (**Phase C-4**) and full-task bag-flip acceptance remain separate future work.

### Phase C regression validation

- C++ native: `test_ipc_solver` (10/10), `gobot_ipc_contact_stiffness_test`
  (explicit stiffness, upstream clamping, unset default, per-pair override,
  disabled/zero-kappa, and mixed adaptive contracts), `gobot_ipc_timer_test`.
- Python CPU & guards: `test_mujoco_ipc_provider.py` (32/32 + standalone
  `main()`), `test_conveyor_ipc_batch_benchmark.py` (8/8),
  `test_libuipc_async_play.py` (4/4), `test_dual_arm_rope_twist_example.py`
  (15/15), `test_python_test_registry.py` (2/2),
  `tests/architecture/test_dependency_boundaries.py`.
- Real CUDA GPU (RTX 4070): `test_libuipc_batch_gpu.py` (16/16),
  `test_libuipc_gpu.py` (3/3), `test_dual_arm_rope_twist_gpu.py` (2/2),
  `test_rope_async_runtime.py` (1/1), `test_conveyor_mujoco_ipc.py` (47/47,
  including repaired real GPU LEAP smoke).

## Phase C-4: Independent shard-level composite reset, fault isolation, and controller transactions (2026-12-22)

Phase C-4 enables independent shard-level reset and fault isolation across
`LibuipcBatchSolver`, `SolverCoupledProxy`, `MuJoCoIpcProvider`,
`SimulationSession`, and `AsyncSimulationSession` without modifying
`3rdparty/libuipc` (`ef0d4358`) or changing frozen defaults, assets, or physical
acceptance thresholds:

- **Native ABI v8 & per-shard coordinator (C-4a)**:
  - Upgraded the private batch module ABI from v7 to **v8** (rejecting older
    modules) with `reset_shards()`, indexed `shard_diagnostics()` / bulk
    `all_shard_diagnostics()`, `IpcBatchFailureScope` (`None` / `ShardLocal` /
    `BatchGlobal`), and per-shard `outputs_exported` tracking. Healthy `Step()`
    performs **0 per-shard diagnostic FFI calls**.
  - Conservative fault classification: only proven single-`World` solver or
    recovery failures with clean `cudaDeviceSynchronize()` / `cudaGetLastError()`
    and readable non-global diagnostics remain `ShardLocal`; CUDA/sync/export,
    unclassified/already-consumed-CUDA, `catch (...)`, silent `!IsValid()`, and
    unreadable-diagnostic errors unconditionally escalate to `BatchGlobal`
    (`NeedsReset` across all shards).
  - Native checkpoint capture preserves both `deformable_contact_forces` and
    `affine_contact_wrenches` (via RAII `DeviceDoubleBuffer` + frame metadata)
    so `RewindCheckpoint()` restores non-zero contact reactions bitwise (`0.0`
    max error) and subsequent lazy `refresh_deformable_contact_forces()` (even
    after `commit_checkpoint()` + `reset_shards()`) does not overwrite restored
    reactions with zeros until the next `StepDevice()` / `ResetDevice()`.
- **Composite reset, S1–S5 fault matrix, pre-flight validation & controller
  transactions (C-4b)**:
  - Three-tier `capabilities.reset_scope`: `masked` (`eps == 1`,
    `masked_reset=True`), `shard_aligned` (`eps > 1 && shard_count > 1`,
    `masked_reset=False`), and `full_batch_only` (`shard_count == 1`).
    Sub-shard masks inside `eps > 1` remain an explicit non-goal and are
    rejected pre-flight with zero side effects (`NotImplementedError` containing
    `"within a shard"`).
  - Added `SimulationExecutor::ValidateReset()` and `FaultedEnvironments()` to
    C++ `SimulationSession` and both sync/async Python bindings so pre-flight
    rejections never dirty clocks or `faulted`, while execution-phase reset
    failures (S5) synchronize all latched/escalated environments across Provider
    and Session. `SimulationSession` also tracks authoritative per-environment
    `state_valid` (`IsEnvironmentStateValid()`), and `SimulationDataRuntime`
    enforces one unified snapshot & contact publication gate across `Install`,
    `Step`, `Reset`, and `Subscribe`: subscribed environments with
    `state_valid == false` (S2/S3/S4/S5) block buffer/contact capture and report
    `snapshot_skipped = true` + `presentation_error`, subsets of proven-valid
    healthy or reset environments remain subscribable, and S1 rolled-back
    environments (`state_valid == true, requires_reset == true`) remain readable
    until reset or invalidated by S5.
  - Added in-place masked coupler operations (`sync_rigid_pose`,
    `release_wrenches`, `recover_envs`, `finalize_healthy_envs_after_ipc_failure`)
    and preallocated checkpoint restoration of public `ipc_affine_targets`,
    `ipc_affine_target_twists`, and coupler iteration caches, keeping tensor
    `data_ptr()` and CUDA Graph storage signatures invariant.
  - Implemented S1 (checkpointed `ShardLocal` isolation), S2 (checkpoint-free x1
    healthy-shard feedback commit), S3 (unisolable / `BatchGlobal` / unreadable
    diagnostics escalation — never masking primary solver exceptions and always
    closing active checkpoints), S4 (non-`StepIpc` escalation), and S5 (mid-reset
    execution failure latching `prev_faulted_shards | selected_shards`).
  - Enforced the stateful controller transaction contract in
    `_ProviderExecutor.advance()` (shared by sync `SimulationSession` and async
    `AsyncSimulationSession`): S1 isolation requires either `controller is None`,
    `controller.stateless is True`, or a successful `capture_checkpoint()` /
    `rewind_checkpoint()` pair; otherwise S1 conservatively escalates to a
    full-batch fault.
- **Unselected-environment continuity & `MuJoCoWarpProvider.reset(mask)` audit
  (C-4c, RTX 4070)**:
  - Inspected `mujoco_warp._src.forward` and probed both active rigid contacts
    (`nefc = [8, 8]`) and `examples/mujoco_libuipc/soft_press_batch.jscn`
    (`nq=1, nv=1, nu=1`, ~450 N two-way contact, `x1` & `x2`, MuJoCo + Coupler
    CUDA Graphs captured, repeated partial resets of env 1 at ticks 85 and 95).
  - Confirmed `mjw.forward()` does **not** write `qacc_warmstart` (only
    `mjw.step()` writes it). Immediately after `session.reset([1])` and after
    +20 subsequent steps vs an uninterrupted reference session, unselected env 0
    remains **bitwise identical (`0.0` diff)** in `qpos`, `qvel`, `ctrl`, `time`,
    `xfrc_applied`, `qacc_warmstart`, `ipc_affine_targets`, and
    `ipc_affine_target_twists` (with float64 `ipc_positions <= 9.3e-16` and
    `ipc_affine_contact_wrenches <= 1.1e-11` from CUDA reduction ULP), while
    both MuJoCo and Coupler CUDA Graphs remain captured without recapture.
  - Transparency note: because `MuJoCoWarpProvider.reset(mask)` invokes
    full-batch `mjw.forward()`, derived post-reset diagnostic arrays (`qacc`,
    `actuator_force`, `qfrc_actuator`) on unselected environments are refreshed
    to their current `(qpos, qvel, ctrl, xfrc_applied)` state without altering
    `qacc_warmstart` or multi-step trajectory evolution.
- **RTX 4070 measured performance & VRAM stability (`4×1`, `eps=1`)**:

| Workload (`4×1`, RTX 4070) | Healthy Step Median (p95) | 1/4 Partial Reset Median (p95) | 4/4 Full Reset Median (p95) | 1/4 vs 4/4 Speedup | Repeated Reset VRAM / Torch Delta |
|---|---:|---:|---:|---:|---|
| `LibuipcBatchSolver` (`soft_cube_press`, `dt=0.01`) | 3.45 ms (5.61 ms, 0 shard FFI calls) | 0.78 ms (0.79 ms) | 2.26 ms (2.27 ms) | **2.89×** | `0 B` alloc / `0 B` reserved / `0.000 MiB` driver |
| `MuJoCoIpcProvider` `x1` (`soft_press_batch`, CUDA Graphs ON) | 5.56 ms (5.99 ms) | 1.87 ms (1.91 ms) | 2.81 ms (2.85 ms) | **1.50×** | `0 B` alloc / `0 B` reserved / `0.000 MiB` driver |
| `MuJoCoIpcProvider` `x2` (`soft_press_batch`, CUDA Graphs ON) | 12.51 ms (13.19 ms) | 1.89 ms (1.97 ms) | 2.87 ms (3.07 ms) | **1.52×** | `0 B` alloc / `0 B` reserved / `0.000 MiB` driver |

  Note: `LibuipcBatchSolver` `2/4` partial reset measured `1.31 ms` median
  (`p95 1.33 ms`), confirming linear scaling with selected shard count; the
  composite `1.50×–1.52×` speedup reflects the fixed full-batch MuJoCo
  `reset_data` + `forward` cost (~1.0 ms across 4 envs) plus in-place masked
  coupler sync alongside linear libuipc shard recovery.
- **Frozen boundaries & remaining follow-ups**:
  - `3rdparty/libuipc` remains pinned at `ef0d4358`, ABI v8 is frozen, generic
    `MuJoCoIpcConfig` (`environments_per_shard=64`, `runtime_checkpoint=False`,
    `graph_capture=False`), benchmark/example defaults, and `1.0 mm` hard
    thresholds are unchanged.
  - Subscene-level partial reset within `environments_per_shard > 1` remains an
    explicit non-goal; the Phase C-3b `1×8 r2 env[5]` (`1.020 mm`) single-env
    tail investigation and full-task bag-flip acceptance remain separate future
    items.

### Phase C-4 regression validation

- C++ native: `test_ipc_solver` (15/15), `test_simulation_session` (12/12),
  `test_python_simulation_runtime` (4/4), `test_simulation_server` (67/67).
- Python CPU & guards: `test_mujoco_ipc_provider.py` (40/40 + standalone
  `main()`), `test_simulation_session.py` (10/10), `test_simulation_runtime.py`
  (17/17), `test_python_test_registry.py` (4/4), `test_libuipc_async_play.py`
  (2/2), `tests/architecture/test_dependency_boundaries.py`.
- Real CUDA GPU (RTX 4070, **81/81 passed**): `test_libuipc_batch_gpu.py`
  (23/23 + standalone `main()`), `test_libuipc_gpu.py` (3/3),
  `test_dual_arm_rope_twist_gpu.py` (2/2), `test_rope_async_runtime.py` (1/1),
  `test_conveyor_mujoco_ipc.py` (47/47), `test_simulation_runtime_torch.py`
  (5/5).
