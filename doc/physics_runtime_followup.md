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

Diagnostic relaxation follow-up (`x2 Fixed 0.35`, same scene/bounds, 0 failures / 0 retries / 100% contact):

| Config | Envs (Shards × EPS) | Valid (`≤1.0 mm`) | Warmup Nt/PCG max | Measured Nt med/max | Measured PCG med/max | Max force (N) | Max res (N) | Max proxy (mm) | Pinch frac (per env) | E2E env-steps/s | Peak VRAM (MB) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| `x2 Fixed 0.35` | 4 (2×2) | `true` | 17 / 5,595 | 1 / 16 | 5 / 6,285 | 21.52 | 4.31 | 0.659 | `0.49, 0.52, 0.43, 0.59` | 73.10 | 798 |
| `x2 Fixed 0.35` | 8 (1×8) | `true` | 18 / 5,260 | 1 / 17 | 5 / 4,810 | 19.34 | 3.96 | 0.625 | `0.71–0.72` (all 8) | 106.10 | 1,082 |
| `x2 Fixed 0.35` | 8 (2×4) | `true` | 19 / 5,230 | 3 / 16 | 785 / 6,635 | 20.49 | 7.05 | 0.754 | `0.50–0.62` (all 8) | 77.26 | 1,110 |

Observations and scope boundaries:

- **Numerical convergence vs. contact-tracking tail**: Strict Newton convergence
  is restored across all tested `1/2/4/8`-env single-shard and dual-shard
  topologies at exact `1e9 Pa`. Under `x2 Aitken 1.0`, the benchmark fails the
  `1.0 mm` proxy-error gate (`2.248 mm`, `0%` bilateral pinch). Under
  `x2 Fixed 0.5`, 5 of 7 topologies pass (`0.643–0.916 mm`), while run-to-run
  thin-shell crest variance produces occasional `>1.0 mm` tails in multi-env runs
  (`2×2` shard 0 reached `1.276 mm` with `0%` pinch; `1×8` env 2 reached
  `1.063 mm` with `55%` pinch; an earlier `1×4` run also reached `1.152 mm`
  while `2×2` passed at `0.819 mm`). Stronger fixed damping (`x2 Fixed 0.35`)
  tightened all tested `4`-env and `8`-env runs to `0.625–0.754 mm` with
  `43–72%` bilateral pinch and up to `106.10 env-steps/s` (`109.49` provider
  env-steps/s). Relaxation policy clearly governs coupling stability (note that
  the relaxed wrench guess also persists across steps via `_iteration_guess`),
  though the exact oscillation mechanism is not claimed as fully proven.
- **Frozen defaults and C-4 boundary**: Generic `MuJoCoIpcConfig`, benchmark,
  and example defaults remain unchanged pending explicit follow-up approval.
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
