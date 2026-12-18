# Play Mode Architecture Review: Native, Sync Provider, and Async Worker Paths

This document reviews Gobot's three current Editor Play Mode execution paths, explains why Play Mode suffered repeated regressions across recent milestones, and defines a staged convergence plan without prematurely forcing all examples onto one threading model.

## Decision Summary

- **Keep all three execution mechanisms for now; do not force `g1_velocity` or `go1` onto `AsyncSimulationSession` yet.**
- **Unify the Play Mode contract and regression gate first**: shared Play Lock invariants, diagnostics metadata, contact snapshot publishing/filtering, two-level Reset semantics, clean Stop/Repeat Play lifecycle, and edited-scene immutability enforced by real `ScenePlaySession` end-to-end tests ([`tests/editor/test_scene_play_session_e2e.cpp`](../tests/editor/test_scene_play_session_e2e.cpp)).
- **Defer migrating `g1_velocity` to `AsyncSimulationSession`** until startup compile latency or UI stalls justify compiling the Play runtime clone into a data-only `PhysicsSceneArtifact` and routing interactive keyboard commands through `before_step -> submit(...)`.

---

## 1. Current Play Mode Execution Paths

Gobot currently exercises three distinct runtime paths inside [`ScenePlaySession`](../src/gobot/editor/scene_play_session.cpp) and [`SimulationServer`](../src/gobot/simulation/simulation_server.cpp):

| Dimension | Path A: Native `SimulationServer` (`go1`) | Path B: Sync External Provider (`g1_velocity`) | Path C: Async Worker Provider (`g1_track`, `g1_supermimic`, `rope_twist`) |
| --- | --- | --- | --- |
| **Entry script** | [`examples/go1/scripts/go1.py`](../examples/go1/scripts/go1.py) | [`examples/g1_velocity/scripts/g1.py`](../examples/g1_velocity/scripts/g1.py) -> [`VelocityPolicyPlayback`](../python/gobot/rl/locomotion/playback.py) | [`examples/g1_track/play.py`](../examples/g1_track/play.py), [`examples/g1_supermimic/play.py`](../examples/g1_supermimic/play.py) |
| **Session bridge** | None (native `PhysicsWorld` built by `Editor::PlayScene` after `Start()`) | `ProviderPlaySession(context, playback, ...)` (sync mode) | `AsyncSimulationSession(SimulationRuntimeSpec(...))` + `ProviderPlaySession` (async mode) |
| **Scene source** | Play runtime clone (`ScenePlaySession::GetRuntimeRoot()`) | Play runtime clone (`reuse_scene=True`, compiled directly on main thread) | Data-only JSON recipe (`SimulationRuntimeSpec`) compiled on worker thread (never touches live `Node` / `SceneTree`) |
| **Timestep & policy rate** | `fixed_time_step = physics_dt` (e.g. `0.005s`); script decimates policy every `N` ticks in `_physics_process` | `fixed_dt = env.step_dt` (`0.02s`, 50 Hz policy tick); internal MuJoCo substeps inside `env.step()` | `fixed_dt = control_dt` (`0.02s`, 50 Hz); `AdvanceRealtime` polls worker + submits bounded 1-in-flight steps; display throttled by `max_hz` |
| **Input & latency** | Direct main-thread `context.input` in `_physics_process` (zero queue latency) | Direct main-thread `context.input` in `_physics_process` (`W/S/A/D/Q/E/T/H/R`) | Open-loop / clip playback today; interactive input requires `before_step` returning command dict for `submit(commands)` (1-tick pipeline latency) |
| **State sync to scene** | C++ `SimulationServer::SyncSceneFromWorld()` | Main-thread `view.sync_scene()` writing `Link3D` poses | Worker copies selected arrays into read-only `SimulationSnapshot`; main-thread `_sync(snapshot)` calls `context.apply_link_poses(...)` |
| **Contacts & diagnostics** | Native `world_->GetSceneState().contacts` via `CaptureStateFrame()` | Sync `PyExternalSimulationDriver::SyncScene()` calls `contact_snapshot()` + `CaptureContactStateFrame()` | Worker attaches contacts to `SimulationCompletion.snapshot`; `PollCompletion()` + `SyncScene()` transforms by `contact_roots` |
| **In-session `Reset()`** | Synchronous `world_->Reset()` + scene sync | Synchronous `playback.reset()` + `sync_scene()` + clears stale contact frame | Nonblocking `AsyncSimulationSession.reset()` increments epoch, marks `external_session_ready_ = false`, clears stale contacts until reset completion arrives |
| **Teardown & Repeat Play** | Synchronous `ClearWorld()` + `_exit_tree()` + runtime clone destroy | Synchronous `ClearWorld()` -> `_close_from_engine()` (`close_provider=False`), then `_exit_tree()` -> `env.close()` | Nonblocking `AsyncSimulationSession.close()` retires `_SimulationDataWorker` in `_retired`; Repeat Play spawns a new worker immediately while old worker finishes teardown |
| **UI responsiveness** | Fast CPU compile; step time is sub-millisecond | Main thread blocks during Warp compile/CUDA graph warmup and each `step()` | Main thread never blocks on compile/checkpoint load, solver steps, or Stop teardown |

---

## 2. Why Play Mode Regressed Repeatedly

Recent Play Mode failures were not random isolated bugs; they traced back to four structural blind spots:

1. **Play Lock vs. scene-reuse mismatch**: Commit `4cd2e514` hardened `ScenePlaySession` isolation by locking `set_project_path`, `load_scene`, `clear_scene`, and backend mutations while Play is active. `prepare_robot_scene(..., load_scene=False)` still called `set_project_path()` unconditionally, breaking `g1_velocity` Play while ordinary Python unit tests passed because they never activated a real `ScenePlaySession` lock.
2. **Contract drift between sync and async external drivers**: Contact snapshot publication (`contact_frame_`) and full provider diagnostics (`capabilities`, `capacities`, `num_envs`, `graph_status`) were originally wired only into the async `PollCompletion()` path of [`manual_binding_external_simulation.cpp`](../src/gobot/python/manual_bindings/manual_binding_external_simulation.cpp). Synchronous `ProviderPlaySession` consumers silently returned `nullptr` from `CaptureStateFrame()`.
3. **Strict C++ contact validation exposed backend grazing-contact edge cases**: `CaptureContactStateFrame()` rejects zero-length contact frames, while MuJoCo Warp `ccd_hfield_kernel` can emit zero-frame, zero-wrench grazing contacts on rough heightfields. Without filtering degenerate contacts at the Warp contact-source boundary ([`mujoco_warp_contacts.py`](../python/gobot/sim/providers/mujoco_warp_contacts.py)), `g1_velocity` tripped `Invalid contact state` mid-run.
4. **Lack of multi-cycle real-scene E2E regression tests**: Existing tests either mocked `AppContext` / `InnerProvider`, or only tested single-frame startup on planning examples. Adding [`tests/editor/test_scene_play_session_e2e.cpp`](../tests/editor/test_scene_play_session_e2e.cpp) immediately caught three additional real-world issues:
   - `examples/go1/policies/go1_velocity.onnx` retained a pre-v1 `scene.digest` after canonical format v1 migration, preventing Go1 Play from starting.
   - `examples/g1_velocity/scripts/g1.py` dereferenced `self.context.input` without a `None` guard when running without an Editor `Input` singleton.
   - `gobot.app.create_context()` called from async workers (`g1_track`, `g1_supermimic`) lazily initialized the process-wide `GobotRuntime` singleton, borrowing non-owning pointers to the host's `ProjectSettings` / `SimulationServer` and causing a use-after-free on host teardown (plus unguarded concurrent access to `AppContexts()` and `SceneInitializer`). Fixed in [`python_app_context.cpp`](../src/gobot/python/python_app_context.cpp) and [`scene_initializer.cpp`](../src/gobot/scene/scene_initializer.cpp).

---

## 3. Why Not Force Immediate Async Unification?

Moving `g1_velocity` or `go1` onto `AsyncSimulationSession` immediately carries concrete costs that outweigh near-term benefit:

1. **`reuse_scene=True` vs. worker thread isolation**: `AsyncSimulationSession` enforces a strict data-only boundary (`SimulationRuntimeSpec`)—workers cannot hold or traverse live `Node` / `SceneTree` / `AppContext` pointers. `g1_velocity` currently relies on `WarpVelocityEnv(..., context=context, reuse_scene=True)` to compile live overrides from the Play runtime clone. Moving it to a worker requires first introducing a clean main-thread `PhysicsSceneArtifact` export path for `VelocityTaskCfg` (including authored terrain heightfields and runtime overrides).
2. **`CpuVelocityEnv` parity gap**: `VelocityPolicyPlayback` currently binds `WarpVelocityEnv` (`self.env.provider.create_robot_view`, `enable_contact_snapshots`, `contact_snapshot`), whereas `CpuVelocityEnv` does not yet expose the same provider/view/contact interface. Unifying playback execution before aligning the provider surface would create a new set of special cases.
3. **Interactive control semantics**: `go1` drives the native C++ `SimulationServer` directly and reads live `IMU` / `terrain_scan` node sensors per physics tick; native async stepping already exists inside C++ `SimulationWorker` / `QueuedPhysicsWorld` without routing through Python worker threads.

---

## 4. Recommended Staged Convergence Plan

### Stage 1 (Current): Unify Contracts & Real E2E Verification
- Keep a single backend-neutral external-provider contract in [`python/gobot/sim/__init__.py`](../python/gobot/sim/__init__.py) and [`manual_binding_external_simulation.cpp`](../src/gobot/python/manual_bindings/manual_binding_external_simulation.cpp):
  - Both sync and async sessions resolve provider diagnostics and contact snapshots via shared helpers (`_resolve_provider_diagnostics`, `_resolve_contact_source`).
  - Both sync and async sessions clear stale `contact_frame_` on `Reset()` and `Close()`.
  - Backend contact sources filter degenerate zero-frame grazing contacts before crossing into C++ `CaptureContactStateFrame()`.
- Enforce full Play Mode invariants in [`tests/editor/test_scene_play_session_e2e.cpp`](../tests/editor/test_scene_play_session_e2e.cpp) across all three paths (`go1`, synthetic zero-download async provider, `g1_velocity`, `g1_track`, `g1_supermimic`):
  - Play Lock enforcement (`set_project_path`, `set_backend_type` rejected during Play).
  - Continuous multi-tick stepping with finite runtime link transforms.
  - Non-empty, finite, unit-normal contact frames on `SimulationServer::CaptureStateFrame()`.
  - Both in-session `SimulationServer::Reset()` and full `ScenePlaySession::Reset()`.
  - Clean `Stop()` and immediate Repeat Play (including unblocked async worker retirement).
  - Zero mutation to edited scene nodes, transforms, joint states, overrides, dirty flag, or parent `SceneTree`.

### Stage 2 (Future, Driven by UX Need): Optional Artifact-Based Async `g1_velocity`
Only pursue migrating `g1_velocity` to `AsyncSimulationSession` if main-thread Warp startup latency becomes an editor UX bottleneck:
1. Compile the Play runtime clone on the main thread into a serialized `PhysicsSceneArtifact` + terrain metadata payload (following [`examples/dual_arm_rope_twist/rope_twist_play.py`](../examples/dual_arm_rope_twist/rope_twist_play.py)).
2. Feed keyboard commands (`vx, vy, wz, heading_hold, reset`) through `ProviderPlaySession(..., before_step=...) -> AsyncSimulationSession.submit(commands)`.
3. Keep `VelocityPolicyPlayback` (sync) or remove it cleanly only after the async path passes the same E2E suite on both CPU and CUDA.
