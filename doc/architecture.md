# Gobot Architecture

This document is the authoritative description of Gobot's engine boundaries.
Roadmap documents may describe future work, but they must not define a second
runtime path that conflicts with this one.

## Ownership

- Scene nodes and resources own authored data.
- `PhysicsSceneCompiler` reads a scene and produces `CompiledPhysicsScene`.
- `PhysicsWorld` owns backend runtime state and consumes only
  `PhysicsSceneSnapshot`; it does not traverse or retain scene nodes.
- `SimulationServer` owns the scene bindings needed to synchronize runtime
  state into a Play Mode scene. Backends never write scene nodes directly.
- Renderers consume immutable, camera-independent `RenderSceneSnapshot`
  values plus one `RenderViewSnapshot` per camera. They do not traverse scene
  nodes or own scene data and editor policy.
- `RenderProduct` owns requested RGB/AOV outputs and bounded frame slots.
  `CameraSensor` references authored camera/root nodes by stable object id; it
  is a runtime service and is not inserted into the SceneTree.
- The editor composes scene, simulation, rendering, commands, and tools.
- Python bindings expose these services without exposing backend pointers,
  native ids, OpenGL handles, or editor widget internals.

## Physics Pipeline

Scene extraction happens once on the scene owner thread:

```text
.jscn / live authored scene
  -> PhysicsSceneCompiler
  -> PhysicsSceneSnapshot (values) + SceneBindings (synchronization)
       -> MuJoCoSceneCompiler -> MJCF artifact / owned runtime model
       -> IpcSceneCompiler    -> IPC manifest + geometry blobs
       -> PhysicsWorld::Build(snapshot) -> backend runtime state
```

Artifact compilers consume snapshots without traversing or retaining Scene
nodes. MuJoCo artifact compilation and CPU world construction share the model
builder; exporting an artifact does not construct a temporary physics world.
IPC solvers depend on the artifact contract, separately from its compiler.
Snapshot extraction, IPC compilation, MuJoCo compilation, and CPU runtime have
separate CMake object targets with private SDK dependencies.

`Robot3D.source_path` records import provenance. It is not copied into the
physics snapshot and is never opened by a physics backend. Importing URDF or
MJCF must first produce normal Gobot nodes and resources.

Physics snapshots and states contain values and stable Gobot names, not scene
node pointers. `SceneBindings` stays above `PhysicsWorld` and is used only when
a runtime scene needs visual synchronization.

Scene format v3 is an intentional breaking physics-authoring boundary. Every
compiled robot, link, joint, collision shape, terrain, deformable, sensor, and
coupling carries its canonical scene path and a deterministic stable id.
`CollisionShape3D` and `Terrain3D` use backend-neutral collision layers/masks,
contact/rest offsets, and a `PhysicsMaterial3D` resource. The material owns
sliding, torsional, and rolling friction, restitution, compliance, and damping;
backend-specific MuJoCo contact fields are not scene properties.

`Joint3D.actuator_config` owns motor strength, deadband, command delay, slew
rate, and speed/torque envelope data; joint armature remains a `Joint3D`
property. `Sensor3D.noise_model` owns white noise, bias, random walk,
quantization, clipping, and seed, while sample cadence remains the
`Sensor3D.sensor_period` property.
Sensor noise is generated from stable sensor id, environment index, sample
index, channel, and seed so reset and checkpoint replay do not depend on worker
scheduling.

The compiler reports structured diagnostics and rejects duplicate runtime robot,
link, joint, and sensor names. Different Scene paths do not create different
backend namespaces. `test_architecture_dependencies` prevents physics runtime
code from including Scene headers, reopening `source_path`, or restoring a
`BuildFromScene` backend entry point.

## Batch Simulation

Batch APIs are backend-neutral and always include an environment dimension.
Names are resolved when a batch view is created; step/reset paths operate on
typed contiguous buffers. MuJoCo CPU is the semantic reference backend.

`PhysicsWorld::StepRobotBatch()` accepts `PhysicsRobotBatchStepRequest` and
returns `PhysicsRobotBatchStepResult`. The request describes controls, named
link dynamics overrides, external wrenches, sensors, and contact-history needs
without backend ids. MuJoCo owns its worker pool and all raw model/data access.

Every world/provider reports capabilities rather than requiring callers to
infer behavior from its name. The contract covers deterministic fixed step,
batching, device-native storage, graph capture, masked reset, runtime
checkpoints, exact contact wrenches, batched sensors, solver substeps, graph
limitations, and reset scope. Runtime checkpoints are guarded by backend,
artifact, environment-count, and fixed-dt compatibility and restore controller,
external-force, sensor-noise, and backend integration state without replacing
stable storage.

Contact results identify both shapes by name, canonical path, and stable id and
report world-space normal force, tangential force, torque, and normal impulse.
MuJoCo CPU is the semantic oracle for these fields; GPU providers must either
match the contract or report the unsupported capability explicitly.

Python task code may consume NumPy views for state, actions, resets, commands,
and task buffers. It must not read `mjModel`, `mjData`, MuJoCo ids, or per-node
runtime dictionaries in the hot path.

`LocomotionBatchRuntime` composes `LocomotionCommandRuntime` and owns the
backend-neutral robot-state, sensor-state, contact event, and contact-history
buffers used by locomotion tasks. A resolved `LocomotionBatchStateLayout`
records stable name order and foot/sensor indices once, then each update
validates and extracts a typed physics batch result into contiguous float32
buffers. Command sampling has one independent random stream per environment.
Python bindings only adapt lifecycle calls and expose read-only NumPy views of
runtime state. Reward, termination, and observation scratch arrays remain
Python-owned because their shape and meaning belong to the configured task.

## Policy Contract

Training checkpoints, exported ONNX models, and Play Mode use one
`gobot.rl.PolicyManifest`. The manifest records the task version, full
observation and action specs, joint order, physics step, decimation, control
parameters, model description, and recursive simulation-scene resource digest.
The digest canonicalizes `.jscn` JSON and excludes script, import provenance,
visibility, and debug-visualization properties that cannot affect simulation.

New policy loaders must reject missing or mismatched manifests. Observation
dimension guessing is not a compatibility contract. ONNX stores the manifest
under `gobot.policy_manifest` and also gets a `.manifest.json` sidecar for
inspection without a model runtime.

## Training State Contract

Policy weights and resumable environment-training state are separate concerns.
The RSL-RL adapter forwards `training_state_dict()` and
`load_training_state_dict()` without knowing task-specific terrain fields.
Tasks own scheduler, curriculum, and RNG serialization; backend providers do
not leak raw MuJoCo or Warp state into the checkpoint API.

This contract intentionally excludes active physics episodes. Restoring a
checkpoint resets fresh episodes with restored training state. A task may
restore exact per-environment curriculum assignments when the batch size is
unchanged, or a documented aggregate distribution when it changes, but it must
not silently claim an exact resume after discarding curriculum state.

Inside `gobot.rl.locomotion`, shared backend-agnostic modules (`terrain_grid.py`,
`curriculum.py`, `training_state.py`) own terrain grid geometry, curriculum rules,
and environment training-state validation, while `cpu_env.py` and `warp_env.py`
own their backend-specific NumPy/Torch buffers, tensor execution, and RNG streams.

## Runtime Scenes

An edited scene and a runtime scene are different owners. Play Mode packs the
edited scene, instantiates a runtime clone, compiles physics from that clone,
and destroys the clone on Stop. Headless training compiles authored scene data
without creating editor nodes for each environment.

Scene lifecycle, physics stepping, and script notifications are composed by an
application/session layer. `SceneTree` must not select physics backends or own a
global simulation world.

## Dependency Direction

The intended build direction is:

```text
core
  <- scene
  <- scene_io
  <- physics_api <- physics_backends
  <- simulation
  <- rendering
  <- app
  <- python / editor
```

Temporary violations still being removed are Scene resources allocating GPU
RIDs, `SceneTree` driving the simulation singleton, rendering code including
editor code, and monolithic build targets that cannot enforce these dependency
directions at link time.
New code must not add more dependencies in those directions.

## Current Migration Order

1. Split CMake targets so invalid dependency directions fail at link time.
2. Remove global active-context/singleton requirements from headless workflows.

## Standalone Control SDK Profile (`GOB_BUILD_PROFILE=control`)

Gobot provides an early-short-circuit CMake build profile
(`-DGOB_BUILD_PROFILE=control`, defaulting to `desktop`) implemented in
`cmake/GobotControlProfile.cmake` so precision control algorithms can be built,
installed, and consumed cleanly on Linux (with macOS CI support deferred)
without Engine, Editor, Python, MuJoCo, CUDA, rendering, or initialized engine
submodules:

- **Pinned Eigen 3.4.0 & ProxSuite 0.8.4**: compiles privately against curated
  MPL-2.0/BSD-only Eigen headers under `3rdparty/eigen/` (`EIGEN_MPL2_ONLY`,
  zero LGPL-2.1 headers, zero ambient system Eigen fallback) and BSD-2-Clause
  ProxSuite headers under `3rdparty/proxsuite/` (private to `gobot_core`, never
  installed publicly).
- **Strict IEEE-754 `f64` & symbol isolation**: precision control units under
  `src/gobot/control/` are permanently fixed at `double` (independent of engine
  headers and build targets), compiled with `-ffp-contract=off -fno-fast-math`
  while preserving explicit `std::fma()`, and linked with hidden default symbol
  visibility plus an anonymous symbol version script (`cmake/gobot_control.version`)
  so only explicit `gobot_*` C ABI symbols (`GOBOT_CONTROL_API`) are exported.
  `control_sdk.cpp` and `qp_certifier.cpp` compile with `-fno-exceptions`;
  `qp_proxqp.cpp` enables `-fexceptions` internally for ProxSuite constructors
  with `try/catch(...)` barriers at every `extern "C"` boundary so zero C++
  exceptions cross the C ABI.
- **Unified installable SDK**: internal `gobot_core` objects remain testable
  without the Engine, while external C and C++ consumers link the installed
  relocatable CMake target `Gobot::gobot` (`libgobot.a` by default, or
  `libgobot.so` on Linux when `GOB_CONTROL_BUILD_SHARED=ON`; macOS
  `libgobot.dylib` verification is deferred) via
  `find_package(Gobot CONFIG REQUIRED)` without depending on Gobot's source
  tree or internal Eigen/ProxSuite headers.
- **Stable C ABI v1.1 (`M1.2` + `M1.3`)**: `include/gobot/control/c_api.h`
  defines fixed-width `int32_t` status codes (`gobot_status_t`, including
  `GOBOT_STATUS_FP_ENV_ERROR`), zero-padding `struct_size`-versioned POD
  descriptors, mandatory startup ABI/feature handshake (`gobot_verify_handshake`),
  explicit FP-environment verification (`gobot_verify_fp_environment`),
  caller-owned 64-byte-aligned POD workspaces (`gobot_spd_workspace_*` /
  `gobot_spd_solve`), and row-major pre-allocated dense ProxQP solving with
  independent unscaled KKT evaluation, exact Shewchuk floating-point expansion
  Farkas certification (`gobot_qp_*`), and strict non-`OPTIMAL` output hygiene
  (`INFEASIBLE` zeroes primal `x` while preserving certified Farkas duals;
  `MAX_ITER` and `NUMERICAL_ERROR` zero both primal and dual outputs while
  preserving diagnostics and scrubbing warm-start state). Every numerical,
  validation, and certification entry point verifies the active executing
  thread's IEEE-754 FP control state (`FE_TONEAREST`, zero FTZ/DAZ) on every
  call, protecting cross-thread handoff (e.g., Host 500 Hz -> Worker 250 Hz)
  and mid-flight FP mutations.
- **Opt-in single-owner `GOB_CONTROL_ALLOC_CHECK=ON`**: disabled by default
  (zero global `operator new`/`delete` overrides, `GOBOT_FEATURE_ALLOC_CHECK = 0`,
  `gobot_alloc_check_*` return `GOBOT_STATUS_UNSUPPORTED`). When enabled,
  `alloc_check.cpp` acts as the single global allocator owner across Gobot's
  control modules (covering scalar, array, aligned, and `nothrow` `new`/`delete`
  plus `EIGEN_NO_MALLOC` with `-UNDEBUG` while preserving `std::abort()` on
  non-allocation Eigen assertions) and sets `GOBOT_FEATURE_ALLOC_CHECK`.
- **Single Rust SDK crate (`bindings/rust/`, `gobot`)**: wraps a private
  `ffi.rs` module and authoritative CMake / prebuilt (`GOBOT_LIB_DIR`)
  `build.rs` with zero external crates.io dependencies. Defaults to statically
  linking `libgobot.a`; opt-in dynamic linking (`--features shared` or
  `GOBOT_LINK_SHARED=1`) and allocation instrumentation (`--features alloc-check`
  or `GOBOT_ALLOC_CHECK=1`) enforce all layered guards (isolated `DT_RPATH` via
  `DEP_GOBOT_LIB_DIR`, pre-link `readelf -d`/`readelf -sW`/`nm -D` audits, and
  mandatory compile-time handshake floors enforced across `ControlSdk::connect`,
  `ControlSdk::connect_with` (tighten-only), standalone QP compute APIs, and
  fail-closed `alloc_check` probes). Independent Clarabel `0.11.1` QP
  cross-validation lives in the isolated test crate
  `tests/control/clarabel_cross_check/` and runs as a Linux CI correctness gate
  with observational latency reporting.
