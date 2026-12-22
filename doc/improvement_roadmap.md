# Gobot Improvement Roadmap

This document tracks the prioritized remediation and improvement plan for Gobot
across scene/serialization correctness, simulation/RL parity, CI coverage,
targeted rendering/editor/importer fixes, and longer-term engineering work.

Baseline audited revision: `master` (`6e2ddaa`, incorporating
`cleanup/locomotion-examples`). All work preserves the ownership and dependency
boundaries documented in [architecture.md](architecture.md) and
[`AGENTS.md`](../AGENTS.md).

---

## Phase 1: Scene Data Safety and Core Correctness (P0)

Completed on 2026-12-01. All 156 selected CTest cases passed, including the
Python binding smoke test and the Go2 URDF integration cases. Separate fault
injection checks verified that a short scene write and a failure partway through
a multi-file URDF import preserve the previous project files.

Goal: eliminate deterministic bugs that can lose saved or unsaved user scenes,
corrupt cached resources on failed hot reload, break relative path lookup or
cycle checks, or compute wrong node transforms. Each item lands with regression
tests reproducing the failure before/alongside the fix.

### 1.1 Undo Stack Save-State (`IsDirty`) and Atomic `.jscn` Save
- **Files**: [`src/gobot/scene/scene_command.cpp`](../src/gobot/scene/scene_command.cpp), [`tests/scene/test_scene_command.cpp`](../tests/scene/test_scene_command.cpp), [`src/gobot/core/io/resource_format_scene.cpp`](../src/gobot/core/io/resource_format_scene.cpp), [`tests/core/io/test_resource_format_scene.cpp`](../tests/core/io/test_resource_format_scene.cpp), [`src/gobot/editor/editor.cpp`](../src/gobot/editor/editor.cpp)
- **Changes**:
  - Track the saved scene revision across undo, redo, command merging, and open transactions. File-only commands retain the scene revision.
  - Save through an exclusively created file in the destination directory. Follow symbolic links, preserve the target's access mode, and publish the replacement after the write and close succeed.
- **Acceptance**:
  - Saving during a transaction marks its current contents clean. Cancel, commit, and later edits report dirty state relative to the saved contents.
  - Failed serialization and short writes preserve the previous file byte for byte. Overwriting a private file preserves its access mode, and saving via a symbolic link updates its referent.

### 1.2 Transactional `.jscn` Hot Reload (`CacheMode::Replace`) and `VariantSerializer`
- **Files**: [`src/gobot/core/io/resource_format_scene.cpp`](../src/gobot/core/io/resource_format_scene.cpp), [`include/gobot/core/io/variant_serializer.hpp`](../include/gobot/core/io/variant_serializer.hpp), [`src/gobot/core/io/variant_serializer.cpp`](../src/gobot/core/io/variant_serializer.cpp), [`tests/core/io/test_resource_format_scene.cpp`](../tests/core/io/test_resource_format_scene.cpp), [`tests/core/io/test_variant_serializer.cpp`](../tests/core/io/test_variant_serializer.cpp)
- **Changes**:
  - Stage nested scene loads in one transaction. Validate container types and require a single rooted, acyclic node hierarchy before publishing any staged scene or material.
  - Keep mesh references private when staging URDF and MJCF scene instances, including visual and URDF collision meshes.
  - Defer URDF asset copies until the parent scene passes validation. Roll back completed replacements if a later file fails to install. An isolated import reads external meshes from the source.
  - Read typed resource references in associative containers, including null entries from older files. Reject duplicate keys in unique-key containers and preserve duplicate entries in multi-key containers.
  - Fix sub-resource `CacheMode::Replace` so matching-type cached sub-resources receive updated disk properties on commit, and changed-type sub-resources with the same ID replace the cache entry instead of falling through to the old-type cached object.
  - Guard `Json::parse` and field extraction against malformed JSON so invalid files fail cleanly with zero mutation to previously cached scenes or materials.
  - Pass saver/loader context explicitly through `VariantSerializer` helpers instead of storing static raw pointers (`s_resource_format_saver_` / `s_resource_format_loader_`).
- **Acceptance**:
  - Regression tests holding existing `Ref<PackedScene>` and `Ref<PBRMaterial3D>`: successful Replace updates the held scene and material. Invalid topology, malformed containers, or a failed parent reload preserve their contents and paths. Ignore reads an independent scene graph. Replacing a sub-resource with a different type updates its cache entry.

### 1.3 `Node` Hierarchy Guards, Detached Ownership, and Segment-by-Segment Path Lookup
- **Files**: [`src/gobot/scene/node.cpp`](../src/gobot/scene/node.cpp), [`src/gobot/scene/scene_command.cpp`](../src/gobot/scene/scene_command.cpp), [`include/gobot/scene/node_path.hpp`](../include/gobot/scene/node_path.hpp), [`src/gobot/scene/node_path.cpp`](../src/gobot/scene/node_path.cpp), [`tests/scene/test_node.cpp`](../tests/scene/test_node.cpp), [`tests/scene/test_node_path.cpp`](../tests/scene/test_node_path.cpp), [`tests/scene/test_scene_command.cpp`](../tests/scene/test_scene_command.cpp)
- **Changes**:
  - Walk raw `path.GetNames()` segment-by-segment in `Node::GetNodeOrNull` (handling `.` and `..` in-flight so `Missing/../Sibling` fails at `Missing` instead of being lexically simplified away), and verify the root node name on absolute paths.
  - Exclude lazy cache strings from `NodePath::operator==`, clear cached concatenation in `NodePath::Simplify()`, and fix slash-only `NodePath` construction.
  - Fix `Node::AddChild` (`child->parent_ != nullptr` and ancestor cycle check) and `Node::Reparent` (reject self/descendant reparenting); propagate the same validation into `AddChildNodeCommand::Do`, `AddPackedSceneChildCommand::Do`, and `ReparentNodeCommand::Do` so invalid operations preserve the original parent, return `false`, and never enter the undo stack.
  - Share detached-node ownership across undo history, active transactions, and owning Python handles. Canceling a temporary reattachment returns a previously detached node to its C++ or Python owner and preserves the original undo and redo operations.
  - Keep the original detach command undoable when a committed reattachment is undone and a new edit discards the redo branch.
- **Acceptance**:
  - Regression tests covering `GetNode(".")`, `GetNode("../Sibling")`, `GetNode("Missing/../Sibling") == nullptr`, `GetNode("/WrongRoot/First") == nullptr`, invalid `AddChild`/`Reparent` leaving parent intact and undo stack unchanged, detached cleanup on branch truncation/cancel transaction/re-attach, and Python `remove_child(..., False)` remaining usable after clearing command history.

### 1.4 `Node3D` Coordinate Conversion, Local Transform Helpers, and Iterative Relative Transform
- **Files**: [`include/gobot/scene/node_3d.hpp`](../include/gobot/scene/node_3d.hpp), [`src/gobot/scene/node_3d.cpp`](../src/gobot/scene/node_3d.cpp), [`tests/scene/test_node_3d.cpp`](../tests/scene/test_node_3d.cpp)
- **Changes**:
  - Fix `ToGlobal` and `ToLocal` to apply the full affine transform (including translation) rather than `.linear()` only.
  - Switch `Rotate`, `RotateLocal`, `RotateX/Y/Z`, `Translate`, `TranslateLocal`, `Scale`, and `ScaleLocal` from `GetGlobalTransform()` to `GetTransform()` with explicit, documented local-space conventions (`Translate` moves along object-local axes via `t.linear() * offset`; `TranslateLocal` moves in parent-local axes via `+ offset`; `Scale` scales linear basis without shifting local origin or explicitly documents `prescale` vs `scale`—align header docs and behavior cleanly).
  - Use the same 3D inheritance rule for relative and world transforms. A plain Node ends a 3D transform chain. A relative query across that boundary expresses the descendant position in the requested ancestor’s frame. Queries against unrelated nodes return identity.
- **Acceptance**:
  - Regression tests: parent at `X = 10`, child at local `X = 1` with rotation and non-uniform scale verifying `ToGlobal`/`ToLocal`, translation axes, scale origin preservation, and grandchild `GetRelativeTransform(non_ancestor) == Identity`.

---

## Phase 2: Simulation Observation Parity, RL Determinism, and CI Guardrails (P1)

Local regression coverage includes MuJoCo world and batch tests, joint controllers,
SuperDex contact filtering, Python scene bindings, tracking, training configuration,
and test registration. The GPU workflow also exercises the CUDA/libuipc worker
cold start and rope reset on a real device. The previously open Newton VBD yellow
mailer in-suite instability has been resolved: Newton's default material averaging
pulled the `2.0e5 N/m` rigid surface stiffness into the `14 g` film contact
(`100,500 N/m` combined), which combined with uniform `20 ms` membrane/bending
Kelvin damping (`tri_kd`), rigid-soft contact damping `kd=2.0`, and CUDA atomic
reduction variance to leave the baseline right at the `1.00 mm` per-sample
displacement boundary. Decoupling rigid-soft contact stiffness (`8000 N/m`) and
damping (`0.5`), splitting tetrahedral (`0.002 s`), cloth membrane (`0.0 s`), and
bending (`0.04 s`) strain relaxation, fixing `rigid_soft_dat=True` self-contact
detector/filter setup, CUDA Graph ping-pong reset, joint-gain reset, 7-channel GPU
peak/overflow tracking, idempotent `close()`, and thread-scoped Warp determinism
modes resolved the failure while preserving all assets, sampling periods, windows,
and hard thresholds. On a local RTX 4070, a 10 × 8 s isolated yellow-mailer stress
matrix (isolated subprocesses, same-process rebuilds, 1.2 GiB dirty-VRAM churn, and
preceding Carton+Blue / Sharpa+Blue scenes) passed 10/10 hard thresholds (worst
`peak_ke = 8.68e-9 J` vs `1e-6 J` [115× margin], worst `sample_max_displacement =
0.3388 mm` vs `1.00 mm` [2.95× margin], worst `rms_speed = 9.07e-4 m/s`, worst
`max_soft_penetration = 0.0212 mm`, worst `min_tet_volume_ratio = 0.9959`). Two of
the ten runs (`0.2334 mm` at `t = 1.04 s` and `0.3388 mm` at `t = 1.16 s`) exceeded
the tighter internal `0.20 mm` (5×) calibration target within the first 160 ms after
the `t >= 1.0 s` window opened; that calibration-target deviation was explicitly
accepted without relaxing any hard threshold. Separately, the full 21.0 s LEAP
headless acceptance improved from 12/13 to 13/13 (`accepted=true`,
`conveyor_stability.maximum_sample_vertex_rise = 3.281 mm <= 5.0 mm`,
`maximum_soft_penetration = 0.646 mm <= 1.0 mm`, yellow
`maximum_sample_vertex_displacement = 0.2174 mm <= 1.0 mm`). GPU CI now runs
`tests/python/test_newton_vbd_provider.py` in a single unfiltered process with an
added in-process `Carton -> Blue -> Yellow` cross-scene regression.

Goal: keep single-environment playback and batched RL training semantically
consistent, isolate RL RNG state and multi-context Python bindings, and
eliminate blind spots in CTest/CI.

### 2.1 MuJoCo Single-Env vs Batch Semantic Parity, Terrain Heightfields, and Collision Masks
- **Files**: [`src/gobot/physics/backends/mujoco_physics_world.cpp`](../src/gobot/physics/backends/mujoco_physics_world.cpp), [`src/gobot/physics/backends/mujoco_scene_compiler.cpp`](../src/gobot/physics/backends/mujoco_scene_compiler.cpp), [`src/gobot/physics/physics_world.cpp`](../src/gobot/physics/physics_world.cpp), [`tests/physics/test_physics_server.cpp`](../tests/physics/test_physics_server.cpp) (historical SuperDex backend files have since been removed)
- **Changes**:
  - Refresh post-step kinematics (`mj_kinematics`, `mj_comPos`, `mj_comVel`) in single-env `SyncStateFromMuJoCo` and share the `cvel_lin - omega.cross(subtree_com - xpos)` body-origin linear-velocity helper with `StepRobotBatch`, so single-env and `kinematic_readback = true` batch velocities match in both reference point and sampling instant; fix `ApplyExternalForcesToMuJoCo` spring-damper point velocity to use `world_point - subtree_com` while preserving `world_point - body_com` for `xfrc_applied` torque.
  - Fix native `SetPositionActuator` / `SetVelocityActuator` to apply runtime stiffness/damping gains without clobbering custom non-standard `FIXED + AFFINE` actuator force laws, restore baseline actuator gains on reset, and align `StepRobotBatch` per-tick actuation for motor-only joints and velocity-envelope servos.
  - Transform full rays into local heightfield space in `physics_world.cpp` (so tilted Pitch/Roll and scaled heightfields produce consistent vertical/oblique hits and inverse-transpose normals regardless of ray origin height), and update `mujoco_scene_compiler.cpp` heightfield compilation to apply node scale to `mjsHField::size` and offset `min_height` along the heightfield local Z axis rather than world Z.
  - Unify SuperDex `ShouldEnableContact` from bilateral `AND` to unilateral `OR` (`(layer_a & mask_b) != 0 || (layer_b & mask_a) != 0`) to match MuJoCo, Coal, and libuipc. **Behavior note**: previously filtered one-sided collision pairs in SuperDex now make contact.
- **Acceptance**:
  - World-level regressions in `test_physics_server`: first-step free-fall velocity vs analytic `-g * dt` and rotating offset-link velocity vs analytic `v_com + omega x r` (explicitly asserting `kinematic_readback = true` parity and `kinematic_readback = false` behavior); multi-step torque/trajectory parity for velocity-envelope servos, motor-only joints, and preserved custom `FIXED + AFFINE` actuators; tilted + scaled heightfield plane hit by two vertical rays from different heights matching analytic point/normal and agreeing with native MuJoCo batch ray sensors.
  - Inserting zero-tick readbacks must preserve delayed commands. Check default damping and applied effort across ticks, recovery to full servo strength at rest, rejection of multi-DOF scalar targets, and native/fallback ray hits on a non-coplanar heightfield cell.
  - `test_superdex_physics_world`: truth-table assertions covering A-only match, B-only match, both match, and neither match.

### 2.2 Python RL Determinism and Multi-Context Isolation
- **Files**: [`python/gobot/rl/tracking/env.py`](../python/gobot/rl/tracking/env.py), [`python/gobot/rl/rsl_rl.py`](../python/gobot/rl/rsl_rl.py), [`src/gobot/python/manual_bindings/manual_bindings_internal.hpp`](../src/gobot/python/manual_bindings/manual_bindings_internal.hpp), [`src/gobot/python/manual_bindings/manual_binding_app_context.cpp`](../src/gobot/python/manual_bindings/manual_binding_app_context.cpp), [`src/gobot/python/manual_bindings/manual_binding_helpers.cpp`](../src/gobot/python/manual_bindings/manual_binding_helpers.cpp)
- **Changes**:
  - Replace PyTorch's global default generator in `TrackingEnv` with an environment-owned `torch.Generator(device=self.device)`.
  - In `rsl_rl_cfg_to_dict`, instantiate no-arg dataclass classes before `asdict(...)` instead of falling through into `_class_style_ppo_cfg_to_dict` (which would silently alter `default_factory` fields).
  - Bind `PySceneTransaction` to its owning `EngineContext*`, add `ScopedActiveAppContext` in `NodeSetName`, migrate `state->context` and `state->scene_epoch` in `TransferToTree` (`NodeAddChild` / `NodeReparent`), and share `PyNodeHandle::Resolve`'s liveness/epoch validation with `NodeIsValid`.
- **Acceptance**:
  - `TrackingEnv` regressions checking CPU/CUDA global RNG state isolation and interleaved resets across two environment instances.
  - `rsl_rl_cfg_to_dict(CfgClass) == rsl_rl_cfg_to_dict(CfgClass())` full-dict equality test.
  - Independent Python handles must follow a node across AppContext reparent and undo, continue routing edits to the current scene, and survive clearing its former owner.

### 2.3 Register Unwired Python Tests in CI
- **Files**: [`tests/CMakeLists.txt`](../tests/CMakeLists.txt), [`.github/workflows/ci.yml`](../.github/workflows/ci.yml), [`.github/workflows/gpu-ci.yml`](../.github/workflows/gpu-ci.yml)
- **Changes**:
  - Audit all 44 `tests/python/test_*.py` files not currently registered in `tests/CMakeLists.txt`.
  - Run dependency-free Newton cases in the CPU job. Run the complete mixed suites in the GPU job with the required gates enabled, including the Newton-dependent CPU cases. Required pytest runs fail on collection-time skips, per-test skips, and empty selections.
  - Add a test-registration coverage guard verifying every `tests/python/test_*.py` (and mixed GPU cases) is explicitly accounted for across CPU CTest, GPU CI, optional backend tests (SuperDex/libuipc), or the explicit manual/benchmark manifest.

---

## Phase 3: Targeted Rendering, Editor, and Importer Fixes (P1–P2)

Completed on 2026-12-05. Local verification passed across importers
(`test_resource_format_urdf` 12/12 + 3 env-gated skips, `test_resource_format_mjcf` 15/15,
`test_resource_format_mesh` 9/9), physics (`test_physics_server` 50/50,
`test_superdex_physics_world` 22/22, `test_ipc_scene_compiler` 17/17), editor
(`test_scene_command` 18/18, `test_edited_scene` 6/6, `test_node3d_editor_camera` 7/7,
`test_editor_interactions` 6/6), OpenGL GPU (`test_render_product` 7/7,
`test_render_resource_lifetime` 3/3), and Luisa CUDA GPU
(`test_luisa_renderer_module` 10/10, including 8/8 GPU cases and viewport depth-prepass
readback).

Goal: land self-contained, high-ROI bug fixes for visual accuracy, editor
usability, and asset import without coupling them to large architectural
rewrites.

### 3.1 OpenGL and Luisa Targeted Bug Fixes
- [`shader/glsl/scene/default_mesh.frag`](../shader/glsl/scene/default_mesh.frag) & [`shader/glsl/scene/default_mesh.vert`](../shader/glsl/scene/default_mesh.vert): removed the unconditional 18% flat derivative normal blend; added zero-length guards on normal/tangent normalization and Gram-Schmidt orthogonalization.
- [`src/gobot/drivers/opengl/material_storage_gl.cpp`](../src/gobot/drivers/opengl/material_storage_gl.cpp): replaced `glDeleteShader` with `glDeleteProgram` in `ShaderProgramFree`, freed RIDs in `ShaderFree` / `ShaderProgramFree`, and added null checks for optional geometry/tessellation shader stages.
- [`src/gobot/drivers/opengl/texture_storage.cpp`](../src/gobot/drivers/opengl/texture_storage.cpp): fixed 2D array `glTextureSubImage3D` (`zoffset = p_layer, depth = 1`) with layer bounds validation, and switched `UpdateRenderTarget` attachment clearing to DSA `glClearNamedFramebuffer*` so another bound FBO is never clobbered.
- [`src/gobot/drivers/opengl/rasterizer_scene_gl.cpp`](../src/gobot/drivers/opengl/rasterizer_scene_gl.cpp) & [`src/gobot/drivers/opengl/rasterizer_scene_gl_passes.cpp`](../src/gobot/drivers/opengl/rasterizer_scene_gl_passes.cpp): increased `PruneCaches()` retention window to 120 frames, reused the lightweight depth-only shader in `RenderDepthPrepass()` (explicitly disabling albedo texture sampling on opaque draws while preserving alpha-mask discard), and enabled mipmaps for material textures (keeping equirectangular environment textures mipmap-free to avoid seam artifacts).
- [`modules/luisa_renderer/luisa_shaders.cpp`](../modules/luisa_renderer/luisa_shaders.cpp), [`modules/luisa_renderer/luisa_renderer.cpp`](../modules/luisa_renderer/luisa_renderer.cpp), & [`modules/luisa_renderer/luisa_render_product.cpp`](../modules/luisa_renderer/luisa_render_product.cpp): guarded zero/collinear tangents and NaN/Inf accumulation writes, wired `environment_rotation`, applied `occlusion_texture`/`occlusion_strength`, enforced `double_sided` backface culling, implemented bounded primary/shadow ray traversal for `AlphaMode::Mask` and OpenGL-aligned `AlphaMode::Blend` (compositing RGB while preserving opaque/masked AOVs behind transparent layers), and reported the active CUDA device index instead of hardcoded `0`. Added viewport-entry depth-buffer readback coverage in [`tests/rendering/test_luisa_renderer_module.cpp`](../tests/rendering/test_luisa_renderer_module.cpp).

### 3.2 Editor Interaction Fixes
- [`src/gobot/editor/editor.cpp`](../src/gobot/editor/editor.cpp): guarded `Ctrl+Z` / `Ctrl+Y` with `!ImGui::GetIO().WantTextInput`; preserved valid selection across Undo/Redo via `ObjectID` (`ResolveSelectionAfterCommand`) instead of unconditionally resetting to scene root.
- [`src/gobot/editor/editor_viewport_renderer.cpp`](../src/gobot/editor/editor_viewport_renderer.cpp), [`src/gobot/editor/node3d_editor.cpp`](../src/gobot/editor/node3d_editor.cpp), & [`src/gobot/editor/imgui/scene_view_3d_panel.cpp`](../src/gobot/editor/imgui/scene_view_3d_panel.cpp): added AABB early-out, multi-surface `ArrayMesh` + generic `GetSurfaceData()` picking, and `PlaneMesh` intersection (`CapsuleMesh` remains an unimplemented stub in [`primitive_mesh.hpp`](../include/gobot/scene/resources/primitive_mesh.hpp) and is deferred until capsule geometry generation lands); added World/Local gizmo mode toggle and bounding-box-aware `FocusNode` framing using `min(hfov/2, vfov/2)` for narrow viewports.
- [`src/gobot/core/io/resource.cpp`](../src/gobot/core/io/resource.cpp), [`src/gobot/scene/scene_command.cpp`](../src/gobot/scene/scene_command.cpp), [`src/gobot/editor/imgui/scene_editor_panel.cpp`](../src/gobot/editor/imgui/scene_editor_panel.cpp), [`src/gobot/editor/imgui/resource_panel.cpp`](../src/gobot/editor/imgui/resource_panel.cpp), [`src/gobot/editor/imgui/inspector_panel.cpp`](../src/gobot/editor/imgui/inspector_panel.cpp), & [`src/gobot/editor/property_inspector/editor_inspector.cpp`](../src/gobot/editor/property_inspector/editor_inspector.cpp): fixed tree/resource filters preserving matching descendants, extended `RenameResourceFileCommand` and `ResourceCache::RemapPathPrefix` for undoable file and directory moves updating `.jscn` references, wired `ResourcePanel::MoveFile()` through the command stack with post-`Refresh()` selection recovery, connected the Inspector filter input (hiding unmatched properties and empty sections), and hid no-op placeholder buttons.

### 3.3 Asset Importer Fixes
- [`src/gobot/core/io/resource_format_urdf.cpp`](../src/gobot/core/io/resource_format_urdf.cpp): stripped `<!-- ... -->` XML comments prior to URDF and `package.xml` parsing and tightened attribute matching boundaries so `filename="..."` cannot match `name`.
- [`src/gobot/core/io/resource_format_mjcf.cpp`](../src/gobot/core/io/resource_format_mjcf.cpp), [`include/gobot/core/robotics_types.hpp`](../include/gobot/core/robotics_types.hpp), & [`src/gobot/physics/backends/mujoco_scene_compiler.cpp`](../src/gobot/physics/backends/mujoco_scene_compiler.cpp): stopped mutating shared `ResourceCache` `ArrayMesh` materials in place; added `JointType::Ball` (appended after `Planar`) and mapped `mjJNT_BALL` through `.jscn` round-trip back to `mjJNT_BALL` (`nq = 4, nv = 3`). Runtime multi-DOF ball-joint state readback/control remains a separate follow-up item.
- [`src/gobot/core/io/resource_format_mesh.cpp`](../src/gobot/core/io/resource_format_mesh.cpp): dropped `aiProcess_DropNormals` so Assimp preserves authored hard normals (verified with a 45-degree hard-edge fixture below the 80-degree smoothing threshold) while still generating smooth normals when source meshes lack normals.

---

## Phase 4: Defensive Core Hardening, Build Hygiene, and Product-Driven Work (P2–P3)

### 4.1 Defensive Core and Concurrency Hardening (Completed)
Verified trigger paths and landed defensive fixes with regression tests (`test_object_db` 5/5, `test_ref_counted` 7/7, `test_rid` 5/5, `test_string_utils` 7/7, `test_python_script_runner` 6/6 including isolated-process uninitialized-interpreter fast-path verification, `test_scene_play_session` 15/15, `test_python_panel` 6/6, `test_python_simulation_runtime` 2/2):
- Deleted copy and move operations on `Object` ([`include/gobot/core/object.hpp`](../include/gobot/core/object.hpp)) and fixed `RefCounted` copy constructor to delegate to `Object(true)` ([`src/gobot/core/ref_counted.cpp`](../src/gobot/core/ref_counted.cpp)).
- Fixed lock scopes in `ObjectDB` (`GetInstance` / `AddInstance` / `RemoveInstance`, [`src/gobot/core/object.cpp`](../src/gobot/core/object.cpp)) using RAII lock guards, and captured `validator_chunks_` entries under lock before unlocking in `RID_Alloc::GetOrNull` ([`include/gobot/core/rid_owner.hpp`](../include/gobot/core/rid_owner.hpp)).
- Guarded extensionless paths in `GetFileExtension` ([`src/gobot/core/string_utils.cpp`](../src/gobot/core/string_utils.cpp)).
- Hardened [`src/gobot/python/python_script_runner.cpp`](../src/gobot/python/python_script_runner.cpp): guarded `SceneScriptInstances()` access behind `Py_IsInitialized()` + GIL (preserving zero-init fast paths), captured `node_id` / `py::object` instance / script path by value and matched instance identity before disabling on exception (reentrancy safe), kept Python exception/object cleanup inside GIL scope, and preserved captured stdout/stderr (including unflushed trailing text without newlines) on exceptions across `ExecuteString`, `AttachSceneScript`, and `NotifySceneScript`.

### 4.2 Build System, Packaging, and Documentation Hygiene (Completed)
Verified with full CMake/Release build, non-editable Release wheel build & isolated install smoke (`gobot` Python import + `gobot_editor --help`), `test_build_backend.py` + `test_python_test_registry.py` (25/25), and `test_python_bindings_smoke.py` (including full `.pyi` stub parity checks):
- [`CMakeLists.txt`](../CMakeLists.txt) & [`.github/workflows/ci.yml`](../.github/workflows/ci.yml): extracted `GOBOT_PYTHON_BINDING_SOURCES` into a shared `gobot_python_bindings` `OBJECT` library (with explicit PIC, hidden visibility, and non-LTO object settings compatible with both LTO `_core` wheels and `gobot_editor_runtime`), removed invalid `CMAKE_*_OUTPUT_DIRECTORY` target properties on `gobot` while preserving the `build/libgobot.so` layout, and added an explicit `find_program` check for `xxd` (and explicit `xxd` package installs in CI).
- [`.github/workflows/python-publish.yml`](../.github/workflows/python-publish.yml): removed `push: branches: [master]` so heavy multi-Python wheel matrix runs only trigger on published releases and manual `workflow_dispatch` (with `publish` defaulting to `false`).
- Synced [`CLAUDE.md`](../CLAUDE.md), [`doc/building.md`](building.md), and all `python/gobot/**/*.pyi` stubs (module exports, lazy submodules, class/dataclass fields, enum members including `JointType.Ball`, and function signatures) with runtime parity checks in [`tests/python/test_python_bindings_smoke.py`](../tests/python/test_python_bindings_smoke.py); removed the accidentally tracked empty `.codex` file.

### 4.3 Product-Driven Initiatives (Scheduled Independently)
These are larger feature or refactor projects and should be scoped separately
from correctness/bugfix work:
- **Rendering upgrades**: linear HDR pipeline, prefiltered IBL + BRDF LUT, cascaded/multi-light shadows, GPU instancing, depth-composited 3DGS, Luisa GGX VNDF/MIS and OIDN/OptiX denoising, Vulkan backend.
- **Contact physics and motion planning**: libuipc explicit contact stiffness (`clamp_explicit_kappa=0`), post-step coupling kinematics refresh, cross-shard transactional rollback (`Phase C-1..C-3`), and ABI v8 shard-level independent composite reset, S1–S5 fault isolation, pre-flight validation, and stateful controller transaction checkpoints (`Phase C-4`, [`physics_runtime_followup.md`](physics_runtime_followup.md)) are complete; shared-world subscene partial reset (`environments_per_shard > 1`) remains an explicit non-goal, while the Phase C-3b `1×8 r2 env[5]` single-env tail investigation, full-task bag-flip acceptance, TOPP-RA replan/non-zero boundary velocity/S-curve support ([`motion_planning_plan.md`](motion_planning_plan.md)), and USD textured material (`UsdUVTexture`) / multi-body scene import remain separate follow-up items.
- **Codebase modularization**: split oversized monolithic translation units and header-only `modules/coal/` implementations; consolidate duplicated RL utilities (distributed setup, rotation math, motion loaders) across `locomotion`, `tracking`, `supermimic`, and `motion_amp` as reuse demands warrant.
