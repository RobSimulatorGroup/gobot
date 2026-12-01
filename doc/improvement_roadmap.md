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

Goal: keep single-environment playback and batched RL training semantically
consistent, isolate RL RNG state, and eliminate blind spots in CTest/CI.

### 2.1 MuJoCo Single-Env vs Batch Semantic Parity
- **Files**: [`src/gobot/physics/backends/mujoco_physics_world.cpp`](../src/gobot/physics/backends/mujoco_physics_world.cpp), [`src/gobot/physics/physics_world.cpp`](../src/gobot/physics/physics_world.cpp), [`src/gobot/physics/backends/superdex_conversions.cpp`](../src/gobot/physics/backends/superdex_conversions.cpp)
- **Changes**:
  - Apply the `cvel_lin - omega.cross(subtree_com - xpos)` linear-velocity transform in single-env `SyncStateFromMuJoCo` so it matches `StepRobotBatch`, and audit `ApplyExternalForcesToMuJoCo` reference points.
  - Audit and fix native `SetPositionActuator` / `SetVelocityActuator` discarding runtime stiffness/damping gains.
  - Update `QueryTerrainHeightFieldHeight` / `QueryTerrainHeightFieldNormal` to respect rotated/scaled `heightfield.global_transform`.
  - Align collision layer/mask semantics across backends (audit SuperDex symmetric `AND` vs MuJoCo/libuipc/Coal `OR`).
- **Acceptance**:
  - Parity test: for a rotating robot with offset link origins, single-env and `num_envs = 1` batch link linear velocities match within numerical tolerance.

### 2.2 Python RL Determinism and Multi-Context Isolation
- **Files**: [`python/gobot/rl/tracking/env.py`](../python/gobot/rl/tracking/env.py), [`python/gobot/rl/rsl_rl.py`](../python/gobot/rl/rsl_rl.py), [`src/gobot/python/manual_bindings/manual_binding_app_context.cpp`](../src/gobot/python/manual_bindings/manual_binding_app_context.cpp), [`src/gobot/python/manual_bindings/manual_binding_helpers.cpp`](../src/gobot/python/manual_bindings/manual_binding_helpers.cpp)
- **Changes**:
  - Replace PyTorch's global default generator in `TrackingEnv` with an environment-owned `torch.Generator(device=self.device)`.
  - Guard `is_dataclass(cfg) and not isinstance(cfg, type)` in `rsl_rl_cfg_to_dict`.
  - Fix multi-`AppContext` dispatch in `AppContext.transaction()`, `NodeSetName`, and `NodeIsValid`.

### 2.3 Register Unwired Python Tests in CI
- **Files**: [`tests/CMakeLists.txt`](../tests/CMakeLists.txt), [`.github/workflows/ci.yml`](../.github/workflows/ci.yml), [`.github/workflows/gpu-ci.yml`](../.github/workflows/gpu-ci.yml)
- **Changes**:
  - Audit the 43 `tests/python/test_*.py` files not currently registered in `tests/CMakeLists.txt`.
  - Register fast CPU suites into regular CTest/CI first (including `test_articulation_batch.py`, `test_simulation_runtime.py`, `test_simulation_session.py`, `test_simulation_scene_snapshot.py`, `test_simulation_state_frame.py`, and CPU-capable `tracking`, `supermimic`, and `motion_amp` unit tests).
  - Tag GPU-only or large-dataset tests explicitly for `gpu-ci.yml` / manual acceptance so no test file stays silently unexecuted.

---

## Phase 3: Targeted Rendering, Editor, and Importer Fixes (P1–P2)

Goal: land self-contained, high-ROI bug fixes for visual accuracy, editor
usability, and asset import without coupling them to large architectural
rewrites.

### 3.1 OpenGL and Luisa Targeted Bug Fixes
- [`shader/glsl/scene/default_mesh.frag`](../shader/glsl/scene/default_mesh.frag) & [`shader/glsl/scene/default_mesh.vert`](../shader/glsl/scene/default_mesh.vert): remove the unconditional 18% flat derivative normal blend; add zero-length guards on tangent normalization and Gram-Schmidt orthogonalization.
- [`src/gobot/drivers/opengl/material_storage_gl.cpp`](../src/gobot/drivers/opengl/material_storage_gl.cpp): replace `glDeleteShader` with `glDeleteProgram` in `ShaderProgramFree`, free RIDs in `ShaderFree` / `ShaderProgramFree`, and add null checks.
- [`src/gobot/drivers/opengl/texture_storage.cpp`](../src/gobot/drivers/opengl/texture_storage.cpp): fix 2D array `glTextureSubImage3D` (`zoffset = p_layer, depth = 1`) and bind FBO before `glClear` in `UpdateRenderTarget`.
- [`src/gobot/drivers/opengl/rasterizer_scene_gl.cpp`](../src/gobot/drivers/opengl/rasterizer_scene_gl.cpp): increase `PruneCaches()` retention window beyond 2 frames, use a lightweight depth-only shader in `RenderDepthPrepass()`, and enable texture mipmaps.
- [`modules/luisa_renderer/luisa_shaders.cpp`](../modules/luisa_renderer/luisa_shaders.cpp) & [`modules/luisa_renderer/luisa_render_product.cpp`](../modules/luisa_renderer/luisa_render_product.cpp): guard zero/collinear tangents against NaN accumulation poisoning, honor `environment_rotation` and alpha/double-sided/occlusion flags, and report the active CUDA device instead of hardcoded `device_id = 0`.

### 3.2 Editor Interaction Fixes
- [`src/gobot/editor/editor.cpp`](../src/gobot/editor/editor.cpp): guard `Ctrl+Z` / `Ctrl+Y` with `!ImGui::GetIO().WantTextInput`; preserve valid selection across Undo/Redo via `ObjectID` instead of unconditionally resetting to scene root.
- [`src/gobot/editor/editor_viewport_renderer.cpp`](../src/gobot/editor/editor_viewport_renderer.cpp) & [`src/gobot/editor/node3d_editor.cpp`](../src/gobot/editor/node3d_editor.cpp): add AABB early-out, multi-surface `ArrayMesh` coverage, and `PlaneMesh`/`CapsuleMesh` support to picking; add World/Local gizmo toggle and bounding-box-aware `FocusNode` framing.
- [`src/gobot/editor/imgui/scene_editor_panel.cpp`](../src/gobot/editor/imgui/scene_editor_panel.cpp), [`src/gobot/editor/imgui/resource_panel.cpp`](../src/gobot/editor/imgui/resource_panel.cpp), [`src/gobot/editor/imgui/inspector_panel.cpp`](../src/gobot/editor/imgui/inspector_panel.cpp): fix tree/resource filters hiding matching descendants, fix `ResourcePanel::MoveFile()` actually moving files, wire up the Inspector filter input, and hide or implement no-op placeholder buttons.

### 3.3 Asset Importer Fixes
- [`src/gobot/core/io/resource_format_urdf.cpp`](../src/gobot/core/io/resource_format_urdf.cpp): strip `<!-- ... -->` comments prior to parsing and tighten attribute matching boundaries.
- [`src/gobot/core/io/resource_format_mjcf.cpp`](../src/gobot/core/io/resource_format_mjcf.cpp): stop mutating shared `ResourceCache` `ArrayMesh` materials in place; fix `mjJNT_BALL` mapping (currently mapped to `Planar`).
- [`src/gobot/core/io/resource_format_mesh.cpp`](../src/gobot/core/io/resource_format_mesh.cpp): generate smooth normals only when source meshes lack normals instead of unconditionally dropping authored hard normals.

---

## Phase 4: Defensive Core Hardening, Build Hygiene, and Product-Driven Work (P2–P3)

### 4.1 Defensive Core and Concurrency Hardening
Verify trigger paths and land small defensive fixes where appropriate:
- Delete copy operations on `Object` ([`include/gobot/core/object.hpp`](../include/gobot/core/object.hpp)) and fix `RefCounted` copy constructor delegating to `Object(true)` ([`src/gobot/core/ref_counted.cpp`](../src/gobot/core/ref_counted.cpp)).
- Fix lock scope in `ObjectDB::AddInstance` ([`src/gobot/core/object.cpp`](../src/gobot/core/object.cpp)) and `RID_Alloc::GetOrNull` ([`include/gobot/core/rid_owner.hpp`](../include/gobot/core/rid_owner.hpp)).
- Guard extensionless paths in `GetFileExtension` ([`src/gobot/core/string_utils.cpp`](../src/gobot/core/string_utils.cpp)).
- Move `SceneScriptInstances()` lookup inside the GIL in [`src/gobot/python/python_script_runner.cpp`](../src/gobot/python/python_script_runner.cpp) and preserve captured stdout/stderr on script exceptions.

### 4.2 Build System, Packaging, and Documentation Hygiene
- [`CMakeLists.txt`](../CMakeLists.txt): avoid compiling `GOBOT_PYTHON_BINDING_SOURCES` twice (`gobot_python` and `gobot_editor_runtime`), fix invalid `CMAKE_*_OUTPUT_DIRECTORY` target properties, and check for `xxd` explicitly.
- [`.github/workflows/python-publish.yml`](../.github/workflows/python-publish.yml): restrict heavy multi-Python wheel matrix runs from firing on every push to `master`.
- Sync [`CLAUDE.md`](../CLAUDE.md), [`README.md`](../README.md), [`doc/building.md`](building.md), and `.pyi` stubs with current targets and exports; remove the accidentally tracked empty `.codex` file.

### 4.3 Product-Driven Initiatives (Scheduled Independently)
These are larger feature or refactor projects and should be scoped separately
from correctness/bugfix work:
- **Rendering upgrades**: linear HDR pipeline, prefiltered IBL + BRDF LUT, cascaded/multi-light shadows, GPU instancing, depth-composited 3DGS, Luisa GGX VNDF/MIS and OIDN/OptiX denoising, Vulkan backend.
- **Contact physics and motion planning**: libuipc contact Newton convergence and cross-shard rollback ([`physics_runtime_followup.md`](physics_runtime_followup.md)), SuperDex assembly/collision and compact contact transport ([`superdex_performance_diagnostics.md`](superdex_performance_diagnostics.md)), TOPP-RA replan/non-zero boundary velocity/S-curve support ([`motion_planning_plan.md`](motion_planning_plan.md)), USD textured material (`UsdUVTexture`) and multi-body scene import.
- **Codebase modularization**: split oversized monolithic translation units and header-only `modules/coal/` implementations; consolidate duplicated RL utilities (distributed setup, rotation math, motion loaders) across `locomotion`, `tracking`, `supermimic`, and `motion_amp` as reuse demands warrant.
