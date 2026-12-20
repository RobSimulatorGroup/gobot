# Scene Composition, Property Override, and Inspector Roadmap

This document records the architecture decisions and phased implementation plan for evolving Gobot's `.jscn` serialization, scene-instance composition, RTTR property reflection/Inspector workflow, and `SceneTree` lifecycle.

All work preserves the repository ownership and dependency boundaries in [architecture.md](architecture.md) and [`AGENTS.md`](../AGENTS.md).

## Architectural Direction

Gobot will continue evolving along a **Godot-style scene and resource architecture** while selectively adopting **OpenUSD-style non-destructive property override semantics** and keeping high-throughput simulation on **independent compiled runtime paths**.

| Domain | Design Inspiration | Gobot Boundary |
| --- | --- | --- |
| `SceneTree`, `Node`, `Resource` | Godot | Lightweight, readable C++ authoring graph; avoid converting `SceneTree` into an ECS |
| Non-destructive asset composition | OpenUSD | Instance-owned property overrides and explicit authored intent; keep OpenUSD at the import/export boundary rather than as the internal runtime model |
| Inspector & editing workflow | Godot + Unity | RTTR reflection + metadata grouping + command-backed Undo/Redo + `Make Unique` |
| Robotics semantics & physics | MuJoCo + Isaac Sim | Authoring nodes (`Robot3D`, `Link3D`, `Joint3D`) compiled into backend models |
| High-throughput RL & batch simulation | Isaac Lab + MuJoCo Warp | Independent `PhysicsSceneCompiler` → MuJoCo CPU Batch / Warp execution paths |
| Top-level user scripting | Python | Stable engine APIs above C++ services |

## Current Baseline and Gaps

### What Is Already Solid
- **Scene I/O reliability**: [`resource_format_scene.cpp`](../src/gobot/core/io/resource_format_scene.cpp) implements transactional staged loading (`Transaction::Stage`/`Commit`), cycle and single-root hierarchy validation (`HasValidHierarchy`), and atomic temp-file + `rename` saves.
- **Node ownership and commands**: [`node.hpp`](../include/gobot/scene/node.hpp) provides `DetachedNodeOwner` for safe undo-held detached nodes, and [`scene_command.cpp`](../src/gobot/scene/scene_command.cpp) implements `ObjectID`-addressed transactional `CompoundSceneCommand`.
- **Headless and high-throughput runtime separation**: [`runtime_scene_owner.cpp`](../src/gobot/main/runtime_scene_owner.cpp) runs headless `SceneTree()` instances with zero singleton or SDL window coupling, and parallel RL execution already bypasses per-frame `SceneTree` traversal through [`physics_scene_compiler.cpp`](../src/gobot/physics/physics_scene_compiler.cpp), [`mujoco_physics_world_robot_batch.cpp`](../src/gobot/physics/backends/mujoco_physics_world_robot_batch.cpp), and [`warp_env.py`](../python/gobot/rl/locomotion/warp_env.py).
- **Resource-based sub-configurations**: Nodes already compose specialized `Resource` objects where appropriate (for example `Joint3D::actuator_config` in [`joint_3d.cpp`](../src/gobot/scene/joint_3d.cpp)).

### Key Gaps to Close
1. **Asset composition and non-destructive overrides**: [`packed_scene.cpp`](../src/gobot/scene/resources/packed_scene.cpp) intentionally stops packing at scene-instance roots (covered by [`test_resource_format_scene.cpp`](../tests/core/io/test_resource_format_scene.cpp)), so descendant properties inside an instanced robot cannot be overridden per world scene. At the same time, all `Storage` properties on the instance root itself are written wholesale even when untouched, silently shadowing later updates to the source asset.
2. **Concrete node coupling in `PackedScene`**: [`packed_scene.cpp`](../src/gobot/scene/resources/packed_scene.cpp) hardcodes restore priorities and special handling for `MeshInstance3D`, `Joint3D`, and `Robot3D`.
3. **Format evolution**: [`resource_format_scene.cpp`](../src/gobot/core/io/resource_format_scene.cpp) strictly rejects any document where `__VERSION__ != FORMAT_VERSION`, with no version migration layer.
4. **Inspector workflow gaps**: [`editor_inspector.cpp`](../src/gobot/editor/property_inspector/editor_inspector.cpp) and [`variant_data_model.cpp`](../src/gobot/editor/property_inspector/variant_data_model.cpp) lack property provenance indicators (Default / Inherited / Authored Override), `Revert` / `Reset`, `Make Unique`, command-backed container editing (`SequenceContainerDataModel`), multi-object editing, and metadata-driven grouping.

---

## Core Design Decisions

### 1. Semantic `NodePath` Addressing (No Persistent Random UUIDs)

Gobot already has the required addressing primitives:
- Relative path generation and resolution: `Node::GetPathTo` and `Node::GetNodeOrNull` in [`node.cpp`](../src/gobot/scene/node.cpp).
- Semantic robot naming: [`resource_format_urdf.cpp`](../src/gobot/core/io/resource_format_urdf.cpp) preserves original joint names, and [`physics_scene_compiler.cpp`](../src/gobot/physics/physics_scene_compiler.cpp) already requires unique joint names within a robot.

Random persistent UUIDs are **explicitly not introduced** as override keys because re-importing updated URDF/MJCF assets would regenerate UUIDs and invalidate existing overrides even when joint names are unchanged, while also degrading `.jscn` human readability and Git diffs.

| Mechanism | Responsibility |
| --- | --- |
| `ObjectID` | Runtime object identity and `SceneCommand` targets |
| Relative `NodePath` | Scene persistence and instance override addressing |
| Robot semantic name (joint/link) | Re-import matching and guided reference repair |
| Persistent random UUID | Not introduced |

**Dangling override policy**: When a source asset restructures its hierarchy (e.g., inserting a fixed joint above a knee) and a stored relative `NodePath` no longer resolves, Gobot **must preserve the unresolved override record and emit a clear warning** (plus Inspector visibility for manual delete/rebind). It must never silently drop the override or heuristically bind it to a different joint.

### 2. Three-State Property Provenance (Not Naive Value Diff)

Simple comparison against class defaults or source values cannot capture author intent or guarantee experiment reproducibility. For example, if a source robot sets `drive_stiffness = 100` and a world scene explicitly authors `100`, updating the source robot later to `120` should not silently alter the authored `100` instance.

Properties distinguish three explicit states:

| Provenance | Meaning |
| --- | --- |
| `Class Default` | C++ class default value |
| `Inherited Value` | Value coming from the referenced source `PackedScene` (including nested source overrides) |
| `Authored Override` | Value explicitly authored on the scene instance in the current scene |

### 3. Instance-Owned Override Storage and Engine API

Overrides are owned by the **scene instance root** rather than storing an authored-property set on every regular `Node`. Regular nodes carry zero extra inheritance state.

```cpp
struct PropertyOverride {
    NodePath target;       // "." for the instance root; relative path for descendants
    std::string property;
    Variant value;
};

struct SceneState::NodeData {
    std::string type;
    std::string name;
    int parent;

    Ref<PackedScene> instance;
    std::vector<PropertyData> properties;       // used by regular nodes
    std::vector<PropertyOverride> overrides;    // used by scene-instance nodes
};
```

Because properties can be modified by Inspector edits, `SceneCommand`, C++ code, Python scripts, scene loading, and Play Mode physics sync—and because [`variant_data_model.cpp`](../src/gobot/editor/property_inspector/variant_data_model.cpp) currently short-circuits equal-value writes—override management must live in an explicit engine-level API shared by Inspector, `SceneCommand`, C++, and Python:

```cpp
SetPropertyOverride(target, property, value);
ClearPropertyOverride(target, property);
HasPropertyOverride(target, property);
GetInheritedProperty(target, property);
```

Undo/Redo commands must record and restore **both** the property value and whether the override entry existed before the command.

**Critical implementation invariants**:
1. **Outermost instance ownership (nested instances)**: If `World.jscn` instances `Robot_A (G1.jscn)` which internally instances `Hand (Gripper.jscn)`, editing `Robot_A/arm/Hand/finger_joint` inside `World.jscn` must attach the override to the **outermost** scene instance root under the currently edited scene root (`Robot_A`, with target `arm/Hand/finger_joint`)—never to the inner `Hand` node, because `PackedScene::Pack` stops recursion at `Robot_A`.
2. **Cached inherited-value lookup**: `GetInheritedProperty(target, property)` is queried during 60 FPS Inspector rendering and must **not** call `PackedScene::Instantiate()` per frame. Resolve inherited values from `PackedScene::GetState()` (or a read-only prototype lookup table invalidated when the source `PackedScene` reloads).
3. **Resource dependency scanning**: `ResourceFormatSaverSceneInstance::FindSceneResources` in [`resource_format_scene.cpp`](../src/gobot/core/io/resource_format_scene.cpp) must traverse every `PropertyOverride::value` in addition to `node_data->instance` and `node_data->properties`, so overridden `Ref<Material>` or `Ref<Resource>` values are registered in `__EXT_RESOURCES__` / `__SUB_RESOURCES__`.
4. **Ordered restoration for overrides**: Applying multiple overrides on the same target node (e.g., `Joint3D` limits and `joint_position`) must run through the same per-node property restoration priority and deferred-apply hooks introduced in P0.1, never arbitrary JSON key order.

### 4. Top-Level Node Overrides First; Resource Replacement + `Make Unique`

In the current model ([`physics_scene_compiler.cpp`](../src/gobot/physics/physics_scene_compiler.cpp)):
- Primary joint tuning parameters (`drive_stiffness`, `drive_damping`, `effort_limit`, `gear`, `velocity_limit`) are direct properties on `Joint3D`.
- Actuator dynamics parameters (`command_delay_steps`, `command_deadband`, `command_slew_rate`, `strength_scale`, `motor_velocity_limit`) live in `JointActuatorConfig`.

Therefore, **P1 supports top-level node property overrides plus whole-resource replacement and `Make Unique`**, without implementing arbitrary nested resource sub-property override paths (such as `actuator_config.strength_scale`) in the first pass.

Similarly, we will **not** prematurely split all `Joint3D` fields into separate `Resource` classes just to shrink the Inspector UI; Inspector density will be addressed first via reflection metadata (property groups, collapsible categories, units, ranges, and conditional visibility).

### 5. `.jscn` Format v4 and Conservative v3 Migration

Regular nodes continue using `properties`. Scene-instance nodes record authored overrides under `overrides`, using `"."` for the instance root and relative `NodePath` strings for descendant nodes (resource references keep existing `ExtResource` / `SubResource` encoding):

```json
{
  "type": "Robot3D",
  "name": "Robot_A",
  "parent": 0,
  "instance": {
    "__TYPE__": "ExtResource",
    "__ID__": "1_g1"
  },
  "overrides": {
    ".": {
      "position": [2.0, 0.0, 0.0]
    },
    "pelvis/left_hip/left_knee_joint": {
      "drive_stiffness": 80.0,
      "drive_damping": 4.0
    }
  }
}
```

**v3 → v4 migration policy**: Legacy v3 files cannot distinguish which instance-root properties were intentionally authored versus merely captured on save. Migration must therefore be **conservative**: convert v3 instance-root `properties` into `"."` overrides so existing scenes preserve exact behavior without surprise drift. A separate editor/CLI cleanup action can later strip redundant overrides on demand.

### 6. Runtime Play Mode Expansion Without Mutating Authoring State

[`scene_play_session.cpp`](../src/gobot/editor/scene_play_session.cpp) currently expands instanced scenes for Play Mode via `ScopedExpandedSceneInstances`, which temporarily clears `scene_instance_` on authored nodes, calls `Pack` + `Instantiate`, and restores `scene_instance_`.

Once overrides are owned by scene-instance nodes, mutating `scene_instance_` during cloning becomes fragile. `PackedScene::Pack` should instead take an explicit mode (e.g., `PackMode::Authoring` vs `PackMode::ExpandInstances`), removing `ScopedExpandedSceneInstances` and guaranteeing that Play Mode cloning preserves every applied override without touching authored instance state.

---

## Phased Implementation Plan

| Phase | Scope | Primary Files |
| --- | --- | --- |
| **P0.1** | Decouple `PackedScene` from concrete node types: replace hardcoded `MeshInstance3D` / `Joint3D` / `Robot3D` branches with node serialization hooks / property restore priority metadata; add explicit `PackMode` (`Authoring` / `ExpandInstances`) and retire `ScopedExpandedSceneInstances` | [`packed_scene.cpp`](../src/gobot/scene/resources/packed_scene.cpp), [`node.hpp`](../include/gobot/scene/node.hpp), [`scene_play_session.cpp`](../src/gobot/editor/scene_play_session.cpp) |
| **P0.2** | Introduce a `.jscn` version migration pipeline in the scene loader and build v3 compatibility regression tests | [`resource_format_scene.cpp`](../src/gobot/core/io/resource_format_scene.cpp), [`test_resource_format_scene.cpp`](../tests/core/io/test_resource_format_scene.cpp) |
| **P1.1** | Implement instance-owned `PropertyOverride` storage, outermost-instance resolution, `SetPropertyOverride` / `ClearPropertyOverride` / `HasPropertyOverride` / cached `GetInheritedProperty`, and `FindSceneResources` override traversal | [`packed_scene.cpp`](../src/gobot/scene/resources/packed_scene.cpp), [`node.cpp`](../src/gobot/scene/node.cpp), [`resource_format_scene.cpp`](../src/gobot/core/io/resource_format_scene.cpp) |
| **P1.2** | Implement `.jscn` v4 save/load, conservative v3 → v4 migration, ordered per-target override restoration, dangling-override preservation + warnings, and Undo/Redo commands restoring both value and override state | [`resource_format_scene.cpp`](../src/gobot/core/io/resource_format_scene.cpp), [`scene_command.cpp`](../src/gobot/scene/scene_command.cpp), [`variant_data_model.cpp`](../src/gobot/editor/property_inspector/variant_data_model.cpp) |
| **P1.3** | Expand scene instances in `SceneTree` (selectable inherited nodes with Instance/Inherited/Override badges and read-only structure); update Inspector UI for property provenance highlighting (Default / Inherited / Authored Override), `Revert to Source`, `Reset to Default`, resource `Make Unique`, and unresolved/rejected override warning/delete/rebind panel | [`scene_editor_panel.cpp`](../src/gobot/editor/imgui/scene_editor_panel.cpp), [`editor_inspector.cpp`](../src/gobot/editor/property_inspector/editor_inspector.cpp), [`variant_data_model.cpp`](../src/gobot/editor/property_inspector/variant_data_model.cpp) |
| **P1.4** | Add reflection metadata for Inspector groups, units, ranges, and conditional visibility; wire command-backed container editing (`SequenceContainerDataModel` / `AssociativeContainerDataModel`) and multi-object editing | [`editor_inspector.cpp`](../src/gobot/editor/property_inspector/editor_inspector.cpp), [`variant_data_model.cpp`](../src/gobot/editor/property_inspector/variant_data_model.cpp) |
| **P2** | Support local child node additions inside scene instances (e.g., attaching cameras, grippers, sensors), semantic-name-assisted re-import override repair, and explicit `Flatten` / experiment snapshot export | [`packed_scene.cpp`](../src/gobot/scene/resources/packed_scene.cpp), [`edited_scene.cpp`](../src/gobot/editor/edited_scene.cpp) |
| **P3** | Evaluate nested resource field overrides if required by real workflows; remove `SceneTree::s_singleton` dependency for independent multi-scene lifecycles; add `SceneTree` node groups/query indices | [`scene_tree.cpp`](../src/gobot/scene/scene_tree.cpp), [`packed_scene.cpp`](../src/gobot/scene/resources/packed_scene.cpp) |

---

## Core Acceptance Criteria (P1 Gate)

Before P1 is considered complete, automated C++ tests must verify all of the following:

1. **Multi-instance selective inheritance**:
   - Instantiate the same robot `.jscn` three times in a world scene (`Robot_A`, `Robot_B`, `Robot_C`).
   - Override `left_knee_joint.drive_stiffness` to `80` on `Robot_A` and `120` on `Robot_B`; leave `Robot_C` untouched.
   - Save the world scene as `.jscn` v4 and reload it.
   - Modify the source robot `.jscn` (`left_knee_joint.drive_stiffness = 150` and `left_knee_joint.drive_damping = 9`), reload the world scene, and assert:
     - `Robot_A` retains `drive_stiffness = 80` and inherits `drive_damping = 9`;
     - `Robot_B` retains `drive_stiffness = 120` and inherits `drive_damping = 9`;
     - `Robot_C` inherits both `drive_stiffness = 150` and `drive_damping = 9`.
2. **Equal-to-source authored intent**:
   - Explicitly author `drive_stiffness = 100` when the source asset is also `100`, save, update source to `120`, reload, and assert the authored instance stays `100`.
3. **Undo/Redo provenance fidelity**:
   - Setting, modifying, and reverting an override restores both the runtime property value and `HasPropertyOverride(...)` across Undo/Redo.
4. **Resource override serialization**:
   - Overriding a descendant `MeshInstance3D` material or `Joint3D` `actuator_config` round-trips cleanly via `__EXT_RESOURCES__` / `__SUB_RESOURCES__` without mutating sibling instances.
5. **Nested instance ownership**:
   - Overriding a node inside a nested scene instance (`World` → `Robot` → `Gripper`) stores the override on the outermost instance (`Robot`) and round-trips through save/load.
6. **Play Mode fidelity**:
   - Starting and stopping `ScenePlaySession` applies all authored overrides to the runtime clone while leaving the edited scene's instance references and overrides intact.
7. **Dangling override safety and v3 compatibility**:
   - Renaming or reparenting a descendant in the source asset produces a logged warning while preserving the unresolved override data across save/load.
   - Loading existing `.jscn` v3 fixtures migrates conservatively with zero behavioral regression.

---

## P2.1 Architecture: Local Child Additions Inside Scene Instances

P2.1 enables attaching user-authored local children (cameras, sensors, meshes, collision shapes, or local nested scene instances such as grippers) inside an instanced scene without flattening or mutating the source asset.

### 1. Ownership vs Containment (Six-Category Node Behavior Truth Table)

P2.1 separates **inheritance ownership** (which scene instance owns a node's property overrides and locks its structure) from **tree containment** (whether a node sits geometrically underneath an instance root).

A non-serialized runtime counter `Node::inherited_instance_depth_` tracks how many owning ancestor scene instances lie above each node (`0` means non-inherited; `> 0` means inherited from an owning ancestor instance). Instance roots keep their own depth unchanged when bound, while all existing descendants increment by `+1` on bind and decrement by `-1` on unbind (stopping at any child whose depth `<= base_depth`). This preserves inner local boundaries and nested `UnresolvedInstanceAttachment` records across outer bind/unbind transitions so outer binding is fully reversible.

Four orthogonal queries govern all Scene, Command, Inspector, and Editor decisions:
- `Node::FindOwningSceneInstance(node, scene_root)`: returns the instance root that owns overrides for `node` (`node` itself if non-inherited instance root; nearest `inherited_instance_depth_ == 0` ancestor if inherited; `nullptr` for regular nodes and local non-instance children inside an instance).
- `Node::IsInheritedSceneInstanceNode(node, scene_root)`: `owner != nullptr && owner != node`.
- `Node::FindEnclosingSceneInstance(node, scene_root)`: nearest strict ancestor with a valid `scene_instance_`.
- `Node::IsLocalChildInsideSceneInstance(node, scene_root)`: `!IsInheritedSceneInstanceNode(node, scene_root) && FindEnclosingSceneInstance(node, scene_root) != nullptr`.
- `Node::FindOutermostSceneInstance(node, scene_root)` is retained exclusively for two-stage viewport picking.

| Node Category (`World -> Robot[inst] -> wrist[inh] -> ...`) | `GetSceneInstance()` | `inherited_` | `FindOwningSceneInstance` | `IsLocalChildInsideSceneInstance` | Structural Edits (Delete / Rename / Reparent) | Property Edit Channel |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Regular node (`Light`) | Invalid | `false` | `nullptr` | `false` | Allowed | Direct node property |
| Top-level instance root (`Robot`) | `G1.jscn` | `false` | `Robot` | `false` | Allowed | `Robot` `"."` override |
| Inherited descendant (`Robot/wrist`, source-nested `Robot/Hand[inst]/finger`) | Invalid / `Hand.jscn` | `true` | `Robot` | `false` | Blocked | `Robot` relative override |
| Local regular child (`Robot/wrist/RGBCamera`, child `Lens`) | Invalid | `false` | `nullptr` | `true` | Allowed | Direct node property (never `Robot` override) |
| Local nested instance root (`Robot/wrist/Gripper`) | `Gripper.jscn` | `false` | `Gripper` | `true` | Allowed | `Gripper` `"."` override |
| Inherited descendant of local nested instance (`Robot/wrist/Gripper/finger`) | Invalid | `true` | `Gripper` | `false` | Blocked | `Gripper` relative override |

### 2. Unified Scene-Layer Instance Binding

Callers outside `Node` / `PackedScene` (`SceneCommand`, `EditedScene`, Python bindings) must never mutate `inherited_instance_depth_` directly:
- **Bind (`Node::SetSceneInstance(valid_scene)`)**: binds the `PackedScene`, clears the root's own stale overrides/unresolved attachments, and increments `inherited_instance_depth_` across all descendants (while preserving inner nested instances' unresolved attachments and local boundaries).
- **Replace reference (`Node::ReplaceSceneInstancePreservingOverrides(valid_scene)`)**: swaps only the `PackedScene` reference (e.g., on file rename) while preserving existing overrides, unresolved attachments, and the inherited/local split.
- **Unbind (`Node::SetSceneInstance({})`)**: clears the root's own instance metadata and decrements `inherited_instance_depth_` across owned descendants (`depth > base_depth`), stopping at local child roots so outer bind/unbind is strictly reversible and restores inner local children, nested instances, and inner unresolved attachments intact.

### 3. Full-Lifecycle Override Target Isolation

All override write, clear, clear-all, restore, undo/redo, rebind, and shared-resource inspection paths resolve targets strictly through:

```cpp
Node* Node::ResolveOwnedOverrideTarget(const NodePath& target) const;
```

`ResolveOwnedOverrideTarget` rejects any target whose `FindOwningSceneInstance(candidate, this) != this`. If a source asset deletes an inherited node (`wrist/Camera`) and the user attaches a local child with the same name (`wrist/Camera`), existing dangling overrides—including across delete warning + Undo—remain `Unresolved` and can never overwrite the local child.

### 4. `.jscn` v5 Format, Strict `parent_subpath`, and Unresolved Attachments

- `SceneState::NodeData` adds an optional `NodePath parent_subpath` (empty for ordinary parents; `"."` or normalized relative path such as `"pelvis/wrist_link"` when attached inside a scene instance).
- **Consolidated v1 format (post-P2.3)**: During P0–P2 development, `.jscn` / `.jres` temporarily advanced through `v3 → v4 → v5`. After P2.3 stabilized `overrides`, `parent_subpath`, and shared document validation, the final pre-release schema was formally consolidated as **`__VERSION__: 1`** (`kSceneDocumentMinSupportedVersion = kSceneDocumentCurrentVersion = 1`, exposed to Python as `gobot.SCENE_DOCUMENT_VERSION`), omitting `parent_subpath` whenever empty. Runtime loading strictly accepts integer `1` only; development `v3 → v4 → v5` in-memory steps were removed from the loader while preserving the generic `MigrateSceneDocumentWithSteps` pipeline for future post-v1 releases. External pre-v1 (`v3`/`v4`/`v5`) assets can be converted offline via [`tools/migrate_scene_format_to_v1.py`](../tools/migrate_scene_format_to_v1.py).
- **Strict path validation**: `parent_subpath` rejects `".."`, empty segments, absolute paths, and subnames **before** path simplification.
- **Canonical name parity**: `Node::NormalizeSerializedNodeName` is shared by `InheritedPropertyCache::Build` and `PackedScene::Instantiate()` (both ordinary children and local mounts, preserving engine-generated `@Name@N` siblings across `Authoring` and `ExpandInstances`).
- **Unresolved attachments**: When `parent_subpath` fails to resolve (`MissingParent`) or collides with an existing sibling (`NameConflict`), the failed local subtree is **not instantiated**; its `SceneState` slice is preserved on the instance root as an `UnresolvedInstanceAttachment` (semantic lossless preservation across `PackMode::Authoring` saves, excluded from the active tree, `ExpandInstances`, Play Mode, and physics compilation).

### 5. Parse-Before-Instantiate & Strictly Paired Bulk Property Restore

During `PackedScene::Instantiate()`, host instances and their inherited trees are constructed first; `parent_subpath` attachments are validated against the host via `ResolveOwnedOverrideTarget` and sibling name availability **before** instantiating local subtrees. Failed local subtrees are sliced directly from `SceneState` without ever creating nodes or firing `OnSceneInstantiated()`.

Before mounting valid local subtrees, each host instance collects a fixed list of its own inherited subtree nodes and wraps `OnBeforeBulkPropertyRestore()` / `OnAfterBulkPropertyRestore()` in an RAII guard (`ScopedBulkPropertyRestore`, destroyed before node cleanup on any failure exit)—guaranteeing strict 1:1 Before/After pairing across both success and error paths. All `OnSceneInstantiated()` callbacks for validated local children are deferred until after the entire hierarchy is mounted and bulk-restored so local nodes always observe their actual parent.

### 6. Physics Compilation Boundary for Local Attachments

| Local Attachment Type | P2.1 Support Scope |
| --- | --- |
| `Camera3D` | Fully supported |
| `Sensor3D` | Fully supported (verified owning link attachment) |
| `MeshInstance3D` | Fully supported |
| `CollisionShape3D` | Supported (verified owning link collision attachment) |
| Independent `Robot3D` gripper instance | Supported for scene composition, hierarchy follow in authoring/display, and independent `PhysicsRobotSnapshot` compilation (per [`physics_scene_compiler.cpp`](../src/gobot/physics/physics_scene_compiler.cpp)) |
| Rigid dynamic coupling between two separate `Robot3D`s | Out of scope for P2.1; deferred to an explicit robot-to-robot joint/assembly mechanism |

### 7. Implementation Milestones

- [x] **P2.1a-1**: Ownership model, six-category truth table doc, unified instance binding, full-lifecycle `ResolveOwnedOverrideTarget` isolation & regression tests.
- [x] **P2.1a-2**: `.jscn` v5 format (uniform v5 write with v3/v4 in-memory migration), strict `parent_subpath` validation & v4→v5 migration, `UnresolvedInstanceAttachment` slicing, `InheritedPropertyCache` path reservation & nested scene tests.
- [x] **P2.1a-3**: Parse-before-instantiate lifecycle, strictly paired bulk property restore, Motion-mode zero double-offset, Play `ExpandInstances`, and physics compilation boundary tests.
- [x] **P2.1a-4**: Reversible multi-layer `inherited_instance_depth_` ownership, unified `NormalizeSerializedNodeName` cache/tree parity and `@` generated name preservation, RAII bulk restore guard, parented `OnSceneInstantiated()` timing, legacy unnamed migration, and `InstantiationContext` decomposition.
- [x] **P2.1b**: Foundation P2.1a boundary fixes (deferred nested-instance callbacks, unified sibling cache naming, legacy v4 colliding direct-child migration, transitive scene-cycle guard in Editor/Python/Saver), `SceneCommand` local child editing & atomic `DeleteUnresolvedAttachmentCommand` / `ReattachUnresolvedAttachmentCommand`, Editor SceneTree/Inspector/Viewport updates with deferred drop execution & shared-resource lock, and edit-mode Python composition/recovery bindings.

---

## P2.2 Architecture: Explicit `Flatten` and Non-Destructive Flattened Snapshot Export

P2.2 introduces two complementary workflows for turning instanced scenes into standalone authoring data or reproducible experiment snapshots while keeping source assets and shared resources safe.

### 1. Shared Non-Destructive Flattened Snapshot Export (`ExportFlattenedSnapshot`)

- **Unified Scene-layer service**: `PackedScene::ExportFlattenedSnapshot(Node* root, const std::string& path, FlattenedExportReport* out_report)` is shared by `EditedScene::ExportFlattenedSnapshot`, `Editor::ExportFlattenedSnapshot`, and Python `gobot.save_scene(root, path, flatten=True)`.
- **Full recursive expansion**: packs with `PackedScene::PackMode::ExpandInstances`, expanding top-level instances, inherited nested instances, and locally mounted nested instances into inline `__NODES__` with zero `instance`, `parent_subpath`, or `overrides` fields and zero `PackedScene` entries in `__EXT_RESOURCES__`. Built-in sub-resources are embedded in `__SUB_RESOURCES__`, while external non-scene asset files (`.ply`, `.png`, `.py`, `.jres`) remain `__EXT_RESOURCES__`.
- **Zero in-memory mutation**:
  - `ResourceFormatSaverSceneInstance::Save()` assigns per-document `__ID__` strings in a local table without mutating live `Resource::unique_id_` or `revision_`, and `ExportFlattenedSnapshot` saves with `ResourceSaverFlags::None`.
  - Python `save_scene(..., flatten=True)` skips `ExternalizeLargeSceneMeshes` so live built-in meshes (>1 MiB) never incur path/revision mutations or unexpected `.meshes/` sidecars.
- **Diagnostics and overwrite protection**:
  - `FlattenedExportReport` counts expanded instances plus excluded `Unresolved`/`Rejected` overrides and `UnresolvedInstanceAttachment` records, logging `LOG_WARN` and showing an Editor summary notice when non-active records are excluded.
  - `Editor::ExportFlattenedSnapshot` (and `File > Export Flattened Snapshot...`) is disabled during Play Mode, leaves `current_scene_path_`, `scene_dirty_`, and undo history unchanged, and refuses to overwrite the currently open authored scene or any recursively referenced source `.jscn` across the union of (a) the open scene file's latest on-disk dependencies, (b) active scene-tree instances and unresolved attachments, and (c) undo/redo-retained scenes (`PackedScene::CollectReferencedScenePaths`), while permitting overwriting independent snapshot files.

### 2. In-Place Undoable `FlattenSceneInstanceCommand`

- **Exact ownership boundary**: `Node::CanFlattenSceneInstance` allows flattening top-level instance roots (including an instanced scene root) and locally mounted nested instance roots (`inherited_instance_depth_ == 0`), while rejecting inherited nested instances (`inherited_instance_depth_ > 0`) so override ownership stays unambiguous.
- **Selective recursive flatten**: flattening traverses only owned inherited descendants (`child->inherited_instance_depth_ > 0`), clearing `scene_instance_`, `overrides`, `unresolved_attachments`, and resetting `inherited_instance_depth_` to `0` across arbitrary depths of inherited nested instances—while stopping at `depth == 0` so locally mounted ordinary children and locally mounted nested instances remain intact.
- **Zero `ObjectID` churn & topology-validated Undo/Redo**: `FlattenSceneInstanceCommand` snapshots `(node_id, parent_id, node_name, inherited_instance_depth, scene_instance, overrides, unresolved_attachments)` in pre-order. Both `Undo()` and `Redo()` perform full pre-flight validation of node liveness, parent-child topology, inherited names, and sibling order before mutating any node, preserving Motion-mode poses and prior override undo history seamlessly.
- **Deferred UI + warning confirmation**: `SceneEditorPanel` right-click `Flatten Scene Instance` defers execution until after tree traversal (`FlushPendingFlattenAction`) and prompts with exact discard counts from `Node::InspectFlattenSceneInstance` whenever unresolved/rejected overrides or unresolved attachments would be discarded.
- **Shared-resource protection across cache and undo history**: `EditorPropertyResource::InspectResourceSharing` protects built-in sub-resources not only when referenced by sibling instances in the active tree, but also when registered in `ResourceCache` (`Resource::IsCachedInResourceCache()`) OR referenced by any `PackedScene` retained in `SceneCommandStack` (`CollectReferencedPackedScenes`, covering single-instance flatten after `CacheMode::Ignore` load).
- **Python parity**: `gobot.save_scene(root, path, flatten=False)` and edit-mode `Node.flatten_scene_instance()` (backed by `FlattenSceneInstanceCommand`) are exposed with matching `_core.pyi` stubs.

### 3. P2.2 Milestones

- [x] **P2.2-1**: Shared `PackedScene::ExportFlattenedSnapshot` / `FlattenedExportReport` / `CollectReferencedScenePaths`, non-mutating saver sub-resource IDs, `Resource::IsCachedInResourceCache`, `Node` flatten preview/snapshots, `FlattenSceneInstanceCommand` with full topology validation & `SceneCommandStack::CollectReferencedPackedScenes`.
- [x] **P2.2-2**: `EditedScene::Pack()` + `Pack(PackMode)` (preserving RTTR parameterless `pack`), `EditedScene`/`Editor::ExportFlattenedSnapshot` with overwrite guards and warning dialog, `SceneEditorPanel` deferred `Flatten Scene Instance` & confirmation popup, and `InspectResourceSharing` cache + undo-stack shared-resource lock.
- [x] **P2.2-3**: Python `save_scene(..., flatten=False)` (skipping large-mesh externalization on flatten), edit-mode `Node.flatten_scene_instance()`, `_core.pyi` stubs, >1 MiB mesh snapshot & flatten undo/redo smoke tests, and roadmap doc update.
- [x] **P2.2-4 / P2.2-5 / P2.2-6 / P2.2-7 / P2.2-8 / P2.2-9 / P2.2-10 / P2.2-11 / P2.2-12**: Review hardening for CWD-consistent export target resolution, recursive on-disk dependency union (open scene file + active tree + undo/redo history), logical-path 3-color DFS with prefix-preserving symlink pumping detection and fail-closed bounds/error propagation, and a converged shared document validation layer (`ValidateSceneDocument` / `ValidateMigratedSceneDocument` / `PackedScene::ValidateSerializedDocumentForSave`) shared by Loader, Saver, and on-disk dependency scanning — catching existing normal cycles, missing direct and transitive `.jscn`/`.jres` dependencies, moved/broken symlinks, malformed headers/`__EXT_RESOURCES__`/`__SUB_RESOURCES__`, invalid parent indices/hierarchies/`parent_subpath`/node & sub-resource classes/`MatrixData` dimensions & transform array sizes, incompatible resource reference types across direct external resources, transitive `.jres`/`.jscn` dependencies, diamond cache hits, and sub-resources, read-only properties uniformly rejected across nodes/resources/sub-resources, embedded `SubResource` / `RESOURCE`-kind `PackedScene` rejection with post-save no-cache reload + `Instantiate()` verification, and `CacheMode::Replace` transaction-staged `PackedScene` inspection (including transitive nested instances) preserving cache identity and rollback semantics, while preserving unsaved in-memory root scenes, finite nested `..` directory aliases, standalone Python scene flatten isolation, and case-insensitive `.jscn` save/dialog handling.

---

## P2.3 Architecture: Guided Override & Attachment Mount Repair

P2.3 adds a Scene-layer, edit-mode guided repair service ([`scene_override_repair.hpp`](../include/gobot/scene/scene_override_repair.hpp) / [`scene_override_repair.cpp`](../src/gobot/scene/scene_override_repair.cpp)) that inspects dangling `PropertyOverride` and `UnresolvedInstanceAttachment` records after a source asset re-import restructures its hierarchy, produces conservative confidence-ranked suggestions, and executes only explicitly approved safe repairs under strict value-fidelity and rollback guarantees.

### 1. Design Principles & Non-Goals

- **Explicit action only (never auto-apply on load)**: scene loading continues to preserve every unresolved/rejected override and unresolved attachment non-destructively. Repairs run only on explicit user confirmation (Inspector) or explicit C++/Python API call in edit mode (rejected in Play Mode).
- **Prefer preserving a warning over mis-binding**: when identity cannot be proved structurally, downgrade to `Medium` / `Low` / `Blocked` for manual confirmation rather than risking applying a joint limit, pose, or sensor mount to the wrong limb.
- **No `Node::semantic_label` pollution and no format bump**: [`scene_render_items.cpp`](../src/gobot/rendering/scene_render_items.cpp) inherits `Node::semantic_label` down subtrees for `RenderProduct` semantic segmentation masks. URDF/MJCF importers **must not** auto-write link/joint/geom names into `semantic_label`. User-authored `semantic_label` values and `@<base>@<digits>` unwrapped base names are supported strictly as `Medium` manual suggestions. No new `.jscn` schema version or `source_name` field is added in P2.3; full automatic cross-rename identity repair is deferred to a future stable source-identity design.
- **Strict ownership boundary**: repair planning applies only to owning scene instance roots (`GetSceneInstance().IsValid() && !IsInheritedSceneInstanceNode(root)`). Candidate targets are strictly owned descendants (`FindOwningSceneInstance(cand, root) == root && cand != root`), excluding `'.'`, local children, local nested instances, and inherited nested instances.

### 2. Unresolved Cause Classification (Derived Dynamically)

Without changing `.jscn`, planning classifies every non-`Applied` override dynamically against the live instance tree:

| Record Kind | Derived Cause (`UnresolvedOverrideCause` / `UnresolvedAttachmentReason`) | Eligible for Path Matching / Batch Safe Repair |
| --- | --- | :---: |
| Override (`Unresolved`, target node missing or not owned) | `MissingTarget` | ✅ Eligible |
| Override (`Unresolved`, owned target exists, property missing) | `MissingProperty` | ❌ Manual only |
| Override (`Unresolved`, owned target exists, property read-only) | `ReadOnlyProperty` | ❌ Manual only |
| Override (`Unresolved`, owned target exists, non-`Storage` or `!instance_overridable`) | `NotOverridable` | ❌ Manual only |
| Override (`Rejected`, or value validation fails on existing target) | `RejectedValue` | ❌ Manual only |
| Attachment (`MissingParent`) | `MissingParent` | ✅ Eligible |
| Attachment (`NameConflict`) | `NameConflict` | ❌ Manual only (never auto-renamed) |

### 3. Frozen v1 Confidence & Path Matching Rules

Uniqueness is always computed over the **full structural/value-compatible candidate denominator BEFORE applying transient Motion-mode edit locks** (`CanEditProperty` / `CanEditChildren`), so a locked true target can never vanish and make an unrelated unlocked sibling appear falsely unique. If a winning tier has `>= 2` candidates, matching stops immediately (`AmbiguousTie`) without falling through.

| Matching Rule (`RepairMatchReason`) | Condition | Confidence | Auto-Apply in `safe_actions` |
| --- | --- | :---: | :---: |
| `UniqueAncestorPreservingPath` | `old_segs.size() >= 2`, exact leaf match, every segment of `old_segs` appears in `cand_segs` in order (e.g., `Base/Arm/Wrist -> Base/Arm/FixedJoint/Wrist`, `Arm/Wrist -> Chassis/Arm/Wrist`), unique across denominator, and **no segment in `old_segs` is an auto-generated `@<base>@<digits>` / `@<base>@legacy_<digits>` name** | **High** | ✅ (if unblocked) |
| `AutoGeneratedNamePathMatch` | Same ancestor-preserving path match (including exact-name matches such as `Arm/@Sensor@2 -> Arm/FixedJoint/@Sensor@2`), when any segment in `old_segs` is an auto-generated `@...` name | **Medium** | ❌ Manual only |
| `UniquePathSuffix` | Pure ancestor prefix removal with trailing suffix `k >= 2` and no extra unmatched prefix on `cand_segs` (e.g., `Chassis/Arm/Wrist -> Arm/Wrist`, `LeftArm/Hand/Wrist -> Hand/Wrist`) | **Medium** | ❌ Manual only |
| `PathSuffixAncestorConflict` | Trailing suffix `k >= 2` where both old and candidate have unmatched ancestor prefixes (e.g., `LeftArm/Hand/Wrist -> RightArm/Hand/Wrist`) | **Medium** | ❌ Manual only |
| `UniqueLeafName` | Exact leaf name match (e.g., `LeftArm/Wrist -> RightArm/Wrist`, single-segment `Wrist -> Arm/Wrist`) | **Medium** | ❌ Manual only |
| `UniqueBaseName` | Unwrapped `@<base>@<digits>` logical base name match (at least one side uses `@...@N`) | **Medium** | ❌ Manual only |
| `UniqueSemanticLabel` | Unique non-empty user-authored `Node::semantic_label == old_leaf` across all owned descendants | **Medium** | ❌ Manual only |
| `CompatibleFallback` | Any other structurally/value compatible candidate | **Low** | ❌ Manual only |
| Blocked (`AmbiguousTie`, `TargetSlotOccupied`, `TargetEditLocked`, `BatchTargetCollision`, `ValueWouldChange`, `DependentPropertyConflict`, `RejectedOverride`, `TargetPropertyIncompatible`, `AttachmentNameConflict`, `InvalidSourceOrTarget`) | Any safety gate violated | — | ❌ Blocked |

### 4. Value Fidelity & Cross-Node Verification

1. **Planning-stage single-node shadow simulation (fixed-point pre-screen)**:
   - Tentative `safe_actions` are grouped by target node and simulated on a temporary detached same-class shadow `Node` copying only the touched properties and their transitive `PropertyInfo::depends_on` / `CollectDependentProperties` closure (avoiding unrelated mesh/material cloning).
   - If a property's final post-validation/post-setter value differs from its original override value (`!Node::ArePropertyValuesEquivalent`), it is demoted with `ValueWouldChange` and records both `original_value` and `expected_effective_value` for manual UI display.
   - If modifying a property (e.g., `Joint3D` `lower_limit`/`upper_limit`/`joint_type`, `SpotLight3D` `outer_angle`) alters the effective value of any other existing `Applied` override on that target node, it is blocked with `DependentPropertyConflict`.
   - Whenever an item is demoted out of the tentative safe set, that target node's simulation re-runs to a fixed point so interdependent batch items (e.g., widening `upper_limit` together with `joint_position`) are evaluated accurately against the final batch subset.
   - **Conservative cross-node Motion coupling gate**: combinations that cannot be accurately predicted by independent single-node shadow clones—specifically changing `Robot3D.mode` together with descendant `Joint3D` kinematics or `Joint3D` direct-child assembly transforms, or changing a `Joint3D` kinematics property together with its direct `Node3D` child's assembly transform while the owning `Robot3D` is in (or entering) `Motion` mode—are conservatively demoted with `DependentPropertyConflict`.
2. **Execution-stage real-scene final-state verification (after Stage C, before Stage D)**:
   - After applying all phases on the live scene tree and **before** dispatching `OnSceneInstantiated()`, the batch command verifies on the real scene that:
     - Every repaired override exists as `Applied` with stored value equivalent to its original value.
     - Every repaired override and every existing `Applied` override on touched target nodes (plus descendant `Joint3D`s when a `Robot3D.mode` changed) matches its live **authoring/serialized** value read via `ResolveSerializedProperty()` (distinguishing assembly transforms from Motion display transforms so valid Motion poses do not false-positive).
     - Affected `Joint3D` `motion_reference_position` values remain finite and consistent, and every reattached local subtree remains mounted under its exact parent and name.
   - Any mismatch triggers a full Stage C rollback with zero `OnSceneInstantiated()` callbacks dispatched.

### 5. Dedicated Transactional Execution & Staleness Boundaries

- **Dedicated command (`ApplyOverrideRepairPlanCommand`)**: replaces naive `CompoundSceneCommand` composition so attachment `OnSceneInstantiated()` callbacks are deferred until the entire batch succeeds.
  - **Stage A (Zero-mutation pre-check & staging)**: re-validates plan freshness (`StalePlan`), instantiates all attachment subtrees via `PackedScene::InstantiateDeferred()`, and checks hierarchy/cycle/`CanEditChildren` preconditions. Any failure destroys staged subtrees with zero scene mutations and zero `OnSceneInstantiated()` calls.
  - **Stage B (Pre-state snapshot)**: captures exact `PropertyOverride` and `UnresolvedInstanceAttachment` vectors (preserving order & IDs), plus per-target authoring property values and `NodePropertyUndoState` snapshots (accounting for `Joint3D::RestorePropertyUndoState` skipping `joint_position`/`initial_position` on instance-owned nodes).
  - **Stage C (3-phase apply + real-scene final-state check)**: Phase 1 mount staged attachments → Phase 2 non-deferred overrides sorted by `(restore_priority, target, property)` → Phase 3 deferred overrides (`Robot3D.mode` before `Joint3D.joint_position`) → real-scene final-state check. On any failure, rolls back in strict reverse order (restoring overrides via `ClearPropertyOverride` / `RestorePropertyOverrideRecord`, restoring undo states, detaching/deleting newly mounted subtrees, and restoring unresolved attachments in original order). Explicitly distinguishes `FailedRolledBack` (`DidLastFailureMutateScene() == false`) from `FailedPartialChanges` (`DidLastFailureMutateScene() == true`).
  - **Stage D (Commit)**: dispatches `PackedScene::DispatchSceneInstantiated()` once across all mounted attachments.
  - **Transaction notification boundary**: attaching/detaching nodes in an active `SceneTree` still emits standard `Node::AddChildNoCheck` / `SetTree` tree notifications (`Parented` / `EnterTree` / `ExitTree` / `Unparented`) during Stage C and rollback; the guaranteed rollback invariant is zero `OnSceneInstantiated()` callbacks plus exact restoration of `SceneTree` registration, parent-child links, edit locks, overrides, unresolved attachment ordering, and resource state.
  - **Undo / Redo & zero-history safety**: `Undo()` runs strictly in reverse (Phase 3 → Phase 2 → Phase 1, moving attachments to `DetachedNodeOwner` tombstones) and captures a post-Undo baseline (including recursive detached attachment subtree state, nested resources, nested local instances, and topology); `Redo()` validates instance/attachment fingerprints, exact source override/attachment records, nested resource snapshots, tombstoned attachment subtree snapshots, and target/parent node states against both initial and post-Undo baselines (rejecting stale Redo cleanly with `StalePlan` without mutating the scene or cursor) before resurrecting the exact `ObjectID`s without re-firing `OnSceneInstantiated()`. Execution metrics are returned via `std::shared_ptr<OverrideRepairApplyResult>` so `SetSceneCommandHistoryLimit(0)` never touches a destroyed command pointer. `CollectReferencedPackedScenes()` covers tombstoned attachment subtrees.
- **Plan staleness detection (`StalePlan`)**:
  - `OverrideRepairPlan` captures `instance_id`, recursive `PackedScene` + `SceneState` + internal `Storage` resource fingerprints (covering `NodeData::instance`, `NodeData::properties`, `NodeData::overrides`, nested `Resource`s, `ArrayMesh` surface materials, `Image` hashes, and cycle-safe shared graphs) for both `instance_root->GetSceneInstance()` and every unresolved attachment's `subtree` (detecting in-place `Pack()`, `SetState()`, `CacheMode::Replace`, and in-place resource edits even when pointers or revisions are unchanged), override resource value snapshots, source override/attachment snapshots, target `ObjectID`s, and target state/edit-lock snapshots.
  - Before any write, execution recomputes `BuildOverrideRepairPlan(instance_root)` and compares both the resulting `safe_actions` and captured fingerprints/snapshots; any drift returns `StalePlan` with zero mutations.
  - Inspector caching is strictly a display optimization (force-rebuilt on popup open and on `StalePlan`); Python `apply_safe_override_repairs()` always computes and executes a fresh plan.

### 6. P2.3 Milestones

- [x] **P2.3-1**: Scene-layer read-only candidate collection, frozen v1 confidence/auto-generated-name rules, dynamic `UnresolvedOverrideCause`, fixed-point single-node shadow fidelity & conservative cross-node coupling pre-screen, `OverrideRepairPlan` fingerprints, and read-only C++ unit tests.
- [x] **P2.3-2**: Dedicated `ApplyOverrideRepairPlanCommand`, `StalePlan` in-place resource/state validation, deferred `OnSceneInstantiated()`, real-scene Stage C final-state verification, 3-phase Undo/Redo, failure-injection (including live `SceneTree` & zero-history) tests, and save/no-cache-reload/`Instantiate()` end-to-end tests.
- [x] **P2.3-3**: `EditorInspector` delegation & display cache, confidence-ranked popups & badges, manual `original -> expected` value-change display, batch confirmation modal with `StalePlan` refresh notice, and Editor tests.
- [x] **P2.3-4**: Edit-mode Python APIs (`inspect_override_repair`, `apply_safe_override_repairs`, `rebind_property_override`, `delete_property_override`), `_core.pyi` stubs, Python regression tests, roadmap completion, and full verification.

---

## Format v1 Consolidation (Post-P2.3)

After P2.3 completed the `.jscn` / `.jres` authoring schema (`overrides`, `parent_subpath`, shared document/dependency validation), the development-era format versions (`v3 → v4 → v5`) were consolidated into a single canonical **`__VERSION__: 1`** release baseline:

- **Core format baseline**: `kSceneDocumentMinSupportedVersion = 1` and `kSceneDocumentCurrentVersion = 1` in [`scene_document_migration.hpp`](../include/gobot/core/io/scene_document_migration.hpp), exposed to Python as `gobot.SCENE_DOCUMENT_VERSION` / `gobot.scene.SCENE_DOCUMENT_VERSION`.
- **Strict v1 loading**: `ResourceFormatLoaderScene` strictly rejects missing, non-integer, and non-`1` versions while keeping the generic `MigrateSceneDocumentWithSteps` framework intact for future post-v1 schema upgrades.
- **Offline migration tool**: [`tools/migrate_scene_format_to_v1.py`](../tools/migrate_scene_format_to_v1.py) preserves exact `v3 → v4 → v5 → v1` semantics for converting external pre-v1 user assets on demand.
- **Official release assets & bundled policies**: Release archive hooks upgraded to v2 tags (`g1-supermimic-assets-v2`, `g1-motion-amp-assets-v2`, `g1-track-dance2-v2`) with v1 scenes and refreshed policy digests (weights bit-for-bit unchanged), alongside the bundled `examples/g1_velocity/policies/g1_velocity.onnx` manifest.

---

## P3.1a Architecture: Singleton-Free, Window-Decoupled `SceneTree`

P3.1a removes both the global singleton (`SceneTree::s_singleton` / `SceneTree::GetInstance()`) and all window/SDL/window-event dependencies from `SceneTree`, enabling independent concurrent multi-scene lifecycles and clean preparation for per-tree node groups/query indices in P3.1b:

- **Pure headless `SceneTree`** ([`scene_tree.hpp`](../include/gobot/scene/scene_tree.hpp), [`scene_tree.cpp`](../src/gobot/scene/scene_tree.cpp)): `SceneTree()` constructs a plain `Node` root named `"root"` (`GetRoot()` returns `Node*`), removes `s_singleton`, `GetInstance()`, `bool p_init_window`, `window_close_connection_`, `OnWindowClose()`, and `PullEvent()`, and makes `Initialize()` / `Finalize()` / post-finalize ticks safe and idempotent across arbitrary multi-tree creation and out-of-order destruction.
- **Window lifecycle & presentation in `Main`** ([`main.hpp`](../include/gobot/main/main.hpp), [`main.cpp`](../src/gobot/main/main.cpp), [`os_linux.cpp`](../src/gobot/platform/linux/os_linux.cpp)): `Main` directly owns the desktop `WindowInterface` (`SDLWindow`), polls window events via `Main::PullEvents()`, subscribes `EventType::WindowClose` to forward quit requests to the primary `SceneTree`, presents frames via `s_window->SwapBuffers()` in `Main::Iteration()`, and tears down `SceneTree`/`Editor`/`ImGuiManager` before destroying the GL/SDL window in `Main::Cleanup()`.
- **Decoupled services & dead-code removal**: removed dead `gobot::Window` node (`scene/window.{hpp,cpp}` and global `Window::SetWindowFactory`), removed `RenderServer::Draw()` and `RenderServer`'s includes of `scene_tree.hpp`/`window.hpp`, injected `WindowInterface*` explicitly into `Editor` and `ImGuiManager` (defaulting to `nullptr` for headless tests), migrated `Editor` quit handling to `Node::GetTree()`, and added static boundary guards in [`test_dependency_boundaries.py`](../tests/architecture/test_dependency_boundaries.py) plus multi-tree regression tests in [`test_scene_tree.cpp`](../tests/scene/test_scene_tree.cpp).
- **Milestones**:
  - [x] **P3.1a**: Remove `SceneTree` singleton & window coupling, transfer window ownership/swap to `Main`, inject host window into `Editor`/`ImGuiManager`, add architecture guards & multi-tree lifecycle tests.
  - [x] **P3.1b**: Independent Play runtime `SceneTree`, decoupled `Editor::AdvancePlayPhysics` scheduling, and strict Editor reference/authoring lifecycle isolation.
  - [x] **P3.2**: Per-tree `SceneTree` node groups, concrete-type query indices, `.jscn` v1 persistence/overrides, Inspector Groups UI, SceneTree `group:`/`type:` search, and Python bindings.
  - [x] **P3.3 (Evaluated & Closed — Deferred)**: Evaluated nested resource sub-field overrides (`Joint3D.actuator_config`, `PBRMaterial3D`); closed without implementation (see §P3.3 below for rationale and reopen triggers).

---

## P3.1b Architecture: Independent Play Runtime `SceneTree` & Editor Lifecycle Isolation

P3.1b separates Play Mode execution into an owned runtime `SceneTree` completely independent of the Editor `SceneTree`, decouples fixed-step Play physics from Editor `SceneTree` broadcasts, and hardens Editor reference and authoring-data isolation across all Play lifecycle transitions:

- **Independent runtime `SceneTree` & reentrancy safety (P3.1b-1)** ([`scene_play_session.hpp`](../include/gobot/editor/scene_play_session.hpp), [`scene_play_session.cpp`](../src/gobot/editor/scene_play_session.cpp)): `ScenePlaySession` creates, owns, and destroys its own headless `SceneTree` (`GetRuntimeTree()`) instead of mounting under an Editor-tree holder (`__ScenePlaySessionRuntime`). Runtime clones mount directly at `/root/<SceneName>`, isolating `NodePath` queries from Editor UI and authored nodes, reclaiming detached runtime nodes via `owned_runtime_node_ids_`, and deferring reentrant `Stop()`/`Reset()` calls during script or C++ callbacks until dispatch unwinds.
- **Decoupled single-dispatch Play physics (P3.1b-2)** ([`main.cpp`](../src/gobot/main/main.cpp), [`editor.hpp`](../include/gobot/editor/editor.hpp), [`editor.cpp`](../src/gobot/editor/editor.cpp)): `Main::Iteration()` routes physics directly to `Editor::AdvancePlayPhysics(dt) → SimulationServer::AdvanceRealtime(dt, callback) → Runtime SceneTree::PhysicsProcess + Python _physics_process`, preserving async worker cadence decoupled from render rate and paused `PollWorker()` completion harvesting. `Editor::NotificationCallBack()` no longer handles `NotificationType::PhysicsProcess`, and `Main::Start()` no longer binds `SetPhysicsProcessDriver` onto the Editor `SceneTree`.
- **Editor reference lifecycle & authoring isolation (P3.1b-3)** ([`editor.cpp`](../src/gobot/editor/editor.cpp), [`inspector_panel.cpp`](../src/gobot/editor/imgui/inspector_panel.cpp), [`scene_view_3d_panel.cpp`](../src/gobot/editor/imgui/scene_view_3d_panel.cpp), [`scene_editor_panel.cpp`](../src/gobot/editor/imgui/scene_editor_panel.cpp), [`node3d_editor.cpp`](../src/gobot/editor/node3d_editor.cpp)): `ScenePlaySession` notifies `Editor` via `BeforeRuntimeDestroyCallback` before runtime teardown; `SceneView3DPanel` replaces all raw `Joint3D*`/`Link3D*` interaction pointers with live-validated `ObjectID`s; and `Selection`, `InspectorPanel`, `SceneView3DPanel`, `SceneEditorPanel`, and `MotionPlanningSession` synchronously purge runtime references across `Stop`, `Reset`, start/reset failures, and reentrant stops while preserving authored scene state, dirty status, and Undo/Redo history.
- **Verification & guards**: Covered by [`test_scene_play_session.cpp`](../tests/editor/test_scene_play_session.cpp), [`test_editor_play_and_proxy.cpp`](../tests/editor/test_editor_play_and_proxy.cpp) (reference lifecycle, authoring isolation, 5-round Play/Pause/Step/Reset/Stop stress), [`test_scene_play_session_e2e.cpp`](../tests/editor/test_scene_play_session_e2e.cpp) (independent runtime tree & `ObjectDB` release across `go1`, `async_provider`, `g1_velocity`, `g1_track`, `g1_supermimic`), and static boundary guards in [`test_dependency_boundaries.py`](../tests/architecture/test_dependency_boundaries.py).

---

## P3.2 Architecture: Per-`SceneTree` Node Groups & Type Query Indices

P3.2 adds Godot-style node grouping and O(1)/O(log K + K_sub) subtree-scoped group and type queries with strict per-`SceneTree` ownership, zero global registries, `.jscn` v1 compatibility, full P1/P2 override interoperability, Editor UX, and Python bindings:

- **Per-tree indices & lazy Euler tour (P3.2a)** ([`scene_query_types.hpp`](../include/gobot/scene/scene_query_types.hpp), [`scene_tree.hpp`](../include/gobot/scene/scene_tree.hpp), [`scene_tree.cpp`](../src/gobot/scene/scene_tree.cpp), [`node.hpp`](../include/gobot/scene/node.hpp), [`node.cpp`](../src/gobot/scene/node.cpp)):
  - Every `SceneTree` owns private `groups_` and concrete-type `types_` buckets with swap-and-pop removal (`O(1)` amortized) and lazy iterative Euler-tour intervals `(tree_order_in_, tree_order_out_)` gated by `tree_structure_epoch_`. Group edits never invalidate the tree-wide Euler tour; `MoveChild` bumps `tree_structure_epoch_` in `O(1)`.
  - `Node` lazily allocates `GroupStorage` on first group membership (zero heap cost for groupless nodes) and tracks orthogonal `{persistent, runtime}` flags per group name. Group names are validated against strict RFC 3629 UTF-8 (`<= 256` bytes, non-empty, no leading/trailing ASCII whitespace or control characters).
  - `SceneTree::GetNodesByType(type_name, scope_root, NodeTypeMatchMode)` puts `scope_root` before the strongly typed `NodeTypeMatchMode::{IncludeDerived, ExactOnly}` enum to prevent implicit `Node* -> bool` overload bugs; detached `Node::FindNodesInGroup` / `Node::FindNodesByType` provide identical pre-order DFS semantics.
  - Direct root deletion (`Object::Delete(tree->GetRoot())`) and reentrant `Finalize()` during `ExitTree` share a unified `SceneTree::TeardownRoot()` reentrancy guard. Static boundary guards in [`test_dependency_boundaries.py`](../tests/architecture/test_dependency_boundaries.py) prohibit `static`/`thread_local` registries in `scene_tree.{hpp,cpp}` and `node.{hpp,cpp}`.
- **`.jscn` v1 persistence, instance overrides, and Undo/Redo (P3.2b)** ([`node.cpp`](../src/gobot/scene/node.cpp), [`object.cpp`](../src/gobot/core/object.cpp), [`scene_document_migration.cpp`](../src/gobot/core/io/scene_document_migration.cpp), [`resource_format_scene.cpp`](../src/gobot/core/io/resource_format_scene.cpp), [`packed_scene.cpp`](../src/gobot/scene/resources/packed_scene.cpp), [`scene_command.hpp`](../include/gobot/scene/scene_command.hpp), [`scene_command.cpp`](../src/gobot/scene/scene_command.cpp)):
  - Registered `Node::groups` as a canonicalized (sorted, deduplicated) `Storage`-only reflected property (restore priority `15`, omitted from generic raw array inspector) with `ResolveSerializedProperty` skipping empty groups to keep groupless `.jscn` v1 scenes byte-identical (`__VERSION__` remains `1`).
  - Scene instances inherit persistent groups and use whole-set replacement `PropertyOverride` records (distinguishing absent inherit vs explicit `"groups": []` clear), automatically supporting `Revert to Source`, `FlattenSceneInstanceCommand`, `ExportFlattenedSnapshot`, and `ApplyOverrideRepairPlanCommand`.
  - `Object::Set()` delegates to virtual `ValidatePropertyValue()` so reflective writes propagate validation failures consistently across C++ and Play scripts.
  - Dedicated `ModifyNodeGroupCommand` (`MakeAddNodeToGroupCommand` / `MakeRemoveNodeFromGroupCommand`, `allow_merge = false`) evaluates live persistent groups on first `Do()` and freezes the delegate `SetNodePropertyCommand` snapshot for deterministic Redo, making multi-edit `CompoundSceneCommand` batches on the same node lossless while preserving orthogonal runtime memberships across Undo/Redo/Revert.
- **Editor UI & Python bindings (P3.2c)** ([`editor_inspector.hpp`](../include/gobot/editor/property_inspector/editor_inspector.hpp), [`editor_inspector.cpp`](../src/gobot/editor/property_inspector/editor_inspector.cpp), [`scene_editor_panel.hpp`](../include/gobot/editor/imgui/scene_editor_panel.hpp), [`scene_editor_panel.cpp`](../src/gobot/editor/imgui/scene_editor_panel.cpp), [`python_variant_bridge.cpp`](../src/gobot/python/python_variant_bridge.cpp), [`manual_binding_scene_nodes.cpp`](../src/gobot/python/manual_bindings/manual_binding_scene_nodes.cpp), [`manual_binding_app_context.cpp`](../src/gobot/python/manual_bindings/manual_binding_app_context.cpp), [`_core.pyi`](../python/gobot/_core.pyi)):
  - `EditorInspector` provides a dedicated **Groups** section with persistent chips, read-only `[Runtime]` badges, scene-scoped autocomplete (`scope_root` required; null root returns empty), 3-state provenance (`Default` / `Inherited` / `Override` / `Override (Cleared)`), `Clear`, `Revert`, multi-select `CompoundSceneCommand` edits, and Play Mode read-only enforcement.
  - `SceneEditorPanel` supports `group:<name>` (`g:`) and `type:<TypeName>` (`t:`) search prefixes backed by per-frame `SceneTree` queries strictly scoped to `active_scene_root` (null root returns empty; zero Editor UI leakage).
  - Python exposes `Node` (`groups`, `persistent_groups`, `add_to_group`, `remove_from_group`, `is_in_group`, `find_nodes_in_group`, `find_nodes_by_type`) and `AppContext` (`groups`, `has_group`, `nodes_in_group`, `nodes_by_type`) scoped to `SceneRootForContext`, rejects `str`/`bytes` in `FillSequentialViewFromPython`, and routes `gobot.rl.common.scene_utils.node_names_by_type` through `find_nodes_by_type(..., include_derived=False)`.
- **Verification**: Covered by [`test_scene_tree.cpp`](../tests/scene/test_scene_tree.cpp) (15 tests + 3-topology microbenchmark), [`test_node.cpp`](../tests/scene/test_node.cpp), [`test_scene_command.cpp`](../tests/scene/test_scene_command.cpp), [`test_scene_override_repair.cpp`](../tests/scene/test_scene_override_repair.cpp), [`test_resource_format_scene.cpp`](../tests/core/io/test_resource_format_scene.cpp), [`test_scene_play_session.cpp`](../tests/editor/test_scene_play_session.cpp), [`test_editor_interactions.cpp`](../tests/editor/test_editor_interactions.cpp), and [`test_scene_groups_and_queries.py`](../tests/python/test_scene_groups_and_queries.py).

---

## P3.3 Evaluation & Closure: Nested Resource Sub-Field Overrides (Deferred)

P3.3 evaluated whether to introduce dotted nested resource sub-field overrides (e.g., `material.albedo`, `actuator_config.strength_scale`) on top of Gobot's top-level `PropertyOverride` architecture.

- **Decision**: **Closed without implementation (deferred).** Whole-resource replacement (`.jres` external assets) plus existing `Make Unique` (`Clone(true)`) cover current robotics simulation, RL, and scene authoring workflows cleanly without adding nested override complexity.
- **Audit findings**:
  - **`Joint3D.actuator_config` (`JointActuatorConfig`)**: Holds only 6 scalar fields; all high-frequency joint drive/limit parameters (`drive_stiffness`, `drive_damping`, `effort_limit`, `velocity_limit`, `armature`, `gear`, `friction_loss`, control limits) are already top-level `Joint3D` properties supporting per-field `PropertyOverride`. Current repository example scenes have `0` authored `JointActuatorConfig` overrides, and RL domain randomization operates via runtime `JointControllerGains` / batch APIs rather than `.jscn` sub-field diffs.
  - **`MeshInstance3D.material` (`PBRMaterial3D`)**: External texture references (`Texture2D::ShouldCloneForRuntimeScene() == false`) are **not copied** when clicking `Make Unique`, so `Make Unique` duplicates only lightweight scalar fields while preserving shared `ExtResource` textures and shared-resource read-only protection.
  - **Cost vs. benefit**: Adding nested resource sub-field overrides would require coordinated changes across 7 core subsystems (`.jscn` validation, `PackedScene` implicit copy-on-write synthesis, `InheritedPropertyCache`, `FindSceneResources`, `SceneCommand` Undo/Redo, `ApplyOverrideRepairPlanCommand` shadow validation, and nested 3-state Inspector provenance) solely to preserve live source inheritance for non-overridden sub-fields after a single-field tweak.
- **Reopen triggers**: Reopen P3.3 only if a concrete product requirement emerges for:
  1. OpenUSD / rendering material pipeline upgrades with heavy multi-instance shared materials requiring per-parameter `UsdShade` override import/export; or
  2. Large-scale multi-team robot variant authoring where `JointActuatorConfig` / `SensorNoiseModel` resources must serve as live-propagating baseline assets with partial sub-field inheritance across many scene instances.
