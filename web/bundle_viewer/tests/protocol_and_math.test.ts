// The gobot is a robot simulation platform.
// Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert/strict";
import test from "node:test";
import * as THREE from "three";
import {
  applyPoseZUp,
  buildCollisionShapeGeometry,
  createWorldRoot,
  setPoseZUp,
} from "../src/engine/math.ts";
import {
  VIZ_PROTOCOL_VERSION,
  type StagedMeshJson,
  type VizCollisionShape,
  type VizFrame,
  type VizScene,
} from "../src/protocol/types.ts";
import {
  parseUint64String,
  validateStagedMeshJson,
  validateVizFrame,
  validateVizScene,
} from "../src/protocol/validate.ts";
import { VizStore } from "../src/store/vizStore.ts";

function makeMinimalScene(): VizScene {
  return {
    protocol_version: VIZ_PROTOCOL_VERSION,
    bundle_digest: "a".repeat(64),
    descriptor_sha256: "b".repeat(64),
    compiled_xml_sha256: "c".repeat(64),
    build_real_precision: "f64",
    preview_f32: false,
    conventions: {
      units: "si_metric",
      up_axis: "z",
      quaternion_order: "wxyz",
      uint64_encoding: "decimal_string",
      authoritative_display_pose_source: "runtime_observation",
    },
    physics: {
      gravity_mps2: [0, 0, -9.81],
      fixed_time_step_s: 0.002,
    },
    warnings: [],
    mesh_assets: [
      {
        sha256: "d".repeat(64),
        relpath: `assets/meshes/${"d".repeat(64)}.json`,
        vertex_count: 3,
        index_count: 3,
        bytes: 120,
      },
    ],
    robots: [
      {
        robot_index: 0,
        name: "bot",
        stable_id: "18446744073709551615",
        stable_key: "robot:bot",
        scene_path: "/World/bot",
        standalone_rigid_body: false,
        links: [
          {
            link_index: 0,
            robot_index: 0,
            robot_name: "bot",
            name: "link0",
            stable_id: "1735540000123456789",
            stable_key: "link:bot/link0",
            scene_path: "/World/bot/link0",
            role: "physical",
            authored_assembly_world_pose: {
              position_m: [0, 0, 0],
              quaternion_wxyz: [1, 0, 0, 0],
            },
            inertial: { has_inertial: true, mass_kg: 1.0, com_m: [0, 0, 0] },
            collision_shapes: [
              {
                name: "col_mesh",
                stable_id: "9007199254740993",
                stable_key: "shape:col_mesh",
                scene_path: "/World/bot/link0/col_mesh",
                type: "mesh",
                convex: true,
                disabled: false,
                local_pose: {
                  position_m: [0.1, 0.0, 0.0],
                  quaternion_wxyz: [1, 0, 0, 0],
                },
                box_size_m: [0, 0, 0],
                radius_m: 0,
                height_m: 0,
                mesh_sha256: "d".repeat(64),
                mesh_relpath: `assets/meshes/${"d".repeat(64)}.json`,
                mesh_vertex_count: 3,
                mesh_index_count: 3,
                collision_layer: 1,
                collision_mask: 1,
              },
            ],
          },
        ],
        joints: [],
        attachment_pads: [
          {
            pad_index: 0,
            robot_index: 0,
            robot_name: "bot",
            name: "pad0",
            host_link_name: "link0",
            host_link_index: 0,
            stable_id: "9007199254740999",
            stable_key: "pad:bot/pad0",
            scene_path: "/World/bot/link0/pad0",
            enabled: true,
            mechanism: "vacuum",
            constraint_type: "weld",
            local_pose: { position_m: [0, 0, -0.02], quaternion_wxyz: [1, 0, 0, 0] },
            pad_normal_local: [0, 0, -1],
            pad_radius_m: 0.025,
            contact_point_offsets_m: [[0, 0, 0]],
            overload_limits: {
              max_normal_tension_n: 80,
              max_tangential_shear_n: 40,
              max_total_force_n: 90,
              max_peel_moment_nm: 4,
              max_twist_moment_nm: 4,
              max_total_torque_nm: 6,
              overload_break_time_s: 0.05,
            },
          },
        ],
      },
    ],
    static_shapes: [],
    terrain_boxes: [],
    cameras: [],
  };
}

function makeMinimalFrame(scene: VizScene): VizFrame {
  return {
    type: "viz_frame",
    protocol_version: VIZ_PROTOCOL_VERSION,
    session_id: "test-session",
    bundle_digest: scene.bundle_digest,
    descriptor_sha256: scene.descriptor_sha256,
    compiled_xml_sha256: scene.compiled_xml_sha256,
    state_epoch: "1",
    frame_seq: "0",
    episode: "0",
    tick: "0",
    sim_time_s: 0,
    fixed_time_step_s: 0.002,
    host_monotonic_ns: "1735540000123456789",
    delivery_kind: "snapshot",
    paused: true,
    faulted: false,
    state_valid: true,
    preview_f32: false,
    links: [
      {
        link_index: 0,
        robot_name: "bot",
        name: "link0",
        stable_id: "1735540000123456789",
        position_m: [0.687153, 0, 0],
        quaternion_wxyz: [1, 0, 0, 0],
        linear_velocity_world_mps: [0, 0, 0],
        angular_velocity_world_radps: [0, 0, 0],
      },
    ],
    joints: [],
    contacts: [],
    attachment_pads: [
      {
        pad_index: 0,
        robot_name: "bot",
        pad_name: "pad0",
        host_link_name: "link0",
        stable_id: "9007199254740999",
        stable_key: "pad:bot/pad0",
        mechanism: "vacuum",
        constraint_type: "weld",
        enabled: true,
        attached: true,
        attached_at_time_s: 0.01,
        active_handle: { slot: 0, generation: "1", valid: true },
        attached_body: { robot_name: "cargo", link_name: "box_link", is_world: false },
        wrench: {
          valid: true,
          wrench_validity: "valid",
          invalid_reason: "none",
          constraint_type: "weld",
          measured_time_s: 0.02,
          linear_forces_observable: true,
          rotational_moments_observable: true,
          pad_origin_world: [0, 0, 0],
          pad_normal_world: [0, 0, -1],
          force_world_n: [1, 2, 10],
          torque_world_nm: [0.1, 0.2, 0.3],
          normal_force_signed_n: 10,
          normal_tension_n: 10,
          tangential_shear_n: 2.236,
          total_force_n: 10.247,
          twist_moment_signed_nm: 0.3,
          peel_moment_nm: 0.2236,
          twist_moment_nm: 0.3,
          total_torque_nm: 0.3742,
        },
        overload: {
          status: "nominal",
          overload_elapsed_s: 0,
          overload_break_time_s: 0.05,
          normal_tension_exceeded: false,
          tangential_shear_exceeded: false,
          total_force_exceeded: false,
          peel_moment_exceeded: false,
          twist_moment_exceeded: false,
          total_torque_exceeded: false,
          overload_break_count: "0",
          last_overload_break_time_s: 0,
          observation_fault_active: false,
          observation_fault_reason: "none",
        },
      },
    ],
  };
}

test("lossless uint64 string parsing preserves >2^53 IDs and nanosecond timestamps", () => {
  assert.equal(parseUint64String("0", "id"), 0n);
  assert.equal(parseUint64String("1735540000123456789", "ns"), 1735540000123456789n);
  assert.equal(parseUint64String("18446744073709551615", "max"), 18446744073709551615n);

  // Confirm raw JS Number would lose precision on the exact timestamp above:
  assert.notEqual(BigInt(Number("1735540000123456789")), 1735540000123456789n);

  assert.throws(() => parseUint64String(Number("1735540000123456789"), "ns"));
  assert.throws(() => parseUint64String("18446744073709551616", "overflow"));
  assert.throws(() => parseUint64String("-1", "neg"));
  assert.throws(() => parseUint64String("01", "leading_zero"));
});

test("validateVizScene and validateVizFrame enforce schema, digest, and 6-load pad contract", () => {
  const scene = validateVizScene(makeMinimalScene());
  const frame = validateVizFrame(makeMinimalFrame(scene), scene);
  assert.equal(frame.host_monotonic_ns, "1735540000123456789");
  assert.equal(frame.links[0].stable_id, "1735540000123456789");

  // Reject mismatched bundle_digest
  assert.throws(() => validateVizFrame({ ...frame, bundle_digest: "f".repeat(64) }, scene));
  // Reject JSON number for host_monotonic_ns
  assert.throws(() =>
    validateVizFrame({ ...frame, host_monotonic_ns: Number("1735540000123456789") as unknown as string }, scene),
  );
  // Reject NaN position
  assert.throws(() =>
    validateVizFrame(
      {
        ...frame,
        links: [{ ...frame.links[0], position_m: [Number.NaN, 0, 0] }],
      },
      scene,
    ),
  );
  // Reject missing peel_moment_nm on pad wrench
  assert.throws(() =>
    validateVizFrame(
      {
        ...frame,
        attachment_pads: [
          {
            ...frame.attachment_pads[0],
            wrench: { ...frame.attachment_pads[0].wrench, peel_moment_nm: Number.NaN },
          },
        ],
      },
      scene,
    ),
  );
});

test("Z-up to Y-up root basis and local_pose mounting avoid double transforms", () => {
  const worldRoot = createWorldRoot();
  const linkGroup = new THREE.Group();
  const shapeObj = new THREE.Object3D();

  // Link at (1, 0, 2) rotated +90 deg around Z in Gobot Z-up: quat_wxyz = [cos(45), 0, 0, sin(45)]
  const s = Math.SQRT1_2;
  setPoseZUp(linkGroup, [1, 0, 2], [s, 0, 0, s]);
  // Shape offset +0.5 along link local +X -> in Gobot world Z-up that becomes (1, 0.5, 2)
  applyPoseZUp(shapeObj, { position_m: [0.5, 0, 0], quaternion_wxyz: [1, 0, 0, 0] });

  linkGroup.add(shapeObj);
  worldRoot.add(linkGroup);
  worldRoot.updateMatrixWorld(true);

  const worldPosThree = new THREE.Vector3();
  shapeObj.getWorldPosition(worldPosThree);
  // Z-up (1, 0.5, 2) -> Three.js Y-up (x=1, y=2, z=-0.5)
  assert.ok(Math.abs(worldPosThree.x - 1.0) < 1e-6);
  assert.ok(Math.abs(worldPosThree.y - 2.0) < 1e-6);
  assert.ok(Math.abs(worldPosThree.z - -0.5) < 1e-6);
});

test("all 6 collision shape primitives match MuJoCo compiler dimensions and SHA-256 mesh cache", () => {
  const dummyMesh: StagedMeshJson = validateStagedMeshJson({
    schema_version: 1,
    vertex_count: 3,
    index_count: 3,
    vertices_m: [
      [0, 0, 0],
      [1, 0, 0],
      [0, 1, 0],
    ],
    indices: [0, 1, 2],
  });
  const payloads = new Map<string, StagedMeshJson>([["d".repeat(64), dummyMesh]]);
  const cache = new Map<string, THREE.BufferGeometry>();

  const baseShape: VizCollisionShape = {
    name: "s",
    stable_id: "1",
    stable_key: "s",
    scene_path: "/s",
    type: "box",
    convex: true,
    disabled: false,
    local_pose: { position_m: [0, 0, 0], quaternion_wxyz: [1, 0, 0, 0] },
    box_size_m: [0.4, 0.6, 0.8],
    radius_m: 0.1,
    height_m: 0.5,
    mesh_sha256: "d".repeat(64),
    mesh_relpath: "assets/meshes/d.json",
    mesh_vertex_count: 3,
    mesh_index_count: 3,
    collision_layer: 1,
    collision_mask: 1,
  };

  // Box: full extents (0.4, 0.6, 0.8)
  const box = buildCollisionShapeGeometry({ ...baseShape, type: "box" }, payloads, cache).geometry;
  box.computeBoundingBox();
  const boxSize = new THREE.Vector3();
  box.boundingBox!.getSize(boxSize);
  assert.ok(Math.abs(boxSize.x - 0.4) < 1e-5);
  assert.ok(Math.abs(boxSize.y - 0.6) < 1e-5);
  assert.ok(Math.abs(boxSize.z - 0.8) < 1e-5);
  box.dispose();

  // Cylinder: radius=0.1, full height=0.5 along local Z
  const cyl = buildCollisionShapeGeometry({ ...baseShape, type: "cylinder" }, payloads, cache).geometry;
  cyl.computeBoundingBox();
  const cylSize = new THREE.Vector3();
  cyl.boundingBox!.getSize(cylSize);
  assert.ok(Math.abs(cylSize.x - 0.2) < 1e-4);
  assert.ok(Math.abs(cylSize.y - 0.2) < 1e-4);
  assert.ok(Math.abs(cylSize.z - 0.5) < 1e-4);
  cyl.dispose();

  // Capsule: radius=0.1, cylindrical height=0.5 -> tip-to-tip = 0.7 along local Z
  const cap = buildCollisionShapeGeometry({ ...baseShape, type: "capsule" }, payloads, cache).geometry;
  cap.computeBoundingBox();
  const capSize = new THREE.Vector3();
  cap.boundingBox!.getSize(capSize);
  assert.ok(Math.abs(capSize.z - 0.7) < 1e-4);
  cap.dispose();

  // Sphere: diameter=0.2
  const sph = buildCollisionShapeGeometry({ ...baseShape, type: "sphere" }, payloads, cache).geometry;
  sph.computeBoundingBox();
  const sphSize = new THREE.Vector3();
  sph.boundingBox!.getSize(sphSize);
  assert.ok(Math.abs(sphSize.x - 0.2) < 1e-4);
  sph.dispose();

  // Plane: lies in XY plane (z extent == 0)
  const pln = buildCollisionShapeGeometry({ ...baseShape, type: "plane" }, payloads, cache).geometry;
  pln.computeBoundingBox();
  const plnSize = new THREE.Vector3();
  pln.boundingBox!.getSize(plnSize);
  assert.ok(Math.abs(plnSize.z) < 1e-6);
  pln.dispose();

  // Mesh: SHA-256 deduplication returns exact same cached BufferGeometry reference
  const m1 = buildCollisionShapeGeometry({ ...baseShape, type: "mesh" }, payloads, cache);
  const m2 = buildCollisionShapeGeometry({ ...baseShape, type: "mesh" }, payloads, cache);
  assert.equal(m1.shared, true);
  assert.equal(m1.geometry, m2.geometry);
  assert.equal(cache.size, 1);
  m1.geometry.dispose();
});

test("VizStore throttles continuous stream notifications while keeping discrete updates immediate", () => {
  const scene = validateVizScene(makeMinimalScene());
  const baseFrame = validateVizFrame(makeMinimalFrame(scene), scene);
  const store = new VizStore(100);
  let notifications = 0;
  store.subscribe(() => {
    notifications += 1;
  });

  store.setSample(scene, [baseFrame]);
  assert.equal(notifications, 1);

  // Push 20 continuous stream frames within <1ms: should NOT trigger 20 React renders!
  for (let i = 1; i <= 20; i += 1) {
    store.pushLiveFrame({
      ...baseFrame,
      paused: false,
      delivery_kind: "stream",
      frame_seq: String(i),
      tick: String(i),
    });
  }
  assert.ok(notifications <= 2, `Expected throttled UI notifications <= 2, got ${notifications}`);

  // Discrete pause / command_result notifies immediately
  store.pushLiveFrame({
    ...baseFrame,
    paused: true,
    delivery_kind: "command_result",
    frame_seq: "21",
    tick: "21",
  });
  assert.equal(store.getSnapshot().activeFrame?.tick, "21");
  store.dispose();
});
