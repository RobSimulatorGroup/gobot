// The gobot is a robot simulation platform.
// Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
// SPDX-License-Identifier: Apache-2.0

/** Strict fail-closed validators for gobot.viz.v1 scenes, frames, and staged mesh JSON payloads. */

import {
  VIZ_PROTOCOL_VERSION,
  type CollisionShapeType,
  type StagedMeshJson,
  type Uint64String,
  type VizCatalog,
  type VizFrame,
  type VizFramesDocument,
  type VizScene,
} from "./types.ts";

const UINT64_MAX = (1n << 64n) - 1n;
const CANONICAL_UINT_RE = /^(?:0|[1-9][0-9]*)$/;
const VALID_SHAPES = new Set<CollisionShapeType>([
  "box",
  "sphere",
  "cylinder",
  "capsule",
  "mesh",
  "plane",
]);
const VALID_DELIVERY_KINDS = new Set(["snapshot", "stream", "command_result", "state_change"]);

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

export function parseUint64String(value: unknown, fieldName: string): bigint {
  if (typeof value !== "string" || !CANONICAL_UINT_RE.test(value)) {
    throw new Error(`${fieldName} must be a canonical decimal uint64 string, got ${String(value)}`);
  }
  const parsed = BigInt(value);
  if (parsed < 0n || parsed > UINT64_MAX) {
    throw new Error(`${fieldName} out of uint64 range: ${value}`);
  }
  return parsed;
}

export function assertUint64String(value: unknown, fieldName: string): Uint64String {
  parseUint64String(value, fieldName);
  return value as Uint64String;
}

function assertFiniteNumber(value: unknown, fieldName: string): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new Error(`${fieldName} must be a finite number`);
  }
  return value;
}

function assertFiniteTuple(value: unknown, length: number, fieldName: string): void {
  if (!Array.isArray(value) || value.length !== length) {
    throw new Error(`${fieldName} must be an array of length ${length}`);
  }
  for (let i = 0; i < length; i += 1) {
    assertFiniteNumber(value[i], `${fieldName}[${i}]`);
  }
}

function assertPose(value: unknown, fieldName: string): void {
  if (!isRecord(value)) {
    throw new Error(`${fieldName} must be an object`);
  }
  assertFiniteTuple(value.position_m, 3, `${fieldName}.position_m`);
  assertFiniteTuple(value.quaternion_wxyz, 4, `${fieldName}.quaternion_wxyz`);
}

function assertCollisionShape(value: unknown, meshHashes: Set<string>, fieldName: string): void {
  if (!isRecord(value)) {
    throw new Error(`${fieldName} must be an object`);
  }
  assertUint64String(value.stable_id, `${fieldName}.stable_id`);
  const type = value.type;
  if (typeof type !== "string" || !VALID_SHAPES.has(type as CollisionShapeType)) {
    throw new Error(`${fieldName}.type unsupported: ${String(type)}`);
  }
  assertPose(value.local_pose, `${fieldName}.local_pose`);
  assertFiniteTuple(value.box_size_m, 3, `${fieldName}.box_size_m`);
  assertFiniteNumber(value.radius_m, `${fieldName}.radius_m`);
  assertFiniteNumber(value.height_m, `${fieldName}.height_m`);
  if (type === "mesh") {
    if (typeof value.mesh_sha256 !== "string" || !meshHashes.has(value.mesh_sha256)) {
      throw new Error(`${fieldName} references unknown mesh_sha256: ${String(value.mesh_sha256)}`);
    }
  }
}

export function validateVizScene(raw: unknown): VizScene {
  if (!isRecord(raw)) {
    throw new Error("viz_scene must be a JSON object");
  }
  if (raw.protocol_version !== VIZ_PROTOCOL_VERSION) {
    throw new Error(`Unsupported viz_scene protocol_version: ${String(raw.protocol_version)}`);
  }
  if (typeof raw.bundle_digest !== "string" || raw.bundle_digest.length === 0) {
    throw new Error("viz_scene missing bundle_digest");
  }
  if (!isRecord(raw.conventions)) {
    throw new Error("viz_scene missing conventions");
  }
  if (raw.conventions.uint64_encoding !== "decimal_string") {
    throw new Error("viz_scene must enforce uint64_encoding == 'decimal_string'");
  }
  if (raw.conventions.authoritative_display_pose_source !== "runtime_observation") {
    throw new Error("viz_scene must enforce authoritative_display_pose_source == 'runtime_observation'");
  }
  if (!Array.isArray(raw.mesh_assets) || !Array.isArray(raw.robots)) {
    throw new Error("viz_scene missing mesh_assets or robots arrays");
  }

  const meshHashes = new Set<string>();
  for (let i = 0; i < raw.mesh_assets.length; i += 1) {
    const m = raw.mesh_assets[i];
    if (!isRecord(m) || typeof m.sha256 !== "string" || typeof m.relpath !== "string") {
      throw new Error(`mesh_assets[${i}] invalid`);
    }
    meshHashes.add(m.sha256);
  }

  const seenLinkIndices = new Set<number>();
  for (let rIdx = 0; rIdx < raw.robots.length; rIdx += 1) {
    const robot = raw.robots[rIdx];
    if (!isRecord(robot) || !Array.isArray(robot.links) || !Array.isArray(robot.joints) || !Array.isArray(robot.attachment_pads)) {
      throw new Error(`robots[${rIdx}] invalid`);
    }
    assertUint64String(robot.stable_id, `robots[${rIdx}].stable_id`);
    for (let lIdx = 0; lIdx < robot.links.length; lIdx += 1) {
      const link = robot.links[lIdx];
      if (!isRecord(link) || typeof link.link_index !== "number" || !Array.isArray(link.collision_shapes)) {
        throw new Error(`robots[${rIdx}].links[${lIdx}] invalid`);
      }
      if (seenLinkIndices.has(link.link_index)) {
        throw new Error(`Duplicate link_index ${link.link_index}`);
      }
      seenLinkIndices.add(link.link_index);
      assertUint64String(link.stable_id, `robots[${rIdx}].links[${lIdx}].stable_id`);
      for (let sIdx = 0; sIdx < link.collision_shapes.length; sIdx += 1) {
        assertCollisionShape(
          link.collision_shapes[sIdx],
          meshHashes,
          `robots[${rIdx}].links[${lIdx}].collision_shapes[${sIdx}]`,
        );
      }
    }
    for (let jIdx = 0; jIdx < robot.joints.length; jIdx += 1) {
      const joint = robot.joints[jIdx];
      if (!isRecord(joint)) {
        throw new Error(`robots[${rIdx}].joints[${jIdx}] invalid`);
      }
      assertUint64String(joint.stable_id, `robots[${rIdx}].joints[${jIdx}].stable_id`);
    }
    for (let pIdx = 0; pIdx < robot.attachment_pads.length; pIdx += 1) {
      const pad = robot.attachment_pads[pIdx];
      if (!isRecord(pad)) {
        throw new Error(`robots[${rIdx}].attachment_pads[${pIdx}] invalid`);
      }
      assertUint64String(pad.stable_id, `robots[${rIdx}].attachment_pads[${pIdx}].stable_id`);
      assertPose(pad.local_pose, `robots[${rIdx}].attachment_pads[${pIdx}].local_pose`);
    }
  }

  if (Array.isArray(raw.static_shapes)) {
    for (let i = 0; i < raw.static_shapes.length; i += 1) {
      assertCollisionShape(raw.static_shapes[i], meshHashes, `static_shapes[${i}]`);
    }
  }
  if (Array.isArray(raw.cameras)) {
    for (let i = 0; i < raw.cameras.length; i += 1) {
      const cam = raw.cameras[i];
      if (!isRecord(cam) || !isRecord(cam.extrinsics)) {
        throw new Error(`cameras[${i}] invalid`);
      }
      assertUint64String(cam.stable_id, `cameras[${i}].stable_id`);
      assertFiniteTuple(cam.extrinsics.world_from_camera_gl, 16, `cameras[${i}].extrinsics.world_from_camera_gl`);
    }
  }
  return raw as unknown as VizScene;
}

export function validateVizFrame(raw: unknown, scene: VizScene): VizFrame {
  if (!isRecord(raw)) {
    throw new Error("viz_frame must be a JSON object");
  }
  if (raw.protocol_version !== VIZ_PROTOCOL_VERSION || raw.type !== "viz_frame") {
    throw new Error(`Invalid viz_frame header: type=${String(raw.type)}, version=${String(raw.protocol_version)}`);
  }
  if (raw.bundle_digest !== scene.bundle_digest) {
    throw new Error(`viz_frame bundle_digest mismatch: ${String(raw.bundle_digest)} != ${scene.bundle_digest}`);
  }
  assertUint64String(raw.state_epoch, "frame.state_epoch");
  assertUint64String(raw.frame_seq, "frame.frame_seq");
  assertUint64String(raw.episode, "frame.episode");
  assertUint64String(raw.tick, "frame.tick");
  assertUint64String(raw.host_monotonic_ns, "frame.host_monotonic_ns");
  assertFiniteNumber(raw.sim_time_s, "frame.sim_time_s");
  assertFiniteNumber(raw.fixed_time_step_s, "frame.fixed_time_step_s");
  if (typeof raw.delivery_kind !== "string" || !VALID_DELIVERY_KINDS.has(raw.delivery_kind)) {
    throw new Error(`Invalid frame.delivery_kind: ${String(raw.delivery_kind)}`);
  }

  const expectedLinks = scene.robots.reduce((acc, r) => acc + r.links.length, 0);
  const expectedJoints = scene.robots.reduce((acc, r) => acc + r.joints.length, 0);
  const expectedPads = scene.robots.reduce((acc, r) => acc + r.attachment_pads.length, 0);

  if (!Array.isArray(raw.links) || raw.links.length !== expectedLinks) {
    throw new Error(`Frame link count mismatch: expected ${expectedLinks}`);
  }
  if (!Array.isArray(raw.joints) || raw.joints.length !== expectedJoints) {
    throw new Error(`Frame joint count mismatch: expected ${expectedJoints}`);
  }
  if (!Array.isArray(raw.contacts)) {
    throw new Error("Frame missing contacts array");
  }
  if (!Array.isArray(raw.attachment_pads) || raw.attachment_pads.length !== expectedPads) {
    throw new Error(`Frame attachment_pad count mismatch: expected ${expectedPads}`);
  }

  for (let i = 0; i < raw.links.length; i += 1) {
    const l = raw.links[i];
    if (!isRecord(l)) throw new Error(`frame.links[${i}] invalid`);
    assertUint64String(l.stable_id, `frame.links[${i}].stable_id`);
    assertFiniteTuple(l.position_m, 3, `frame.links[${i}].position_m`);
    assertFiniteTuple(l.quaternion_wxyz, 4, `frame.links[${i}].quaternion_wxyz`);
  }
  for (let i = 0; i < raw.joints.length; i += 1) {
    const j = raw.joints[i];
    if (!isRecord(j)) throw new Error(`frame.joints[${i}] invalid`);
    assertUint64String(j.stable_id, `frame.joints[${i}].stable_id`);
    assertFiniteNumber(j.position, `frame.joints[${i}].position`);
  }
  for (let i = 0; i < raw.contacts.length; i += 1) {
    const c = raw.contacts[i];
    if (!isRecord(c)) throw new Error(`frame.contacts[${i}] invalid`);
    assertUint64String(c.shape_stable_id, `frame.contacts[${i}].shape_stable_id`);
    assertUint64String(c.other_shape_stable_id, `frame.contacts[${i}].other_shape_stable_id`);
    assertFiniteTuple(c.position_m, 3, `frame.contacts[${i}].position_m`);
    assertFiniteTuple(c.normal, 3, `frame.contacts[${i}].normal`);
    assertFiniteTuple(c.force_n, 3, `frame.contacts[${i}].force_n`);
    assertFiniteNumber(c.normal_force_n, `frame.contacts[${i}].normal_force_n`);
  }
  for (let i = 0; i < raw.attachment_pads.length; i += 1) {
    const p = raw.attachment_pads[i];
    if (!isRecord(p) || !isRecord(p.wrench) || !isRecord(p.overload)) {
      throw new Error(`frame.attachment_pads[${i}] invalid`);
    }
    assertUint64String(p.stable_id, `frame.attachment_pads[${i}].stable_id`);
    for (const metric of [
      "normal_tension_n",
      "tangential_shear_n",
      "total_force_n",
      "peel_moment_nm",
      "twist_moment_nm",
      "total_torque_nm",
    ]) {
      assertFiniteNumber(p.wrench[metric], `frame.attachment_pads[${i}].wrench.${metric}`);
    }
    assertUint64String(p.overload.overload_break_count, `frame.attachment_pads[${i}].overload.overload_break_count`);
  }

  return raw as unknown as VizFrame;
}

export function validateVizFramesDocument(raw: unknown, scene: VizScene): VizFramesDocument {
  if (!isRecord(raw) || raw.protocol_version !== VIZ_PROTOCOL_VERSION || !Array.isArray(raw.frames)) {
    throw new Error("Invalid viz_frames.v1.json document");
  }
  if (raw.bundle_digest !== scene.bundle_digest) {
    throw new Error("viz_frames bundle_digest does not match viz_scene");
  }
  for (let i = 0; i < raw.frames.length; i += 1) {
    validateVizFrame(raw.frames[i], scene);
  }
  return raw as unknown as VizFramesDocument;
}

export function validateStagedMeshJson(raw: unknown): StagedMeshJson {
  if (!isRecord(raw) || raw.schema_version !== 1) {
    throw new Error("Staged mesh JSON must have schema_version == 1");
  }
  if (!Array.isArray(raw.vertices_m) || !Array.isArray(raw.indices)) {
    throw new Error("Staged mesh JSON missing vertices_m or indices");
  }
  const vCount = assertFiniteNumber(raw.vertex_count, "mesh.vertex_count");
  const iCount = assertFiniteNumber(raw.index_count, "mesh.index_count");
  if (raw.vertices_m.length !== vCount || raw.indices.length !== iCount) {
    throw new Error("Staged mesh vertex_count / index_count mismatch");
  }
  if (iCount % 3 !== 0) {
    throw new Error("Staged mesh index_count must be divisible by 3");
  }
  for (let i = 0; i < raw.vertices_m.length; i += 1) {
    assertFiniteTuple(raw.vertices_m[i], 3, `mesh.vertices_m[${i}]`);
  }
  for (let i = 0; i < raw.indices.length; i += 1) {
    const idx = raw.indices[i];
    if (typeof idx !== "number" || !Number.isInteger(idx) || idx < 0 || idx >= vCount) {
      throw new Error(`mesh.indices[${i}] out of bounds: ${String(idx)}`);
    }
  }
  return raw as unknown as StagedMeshJson;
}

export function validateVizCatalog(raw: unknown): VizCatalog {
  if (!isRecord(raw) || raw.protocol_version !== VIZ_PROTOCOL_VERSION || !Array.isArray(raw.samples)) {
    throw new Error("Invalid offline viz catalog JSON");
  }
  return raw as unknown as VizCatalog;
}
