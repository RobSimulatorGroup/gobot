// The gobot is a robot simulation platform.
// Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
// SPDX-License-Identifier: Apache-2.0

/**
 * Single authoritative coordinate, quaternion, and collision-primitive conversion boundary.
 *
 * Conventions:
 * - Gobot data layer: SI meters, right-handed Z-up, quaternion [w, x, y, z].
 * - Three.js worldRoot: single rigid right-handed rotation rotation.x = -PI / 2 (+X->+X, +Y->-Z, +Z->+Y).
 * - All link poses, shape local poses, contacts, pads, and cameras live in native Z-up under worldRoot.
 */

import * as THREE from "three";
import type {
  Mat4RowMajor,
  PoseZUp,
  QuatWxyz,
  StagedMeshJson,
  Vec3,
  VizCollisionShape,
} from "../protocol/types.ts";

/** Exact rigid right-handed Z-up (Gobot) -> Y-up (Three.js) basis rotation on worldRoot. */
export const WORLD_ROOT_ROTATION_X = -Math.PI / 2;

export function createWorldRoot(): THREE.Group {
  const root = new THREE.Group();
  root.name = "gobot_world_root_z_up";
  root.rotation.x = WORLD_ROOT_ROTATION_X;
  return root;
}

/** Write a Z-up pose directly to an Object3D in-place (zero allocations). */
export function setPoseZUp(
  target: THREE.Object3D,
  positionM: Vec3,
  quaternionWxyz: QuatWxyz,
): void {
  target.position.set(positionM[0], positionM[1], positionM[2]);
  target.quaternion.set(
    quaternionWxyz[1],
    quaternionWxyz[2],
    quaternionWxyz[3],
    quaternionWxyz[0],
  );
}

/** Apply a Gobot PoseZUp struct directly to an Object3D in-place. */
export function applyPoseZUp(target: THREE.Object3D, pose: PoseZUp): void {
  setPoseZUp(target, pose.position_m, pose.quaternion_wxyz);
}

/** Convert a Gobot Z-up point into Three.js Y-up space in-place. */
export function zUpToThreeYUpPoint(point: Vec3, out: THREE.Vector3): THREE.Vector3 {
  return out.set(point[0], point[2], -point[1]);
}

/** Apply a row-major 4x4 homogeneous matrix (e.g. world_from_camera_gl) in-place under worldRoot. */
export function applyRowMajorMat4InPlace(
  target: THREE.Object3D,
  rowMajor: Mat4RowMajor,
  scratchMatrix: THREE.Matrix4,
  scratchPos: THREE.Vector3,
  scratchQuat: THREE.Quaternion,
  scratchScale: THREE.Vector3,
): void {
  // THREE.Matrix4.set takes row-major arguments directly and stores column-major internally.
  scratchMatrix.set(
    rowMajor[0], rowMajor[1], rowMajor[2], rowMajor[3],
    rowMajor[4], rowMajor[5], rowMajor[6], rowMajor[7],
    rowMajor[8], rowMajor[9], rowMajor[10], rowMajor[11],
    rowMajor[12], rowMajor[13], rowMajor[14], rowMajor[15],
  );
  scratchMatrix.decompose(scratchPos, scratchQuat, scratchScale);
  target.position.copy(scratchPos);
  target.quaternion.copy(scratchQuat);
}

/** Build a Three.js BufferGeometry directly from a verified gobot staged mesh JSON v1 payload. */
export function buildStagedMeshGeometry(mesh: StagedMeshJson): THREE.BufferGeometry {
  const positions = new Float32Array(mesh.vertex_count * 3);
  for (let i = 0; i < mesh.vertex_count; i += 1) {
    const v = mesh.vertices_m[i];
    positions[i * 3] = v[0];
    positions[i * 3 + 1] = v[1];
    positions[i * 3 + 2] = v[2];
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  const indexArray =
    mesh.vertex_count > 65535
      ? new Uint32Array(mesh.indices)
      : new Uint16Array(mesh.indices);
  geometry.setIndex(new THREE.BufferAttribute(indexArray, 1));
  geometry.computeVertexNormals();
  geometry.computeBoundingBox();
  geometry.computeBoundingSphere();
  return geometry;
}

/**
 * Construct collision geometry in Gobot's local Z-up convention, matching
 * `mujoco_scene_compiler.cpp` (`ConfigureShapeGeometry`):
 * - box: full extents (sx, sy, sz)
 * - sphere: radius_m
 * - cylinder: radius_m, full height_m along local +Z
 * - capsule: radius_m, cylindrical segment length height_m along local +Z (tip-to-tip = height_m + 2*radius_m)
 * - plane: local +Z normal
 * - mesh: SHA-256-cached BufferGeometry from verified staged JSON
 */
export function buildCollisionShapeGeometry(
  shape: VizCollisionShape,
  meshPayloads: ReadonlyMap<string, StagedMeshJson>,
  meshGeometryCache: Map<string, THREE.BufferGeometry>,
): { geometry: THREE.BufferGeometry; shared: boolean } {
  switch (shape.type) {
    case "box": {
      const [sx, sy, sz] = shape.box_size_m;
      return {
        geometry: new THREE.BoxGeometry(Math.max(sx, 1e-6), Math.max(sy, 1e-6), Math.max(sz, 1e-6)),
        shared: false,
      };
    }
    case "sphere": {
      return {
        geometry: new THREE.SphereGeometry(Math.max(shape.radius_m, 1e-6), 24, 16),
        shared: false,
      };
    }
    case "cylinder": {
      const geom = new THREE.CylinderGeometry(
        Math.max(shape.radius_m, 1e-6),
        Math.max(shape.radius_m, 1e-6),
        Math.max(shape.height_m, 1e-6),
        24,
      );
      // Three.js cylinder axis is +Y; rotate +PI/2 around X so axis aligns with local +Z.
      geom.rotateX(Math.PI / 2);
      return { geometry: geom, shared: false };
    }
    case "capsule": {
      const geom = new THREE.CapsuleGeometry(
        Math.max(shape.radius_m, 1e-6),
        Math.max(shape.height_m, 0.0),
        10,
        20,
      );
      // Three.js capsule axis is +Y with length = cylindrical segment length; rotate to local +Z.
      geom.rotateX(Math.PI / 2);
      return { geometry: geom, shared: false };
    }
    case "plane": {
      // Three.js PlaneGeometry natively faces local +Z.
      return {
        geometry: new THREE.PlaneGeometry(16.0, 16.0),
        shared: false,
      };
    }
    case "mesh": {
      const cached = meshGeometryCache.get(shape.mesh_sha256);
      if (cached) {
        return { geometry: cached, shared: true };
      }
      const payload = meshPayloads.get(shape.mesh_sha256);
      if (!payload) {
        throw new Error(`Missing verified mesh payload for sha256=${shape.mesh_sha256}`);
      }
      const built = buildStagedMeshGeometry(payload);
      meshGeometryCache.set(shape.mesh_sha256, built);
      return { geometry: built, shared: true };
    }
  }
}
