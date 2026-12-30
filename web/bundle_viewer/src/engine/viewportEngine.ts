// The gobot is a robot simulation platform.
// Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
// SPDX-License-Identifier: Apache-2.0

/**
 * Imperative Three.js ViewportEngine for gobot.viz.v1 physical scenes.
 *
 * Key invariants:
 * - Zero React dependencies inside the 3D render loop.
 * - `worldRoot.visible` stays `false` until the first valid runtime observation frame is applied
 *   (never displays authored assembly descriptor poses).
 * - Links are mounted flat under `worldRoot` and updated directly from runtime world poses;
 *   collision shapes and attachment pads are mounted once under their link using `local_pose`.
 * - Zero per-frame heap allocations during frame pose updates and render ticks.
 */

import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import type {
  StagedMeshJson,
  VizCameraStatic,
  VizFrame,
  VizLinkStatic,
  VizScene,
} from "../protocol/types.ts";
import {
  applyPoseZUp,
  applyRowMajorMat4InPlace,
  buildCollisionShapeGeometry,
  createWorldRoot,
  setPoseZUp,
} from "./math.ts";

export type CollisionDisplayMode = "solid" | "wireframe" | "hidden";

export interface ViewportLayers {
  readonly collisionMode: CollisionDisplayMode;
  readonly showLinkFrames: boolean;
  readonly showContacts: boolean;
  readonly showContactForces: boolean;
  readonly showAttachmentPads: boolean;
  readonly showCameraGizmos: boolean;
  readonly contactForceScale: number;
}

export interface PickSelection {
  readonly kind: "link" | "static_shape" | "terrain_box" | "attachment_pad";
  readonly linkIndex?: number;
  readonly padIndex?: number;
  readonly shapeStableId?: string;
  readonly label: string;
}

const ROBOT_PALETTE = [
  0x56a8e8,
  0x38bdf8,
  0x34d399,
  0xa78bfa,
  0xfbbf24,
  0xf472b6,
];

const STATIC_COLOR = 0x64748b;
const TERRAIN_COLOR = 0x334155;
const STANDALONE_BODY_COLOR = 0xf59e0b;
const SELECTED_EMISSIVE = 0x1d4ed8;

interface PickUserData {
  selection: PickSelection;
  baseMaterial: THREE.MeshStandardMaterial;
}

interface PadVisual {
  group: THREE.Group;
  discMesh: THREE.Mesh;
  discMat: THREE.MeshStandardMaterial;
  haloMesh: THREE.Mesh;
  haloMat: THREE.MeshBasicMaterial;
  normalArrow: THREE.ArrowHelper;
}

interface CameraBinding {
  staticCam: VizCameraStatic;
  camera: THREE.PerspectiveCamera;
  helperGroup: THREE.Group;
}

export class ViewportEngine {
  private readonly canvas: HTMLCanvasElement;
  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene: THREE.Scene;
  private readonly orbitCamera: THREE.PerspectiveCamera;
  private readonly controls: OrbitControls;
  private readonly resizeObserver: ResizeObserver;

  private readonly worldRoot: THREE.Group;
  private readonly dynamicGroup: THREE.Group;
  private readonly staticGroup: THREE.Group;
  private readonly contactsGroup: THREE.Group;
  private readonly gizmosGroup: THREE.Group;

  private readonly meshGeometryCache = new Map<string, THREE.BufferGeometry>();
  private readonly ownedGeometries = new Set<THREE.BufferGeometry>();
  private readonly ownedMaterials = new Set<THREE.Material>();

  private linkGroups: THREE.Group[] = [];
  private linkAxes: THREE.AxesHelper[] = [];
  private linkMeshes: THREE.Mesh[] = [];
  private collisionMeshes: THREE.Mesh[] = [];
  private padVisuals: PadVisual[] = [];
  private cameraBindings: CameraBinding[] = [];

  private activeScene: VizScene | null = null;
  private activeCameraIndex = -1; // -1 = free OrbitControls camera
  private hasValidRuntimeFrame = false;
  private selectedLinkIndex: number | null = null;
  private layers: ViewportLayers = {
    collisionMode: "solid",
    showLinkFrames: false,
    showContacts: true,
    showContactForces: true,
    showAttachmentPads: true,
    showCameraGizmos: true,
    contactForceScale: 0.015,
  };

  // Preallocated scratch objects (zero per-frame allocations)
  private readonly raycaster = new THREE.Raycaster();
  private readonly pointerNdc = new THREE.Vector2();
  private readonly scratchVecA = new THREE.Vector3();
  private readonly scratchVecB = new THREE.Vector3();
  private readonly scratchQuat = new THREE.Quaternion();
  private readonly scratchScale = new THREE.Vector3();
  private readonly scratchMat4 = new THREE.Matrix4();
  private readonly scratchBox = new THREE.Box3();
  private readonly scratchCenter = new THREE.Vector3();
  private readonly scratchSize = new THREE.Vector3();

  private readonly contactPointGeom = new THREE.SphereGeometry(0.012, 12, 10);
  private readonly contactPointMat = new THREE.MeshBasicMaterial({ color: 0x22d3ee });

  private rafId = 0;
  private disposed = false;
  private pointerDownPos = { x: 0, y: 0 };
  private onPick?: (selection: PickSelection | null) => void;

  constructor(canvas: HTMLCanvasElement, onPick?: (selection: PickSelection | null) => void) {
    this.canvas = canvas;
    this.onPick = onPick;

    this.renderer = new THREE.WebGLRenderer({
      canvas,
      antialias: true,
      alpha: false,
      powerPreference: "high-performance",
      preserveDrawingBuffer: true,
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.05;

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x0b0e13);

    this.orbitCamera = new THREE.PerspectiveCamera(48, 16 / 9, 0.01, 200);
    this.orbitCamera.position.set(1.8, 1.4, 1.8);

    this.controls = new OrbitControls(this.orbitCamera, canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.target.set(0, 0.35, 0);

    // Balanced studio lighting for collision geometry inspection.
    const hemi = new THREE.HemisphereLight(0xdbeafe, 0x1e293b, 0.9);
    this.scene.add(hemi);
    const keyLight = new THREE.DirectionalLight(0xffffff, 1.35);
    keyLight.position.set(4.5, 7.0, 5.0);
    this.scene.add(keyLight);
    const rimLight = new THREE.DirectionalLight(0x93c5fd, 0.55);
    rimLight.position.set(-5.0, 4.0, -4.0);
    this.scene.add(rimLight);

    const grid = new THREE.GridHelper(12, 24, 0x334155, 0x1e293b);
    grid.position.y = -0.001;
    this.scene.add(grid);

    const worldAxes = new THREE.AxesHelper(0.35);
    worldAxes.name = "world_origin_axes";

    this.worldRoot = createWorldRoot();
    this.worldRoot.visible = false; // Hidden until first valid runtime frame arrives!
    this.worldRoot.add(worldAxes);

    this.dynamicGroup = new THREE.Group();
    this.staticGroup = new THREE.Group();
    this.contactsGroup = new THREE.Group();
    this.gizmosGroup = new THREE.Group();
    this.worldRoot.add(this.staticGroup, this.dynamicGroup, this.contactsGroup, this.gizmosGroup);
    this.scene.add(this.worldRoot);

    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(canvas);
    this.resize();

    canvas.addEventListener("pointerdown", this.handlePointerDown);
    canvas.addEventListener("pointerup", this.handlePointerUp);

    this.startLoop();
  }

  private startLoop(): void {
    const tick = () => {
      if (this.disposed) return;
      this.rafId = window.requestAnimationFrame(tick);
      if (this.activeCameraIndex < 0) {
        this.controls.update();
      }
      this.renderNow();
    };
    this.rafId = window.requestAnimationFrame(tick);
  }

  public renderNow(): void {
    if (this.disposed) return;
    const cam = this.getCurrentCamera();
    this.renderer.render(this.scene, cam);
  }

  private getCurrentCamera(): THREE.PerspectiveCamera {
    if (this.activeCameraIndex >= 0 && this.activeCameraIndex < this.cameraBindings.length) {
      return this.cameraBindings[this.activeCameraIndex].camera;
    }
    return this.orbitCamera;
  }

  public resize(): void {
    const width = Math.max(1, this.canvas.clientWidth);
    const height = Math.max(1, this.canvas.clientHeight);
    this.renderer.setSize(width, height, false);
    const aspect = width / height;
    this.orbitCamera.aspect = aspect;
    this.orbitCamera.updateProjectionMatrix();
    for (const binding of this.cameraBindings) {
      binding.camera.aspect = aspect;
      binding.camera.updateProjectionMatrix();
    }
  }

  public setLayers(next: ViewportLayers): void {
    this.layers = { ...next };
    this.applyLayerVisibility();
  }

  public setSelectedLink(linkIndex: number | null): void {
    this.selectedLinkIndex = linkIndex;
    this.updateSelectionHighlight();
  }

  public setActiveCamera(cameraIndex: number): void {
    if (cameraIndex >= 0 && cameraIndex < this.cameraBindings.length) {
      this.activeCameraIndex = cameraIndex;
      this.controls.enabled = false;
    } else {
      this.activeCameraIndex = -1;
      this.controls.enabled = true;
    }
  }

  public getIsWorldVisible(): boolean {
    return this.worldRoot.visible;
  }

  public clearScene(): void {
    this.activeScene = null;
    this.hasValidRuntimeFrame = false;
    this.worldRoot.visible = false;
    this.activeCameraIndex = -1;
    this.controls.enabled = true;
    this.selectedLinkIndex = null;

    this.dynamicGroup.clear();
    this.staticGroup.clear();
    this.contactsGroup.clear();
    this.gizmosGroup.clear();

    for (const geom of this.ownedGeometries) {
      geom.dispose();
    }
    this.ownedGeometries.clear();
    for (const geom of this.meshGeometryCache.values()) {
      geom.dispose();
    }
    this.meshGeometryCache.clear();
    for (const mat of this.ownedMaterials) {
      mat.dispose();
    }
    this.ownedMaterials.clear();

    this.linkGroups = [];
    this.linkAxes = [];
    this.linkMeshes = [];
    this.collisionMeshes = [];
    this.padVisuals = [];
    this.cameraBindings = [];
  }

  /**
   * Load static geometry and local transforms from `viz_scene.v1.json`.
   * Intentionally keeps `worldRoot.visible = false` until a valid runtime frame is applied.
   */
  public loadScene(
    vizScene: VizScene,
    meshPayloads: ReadonlyMap<string, StagedMeshJson>,
  ): void {
    this.clearScene();
    this.activeScene = vizScene;

    const totalLinks = vizScene.robots.reduce((acc, r) => acc + r.links.length, 0);
    this.linkGroups = new Array<THREE.Group>(totalLinks);
    this.linkAxes = new Array<THREE.AxesHelper>(totalLinks);

    // 1. Build flat link groups under dynamicGroup (never nest child links under parent links).
    for (const robot of vizScene.robots) {
      const baseColor = robot.standalone_rigid_body
        ? STANDALONE_BODY_COLOR
        : ROBOT_PALETTE[robot.robot_index % ROBOT_PALETTE.length];

      for (const link of robot.links) {
        const linkGroup = new THREE.Group();
        linkGroup.name = `link:${robot.name}/${link.name}`;
        this.dynamicGroup.add(linkGroup);
        this.linkGroups[link.link_index] = linkGroup;

        const axes = new THREE.AxesHelper(0.14);
        axes.visible = this.layers.showLinkFrames;
        linkGroup.add(axes);
        this.linkAxes[link.link_index] = axes;

        for (const shape of link.collision_shapes) {
          if (shape.disabled) continue;
          const { geometry, shared } = buildCollisionShapeGeometry(
            shape,
            meshPayloads,
            this.meshGeometryCache,
          );
          if (!shared) {
            this.ownedGeometries.add(geometry);
          }
          const mat = new THREE.MeshStandardMaterial({
            color: baseColor,
            roughness: 0.52,
            metalness: 0.12,
            side: shape.type === "plane" ? THREE.DoubleSide : THREE.FrontSide,
          });
          this.ownedMaterials.add(mat);

          const mesh = new THREE.Mesh(geometry, mat);
          mesh.name = `shape:${shape.name}`;
          // Strictly apply link-local shape transform (NEVER shape.world_pose).
          applyPoseZUp(mesh, shape.local_pose);
          const pickData: PickUserData = {
            selection: {
              kind: "link",
              linkIndex: link.link_index,
              shapeStableId: shape.stable_id,
              label: `${robot.name} / ${link.name}`,
            },
            baseMaterial: mat,
          };
          mesh.userData = pickData;
          linkGroup.add(mesh);
          this.linkMeshes.push(mesh);
          this.collisionMeshes.push(mesh);
        }
      }

      // 2. Build attachment pads mounted on their host link group via local_pose.
      for (const pad of robot.attachment_pads) {
        const hostGroup = this.linkGroups[pad.host_link_index];
        if (!hostGroup) continue;
        const padGroup = new THREE.Group();
        padGroup.name = `pad:${robot.name}/${pad.name}`;
        applyPoseZUp(padGroup, pad.local_pose);

        const padR = Math.max(pad.pad_radius_m, 0.02);
        const discGeom = new THREE.CylinderGeometry(padR, padR, 0.012, 24);
        discGeom.rotateX(Math.PI / 2);
        this.ownedGeometries.add(discGeom);
        const discMat = new THREE.MeshStandardMaterial({
          color: 0x38bdf8,
          emissive: 0x38bdf8,
          emissiveIntensity: 0.35,
          roughness: 0.3,
          metalness: 0.2,
          depthTest: false,
        });
        this.ownedMaterials.add(discMat);
        const discMesh = new THREE.Mesh(discGeom, discMat);
        discMesh.renderOrder = 12;
        const pickData: PickUserData = {
          selection: {
            kind: "attachment_pad",
            linkIndex: pad.host_link_index,
            padIndex: pad.pad_index,
            shapeStableId: pad.stable_id,
            label: `${robot.name} / ${pad.name}`,
          },
          baseMaterial: discMat,
        };
        discMesh.userData = pickData;
        padGroup.add(discMesh);

        // High-visibility ring halo protruding beyond flange/cargo seams so attached/overload/fault status is unmistakable.
        const haloGeom = new THREE.TorusGeometry(Math.max(padR * 1.9, 0.068), 0.008, 12, 32);
        this.ownedGeometries.add(haloGeom);
        const haloMat = new THREE.MeshBasicMaterial({
          color: 0x38bdf8,
          depthTest: false,
        });
        this.ownedMaterials.add(haloMat);
        const haloMesh = new THREE.Mesh(haloGeom, haloMat);
        haloMesh.renderOrder = 13;
        padGroup.add(haloMesh);

        const dir = new THREE.Vector3(
          pad.pad_normal_local[0],
          pad.pad_normal_local[1],
          pad.pad_normal_local[2],
        );
        if (dir.lengthSq() < 1e-9) dir.set(0, 0, 1);
        dir.normalize();
        const normalArrow = new THREE.ArrowHelper(dir, new THREE.Vector3(0, 0, 0), 0.12, 0x38bdf8, 0.032, 0.018);
        normalArrow.renderOrder = 13;
        padGroup.add(normalArrow);
        padGroup.visible = this.layers.showAttachmentPads;

        hostGroup.add(padGroup);
        this.padVisuals[pad.pad_index] = {
          group: padGroup,
          discMesh,
          discMat,
          haloMesh,
          haloMat,
          normalArrow,
        };
      }
    }

    // 3. Build static loose collision shapes in world Z-up coordinates.
    for (const shape of vizScene.static_shapes) {
      if (shape.disabled) continue;
      const { geometry, shared } = buildCollisionShapeGeometry(
        shape,
        meshPayloads,
        this.meshGeometryCache,
      );
      if (!shared) {
        this.ownedGeometries.add(geometry);
      }
      const mat = new THREE.MeshStandardMaterial({
        color: STATIC_COLOR,
        roughness: 0.72,
        metalness: 0.08,
        side: shape.type === "plane" ? THREE.DoubleSide : THREE.FrontSide,
      });
      this.ownedMaterials.add(mat);
      const mesh = new THREE.Mesh(geometry, mat);
      applyPoseZUp(mesh, shape.world_pose ?? shape.local_pose);
      mesh.userData = {
        selection: {
          kind: "static_shape",
          shapeStableId: shape.stable_id,
          label: `static / ${shape.name}`,
        },
        baseMaterial: mat,
      } satisfies PickUserData;
      this.staticGroup.add(mesh);
      this.collisionMeshes.push(mesh);
    }

    // 4. Build terrain boxes (TerrainDescriptor::boxes) in world Z-up coordinates with crisp tile seams.
    const terrainEdgeMat = new THREE.LineBasicMaterial({
      color: 0x64748b,
      transparent: true,
      opacity: 0.45,
    });
    this.ownedMaterials.add(terrainEdgeMat);
    for (const tbox of vizScene.terrain_boxes) {
      const geom = new THREE.BoxGeometry(
        Math.max(tbox.size_m[0], 1e-6),
        Math.max(tbox.size_m[1], 1e-6),
        Math.max(tbox.size_m[2], 1e-6),
      );
      this.ownedGeometries.add(geom);
      const tileTint = tbox.box_index % 2 === 0 ? TERRAIN_COLOR : 0x293548;
      const mat = new THREE.MeshStandardMaterial({
        color: tileTint,
        roughness: 0.85,
        metalness: 0.05,
        polygonOffset: true,
        polygonOffsetFactor: 1,
        polygonOffsetUnits: 1,
      });
      this.ownedMaterials.add(mat);
      const mesh = new THREE.Mesh(geom, mat);
      applyPoseZUp(mesh, tbox.world_pose);
      const edgesGeom = new THREE.EdgesGeometry(geom);
      this.ownedGeometries.add(edgesGeom);
      mesh.add(new THREE.LineSegments(edgesGeom, terrainEdgeMat));
      mesh.userData = {
        selection: {
          kind: "terrain_box",
          shapeStableId: tbox.terrain_stable_id,
          label: `${tbox.terrain_name} [${tbox.box_index}]`,
        },
        baseMaterial: mat,
      } satisfies PickUserData;
      this.staticGroup.add(mesh);
      this.collisionMeshes.push(mesh);
    }

    // 5. Build bundle Camera3D presets (static or attached to a dynamic link) with full frustum wireframes.
    for (const camStatic of vizScene.cameras) {
      const fov = camStatic.intrinsics.fov_y_deg > 1 ? camStatic.intrinsics.fov_y_deg : 60;
      const aspect =
        camStatic.intrinsics.height > 0
          ? camStatic.intrinsics.width / camStatic.intrinsics.height
          : 16 / 9;
      const cam = new THREE.PerspectiveCamera(
        fov,
        aspect,
        Math.max(camStatic.intrinsics.z_near, 0.01),
        Math.max(camStatic.intrinsics.z_far, 10),
      );
      const helperGroup = new THREE.Group();
      const bodyGeom = new THREE.BoxGeometry(0.055, 0.038, 0.055);
      this.ownedGeometries.add(bodyGeom);
      const bodyMat = new THREE.MeshStandardMaterial({
        color: 0xe879f9,
        emissive: 0xc026d3,
        emissiveIntensity: 0.3,
        roughness: 0.35,
      });
      this.ownedMaterials.add(bodyMat);
      helperGroup.add(new THREE.Mesh(bodyGeom, bodyMat));

      // Build explicit OpenGL camera frustum pyramid (-Z forward, +Y up).
      const depth = 0.24;
      const halfH = Math.tan(THREE.MathUtils.degToRad(Math.min(fov, 110) * 0.5)) * depth;
      const halfW = halfH * Math.min(Math.max(aspect, 0.5), 2.5);
      const fl = [-halfW, -halfH, -depth];
      const fr = [halfW, -halfH, -depth];
      const tr = [halfW, halfH, -depth];
      const tl = [-halfW, halfH, -depth];
      const upTip = [0, halfH * 1.35, -depth];
      const frustumPositions = new Float32Array([
        0, 0, 0, ...fl,
        0, 0, 0, ...fr,
        0, 0, 0, ...tr,
        0, 0, 0, ...tl,
        ...fl, ...fr,
        ...fr, ...tr,
        ...tr, ...tl,
        ...tl, ...fl,
        ...tl, ...upTip,
        ...tr, ...upTip,
      ]);
      const frustumGeom = new THREE.BufferGeometry();
      frustumGeom.setAttribute("position", new THREE.BufferAttribute(frustumPositions, 3));
      this.ownedGeometries.add(frustumGeom);
      const frustumMat = new THREE.LineBasicMaterial({ color: 0xf0abfc });
      this.ownedMaterials.add(frustumMat);
      helperGroup.add(new THREE.LineSegments(frustumGeom, frustumMat));
      helperGroup.visible = this.layers.showCameraGizmos;
      cam.add(helperGroup);

      if (camStatic.parent_link_index >= 0 && this.linkGroups[camStatic.parent_link_index]) {
        if (camStatic.local_pose_in_parent_link) {
          applyPoseZUp(cam, camStatic.local_pose_in_parent_link);
        }
        this.linkGroups[camStatic.parent_link_index].add(cam);
      } else {
        applyRowMajorMat4InPlace(
          cam,
          camStatic.extrinsics.world_from_camera_gl,
          this.scratchMat4,
          this.scratchVecA,
          this.scratchQuat,
          this.scratchScale,
        );
        this.gizmosGroup.add(cam);
      }
      this.cameraBindings.push({ staticCam: camStatic, camera: cam, helperGroup });
    }

    this.applyLayerVisibility();
    // Explicitly remain hidden until applyFrame() supplies an authoritative runtime frame.
    this.worldRoot.visible = false;
  }

  /**
   * Apply an authoritative runtime observation frame (`tick=0`, stepped, or post-reset).
   * Reveals `worldRoot` only once a valid runtime frame matching the loaded bundle is applied.
   */
  public applyFrame(frame: VizFrame): void {
    if (!this.activeScene) return;
    if (frame.bundle_digest !== this.activeScene.bundle_digest) {
      return;
    }
    if (!frame.state_valid) {
      return;
    }

    for (let i = 0; i < frame.links.length; i += 1) {
      const linkFrame = frame.links[i];
      const group = this.linkGroups[linkFrame.link_index];
      if (group) {
        setPoseZUp(group, linkFrame.position_m, linkFrame.quaternion_wxyz);
      }
    }

    // Update attachment pad visual states (fault > overloaded > attached > idle).
    for (let i = 0; i < frame.attachment_pads.length; i += 1) {
      const padFrame = frame.attachment_pads[i];
      const vis = this.padVisuals[padFrame.pad_index];
      if (!vis) continue;
      let colorHex = 0x38bdf8;
      if (padFrame.overload.observation_fault_active || padFrame.wrench.wrench_validity === "invalid") {
        colorHex = 0xef4444;
      } else if (
        padFrame.overload.normal_tension_exceeded ||
        padFrame.overload.tangential_shear_exceeded ||
        padFrame.overload.total_force_exceeded ||
        padFrame.overload.peel_moment_exceeded ||
        padFrame.overload.twist_moment_exceeded ||
        padFrame.overload.total_torque_exceeded
      ) {
        colorHex = 0xf59e0b;
      } else if (padFrame.attached) {
        colorHex = 0x22c55e;
      }
      vis.discMat.color.setHex(colorHex);
      vis.discMat.emissive.setHex(colorHex);
      vis.haloMat.color.setHex(colorHex);
      vis.normalArrow.setColor(colorHex);
    }

    this.rebuildContacts(frame);

    const isFirstValidFrame = !this.hasValidRuntimeFrame;
    this.hasValidRuntimeFrame = true;
    this.worldRoot.visible = true;
    if (isFirstValidFrame) {
      this.worldRoot.updateMatrixWorld(true);
      this.fitOrbitCameraToScene();
    }
    this.renderNow();
  }

  private rebuildContacts(frame: VizFrame): void {
    this.contactsGroup.clear();
    if (!this.layers.showContacts && !this.layers.showContactForces) {
      return;
    }
    for (let i = 0; i < frame.contacts.length; i += 1) {
      const c = frame.contacts[i];
      this.scratchVecA.set(c.position_m[0], c.position_m[1], c.position_m[2]);

      if (this.layers.showContacts) {
        const dot = new THREE.Mesh(this.contactPointGeom, this.contactPointMat);
        dot.position.copy(this.scratchVecA);
        this.contactsGroup.add(dot);

        this.scratchVecB.set(c.normal[0], c.normal[1], c.normal[2]);
        const nLen = this.scratchVecB.length();
        if (nLen > 1e-6) {
          this.scratchVecB.divideScalar(nLen);
          const normalArrow = new THREE.ArrowHelper(
            this.scratchVecB.clone(),
            this.scratchVecA.clone(),
            0.09,
            0x22d3ee,
            0.025,
            0.015,
          );
          this.contactsGroup.add(normalArrow);
        }
      }

      if (this.layers.showContactForces) {
        this.scratchVecB.set(c.force_n[0], c.force_n[1], c.force_n[2]);
        const forceMag = this.scratchVecB.length();
        if (forceMag > 1e-4) {
          // Logarithmic bounded scaling keeps 10N..500N forces legible without clipping off-screen.
          const scaledLen = Math.min(0.05 + 0.08 * Math.log1p(forceMag * 0.15), 0.34);
          this.scratchVecB.divideScalar(forceMag);
          const forceArrow = new THREE.ArrowHelper(
            this.scratchVecB.clone(),
            this.scratchVecA.clone(),
            scaledLen,
            0xf97316,
            Math.min(scaledLen * 0.28, 0.055),
            Math.min(scaledLen * 0.16, 0.028),
          );
          this.contactsGroup.add(forceArrow);
        }
      }
    }
  }

  public fitOrbitCameraToScene(): void {
    this.scratchBox.makeEmpty();
    // Prefer dynamic robot/link bounds so huge terrain boxes don't push the camera too far away.
    this.worldRoot.updateMatrixWorld(true);
    for (const mesh of this.linkMeshes) {
      this.scratchBox.expandByObject(mesh);
    }
    // Include nearby bundle camera gizmos (< 3m from robot center) so static camera frustums stay in frame.
    if (!this.scratchBox.isEmpty() && this.cameraBindings.length > 0) {
      this.scratchBox.getCenter(this.scratchCenter);
      for (const cb of this.cameraBindings) {
        cb.camera.getWorldPosition(this.scratchVecA);
        if (this.scratchVecA.distanceTo(this.scratchCenter) < 3.0) {
          this.scratchBox.expandByPoint(this.scratchVecA);
        }
      }
    }
    if (this.scratchBox.isEmpty()) {
      this.scratchBox.expandByObject(this.worldRoot);
    }
    if (this.scratchBox.isEmpty()) {
      this.orbitCamera.position.set(1.8, 1.4, 1.8);
      this.controls.target.set(0, 0.35, 0);
      this.controls.update();
      return;
    }

    this.scratchBox.getCenter(this.scratchCenter);
    this.scratchBox.getSize(this.scratchSize);
    const radius = Math.max(this.scratchSize.length() * 0.5, 0.35);
    const dist = radius * 2.15;
    this.controls.target.copy(this.scratchCenter);
    this.orbitCamera.position.set(
      this.scratchCenter.x + dist * 0.72,
      this.scratchCenter.y + dist * 0.52,
      this.scratchCenter.z + dist * 0.76,
    );
    this.orbitCamera.near = Math.max(radius * 0.005, 0.005);
    this.orbitCamera.far = Math.max(radius * 60, 100);
    this.orbitCamera.updateProjectionMatrix();
    this.controls.update();
  }

  public getLinkWorldPositionInThree(linkIndex: number): [number, number, number] | null {
    const group = this.linkGroups[linkIndex];
    if (!group) return null;
    this.worldRoot.updateMatrixWorld(true);
    group.getWorldPosition(this.scratchVecA);
    return [this.scratchVecA.x, this.scratchVecA.y, this.scratchVecA.z];
  }

  private applyLayerVisibility(): void {
    const showCol = this.layers.collisionMode !== "hidden";
    const wire = this.layers.collisionMode === "wireframe";
    for (const mesh of this.collisionMeshes) {
      mesh.visible = showCol;
      const mat = mesh.material as THREE.MeshStandardMaterial;
      mat.wireframe = wire;
    }
    for (const axes of this.linkAxes) {
      if (axes) axes.visible = this.layers.showLinkFrames;
    }
    for (const pv of this.padVisuals) {
      if (pv) pv.group.visible = this.layers.showAttachmentPads;
    }
    for (const cb of this.cameraBindings) {
      cb.helperGroup.visible = this.layers.showCameraGizmos;
    }
    this.contactsGroup.visible = this.layers.showContacts || this.layers.showContactForces;
  }

  private updateSelectionHighlight(): void {
    for (const mesh of this.collisionMeshes) {
      const data = mesh.userData as PickUserData | undefined;
      if (!data) continue;
      const isSelected =
        this.selectedLinkIndex !== null && data.selection.linkIndex === this.selectedLinkIndex;
      data.baseMaterial.emissive.setHex(isSelected ? SELECTED_EMISSIVE : 0x000000);
      data.baseMaterial.emissiveIntensity = isSelected ? 0.65 : 0.0;
    }
  }

  private readonly handlePointerDown = (ev: PointerEvent): void => {
    this.pointerDownPos = { x: ev.clientX, y: ev.clientY };
  };

  private readonly handlePointerUp = (ev: PointerEvent): void => {
    if (!this.hasValidRuntimeFrame || !this.onPick) return;
    const dx = ev.clientX - this.pointerDownPos.x;
    const dy = ev.clientY - this.pointerDownPos.y;
    if (dx * dx + dy * dy > 25) return; // Ignore orbit drags

    const rect = this.canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    this.pointerNdc.set(
      ((ev.clientX - rect.left) / rect.width) * 2 - 1,
      -((ev.clientY - rect.top) / rect.height) * 2 + 1,
    );
    this.raycaster.setFromCamera(this.pointerNdc, this.getCurrentCamera());
    const targets: THREE.Object3D[] = [...this.collisionMeshes];
    for (const pv of this.padVisuals) {
      if (pv && pv.group.visible) targets.push(pv.discMesh);
    }
    const hits = this.raycaster.intersectObjects(targets, false);
    if (hits.length === 0) {
      this.onPick(null);
      return;
    }
    const data = hits[0].object.userData as PickUserData | undefined;
    this.onPick(data?.selection ?? null);
  };

  public dispose(): void {
    this.disposed = true;
    window.cancelAnimationFrame(this.rafId);
    this.resizeObserver.disconnect();
    this.canvas.removeEventListener("pointerdown", this.handlePointerDown);
    this.canvas.removeEventListener("pointerup", this.handlePointerUp);
    this.clearScene();
    this.contactPointGeom.dispose();
    this.contactPointMat.dispose();
    this.controls.dispose();
    this.renderer.dispose();
  }
}

export function findLinkStatic(scene: VizScene, linkIndex: number): VizLinkStatic | null {
  for (const robot of scene.robots) {
    for (const link of robot.links) {
      if (link.link_index === linkIndex) return link;
    }
  }
  return null;
}
