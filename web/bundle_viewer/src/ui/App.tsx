// The gobot is a robot simulation platform.
// Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useMemo, useRef, useState, useSyncExternalStore } from "react";
import {
  AlertTriangle,
  Axis3d,
  Box,
  Camera,
  ChevronLeft,
  ChevronRight,
  FolderOpen,
  Layers,
  Magnet,
  Pause,
  Play,
  RotateCcw,
  Target,
} from "lucide-react";
import {
  findLinkStatic,
  ViewportEngine,
  type CollisionDisplayMode,
  type PickSelection,
  type ViewportLayers,
} from "../engine/viewportEngine.ts";
import type {
  Vec3,
  VizAttachmentPadFrame,
  VizSampleEntry,
} from "../protocol/types.ts";
import {
  loadOfflineCatalog,
  loadOfflineSampleFromFiles,
  loadOfflineSampleFromUrl,
  type LoadedOfflineSample,
} from "../sources/offlineSource.ts";
import { VizStore } from "../store/vizStore.ts";

function fmtNum(v: number, digits = 4): string {
  return Number.isFinite(v) ? v.toFixed(digits) : "NaN";
}

function fmtVec3(v: Vec3, digits = 4): string {
  return `[${fmtNum(v[0], digits)}, ${fmtNum(v[1], digits)}, ${fmtNum(v[2], digits)}]`;
}

function vec3Dist(a: Vec3, b: Vec3): number {
  const dx = a[0] - b[0];
  const dy = a[1] - b[1];
  const dz = a[2] - b[2];
  return Math.sqrt(dx * dx + dy * dy + dz * dz);
}

function padAnyOverloaded(pad: VizAttachmentPadFrame): boolean {
  const ov = pad.overload;
  return (
    ov.normal_tension_exceeded ||
    ov.tangential_shear_exceeded ||
    ov.total_force_exceeded ||
    ov.peel_moment_exceeded ||
    ov.twist_moment_exceeded ||
    ov.total_torque_exceeded
  );
}

export function App() {
  const [store] = useState(() => new VizStore(80));
  const snap = useSyncExternalStore(store.subscribe, store.getSnapshot, store.getSnapshot);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const engineRef = useRef<ViewportEngine | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const [catalog, setCatalog] = useState<readonly VizSampleEntry[]>([]);
  const [activeSampleId, setActiveSampleId] = useState<string>("");
  const [activeSampleTitle, setActiveSampleTitle] = useState<string>("");
  const [loading, setLoading] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [selection, setSelection] = useState<PickSelection | null>(null);
  const [activeCameraIdx, setActiveCameraIdx] = useState<number>(-1);
  const [playingOffline, setPlayingOffline] = useState<boolean>(false);

  const [layers, setLayers] = useState<ViewportLayers>({
    collisionMode: "solid",
    showLinkFrames: false,
    showContacts: true,
    showContactForces: true,
    showAttachmentPads: true,
    showCameraGizmos: true,
    contactForceScale: 0.015,
  });

  // Mount imperative Three.js ViewportEngine once.
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const engine = new ViewportEngine(canvas, (picked) => {
      setSelection(picked);
      engine.setSelectedLink(picked?.linkIndex ?? null);
    });
    engineRef.current = engine;
    // Expose lightweight read-only inspection handle for automated browser verification.
    (window as unknown as Record<string, unknown>).__GOBOT_VIZ_DEBUG__ = {
      isWorldVisible: () => engine.getIsWorldVisible(),
      getLinkWorldPos: (idx: number) => engine.getLinkWorldPositionInThree(idx),
      selectLink: (idx: number | null) => {
        engine.setSelectedLink(idx);
        if (idx === null) {
          setSelection(null);
        } else {
          const currentScene = store.getSnapshot().scene;
          const link = currentScene ? findLinkStatic(currentScene, idx) : null;
          setSelection(
            link
              ? { kind: "link", linkIndex: idx, label: `${link.robot_name} / ${link.name}` }
              : null,
          );
        }
      },
      setFrameIndex: (idx: number) => {
        const nextFrame = store.setFrameIndex(idx, true);
        if (nextFrame) engine.applyFrame(nextFrame);
      },
    };
    return () => {
      delete (window as unknown as Record<string, unknown>).__GOBOT_VIZ_DEBUG__;
      engine.dispose();
      engineRef.current = null;
    };
  }, [store]);

  useEffect(() => () => store.dispose(), [store]);

  useEffect(() => {
    engineRef.current?.setLayers(layers);
    const frame = store.getSnapshot().activeFrame;
    if (frame) {
      engineRef.current?.applyFrame(frame);
    }
  }, [layers, store]);

  const applyLoadedSample = (loaded: LoadedOfflineSample) => {
    setPlayingOffline(false);
    setActiveSampleId(loaded.sampleId);
    setActiveSampleTitle(loaded.title);
    setActiveCameraIdx(-1);
    setSelection(null);
    setErrorMsg(null);

    const engine = engineRef.current;
    if (engine) {
      engine.loadScene(loaded.scene, loaded.meshes);
    }
    store.setSample(loaded.scene, loaded.frames);

    if (loaded.frames.length > 0 && engine) {
      engine.applyFrame(loaded.frames[0]);
      // Pre-select first physical link for immediate Inspector visibility.
      const firstRobot = loaded.scene.robots[0];
      const firstLink = firstRobot?.links[0];
      if (firstLink) {
        setSelection({
          kind: "link",
          linkIndex: firstLink.link_index,
          label: `${firstLink.robot_name} / ${firstLink.name}`,
        });
        engine.setSelectedLink(firstLink.link_index);
      }
    }
  };

  // Load offline sample catalog on startup (supports ?sample=<id>&frame=<n> URL query for reproducible QA).
  useEffect(() => {
    let cancelled = false;
    (async () => {
      setLoading(true);
      try {
        const cat = await loadOfflineCatalog("./samples/catalog.v1.json");
        if (cancelled) return;
        setCatalog(cat.samples);
        if (cat.samples.length > 0) {
          const params = new URLSearchParams(window.location.search);
          const requestedId = params.get("sample");
          const requestedFrame = Number(params.get("frame") ?? "0");
          const chosen =
            cat.samples.find((s) => s.sample_id === requestedId) ?? cat.samples[0];
          const loaded = await loadOfflineSampleFromUrl(
            chosen.path,
            chosen.sample_id,
            chosen.title,
          );
          if (cancelled) return;
          applyLoadedSample(loaded);
          if (Number.isInteger(requestedFrame) && requestedFrame > 0 && requestedFrame < loaded.frames.length) {
            const target = store.setFrameIndex(requestedFrame, true);
            if (target) engineRef.current?.applyFrame(target);
          }
        }
      } catch (err) {
        if (!cancelled) {
          setErrorMsg(
            err instanceof Error ? err.message : "Failed to load offline sample catalog",
          );
        }
      } finally {
        if (!cancelled) setLoading(false);
      }
    })();
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Offline playback loop across recorded frames.
  useEffect(() => {
    if (!playingOffline || snap.frameCount <= 1) return;
    const timer = window.setInterval(() => {
      const curr = store.getSnapshot();
      const nextIdx = (curr.frameIndex + 1) % curr.frameCount;
      const nextFrame = store.setFrameIndex(nextIdx, true);
      if (nextFrame) {
        engineRef.current?.applyFrame(nextFrame);
      }
    }, 650);
    return () => window.clearInterval(timer);
  }, [playingOffline, snap.frameCount, store]);

  const handleSelectSample = async (sampleId: string) => {
    const entry = catalog.find((s) => s.sample_id === sampleId);
    if (!entry) return;
    setLoading(true);
    setErrorMsg(null);
    try {
      const loaded = await loadOfflineSampleFromUrl(entry.path, entry.sample_id, entry.title);
      applyLoadedSample(loaded);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to load sample");
    } finally {
      setLoading(false);
    }
  };

  const handleLocalFolder = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    setLoading(true);
    setErrorMsg(null);
    try {
      const loaded = await loadOfflineSampleFromFiles(files);
      applyLoadedSample(loaded);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to load local viz sample folder");
    } finally {
      setLoading(false);
    }
  };

  const handleFrameChange = (idx: number) => {
    setPlayingOffline(false);
    const frame = store.setFrameIndex(idx, true);
    if (frame) {
      engineRef.current?.applyFrame(frame);
    }
  };

  const handleSelectLink = (linkIndex: number, label: string) => {
    setSelection({ kind: "link", linkIndex, label });
    engineRef.current?.setSelectedLink(linkIndex);
  };

  const handleSelectCamera = (cameraIdx: number) => {
    setActiveCameraIdx(cameraIdx);
    engineRef.current?.setActiveCamera(cameraIdx);
  };

  const cycleCollisionMode = () => {
    const order: CollisionDisplayMode[] = ["solid", "wireframe", "hidden"];
    const next = order[(order.indexOf(layers.collisionMode) + 1) % order.length];
    setLayers((prev) => ({ ...prev, collisionMode: next }));
  };

  const selectedLinkStatic = useMemo(() => {
    if (!snap.scene || selection?.linkIndex === undefined) return null;
    return findLinkStatic(snap.scene, selection.linkIndex);
  }, [snap.scene, selection]);

  const selectedLinkFrame = useMemo(() => {
    if (!snap.activeFrame || selection?.linkIndex === undefined) return null;
    return snap.activeFrame.links[selection.linkIndex] ?? null;
  }, [snap.activeFrame, selection]);

  const assemblyDeltaM = useMemo(() => {
    if (!selectedLinkStatic || !selectedLinkFrame) return 0;
    return vec3Dist(
      selectedLinkStatic.authored_assembly_world_pose.position_m,
      selectedLinkFrame.position_m,
    );
  }, [selectedLinkStatic, selectedLinkFrame]);

  const selectedRobotJoints = useMemo(() => {
    if (!snap.activeFrame) return [];
    if (!selectedLinkStatic) return snap.activeFrame.joints;
    const filtered = snap.activeFrame.joints.filter(
      (j) => j.robot_name === selectedLinkStatic.robot_name,
    );
    return filtered.length > 0 ? filtered : snap.activeFrame.joints;
  }, [snap.activeFrame, selectedLinkStatic]);

  const activeContacts = snap.activeFrame?.contacts ?? [];
  const activePads = snap.activeFrame?.attachment_pads ?? [];

  return (
    <div className="viewer-shell">
      <header className="topbar">
        <div className="topbar-group">
          <div className="brand">
            <Box size={16} color="#38bdf8" />
            <span>Gobot Bundle Viewer</span>
            <span className="brand-badge">gobot.viz.v1 · offline</span>
          </div>

          <select
            className="select"
            aria-label="Offline Sample"
            value={activeSampleId}
            disabled={loading || catalog.length === 0}
            onChange={(e) => void handleSelectSample(e.target.value)}
          >
            {catalog.map((s) => (
              <option key={s.sample_id} value={s.sample_id}>
                {s.title}
              </option>
            ))}
          </select>

          <button
            className="btn"
            type="button"
            title="Load local offline viz sample directory"
            onClick={() => fileInputRef.current?.click()}
          >
            <FolderOpen size={14} />
            <span>Open Folder</span>
          </button>
          <input
            ref={fileInputRef}
            type="file"
            style={{ display: "none" }}
            webkitdirectory=""
            multiple
            onChange={(e) => void handleLocalFolder(e.target.files)}
          />
        </div>

        <div className="topbar-group">
          <button
            className={`btn ${layers.collisionMode !== "hidden" ? "active" : ""}`}
            type="button"
            onClick={cycleCollisionMode}
          >
            <Layers size={14} />
            <span>Geom: {layers.collisionMode}</span>
          </button>
          <button
            className={`btn ${layers.showLinkFrames ? "active" : ""}`}
            type="button"
            onClick={() => setLayers((p) => ({ ...p, showLinkFrames: !p.showLinkFrames }))}
          >
            <Axis3d size={14} />
            <span>TF</span>
          </button>
          <button
            className={`btn ${layers.showContacts ? "active" : ""}`}
            type="button"
            onClick={() => setLayers((p) => ({ ...p, showContacts: !p.showContacts }))}
          >
            <Target size={14} />
            <span>Contacts ({activeContacts.length})</span>
          </button>
          <button
            className={`btn ${layers.showContactForces ? "active" : ""}`}
            type="button"
            onClick={() =>
              setLayers((p) => ({ ...p, showContactForces: !p.showContactForces }))
            }
          >
            <span>Forces</span>
          </button>
          {activePads.length > 0 && (
            <button
              className={`btn ${layers.showAttachmentPads ? "active" : ""}`}
              type="button"
              onClick={() =>
                setLayers((p) => ({ ...p, showAttachmentPads: !p.showAttachmentPads }))
              }
            >
              <Magnet size={14} />
              <span>Pads ({activePads.length})</span>
            </button>
          )}
          <select
            className="select"
            aria-label="Camera View"
            value={activeCameraIdx}
            onChange={(e) => handleSelectCamera(Number(e.target.value))}
          >
            <option value={-1}>Camera: Free Orbit</option>
            {(snap.scene?.cameras ?? []).map((cam) => (
              <option key={cam.camera_index} value={cam.camera_index}>
                Cam: {cam.name}
                {cam.parent_link_index >= 0 ? ` (${cam.parent_link_name})` : ""}
              </option>
            ))}
          </select>
          <button
            className="btn"
            type="button"
            title="Reframe orbit camera"
            onClick={() => {
              handleSelectCamera(-1);
              engineRef.current?.fitOrbitCameraToScene();
            }}
          >
            <RotateCcw size={14} />
          </button>
        </div>
      </header>

      <div>
        {errorMsg && (
          <div className="status-banner error" role="alert">
            <AlertTriangle size={14} />
            <span>{errorMsg}</span>
          </div>
        )}
        {snap.scene?.preview_f32 && (
          <div className="status-banner warn">
            <AlertTriangle size={14} />
            <span>
              Preview f32 bundle loaded (non-production precision). Production bundles require f64.
            </span>
          </div>
        )}
        {snap.activeFrame && (!snap.activeFrame.state_valid || snap.activeFrame.faulted) && (
          <div className="status-banner error" role="alert">
            <AlertTriangle size={14} />
            <span>
              Runtime state invalid or faulted (state_valid={String(snap.activeFrame.state_valid)},
              faulted={String(snap.activeFrame.faulted)}).
            </span>
          </div>
        )}
        {(snap.scene?.warnings ?? []).map((w, idx) => (
          <div key={`${w.code}-${idx}`} className="status-banner warn">
            <AlertTriangle size={14} />
            <span>{w.message}</span>
          </div>
        ))}
      </div>

      <main className="workspace">
        <aside className="panel">
          <div className="panel-header">
            <span className="panel-header-title">Scene Tree</span>
            <span className="panel-header-sub mono" title={activeSampleTitle || ""}>
              {activeSampleTitle || "—"}
            </span>
          </div>
          <div className="panel-body">
            {snap.scene?.robots.map((robot) => (
              <div key={robot.stable_id}>
                <div className="tree-section-title">
                  {robot.name}
                  {robot.standalone_rigid_body ? " [RigidBody]" : ` (${robot.links.length} links)`}
                </div>
                {robot.links.map((link) => {
                  const isSel = selection?.linkIndex === link.link_index;
                  return (
                    <button
                      key={link.stable_id}
                      type="button"
                      className={`tree-item ${isSel ? "selected" : ""}`}
                      onClick={() =>
                        handleSelectLink(link.link_index, `${robot.name} / ${link.name}`)
                      }
                    >
                      <span>{link.name}</span>
                      <span className="tree-sub">{link.collision_shapes.length} col</span>
                    </button>
                  );
                })}
              </div>
            ))}

            {activePads.length > 0 && (
              <div>
                <div className="tree-section-title">Attachment Pads ({activePads.length})</div>
                {activePads.map((pad) => {
                  const fault =
                    pad.overload.observation_fault_active ||
                    pad.wrench.wrench_validity === "invalid";
                  const ov = padAnyOverloaded(pad);
                  return (
                    <div key={pad.stable_id} className="tree-item">
                      <span>
                        {pad.robot_name}/{pad.pad_name}
                      </span>
                      <span
                        className={`pill ${
                          fault ? "danger" : ov ? "warn" : pad.attached ? "ok" : "muted"
                        }`}
                      >
                        {fault ? "FAULT" : ov ? "OVERLOAD" : pad.attached ? "ATTACHED" : "IDLE"}
                      </span>
                    </div>
                  );
                })}
              </div>
            )}

            {(snap.scene?.cameras.length ?? 0) > 0 && (
              <div>
                <div className="tree-section-title">
                  Cameras ({snap.scene?.cameras.length})
                </div>
                {snap.scene?.cameras.map((cam) => (
                  <button
                    key={cam.stable_id}
                    type="button"
                    className={`tree-item ${activeCameraIdx === cam.camera_index ? "selected" : ""}`}
                    onClick={() => handleSelectCamera(cam.camera_index)}
                  >
                    <span>
                      <Camera size={12} style={{ verticalAlign: "-2px", marginRight: 5 }} />
                      {cam.name}
                    </span>
                    <span className="tree-sub">
                      {cam.intrinsics.width}×{cam.intrinsics.height}
                    </span>
                  </button>
                ))}
              </div>
            )}

            {snap.scene && (
              <div className="kv-section" style={{ marginTop: 12 }}>
                <h4>Static Geometry Summary</h4>
                <div className="kv-grid">
                  <span className="kv-key">Links</span>
                  <span className="kv-val">
                    {snap.scene.robots.reduce((a, r) => a + r.links.length, 0)}
                  </span>
                  <span className="kv-key">Unique Meshes</span>
                  <span className="kv-val">{snap.scene.mesh_assets.length}</span>
                  <span className="kv-key">Static Shapes</span>
                  <span className="kv-val">{snap.scene.static_shapes.length}</span>
                  <span className="kv-key">Terrain Boxes</span>
                  <span className="kv-val">{snap.scene.terrain_boxes.length}</span>
                </div>
              </div>
            )}
          </div>
        </aside>

        <section className="viewport-container">
          <canvas ref={canvasRef} className="viewport-canvas" />
          <div className="viewport-hud">
            <span className="hud-chip">
              tick={snap.activeFrame?.tick ?? "—"} · t=
              {snap.activeFrame ? `${fmtNum(snap.activeFrame.sim_time_s, 3)} s` : "—"}
            </span>
            <span className="hud-chip">
              epoch={snap.activeFrame?.state_epoch ?? "—"} · ep=
              {snap.activeFrame?.episode ?? "—"}
            </span>
            <span
              className={`hud-chip ${
                snap.scene?.preview_f32 ? "warn" : "ok"
              }`}
            >
              {snap.scene?.build_real_precision ?? "—"}
            </span>
            <span className="hud-chip">
              contacts={activeContacts.length}
            </span>
          </div>
          <div className="viewport-hint">
            Left-drag: Orbit · Right-drag: Pan · Wheel: Zoom · Click: Pick Link
          </div>
        </section>

        <aside className="panel right">
          <div className="panel-header">
            <span className="panel-header-title">Inspector</span>
            <span className="panel-header-sub mono" title={selection?.label ?? "No Selection"}>
              {selection?.label ?? "No Selection"}
            </span>
          </div>
          <div className="panel-body">
            {selectedLinkStatic && selectedLinkFrame && (
              <div className="kv-section">
                <h4>Selected Link (Runtime Pose)</h4>
                <div className="kv-grid">
                  <span className="kv-key">Robot / Link</span>
                  <span className="kv-val">
                    {selectedLinkStatic.robot_name} / {selectedLinkStatic.name}
                  </span>
                  <span className="kv-key">stable_id (u64)</span>
                  <span className="kv-val">{selectedLinkStatic.stable_id}</span>
                  <span className="kv-key">stable_key</span>
                  <span className="kv-val">{selectedLinkStatic.stable_key || "—"}</span>
                  <span className="kv-key">role / mass</span>
                  <span className="kv-val">
                    {selectedLinkStatic.role} · {fmtNum(selectedLinkStatic.inertial.mass_kg, 3)} kg
                  </span>
                  <span className="kv-key">Runtime pos (m)</span>
                  <span className="kv-val">{fmtVec3(selectedLinkFrame.position_m, 5)}</span>
                  <span className="kv-key">Runtime quat</span>
                  <span className="kv-val">
                    [{selectedLinkFrame.quaternion_wxyz.map((v) => fmtNum(v, 4)).join(", ")}]
                  </span>
                  <span className="kv-key">Lin vel (m/s)</span>
                  <span className="kv-val">
                    {fmtVec3(selectedLinkFrame.linear_velocity_world_mps, 4)}
                  </span>
                  {assemblyDeltaM > 1e-6 && (
                    <>
                      <span className="kv-key">Δ vs assembly</span>
                      <span className="kv-val" style={{ color: "#fcd34d" }}>
                        {fmtNum(assemblyDeltaM, 6)} m (runtime authoritative)
                      </span>
                    </>
                  )}
                </div>
              </div>
            )}

            {selectedLinkStatic && selectedLinkStatic.collision_shapes.length > 0 && (
              <div className="kv-section">
                <h4>Collision Shapes ({selectedLinkStatic.collision_shapes.length})</h4>
                <table className="mini-table">
                  <colgroup>
                    <col style={{ width: "44%" }} />
                    <col style={{ width: "20%" }} />
                    <col style={{ width: "36%" }} />
                  </colgroup>
                  <thead>
                    <tr>
                      <th>Name</th>
                      <th>Type</th>
                      <th>Size / Mesh</th>
                    </tr>
                  </thead>
                  <tbody>
                    {selectedLinkStatic.collision_shapes.map((s) => {
                      const sizeSummary =
                        s.type === "mesh"
                          ? `${s.mesh_vertex_count}v (${s.mesh_sha256.slice(0, 8)})`
                          : s.type === "box"
                            ? fmtVec3(s.box_size_m, 3)
                            : `r=${fmtNum(s.radius_m, 3)} h=${fmtNum(s.height_m, 3)}`;
                      return (
                        <tr key={s.stable_id}>
                          <td title={s.name}>{s.name}</td>
                          <td title={s.type}>{s.type}</td>
                          <td title={sizeSummary}>{sizeSummary}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}

            {selectedRobotJoints.length > 0 && (
              <div className="kv-section">
                <h4>Joints ({selectedRobotJoints.length})</h4>
                <table className="mini-table">
                  <colgroup>
                    <col style={{ width: "44%" }} />
                    <col style={{ width: "20%" }} />
                    <col style={{ width: "18%" }} />
                    <col style={{ width: "18%" }} />
                  </colgroup>
                  <thead>
                    <tr>
                      <th>Joint</th>
                      <th>Pos</th>
                      <th>Vel</th>
                      <th>Effort</th>
                    </tr>
                  </thead>
                  <tbody>
                    {selectedRobotJoints.slice(0, 24).map((j) => (
                      <tr key={j.stable_id}>
                        <td title={j.name}>{j.name}</td>
                        <td>{fmtNum(j.position, 4)}</td>
                        <td>{fmtNum(j.velocity, 3)}</td>
                        <td>{fmtNum(j.applied_effort, 2)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}

            {activePads.length > 0 && (
              <div className="kv-section">
                <h4>Attachment Pads ({activePads.length})</h4>
                {activePads.map((pad) => (
                  <div
                    key={pad.stable_id}
                    style={{
                      paddingBottom: 8,
                      marginBottom: 8,
                      borderBottom: "1px solid var(--border)",
                    }}
                  >
                    <div className="kv-grid">
                      <span className="kv-key">Pad</span>
                      <span className="kv-val">
                        {pad.robot_name}/{pad.pad_name} ({pad.mechanism}/{pad.constraint_type})
                      </span>
                      <span className="kv-key">State</span>
                      <span className="kv-val">
                        attached={String(pad.attached)} · {pad.wrench.wrench_validity}
                        {pad.wrench.invalid_reason && pad.wrench.invalid_reason !== "none"
                          ? ` (${pad.wrench.invalid_reason})`
                          : ""}
                      </span>
                      <span className="kv-key">Obs Fault</span>
                      <span className="kv-val">
                        {pad.overload.observation_fault_active
                          ? `ACTIVE (${pad.overload.observation_fault_reason})`
                          : "none"}
                      </span>
                      <span className="kv-key">Normal Tension</span>
                      <span className="kv-val">
                        {fmtNum(pad.wrench.normal_tension_n, 3)} N
                        {pad.overload.normal_tension_exceeded ? " [EXCEEDED]" : ""}
                      </span>
                      <span className="kv-key">Tangential Shear</span>
                      <span className="kv-val">
                        {fmtNum(pad.wrench.tangential_shear_n, 3)} N
                        {pad.overload.tangential_shear_exceeded ? " [EXCEEDED]" : ""}
                      </span>
                      <span className="kv-key">Total Force</span>
                      <span className="kv-val">
                        {fmtNum(pad.wrench.total_force_n, 3)} N
                        {pad.overload.total_force_exceeded ? " [EXCEEDED]" : ""}
                      </span>
                      <span className="kv-key">Peel Moment</span>
                      <span className="kv-val">
                        {fmtNum(pad.wrench.peel_moment_nm, 4)} N·m
                        {pad.overload.peel_moment_exceeded ? " [EXCEEDED]" : ""}
                      </span>
                      <span className="kv-key">Twist Moment</span>
                      <span className="kv-val">
                        {fmtNum(pad.wrench.twist_moment_nm, 4)} N·m
                        {pad.overload.twist_moment_exceeded ? " [EXCEEDED]" : ""}
                      </span>
                      <span className="kv-key">Total Torque</span>
                      <span className="kv-val">
                        {fmtNum(pad.wrench.total_torque_nm, 4)} N·m
                        {pad.overload.total_torque_exceeded ? " [EXCEEDED]" : ""}
                      </span>
                      <span className="kv-key">Overload Status</span>
                      <span className="kv-val">
                        {pad.overload.status} (breaks={pad.overload.overload_break_count})
                      </span>
                    </div>
                  </div>
                ))}
              </div>
            )}

            <div className="kv-section">
              <h4>Contacts ({activeContacts.length})</h4>
              {activeContacts.length === 0 ? (
                <div className="tree-sub">No active contacts at tick {snap.activeFrame?.tick ?? "—"}</div>
              ) : (
                <table className="mini-table">
                  <colgroup>
                    <col style={{ width: "54%" }} />
                    <col style={{ width: "23%" }} />
                    <col style={{ width: "23%" }} />
                  </colgroup>
                  <thead>
                    <tr>
                      <th>Pair</th>
                      <th>Fn (N)</th>
                      <th>Dist (mm)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {activeContacts.slice(0, 20).map((c, i) => {
                      const pairLabel = `${c.link_name} ↔ ${c.other_link_name || c.other_shape_name}`;
                      return (
                        <tr key={`${c.shape_stable_id}-${c.other_shape_stable_id}-${i}`}>
                          <td title={pairLabel}>{pairLabel}</td>
                          <td>{fmtNum(c.normal_force_n, 2)}</td>
                          <td>{fmtNum(c.distance_m * 1000, 3)}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              )}
            </div>
          </div>
        </aside>
      </main>

      <footer className="timeline-bar">
        <button
          className="btn"
          type="button"
          disabled={snap.frameCount <= 1}
          onClick={() => setPlayingOffline((p) => !p)}
        >
          {playingOffline ? <Pause size={14} /> : <Play size={14} />}
          <span>{playingOffline ? "Pause" : "Play"}</span>
        </button>
        <button
          className="btn"
          type="button"
          disabled={snap.frameIndex <= 0}
          onClick={() => handleFrameChange(snap.frameIndex - 1)}
        >
          <ChevronLeft size={14} />
        </button>
        <button
          className="btn"
          type="button"
          disabled={snap.frameIndex >= snap.frameCount - 1}
          onClick={() => handleFrameChange(snap.frameIndex + 1)}
        >
          <ChevronRight size={14} />
        </button>
        <input
          className="timeline-slider"
          type="range"
          min={0}
          max={Math.max(0, snap.frameCount - 1)}
          step={1}
          value={snap.frameIndex}
          disabled={snap.frameCount <= 1}
          onChange={(e) => handleFrameChange(Number(e.target.value))}
        />
        <span className="mono" style={{ minWidth: 210, textAlign: "right" }}>
          Frame {snap.frameCount > 0 ? snap.frameIndex + 1 : 0}/{snap.frameCount} · tick{" "}
          {snap.activeFrame?.tick ?? "—"} ({snap.activeFrame ? `${fmtNum(snap.activeFrame.sim_time_s, 3)} s` : "—"})
        </span>
      </footer>
    </div>
  );
}
