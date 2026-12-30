// The gobot is a robot simulation platform.
// Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
// SPDX-License-Identifier: Apache-2.0

/** Offline sample loaders (HTTP static assets or local FileList folder selection). */

import type {
  StagedMeshJson,
  VizCatalog,
  VizFrame,
  VizScene,
} from "../protocol/types.ts";
import {
  validateStagedMeshJson,
  validateVizCatalog,
  validateVizFramesDocument,
  validateVizScene,
} from "../protocol/validate.ts";

export interface LoadedOfflineSample {
  readonly sampleId: string;
  readonly title: string;
  readonly scene: VizScene;
  readonly frames: readonly VizFrame[];
  readonly meshes: ReadonlyMap<string, StagedMeshJson>;
}

async function fetchJsonStrict(url: string): Promise<unknown> {
  const res = await fetch(url, { cache: "no-store" });
  if (!res.ok) {
    throw new Error(`Failed to fetch ${url} (HTTP ${res.status})`);
  }
  return res.json();
}

export async function loadOfflineCatalog(catalogUrl = "./samples/catalog.v1.json"): Promise<VizCatalog> {
  const raw = await fetchJsonStrict(catalogUrl);
  return validateVizCatalog(raw);
}

export async function loadOfflineSampleFromUrl(
  baseDirUrl: string,
  sampleId: string,
  title: string,
): Promise<LoadedOfflineSample> {
  const cleanBase = baseDirUrl.replace(/\/+$/, "");
  const [sceneRaw, framesRaw] = await Promise.all([
    fetchJsonStrict(`${cleanBase}/viz_scene.v1.json`),
    fetchJsonStrict(`${cleanBase}/viz_frames.v1.json`),
  ]);

  const scene = validateVizScene(sceneRaw);
  const framesDoc = validateVizFramesDocument(framesRaw, scene);

  const meshes = new Map<string, StagedMeshJson>();
  await Promise.all(
    scene.mesh_assets.map(async (asset) => {
      const meshRaw = await fetchJsonStrict(`${cleanBase}/${asset.relpath}`);
      meshes.set(asset.sha256, validateStagedMeshJson(meshRaw));
    }),
  );

  return {
    sampleId,
    title,
    scene,
    frames: framesDoc.frames,
    meshes,
  };
}

export async function loadOfflineSampleFromFiles(files: FileList): Promise<LoadedOfflineSample> {
  const bySuffix = new Map<string, File>();
  for (let i = 0; i < files.length; i += 1) {
    const f = files[i];
    const rel = (f.webkitRelativePath || f.name).replace(/\\/g, "/");
    const parts = rel.split("/");
    const normalized = parts.length > 1 ? parts.slice(1).join("/") : rel;
    bySuffix.set(normalized, f);
  }

  const sceneFile = bySuffix.get("viz_scene.v1.json");
  const framesFile = bySuffix.get("viz_frames.v1.json");
  if (!sceneFile || !framesFile) {
    throw new Error("Selected folder must contain viz_scene.v1.json and viz_frames.v1.json");
  }

  const scene = validateVizScene(JSON.parse(await sceneFile.text()));
  const framesDoc = validateVizFramesDocument(JSON.parse(await framesFile.text()), scene);

  const meshes = new Map<string, StagedMeshJson>();
  for (const asset of scene.mesh_assets) {
    const meshFile = bySuffix.get(asset.relpath);
    if (!meshFile) {
      throw new Error(`Selected folder missing verified mesh payload: ${asset.relpath}`);
    }
    meshes.set(asset.sha256, validateStagedMeshJson(JSON.parse(await meshFile.text())));
  }

  const firstRel = files[0]?.webkitRelativePath || "local-sample";
  const folderName = firstRel.split("/")[0] || "local-sample";
  return {
    sampleId: folderName,
    title: folderName,
    scene,
    frames: framesDoc.frames,
    meshes,
  };
}
