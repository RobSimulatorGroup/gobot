// The gobot is a robot simulation platform.
// Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
// SPDX-License-Identifier: Apache-2.0

import { spawnSync } from "node:child_process";
import { readdirSync } from "node:fs";
import { join, resolve } from "node:path";

const root = resolve(import.meta.dirname, "..");

function walk(dir: string): string[] {
  const out: string[] = [];
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const full = join(dir, entry.name);
    if (entry.isDirectory()) {
      out.push(...walk(full));
    } else {
      out.push(full);
    }
  }
  return out;
}

const srcFiles = walk(join(root, "src"));
const forbiddenJs = srcFiles.filter((p) => p.endsWith(".js") || p.endsWith(".jsx"));
if (forbiddenJs.length > 0) {
  console.error("JavaScript files are forbidden under src/:", forbiddenJs);
  process.exit(1);
}

const testFiles = walk(join(root, "tests")).filter(
  (p) => p.endsWith(".test.ts") || p.endsWith(".test.tsx"),
);
if (testFiles.length === 0) {
  console.error("No test files discovered under tests/");
  process.exit(1);
}

const result = spawnSync(
  process.execPath,
  ["--import", "tsx", "--test", ...testFiles.sort()],
  {
    cwd: root,
    stdio: "inherit",
  },
);
process.exit(result.status ?? 1);
