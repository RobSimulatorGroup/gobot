"""Editor Play script for the dual-robot SuperMimic showcase (Policy vs Reference).

Reads runtime settings from ``res://play.json``, runs policy inference and physics in
``gobot.rl.supermimic.play.playback:create`` on a background worker, synchronizes both
robots in the scene, and publishes contact forces onto the ``Policy`` robot root.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import gobot


def _walk(root):
    yield root
    for child in root.children:
        yield from _walk(child)


def _resolve_res(project_path: Path, value: str) -> str:
    if value == "res://":
        return str(project_path)
    if value.startswith("res://"):
        return str(project_path / value.removeprefix("res://"))
    return value


class Script(gobot.NodeScript):
    def _ready(self):
        self.session = self.runtime = None
        self.last_second = -1
        self.last_clip = -1
        project_path = Path(self.context.project_path)
        settings = json.loads((project_path / "play.json").read_text(encoding="utf-8"))
        self.roots = {name: self.get_root().find(name) for name in ("Policy", "Reference")}
        self.links = {}
        for name, root in self.roots.items():
            nodes = {node.name: node for node in _walk(root) if node.type_name == "Link3D"}
            self.links[name] = tuple(nodes[key] for key in settings["link_names"])

        runtime = dict(settings["runtime"])
        for key in ("checkpoint", "library", "project_path"):
            if isinstance(runtime.get(key), str):
                runtime[key] = _resolve_res(project_path, runtime[key])

        names_path = Path(runtime["library"]) / "motion_names.json"
        self.clip_names = (
            json.loads(names_path.read_text(encoding="utf-8")) if names_path.is_file() else []
        )

        recipe = gobot.sim.SimulationRuntimeSpec("gobot.rl.supermimic.play.playback:create", runtime)
        self.runtime = gobot.sim.AsyncSimulationSession(
            recipe,
            fields=("policy", "reference", "status"),
            environments=(0,),
            max_hz=50,
        )
        self.session = gobot.sim.ProviderPlaySession(
            self.context,
            self.runtime,
            fixed_dt=settings["control_dt"],
            max_sub_steps=1,
            sync_scene=self._sync,
            contact_roots={0: self.roots["Policy"]},
        ).start()
        self.session.set_status("Loading SuperMimic policy (8 high-difficulty motions)...")

    def _sync(self, snapshot):
        if "policy" not in snapshot.fields:
            return
        target = np.asarray(snapshot.buffer("reference"))[0]
        center = target[0, :2]
        for name, field, offset in (("Policy", "policy", -1.1), ("Reference", "reference", 1.1)):
            translation = np.array([-center[0] + offset, -center[1], 0.0])
            self.roots[name].position = translation
            poses = np.asarray(snapshot.buffer(field))[0].copy()
            poses[:, :3] += translation
            self.context.apply_link_poses(self.links[name], poses)

        (
            clip_idx,
            num_clips,
            steps,
            seconds,
            duration,
            error,
            mean_return,
            finished,
            failed,
        ) = np.asarray(snapshot.buffer("status"))[0]
        clip_i = int(clip_idx)
        if int(seconds) != self.last_second or clip_i != self.last_clip or finished:
            self.last_second = int(seconds)
            self.last_clip = clip_i
            clip_name = (
                self.clip_names[clip_i]
                if 0 <= clip_i < len(self.clip_names)
                else f"clip_{clip_i}"
            )
            state = "Failed" if failed else "Completed" if finished else "Running"
            self.session.set_status(
                f"[{clip_i + 1}/{int(num_clips)}] {clip_name} | {state} "
                f"{seconds:.2f}/{duration:.2f}s | pelvis err {error * 100:.1f}cm | "
                f"ret {mean_return:.2f}"
            )

    def _exit_tree(self):
        if self.session is not None:
            self.session.close()
        elif self.runtime is not None:
            self.runtime.close()
        self.session = self.runtime = None
