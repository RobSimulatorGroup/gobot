# The gobot is a robot simulation platform.
# Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
# SPDX-License-Identifier: Apache-2.0

"""Offline visualization sample exporter backed by headless SceneBundleRuntime."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Sequence

from .protocol import (
    VIZ_PROTOCOL_VERSION,
    build_viz_frame,
    build_viz_scene,
    validate_viz_frame,
)


def _apply_scheduled_action(runtime: Any, action: dict[str, Any]) -> None:
    op = str(action.get("op", ""))
    if op == "set_joint_control":
        ok = runtime.set_joint_control(
            str(action["robot"]),
            str(action["joint"]),
            str(action["mode"]),
            float(action["target"]),
        )
    elif op == "set_joint_command":
        ok = runtime.set_joint_command(
            str(action["robot"]),
            str(action["joint"]),
            dict(action["command"]),
        )
    elif op == "set_joint_gains":
        ok = runtime.set_joint_gains(
            str(action["robot"]),
            str(action["joint"]),
            dict(action["gains"]),
        )
    elif op == "clear_joint_gains":
        ok = runtime.clear_joint_gains(str(action["robot"]), str(action["joint"]))
    elif op == "set_link_external_force":
        ok = runtime.set_link_external_force(
            str(action["robot"]),
            str(action["link"]),
            list(action["point_world_m"]),
            list(action["force_world_n"]),
        )
    elif op == "clear_external_forces":
        runtime.clear_external_forces()
        ok = True
    elif op == "attach_attachment_pad":
        res = runtime.attach_attachment_pad(
            str(action["robot"]),
            str(action["pad"]),
            action.get("options"),
        )
        ok = bool(res.get("ok", False))
        if not ok:
            raise RuntimeError(
                f"attach_attachment_pad failed for {action['robot']}/{action['pad']}: {res.get('error', '')}"
            )
    elif op == "release_attachment_pad":
        ok = runtime.release_attachment_pad(str(action["robot"]), str(action["pad"]))
    elif op == "set_attachment_pad_observation_fault":
        ok = runtime.set_attachment_pad_observation_fault(
            str(action["robot"]),
            str(action["pad"]),
            bool(action["faulted"]),
            str(action.get("reason", "missing_equality_rows")),
        )
    else:
        raise ValueError(f"Unsupported scheduled visualization action op: {op!r}")

    if not ok:
        raise RuntimeError(f"Scheduled action {op!r} returned False: {action!r}")


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp_path.replace(path)


def export_offline_viz_sample(
    bundle_dir: str | Path,
    out_dir: str | Path,
    *,
    allow_f32_preview: bool = False,
    keyframe_tolerance: float = 0.0,
    steps: int = 0,
    capture_ticks: Sequence[int] | None = None,
    actions: Sequence[dict[str, Any]] | None = None,
    allow_truncated_controls: bool = False,
    sample_id: str | None = None,
    title: str | None = None,
    description: str | None = None,
    session_id: str = "offline-export",
) -> dict[str, Any]:
    """Load a verified Scene Bundle v1 via SceneBundleRuntime and export a standalone offline viz sample.

    All mesh assets are written strictly from runtime verified in-memory bytes (zero source project access,
    zero post-verify disk re-reads). All display frames—including `tick=0`—come from `runtime.get_observation()`.
    Scheduled actions follow the same timing contract as `gobot_bundle_run`: tick `0` is captured before
    applying actions at `tick=0`, each action at `tick=t` (`0 <= t < steps`) is applied immediately before
    stepping `t -> t + 1`, and trailing actions with `tick >= steps` are rejected unless
    `allow_truncated_controls=True`.
    """
    import gobot

    bundle_path = Path(bundle_dir).resolve()
    out_path = Path(out_dir).resolve()
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
        raise ValueError(f"steps must be a non-negative integer, got {steps!r}")

    target_ticks: set[int] = {0}
    if capture_ticks is None:
        if steps > 0:
            target_ticks.add(steps)
    else:
        for t in capture_ticks:
            if isinstance(t, bool) or not isinstance(t, int) or t < 0 or t > steps:
                raise ValueError(f"capture_tick {t!r} out of range [0, {steps}]")
            target_ticks.add(t)

    actions_by_tick: dict[int, list[dict[str, Any]]] = {}
    for idx, action in enumerate(actions or ()):
        raw_tick = action.get("tick", 0)
        if isinstance(raw_tick, bool) or not isinstance(raw_tick, int):
            raise ValueError(f"actions[{idx}].tick must be an integer, got {raw_tick!r}")
        if raw_tick < 0:
            raise ValueError(f"actions[{idx}].tick must be >= 0, got {raw_tick}")
        if raw_tick >= steps:
            if not allow_truncated_controls:
                raise ValueError(
                    f"actions[{idx}].tick={raw_tick} will never execute before steps={steps} "
                    f"(valid range: [0, {steps - 1}]; set allow_truncated_controls=True to skip trailing actions)"
                )
            continue
        actions_by_tick.setdefault(raw_tick, []).append(dict(action))

    runtime = gobot.SceneBundleRuntime()
    try:
        load_res = runtime.load(
            str(bundle_path),
            allow_f32_preview=allow_f32_preview,
            keyframe_tolerance=keyframe_tolerance,
            start_paused=True,
        )
        if not load_res.ok:
            raise RuntimeError(
                f"SceneBundleRuntime.load failed ({load_res.error_code_name}): {load_res.error}"
            )

        scene_doc, mesh_payloads, index_maps = build_viz_scene(runtime)
        frames: list[dict[str, Any]] = []
        frame_seq = 0
        state_epoch = 1

        # Capture authoritative tick=0 runtime observation BEFORE applying tick=0 control actions,
        # matching gobot_bundle_run CLI trajectory semantics exactly.
        obs0 = runtime.get_observation(as_numpy=False)
        frame0 = build_viz_frame(
            obs0,
            index_maps,
            session_id=session_id,
            state_epoch=state_epoch,
            frame_seq=frame_seq,
            host_monotonic_ns=time.monotonic_ns(),
            delivery_kind="snapshot",
        )
        validate_viz_frame(frame0, scene_doc)
        frames.append(frame0)
        frame_seq += 1

        for t in range(steps):
            for act in actions_by_tick.get(t, ()):
                _apply_scheduled_action(runtime, act)
            step_res = runtime.step(1)
            next_tick = t + 1
            if not step_res.ok:
                raise RuntimeError(
                    f"SceneBundleRuntime.step(1) failed at tick {t} -> {next_tick}: {step_res.error}"
                )
            if next_tick in target_ticks:
                obs = runtime.get_observation(as_numpy=False)
                frame = build_viz_frame(
                    obs,
                    index_maps,
                    session_id=session_id,
                    state_epoch=state_epoch,
                    frame_seq=frame_seq,
                    host_monotonic_ns=time.monotonic_ns(),
                    delivery_kind="command_result",
                )
                validate_viz_frame(frame, scene_doc)
                frames.append(frame)
                frame_seq += 1
    finally:
        runtime.unload()

    out_path.mkdir(parents=True, exist_ok=True)
    for relpath, raw_bytes in sorted(mesh_payloads.items()):
        dest = out_path / relpath
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw_bytes)

    _write_json_atomic(out_path / "viz_scene.v1.json", scene_doc)
    frames_doc = {
        "protocol_version": VIZ_PROTOCOL_VERSION,
        "bundle_digest": scene_doc["bundle_digest"],
        "frame_count": len(frames),
        "frames": frames,
    }
    _write_json_atomic(out_path / "viz_frames.v1.json", frames_doc)

    total_shapes = len(scene_doc["static_shapes"]) + sum(
        len(link["collision_shapes"])
        for robot in scene_doc["robots"]
        for link in robot["links"]
    )
    max_contacts = max((len(f["contacts"]) for f in frames), default=0)
    sample_doc = {
        "protocol_version": VIZ_PROTOCOL_VERSION,
        "sample_id": sample_id or bundle_path.name,
        "title": title or bundle_path.name,
        "description": description or "",
        "bundle_digest": scene_doc["bundle_digest"],
        "build_real_precision": scene_doc["build_real_precision"],
        "preview_f32": scene_doc["preview_f32"],
        "scene_relpath": "viz_scene.v1.json",
        "frames_relpath": "viz_frames.v1.json",
        "frame_count": len(frames),
        "ticks": [f["tick"] for f in frames],
        "summary": {
            "robot_count": len(scene_doc["robots"]),
            "link_count": sum(len(r["links"]) for r in scene_doc["robots"]),
            "joint_count": sum(len(r["joints"]) for r in scene_doc["robots"]),
            "collision_shape_count": total_shapes,
            "unique_mesh_count": len(scene_doc["mesh_assets"]),
            "terrain_box_count": len(scene_doc["terrain_boxes"]),
            "camera_count": len(scene_doc["cameras"]),
            "attachment_pad_count": sum(len(r["attachment_pads"]) for r in scene_doc["robots"]),
            "max_contact_count": max_contacts,
        },
    }
    _write_json_atomic(out_path / "viz_sample.v1.json", sample_doc)
    return sample_doc


def write_viz_catalog(catalog_path: str | Path, entries: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Write an offline sample catalog JSON consumed by visualization clients."""
    doc = {
        "protocol_version": VIZ_PROTOCOL_VERSION,
        "samples": list(entries),
    }
    _write_json_atomic(Path(catalog_path).resolve(), doc)
    return doc
