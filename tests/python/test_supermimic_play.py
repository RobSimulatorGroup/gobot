"""Tests for SuperMimic policy stripping and Editor Play showcase runtime."""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import pytest
import torch

from examples.g1_supermimic.export_policy import FORMAT, export_policy
from gobot.rl.supermimic.play.playback import (
    create as create_playback,
    resolve_device_and_backend,
)
from gobot.rl.supermimic.training import source_identity

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT / "examples/g1_supermimic"


def test_play_subpackage_does_not_alter_supermimic_source_identity():
    ident = source_identity()
    assert "replay.py" in ident
    assert not any(
        name.startswith("play") or "editor_play" in name or "playback" in name
        for name in ident
    )


def test_example_play_script_is_self_contained():
    play_script = (PROJECT / "play.py").read_text(encoding="utf-8")
    assert "class Script(gobot.NodeScript):" in play_script
    assert "editor_play" not in play_script
    assert not (ROOT / "python/gobot/rl/supermimic/play/editor_play.py").exists()


def test_resolve_device_and_backend_prefers_cpu_for_single_env_auto():
    assert resolve_device_and_backend("auto") == ("cpu", "mujoco-cpu")
    assert resolve_device_and_backend("cpu") == ("cpu", "mujoco-cpu")
    assert resolve_device_and_backend("cuda:0") == ("cuda:0", "mujoco-warp")
    assert resolve_device_and_backend("cuda:0", "mujoco-cpu") == ("cuda:0", "mujoco-cpu")


def test_export_policy_strips_training_state_and_preserves_actor_weights(tmp_path):
    src = tmp_path / "latest.pt"
    out = tmp_path / "policy.pt"
    actor = {
        "layer.weight": torch.randn(8, 4),
        "layer.bias": torch.randn(8),
    }
    full = {
        "format": FORMAT,
        "signature": "training-only-signature",
        "config": {"actor_obs": "rep_state", "history_length": 1},
        "identity": {"scene": "fnv1a64:deadbeef", "profile": "0" * 64},
        "counters": {"control_steps": 100000},
        "actor": actor,
        "critic": {"v.weight": torch.randn(1, 8)},
        "dynamics": {"d.weight": torch.randn(8, 8)},
        "actor_optimizers": [{"step": 100}],
        "rank_states": [{"rank": 0}],
    }
    torch.save(full, src)

    summary = export_policy(src, out)
    assert summary["actor_tensors"] == 2
    assert summary["output_bytes"] < summary["source_bytes"]

    stripped = torch.load(out, map_location="cpu", weights_only=True)
    assert stripped["format"] == FORMAT
    assert stripped["policy_only"] is True
    assert stripped["source_checkpoint_sha256"] == summary["source_checkpoint_sha256"]
    assert "signature" not in stripped
    assert "critic" not in stripped
    assert "dynamics" not in stripped
    assert "actor_optimizers" not in stripped
    assert "rank_states" not in stripped
    for key, tensor in actor.items():
        assert torch.equal(stripped["actor"][key], tensor)

    with pytest.raises(FileExistsError):
        export_policy(src, out)


@pytest.mark.skipif(
    not (PROJECT / "assets/supermimic/policy.pt").is_file()
    or not (PROJECT / "assets/supermimic/demo_motions/manifest.json").is_file(),
    reason="local SuperMimic showcase assets not installed",
)
def test_supermimic_showcase_playback_and_editor_scene_smoke():
    import gobot

    # 1. Verify portable presentation scene loads cleanly with Policy & Reference robots.
    play_cfg = json.loads((PROJECT / "play.json").read_text(encoding="utf-8"))
    ctx = gobot.app.create_context()
    try:
        ctx.set_project_path(str(PROJECT))
        root = ctx.load_scene("res://world.jscn")
        assert root is not None
        assert root.find("Policy") is not None
        assert root.find("Reference") is not None
        assert len(play_cfg["link_names"]) == 30
    finally:
        ctx.clear_scene()

    # 2. Verify SuperMimicPolicy provider runs real steps on CPU and transitions clips cleanly.
    provider = create_playback(
        PROJECT / "assets/supermimic/policy.pt",
        PROJECT / "assets/supermimic/demo_motions",
        PROJECT,
        device="cpu",
        backend="mujoco-cpu",
        clip_index=0,
        auto_cycle=True,
        hold_seconds=0.04,
    )
    try:
        assert provider.num_clips == 8
        assert provider.arrays["policy"].shape == (1, 30, 7)
        assert provider.arrays["reference"].shape == (1, 30, 7)
        assert np.isfinite(provider.arrays["policy"]).all()
        assert np.isfinite(provider.arrays["reference"]).all()

        provider.step(nsteps=5)
        status = provider.arrays["status"][0]
        assert int(status[0]) == 0
        assert int(status[2]) == 5
        assert status[5] < 0.25  # pelvis tracking error bounded
        assert status[8] == 0.0  # not failed
        assert np.isfinite(provider.arrays["policy"]).all()

        # Verify CPU playback publishes non-empty, finite contact force snapshots.
        contact_snap = provider.contact_snapshot((0,))
        assert contact_snap is not None
        assert contact_snap["pairs"].ndim == 2 and contact_snap["pairs"].shape[1] == 16
        assert contact_snap["pairs"].shape[0] > 0
        assert np.isfinite(contact_snap["pairs"]).all()
    finally:
        provider.close()

    # 3. Verify AsyncSimulationSession works end-to-end with the worker factory.
    recipe = gobot.sim.SimulationRuntimeSpec(
        "gobot.rl.supermimic.play.playback:create",
        {
            "checkpoint": str(PROJECT / "assets/supermimic/policy.pt"),
            "library": str(PROJECT / "assets/supermimic/demo_motions"),
            "project_path": str(PROJECT),
            "scene": "res://g1_29dof_flat_scene.jscn",
            "device": "cpu",
            "backend": "mujoco-cpu",
        },
    )
    session = gobot.sim.AsyncSimulationSession(
        recipe,
        fields=("policy", "reference", "status"),
        environments=(0,),
        max_hz=50,
    )
    try:
        deadline = time.monotonic() + 30.0
        while not session.ready and time.monotonic() < deadline:
            session.poll()
            time.sleep(0.02)
        assert session.ready, "AsyncSimulationSession failed to become ready"
        assert session.submit(nsteps=2)
        snapshot = None
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            completion = session.poll()
            if completion is not None and completion.snapshot is not None:
                snap = completion.snapshot
                if "status" in snap.fields and int(np.asarray(snap.buffer("status"))[0, 2]) >= 2:
                    snapshot = snap
                    break
            time.sleep(0.02)
        assert snapshot is not None
        assert np.asarray(snapshot.buffer("policy")).shape == (1, 30, 7)
        assert np.asarray(snapshot.buffer("reference")).shape == (1, 30, 7)
        assert len(snapshot.contacts) > 0
        foot_fz = sum(
            float(c.force[2]) for c in snapshot.contacts if "ankle_roll" in c.body.link_name
        )
        assert foot_fz > 50.0  # G1 standing weight supported by upward ground contact force
        assert all(
            c.body.robot_name == "g1_29dof" and np.isfinite(c.force).all() and c.normal_impulse >= 0.0
            for c in snapshot.contacts
        )
    finally:
        session.shutdown()
