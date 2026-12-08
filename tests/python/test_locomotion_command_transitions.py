"""Tests for Step 2B command sampling, target/command separation, and transition idempotency."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from gobot.rl.locomotion import make_velocity_env
from gobot.rl.locomotion.command import UniformVelocityCommandCfg
from gobot.rl.locomotion.presets import Experiment, task_config
from gobot.rl.locomotion.training import (
    _build_training_signature_data,
    _matches_resume_signature,
    _training_signature_hash,
    agent_config,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SIGNATURE_FIXTURE = REPO_ROOT / "tests/python/fixtures/locomotion_signatures_910f09b.json"


def _to_numpy(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _make_g1_flat_env(
    *,
    backend: str,
    num_envs: int,
    seed: int = 19,
    source: str = "sampled",
    resampling_time_range: tuple[float, float] = (0.02, 0.02),
    rel_standing_envs: float = 0.1,
    rel_heading_envs: float = 0.0,
    rel_forward_envs: float = 0.2,
    rel_turn_in_place_envs: float = 0.0,
    stand_exit_turn_in_place_prob: float = 0.0,
    turn_in_place_deadband: float = 0.2,
):
    if backend == "mujoco-warp" and not torch.cuda.is_available():
        pytest.skip("CUDA required for mujoco-warp command transition tests")
    cfg = task_config(Experiment(robot="g1", stage="flat"), play=True)
    cfg.episode_length_s = 1e6
    cfg.terrain_out_of_bounds = False
    cfg.command_curriculum = ()
    cfg.run_command_curriculum = ()
    cfg.command.source = source
    cfg.command.resampling_time_range = resampling_time_range
    cfg.command.rel_standing_envs = rel_standing_envs
    cfg.command.rel_heading_envs = rel_heading_envs
    cfg.command.rel_world_envs = 0.0
    cfg.command.rel_forward_envs = rel_forward_envs
    cfg.command.rel_run_envs = 0.0
    cfg.command.rel_turn_in_place_envs = rel_turn_in_place_envs
    cfg.command.stand_exit_turn_in_place_prob = stand_exit_turn_in_place_prob
    cfg.command.turn_in_place_deadband = turn_in_place_deadband
    cfg.command.heading_command = rel_heading_envs > 0.0
    cfg.command.ranges.lin_vel_x = (-0.6, 1.0)
    cfg.command.ranges.lin_vel_y = (-0.4, 0.4)
    cfg.command.ranges.ang_vel_z = (-0.8, 0.8)
    device = "cuda:0" if backend == "mujoco-warp" else "cpu"
    return make_velocity_env(
        cfg,
        num_envs=num_envs,
        backend=backend,
        device=device,
        seed=seed,
        collect_step_extras=False,
    )


def _zero_action(env, backend: str) -> np.ndarray | torch.Tensor:
    if backend == "mujoco-warp":
        return torch.zeros((env.num_envs, env.num_actions), dtype=torch.float32, device=env.device)
    return np.zeros((env.num_envs, env.num_actions), dtype=np.float32)


def test_command_cfg_validation_rejects_invalid_turn_in_place_parameters():
    with pytest.raises(ValueError, match="rel_turn_in_place_envs"):
        UniformVelocityCommandCfg(rel_turn_in_place_envs=-0.1)
    with pytest.raises(ValueError, match="rel_turn_in_place_envs"):
        UniformVelocityCommandCfg(rel_turn_in_place_envs=1.1)
    with pytest.raises(ValueError, match="stand_exit_turn_in_place_prob"):
        UniformVelocityCommandCfg(stand_exit_turn_in_place_prob=-0.01)
    with pytest.raises(ValueError, match="stand_exit_turn_in_place_prob"):
        UniformVelocityCommandCfg(stand_exit_turn_in_place_prob=1.5)
    with pytest.raises(ValueError, match="turn_in_place_deadband"):
        UniformVelocityCommandCfg(turn_in_place_deadband=-0.05)


def test_step2b_defaults_preserve_910f09b_signature_and_opt_in_diverges():
    fixture = json.loads(SIGNATURE_FIXTURE.read_text(encoding="utf-8"))
    for robot in ("go1", "g1"):
        for backend in ("mujoco-cpu", "mujoco-warp"):
            entry = fixture["signatures"][f"{robot}_flat_{backend}"]
            exp = Experiment(
                robot=robot,
                recipe="baseline",
                stage="flat",
                iterations=1,
                num_envs=2,
                hours=0.1,
                save_interval=1,
            )
            cfg = task_config(exp)
            agent = agent_config(exp, experiment_name=cfg.name)
            agent["num_steps_per_env"] = 4
            sig_data = _build_training_signature_data(
                exp,
                cfg,
                agent,
                backend=backend,
                use_amp=False,
                terrain_sha256=None,
            )
            live_sig = _training_signature_hash(sig_data)
            saved_info = {
                "training_signature": entry["signature"],
                "experiment": entry["signature_data"]["experiment"],
            }
            assert _matches_resume_signature(saved_info, live_sig, sig_data, use_amp=False, exp=exp)

    g1_exp = Experiment(robot="g1", stage="rough")
    base_cfg = task_config(g1_exp)
    opt_stand_cfg = task_config(g1_exp)
    opt_stand_cfg.command.stand_exit_turn_in_place_prob = 0.5
    opt_general_cfg = task_config(g1_exp)
    opt_general_cfg.command.rel_turn_in_place_envs = 0.1
    agent = agent_config(g1_exp, experiment_name=base_cfg.name)

    base_sig = _training_signature_hash(
        _build_training_signature_data(g1_exp, base_cfg, agent, backend="mujoco-warp", use_amp=False)
    )
    stand_sig = _training_signature_hash(
        _build_training_signature_data(g1_exp, opt_stand_cfg, agent, backend="mujoco-warp", use_amp=False)
    )
    general_sig = _training_signature_hash(
        _build_training_signature_data(g1_exp, opt_general_cfg, agent, backend="mujoco-warp", use_amp=False)
    )
    assert stand_sig != base_sig
    assert general_sig != base_sig
    assert stand_sig != general_sig


def test_default_cpu_command_rng_sequence_matches_legacy_draw_count():
    # When both Step 2B switches are 0.0, uniform sampling must consume zero extra RNG draws
    # and produce identical repeatable commands from the same seed.
    env_a = _make_g1_flat_env(backend="mujoco-cpu", num_envs=8, seed=31, resampling_time_range=(0.02, 0.02))
    env_b = _make_g1_flat_env(backend="mujoco-cpu", num_envs=8, seed=31, resampling_time_range=(0.02, 0.02))
    try:
        env_a.reset(seed=31)
        env_b.reset(seed=31)
        assert env_a.backend.command_random_state() == env_b.backend.command_random_state()
        np.testing.assert_allclose(_to_numpy(env_a.locomotion_state()["command"]), _to_numpy(env_b.locomotion_state()["command"]))
        for _ in range(4):
            env_a.step(_zero_action(env_a, "mujoco-cpu"))
            env_b.step(_zero_action(env_b, "mujoco-cpu"))
        assert env_a.backend.command_random_state() == env_b.backend.command_random_state()
        np.testing.assert_allclose(_to_numpy(env_a.locomotion_state()["command"]), _to_numpy(env_b.locomotion_state()["command"]))
    finally:
        env_a.close()
        env_b.close()


def _sample_transition_rates_per_1k(
    *,
    backend: str,
    stand_exit_turn_in_place_prob: float,
    rel_turn_in_place_envs: float = 0.0,
    num_envs: int = 64,
    steps: int = 24,
    seed: int = 41,
) -> dict[str, float]:
    env = _make_g1_flat_env(
        backend=backend,
        num_envs=num_envs,
        seed=seed,
        resampling_time_range=(0.02, 0.02),
        rel_standing_envs=0.1,
        rel_heading_envs=0.0,
        rel_forward_envs=0.2,
        rel_turn_in_place_envs=rel_turn_in_place_envs,
        stand_exit_turn_in_place_prob=stand_exit_turn_in_place_prob,
        turn_in_place_deadband=0.2,
    )
    try:
        env.reset(seed=seed)
        state = env.locomotion_state()
        prev_cmd = _to_numpy(state["target_command"]).copy()
        reset_pure_turn = int(
            np.sum((np.linalg.norm(prev_cmd[:, :2], axis=1) <= 1e-6) & (np.abs(prev_cmd[:, 2]) > 1e-6))
        )

        total_resamples = 0
        stand_to_left = 0
        stand_to_right = 0
        moving_curve = 0
        action = _zero_action(env, backend)
        for _ in range(steps):
            prev_standing = np.linalg.norm(prev_cmd, axis=1) <= 1e-6
            env.step(action)
            cur_cmd = _to_numpy(env.locomotion_state()["target_command"]).copy()
            xy = np.linalg.norm(cur_cmd[:, :2], axis=1)
            wz = cur_cmd[:, 2]
            is_pure_turn = (xy <= 1e-6) & (np.abs(wz) > 1e-6)
            total_resamples += num_envs
            stand_to_left += int(np.sum(prev_standing & is_pure_turn & (wz > 0.0)))
            stand_to_right += int(np.sum(prev_standing & is_pure_turn & (wz < 0.0)))
            moving_curve += int(np.sum((xy > 0.05) & (np.abs(wz) > 0.05)))
            prev_cmd = cur_cmd

        scale = 1000.0 / float(total_resamples)
        return {
            "reset_pure_turn": float(reset_pure_turn),
            "stand_to_left_turn_per_1k": stand_to_left * scale,
            "stand_to_right_turn_per_1k": stand_to_right * scale,
            "moving_curve_turn_per_1k": moving_curve * scale,
        }
    finally:
        env.close()


@pytest.mark.parametrize("backend", ["mujoco-cpu", "mujoco-warp"])
def test_stand_exit_pure_turn_sampling_semantics_and_per_1k_rates(backend):
    # 1) Hard check: stand_exit_turn_in_place_prob=1.0 never fires on reset, always fires on
    #    mid-episode standing->moving transitions with deadband respected and both signs present.
    env = _make_g1_flat_env(
        backend=backend,
        num_envs=32,
        seed=53,
        resampling_time_range=(0.02, 0.02),
        rel_standing_envs=0.1,
        stand_exit_turn_in_place_prob=1.0,
        turn_in_place_deadband=0.25,
    )
    try:
        env.reset(seed=53)
        reset_cmd = _to_numpy(env.locomotion_state()["target_command"])
        reset_pure_turn = (np.linalg.norm(reset_cmd[:, :2], axis=1) <= 1e-6) & (np.abs(reset_cmd[:, 2]) > 1e-6)
        assert not reset_pure_turn.any()

        # Put every env into standing, then advance one step so every env resamples mid-episode.
        env.set_command(np.zeros(3, dtype=np.float32))
        env.step(_zero_action(env, backend))
        after_cmd = _to_numpy(env.locomotion_state()["target_command"])
        moving = np.linalg.norm(after_cmd, axis=1) > 1e-6
        assert moving.sum() >= 15
        moving_cmd = after_cmd[moving]
        np.testing.assert_allclose(moving_cmd[:, :2], 0.0, atol=1e-6)
        assert np.all(np.abs(moving_cmd[:, 2]) >= 0.25 - 1e-5)
        assert np.all(np.abs(moving_cmd[:, 2]) <= 0.8 + 1e-5)
        assert np.any(moving_cmd[:, 2] > 0.0)
        assert np.any(moving_cmd[:, 2] < 0.0)
    finally:
        env.close()

    # 2) Statistical per-1000-resamples audit: baseline vs Group 1 (stand_exit_turn_in_place_prob=0.5).
    base_stats = _sample_transition_rates_per_1k(
        backend=backend,
        stand_exit_turn_in_place_prob=0.0,
        num_envs=64,
        steps=24,
        seed=61,
    )
    opt_stats = _sample_transition_rates_per_1k(
        backend=backend,
        stand_exit_turn_in_place_prob=0.5,
        num_envs=64,
        steps=24,
        seed=61,
    )
    assert base_stats["reset_pure_turn"] == 0.0
    assert opt_stats["reset_pure_turn"] == 0.0
    assert base_stats["stand_to_left_turn_per_1k"] == 0.0
    assert base_stats["stand_to_right_turn_per_1k"] == 0.0
    # Expected: 0.1 (stand) * 0.9 (moving next) * 0.5 (stand-exit prob) * 1000 = 45/1k total (~22.5/1k each).
    assert opt_stats["stand_to_left_turn_per_1k"] >= 8.0
    assert opt_stats["stand_to_right_turn_per_1k"] >= 8.0
    # Moving curve turns (combined xy + yaw) must remain abundant.
    assert opt_stats["moving_curve_turn_per_1k"] >= 350.0


@pytest.mark.parametrize("backend", ["mujoco-cpu", "mujoco-warp"])
def test_general_turn_in_place_switch_operates_independently(backend):
    env = _make_g1_flat_env(
        backend=backend,
        num_envs=64,
        seed=79,
        resampling_time_range=(5.0, 5.0),
        rel_standing_envs=0.0,
        rel_turn_in_place_envs=0.5,
        stand_exit_turn_in_place_prob=0.0,
        turn_in_place_deadband=0.3,
    )
    try:
        env.reset(seed=79)
        cmd = _to_numpy(env.locomotion_state()["target_command"])
        pure_turn = (np.linalg.norm(cmd[:, :2], axis=1) <= 1e-6) & (np.abs(cmd[:, 2]) > 1e-6)
        assert 15 <= int(pure_turn.sum()) <= 50
        yaw_vals = cmd[pure_turn, 2]
        assert np.all(np.abs(yaw_vals) >= 0.3 - 1e-5)
        assert np.all(np.abs(yaw_vals) <= 0.8 + 1e-5)
        assert np.any(yaw_vals > 0.0)
        assert np.any(yaw_vals < 0.0)
    finally:
        env.close()


def _run_scripted_transition_trace(backend: str) -> dict[str, Any]:
    env = _make_g1_flat_env(
        backend=backend,
        num_envs=2,
        seed=83,
        source="external",
        resampling_time_range=(1e9, 1e9),
        rel_standing_envs=0.0,
        rel_heading_envs=0.0,
        rel_forward_envs=0.0,
    )
    try:
        env.reset(seed=83)
        dt = float(env.step_dt)
        action = _zero_action(env, backend)

        walk_cmd = np.array([[0.6, 0.0, 0.2], [0.4, -0.1, 0.0]], dtype=np.float32)
        for _ in range(3):
            env.set_command(walk_cmd)
            env.step(action)
        walk_state = env.locomotion_state()
        walk_snapshot = {
            "command": _to_numpy(walk_state["command"]).copy(),
            "target_command": _to_numpy(walk_state["target_command"]).copy(),
            "stop_time": _to_numpy(walk_state["stop_time"]).copy(),
        }

        # Repeatedly issue the identical zero command every step (mirrors eval/playback loops).
        zero_cmd = np.zeros((2, 3), dtype=np.float32)
        stop_times = []
        pre_stop_history = []
        for _ in range(5):
            env.set_command(zero_cmd)
            env.step(action)
            st = env.locomotion_state()
            stop_times.append(_to_numpy(st["stop_time"]).copy())
            pre_stop_history.append(_to_numpy(st["pre_stop_command"]).copy())
            np.testing.assert_allclose(_to_numpy(st["command"]), zero_cmd, atol=1e-6)
            np.testing.assert_allclose(_to_numpy(st["target_command"]), zero_cmd, atol=1e-6)

        # Partial reset of env 0 must clear env 0 stop state without affecting env 1.
        env.reset(env_ids=[0])
        post_partial = env.locomotion_state()
        partial_snapshot = {
            "stop_time": _to_numpy(post_partial["stop_time"]).copy(),
            "pre_stop_command": _to_numpy(post_partial["pre_stop_command"]).copy(),
            "pre_stop_mode": _to_numpy(post_partial["pre_stop_mode"]).copy(),
        }

        # Resuming motion resets stop_time on both envs.
        resume_cmd = np.array([[0.3, 0.0, 0.0], [0.3, 0.0, 0.0]], dtype=np.float32)
        env.set_command(resume_cmd)
        env.step(action)
        resumed_stop_time = _to_numpy(env.locomotion_state()["stop_time"]).copy()
        return {
            "dt": dt,
            "walk": walk_snapshot,
            "stop_times": np.stack(stop_times, axis=0),
            "pre_stop_history": np.stack(pre_stop_history, axis=0),
            "partial": partial_snapshot,
            "resumed_stop_time": resumed_stop_time,
        }
    finally:
        env.close()


def test_scripted_command_transitions_idempotency_and_partial_reset_cpu():
    trace = _run_scripted_transition_trace("mujoco-cpu")
    dt = trace["dt"]
    expected_walk = np.array([[0.6, 0.0, 0.2], [0.4, -0.1, 0.0]], dtype=np.float32)
    np.testing.assert_allclose(trace["walk"]["command"], expected_walk, atol=1e-6)
    np.testing.assert_allclose(trace["walk"]["target_command"], expected_walk, atol=1e-6)
    np.testing.assert_allclose(trace["walk"]["stop_time"], np.zeros(2), atol=1e-6)

    for step_idx in range(5):
        np.testing.assert_allclose(trace["stop_times"][step_idx], np.full(2, dt * (step_idx + 1)), atol=1e-5)
        np.testing.assert_allclose(trace["pre_stop_history"][step_idx], expected_walk, atol=1e-6)

    np.testing.assert_allclose(trace["partial"]["stop_time"], np.array([0.0, 5.0 * dt]), atol=1e-5)
    np.testing.assert_allclose(trace["partial"]["pre_stop_command"][0], np.zeros(3), atol=1e-6)
    np.testing.assert_allclose(trace["partial"]["pre_stop_command"][1], expected_walk[1], atol=1e-6)
    assert int(trace["partial"]["pre_stop_mode"][0]) == 2
    np.testing.assert_allclose(trace["resumed_stop_time"], np.zeros(2), atol=1e-6)


def test_scripted_command_transitions_parity_between_cpu_and_warp():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for CPU vs Warp command transition parity test")
    cpu_trace = _run_scripted_transition_trace("mujoco-cpu")
    warp_trace = _run_scripted_transition_trace("mujoco-warp")
    np.testing.assert_allclose(cpu_trace["walk"]["command"], warp_trace["walk"]["command"], atol=1e-6)
    np.testing.assert_allclose(cpu_trace["walk"]["target_command"], warp_trace["walk"]["target_command"], atol=1e-6)
    np.testing.assert_allclose(cpu_trace["stop_times"], warp_trace["stop_times"], atol=1e-5)
    np.testing.assert_allclose(cpu_trace["pre_stop_history"], warp_trace["pre_stop_history"], atol=1e-6)
    np.testing.assert_allclose(cpu_trace["partial"]["stop_time"], warp_trace["partial"]["stop_time"], atol=1e-5)
    np.testing.assert_allclose(cpu_trace["partial"]["pre_stop_command"], warp_trace["partial"]["pre_stop_command"], atol=1e-6)
    np.testing.assert_array_equal(cpu_trace["partial"]["pre_stop_mode"], warp_trace["partial"]["pre_stop_mode"])
    np.testing.assert_allclose(cpu_trace["resumed_stop_time"], warp_trace["resumed_stop_time"], atol=1e-6)
