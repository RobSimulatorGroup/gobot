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
    stand_exit_run_prob: float = 0.0,
    stand_exit_run_velocity_x: tuple[float, float] = (1.2, 2.2),
    stand_exit_run_start_step: int = 0,
    turn_in_place_deadband: float = 0.2,
    rel_low_speed_straight_envs: float = 0.0,
    low_speed_straight_speed_range: tuple[float, float] = (0.08, 0.25),
    low_speed_straight_start_step: int = 0,
    rel_low_speed_envs: float = 0.0,
    low_speed_start_step: int = 0,
    low_speed_mode_probabilities: tuple[float, float, float, float] = (0.40, 0.40, 0.10, 0.10),
    low_speed_straight_range: tuple[float, float] = (0.08, 0.30),
    low_speed_straight_backward_prob: float = 0.5,
    low_speed_turn_range: tuple[float, float] = (0.18, 0.65),
    low_speed_lateral_range: tuple[float, float] = (0.15, 0.28),
    low_speed_mixed_lin_vel_x: tuple[float, float] = (-0.30, 0.40),
    low_speed_mixed_lin_vel_y: tuple[float, float] = (-0.20, 0.20),
    low_speed_mixed_ang_vel_z: tuple[float, float] = (-0.40, 0.40),
    low_speed_min_magnitude: float = 0.10,
    lin_vel_x: tuple[float, float] = (-0.6, 1.0),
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
    cfg.command.stand_exit_run_prob = stand_exit_run_prob
    cfg.command.stand_exit_run_velocity_x = stand_exit_run_velocity_x
    cfg.command.stand_exit_run_start_step = stand_exit_run_start_step
    cfg.command.turn_in_place_deadband = turn_in_place_deadband
    cfg.command.rel_low_speed_straight_envs = rel_low_speed_straight_envs
    cfg.command.low_speed_straight_speed_range = low_speed_straight_speed_range
    cfg.command.low_speed_straight_start_step = low_speed_straight_start_step
    cfg.command.rel_low_speed_envs = rel_low_speed_envs
    cfg.command.low_speed_start_step = low_speed_start_step
    cfg.command.low_speed_mode_probabilities = low_speed_mode_probabilities
    cfg.command.low_speed_straight_range = low_speed_straight_range
    cfg.command.low_speed_straight_backward_prob = low_speed_straight_backward_prob
    cfg.command.low_speed_turn_range = low_speed_turn_range
    cfg.command.low_speed_lateral_range = low_speed_lateral_range
    cfg.command.low_speed_mixed_lin_vel_x = low_speed_mixed_lin_vel_x
    cfg.command.low_speed_mixed_lin_vel_y = low_speed_mixed_lin_vel_y
    cfg.command.low_speed_mixed_ang_vel_z = low_speed_mixed_ang_vel_z
    cfg.command.low_speed_min_magnitude = low_speed_min_magnitude
    cfg.command.heading_command = rel_heading_envs > 0.0
    cfg.command.ranges.lin_vel_x = lin_vel_x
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
    with pytest.raises(ValueError, match="rel_low_speed_straight_envs"):
        UniformVelocityCommandCfg(rel_low_speed_straight_envs=-0.01)
    with pytest.raises(ValueError, match="rel_low_speed_straight_envs"):
        UniformVelocityCommandCfg(rel_low_speed_straight_envs=1.05)
    with pytest.raises(ValueError, match="low_speed_straight_speed_range"):
        UniformVelocityCommandCfg(low_speed_straight_speed_range=(0.0, 0.25))
    with pytest.raises(ValueError, match="low_speed_straight_speed_range"):
        UniformVelocityCommandCfg(low_speed_straight_speed_range=(0.30, 0.25))
    with pytest.raises(ValueError, match="low_speed_straight_start_step"):
        UniformVelocityCommandCfg(low_speed_straight_start_step=-1)
    with pytest.raises(ValueError, match="low_speed_straight_start_step"):
        UniformVelocityCommandCfg(low_speed_straight_start_step=True)
    with pytest.raises(ValueError, match="rel_low_speed_envs"):
        UniformVelocityCommandCfg(rel_low_speed_envs=-0.01)
    with pytest.raises(ValueError, match="rel_low_speed_envs"):
        UniformVelocityCommandCfg(rel_low_speed_envs=1.05)
    with pytest.raises(ValueError, match="low_speed_start_step"):
        UniformVelocityCommandCfg(low_speed_start_step=-1)
    with pytest.raises(ValueError, match="low_speed_start_step"):
        UniformVelocityCommandCfg(low_speed_start_step=False)
    with pytest.raises(ValueError, match="low_speed_mode_probabilities"):
        UniformVelocityCommandCfg(low_speed_mode_probabilities=(0.5, 0.5, 0.1))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="low_speed_mode_probabilities"):
        UniformVelocityCommandCfg(low_speed_mode_probabilities=(0.5, 0.5, 0.1, 0.0))
    with pytest.raises(ValueError, match="low_speed_turn_range"):
        UniformVelocityCommandCfg(low_speed_turn_range=(0.0, 0.5))
    with pytest.raises(ValueError, match="low_speed_lateral_range"):
        UniformVelocityCommandCfg(low_speed_lateral_range=(0.3, 0.2))
    with pytest.raises(ValueError, match="low_speed_mixed_lin_vel_x"):
        UniformVelocityCommandCfg(low_speed_mixed_lin_vel_x=(0.4, -0.1))
    with pytest.raises(ValueError, match="low_speed_straight_backward_prob"):
        UniformVelocityCommandCfg(low_speed_straight_backward_prob=1.2)
    with pytest.raises(ValueError, match="low_speed_min_magnitude"):
        UniformVelocityCommandCfg(low_speed_min_magnitude=-0.05)
    with pytest.raises(ValueError, match="stand_exit_run_prob"):
        UniformVelocityCommandCfg(stand_exit_run_prob=-0.1)
    with pytest.raises(ValueError, match="stand_exit_run_prob"):
        UniformVelocityCommandCfg(stand_exit_run_prob=1.1)
    with pytest.raises(ValueError, match="stand_exit_run_velocity_x"):
        UniformVelocityCommandCfg(stand_exit_run_velocity_x=(0.0, 2.0))
    with pytest.raises(ValueError, match="stand_exit_run_velocity_x"):
        UniformVelocityCommandCfg(stand_exit_run_velocity_x=(2.2, 1.2))
    with pytest.raises(ValueError, match="stand_exit_run_start_step"):
        UniformVelocityCommandCfg(stand_exit_run_start_step=-1)
    with pytest.raises(ValueError, match="stand_exit_run_start_step"):
        UniformVelocityCommandCfg(stand_exit_run_start_step=True)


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
    opt_low_speed_cfg = task_config(g1_exp)
    opt_low_speed_cfg.command.rel_low_speed_straight_envs = 0.07
    opt_low_speed_cfg.command.low_speed_straight_start_step = 240_000
    opt_mode_split_cfg = task_config(g1_exp)
    opt_mode_split_cfg.command.rel_low_speed_envs = 0.35
    opt_mode_split_cfg.command.low_speed_start_step = 240_000
    opt_stand_exit_run_cfg = task_config(g1_exp)
    opt_stand_exit_run_cfg.command.stand_exit_run_prob = 0.30
    opt_stand_exit_run_cfg.command.stand_exit_run_start_step = 240_000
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
    low_speed_sig = _training_signature_hash(
        _build_training_signature_data(g1_exp, opt_low_speed_cfg, agent, backend="mujoco-warp", use_amp=False)
    )
    mode_split_sig = _training_signature_hash(
        _build_training_signature_data(g1_exp, opt_mode_split_cfg, agent, backend="mujoco-warp", use_amp=False)
    )
    stand_exit_run_sig = _training_signature_hash(
        _build_training_signature_data(g1_exp, opt_stand_exit_run_cfg, agent, backend="mujoco-warp", use_amp=False)
    )
    assert stand_sig != base_sig
    assert general_sig != base_sig
    assert stand_sig != general_sig
    assert low_speed_sig != base_sig
    assert low_speed_sig != stand_sig
    assert mode_split_sig != base_sig
    assert mode_split_sig != low_speed_sig
    assert stand_exit_run_sig != base_sig
    assert stand_exit_run_sig != mode_split_sig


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


@pytest.mark.parametrize("backend", ["mujoco-cpu", "mujoco-warp"])
def test_low_speed_straight_sampling_preserves_branches_disables_heading_and_gates_start_step(backend):
    # 1) With prob=1.0 on ordinary mixed moving pool and rel_heading_envs=1.0:
    #    - ordinary mixed commands become symmetric low-speed straight in [0.08, 0.25], vy=wz=0
    #    - heading tracking stays disabled on subsequent steps (wz stays strictly 0.0)
    #    - standing, dedicated forward (>=0.3), and stand-exit pure turn remain intact.
    env = _make_g1_flat_env(
        backend=backend,
        num_envs=64,
        seed=97,
        resampling_time_range=(5.0, 5.0),
        rel_standing_envs=0.1,
        rel_heading_envs=1.0,
        rel_forward_envs=0.2,
        rel_turn_in_place_envs=0.0,
        stand_exit_turn_in_place_prob=1.0,
        rel_low_speed_straight_envs=1.0,
        low_speed_straight_speed_range=(0.08, 0.25),
        low_speed_straight_start_step=0,
    )
    try:
        env.reset(seed=97)
        cmd0 = _to_numpy(env.locomotion_state()["command"]).copy()
        standing = np.linalg.norm(cmd0, axis=1) <= 1e-6
        forward_fast = (cmd0[:, 0] >= 0.3 - 1e-5) & (np.abs(cmd0[:, 1]) <= 1e-6) & (np.abs(cmd0[:, 2]) <= 1e-6)
        slow_straight = (
            (np.abs(cmd0[:, 0]) >= 0.08 - 1e-5)
            & (np.abs(cmd0[:, 0]) <= 0.25 + 1e-5)
            & (np.abs(cmd0[:, 1]) <= 1e-6)
            & (np.abs(cmd0[:, 2]) <= 1e-6)
        )
        # Every single env must fall cleanly into standing, dedicated forward, or slow straight.
        assert np.all(standing | forward_fast | slow_straight)
        assert int(forward_fast.sum()) >= 3
        assert int(slow_straight.sum()) >= 25
        assert np.any(cmd0[slow_straight, 0] > 0.0)
        assert np.any(cmd0[slow_straight, 0] < 0.0)

        # Advance 3 control steps while holding the command: heading_command=True must NOT write wz.
        action = _zero_action(env, backend)
        for _ in range(3):
            env.step(action)
            cmd_now = _to_numpy(env.locomotion_state()["command"])
            np.testing.assert_allclose(cmd_now[slow_straight, 1], 0.0, atol=1e-6)
            np.testing.assert_allclose(cmd_now[slow_straight, 2], 0.0, atol=1e-6)
            np.testing.assert_allclose(cmd_now[slow_straight, 0], cmd0[slow_straight, 0], atol=1e-6)
    finally:
        env.close()

    # 2) Stand-exit pure turn (prob=1.0) must NEVER be overwritten by low-speed straight (prob=1.0).
    env_se = _make_g1_flat_env(
        backend=backend,
        num_envs=32,
        seed=101,
        resampling_time_range=(0.02, 0.02),
        rel_standing_envs=0.1,
        rel_heading_envs=1.0,
        rel_forward_envs=0.2,
        stand_exit_turn_in_place_prob=1.0,
        turn_in_place_deadband=0.25,
        rel_low_speed_straight_envs=1.0,
        low_speed_straight_speed_range=(0.08, 0.25),
        low_speed_straight_start_step=0,
    )
    try:
        env_se.reset(seed=101)
        env_se.set_command(np.zeros(3, dtype=np.float32))
        env_se.step(_zero_action(env_se, backend))
        after = _to_numpy(env_se.locomotion_state()["target_command"])
        moving = np.linalg.norm(after, axis=1) > 1e-6
        assert int(moving.sum()) >= 15
        np.testing.assert_allclose(after[moving, :2], 0.0, atol=1e-6)
        assert np.all(np.abs(after[moving, 2]) >= 0.25 - 1e-5)
    finally:
        env_se.close()

    # 3) start_step gating: before start_step=4 consumes zero extra RNG & matches prob=0.0 exactly;
    #    at step >= 4 activates low-speed straight sampling immediately on both CPU and Warp.
    #    Run sequentially because WarpVelocityEnv seeds global torch RNG on reset(seed=...).
    ref_trace: list[np.ndarray] = []
    env_ref = _make_g1_flat_env(
        backend=backend,
        num_envs=32,
        seed=109,
        resampling_time_range=(0.02, 0.02),
        rel_standing_envs=0.0,
        rel_heading_envs=0.3,
        rel_forward_envs=0.0,
        rel_low_speed_straight_envs=0.0,
    )
    try:
        env_ref.reset(seed=109)
        ref_trace.append(_to_numpy(env_ref.locomotion_state()["command"]).copy())
        act_ref = _zero_action(env_ref, backend)
        for _ in range(3):
            env_ref.step(act_ref)
            ref_trace.append(_to_numpy(env_ref.locomotion_state()["command"]).copy())
    finally:
        env_ref.close()

    env_gated = _make_g1_flat_env(
        backend=backend,
        num_envs=32,
        seed=109,
        resampling_time_range=(0.02, 0.02),
        rel_standing_envs=0.0,
        rel_heading_envs=0.3,
        rel_forward_envs=0.0,
        rel_low_speed_straight_envs=1.0,
        low_speed_straight_speed_range=(0.08, 0.25),
        low_speed_straight_start_step=4,
    )
    try:
        env_gated.reset(seed=109)
        np.testing.assert_allclose(
            _to_numpy(env_gated.locomotion_state()["command"]),
            ref_trace[0],
            atol=1e-6,
        )
        act_gated = _zero_action(env_gated, backend)
        for step_idx in range(3):  # common_step_counter = 1, 2, 3 (< 4)
            env_gated.step(act_gated)
            np.testing.assert_allclose(
                _to_numpy(env_gated.locomotion_state()["command"]),
                ref_trace[step_idx + 1],
                atol=1e-6,
            )
        # Step 4: common_step_counter == 4 -> activates immediately!
        env_gated.step(act_gated)
        cmd_active = _to_numpy(env_gated.locomotion_state()["command"])
        np.testing.assert_allclose(cmd_active[:, 1:], 0.0, atol=1e-6)
        assert np.all(np.abs(cmd_active[:, 0]) >= 0.08 - 1e-5)
        assert np.all(np.abs(cmd_active[:, 0]) <= 0.25 + 1e-5)
        assert np.any(cmd_active[:, 0] > 0.0)
        assert np.any(cmd_active[:, 0] < 0.0)
    finally:
        env_gated.close()


def test_low_speed_straight_signed_training_stats():
    from gobot.rl.locomotion.ops.training_log import (
        TrainingStatistics,
        low_speed_straight_signed_statistics,
        low_speed_straight_statistics,
    )
    from gobot.rl.training.distributed import DistributedTraining

    cmds = np.array(
        [
            [0.10, 0.0, 0.0],    # pos slow straight
            [0.24, 0.03, -0.02], # pos slow straight
            [-0.15, 0.0, 0.0],   # neg slow straight
            [0.02, 0.0, 0.0],    # too slow
            [0.40, 0.0, 0.0],    # too fast
            [0.15, 0.10, 0.0],   # vy too large
            [-0.15, 0.0, 0.10],  # wz too large
        ],
        dtype=np.float32,
    )
    total_np = float(low_speed_straight_statistics(np, command=cmds))
    signed_np = low_speed_straight_signed_statistics(np, command=cmds)
    assert total_np == 3.0
    np.testing.assert_allclose(signed_np, np.array([2.0, 1.0], dtype=np.float32), atol=1e-6)

    signed_th = low_speed_straight_signed_statistics(torch, command=torch.as_tensor(cmds))
    np.testing.assert_allclose(signed_th.numpy(), np.array([2.0, 1.0], dtype=np.float32), atol=1e-6)

    if not torch.cuda.is_available():
        return
    cfg = task_config(Experiment(robot="g1", stage="flat"))
    cfg.command.resampling_time_range = (0.02, 0.02)
    cfg.command.rel_standing_envs = 0.1
    cfg.command.rel_forward_envs = 0.2
    cfg.command.rel_low_speed_straight_envs = 0.5
    cfg.command.low_speed_straight_speed_range = (0.08, 0.25)
    cfg.command.low_speed_straight_start_step = 0
    cfg.domain_randomization.enabled = False
    cfg.push_enabled = False
    env = make_velocity_env(
        cfg,
        backend="mujoco-warp",
        num_envs=32,
        device="cuda:0",
        seed=23,
        collect_step_extras=False,
        collect_training_stats=True,
    )
    try:
        log = TrainingStatistics(32, env.num_actions, env._reward_term_names, cfg, "cuda:0")
        actions = torch.zeros(32, env.num_actions, device="cuda:0")
        for _ in range(10):
            state = env.step(actions)
            done = state.terminated | state.truncated
            log.record(actions, state.reward, done, state.info["training_stats"])
        summary = log.summarize(DistributedTraining("cuda:0"), env)["log"]
        assert summary["Command/low_speed_straight_pos_s"] > 0.0
        assert summary["Command/low_speed_straight_neg_s"] > 0.0
        assert summary["Command/low_speed_straight_pos_s"] + summary["Command/low_speed_straight_neg_s"] == pytest.approx(
            summary["Command/low_speed_straight_s"], abs=1e-5
        )
    finally:
        env.close()


@pytest.mark.parametrize("backend", ["mujoco-cpu", "mujoco-warp"])
def test_low_speed_mode_split_sampling_all_modes_heading_off_and_start_step_gate(backend):
    # 1) All 4 low-speed modes covered with exact zero cross-axes, heading disabled, and
    #    standing + dedicated forward branches preserved.
    env = _make_g1_flat_env(
        backend=backend,
        num_envs=128,
        seed=131,
        resampling_time_range=(5.0, 5.0),
        rel_standing_envs=0.1,
        rel_heading_envs=1.0,
        rel_forward_envs=0.2,
        rel_turn_in_place_envs=0.0,
        stand_exit_turn_in_place_prob=1.0,
        rel_low_speed_envs=1.0,
        low_speed_start_step=0,
        low_speed_mode_probabilities=(0.35, 0.35, 0.15, 0.15),
        low_speed_straight_range=(0.08, 0.30),
        low_speed_straight_backward_prob=0.5,
        low_speed_turn_range=(0.18, 0.65),
        low_speed_lateral_range=(0.15, 0.28),
        low_speed_mixed_lin_vel_x=(-0.30, 0.40),
        low_speed_mixed_lin_vel_y=(-0.20, 0.20),
        low_speed_mixed_ang_vel_z=(-0.40, 0.40),
        low_speed_min_magnitude=0.10,
    )
    try:
        env.reset(seed=131)
        cmd0 = _to_numpy(env.locomotion_state()["command"]).copy()
        standing = np.linalg.norm(cmd0, axis=1) <= 1e-6
        vx0 = np.abs(cmd0[:, 0]) <= 1e-6
        vy0 = np.abs(cmd0[:, 1]) <= 1e-6
        wz0 = np.abs(cmd0[:, 2]) <= 1e-6
        forward_fast = (cmd0[:, 0] >= 0.3 - 1e-5) & vy0 & wz0
        slow_straight = (np.abs(cmd0[:, 0]) >= 0.08 - 1e-5) & (np.abs(cmd0[:, 0]) <= 0.30 + 1e-5) & vy0 & wz0
        slow_turn = vx0 & vy0 & (np.abs(cmd0[:, 2]) >= 0.18 - 1e-5) & (np.abs(cmd0[:, 2]) <= 0.65 + 1e-5)
        slow_lat = vx0 & wz0 & (np.abs(cmd0[:, 1]) >= 0.15 - 1e-5) & (np.abs(cmd0[:, 1]) <= 0.28 + 1e-5)
        mag = np.hypot(cmd0[:, 0], cmd0[:, 1]) + np.abs(cmd0[:, 2])
        slow_mixed = (
            (~standing)
            & (~forward_fast)
            & (~slow_straight)
            & (~slow_turn)
            & (~slow_lat)
            & (mag >= 0.10 - 1e-5)
            & (cmd0[:, 0] >= -0.6 - 1e-5)
            & (cmd0[:, 0] <= 1.0 + 1e-5)
            & (np.abs(cmd0[:, 1]) <= 0.4 + 1e-5)
            & (np.abs(cmd0[:, 2]) <= 0.8 + 1e-5)
        )
        assert np.all(standing | forward_fast | slow_straight | slow_turn | slow_lat | slow_mixed)
        assert int(slow_straight.sum()) >= 12
        assert np.any(cmd0[slow_straight, 0] > 0.0)
        assert np.any(cmd0[slow_straight, 0] < 0.0)
        assert int(slow_turn.sum()) >= 12
        assert np.any(cmd0[slow_turn, 2] > 0.0)
        assert np.any(cmd0[slow_turn, 2] < 0.0)
        assert int(slow_lat.sum()) >= 4
        assert np.any(cmd0[slow_lat, 1] > 0.0)
        assert np.any(cmd0[slow_lat, 1] < 0.0)
        assert int(slow_mixed.sum()) >= 4

        # Heading control must stay disabled for all low-speed modes across subsequent steps.
        action = _zero_action(env, backend)
        low_any = slow_straight | slow_turn | slow_lat | slow_mixed
        for _ in range(3):
            env.step(action)
            cmd_now = _to_numpy(env.locomotion_state()["command"])
            np.testing.assert_allclose(cmd_now[low_any], cmd0[low_any], atol=1e-6)
    finally:
        env.close()

    # 2) Stand-exit pure turn (prob=1.0) must NEVER be overwritten by rel_low_speed_envs=1.0.
    env_se = _make_g1_flat_env(
        backend=backend,
        num_envs=32,
        seed=137,
        resampling_time_range=(0.02, 0.02),
        rel_standing_envs=0.1,
        rel_heading_envs=1.0,
        rel_forward_envs=0.2,
        stand_exit_turn_in_place_prob=1.0,
        turn_in_place_deadband=0.25,
        rel_low_speed_envs=1.0,
        low_speed_start_step=0,
        low_speed_mode_probabilities=(1.0, 0.0, 0.0, 0.0),
    )
    try:
        env_se.reset(seed=137)
        env_se.set_command(np.zeros(3, dtype=np.float32))
        env_se.step(_zero_action(env_se, backend))
        after = _to_numpy(env_se.locomotion_state()["target_command"])
        moving = np.linalg.norm(after, axis=1) > 1e-6
        assert int(moving.sum()) >= 15
        np.testing.assert_allclose(after[moving, :2], 0.0, atol=1e-6)
        assert np.all(np.abs(after[moving, 2]) >= 0.25 - 1e-5)
    finally:
        env_se.close()

    # 3) start_step gating: zero extra RNG draws before start_step=4, immediate activation at step 4.
    ref_trace: list[np.ndarray] = []
    env_ref = _make_g1_flat_env(
        backend=backend,
        num_envs=32,
        seed=149,
        resampling_time_range=(0.02, 0.02),
        rel_standing_envs=0.0,
        rel_heading_envs=0.3,
        rel_forward_envs=0.0,
        rel_low_speed_envs=0.0,
    )
    try:
        env_ref.reset(seed=149)
        ref_trace.append(_to_numpy(env_ref.locomotion_state()["command"]).copy())
        act_ref = _zero_action(env_ref, backend)
        for _ in range(3):
            env_ref.step(act_ref)
            ref_trace.append(_to_numpy(env_ref.locomotion_state()["command"]).copy())
    finally:
        env_ref.close()

    env_gated = _make_g1_flat_env(
        backend=backend,
        num_envs=32,
        seed=149,
        resampling_time_range=(0.02, 0.02),
        rel_standing_envs=0.0,
        rel_heading_envs=0.3,
        rel_forward_envs=0.0,
        rel_low_speed_envs=1.0,
        low_speed_start_step=4,
        low_speed_mode_probabilities=(0.0, 1.0, 0.0, 0.0),
        low_speed_turn_range=(0.20, 0.40),
    )
    try:
        env_gated.reset(seed=149)
        np.testing.assert_allclose(
            _to_numpy(env_gated.locomotion_state()["command"]),
            ref_trace[0],
            atol=1e-6,
        )
        act_gated = _zero_action(env_gated, backend)
        for step_idx in range(3):
            env_gated.step(act_gated)
            np.testing.assert_allclose(
                _to_numpy(env_gated.locomotion_state()["command"]),
                ref_trace[step_idx + 1],
                atol=1e-6,
            )
        env_gated.step(act_gated)
        cmd_active = _to_numpy(env_gated.locomotion_state()["command"])
        np.testing.assert_allclose(cmd_active[:, :2], 0.0, atol=1e-6)
        assert np.all(np.abs(cmd_active[:, 2]) >= 0.20 - 1e-5)
        assert np.all(np.abs(cmd_active[:, 2]) <= 0.40 + 1e-5)
    finally:
        env_gated.close()


def test_exact_low_speed_mode_and_stand_exit_detail_telemetry():
    from gobot.rl.locomotion.ops.training_log import (
        TrainingStatistics,
        exact_low_speed_mode_statistics,
    )
    from gobot.rl.training.distributed import DistributedTraining

    cmds = np.array(
        [
            [0.10, 0.0, 0.0],    # exact slow fwd
            [-0.20, 0.0, 0.0],   # exact slow bwd
            [0.0, -0.20, 0.0],   # exact slow lat
            [0.15, 0.02, 0.0],   # non-exact cross axis -> excluded
            [0.0, 0.0, 0.30],    # pure turn -> excluded from straight/lat
            [0.40, 0.0, 0.0],    # > 0.30 -> excluded
        ],
        dtype=np.float32,
    )
    np.testing.assert_allclose(
        exact_low_speed_mode_statistics(np, command=cmds),
        np.array([1.0, 1.0, 1.0], dtype=np.float32),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        exact_low_speed_mode_statistics(torch, command=torch.as_tensor(cmds)).numpy(),
        np.array([1.0, 1.0, 1.0], dtype=np.float32),
        atol=1e-6,
    )
    if not torch.cuda.is_available():
        return
    cfg = task_config(Experiment(robot="g1", stage="flat"))
    cfg.command.resampling_time_range = (0.02, 0.02)
    cfg.command.rel_standing_envs = 0.25
    cfg.command.rel_forward_envs = 0.0
    cfg.command.stand_exit_turn_in_place_prob = 0.3
    cfg.command.rel_low_speed_envs = 0.8
    cfg.command.low_speed_start_step = 0
    cfg.command.low_speed_mode_probabilities = (0.4, 0.3, 0.2, 0.1)
    cfg.domain_randomization.enabled = False
    cfg.push_enabled = False
    env = make_velocity_env(
        cfg,
        backend="mujoco-warp",
        num_envs=64,
        device="cuda:0",
        seed=29,
        collect_step_extras=False,
        collect_training_stats=True,
    )
    try:
        log = TrainingStatistics(64, env.num_actions, env._reward_term_names, cfg, "cuda:0")
        actions = torch.zeros(64, env.num_actions, device="cuda:0")
        for _ in range(15):
            state = env.step(actions)
            done = state.terminated | state.truncated
            log.record(actions, state.reward, done, state.info["training_stats"])
        summary = log.summarize(DistributedTraining("cuda:0"), env)["log"]
        assert summary["Command/exact_slow_fwd_s"] > 0.0
        assert summary["Command/exact_slow_bwd_s"] > 0.0
        assert summary["Command/exact_slow_lat_s"] > 0.0
        assert summary["Command/stand_exit_eligible"] > 0
        assert (
            summary["Command/stand_exit_turn_low"]
            + summary["Command/stand_exit_turn_high"]
            + summary["Command/stand_exit_slow_fwd"]
            + summary["Command/stand_exit_slow_bwd"]
            + summary["Command/stand_exit_slow_lat"]
        ) > 0
        assert "Command/stand_exit_pure_run" in summary
    finally:
        env.close()


@pytest.mark.parametrize("backend", ["mujoco-cpu", "mujoco-warp"])
def test_stand_exit_run_sampling_semantics_heading_off_low_speed_safe_and_start_step_gate(backend):
    # 1) Hard check: stand_exit_run_prob=1.0 never fires on reset, never overrides
    #    stand-exit pure turns, converts all remaining stand exits to pure forward
    #    vx in [1.2, 2.2] with vy=wz=0 and heading disabled, and is NOT overwritten
    #    by rel_low_speed_envs=1.0.
    env = _make_g1_flat_env(
        backend=backend,
        num_envs=64,
        seed=83,
        resampling_time_range=(0.04, 0.04),
        rel_standing_envs=0.5,
        rel_heading_envs=1.0,
        rel_forward_envs=0.0,
        stand_exit_turn_in_place_prob=0.5,
        stand_exit_run_prob=1.0,
        stand_exit_run_velocity_x=(1.2, 2.2),
        stand_exit_run_start_step=0,
        rel_low_speed_envs=1.0,
        low_speed_start_step=0,
        lin_vel_x=(-2.0, 3.0),
    )
    try:
        env.reset(seed=83)
        reset_cmd = _to_numpy(env.locomotion_state()["command"]).copy()
        reset_is_pure_run = (
            (reset_cmd[:, 0] >= 1.2 - 1e-5)
            & (reset_cmd[:, 0] <= 2.2 + 1e-5)
            & (np.abs(reset_cmd[:, 1]) <= 1e-6)
            & (np.abs(reset_cmd[:, 2]) <= 1e-6)
        )
        # On reset with rel_low_speed_envs=1.0, stand_exit_run must NOT fire.
        assert int(reset_is_pure_run.sum()) == 0

        prev_standing = np.linalg.norm(reset_cmd, axis=1) <= 1e-6
        prev_cmd = reset_cmd
        stand_exit_total = 0
        stand_exit_turn = 0
        stand_exit_run = 0
        heading_checked = 0
        actions = _zero_action(env, backend)
        for step_idx in range(32):
            state = env.step(actions)
            done = _to_numpy(state.terminated | state.truncated).astype(bool)
            cmd = _to_numpy(env.locomotion_state()["command"]).copy()
            now_standing = np.linalg.norm(cmd, axis=1) <= 1e-6
            if step_idx % 2 == 1:
                # Resample step (every 0.04 s = 2 steps)
                exits = prev_standing & (~now_standing) & (~done)
                for idx in np.flatnonzero(exits):
                    stand_exit_total += 1
                    vx, vy, wz = float(cmd[idx, 0]), float(cmd[idx, 1]), float(cmd[idx, 2])
                    if abs(vx) <= 1e-6 and abs(vy) <= 1e-6 and abs(wz) > 1e-6:
                        stand_exit_turn += 1
                    else:
                        stand_exit_run += 1
                        assert 1.2 - 1e-5 <= vx <= 2.2 + 1e-5, f"Unexpected stand_exit_run vx={vx}"
                        assert abs(vy) <= 1e-6 and abs(wz) <= 1e-6
            else:
                if step_idx > 0:
                    prev_pure_run = (
                        (prev_cmd[:, 0] >= 1.2 - 1e-5)
                        & (np.abs(prev_cmd[:, 1]) <= 1e-6)
                        & (np.abs(prev_cmd[:, 2]) <= 1e-6)
                        & (~done)
                    )
                    for idx in np.flatnonzero(prev_pure_run):
                        heading_checked += 1
                        assert abs(float(cmd[idx, 2])) <= 1e-6, (
                            f"Heading leaked wz={cmd[idx, 2]} onto stand_exit_run env {idx}"
                        )
            prev_standing = now_standing
            prev_cmd = cmd

        assert stand_exit_total >= 40
        assert stand_exit_turn >= 10
        assert stand_exit_run >= 10
        assert stand_exit_turn + stand_exit_run == stand_exit_total
        assert heading_checked >= 10
    finally:
        env.close()

    # 2) start_step gate + curriculum upper bound guard:
    #    Before stand_exit_run_start_step, zero stand_exit_run fires and RNG matches
    #    a prob=0 baseline; once common_step_counter >= start_step, it activates and
    #    respects ranges.lin_vel_x upper clamp ([-1.5, 2.0] -> vx <= 2.0).
    base_cmds = []
    env_base = _make_g1_flat_env(
        backend=backend,
        num_envs=32,
        seed=91,
        resampling_time_range=(0.02, 0.02),
        rel_standing_envs=0.5,
        rel_forward_envs=0.0,
        stand_exit_turn_in_place_prob=0.0,
        stand_exit_run_prob=0.0,
        rel_low_speed_envs=1.0,
        lin_vel_x=(-1.5, 2.0),
    )
    try:
        env_base.reset(seed=91)
        actions_base = _zero_action(env_base, backend)
        for _ in range(5):
            env_base.step(actions_base)
            base_cmds.append(_to_numpy(env_base.locomotion_state()["command"]).copy())
    finally:
        env_base.close()

    env_gated = _make_g1_flat_env(
        backend=backend,
        num_envs=32,
        seed=91,
        resampling_time_range=(0.02, 0.02),
        rel_standing_envs=0.5,
        rel_forward_envs=0.0,
        stand_exit_turn_in_place_prob=0.0,
        stand_exit_run_prob=1.0,
        stand_exit_run_velocity_x=(1.2, 2.2),
        stand_exit_run_start_step=6,
        rel_low_speed_envs=1.0,
        lin_vel_x=(-1.5, 2.0),
    )
    try:
        env_gated.reset(seed=91)
        actions = _zero_action(env_gated, backend)
        for expected_cmd in base_cmds:
            env_gated.step(actions)
            np.testing.assert_allclose(
                _to_numpy(env_gated.locomotion_state()["command"]),
                expected_cmd,
                atol=1e-6,
            )
        # Step 6..15: stand_exit_run activates, clamped to [1.2, 2.0]
        prev_standing = np.linalg.norm(_to_numpy(env_gated.locomotion_state()["command"]), axis=1) <= 1e-6
        activated_hits = 0
        for _ in range(10):
            st = env_gated.step(actions)
            done = _to_numpy(st.terminated | st.truncated).astype(bool)
            cmd = _to_numpy(env_gated.locomotion_state()["command"]).copy()
            now_standing = np.linalg.norm(cmd, axis=1) <= 1e-6
            exits = prev_standing & (~now_standing) & (~done)
            for idx in np.flatnonzero(exits):
                activated_hits += 1
                assert 1.2 - 1e-5 <= float(cmd[idx, 0]) <= 2.0 + 1e-5
                assert abs(float(cmd[idx, 1])) <= 1e-6
                assert abs(float(cmd[idx, 2])) <= 1e-6
            prev_standing = now_standing
        assert activated_hits >= 20
    finally:
        env_gated.close()


def test_stand_exit_pure_run_telemetry_and_legacy_6elem_compat():
    from gobot.rl.locomotion.ops.training_log import TrainingStatistics
    from gobot.rl.training.distributed import DistributedTraining

    if not torch.cuda.is_available():
        pytest.skip("CUDA required for Warp stand_exit_pure_run telemetry test")
    cfg = task_config(Experiment(robot="g1", stage="flat"))
    cfg.command_curriculum = ()
    cfg.command.ranges.lin_vel_x = (-2.0, 3.0)
    cfg.command.resampling_time_range = (0.02, 0.02)
    cfg.command.rel_standing_envs = 0.5
    cfg.command.rel_forward_envs = 0.0
    cfg.command.stand_exit_turn_in_place_prob = 0.5
    cfg.command.stand_exit_run_prob = 1.0
    cfg.command.stand_exit_run_velocity_x = (1.2, 2.2)
    cfg.command.stand_exit_run_start_step = 0
    cfg.command.rel_low_speed_envs = 1.0
    cfg.domain_randomization.enabled = False
    cfg.push_enabled = False
    env = make_velocity_env(
        cfg,
        backend="mujoco-warp",
        num_envs=64,
        device="cuda:0",
        seed=37,
        collect_step_extras=False,
        collect_training_stats=True,
    )
    try:
        log = TrainingStatistics(64, env.num_actions, env._reward_term_names, cfg, "cuda:0")
        actions = torch.zeros(64, env.num_actions, device="cuda:0")
        for _ in range(12):
            state = env.step(actions)
            done = state.terminated | state.truncated
            log.record(actions, state.reward, done, state.info["training_stats"])
        summary = log.summarize(DistributedTraining("cuda:0"), env)["log"]
        assert summary["Command/stand_exit_eligible"] > 0
        assert summary["Command/stand_exit_pure_run"] > 0
        assert summary["Command/stand_exit_run"] == summary["Command/stand_exit_pure_run"]

        # Legacy 6-element stand_exit_detail_events remains accepted cleanly
        log.begin_update()
        st = dict(state.info["training_stats"])
        st["stand_exit_detail_events"] = torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.float32, device="cuda:0")
        log.record(actions, state.reward, done, st)
        legacy_summary = log.summarize(DistributedTraining("cuda:0"), env)["log"]
        assert legacy_summary["Command/stand_exit_run"] == 6
        assert legacy_summary["Command/stand_exit_pure_run"] == 0
    finally:
        env.close()
