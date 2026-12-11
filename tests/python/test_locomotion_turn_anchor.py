"""Unit and CPU/Warp integration tests for pure-turn pelvis position anchor."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from gobot.rl.locomotion.config import VelocityRewardCfg
from gobot.rl.locomotion.ops.training_log import TrainingStatistics
from gobot.rl.locomotion.presets import Experiment, task_config
from gobot.rl.locomotion.terms import TurnInPlaceAnchorTracker
from gobot.rl.locomotion.training import (
    _build_training_signature_data,
    _canonical_task_identity,
    _training_signature_hash,
)


def _run_tracker_sequence(backend: str):
    device = torch.device("cpu") if backend == "torch" else None
    tracker = TurnInPlaceAnchorTracker(3, backend=backend, device=device)

    def _to(arr):
        a = np.asarray(arr, dtype=np.float32)
        return torch.as_tensor(a, device=device) if backend == "torch" else a

    def _out(x):
        return x.detach().cpu().numpy() if backend == "torch" else np.asarray(x)

    # Env 0: stand (2 steps) -> pure turn +0.3 (immediate anchor at pos(t=1))
    # Env 1: move [0.6, 0, 0] (2 steps) -> pure turn -0.6 (braking 0.06s = 3 steps, then anchored)
    # Env 2: reset straight into pure turn +0.4 (fresh -> braking 0.06s, then anchored)
    step_dt = 0.02
    braking_time = 0.06
    deadband = 0.02
    saturation = 0.30

    excess_hist = []
    stats_hist = []

    steps = [
        # step 0 (fresh=True for all)
        ([[0.0, 0.0, 0.0], [0.6, 0.0, 0.0], [0.0, 0.0, 0.4]], [[1.0, 2.0], [0.0, 0.0], [5.0, 5.0]]),
        # step 1 (env0 stand, env1 move, env2 still braking turn_time=0.02)
        ([[0.0, 0.0, 0.0], [0.6, 0.0, 0.0], [0.0, 0.0, 0.4]], [[1.1, 2.0], [0.2, 0.0], [5.2, 5.0]]),
        # step 2: env0 enters turn from stand -> anchored at [1.1, 2.0], moved to [1.16, 2.0] (d=0.06 -> excess=0.04)
        #         env1 enters turn from move -> braking (turn_time=0.0), follows [0.3, 0.0]
        #         env2 braking (turn_time=0.04 < 0.06), follows [5.3, 5.0]
        ([[0.0, 0.0, 0.3], [0.0, 0.0, -0.6], [0.0, 0.0, 0.4]], [[1.16, 2.0], [0.3, 0.0], [5.3, 5.0]]),
        # step 3: env0 moves to [1.11, 2.0] (d=0.01 < deadband=0.02 -> excess=0.0)
        #         env1 braking (turn_time=0.02), follows [0.4, 0.0]
        #         env2 turn_time=0.06 >= braking_time -> anchored at [5.3, 5.0], at [5.4, 5.0] (d=0.10 -> excess=0.08)
        ([[0.0, 0.0, 0.3], [0.0, 0.0, -0.6], [0.0, 0.0, 0.4]], [[1.11, 2.0], [0.4, 0.0], [5.4, 5.0]]),
        # step 4: env0 moves far to [2.0, 2.0] (d=0.90 -> clamped to saturation=0.30)
        #         env1 braking (turn_time=0.04 < 0.06), follows [0.5, 0.0]
        #         env2 switches to curve [0.6, 0.0, 0.4] -> not pure turn -> excess=0.0
        ([[0.0, 0.0, 0.3], [0.0, 0.0, -0.6], [0.6, 0.0, 0.4]], [[2.0, 2.0], [0.5, 0.0], [5.9, 5.0]]),
        # step 5: env0 still turning at [1.20, 2.0] (d=0.10 -> excess=0.08)
        #         env1 turn_time=0.06 >= braking_time -> anchored at [0.5, 0.0], at [0.5, 0.12] (d=0.12 -> excess=0.10)
        #         env2 standing
        ([[0.0, 0.0, 0.3], [0.0, 0.0, -0.6], [0.0, 0.0, 0.0]], [[1.20, 2.0], [0.5, 0.12], [6.0, 5.0]]),
    ]

    for cmd, pos in steps:
        ex, st = tracker.step(
            _to(cmd),
            _to(pos),
            step_dt=step_dt,
            deadband=deadband,
            saturation=saturation,
            braking_time=braking_time,
            min_command=0.04,
            collect_stats=True,
        )
        excess_hist.append(_out(ex))
        stats_hist.append(_out(st))

    # Partial reset of env 1 only: env 0 must remain anchored at [1.1, 2.0]!
    reset_ids = torch.tensor([1], dtype=torch.long) if backend == "torch" else np.array([1], dtype=np.int64)
    tracker.reset(reset_ids)
    ex_after, _ = tracker.step(
        _to([[0.0, 0.0, 0.3], [0.0, 0.0, -0.6], [0.0, 0.0, 0.3]]),
        _to([[1.25, 2.0], [10.0, 10.0], [6.07, 5.0]]),
        step_dt=step_dt,
        deadband=deadband,
        saturation=saturation,
        braking_time=braking_time,
        min_command=0.04,
        collect_stats=False,
    )
    excess_hist.append(_out(ex_after))
    return np.asarray(excess_hist, dtype=np.float32), np.asarray(stats_hist, dtype=np.float32)


def test_turn_anchor_tracker_semantics_and_numpy_torch_parity():
    np_excess, np_stats = _run_tracker_sequence("numpy")
    th_excess, th_stats = _run_tracker_sequence("torch")
    np.testing.assert_allclose(np_excess, th_excess, atol=1.0e-6)
    np.testing.assert_allclose(np_stats, th_stats, atol=1.0e-6)

    # Step 0 & 1: zero penalty everywhere
    np.testing.assert_allclose(np_excess[0], [0.0, 0.0, 0.0], atol=1.0e-6)
    np.testing.assert_allclose(np_excess[1], [0.0, 0.0, 0.0], atol=1.0e-6)
    # Step 2: env0 immediate stand->turn anchor excess=0.04; env1 & env2 braking -> 0
    np.testing.assert_allclose(np_excess[2], [0.04, 0.0, 0.0], atol=1.0e-6)
    # Step 3: env0 inside deadband -> 0; env1 braking -> 0; env2 anchored excess=0.08
    np.testing.assert_allclose(np_excess[3], [0.0, 0.0, 0.08], atol=1.0e-6)
    # Step 4: env0 saturated at 0.30; env1 braking -> 0; env2 curve -> 0
    np.testing.assert_allclose(np_excess[4], [0.30, 0.0, 0.0], atol=1.0e-6)
    # Step 5: env0 excess=0.08; env1 anchored after 0.06s braking excess=0.10; env2 stand -> 0
    np.testing.assert_allclose(np_excess[5], [0.08, 0.10, 0.0], atol=1.0e-6)
    # Step 6 after partial reset([1]):
    # - env0 untouched, anchored at [1.1, 2.0], at [1.25, 2.0] -> d=0.15 -> excess=0.13
    # - env1 fresh after reset -> follows [10, 10] -> excess=0.0
    # - env2 entered pure turn from stand at [6.0, 5.0] -> at [6.07, 5.0] -> d=0.07 -> excess=0.05
    np.testing.assert_allclose(np_excess[6], [0.13, 0.0, 0.05], atol=1.0e-6)

    # Verify stats at step 5: 2 turning (env0, env1), 2 anchored, dist_sum=0.10+0.12=0.22, excess_sum=0.18
    np.testing.assert_allclose(np_stats[5], [2.0, 2.0, 0.22, 0.18], atol=1.0e-5)


def test_turn_anchor_tracker_mirror_symmetry():
    t_orig = TurnInPlaceAnchorTracker(2, backend="torch")
    t_mir = TurnInPlaceAnchorTracker(2, backend="torch")
    cmds = [
        torch.tensor([[0.0, 0.0, 0.0], [0.5, 0.1, -0.2]]),
        torch.tensor([[0.0, 0.0, 0.3], [0.0, 0.0, -0.6]]),
        torch.tensor([[0.0, 0.0, 0.3], [0.0, 0.0, -0.6]]),
    ]
    poss = [
        torch.tensor([[0.0, 0.0], [1.0, -0.5]]),
        torch.tensor([[0.04, 0.06], [1.05, -0.4]]),
        torch.tensor([[0.08, -0.09], [1.12, -0.2]]),
    ]
    for cmd, pos in zip(cmds, poss, strict=True):
        cmd_m = cmd.clone()
        cmd_m[:, 1] *= -1.0
        cmd_m[:, 2] *= -1.0
        pos_m = pos.clone()
        pos_m[:, 1] *= -1.0
        ex1, st1 = t_orig.step(cmd, pos, step_dt=0.02, braking_time=0.02, collect_stats=True)
        ex2, st2 = t_mir.step(cmd_m, pos_m, step_dt=0.02, braking_time=0.02, collect_stats=True)
        torch.testing.assert_close(ex1, ex2, atol=1.0e-6, rtol=0.0)
        torch.testing.assert_close(st1, st2, atol=1.0e-6, rtol=0.0)


def test_turn_anchor_config_validation_and_signature_compatibility():
    with pytest.raises(ValueError, match="deadband"):
        VelocityRewardCfg(turn_in_place_anchor_deadband=-0.01)
    with pytest.raises(ValueError, match="saturation"):
        VelocityRewardCfg(turn_in_place_anchor_saturation=0.0)
    with pytest.raises(ValueError, match="braking_time"):
        VelocityRewardCfg(turn_in_place_anchor_braking_time=-0.1)
    with pytest.raises(ValueError, match="min_command"):
        VelocityRewardCfg(turn_in_place_anchor_min_command=-0.01)

    exp = Experiment(robot="g1", recipe="baseline", stage="flat", seed=42, num_envs=4, iterations=10)
    cfg_default = task_config(exp)
    ident_default = _canonical_task_identity(cfg_default)
    for key in (
        "turn_in_place_anchor",
        "turn_in_place_anchor_deadband",
        "turn_in_place_anchor_saturation",
        "turn_in_place_anchor_braking_time",
        "turn_in_place_anchor_min_command",
    ):
        assert key not in ident_default["rewards"]

    cfg_enabled = task_config(exp)
    cfg_enabled.rewards = replace(cfg_enabled.rewards, turn_in_place_anchor=-20.0)
    sig_default = _training_signature_hash(
        _build_training_signature_data(exp, cfg_default, {"algorithm": {}}, backend="warp", use_amp=False)
    )
    sig_enabled = _training_signature_hash(
        _build_training_signature_data(exp, cfg_enabled, {"algorithm": {}}, backend="warp", use_amp=False)
    )
    assert sig_default != sig_enabled


def _make_g1_flat_cfg(*, anchor_weight: float):
    exp = Experiment(robot="g1", recipe="baseline", stage="flat", seed=7, num_envs=2, iterations=10)
    cfg = task_config(exp)
    cfg.domain_randomization.enabled = False
    cfg.push_enabled = False
    cfg.observations.actor_noise = False
    cfg.command.source = "external"
    cfg.command.heading_command = False
    cfg.rewards.turn_in_place_anchor = anchor_weight
    cfg.rewards.turn_in_place_anchor_deadband = 0.0
    cfg.rewards.turn_in_place_anchor_saturation = 1.0
    cfg.rewards.turn_in_place_anchor_braking_time = 0.04
    cfg.rewards.turn_in_place_anchor_min_command = 0.04
    return cfg


def test_turn_anchor_cpu_env_repeat_set_command_and_stats():
    from gobot.rl.locomotion.cpu_env import CpuVelocityEnv

    cfg_off = _make_g1_flat_cfg(anchor_weight=0.0)
    env_off = CpuVelocityEnv(cfg_off, num_envs=2, seed=7, collect_step_extras=True)
    assert "turn_in_place_anchor" not in env_off._reward_term_names
    env_off.close()

    cfg = _make_g1_flat_cfg(anchor_weight=-20.0)
    env = CpuVelocityEnv(
        cfg,
        num_envs=2,
        seed=7,
        collect_step_extras=True,
        collect_training_stats=True,
    )
    try:
        assert "turn_in_place_anchor" in env._reward_term_names
        env.reset()
        # Reset must not advance anchor state.
        assert bool(np.all(env._turn_in_place_anchor.fresh))

        zeros = np.zeros((2, env.num_actions), dtype=np.float32)
        # Step 1: env 0 stands, env 1 walks forward
        env.set_command(np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float32))
        state = env.step(zeros)
        np.testing.assert_allclose(state.info["reward_terms"]["turn_in_place_anchor"], [0.0, 0.0], atol=1.0e-6)
        anchor_before_turn = env._turn_in_place_anchor.anchor_xy[0].copy()

        # Step 2: both enter pure turn +0.3; repeat set_command twice to verify idempotence
        turn_cmd = np.array([[0.0, 0.0, 0.3], [0.0, 0.0, 0.3]], dtype=np.float32)
        env.set_command(turn_cmd)
        env.set_command(turn_cmd)
        state = env.step(zeros)
        # Env 0 entered from stand -> anchor locked at anchor_before_turn; Env 1 braking -> penalty 0
        np.testing.assert_allclose(env._turn_in_place_anchor.anchor_xy[0], anchor_before_turn, atol=1.0e-6)
        assert float(state.info["reward_terms"]["turn_in_place_anchor"][1]) == 0.0
        assert "turn_anchor_sums" in state.info["training_stats"]
        ta = state.info["training_stats"]["turn_anchor_sums"]
        assert float(ta[0]) == pytest.approx(2.0)  # 2 envs turning
        assert float(ta[1]) == pytest.approx(1.0)  # only env 0 anchored

        # Step 3: repeat set_command again -> env 0 anchor STILL locked at anchor_before_turn
        env.set_command(turn_cmd)
        env.step(zeros)
        np.testing.assert_allclose(env._turn_in_place_anchor.anchor_xy[0], anchor_before_turn, atol=1.0e-6)
    finally:
        env.close()


def test_turn_anchor_warp_env_parity_and_partial_reset():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for Warp turn anchor integration test")

    from gobot.rl.locomotion.warp_env import WarpVelocityEnv

    cfg_off = _make_g1_flat_cfg(anchor_weight=0.0)
    env_off = WarpVelocityEnv(cfg_off, num_envs=2, seed=7, device="cuda:0")
    assert "turn_in_place_anchor" not in env_off._reward_term_names
    env_off.close()

    cfg = _make_g1_flat_cfg(anchor_weight=-20.0)
    env = WarpVelocityEnv(
        cfg,
        num_envs=2,
        seed=7,
        device="cuda:0",
        collect_training_stats=True,
    )
    try:
        assert "turn_in_place_anchor" in env._reward_term_names
        env.reset()
        assert bool(env._turn_in_place_anchor.fresh.all().item())

        zeros = torch.zeros((2, env.num_actions), dtype=torch.float32, device="cuda:0")
        env.set_command(torch.tensor([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], device="cuda:0"))
        state = env.step(zeros)
        anchor_idx = env._reward_term_names.index("turn_in_place_anchor")
        torch.testing.assert_close(
            state.info["training_stats"]["reward_terms"][:, anchor_idx].cpu(),
            torch.zeros(2),
            atol=1.0e-6,
            rtol=0.0,
        )
        anchor_before_turn = env._turn_in_place_anchor.anchor_xy[0].detach().cpu().clone()

        turn_cmd = torch.tensor([[0.0, 0.0, 0.3], [0.0, 0.0, 0.3]], device="cuda:0")
        env.set_command(turn_cmd)
        env.set_command(turn_cmd)
        state = env.step(zeros)
        torch.testing.assert_close(
            env._turn_in_place_anchor.anchor_xy[0].detach().cpu(),
            anchor_before_turn,
            atol=1.0e-6,
            rtol=0.0,
        )
        assert float(state.info["training_stats"]["reward_terms"][1, anchor_idx].item()) == 0.0
        ta = state.info["training_stats"]["turn_anchor_sums"].detach().cpu().numpy()
        assert float(ta[0]) == pytest.approx(2.0)
        assert float(ta[1]) == pytest.approx(1.0)

        # Partial reset of env 1 must preserve env 0's anchor and reset env 1 to fresh=True.
        env._reset_idx(
            torch.tensor([1], dtype=torch.long, device="cuda:0"),
            torch.tensor([1], dtype=torch.long, device="cuda:0"),
        )
        assert not bool(env._turn_in_place_anchor.fresh[0].item())
        assert bool(env._turn_in_place_anchor.fresh[1].item())
        torch.testing.assert_close(
            env._turn_in_place_anchor.anchor_xy[0].detach().cpu(),
            anchor_before_turn,
            atol=1.0e-6,
            rtol=0.0,
        )

        # Verify TrainingStatistics emits TurnAnchor/* keys cleanly.
        class _DummyDist:
            @staticmethod
            def reduce(values, maximum=False):
                if isinstance(values, torch.Tensor):
                    return values.detach().cpu().tolist()
                return list(values)

        stats = TrainingStatistics(2, env.num_actions, env._reward_term_names, cfg, device="cuda:0")
        done = torch.tensor([True, True], device="cuda:0")
        stats.record(zeros, state.reward, done, state.info["training_stats"])
        summary = stats.summarize(_DummyDist(), env)
        assert "Episode_Reward/turn_in_place_anchor" in summary["log"]
        assert summary["log"]["TurnAnchor/anchored_fraction"] == pytest.approx(0.5)
        assert summary["log"]["TurnAnchor/mean_dist_m"] is not None
        assert summary["log"]["TurnAnchor/mean_excess_m"] is not None
    finally:
        env.close()
