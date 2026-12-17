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

    # Verify stats at step 5: 2 turning (env0, env1), 2 anchored, dist_sum=0.10+0.12=0.22, excess_sum=0.18, total=3, nonzero=2
    np.testing.assert_allclose(np_stats[5], [2.0, 2.0, 0.22, 0.18, 3.0, 2.0], atol=1.0e-5)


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
    with pytest.raises(ValueError, match="turn_in_place_anchor_start_step"):
        VelocityRewardCfg(turn_in_place_anchor_start_step=-1)
    with pytest.raises(ValueError, match="turn_in_place_anchor_start_step"):
        VelocityRewardCfg(turn_in_place_anchor_start_step=True)
    with pytest.raises(ValueError, match="turn_in_place_anchor_start_step"):
        VelocityRewardCfg(turn_in_place_anchor_start_step=1.5)

    exp = Experiment(robot="g1", recipe="baseline", stage="flat", seed=42, num_envs=4, iterations=10)
    cfg_default = task_config(exp)
    ident_default = _canonical_task_identity(cfg_default)
    for key in (
        "turn_in_place_anchor",
        "turn_in_place_anchor_deadband",
        "turn_in_place_anchor_saturation",
        "turn_in_place_anchor_braking_time",
        "turn_in_place_anchor_min_command",
        "turn_in_place_anchor_start_step",
    ):
        assert key not in ident_default["rewards"]

    cfg_enabled = task_config(exp)
    cfg_enabled.rewards = replace(cfg_enabled.rewards, turn_in_place_anchor=-20.0)
    cfg_start_step = task_config(exp)
    cfg_start_step.rewards = replace(
        cfg_start_step.rewards,
        turn_in_place_anchor=-1.0,
        turn_in_place_anchor_saturation=0.80,
        turn_in_place_anchor_start_step=240000,
    )
    sig_default = _training_signature_hash(
        _build_training_signature_data(exp, cfg_default, {"algorithm": {}}, backend="warp", use_amp=False)
    )
    sig_enabled = _training_signature_hash(
        _build_training_signature_data(exp, cfg_enabled, {"algorithm": {}}, backend="warp", use_amp=False)
    )
    sig_start_step = _training_signature_hash(
        _build_training_signature_data(exp, cfg_start_step, {"algorithm": {}}, backend="warp", use_amp=False)
    )
    assert sig_default != sig_enabled
    assert sig_default != sig_start_step
    assert sig_enabled != sig_start_step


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
        assert len(ta) == 6
        assert float(ta[0]) == pytest.approx(2.0)  # 2 envs turning
        assert float(ta[1]) == pytest.approx(1.0)  # only env 0 anchored
        assert float(ta[4]) == pytest.approx(2.0)  # 2 total envs in step
        assert 0.0 <= float(ta[5]) <= float(ta[1])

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
        assert len(ta) == 6
        assert float(ta[0]) == pytest.approx(2.0)
        assert float(ta[1]) == pytest.approx(1.0)
        assert float(ta[4]) == pytest.approx(2.0)
        assert 0.0 <= float(ta[5]) <= float(ta[1])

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
        assert summary["log"]["TurnAnchor/pure_turn_frames"] == 2
        assert summary["log"]["TurnAnchor/anchored_frames"] == 1
        assert summary["log"]["TurnAnchor/pure_turn_frame_fraction"] == pytest.approx(1.0)
        assert summary["log"]["TurnAnchor/anchored_frame_fraction"] == pytest.approx(0.5)
        assert 0 <= summary["log"]["TurnAnchor/nonzero_penalty_frames"] <= 1
        assert summary["log"]["TurnAnchor/nonzero_penalty_frame_fraction"] == pytest.approx(
            summary["log"]["TurnAnchor/nonzero_penalty_frames"] / 2.0
        )
    finally:
        env.close()


def _make_g1_boundary_cfg(*, num_envs: int = 3, start_step: int = 240000):
    exp = Experiment(robot="g1", recipe="baseline", stage="flat", seed=7, num_envs=num_envs, iterations=10)
    cfg = task_config(exp)
    cfg.domain_randomization.enabled = False
    cfg.push_enabled = False
    cfg.observations.actor_noise = False
    cfg.capture_transitions = True
    cfg.command.source = "external"
    cfg.command.heading_command = False
    cfg.rewards.turn_in_place_anchor = -1.0
    cfg.rewards.turn_in_place_anchor_deadband = 0.02
    cfg.rewards.turn_in_place_anchor_saturation = 0.80
    cfg.rewards.turn_in_place_anchor_braking_time = 0.80
    cfg.rewards.turn_in_place_anchor_min_command = 0.04
    cfg.rewards.turn_in_place_anchor_start_step = int(start_step)
    return cfg


def _run_live_start_step_boundary_check(env, *, backend: str):
    """Verify live penalty is 0 at step 240000 and strictly negative at 240001 with continuous anchor_xy."""
    is_torch = backend == "warp"
    dev = "cuda:0" if is_torch else None
    start_step = int(env.cfg_obj.rewards.turn_in_place_anchor_start_step)
    deadband = float(env.cfg_obj.rewards.turn_in_place_anchor_deadband)
    saturation = float(env.cfg_obj.rewards.turn_in_place_anchor_saturation)
    weight = float(env.cfg_obj.rewards.turn_in_place_anchor)
    anchor_idx = env._reward_term_names.index("turn_in_place_anchor")

    def _to_np(x):
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy()
        return np.asarray(x)

    def _cmd(rows):
        arr = np.asarray(rows, dtype=np.float32)
        return torch.as_tensor(arr, device=dev) if is_torch else arr

    def _act(rows):
        arr = np.asarray(rows, dtype=np.float32)
        return torch.as_tensor(arr, device=dev) if is_torch else arr

    env.reset(seed=7)
    env.set_training_progress(start_step - 40)

    # Find ankle pitch joints to gently lean env 0 forward without falling so it drifts > deadband.
    joint_names = list(env.cfg_obj.joint_names)
    lean_action = np.zeros((3, env.num_actions), dtype=np.float32)
    for jname in ("left_ankle_pitch_joint", "right_ankle_pitch_joint"):
        if jname in joint_names:
            lean_action[0, joint_names.index(jname)] = 0.35
    for jname in ("left_hip_pitch_joint", "right_hip_pitch_joint"):
        if jname in joint_names:
            lean_action[0, joint_names.index(jname)] = -0.25

    # Step 1: env 0 & env 2 stand, env 1 walks forward
    env.set_command(_cmd([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.0, 0.0]]))
    state = env.step(_act(np.zeros((3, env.num_actions), dtype=np.float32)))
    anchor_locked_0 = _to_np(env._turn_in_place_anchor.anchor_xy[0]).copy()

    # Enter stand-exit pure turn on env 0 while env 1 walks and env 2 keeps standing.
    # Step until env 0 drifts strictly beyond deadband (0.02 m) before reaching start_step.
    dist0 = 0.0
    for _ in range(30):
        env.set_command(_cmd([[0.0, 0.0, 0.3], [0.5, 0.0, 0.0], [0.0, 0.0, 0.0]]))
        state = env.step(_act(lean_action))
        done = _to_np(state.terminated).astype(bool) | _to_np(state.truncated).astype(bool)
        assert not bool(done[0]), "env 0 terminated before reaching deadband threshold"
        rterms = _to_np(state.info["training_stats"]["reward_terms"])
        assert float(rterms[0, anchor_idx]) == pytest.approx(0.0, abs=1.0e-6)
        assert "turn_anchor_sums" not in state.info["training_stats"]
        np.testing.assert_allclose(
            _to_np(env._turn_in_place_anchor.anchor_xy[0]), anchor_locked_0, atol=1.0e-6
        )
        pos0 = _to_np(state.info["transition_state"]["base_position"])[0, :2]
        dist0 = float(np.linalg.norm(pos0 - anchor_locked_0))
        if dist0 > deadband + 0.015:
            break
    assert dist0 > deadband + 0.015, f"env 0 failed to exceed deadband before boundary: dist0={dist0}"
    assert int(env.common_step_counter) < start_step

    # Anchor env 2 right at start_step - 1 so at step start_step + 1 its displacement stays inside deadband.
    env.set_training_progress(start_step - 1)
    zero_act = np.zeros((3, env.num_actions), dtype=np.float32)

    # Boundary step A: common_step_counter becomes EXACTLY start_step (240000) -> penalty MUST be 0.0.
    env.set_command(_cmd([[0.0, 0.0, 0.3], [0.5, 0.0, 0.0], [0.0, 0.0, 0.0]]))
    state_240000 = env.step(_act(zero_act))
    assert int(env.common_step_counter) == start_step
    done_240000 = _to_np(state_240000.terminated).astype(bool) | _to_np(state_240000.truncated).astype(bool)
    assert not bool(done_240000[0])
    pos_240000 = _to_np(state_240000.info["transition_state"]["base_position"])[:, :2]
    dist0_240000 = float(np.linalg.norm(pos_240000[0] - anchor_locked_0))
    assert dist0_240000 > deadband + 0.01
    np.testing.assert_allclose(
        _to_np(env._turn_in_place_anchor.anchor_xy[0]), anchor_locked_0, atol=1.0e-6
    )
    rterms_240000 = _to_np(state_240000.info["training_stats"]["reward_terms"])
    np.testing.assert_allclose(rterms_240000[:, anchor_idx], [0.0, 0.0, 0.0], atol=1.0e-6)
    assert "turn_anchor_sums" not in state_240000.info["training_stats"]

    # Boundary step B: common_step_counter becomes start_step + 1 (240001) ->
    # env 0 (already anchored, dist > deadband) MUST have strictly negative penalty & continuous anchor_xy;
    # env 1 (non-pure-turn) MUST be 0.0; env 2 (just entered stand-exit turn, dist <= deadband) MUST be 0.0.
    anchor_locked_2 = _to_np(env._turn_in_place_anchor.anchor_xy[2]).copy()
    env.set_command(_cmd([[0.0, 0.0, 0.3], [0.5, 0.0, 0.0], [0.0, 0.0, 0.3]]))
    state_240001 = env.step(_act(zero_act))
    assert int(env.common_step_counter) == start_step + 1
    done_240001 = _to_np(state_240001.terminated).astype(bool) | _to_np(state_240001.truncated).astype(bool)
    assert not bool(done_240001[0]) and not bool(done_240001[2])

    # anchor_xy continuity across 240000 -> 240001 (must NOT re-lock!)
    np.testing.assert_allclose(
        _to_np(env._turn_in_place_anchor.anchor_xy[0]), anchor_locked_0, atol=1.0e-6
    )
    np.testing.assert_allclose(
        _to_np(env._turn_in_place_anchor.anchor_xy[2]), anchor_locked_2, atol=1.0e-6
    )

    pos_240001 = _to_np(state_240001.info["transition_state"]["base_position"])[:, :2]
    dist0_240001 = float(np.linalg.norm(pos_240001[0] - anchor_locked_0))
    dist2_240001 = float(np.linalg.norm(pos_240001[2] - anchor_locked_2))
    assert dist0_240001 > deadband + 0.01
    assert dist2_240001 <= deadband

    expected_excess_0 = min(max(dist0_240001 - deadband, 0.0), saturation)
    expected_pen_0 = weight * expected_excess_0
    assert expected_pen_0 < 0.0

    rterms_240001 = _to_np(state_240001.info["training_stats"]["reward_terms"])
    assert float(rterms_240001[0, anchor_idx]) < 0.0
    assert float(rterms_240001[0, anchor_idx]) == pytest.approx(expected_pen_0, abs=1.0e-5)
    assert float(rterms_240001[1, anchor_idx]) == pytest.approx(0.0, abs=1.0e-6)
    assert float(rterms_240001[2, anchor_idx]) == pytest.approx(0.0, abs=1.0e-6)
    assert "turn_anchor_sums" in state_240001.info["training_stats"]
    ta = _to_np(state_240001.info["training_stats"]["turn_anchor_sums"])
    assert float(ta[0]) == pytest.approx(2.0)  # env 0 and env 2 turning
    assert float(ta[1]) == pytest.approx(2.0)  # both anchored from stand
    assert float(ta[3]) == pytest.approx(expected_excess_0, abs=1.0e-5)


def test_turn_anchor_start_step_boundary_cpu():
    from gobot.rl.locomotion.cpu_env import CpuVelocityEnv

    cfg = _make_g1_boundary_cfg(num_envs=3, start_step=240000)
    env = CpuVelocityEnv(
        cfg,
        num_envs=3,
        seed=7,
        collect_step_extras=True,
        collect_training_stats=True,
    )
    try:
        _run_live_start_step_boundary_check(env, backend="cpu")
    finally:
        env.close()


def test_turn_anchor_start_step_boundary_warp():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for Warp turn anchor boundary test")
    from gobot.rl.locomotion.warp_env import WarpVelocityEnv

    cfg = _make_g1_boundary_cfg(num_envs=3, start_step=240000)
    env = WarpVelocityEnv(
        cfg,
        num_envs=3,
        seed=7,
        device="cuda:0",
        collect_training_stats=True,
    )
    try:
        _run_live_start_step_boundary_check(env, backend="warp")
    finally:
        env.close()


def test_turn_anchor_eval_restore_and_frame_verifier_cpu():
    from gobot.rl.locomotion.cpu_env import CpuVelocityEnv
    from gobot.rl.locomotion.eval.diagnostics import (
        TurnAnchorFrameVerifier,
        restore_reward_config,
    )

    cfg = _make_g1_boundary_cfg(num_envs=2, start_step=240000)
    # Start from zeroed anchor rewards and verify restore_reward_config restores all 6 fields.
    cfg_restore = _make_g1_boundary_cfg(num_envs=2, start_step=0)
    cfg_restore.rewards.turn_in_place_anchor = 0.0
    cfg_restore.rewards.turn_in_place_anchor_saturation = 0.30
    saved = {
        "turn_in_place_anchor": -1.0,
        "turn_in_place_anchor_deadband": 0.02,
        "turn_in_place_anchor_saturation": 0.80,
        "turn_in_place_anchor_braking_time": 0.80,
        "turn_in_place_anchor_min_command": 0.04,
        "turn_in_place_anchor_start_step": 240000,
    }
    snap = restore_reward_config(cfg_restore, saved)
    assert snap == saved

    # Verify early-checkpoint forced flag when checkpoint_natural_steps <= start_step and eval forces active.
    verifier_forced = TurnAnchorFrameVerifier(
        cfg_restore.rewards,
        checkpoint_iteration=5000,
        checkpoint_natural_steps=120000,
        eval_step_counter_start=250000,
    )
    assert verifier_forced.eval_step_counter_forced is True
    assert verifier_forced.checkpoint_trained_with_anchor is False
    assert verifier_forced.anchor_active_at_eval is True
    assert verifier_forced.anchor_forced_before_start_step is True

    # Verify natural post-10k checkpoint is NOT flagged as forced.
    verifier_post10k = TurnAnchorFrameVerifier(
        cfg_restore.rewards,
        checkpoint_iteration=16000,
        checkpoint_natural_steps=384000,
        eval_step_counter_start=384000,
    )
    assert verifier_post10k.eval_step_counter_forced is False
    assert verifier_post10k.checkpoint_trained_with_anchor is True
    assert verifier_post10k.anchor_active_at_eval is True
    assert verifier_post10k.anchor_forced_before_start_step is False

    # Run verifier frame-by-frame across standing, pure-turn (exceeding deadband), and walking frames.
    env = CpuVelocityEnv(
        cfg_restore,
        num_envs=2,
        seed=7,
        collect_training_stats=True,
    )
    try:
        env.reset(seed=7)
        verifier_post10k.begin_scenario(env, "test_mix")
        assert int(env.common_step_counter) == 384000
        joint_names = list(env.cfg_obj.joint_names)
        lean = np.zeros((2, env.num_actions), dtype=np.float32)
        for jname in ("left_ankle_pitch_joint", "right_ankle_pitch_joint"):
            if jname in joint_names:
                lean[0, joint_names.index(jname)] = 0.35
        for jname in ("left_hip_pitch_joint", "right_hip_pitch_joint"):
            if jname in joint_names:
                lean[0, joint_names.index(jname)] = -0.25

        env.set_command(np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float32))
        st = env.step(np.zeros((2, env.num_actions), dtype=np.float32))
        verifier_post10k.verify_step(env, st)
        for _ in range(20):
            env.set_command(np.array([[0.0, 0.0, 0.3], [0.5, 0.0, 0.0]], dtype=np.float32))
            st = env.step(lean)
            verifier_post10k.verify_step(env, st)
        scen = verifier_post10k.end_scenario()
        assert scen["max_abs_parity_err"] <= 1.0e-5
        assert scen["anchored_exceed_deadband_frames"] > 0
        assert scen["anchored_exceed_deadband_negative_frames"] == scen["anchored_exceed_deadband_frames"]
        assert scen["non_turn_frames"] > 0
        assert scen["non_turn_zero_frames"] == scen["non_turn_frames"]
        assert scen["inside_deadband_frames"] > 0
        assert scen["inside_deadband_zero_frames"] == scen["inside_deadband_frames"]
    finally:
        env.close()


def test_evaluate_diagnostics_restores_turn_anchor_and_verifies_frames_cuda(tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for evaluate_diagnostics turn anchor integration test")

    from gobot.rl.locomotion.eval.diagnostics import DiagnosticScenarioSpec, evaluate_diagnostics
    from gobot.rl.locomotion.training import agent_config, run

    exp = Experiment(
        robot="g1",
        recipe="baseline",
        stage="flat",
        seed=7,
        num_envs=4,
        iterations=1,
        save_interval=1,
        eval_interval=100,
    )
    cfg = task_config(exp)
    cfg.rewards.turn_in_place_anchor = -1.0
    cfg.rewards.turn_in_place_anchor_deadband = 0.02
    cfg.rewards.turn_in_place_anchor_saturation = 0.80
    cfg.rewards.turn_in_place_anchor_braking_time = 0.80
    cfg.rewards.turn_in_place_anchor_min_command = 0.04
    cfg.rewards.turn_in_place_anchor_start_step = 240000
    agent = agent_config(exp, experiment_name=cfg.name)

    run_dir = tmp_path / "anchor_diag_run"
    run(
        exp,
        run_dir,
        backend="mujoco-warp",
        device="cuda:0",
        task_cfg=cfg,
        agent_cfg=agent,
        no_eval=True,
    )
    ckpt = run_dir / "model_000000.pt"
    assert ckpt.exists() and (run_dir / "config.json").exists()

    specs = (
        DiagnosticScenarioSpec(
            name="yaw_pos_0.3_smoke",
            kind="turn_in_place",
            command=(0.0, 0.0, 0.3),
            steps=35,
            steady_start_s=0.1,
            sequence=((0.0, (0.0, 0.0, 0.0)), (0.04, (0.0, 0.0, 0.3))),
        ),
        DiagnosticScenarioSpec(
            name="forward_0.2_smoke",
            kind="low_speed",
            command=(0.2, 0.0, 0.0),
            steps=20,
            steady_start_s=0.1,
            sequence=((0.0, (0.0, 0.0, 0.0)), (0.04, (0.2, 0.0, 0.0))),
        ),
    )

    # 1) Natural iter=1 counter (24 steps <= 240000): anchor inactive, not forced.
    rep_nat = evaluate_diagnostics(
        ckpt,
        scenarios=specs,
        num_envs=4,
        seed=71,
        backend="mujoco-warp",
        device="cuda:0",
        terrain="flat",
        restore_saved_rewards=True,
        verify_turn_anchor=True,
    )
    audit_nat = rep_nat["turn_anchor_audit"]
    assert audit_nat["restored_anchor_cfg"]["turn_in_place_anchor"] == pytest.approx(-1.0)
    assert audit_nat["restored_anchor_cfg"]["turn_in_place_anchor_saturation"] == pytest.approx(0.80)
    assert audit_nat["restored_anchor_cfg"]["turn_in_place_anchor_start_step"] == 240000
    assert audit_nat["checkpoint_natural_steps"] == 24
    assert audit_nat["eval_step_counter_start"] == 24
    assert audit_nat["eval_step_counter_forced"] is False
    assert audit_nat["anchor_active_at_eval"] is False
    assert audit_nat["anchor_forced_before_start_step"] is False
    assert audit_nat["inactive_step_frames"] == audit_nat["total_frames"]
    assert audit_nat["max_abs_parity_err"] <= 1.0e-5

    # 2) Forced counter past start_step (250000 > 240000): flagged as forced, pure turn > deadband < 0, non-turn == 0.
    rep_forced = evaluate_diagnostics(
        ckpt,
        scenarios=specs,
        num_envs=4,
        seed=71,
        backend="mujoco-warp",
        device="cuda:0",
        terrain="flat",
        restore_saved_rewards=True,
        training_step_counter=250000,
        verify_turn_anchor=True,
    )
    audit_f = rep_forced["turn_anchor_audit"]
    assert audit_f["eval_step_counter_start"] == 250000
    assert audit_f["eval_step_counter_forced"] is True
    assert audit_f["checkpoint_trained_with_anchor"] is False
    assert audit_f["anchor_active_at_eval"] is True
    assert audit_f["anchor_forced_before_start_step"] is True
    assert audit_f["active_step_frames"] == audit_f["total_frames"]
    assert audit_f["max_abs_parity_err"] <= 1.0e-5
    assert audit_f["anchored_exceed_deadband_frames"] > 0
    assert audit_f["anchored_exceed_deadband_negative_frames"] == audit_f["anchored_exceed_deadband_frames"]
    assert audit_f["non_turn_frames"] > 0
    assert audit_f["non_turn_zero_frames"] == audit_f["non_turn_frames"]
    # Non-pure-turn scenario must have strictly zero anchored frames and zero anchor reward.
    fwd_audit = audit_f["by_scenario"]["forward_0.2_smoke"]
    assert fwd_audit["anchored_frames"] == 0
    assert fwd_audit["non_turn_zero_frames"] == fwd_audit["total_frames"]
    assert fwd_audit["mean_anchor_reward_all_frames"] == pytest.approx(0.0, abs=1.0e-6)


def test_turn_anchor_frame_telemetry_counts_nonzero_penalty_separately():
    from gobot.rl.locomotion.ops.training_log import TrainingStatistics, format_training_log

    tracker = TurnInPlaceAnchorTracker(4, backend="numpy")
    # Env 0: stand -> pure turn, stays inside deadband (0.01 m <= 0.02 m) -> anchored, 0 penalty
    # Env 1: stand -> pure turn, moves 0.10 m > 0.02 m -> anchored, nonzero penalty
    # Env 2: moving -> pure turn (braking 0.8 s) -> pure turn, NOT anchored, 0 penalty
    # Env 3: straight walk -> NOT pure turn, NOT anchored, 0 penalty
    cmd0 = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float32)
    pos0 = np.zeros((4, 2), dtype=np.float32)
    tracker.step(cmd0, pos0, step_dt=0.02, deadband=0.02, saturation=0.80, braking_time=0.80, collect_stats=True)

    cmd1 = np.array([[0.0, 0.0, 0.3], [0.0, 0.0, -0.3], [0.0, 0.0, 0.3], [0.5, 0.0, 0.0]], dtype=np.float32)
    pos1 = np.array([[0.01, 0.0], [0.10, 0.0], [0.20, 0.0], [0.20, 0.0]], dtype=np.float32)
    excess, stats = tracker.step(
        cmd1, pos1, step_dt=0.02, deadband=0.02, saturation=0.80, braking_time=0.80, collect_stats=True
    )
    np.testing.assert_allclose(excess, [0.0, 0.08, 0.0, 0.0], atol=1.0e-6)
    # (turning=3, anchored=2, dist_sum=0.11, excess_sum=0.08, total=4, nonzero_penalty=1)
    np.testing.assert_allclose(stats, [3.0, 2.0, 0.11, 0.08, 4.0, 1.0], atol=1.0e-6)

    cfg = _make_g1_flat_cfg(anchor_weight=-1.5)
    ts = TrainingStatistics(4, 1, ("turn_in_place_anchor",), cfg, device="cpu")

    class _DummyDist:
        @staticmethod
        def reduce(values, maximum=False):
            if isinstance(values, torch.Tensor):
                return values.detach().cpu().tolist()
            return list(values)

    class _DummyEnv:
        cfg_obj = cfg
        terrain_assignments = ([0, 0, 0, 0], [0, 0, 0, 0])
        terrain_type_names = ("flat",)

    metrics_arr = torch.zeros((4, 9), dtype=torch.float32)
    metrics_arr[:, 8] = 1.0
    ts.record(
        torch.zeros((4, 1)),
        torch.zeros(4),
        torch.tensor([True, True, True, True]),
        {
            "reward_terms": torch.tensor([[0.0], [-0.12], [0.0], [0.0]]),
            "metrics": metrics_arr,
            "reset_reason": torch.tensor([2, 2, 2, 2]),
            "turn_anchor_sums": stats,
        },
    )
    summary = ts.summarize(_DummyDist(), _DummyEnv())
    log = summary["log"]
    assert log["TurnAnchor/pure_turn_frames"] == 3
    assert log["TurnAnchor/anchored_frames"] == 2
    assert log["TurnAnchor/nonzero_penalty_frames"] == 1
    assert log["TurnAnchor/pure_turn_frame_fraction"] == pytest.approx(0.75)
    assert log["TurnAnchor/anchored_frame_fraction"] == pytest.approx(0.50)
    assert log["TurnAnchor/nonzero_penalty_frame_fraction"] == pytest.approx(0.25)
    assert log["TurnAnchor/anchored_fraction"] == pytest.approx(2.0 / 3.0)
    assert log["TurnAnchor/nonzero_penalty_of_anchored"] == pytest.approx(0.50)
    assert log["TurnAnchor/mean_dist_m"] == pytest.approx(0.055)
    assert log["TurnAnchor/mean_excess_m"] == pytest.approx(0.04)

    rendered = format_training_log(
        {
            "iteration": 10000,
            "total_steps": 100,
            "steps_per_second": 1000.0,
            "collection_s": 0.1,
            "learning_s": 0.1,
            "episode_reward": 0.0,
            "episode_steps": 1.0,
            "action_std": 0.2,
            "learning_rate": 1.0e-5,
            "world_size": 1,
            "total_num_envs": 4,
            "episodes_completed": 4,
            "log": log,
            "action_clip_fraction": 0.0,
            "joint_effort_saturation_fraction": 0.0,
            "iteration_s": 0.2,
            "elapsed_s": 1.0,
        },
        target_iteration=18000,
        remaining_iterations=7999,
        average_iteration_s=0.2,
    )
    assert "TurnAnchor/pure_turn_frames: 3" in rendered
    assert "TurnAnchor/anchored_frames: 2" in rendered
    assert "TurnAnchor/nonzero_penalty_frames: 1" in rendered


def test_training_run_fork_from_restores_full_state_with_modified_config(tmp_path):
    import json
    from dataclasses import replace
    from gobot.rl.locomotion.training import agent_config, run

    exp_parent = Experiment(
        robot="g1",
        recipe="baseline",
        stage="flat",
        seed=42,
        num_envs=2,
        iterations=2,
        save_interval=2,
    )
    cfg_parent = task_config(exp_parent)
    agent = agent_config(exp_parent, experiment_name=cfg_parent.name)
    agent["num_steps_per_env"] = 4

    parent_dir = tmp_path / "parent"
    run(
        exp_parent,
        parent_dir,
        backend="mujoco-cpu",
        device="cpu",
        task_cfg=cfg_parent,
        agent_cfg=agent,
        no_eval=True,
    )
    parent_ckpt = parent_dir / "model_000001.pt"
    assert parent_ckpt.exists()
    parent_payload = torch.load(parent_ckpt, map_location="cpu", weights_only=False)
    assert parent_payload["iter"] == 1
    assert parent_payload["infos"]["rank_states"][0]["env_state"]["common_step_counter"] == 8

    # Mutate command sampling and enable turn_in_place_anchor after step 8 (changes signature!)
    cfg_fork = task_config(exp_parent)
    cfg_fork.command.rel_low_speed_envs = 0.35
    cfg_fork.command.low_speed_start_step = 8
    cfg_fork.rewards.turn_in_place_anchor = -1.5
    cfg_fork.rewards.turn_in_place_anchor_saturation = 0.80
    cfg_fork.rewards.turn_in_place_anchor_start_step = 8

    # Mutual exclusion guard
    with pytest.raises(ValueError, match="at most one of resume, initialize, or fork_from"):
        run(
            replace(exp_parent, iterations=1),
            tmp_path / "bad_mutual",
            backend="mujoco-cpu",
            device="cpu",
            task_cfg=cfg_fork,
            agent_cfg=agent,
            resume=parent_ckpt,
            fork_from=parent_ckpt,
            no_eval=True,
        )

    # Non-empty output dir guard (fork_from must not overwrite an existing dir)
    with pytest.raises(ValueError, match="output directory is not empty"):
        run(
            replace(exp_parent, iterations=1),
            parent_dir,
            backend="mujoco-cpu",
            device="cpu",
            task_cfg=cfg_fork,
            agent_cfg=agent,
            fork_from=parent_ckpt,
            no_eval=True,
        )

    # num_envs mismatch guard
    with pytest.raises(ValueError, match="fork_from requires the same world size and num_envs"):
        run(
            replace(exp_parent, num_envs=4, iterations=1),
            tmp_path / "bad_nenvs",
            backend="mujoco-cpu",
            device="cpu",
            task_cfg=cfg_fork,
            agent_cfg=agent,
            fork_from=parent_ckpt,
            no_eval=True,
        )

    # Resume with modified config must STILL fail signature check!
    with pytest.raises(ValueError, match="resume configuration signature changed"):
        run(
            replace(exp_parent, iterations=1),
            tmp_path / "bad_resume",
            backend="mujoco-cpu",
            device="cpu",
            task_cfg=cfg_fork,
            agent_cfg=agent,
            resume=parent_ckpt,
            no_eval=True,
        )

    # Explicit fork_from succeeds, starts at iter=2 (steps 9..16), writes provenance, and can later resume!
    fork_dir = tmp_path / "forked"
    summary = run(
        replace(exp_parent, iterations=2, save_interval=2),
        fork_dir,
        backend="mujoco-cpu",
        device="cpu",
        task_cfg=cfg_fork,
        agent_cfg=agent,
        fork_from=parent_ckpt,
        no_eval=True,
    )
    assert summary["completed_updates"] == 2
    assert summary["last_iteration"] == 3
    fork_ckpt = fork_dir / "model_000003.pt"
    assert fork_ckpt.exists()

    fork_cfg_json = json.loads((fork_dir / "config.json").read_text())
    assert fork_cfg_json["fork_from"] == str(parent_ckpt.resolve())
    fork_payload = torch.load(fork_ckpt, map_location="cpu", weights_only=False)
    assert fork_payload["iter"] == 3
    assert fork_payload["infos"]["fork_from"] == str(parent_ckpt.resolve())
    assert fork_payload["infos"]["fork_from_iter"] == 1
    assert fork_payload["infos"]["rank_states"][0]["env_state"]["common_step_counter"] == 16
    assert fork_payload["infos"]["training_signature"] != parent_payload["infos"]["training_signature"]
    # Optimizer state must continue from parent (not reset to 0 like initialize)
    parent_opt_steps = [int(v["step"]) for v in parent_payload["optimizer_state_dict"]["state"].values() if "step" in v]
    fork_opt_steps = [int(v["step"]) for v in fork_payload["optimizer_state_dict"]["state"].values() if "step" in v]
    assert parent_opt_steps and fork_opt_steps and min(fork_opt_steps) > max(parent_opt_steps)

    # Check metrics.jsonl recorded iterations 2 & 3 with TurnAnchor/* frame fields
    metric_rows = [json.loads(line) for line in (fork_dir / "metrics.jsonl").read_text().splitlines() if line.strip()]
    assert [row["iteration"] for row in metric_rows] == [2, 3]
    for row in metric_rows:
        assert "TurnAnchor/pure_turn_frames" in row["log"]
        assert "TurnAnchor/anchored_frames" in row["log"]
        assert "TurnAnchor/nonzero_penalty_frames" in row["log"]
        assert "TurnAnchor/pure_turn_frame_fraction" in row["log"]
        assert "TurnAnchor/anchored_frame_fraction" in row["log"]
        assert "TurnAnchor/nonzero_penalty_frame_fraction" in row["log"]

    # Forked run can subsequently be resumed cleanly under its own new signature!
    resumed = run(
        replace(exp_parent, iterations=1, save_interval=1),
        fork_dir,
        backend="mujoco-cpu",
        device="cpu",
        task_cfg=cfg_fork,
        agent_cfg=agent,
        resume=fork_ckpt,
        no_eval=True,
    )
    assert resumed["last_iteration"] == 4
    resumed_payload = torch.load(fork_dir / "model_000004.pt", map_location="cpu", weights_only=False)
    assert resumed_payload["infos"]["rank_states"][0]["env_state"]["common_step_counter"] == 20
