"""Unit and CPU/Warp integration tests for straight-motion world-yaw heading anchor."""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from gobot.rl.locomotion.config import VelocityRewardCfg
from gobot.rl.locomotion.eval.diagnostics import RESTORABLE_REWARD_KEYS
from gobot.rl.locomotion.ops.training_log import TrainingStatistics, format_training_log
from gobot.rl.locomotion.presets import Experiment, task_config
from gobot.rl.locomotion.terms import StraightHeadingAnchorTracker, heading_from_quat_numpy
from gobot.rl.locomotion.training import (
    _build_training_signature_data,
    _canonical_task_identity,
    _training_signature_hash,
)


def _wrap_diff(a: float, b: float) -> float:
    return math.atan2(math.sin(a - b), math.cos(a - b))


def _run_tracker_sequence(backend: str):
    device = torch.device("cpu") if backend == "torch" else None
    tracker = StraightHeadingAnchorTracker(5, backend=backend, device=device)

    def _to_f(arr):
        a = np.asarray(arr, dtype=np.float32)
        return torch.as_tensor(a, device=device) if backend == "torch" else a

    def _to_b(arr):
        a = np.asarray(arr, dtype=bool)
        return torch.as_tensor(a, device=device) if backend == "torch" else a

    def _to_i(arr):
        a = np.asarray(arr, dtype=np.int64)
        return torch.as_tensor(a, device=device) if backend == "torch" else a

    def _out(x):
        return x.detach().cpu().numpy() if backend == "torch" else np.asarray(x)

    # Seed initial pre-step spawn headings after reset:
    # Env 0: reset directly into straight forward [0.8, 0, 0] -> immediate lock at psi0=0.20
    # Env 1: stand 1 step (0.0 -> 0.10), then straight backward [-0.3, 0, 0] -> immediate lock at 0.10
    # Env 2: turn [0, 0, 0.6], then straight lateral [0, 0.3, 0] -> 0.06s (3-step) settling grace
    # Env 3: heading-controlled straight [0.8, 0, 0] (is_heading_env=True) -> always 0
    # Env 4: wraps across +/-pi boundary (seed=+3.10 -> -3.05, |delta|=0.133185 rad)
    tracker.seed_heading(_to_f([0.20, 0.0, -0.50, 1.0, 3.10]))

    step_dt = 0.02
    settling_time = 0.06
    deadband = 0.05
    saturation = 0.80

    excess_hist = []
    stats_hist = []

    steps = [
        # Step 0:
        # - env0 straight fwd from seeded reset (0.20 -> 0.35, |d|=0.15 -> ex=0.10)
        # - env1 stand (heading=0.10 -> follows 0.10, ex=0)
        # - env2 turn (heading=-0.20 -> follows -0.20, ex=0)
        # - env3 heading_env=True straight (heading=1.50 -> excluded, ex=0)
        # - env4 straight diag across +/-pi (3.10 -> -3.05, |d|=0.133185 -> ex=0.083185)
        (
            [[0.8, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.6], [0.8, 0.0, 0.0], [0.4, 0.3, 0.0]],
            [0.35, 0.10, -0.20, 1.50, -3.05],
            [False, False, False, True, False],
        ),
        # Step 1:
        # - env0 stays locked at 0.20, heading=0.23 -> |d|=0.03 <= db -> ex=0.0
        # - env1 enters bwd straight from stand -> locked at 0.10, heading=-0.10 -> |d|=0.20 -> ex=0.15
        # - env2 enters lat straight from turn -> settling t=0.00 -> follows -0.10, ex=0.0
        # - env3 heading_env=True -> ex=0.0
        # - env4 stays locked at 3.10, heading=-2.00 -> |d|=1.183185 -> clamped to sat=0.80
        (
            [[0.8, 0.0, 0.0], [-0.3, 0.0, 0.0], [0.0, 0.3, 0.0], [0.8, 0.0, 0.0], [0.4, 0.3, 0.0]],
            [0.23, -0.10, -0.10, 2.00, -2.00],
            [False, False, False, True, False],
        ),
        # Step 2:
        # - env0 stays locked at 0.20, heading=0.40 -> |d|=0.20 -> ex=0.15
        # - env1 stays locked at 0.10, heading=0.00 -> |d|=0.10 -> ex=0.05
        # - env2 settling t=0.02 < 0.06 -> follows -0.05, ex=0.0
        # - env3 pure turn -> ex=0.0
        # - env4 curve [0.6, 0.0, 0.4] -> not straight -> ex=0.0
        (
            [[0.8, 0.0, 0.0], [-0.3, 0.0, 0.0], [0.0, 0.3, 0.0], [0.0, 0.0, 0.3], [0.6, 0.0, 0.4]],
            [0.40, 0.00, -0.05, 2.20, -1.50],
            [False, False, False, False, False],
        ),
        # Step 3:
        # - env0 stays locked at 0.20, heading=0.45 -> |d|=0.25 -> ex=0.20
        # - env1 stays locked at 0.10, heading=0.02 -> |d|=0.08 -> ex=0.03
        # - env2 settling t=0.04 < 0.06 -> follows 0.00, ex=0.0
        # - env3 stand -> ex=0.0
        # - env4 stand -> ex=0.0
        (
            [[0.8, 0.0, 0.0], [-0.3, 0.0, 0.0], [0.0, 0.3, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            [0.45, 0.02, 0.00, 2.20, -1.50],
            [False, False, False, False, False],
        ),
        # Step 4:
        # - env0 stays locked at 0.20, heading=0.45 -> ex=0.20
        # - env1 stays locked at 0.10, heading=0.02 -> ex=0.03
        # - env2 settling t=0.06 >= 0.06 -> LOCKED at 0.00, heading=0.18 -> |d|=0.18 -> ex=0.13
        # - env3 enters straight from stand -> LOCKED at 2.20, heading=2.35 -> |d|=0.15 -> ex=0.10
        # - env4 stays stand
        (
            [[0.8, 0.0, 0.0], [-0.3, 0.0, 0.0], [0.0, 0.3, 0.0], [0.5, 0.0, 0.0], [0.0, 0.0, 0.0]],
            [0.45, 0.02, 0.18, 2.35, -1.50],
            [False, False, False, False, False],
        ),
    ]

    for cmd, heading, is_h in steps:
        ex, st = tracker.step(
            _to_f(cmd),
            _to_f(heading),
            is_heading_env=_to_b(is_h),
            step_dt=step_dt,
            deadband=deadband,
            saturation=saturation,
            settling_time=settling_time,
            min_command=0.05,
            collect_stats=True,
        )
        excess_hist.append(_out(ex))
        stats_hist.append(_out(st))

    # Mid-episode command change on env 0 (settled straight A -> straight B):
    # must re-lock immediately at heading=0.45 without settling grace!
    tracker.on_command_change(_to_i([0]), _to_f([0.45]))
    # Partial reset of env 1 only (with new spawn heading -1.0); env 2 stays locked at 0.00.
    tracker.reset(_to_i([1]))
    tracker.seed_heading(_to_f([-1.0]), _to_i([1]))
    # Env 4 starts turning on step 5, then enters straight on step 6, gets a command change while
    # still settling, and MUST remain in settling grace rather than locking early!
    ex5, st5 = tracker.step(
        _to_f([[1.2, 0.0, 0.0], [0.6, 0.0, 0.0], [0.0, 0.3, 0.0], [0.5, 0.0, 0.0], [0.0, 0.0, 0.5]]),
        _to_f([0.60, -0.80, 0.25, 2.35, -1.20]),
        is_heading_env=_to_b([False, False, False, False, False]),
        step_dt=step_dt,
        deadband=deadband,
        saturation=saturation,
        settling_time=settling_time,
        min_command=0.05,
        collect_stats=True,
    )
    excess_hist.append(_out(ex5))
    stats_hist.append(_out(st5))

    # Step 6: env 4 enters straight from turn (settling t=0.0)
    ex6, _ = tracker.step(
        _to_f([[1.2, 0.0, 0.0], [0.6, 0.0, 0.0], [0.0, 0.3, 0.0], [0.5, 0.0, 0.0], [0.8, 0.0, 0.0]]),
        _to_f([0.60, -0.80, 0.25, 2.35, -1.00]),
        is_heading_env=_to_b([False, False, False, False, False]),
        step_dt=step_dt,
        deadband=deadband,
        saturation=saturation,
        settling_time=settling_time,
        min_command=0.05,
        collect_stats=False,
    )
    excess_hist.append(_out(ex6))

    # Command change on env 4 WHILE still settling: must NOT unlock immediate lock!
    tracker.on_command_change(_to_i([4]), _to_f([-1.00]))
    ex7, _ = tracker.step(
        _to_f([[1.2, 0.0, 0.0], [0.6, 0.0, 0.0], [0.0, 0.3, 0.0], [0.5, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        _to_f([0.60, -0.80, 0.25, 2.35, -0.50]),
        is_heading_env=_to_b([False, False, False, False, False]),
        step_dt=step_dt,
        deadband=deadband,
        saturation=saturation,
        settling_time=settling_time,
        min_command=0.05,
        collect_stats=False,
    )
    excess_hist.append(_out(ex7))

    return np.asarray(excess_hist, dtype=np.float32), np.asarray(stats_hist, dtype=np.float32)


def test_straight_heading_anchor_tracker_semantics_and_numpy_torch_parity():
    np_excess, np_stats = _run_tracker_sequence("numpy")
    th_excess, th_stats = _run_tracker_sequence("torch")
    np.testing.assert_allclose(np_excess, th_excess, atol=1.0e-6)
    np.testing.assert_allclose(np_stats, th_stats, atol=1.0e-5)

    wrap_ex = abs(_wrap_diff(-3.05, 3.10)) - 0.05
    # Step 0: env0 immediate from seeded reset (0.10); env1 stand (0); env2 turn (0);
    #         env3 heading_env (0); env4 wrap across +/-pi (wrap_ex)
    np.testing.assert_allclose(np_excess[0], [0.10, 0.0, 0.0, 0.0, wrap_ex], atol=1.0e-5)
    # Step 1: env0 in deadband (0); env1 bwd from stand (0.15); env2 settling (0);
    #         env3 heading_env (0); env4 saturated (0.80)
    np.testing.assert_allclose(np_excess[1], [0.0, 0.15, 0.0, 0.0, 0.80], atol=1.0e-5)
    # Step 2: env0 (0.15), env1 (0.05), env2 still settling (0), env3 pure turn (0), env4 curve (0)
    np.testing.assert_allclose(np_excess[2], [0.15, 0.05, 0.0, 0.0, 0.0], atol=1.0e-5)
    # Step 3: env0 (0.20), env1 (0.03), env2 still settling t=0.04 (0), env3/4 stand (0)
    np.testing.assert_allclose(np_excess[3], [0.20, 0.03, 0.0, 0.0, 0.0], atol=1.0e-5)
    # Step 4: env0 (0.20), env1 (0.03), env2 locked after 0.06s (0.13), env3 from stand (0.10), env4 stand (0)
    np.testing.assert_allclose(np_excess[4], [0.20, 0.03, 0.13, 0.10, 0.0], atol=1.0e-5)
    # Step 5 after env0 straight->straight relock at 0.45 (to 0.60 -> ex=0.10),
    # env1 partial reset+seed at -1.0 (to -0.80 -> ex=0.15),
    # env2 untouched locked at 0.00 (to 0.25 -> ex=0.20),
    # env3 untouched locked at 2.20 (at 2.35 -> ex=0.10), env4 turn (0.0)
    np.testing.assert_allclose(np_excess[5], [0.10, 0.15, 0.20, 0.10, 0.0], atol=1.0e-5)
    # Step 6 & 7: env4 entered straight from turn, then got command change while settling -> still 0.0
    assert float(np_excess[6, 4]) == pytest.approx(0.0, abs=1.0e-6)
    assert float(np_excess[7, 4]) == pytest.approx(0.0, abs=1.0e-6)

    # Verify 10-element stats on step 0: straight=2 (env0 fwd, env4 diag), anchored=2, total=5, nonzero=2
    st0 = np_stats[0]
    assert len(st0) == 10
    assert st0[0] == pytest.approx(2.0)  # straight_frames
    assert st0[1] == pytest.approx(2.0)  # anchored_frames
    assert st0[4] == pytest.approx(5.0)  # total_frames
    assert st0[5] == pytest.approx(2.0)  # nonzero_penalty_frames
    assert st0[6] == pytest.approx(1.0)  # fwd (env0)
    assert st0[7] == pytest.approx(0.0)  # bwd
    assert st0[8] == pytest.approx(0.0)  # lat
    assert st0[9] == pytest.approx(1.0)  # diag (env4)
    # Verify step 4: 4 straight (env0 fwd, env1 bwd, env2 lat, env3 fwd), all 4 anchored & nonzero
    st4 = np_stats[4]
    assert st4[0] == pytest.approx(4.0)
    assert st4[1] == pytest.approx(4.0)
    assert st4[5] == pytest.approx(4.0)
    assert st4[6] == pytest.approx(2.0)  # fwd (env0, env3)
    assert st4[7] == pytest.approx(1.0)  # bwd (env1)
    assert st4[8] == pytest.approx(1.0)  # lat (env2)
    assert st4[9] == pytest.approx(0.0)  # diag
    assert st4[6] + st4[7] + st4[8] + st4[9] == pytest.approx(st4[0])


def test_straight_heading_anchor_tracker_unseeded_fallback():
    """Fallback when reset() is called without seed_heading(): step 0 follows heading safely."""
    for backend in ("numpy", "torch"):
        dev = torch.device("cpu") if backend == "torch" else None
        tracker = StraightHeadingAnchorTracker(1, backend=backend, device=dev)
        cmd = torch.tensor([[0.8, 0.0, 0.0]]) if backend == "torch" else np.array([[0.8, 0.0, 0.0]], dtype=np.float32)
        h0 = torch.tensor([2.5]) if backend == "torch" else np.array([2.5], dtype=np.float32)
        ex0, _ = tracker.step(cmd, h0, step_dt=0.02, settling_time=0.04)
        val0 = float(ex0[0].item()) if backend == "torch" else float(ex0[0])
        assert val0 == pytest.approx(0.0, abs=1.0e-6)


def test_straight_heading_anchor_tracker_mirror_symmetry():
    for backend in ("numpy", "torch"):
        dev = torch.device("cpu") if backend == "torch" else None
        t_orig = StraightHeadingAnchorTracker(2, backend=backend, device=dev)
        t_mir = StraightHeadingAnchorTracker(2, backend=backend, device=dev)

        def _to(arr):
            a = np.asarray(arr, dtype=np.float32)
            return torch.as_tensor(a, device=dev) if backend == "torch" else a

        t_orig.seed_heading(_to([3.10, -0.40]))
        t_mir.seed_heading(_to([-3.10, 0.40]))
        cmds = [
            [[0.8, 0.0, 0.0], [0.0, 0.3, 0.0]],
            [[0.8, 0.0, 0.0], [0.4, -0.2, 0.0]],
            [[0.0, 0.0, 0.4], [-0.5, 0.0, 0.0]],
        ]
        heads = [
            [-3.02, -0.25],
            [-2.90, -0.10],
            [-2.50, 0.15],
        ]
        for cmd, h in zip(cmds, heads, strict=True):
            cmd_a = np.asarray(cmd, dtype=np.float32)
            cmd_m = cmd_a.copy()
            cmd_m[:, 1] *= -1.0
            cmd_m[:, 2] *= -1.0
            h_a = np.asarray(h, dtype=np.float32)
            h_m = -h_a
            ex1, st1 = t_orig.step(_to(cmd_a), _to(h_a), step_dt=0.02, settling_time=0.02, collect_stats=True)
            ex2, st2 = t_mir.step(_to(cmd_m), _to(h_m), step_dt=0.02, settling_time=0.02, collect_stats=True)
            if backend == "torch":
                torch.testing.assert_close(ex1, ex2, atol=1.0e-6, rtol=0.0)
                torch.testing.assert_close(st1, st2, atol=1.0e-6, rtol=0.0)
            else:
                np.testing.assert_allclose(ex1, ex2, atol=1.0e-6)
                np.testing.assert_allclose(st1, st2, atol=1.0e-6)


def test_straight_heading_anchor_config_validation_and_signature_compatibility():
    with pytest.raises(ValueError, match="straight_heading_anchor must be finite"):
        VelocityRewardCfg(straight_heading_anchor=float("nan"))
    with pytest.raises(ValueError, match="deadband"):
        VelocityRewardCfg(straight_heading_anchor_deadband=-0.01)
    with pytest.raises(ValueError, match="saturation"):
        VelocityRewardCfg(straight_heading_anchor_saturation=0.0)
    with pytest.raises(ValueError, match="settling_time"):
        VelocityRewardCfg(straight_heading_anchor_settling_time=-0.1)
    with pytest.raises(ValueError, match="min_command"):
        VelocityRewardCfg(straight_heading_anchor_min_command=-0.01)
    with pytest.raises(ValueError, match="straight_heading_anchor_start_step"):
        VelocityRewardCfg(straight_heading_anchor_start_step=-1)
    with pytest.raises(ValueError, match="straight_heading_anchor_start_step"):
        VelocityRewardCfg(straight_heading_anchor_start_step=True)
    with pytest.raises(ValueError, match="straight_heading_anchor_start_step"):
        VelocityRewardCfg(straight_heading_anchor_start_step=1.5)

    keys = (
        "straight_heading_anchor",
        "straight_heading_anchor_deadband",
        "straight_heading_anchor_saturation",
        "straight_heading_anchor_settling_time",
        "straight_heading_anchor_min_command",
        "straight_heading_anchor_start_step",
    )
    for key in keys:
        assert key in RESTORABLE_REWARD_KEYS

    exp = Experiment(robot="g1", recipe="baseline", stage="flat", seed=42, num_envs=4, iterations=10)
    cfg_default = task_config(exp)
    ident_default = _canonical_task_identity(cfg_default)
    for key in keys:
        assert key not in ident_default["rewards"]

    cfg_enabled = task_config(exp)
    cfg_enabled.rewards = replace(cfg_enabled.rewards, straight_heading_anchor=-1.0)
    cfg_start_step = task_config(exp)
    cfg_start_step.rewards = replace(
        cfg_start_step.rewards,
        straight_heading_anchor=-1.0,
        straight_heading_anchor_start_step=100,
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


def _make_g1_flat_cfg(
    *,
    anchor_weight: float,
    source: str = "external",
    heading_command: bool = False,
    rel_heading_envs: float = 0.0,
    rel_forward_envs: float = 0.0,
    rel_standing_envs: float = 0.0,
    resampling_time_range: tuple[float, float] = (3.0, 8.0),
    randomize_reset_yaw: bool = True,
    deadband: float = 0.0,
    settling_time: float = 0.04,
    start_step: int = 0,
):
    exp = Experiment(robot="g1", recipe="baseline", stage="flat", seed=7, num_envs=3, iterations=10)
    cfg = task_config(exp)
    cfg.domain_randomization.enabled = False
    cfg.push_enabled = False
    cfg.observations.actor_noise = False
    cfg.capture_transitions = True
    cfg.randomize_reset_yaw = randomize_reset_yaw
    cfg.command.source = source
    cfg.command.heading_command = heading_command
    cfg.command.rel_heading_envs = rel_heading_envs
    cfg.command.rel_forward_envs = rel_forward_envs
    cfg.command.rel_standing_envs = rel_standing_envs
    cfg.command.resampling_time_range = resampling_time_range
    cfg.rewards.straight_heading_anchor = anchor_weight
    cfg.rewards.straight_heading_anchor_deadband = deadband
    cfg.rewards.straight_heading_anchor_saturation = 0.80
    cfg.rewards.straight_heading_anchor_settling_time = settling_time
    cfg.rewards.straight_heading_anchor_min_command = 0.05
    cfg.rewards.straight_heading_anchor_start_step = start_step
    return cfg


def _to_np(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _current_heading_np(env, *, backend: str) -> np.ndarray:
    if backend == "warp":
        return env._heading().detach().cpu().numpy()
    return heading_from_quat_numpy(env.backend.state.base_quaternion)


def _run_external_env_checks(env, *, backend: str):
    is_torch = backend == "warp"
    dev = "cuda:0" if is_torch else None

    def _cmd(rows):
        arr = np.asarray(rows, dtype=np.float32)
        return torch.as_tensor(arr, device=dev) if is_torch else arr

    def _act(rows):
        arr = np.asarray(rows, dtype=np.float32)
        return torch.as_tensor(arr, device=dev) if is_torch else arr

    assert "straight_heading_anchor" in env._reward_term_names
    anchor_idx = env._reward_term_names.index("straight_heading_anchor")
    env.reset(seed=7)

    # 1. After reset: fresh=True, has_anchor_yaw=True, anchor_yaw == spawn yaw.
    assert bool(np.all(_to_np(env._straight_heading_anchor.fresh)))
    assert bool(np.all(_to_np(env._straight_heading_anchor.has_anchor_yaw)))
    spawn_heading = _current_heading_np(env, backend=backend).copy()
    np.testing.assert_allclose(
        _to_np(env._straight_heading_anchor.anchor_yaw), spawn_heading, atol=1.0e-5
    )

    # Craft a mild asymmetric hip-yaw action to guarantee non-zero yaw change on step 1.
    yaw_action = np.zeros((3, env.num_actions), dtype=np.float32)
    joint_names = list(env.cfg_obj.joint_names)
    for jname in ("left_hip_yaw_joint", "right_hip_yaw_joint", "waist_yaw_joint"):
        if jname in joint_names:
            yaw_action[:, joint_names.index(jname)] = 0.45

    # Step 1:
    # - env 0: direct straight [0.8, 0, 0] right after reset -> locks at spawn_heading[0] on step 1!
    # - env 1: stand [0, 0, 0] -> follows heading, penalty 0
    # - env 2: pure turn [0, 0, 0.5] -> follows heading, penalty 0
    cmd1 = [[0.8, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.5]]
    env.set_command(_cmd(cmd1))
    env.set_command(_cmd(cmd1))  # duplicate idempotence check
    state1 = env.step(_act(yaw_action))
    np.testing.assert_allclose(
        _to_np(env._straight_heading_anchor.anchor_yaw)[0], spawn_heading[0], atol=1.0e-5
    )
    rterms1 = _to_np(state1.info["training_stats"]["reward_terms"])
    assert float(rterms1[1, anchor_idx]) == pytest.approx(0.0, abs=1.0e-6)
    assert float(rterms1[2, anchor_idx]) == pytest.approx(0.0, abs=1.0e-6)
    # Check exact step-1 penalty matches |wrap(h_reward - spawn_heading[0])| * weight.
    h1_rew = heading_from_quat_numpy(_to_np(state1.info["transition_state"]["base_quaternion"]))
    expected_r0_step1 = float(env.cfg_obj.rewards.straight_heading_anchor) * abs(
        _wrap_diff(float(h1_rew[0]), float(spawn_heading[0]))
    )
    assert float(rterms1[0, anchor_idx]) == pytest.approx(expected_r0_step1, abs=1.0e-5)

    # During stand step 1, anchor tracks reward-time heading; when set_command transitions
    # stand -> straight before step 2, anchor locks to exact post-forward pre-step heading h1[1].
    np.testing.assert_allclose(
        _to_np(env._straight_heading_anchor.anchor_yaw)[1], float(h1_rew[1]), atol=1.0e-5
    )
    h1 = _current_heading_np(env, backend=backend).copy()
    pre_step_heading_env1 = float(h1[1])

    # Step 2:
    # - env 0: repeated identical [0.8, 0, 0] -> MUST NOT re-lock (still spawn_heading[0])!
    # - env 1: stand -> straight [0.8, 0, 0] -> MUST lock at pre_step_heading_env1!
    # - env 2: turn -> straight [0.8, 0, 0] -> settling grace (0.04s), penalty 0!
    cmd2 = [[0.8, 0.0, 0.0], [0.8, 0.0, 0.0], [0.8, 0.0, 0.0]]
    env.set_command(_cmd(cmd2))
    env.set_command(_cmd(cmd2))
    state2 = env.step(_act(yaw_action))
    rterms2 = _to_np(state2.info["training_stats"]["reward_terms"]).copy()
    stats2_snapshot = {
        k: (v.clone() if isinstance(v, torch.Tensor) else np.asarray(v).copy())
        for k, v in state2.info["training_stats"].items()
    }
    rew2_snapshot = _to_np(state2.reward).copy()
    np.testing.assert_allclose(
        _to_np(env._straight_heading_anchor.anchor_yaw)[0], spawn_heading[0], atol=1.0e-5
    )
    np.testing.assert_allclose(
        _to_np(env._straight_heading_anchor.anchor_yaw)[1], pre_step_heading_env1, atol=1.0e-5
    )
    assert float(rterms2[2, anchor_idx]) == pytest.approx(0.0, abs=1.0e-6)
    ha = _to_np(state2.info["training_stats"]["heading_anchor_sums"])
    assert len(ha) == 10
    assert float(ha[0]) == pytest.approx(3.0)  # all 3 straight
    assert float(ha[1]) == pytest.approx(2.0)  # env 0 & env 1 anchored; env 2 settling
    assert float(ha[4]) == pytest.approx(3.0)  # total frames
    assert float(ha[6]) == pytest.approx(3.0)  # all 3 pure forward

    # Step 3: env 0 changes straight command [0.8, 0, 0] -> [1.2, 0, 0] (must re-lock at h2[0]);
    # env 1 repeats identical [0.8, 0, 0] (must STAY at pre_step_heading_env1!).
    h2 = _current_heading_np(env, backend=backend).copy()
    cmd3 = [[1.2, 0.0, 0.0], [0.8, 0.0, 0.0], [0.8, 0.0, 0.0]]
    env.set_command(_cmd(cmd3))
    env.step(_act(yaw_action))
    np.testing.assert_allclose(
        _to_np(env._straight_heading_anchor.anchor_yaw)[0], h2[0], atol=1.0e-5
    )
    np.testing.assert_allclose(
        _to_np(env._straight_heading_anchor.anchor_yaw)[1], pre_step_heading_env1, atol=1.0e-5
    )

    # Partial reset of env 2 only: must preserve env 0 and env 1 anchors!
    anchor_before_partial = _to_np(env._straight_heading_anchor.anchor_yaw).copy()
    if is_torch:
        env.reset(env_ids=torch.tensor([2], dtype=torch.long, device=dev))
    else:
        env.reset(env_ids=np.array([2], dtype=np.int64))
    assert not bool(_to_np(env._straight_heading_anchor.fresh)[0])
    assert not bool(_to_np(env._straight_heading_anchor.fresh)[1])
    assert bool(_to_np(env._straight_heading_anchor.fresh)[2])
    np.testing.assert_allclose(
        _to_np(env._straight_heading_anchor.anchor_yaw)[:2], anchor_before_partial[:2], atol=1.0e-5
    )

    # Verify TrainingStatistics emits HeadingAnchor/* and formats cleanly.
    class _DummyDist:
        @staticmethod
        def reduce(values, maximum=False):
            if isinstance(values, torch.Tensor):
                return values.detach().cpu().tolist()
            return list(values)

    stat_dev = dev if is_torch else "cpu"
    ts = TrainingStatistics(3, env.num_actions, env._reward_term_names, env.cfg_obj, device=stat_dev)
    done_t = torch.tensor([True, True, True], device=stat_dev)
    act_t = torch.as_tensor(yaw_action, device=stat_dev)
    rew_t = torch.as_tensor(rew2_snapshot, device=stat_dev)
    stats2_record = {
        k: (torch.as_tensor(v, device=stat_dev) if not isinstance(v, torch.Tensor) else v.to(stat_dev))
        for k, v in stats2_snapshot.items()
    }
    ts.record(act_t, rew_t, done_t, stats2_record)
    summary = ts.summarize(_DummyDist(), env)
    log = summary["log"]
    assert "Episode_Reward/straight_heading_anchor" in log
    assert log["HeadingAnchor/straight_frames"] == 3
    assert log["HeadingAnchor/anchored_frames"] == 2
    assert log["HeadingAnchor/straight_frame_fraction"] == pytest.approx(1.0)
    assert log["HeadingAnchor/anchored_frame_fraction"] == pytest.approx(2.0 / 3.0)
    assert log["HeadingAnchor/fwd_frame_fraction"] == pytest.approx(1.0)
    assert log["HeadingAnchor/bwd_frame_fraction"] == pytest.approx(0.0)
    assert log["HeadingAnchor/lat_frame_fraction"] == pytest.approx(0.0)
    assert log["HeadingAnchor/mean_abs_yaw_deg"] is not None
    rendered = format_training_log(
        {
            "iteration": 1,
            "total_steps": 3,
            "steps_per_second": 100.0,
            "collection_s": 0.1,
            "learning_s": 0.1,
            "learning_rate": 1e-3,
            "world_size": 1,
            "total_num_envs": 3,
            "episodes_completed": 3,
            "action_clip_fraction": 0.0,
            "joint_effort_saturation_fraction": 0.0,
            "iteration_s": 0.2,
            "elapsed_s": 0.2,
            "log": log,
        },
        target_iteration=10,
        remaining_iterations=9,
        average_iteration_s=0.2,
    )
    assert "HeadingAnchor/straight_frames" in rendered


@pytest.mark.parametrize("backend", ["cpu", "warp"])
def test_straight_heading_anchor_zero_weight_and_external_semantics(backend: str):
    if backend == "warp" and not torch.cuda.is_available():
        pytest.skip("CUDA required for Warp heading anchor integration test")

    if backend == "warp":
        from gobot.rl.locomotion.warp_env import WarpVelocityEnv

        env_cls = WarpVelocityEnv
        kw = {"device": "cuda:0"}
    else:
        from gobot.rl.locomotion.cpu_env import CpuVelocityEnv

        env_cls = CpuVelocityEnv
        kw = {"collect_step_extras": True}

    cfg_off = _make_g1_flat_cfg(anchor_weight=0.0)
    env_off = env_cls(cfg_off, num_envs=3, seed=7, **kw)
    try:
        assert "straight_heading_anchor" not in env_off._reward_term_names
        assert env_off._straight_heading_anchor is None
    finally:
        env_off.close()

    cfg_on = _make_g1_flat_cfg(anchor_weight=-1.0, deadband=0.0, settling_time=0.04, start_step=0)
    env = env_cls(cfg_on, num_envs=3, seed=7, collect_training_stats=True, **kw)
    try:
        _run_external_env_checks(env, backend=backend)
    finally:
        env.close()


@pytest.mark.parametrize("backend", ["cpu", "warp"])
def test_straight_heading_anchor_internal_resample_heading_exclusion_and_resume_clears_old_anchor(
    backend: str,
):
    if backend == "warp" and not torch.cuda.is_available():
        pytest.skip("CUDA required for Warp heading anchor internal/resume test")

    if backend == "warp":
        from gobot.rl.locomotion.warp_env import WarpVelocityEnv

        env_cls = WarpVelocityEnv
        dev = "cuda:0"
        kw = {"device": dev}
    else:
        from gobot.rl.locomotion.cpu_env import CpuVelocityEnv

        env_cls = CpuVelocityEnv
        dev = None
        kw = {"collect_step_extras": True}

    def _act(rows):
        arr = np.asarray(rows, dtype=np.float32)
        return torch.as_tensor(arr, device=dev) if backend == "warp" else arr

    # Part A: heading_command=True with rel_heading_envs=1.0 must strictly exclude heading envs!
    cfg_h = _make_g1_flat_cfg(
        anchor_weight=-1.0,
        source="internal",
        heading_command=True,
        rel_heading_envs=1.0,
        rel_forward_envs=0.0,
        rel_standing_envs=0.0,
        deadband=0.0,
    )
    env_h = env_cls(cfg_h, num_envs=3, seed=11, collect_training_stats=True, **kw)
    try:
        env_h.reset(seed=11)
        idx_h = env_h._reward_term_names.index("straight_heading_anchor")
        zeros = np.zeros((3, env_h.num_actions), dtype=np.float32)
        for _ in range(3):
            st = env_h.step(_act(zeros))
            rterms = _to_np(st.info["training_stats"]["reward_terms"])
            np.testing.assert_allclose(rterms[:, idx_h], [0.0, 0.0, 0.0], atol=1.0e-6)
            ha = _to_np(st.info["training_stats"]["heading_anchor_sums"])
            assert float(ha[0]) == pytest.approx(0.0)  # 0 straight frames when all envs are heading envs
    finally:
        env_h.close()

    # Part B: internal straight->straight resample re-locks anchor (with cycle_velocity_tracker OFF)
    # AND load_training_state_dict clears old episode anchor state while preserving common_step_counter!
    cfg_int = _make_g1_flat_cfg(
        anchor_weight=-1.0,
        source="internal",
        heading_command=False,
        rel_heading_envs=0.0,
        rel_forward_envs=1.0,
        rel_standing_envs=0.0,
        resampling_time_range=(0.04, 0.04),  # resamples every 2 steps!
        randomize_reset_yaw=True,
        deadband=0.0,
        settling_time=0.50,
    )
    assert cfg_int.rewards.track_velocity_cycle_mean == 0.0
    env = env_cls(cfg_int, num_envs=3, seed=19, collect_training_stats=True, **kw)
    try:
        assert env._cycle_velocity_tracker is None
        env.reset(seed=19)
        yaw_act = np.zeros((3, env.num_actions), dtype=np.float32)
        joint_names = list(env.cfg_obj.joint_names)
        for jname in ("left_hip_yaw_joint", "right_hip_yaw_joint", "waist_yaw_joint"):
            if jname in joint_names:
                yaw_act[:, joint_names.index(jname)] = 0.40

        # Step 1: straight_time=0.0, anchored at spawn heading.
        env.step(_act(yaw_act))
        anchor_after_step1 = _to_np(env._straight_heading_anchor.anchor_yaw).copy()
        # Step 2: resampling_time_range=0.04s expires at end of step 2 -> triggers on_command_change!
        env.step(_act(yaw_act))
        heading_after_step2 = _current_heading_np(env, backend=backend).copy()
        # Anchor must have been re-locked to heading_after_step2, straight_time reset to 0, was_straight cleared!
        np.testing.assert_allclose(
            _to_np(env._straight_heading_anchor.anchor_yaw), heading_after_step2, atol=1.0e-5
        )
        assert bool(np.all(_to_np(env._straight_heading_anchor.straight_time) == 0.0))
        assert bool(np.all(~_to_np(env._straight_heading_anchor.was_straight)))
        # Step 3: new straight segment locks immediately (no 0.50s settling delay!) at heading_after_step2.
        st3 = env.step(_act(yaw_act))
        np.testing.assert_allclose(
            _to_np(env._straight_heading_anchor.anchor_yaw), heading_after_step2, atol=1.0e-5
        )
        ha3 = _to_np(st3.info["training_stats"]["heading_anchor_sums"])
        assert float(ha3[1]) == pytest.approx(3.0)  # all 3 immediately anchored after straight->straight resample
        assert not np.allclose(anchor_after_step1, heading_after_step2, atol=1.0e-4)

        # Resume / load_training_state_dict check:
        env.set_training_progress(1234)
        saved_state = env.training_state_dict()
        # Verify old episode has non-trivial anchor state before restore.
        if backend == "warp":
            env._straight_heading_anchor.anchor_yaw.fill_(2.75)
            env._straight_heading_anchor.straight_time.fill_(4.2)
            env._straight_heading_anchor.was_straight.fill_(True)
        else:
            env._straight_heading_anchor.anchor_yaw[:] = 2.75
            env._straight_heading_anchor.straight_time[:] = 4.2
            env._straight_heading_anchor.was_straight[:] = True

        env.load_training_state_dict(saved_state)
        assert int(env.common_step_counter) == 1234
        # Old anchor & timers must be completely cleared and replaced by fresh spawn heading!
        new_spawn_heading = _current_heading_np(env, backend=backend).copy()
        assert bool(np.all(_to_np(env._straight_heading_anchor.fresh)))
        assert bool(np.all(_to_np(env._straight_heading_anchor.has_anchor_yaw)))
        assert bool(np.all(_to_np(env._straight_heading_anchor.straight_time) == 0.0))
        assert bool(np.all(~_to_np(env._straight_heading_anchor.was_straight)))
        np.testing.assert_allclose(
            _to_np(env._straight_heading_anchor.anchor_yaw), new_spawn_heading, atol=1.0e-5
        )
        assert not np.allclose(_to_np(env._straight_heading_anchor.anchor_yaw), 2.75, atol=1.0e-3)
    finally:
        env.close()


@pytest.mark.parametrize("backend", ["cpu", "warp"])
def test_straight_heading_anchor_start_step_boundary(backend: str):
    if backend == "warp" and not torch.cuda.is_available():
        pytest.skip("CUDA required for Warp heading anchor start_step test")

    if backend == "warp":
        from gobot.rl.locomotion.warp_env import WarpVelocityEnv

        env_cls = WarpVelocityEnv
        dev = "cuda:0"
        kw = {"device": dev}
    else:
        from gobot.rl.locomotion.cpu_env import CpuVelocityEnv

        env_cls = CpuVelocityEnv
        dev = None
        kw = {"collect_step_extras": True}

    def _cmd(rows):
        arr = np.asarray(rows, dtype=np.float32)
        return torch.as_tensor(arr, device=dev) if backend == "warp" else arr

    def _act(rows):
        arr = np.asarray(rows, dtype=np.float32)
        return torch.as_tensor(arr, device=dev) if backend == "warp" else arr

    cfg = _make_g1_flat_cfg(
        anchor_weight=-1.0,
        source="external",
        deadband=0.0,
        settling_time=0.04,
        start_step=5,
        randomize_reset_yaw=False,
    )
    env = env_cls(cfg, num_envs=3, seed=7, collect_training_stats=True, **kw)
    try:
        env.reset(seed=7)
        anchor_idx = env._reward_term_names.index("straight_heading_anchor")
        spawn_h0 = float(_current_heading_np(env, backend=backend)[0])
        yaw_act = np.zeros((3, env.num_actions), dtype=np.float32)
        joint_names = list(env.cfg_obj.joint_names)
        for jname in ("left_hip_yaw_joint", "right_hip_yaw_joint", "waist_yaw_joint"):
            if jname in joint_names:
                yaw_act[0, joint_names.index(jname)] = 0.6

        cmd = [[0.8, 0.0, 0.0], [0.0, 0.0, 0.3], [0.0, 0.0, 0.0]]
        env.set_command(_cmd(cmd))
        # Steps 1..5: common_step_counter <= 5 -> penalty strictly 0, stats omitted, anchor stays locked.
        for step_num in range(1, 6):
            st = env.step(_act(yaw_act))
            assert int(env.common_step_counter) == step_num
            rterms = _to_np(st.info["training_stats"]["reward_terms"])
            np.testing.assert_allclose(rterms[:, anchor_idx], [0.0, 0.0, 0.0], atol=1.0e-6)
            assert "heading_anchor_sums" not in st.info["training_stats"]
            np.testing.assert_allclose(
                _to_np(env._straight_heading_anchor.anchor_yaw)[0], spawn_h0, atol=1.0e-5
            )

        # Step 6: common_step_counter == 6 > 5 -> penalty strictly negative for env 0, 0 for env 1/2!
        st6 = env.step(_act(yaw_act))
        assert int(env.common_step_counter) == 6
        rterms6 = _to_np(st6.info["training_stats"]["reward_terms"])
        h6_rew = heading_from_quat_numpy(_to_np(st6.info["transition_state"]["base_quaternion"]))
        expected_r0 = -1.0 * abs(_wrap_diff(float(h6_rew[0]), spawn_h0))
        assert expected_r0 < -1.0e-5, f"expected env 0 to accumulate non-zero yaw before step 6, got {expected_r0}"
        assert float(rterms6[0, anchor_idx]) == pytest.approx(expected_r0, abs=1.0e-5)
        assert float(rterms6[1, anchor_idx]) == pytest.approx(0.0, abs=1.0e-6)
        assert float(rterms6[2, anchor_idx]) == pytest.approx(0.0, abs=1.0e-6)
        assert "heading_anchor_sums" in st6.info["training_stats"]
        np.testing.assert_allclose(
            _to_np(env._straight_heading_anchor.anchor_yaw)[0], spawn_h0, atol=1.0e-5
        )
    finally:
        env.close()


def test_straight_heading_anchor_end_to_end_train_telemetry_and_verify_export(tmp_path):
    """Short rough training smoke with straight_heading_anchor=-1.0 + ONNX verify_export parity."""
    import json
    from gobot.rl.locomotion.eval.verify_export import verify_export
    from gobot.rl.locomotion.training import agent_config, run

    exp = Experiment(
        robot="g1",
        recipe="baseline",
        stage="rough",
        seed=42,
        num_envs=4,
        iterations=1,
        hours=0.1,
        save_interval=1,
        use_symmetry_augmentation=True,
    )
    cfg = task_config(exp)
    cfg.scene_path = "res://g1_scene.jscn"
    cfg.observations.include_height_scan = True
    cfg.mujoco_solver_settings = {
        **cfg.mujoco_solver_settings,
        "convex_collision_iterations": 50,
    }
    cfg.gait_clock.enabled = True
    cfg.gait_clock.run_launch_clock_s = 0.40
    cfg.rewards.straight_heading_anchor = -1.0
    cfg.rewards.straight_heading_anchor_deadband = 0.05
    cfg.rewards.straight_heading_anchor_saturation = 0.80
    cfg.rewards.straight_heading_anchor_settling_time = 0.5
    cfg.rewards.straight_heading_anchor_min_command = 0.05
    cfg.rewards.straight_heading_anchor_start_step = 0

    agent = agent_config(exp, experiment_name=cfg.name)
    agent["num_steps_per_env"] = 4
    agent["actor"]["hidden_dims"] = [64, 32]
    agent["critic"]["hidden_dims"] = [64, 32]

    out_dir = tmp_path / "hanchor_rough_smoke"
    run(
        exp,
        out_dir,
        task_cfg=cfg,
        agent_cfg=agent,
        backend="mujoco-cpu",
        device="cpu",
        no_eval=True,
    )
    ckpt = out_dir / "model_final.pt"
    assert ckpt.exists()
    metrics_lines = (out_dir / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(metrics_lines) >= 1
    row = json.loads(metrics_lines[-1])
    log = row["log"]
    assert "HeadingAnchor/straight_frame_fraction" in log
    assert "HeadingAnchor/fwd_frame_fraction" in log
    assert "HeadingAnchor/bwd_frame_fraction" in log
    assert "HeadingAnchor/lat_frame_fraction" in log

    onnx_path = out_dir / "policy.onnx"
    report = verify_export(ckpt, onnx_path)
    assert report["passed"] is True
    assert report["maximum_absolute_action_error"] <= 1.0e-5
    assert onnx_path.is_file()
    import onnxruntime as ort
    from gobot.rl.policy import policy_manifest_from_onnx_metadata

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    deployed = policy_manifest_from_onnx_metadata(sess.get_modelmeta().custom_metadata_map)
    assert deployed is not None
    assert deployed.observation_spec["dim"] == 289
    assert deployed.scene_path == "res://g1_scene.jscn"

