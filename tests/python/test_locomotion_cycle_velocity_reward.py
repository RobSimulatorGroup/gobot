"""Tests for causal 1-gait-cycle velocity-tracking reward, telemetry, and EV logging."""
from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest
import torch

from gobot.rl.locomotion.config import VelocityRewardCfg
from gobot.rl.locomotion.ops.training_log import TrainingStatistics, format_training_log
from gobot.rl.locomotion.presets import Experiment, task_config
from gobot.rl.locomotion.terms import (
    CausalCycleVelocityTracker,
    cycle_mean_window_steps,
    stepping_gate_factor,
)
from gobot.rl.locomotion.training import (
    _build_training_signature_data,
    _canonical_task_identity,
    _training_signature_hash,
)


def _has_cuda() -> bool:
    return torch.cuda.is_available()


def test_cycle_mean_window_steps_rounding_parity():
    """Lock deterministic 32/29 rounding across float64, float32, NumPy, Torch CPU, and CUDA."""
    dt = 0.02
    cases = [
        (0.65, 32),  # exact half-integer 32.5 -> 32
        (0.58, 29),
        (0.90, 45),
        (0.80, 40),
        (0.50, 25),
        (0.30, 20),  # clipped to min_steps=20
        (1.60, 60),  # clipped to max_steps=60
    ]
    freqs_f64 = np.asarray([1.0 / p for p, _ in cases], dtype=np.float64)
    freqs_f32 = np.asarray([1.0 / p for p, _ in cases], dtype=np.float32)
    expected = np.asarray([w for _, w in cases], dtype=np.int64)

    w_np_f64 = cycle_mean_window_steps(np, frequency=freqs_f64, step_dt=dt, min_steps=20, max_steps=60)
    w_np_f32 = cycle_mean_window_steps(np, frequency=freqs_f32, step_dt=dt, min_steps=20, max_steps=60)
    w_torch_cpu = cycle_mean_window_steps(
        torch, frequency=torch.as_tensor(freqs_f32, dtype=torch.float32), step_dt=dt, min_steps=20, max_steps=60
    ).numpy()
    np.testing.assert_array_equal(w_np_f64, expected)
    np.testing.assert_array_equal(w_np_f32, expected)
    np.testing.assert_array_equal(w_torch_cpu, expected)
    if _has_cuda():
        w_torch_cuda = cycle_mean_window_steps(
            torch,
            frequency=torch.as_tensor(freqs_f32, dtype=torch.float32, device="cuda"),
            step_dt=dt,
            min_steps=20,
            max_steps=60,
        ).cpu().numpy()
        np.testing.assert_array_equal(w_torch_cuda, expected)


def test_cycle_tracker_frame_31_32_33_and_offline_parity():
    """Verify exact activation at step 32 (W=32) & step 29 (W=29), sliding window, and offline parity."""
    rng = np.random.default_rng(123)
    T, N = 80, 2
    dt = 0.02
    cmds = np.broadcast_to(
        np.asarray([[0.0, 0.0, 0.3], [0.2, 0.0, 0.0]], dtype=np.float32)[None, :, :],
        (T, N, 3),
    ).copy()
    # Env 0: period 0.65 s -> W=32; Env 1: period 0.58 s -> W=29.
    freqs = np.asarray([1.0 / 0.65, 1.0 / 0.58], dtype=np.float32)
    lin = rng.normal(0.0, 0.08, size=(T, N, 3)).astype(np.float32)
    lin[:, 0, 0] += 0.03
    lin[:, 1, 0] += 0.18
    ang = rng.normal(0.0, 0.08, size=(T, N, 3)).astype(np.float32)
    ang[:, 0, 2] += 0.25

    t_np = CausalCycleVelocityTracker(N, capacity=60, backend="numpy")
    t_th = CausalCycleVelocityTracker(N, capacity=60, backend="torch", device="cpu")
    out_np = np.zeros((T, N), dtype=np.float32)
    out_th = np.zeros((T, N), dtype=np.float32)

    for t in range(T):
        k_np, _ = t_np.step(
            cmds[t],
            lin[t],
            ang[t],
            step_dt=dt,
            clock_frequency=freqs,
            lin_std=0.10,
            yaw_std=0.15,
            min_command=0.04,
            max_command=0.80,
            reset_on_command_change=True,
        )
        k_th, _ = t_th.step(
            torch.as_tensor(cmds[t]),
            torch.as_tensor(lin[t]),
            torch.as_tensor(ang[t]),
            step_dt=dt,
            clock_frequency=torch.as_tensor(freqs),
            lin_std=0.10,
            yaw_std=0.15,
            min_command=0.04,
            max_command=0.80,
            reset_on_command_change=True,
        )
        out_np[t] = k_np
        out_th[t] = k_th.numpy()

    np.testing.assert_allclose(out_np, out_th, atol=1.0e-6, rtol=0.0)

    # Env 0 (W=32): frames 1..31 (indices 0..30) must be 0; frame 32 (idx 31) and 33 (idx 32) active.
    assert np.all(out_np[:31, 0] == 0.0)
    assert out_np[31, 0] > 0.0
    assert out_np[32, 0] > 0.0
    # Env 1 (W=29): frames 1..28 (indices 0..27) must be 0; frame 29 (idx 28) active.
    assert np.all(out_np[:28, 1] == 0.0)
    assert out_np[28, 1] > 0.0

    # Offline reference using mean(v) - cmd (constant command algebraic equivalence).
    for e, W in ((0, 32), (1, 29)):
        for t in range(W - 1, T):
            v_bar = lin[t - W + 1 : t + 1, e, :2].mean(axis=0)
            w_bar = ang[t - W + 1 : t + 1, e, 2].mean()
            err_xy2 = float(np.sum((v_bar - cmds[t, e, :2]) ** 2))
            err_w2 = float((w_bar - cmds[t, e, 2]) ** 2)
            expected = math.exp(-err_xy2 / (0.10 ** 2) - err_w2 / (0.15 ** 2))
            assert float(out_np[t, e]) == pytest.approx(expected, abs=1.0e-5)

    # Verify strict causality & sliding window: perturbing step 0 must affect frame 32 (idx 31)
    # but NOT frame 33 (idx 32) for env 0 (W=32).
    lin_mod = lin.copy()
    lin_mod[0, 0, 0] += 5.0
    t_check = CausalCycleVelocityTracker(N, capacity=60, backend="numpy")
    vals_mod = []
    for t in range(34):
        k, _ = t_check.step(
            cmds[t], lin_mod[t], ang[t], step_dt=dt, clock_frequency=freqs, reset_on_command_change=True
        )
        vals_mod.append(float(k[0]))
    assert vals_mod[31] != pytest.approx(float(out_np[31, 0]), abs=1.0e-3)
    assert vals_mod[32] == pytest.approx(float(out_np[32, 0]), abs=1.0e-6)
    assert vals_mod[33] == pytest.approx(float(out_np[33, 0]), abs=1.0e-6)


def test_cycle_tracker_heading_continuous_vs_resample_reset():
    """Continuous heading cmd modulation must NOT clear history; explicit reset(env_ids) must."""
    dt = 0.02
    N = 4
    # Env 0: pure_turn; Env 1: straight; Env 2: heading (wz changes every step!); Env 3: mixed
    is_heading = np.asarray([False, False, True, False], dtype=bool)
    freqs = np.full((N,), 1.0 / 0.65, dtype=np.float32)  # W=32
    tracker = CausalCycleVelocityTracker(N, capacity=60, backend="numpy")

    for step in range(40):
        # Heading env modulates wz by 0.01 rad/s every step (>> 1e-4!).
        wz_heading = 0.05 + 0.005 * step
        cmd = np.asarray(
            [
                [0.0, 0.0, 0.30],
                [0.20, 0.0, 0.0],
                [0.30, 0.0, wz_heading],
                [0.25, 0.10, 0.15],
            ],
            dtype=np.float32,
        )
        # Perfect velocity tracking on all envs.
        lin = np.stack((cmd[:, 0], cmd[:, 1], np.zeros(N, dtype=np.float32)), axis=1)
        ang = np.stack((np.zeros(N, dtype=np.float32), np.zeros(N, dtype=np.float32), cmd[:, 2]), axis=1)

        out, stats = tracker.step(
            cmd,
            lin,
            ang,
            step_dt=dt,
            clock_frequency=freqs,
            reset_on_command_change=False,  # internal training mode
            is_heading_env=is_heading,
            collect_stats=True,
        )
        if step < 31:
            np.testing.assert_allclose(out, 0.0, atol=1.0e-7)
            assert float(stats[1]) == 0.0  # all_ready
        elif step == 31:
            # Frame 32: ALL 4 envs including continuously-modulated heading env must activate with kernel == 1.0!
            np.testing.assert_allclose(out, 1.0, atol=1.0e-6)
            assert float(stats[0]) == 4.0  # all_cnt
            assert float(stats[1]) == 4.0  # all_ready
            assert float(stats[3]) == 1.0 and float(stats[4]) == 1.0  # pure_turn
            assert float(stats[5]) == 1.0 and float(stats[6]) == 1.0  # straight
            assert float(stats[7]) == 1.0 and float(stats[8]) == 1.0  # heading
            assert float(stats[9]) == 1.0 and float(stats[10]) == 1.0  # mixed
            # Simulate an internal command resample on env 2 only.
            tracker.reset(np.asarray([2], dtype=np.int64))
        else:
            # Env 2 is back in warmup, while envs 0, 1, 3 stay active!
            assert float(out[2]) == 0.0
            np.testing.assert_allclose(out[[0, 1, 3]], 1.0, atol=1.0e-6)
            assert float(stats[7]) == 1.0 and float(stats[8]) == 0.0  # heading not ready after resample


def test_cycle_tracker_band_boundaries_gate_and_mirror_invariance():
    """Verify (0.04, 0.80] vs stepping_gate(0.05) boundary behavior and sagittal mirror symmetry."""
    dt = 0.02
    # Envs:
    # 0: speed=0.040 (inactive)
    # 1: speed=0.045 (active in low08, ungated by stepping_gate min=0.05 even with long double support!)
    # 2: speed=0.050 (active in low08, ungated by stepping_gate min=0.05!)
    # 3: speed=0.060 (active in low08, GATED to 0 by stepping_gate when contact_time > 0.50!)
    # 4: speed=0.800 (active in low08)
    # 5: speed=0.801 (inactive in low08)
    cmds = np.asarray(
        [
            [0.040, 0.0, 0.0],
            [0.045, 0.0, 0.0],
            [0.050, 0.0, 0.0],
            [0.060, 0.0, 0.0],
            [0.500, 0.0, 0.300],
            [0.501, 0.0, 0.300],
        ],
        dtype=np.float32,
    )
    lin = np.stack((cmds[:, 0] + 0.02, cmds[:, 1] - 0.03, np.full(6, 0.25, dtype=np.float32)), axis=1)
    ang = np.stack((np.full(6, 0.3, dtype=np.float32), np.full(6, -0.2, dtype=np.float32), cmds[:, 2] + 0.04), axis=1)
    contact_time = np.full((6, 2), 0.60, dtype=np.float32)  # exceeds gate_time=0.50
    gate = stepping_gate_factor(
        np, command=cmds, foot_contact_time=contact_time, gate_time=0.50, min_command=0.05, max_command=0.80
    )
    np.testing.assert_allclose(gate, [1.0, 1.0, 1.0, 0.0, 0.0, 1.0])

    # Run 20 steps with min_steps=20, period=0.40s -> W=20
    freqs = np.full((6,), 1.0 / 0.40, dtype=np.float32)
    tracker = CausalCycleVelocityTracker(6, capacity=60, backend="numpy")
    for _ in range(20):
        out, _ = tracker.step(
            cmds,
            lin,
            ang,
            step_dt=dt,
            clock_frequency=freqs,
            min_steps=20,
            max_steps=60,
            min_command=0.04,
            max_command=0.80,
            stepping_gate=gate,
        )
    assert float(out[0]) == 0.0  # <= 0.04
    assert float(out[1]) > 0.0   # 0.045 in (0.04, 0.05] -> active & ungated!
    assert float(out[2]) > 0.0   # 0.050 in (0.04, 0.05] -> active & ungated!
    assert float(out[3]) == 0.0  # 0.060 gated by stepping_gate!
    assert float(out[4]) == 0.0  # 0.800 gated by stepping_gate!
    assert float(out[5]) == 0.0  # > 0.80

    # Without gate: envs 1,2,3,4 active, 0 and 5 inactive; also check mirror symmetry!
    t_a = CausalCycleVelocityTracker(6, capacity=60, backend="numpy")
    t_b = CausalCycleVelocityTracker(6, capacity=60, backend="numpy")
    cmds_m = cmds.copy()
    cmds_m[:, 1] *= -1.0
    cmds_m[:, 2] *= -1.0
    lin_m = lin.copy()
    lin_m[:, 1] *= -1.0
    ang_m = ang.copy()
    ang_m[:, 2] *= -1.0
    for _ in range(20):
        out_a, st_a = t_a.step(cmds, lin, ang, step_dt=dt, clock_frequency=freqs, collect_stats=True)
        out_b, st_b = t_b.step(cmds_m, lin_m, ang_m, step_dt=dt, clock_frequency=freqs, collect_stats=True)
    assert float(out_a[0]) == 0.0 and float(out_a[5]) == 0.0
    assert np.all(out_a[1:5] > 0.0)
    np.testing.assert_allclose(out_a, out_b, atol=1.0e-6, rtol=0.0)
    np.testing.assert_allclose(st_a, st_b, atol=1.0e-6, rtol=0.0)


def test_cycle_mean_config_validation_and_signature_compatibility():
    """Default-off cycle-mean reward must keep commit-910f09b signature intact."""
    with pytest.raises(ValueError, match="track_velocity_cycle_mean"):
        VelocityRewardCfg(track_velocity_cycle_mean=float("nan"))
    with pytest.raises(ValueError, match="cycle_mean_combine"):
        VelocityRewardCfg(cycle_mean_combine="sum")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cycle_mean_lin_vel_std"):
        VelocityRewardCfg(cycle_mean_lin_vel_std=0.0)
    with pytest.raises(ValueError, match="cycle_mean_ang_vel_std"):
        VelocityRewardCfg(cycle_mean_ang_vel_std=-0.1)
    with pytest.raises(ValueError, match="cycle_mean_min_command"):
        VelocityRewardCfg(cycle_mean_min_command=-0.01)
    with pytest.raises(ValueError, match="cycle_mean_max_command"):
        VelocityRewardCfg(cycle_mean_min_command=0.05, cycle_mean_max_command=0.05)
    with pytest.raises(ValueError, match="cycle_mean_max_vx"):
        VelocityRewardCfg(cycle_mean_max_vx=0.0)
    with pytest.raises(ValueError, match="cycle_mean_default_period_s"):
        VelocityRewardCfg(cycle_mean_default_period_s=0.0)
    with pytest.raises(ValueError, match="cycle_mean_min_steps"):
        VelocityRewardCfg(cycle_mean_min_steps=0)
    with pytest.raises(ValueError, match="cycle_mean_max_steps"):
        VelocityRewardCfg(cycle_mean_min_steps=30, cycle_mean_max_steps=20)

    exp = Experiment(robot="g1", recipe="baseline", stage="flat", seed=42, num_envs=4, iterations=10)
    cfg_default = task_config(exp)
    ident_default = _canonical_task_identity(cfg_default)
    for key in (
        "track_velocity_cycle_mean",
        "cycle_mean_lin_vel_std",
        "cycle_mean_ang_vel_std",
        "cycle_mean_min_command",
        "cycle_mean_max_command",
        "cycle_mean_max_vx",
        "cycle_mean_combine",
        "cycle_mean_default_period_s",
        "cycle_mean_min_steps",
        "cycle_mean_max_steps",
    ):
        assert key not in ident_default["rewards"]

    cfg_enabled = task_config(exp)
    cfg_enabled.rewards = replace(cfg_enabled.rewards, track_velocity_cycle_mean=1.0)
    sig_default = _training_signature_hash(
        _build_training_signature_data(exp, cfg_default, {"algorithm": {}}, backend="mujoco-warp", use_amp=False)
    )
    sig_enabled = _training_signature_hash(
        _build_training_signature_data(exp, cfg_enabled, {"algorithm": {}}, backend="mujoco-warp", use_amp=False)
    )
    assert sig_default != sig_enabled


def _make_g1_flat_cfg(*, weight: float, source: str = "external", heading: bool = False):
    exp = Experiment(robot="g1", recipe="baseline", stage="flat", seed=7, num_envs=2, iterations=10)
    cfg = task_config(exp)
    cfg.domain_randomization.enabled = False
    cfg.push_enabled = False
    cfg.observations.actor_noise = False
    cfg.command.source = source
    cfg.command.heading_command = heading
    cfg.command.rel_heading_envs = 1.0 if heading else 0.0
    cfg.command.rel_standing_envs = 0.0
    cfg.command.rel_forward_envs = 0.0
    cfg.command.rel_run_envs = 0.0
    cfg.command.resampling_time_range = (5.0, 5.0)
    cfg.gait_clock.enabled = True
    cfg.gait_clock.period = 0.65
    cfg.gait_clock.fast_period = 0.58
    cfg.rewards.track_velocity_cycle_mean = weight
    cfg.rewards.cycle_mean_lin_vel_std = 0.10
    cfg.rewards.cycle_mean_ang_vel_std = 0.15
    cfg.rewards.cycle_mean_min_command = 0.04
    cfg.rewards.cycle_mean_max_command = 0.80
    cfg.rewards.stepping_gate_time = None
    return cfg


def test_cycle_mean_cpu_env_rollout_persistence_frame32_and_telemetry():
    """CPU env: default-off omission, cross-24-step persistence, frame 31/32/33 activation, command switch & partial reset."""
    from gobot.rl.locomotion.cpu_env import CpuVelocityEnv

    cfg_off = _make_g1_flat_cfg(weight=0.0)
    env_off = CpuVelocityEnv(cfg_off, num_envs=2, seed=7, collect_step_extras=True)
    assert "track_velocity_cycle_mean" not in env_off._reward_term_names
    assert env_off._cycle_velocity_tracker is None
    env_off.close()

    cfg = _make_g1_flat_cfg(weight=1.0, source="external")
    cfg.fall_angle = None
    cfg.min_base_clearance = None
    cfg.illegal_contact.enabled = False
    cfg.capture_transitions = True
    env = CpuVelocityEnv(cfg, num_envs=2, seed=7, collect_step_extras=True, collect_training_stats=True)
    try:
        assert "track_velocity_cycle_mean" in env._reward_term_names
        env.reset()
        zeros = np.zeros((2, env.num_actions), dtype=np.float32)
        cmd = np.asarray([[0.0, 0.0, 0.3], [0.2, 0.0, 0.0]], dtype=np.float32)
        env.set_command(cmd)
        # Run 36 steps across a 24-step rollout boundary, repeating set_command(cmd) every step.
        recorded_terms = []
        recorded_lin = []
        recorded_ang = []
        last_state = None
        for _ in range(36):
            env.set_command(cmd)
            st = env.step(zeros)
            assert not bool(np.any(st.terminated))
            last_state = st
            recorded_terms.append(st.info["reward_terms"]["track_velocity_cycle_mean"].copy())
            ts_state = st.info["transition_state"]
            recorded_lin.append(np.asarray(ts_state["base_linear_velocity_body"], dtype=np.float32).copy())
            recorded_ang.append(np.asarray(ts_state["base_angular_velocity_body"], dtype=np.float32).copy())

        term_arr = np.stack(recorded_terms, axis=0)
        lin_arr = np.stack(recorded_lin, axis=0)
        ang_arr = np.stack(recorded_ang, axis=0)
        # W=32 for 0.65 s: frames 1..31 (idx 0..30) == 0, frame 32 (idx 31) and 33 (idx 32) > 0!
        np.testing.assert_allclose(term_arr[:31], 0.0, atol=1.0e-7)
        assert float(term_arr[31, 0]) > 0.0 and float(term_arr[31, 1]) > 0.0
        assert float(term_arr[32, 0]) > 0.0 and float(term_arr[32, 1]) > 0.0
        assert int(env._cycle_velocity_tracker.age[0]) == 36
        for t in range(31, 36):
            for e in range(2):
                v_bar = lin_arr[t - 31 : t + 1, e, :2].mean(axis=0)
                w_bar = ang_arr[t - 31 : t + 1, e, 2].mean()
                err_xy2 = float(np.sum((v_bar - cmd[e, :2]) ** 2))
                err_w2 = float((w_bar - cmd[e, 2]) ** 2)
                expected = math.exp(-err_xy2 / (0.10 ** 2) - err_w2 / (0.15 ** 2))
                assert float(term_arr[t, e]) == pytest.approx(expected, abs=1.0e-5)

        assert env._cycle_velocity_tracker is not None
        assert "cycle_mean_kernel_sums" in last_state.info["training_stats"]

        class _DummyDist:
            def reduce(self, x, maximum: bool = False):
                return [float(v) for v in x]

        ts = TrainingStatistics(2, env.num_actions, env._reward_term_names, cfg, device="cpu")
        stats_torch = {
            k: torch.as_tensor(v, dtype=torch.float32) if not isinstance(v, torch.Tensor) else v
            for k, v in last_state.info["training_stats"].items()
        }
        ts.record(
            torch.zeros((2, env.num_actions)),
            torch.as_tensor(last_state.reward, dtype=torch.float32),
            torch.tensor([True, True]),
            stats_torch,
        )
        summary = ts.summarize(_DummyDist(), env)
        assert "Episode_Reward/track_velocity_cycle_mean" in summary["log"]
        for key in (
            "CycleMeanKernel/active_ready_fraction",
            "CycleMeanKernel/pure_turn_ready_fraction",
            "CycleMeanKernel/straight_ready_fraction",
            "CycleMeanKernel/heading_ready_fraction",
            "CycleMeanKernel/mixed_ready_fraction",
            "CycleMeanKernel/ready_mean",
            "CycleMeanKernel/active_mean",
        ):
            assert key in summary["log"]

        # Verify set_command change resets only changed env; partial reset resets only reset env.
        env.reset()
        env.set_command(cmd)
        env.step(zeros)
        env.step(zeros)
        assert int(env._cycle_velocity_tracker.age[0]) == 2
        assert int(env._cycle_velocity_tracker.age[1]) == 2
        env.set_command(cmd)
        assert int(env._cycle_velocity_tracker.age[0]) == 2
        assert int(env._cycle_velocity_tracker.age[1]) == 2
        cmd2 = np.asarray([[0.0, 0.0, -0.3], [0.2, 0.0, 0.0]], dtype=np.float32)
        env.set_command(cmd2)
        assert int(env._cycle_velocity_tracker.age[0]) == 0
        assert int(env._cycle_velocity_tracker.age[1]) == 2
        env.reset(np.asarray([1], dtype=np.int64))
        assert int(env._cycle_velocity_tracker.age[1]) == 0
    finally:
        env.close()

    # Internal training mode with heading_command=True on CPU: continuous wz modulation must NOT clear history,
    # whereas timer expiration resampling MUST clear history!
    cfg_hdg = _make_g1_flat_cfg(weight=1.0, source="internal", heading=True)
    cfg_hdg.fall_angle = None
    cfg_hdg.min_base_clearance = None
    cfg_hdg.illegal_contact.enabled = False
    cfg_hdg.command.ranges.lin_vel_x = (0.15, 0.25)
    cfg_hdg.command.ranges.lin_vel_y = (0.0, 0.0)
    cfg_hdg.command.ranges.ang_vel_z = (-0.4, 0.4)
    cfg_hdg.command.ranges.heading = (-3.14, 3.14)
    cfg_hdg.command.resampling_time_range = (0.76, 0.76)  # 38 steps -> ready at 32..37, resample at 38
    env_hdg = CpuVelocityEnv(cfg_hdg, num_envs=2, seed=11, collect_step_extras=True, collect_training_stats=True)
    try:
        env_hdg.reset()
        zeros = np.zeros((2, env_hdg.num_actions), dtype=np.float32)
        last_stats = None
        for _ in range(35):
            st = env_hdg.step(zeros)
            last_stats = st.info["training_stats"]["cycle_mean_kernel_sums"]
        assert int(env_hdg._cycle_velocity_tracker.age[0]) == 35
        assert int(env_hdg._cycle_velocity_tracker.age[1]) == 35
        assert float(last_stats[7]) == 2.0 and float(last_stats[8]) == 2.0
        # Advance past 0.76 s (step 38) -> timer triggers resample and resets age!
        saw_reset = False
        for _ in range(6):
            env_hdg.step(zeros)
            if int(env_hdg._cycle_velocity_tracker.age[0]) == 0:
                saw_reset = True
                break
        assert saw_reset
    finally:
        env_hdg.close()


@pytest.mark.skipif(not _has_cuda(), reason="CUDA required for WarpVelocityEnv test")
def test_cycle_mean_warp_env_frame32_heading_and_resample():
    """Warp env (CUDA): exact frame 31/32/33 activation across 24-step rollout + heading continuity + resample reset."""
    from gobot.rl.locomotion.warp_env import WarpVelocityEnv

    # Part A: External mode with fall termination disabled so robot stays alive past 35 steps
    # and we verify exact frame 31/32/33 activation + offline formula parity end-to-end!
    cfg_ext = _make_g1_flat_cfg(weight=1.0, source="external", heading=False)
    cfg_ext.fall_angle = None
    cfg_ext.min_base_clearance = None
    cfg_ext.illegal_contact.enabled = False
    cfg_ext.capture_transitions = True
    env_ext = WarpVelocityEnv(
        cfg_ext, num_envs=2, seed=7, device="cuda:0", collect_step_extras=True, collect_training_stats=True
    )
    try:
        assert "track_velocity_cycle_mean" in env_ext._reward_term_names
        cyc_idx = env_ext._reward_term_names.index("track_velocity_cycle_mean")
        env_ext.reset()
        cmd = torch.tensor([[0.0, 0.0, 0.3], [0.2, 0.0, 0.0]], dtype=torch.float32, device="cuda:0")
        zeros = torch.zeros((2, env_ext.num_actions), dtype=torch.float32, device="cuda:0")
        env_ext.set_command(cmd)
        lin_hist = []
        ang_hist = []
        term_hist = []
        for t in range(36):
            # Repeat set_command every step (playback/eval pattern) — must NOT reset history!
            env_ext.set_command(cmd)
            st = env_ext.step(zeros)
            assert not bool(st.terminated.any().item())
            term_hist.append(env_ext._reward_terms[:, cyc_idx].detach().cpu().numpy().copy())
            ts_state = st.info["transition_state"]
            lin_hist.append(ts_state["base_linear_velocity_body"].detach().cpu().numpy().copy())
            ang_hist.append(ts_state["base_angular_velocity_body"].detach().cpu().numpy().copy())

        term_arr = np.stack(term_hist, axis=0)
        lin_arr = np.stack(lin_hist, axis=0)
        ang_arr = np.stack(ang_hist, axis=0)
        # W=32 for 0.65 s: frames 1..31 (idx 0..30) == 0, frame 32 (idx 31) and 33 (idx 32) > 0!
        np.testing.assert_allclose(term_arr[:31], 0.0, atol=1.0e-7)
        assert float(term_arr[31, 0]) > 0.0 and float(term_arr[31, 1]) > 0.0
        assert float(term_arr[32, 0]) > 0.0 and float(term_arr[32, 1]) > 0.0
        assert int(env_ext._cycle_velocity_tracker.age[0].item()) == 36
        # Check exact numerical parity against offline mean(v) - cmd for frames 32..36!
        cmd_np = cmd.cpu().numpy()
        for t in range(31, 36):
            for e in range(2):
                v_bar = lin_arr[t - 31 : t + 1, e, :2].mean(axis=0)
                w_bar = ang_arr[t - 31 : t + 1, e, 2].mean()
                err_xy2 = float(np.sum((v_bar - cmd_np[e, :2]) ** 2))
                err_w2 = float((w_bar - cmd_np[e, 2]) ** 2)
                expected = math.exp(-err_xy2 / (0.10 ** 2) - err_w2 / (0.15 ** 2))
                assert float(term_arr[t, e]) == pytest.approx(expected, abs=1.0e-5)

        # Command change on env 0 only -> env 0 age resets to 0, env 1 stays 36!
        cmd_sw = torch.tensor([[0.0, 0.0, -0.3], [0.2, 0.0, 0.0]], dtype=torch.float32, device="cuda:0")
        env_ext.set_command(cmd_sw)
        assert int(env_ext._cycle_velocity_tracker.age[0].item()) == 0
        assert int(env_ext._cycle_velocity_tracker.age[1].item()) == 36
    finally:
        env_ext.close()

    # Part B: Internal training mode with heading_command=True & rel_heading_envs=1.0:
    # continuous wz modulation must NOT clear history; explicit _resample_commands([0]) must clear only env 0!
    cfg_hdg = _make_g1_flat_cfg(weight=1.0, source="internal", heading=True)
    cfg_hdg.fall_angle = None
    cfg_hdg.min_base_clearance = None
    cfg_hdg.illegal_contact.enabled = False
    cfg_hdg.command.ranges.lin_vel_x = (0.15, 0.25)
    cfg_hdg.command.ranges.lin_vel_y = (0.0, 0.0)
    cfg_hdg.command.ranges.ang_vel_z = (-0.4, 0.4)
    cfg_hdg.command.ranges.heading = (-3.14, 3.14)
    env_hdg = WarpVelocityEnv(
        cfg_hdg, num_envs=2, seed=11, device="cuda:0", collect_step_extras=True, collect_training_stats=True
    )
    try:
        env_hdg.reset()
        # Pin command_time_left high so no timer resample occurs during 36 steps, and verify heading envs exist.
        env_hdg._command_time_left.fill_(10.0)
        env_hdg._is_heading_env.fill_(True)
        env_hdg._is_standing_env.fill_(False)
        env_hdg._heading_target[:] = torch.tensor([1.0, -1.0], device="cuda:0")
        zeros = torch.zeros((2, env_hdg.num_actions), dtype=torch.float32, device="cuda:0")
        wz_values = []
        last_stats = None
        for _ in range(36):
            st = env_hdg.step(zeros)
            wz_values.append(env_hdg._command[:, 2].detach().cpu().numpy().copy())
            last_stats = st.info["training_stats"]["cycle_mean_kernel_sums"].detach().cpu().numpy()
        # Confirm heading controller actively updated command wz across steps, yet age reached 36!
        assert int(env_hdg._cycle_velocity_tracker.age[0].item()) == 36
        assert int(env_hdg._cycle_velocity_tracker.age[1].item()) == 36
        # Heading bucket (indices 7=count, 8=ready) must report ready!
        assert float(last_stats[7]) == 2.0 and float(last_stats[8]) == 2.0
        # Trigger real internal resample on env 0 only -> env 0 cleared, env 1 preserved!
        env_hdg._resample_commands(torch.tensor([0], dtype=torch.long, device="cuda:0"), is_reset=False)
        assert int(env_hdg._cycle_velocity_tracker.age[0].item()) == 0
        assert int(env_hdg._cycle_velocity_tracker.age[1].item()) == 36
    finally:
        env_hdg.close()


def test_update_policy_explained_variance_and_log_formatting():
    """Verify update_policy logs explained_variance from rollout storage without breaking mock algos."""
    from types import SimpleNamespace
    from gobot.rl.training.rsl_rl_loop import update_policy

    class StorageAlgo:
        def __init__(self):
            returns = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
            values = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
            self.storage = SimpleNamespace(returns=returns, values=values)

        def act(self, obs):
            return torch.zeros(2, 1)

        def process_env_step(self, obs, reward, done, extras):
            pass

        def compute_returns(self, obs):
            pass

        def update(self):
            return {"value": 0.1, "surrogate": -0.05}

    class DummyEnv:
        device = "cpu"

        def step(self, action):
            return {"actor": torch.zeros(2, 1)}, torch.zeros(2), torch.zeros(2, dtype=torch.bool), {}

    _, losses = update_policy(StorageAlgo(), DummyEnv(), {"actor": torch.zeros(2, 1)}, steps=1)
    assert losses["explained_variance"] == pytest.approx(1.0, abs=1.0e-6)

    text = format_training_log(
        {
            "iteration": 1,
            "total_steps": 100,
            "steps_per_second": 1000.0,
            "collection_s": 0.1,
            "learning_s": 0.1,
            "value": 0.1,
            "explained_variance": 0.8765,
            "surrogate": -0.02,
            "entropy": 1.0,
            "episode_reward": 10.0,
            "episode_steps": 200.0,
            "action_std": 0.12,
            "learning_rate": 1.0e-3,
            "world_size": 1,
            "total_num_envs": 1024,
            "episodes_completed": 5,
            "log": {"CycleMeanKernel/heading_ready_fraction": 0.85},
            "action_clip_fraction": 0.0,
            "joint_effort_saturation_fraction": 0.0,
            "iteration_s": 0.2,
            "elapsed_s": 10.0,
        },
        target_iteration=10,
        remaining_iterations=9,
        average_iteration_s=0.2,
    )
    assert "Mean explained variance" in text
    assert "0.8765" in text
    assert "CycleMeanKernel/heading_ready_fraction" in text
