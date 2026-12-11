from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from gobot.rl.locomotion.config import VelocityRewardCfg
from gobot.rl.locomotion.ops.training_log import (
    TrainingStatistics,
    turn_in_place_kernel_statistics,
)
from gobot.rl.locomotion.presets import Experiment, task_config
from gobot.rl.locomotion.terms import turn_in_place_velocity_tracking_kernel
from gobot.rl.locomotion.training import (
    _build_training_signature_data,
    _canonical_task_identity,
    _training_signature_hash,
)


def test_turn_in_place_kernel_numpy_torch_parity_and_masking():
    cmds_np = np.array(
        [
            [0.0, 0.0, 0.0],       # stand -> 0
            [0.0, 0.0, 0.03],      # below min_command=0.04 -> 0
            [0.0, 0.0, 0.30],      # pure +0.3 -> active
            [0.0, 0.0, -0.60],     # pure -0.6 -> active
            [0.0, 0.0, 0.90],      # pure +0.9 -> active when max_command=None, 0 when max_command=0.8
            [0.3, 0.0, 0.0],       # straight -> 0
            [0.6, 0.0, 0.4],       # curve turn -> 0
            [0.0, 0.1, 0.3],       # strafe+turn -> 0
        ],
        dtype=np.float32,
    )
    lin_np = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.05, -0.04, 0.99],   # large vz must be ignored
            [-0.08, 0.02, -0.77],
            [0.0, 0.0, 0.0],
            [0.3, 0.0, 0.0],
            [0.6, 0.0, 0.0],
            [0.0, 0.1, 0.0],
        ],
        dtype=np.float32,
    )
    ang_np = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.03],
            [1.5, -1.2, 0.20],     # large wx/wy must be ignored
            [-0.8, 0.9, -0.45],
            [0.0, 0.0, 0.90],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.4],
            [0.0, 0.0, 0.3],
        ],
        dtype=np.float32,
    )

    for combine in ("product", "mean"):
        for max_cmd in (None, 0.8):
            k_np = turn_in_place_velocity_tracking_kernel(
                np,
                command=cmds_np,
                linear_velocity_body=lin_np,
                angular_velocity_body=ang_np,
                lin_std=0.10,
                yaw_std=0.25,
                min_command=0.04,
                max_command=max_cmd,
                combine=combine,
            )
            k_th = turn_in_place_velocity_tracking_kernel(
                torch,
                command=torch.from_numpy(cmds_np),
                linear_velocity_body=torch.from_numpy(lin_np),
                angular_velocity_body=torch.from_numpy(ang_np),
                lin_std=0.10,
                yaw_std=0.25,
                min_command=0.04,
                max_command=max_cmd,
                combine=combine,
            )
            np.testing.assert_allclose(k_np, k_th.numpy(), atol=1.0e-6, rtol=0.0)
            # Non-pure-turn indices must be strictly zero
            for idx in (0, 1, 5, 6, 7):
                assert float(k_np[idx]) == 0.0
            if max_cmd is None:
                assert float(k_np[4]) == pytest.approx(1.0, abs=1.0e-6)
            else:
                assert float(k_np[4]) == 0.0

    # Check exact analytical value for index 2 (product, lin_std=0.10, yaw_std=0.25)
    k_prod = turn_in_place_velocity_tracking_kernel(
        np,
        command=cmds_np,
        linear_velocity_body=lin_np,
        angular_velocity_body=ang_np,
        lin_std=0.10,
        yaw_std=0.25,
        min_command=0.04,
        max_command=None,
        combine="product",
    )
    expected_2 = float(np.exp(-(0.05**2 + 0.04**2) / (0.10**2) - (0.30 - 0.20) ** 2 / (0.25**2)))
    assert float(k_prod[2]) == pytest.approx(expected_2, abs=1.0e-6)

    # Mirror invariance: (vy, wz) -> (-vy, -wz)
    cmds_m = cmds_np.copy()
    cmds_m[:, 1] *= -1.0
    cmds_m[:, 2] *= -1.0
    lin_m = lin_np.copy()
    lin_m[:, 1] *= -1.0
    ang_m = ang_np.copy()
    ang_m[:, 0] *= -1.0
    ang_m[:, 2] *= -1.0
    k_mir = turn_in_place_velocity_tracking_kernel(
        np,
        command=cmds_m,
        linear_velocity_body=lin_m,
        angular_velocity_body=ang_m,
        lin_std=0.10,
        yaw_std=0.25,
        min_command=0.04,
        max_command=None,
        combine="product",
    )
    np.testing.assert_allclose(k_prod, k_mir, atol=1.0e-6, rtol=0.0)

    # Telemetry parity (NumPy vs Torch) and direction swap under mirror
    s_np = turn_in_place_kernel_statistics(
        np, command=cmds_np, linear_velocity_body=lin_np, kernel=k_prod, min_command=0.04, max_command=None
    )
    s_th = turn_in_place_kernel_statistics(
        torch,
        command=torch.from_numpy(cmds_np),
        linear_velocity_body=torch.from_numpy(lin_np),
        kernel=torch.from_numpy(k_prod),
        min_command=0.04,
        max_command=None,
    )
    np.testing.assert_allclose(s_np, s_th.numpy(), atol=1.0e-6, rtol=0.0)
    assert float(s_np[0]) == pytest.approx(2.0)  # idx 2 and idx 4 are positive pure turns
    assert float(s_np[3]) == pytest.approx(1.0)  # idx 3 is negative pure turn
    s_mir = turn_in_place_kernel_statistics(
        np, command=cmds_m, linear_velocity_body=lin_m, kernel=k_mir, min_command=0.04, max_command=None
    )
    np.testing.assert_allclose(s_np[:3], s_mir[3:], atol=1.0e-6, rtol=0.0)
    np.testing.assert_allclose(s_np[3:], s_mir[:3], atol=1.0e-6, rtol=0.0)


def test_turn_in_place_kernel_config_validation_and_signature_compatibility():
    with pytest.raises(ValueError, match="track_turn_in_place"):
        VelocityRewardCfg(track_turn_in_place=float("nan"))
    with pytest.raises(ValueError, match="turn_in_place_combine"):
        VelocityRewardCfg(turn_in_place_combine="sum")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="turn_in_place_lin_vel_std"):
        VelocityRewardCfg(turn_in_place_lin_vel_std=0.0)
    with pytest.raises(ValueError, match="turn_in_place_ang_vel_std"):
        VelocityRewardCfg(turn_in_place_ang_vel_std=-0.1)
    with pytest.raises(ValueError, match="turn_in_place_min_command"):
        VelocityRewardCfg(turn_in_place_min_command=-0.01)
    with pytest.raises(ValueError, match="turn_in_place_max_command"):
        VelocityRewardCfg(turn_in_place_min_command=0.05, turn_in_place_max_command=0.05)

    exp = Experiment(robot="g1", recipe="baseline", stage="flat", seed=42, num_envs=4, iterations=10)
    cfg_default = task_config(exp)
    ident_default = _canonical_task_identity(cfg_default)
    for key in (
        "track_turn_in_place",
        "turn_in_place_lin_vel_std",
        "turn_in_place_ang_vel_std",
        "turn_in_place_min_command",
        "turn_in_place_max_command",
        "turn_in_place_combine",
    ):
        assert key not in ident_default["rewards"]

    cfg_enabled = task_config(exp)
    cfg_enabled.rewards = replace(cfg_enabled.rewards, track_turn_in_place=1.5)
    sig_default = _training_signature_hash(
        _build_training_signature_data(exp, cfg_default, {"algorithm": {}}, backend="warp", use_amp=False)
    )
    sig_enabled = _training_signature_hash(
        _build_training_signature_data(exp, cfg_enabled, {"algorithm": {}}, backend="warp", use_amp=False)
    )
    assert sig_default != sig_enabled


def _make_g1_flat_cfg(*, weight: float, stepping_gate_time: float | None = None):
    exp = Experiment(robot="g1", recipe="baseline", stage="flat", seed=7, num_envs=2, iterations=10)
    cfg = task_config(exp)
    cfg.domain_randomization.enabled = False
    cfg.push_enabled = False
    cfg.observations.actor_noise = False
    cfg.command.source = "external"
    cfg.command.heading_command = False
    cfg.rewards.track_turn_in_place = weight
    cfg.rewards.turn_in_place_lin_vel_std = 0.10
    cfg.rewards.turn_in_place_ang_vel_std = 0.25
    cfg.rewards.turn_in_place_min_command = 0.04
    cfg.rewards.turn_in_place_max_command = None
    cfg.rewards.turn_in_place_combine = "product"
    cfg.rewards.stepping_gate_time = stepping_gate_time
    return cfg


def test_turn_in_place_kernel_cpu_env_masking_and_stats():
    from gobot.rl.locomotion.cpu_env import CpuVelocityEnv

    cfg_off = _make_g1_flat_cfg(weight=0.0)
    env_off = CpuVelocityEnv(cfg_off, num_envs=2, seed=7, collect_step_extras=True)
    assert "track_turn_in_place" not in env_off._reward_term_names
    env_off.close()

    cfg = _make_g1_flat_cfg(weight=1.5)
    env = CpuVelocityEnv(
        cfg,
        num_envs=2,
        seed=7,
        collect_step_extras=True,
        collect_training_stats=True,
    )
    try:
        assert "track_turn_in_place" in env._reward_term_names
        env.reset()
        zeros = np.zeros((2, env.num_actions), dtype=np.float32)
        # Env 0: pure turn +0.3, Env 1: curve turn (0.6, 0.0, 0.4) -> must be 0
        env.set_command(np.array([[0.0, 0.0, 0.3], [0.6, 0.0, 0.4]], dtype=np.float32))
        state = env.step(zeros)
        term_vals = state.info["reward_terms"]["track_turn_in_place"]
        assert float(term_vals[0]) > 0.0
        assert float(term_vals[1]) == 0.0
        assert "turn_in_place_kernel_sums" in state.info["training_stats"]
        tp = state.info["training_stats"]["turn_in_place_kernel_sums"]
        assert float(tp[0]) == pytest.approx(1.0)
        assert float(tp[3]) == pytest.approx(0.0)

        # Verify TrainingStatistics summarization
        class _DummyDist:
            def reduce(self, x, maximum: bool = False):
                return [float(v) for v in x]

        ts = TrainingStatistics(2, env.num_actions, env._reward_term_names, cfg, device="cpu")
        stats_torch = {
            k: torch.as_tensor(v, dtype=torch.float32) if not isinstance(v, torch.Tensor) else v
            for k, v in state.info["training_stats"].items()
        }
        ts.record(
            torch.zeros((2, env.num_actions)),
            torch.as_tensor(state.reward, dtype=torch.float32),
            torch.tensor([True, True]),
            stats_torch,
        )
        summary = ts.summarize(_DummyDist(), env)
        assert "Episode_Reward/track_turn_in_place" in summary["log"]
        assert summary["log"]["TurnInPlaceKernel/pos_mean"] is not None
        assert summary["log"]["TurnInPlaceKernel/pos_rms_lin_m_s"] is not None
        assert summary["log"]["TurnInPlaceKernel/neg_mean"] is None
    finally:
        env.close()


def test_turn_in_place_kernel_warp_env_parity_and_stepping_gate():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for Warp env test")
    from gobot.rl.locomotion.warp_env import WarpVelocityEnv

    cfg_off = _make_g1_flat_cfg(weight=0.0)
    env_off = WarpVelocityEnv(cfg_off, num_envs=2, seed=7, device="cuda:0")
    assert "track_turn_in_place" not in env_off._reward_term_names
    env_off.close()

    # Stepping gate set to 0.10 s: first few steps ungated (>0), after >0.10 s planted gated to 0
    cfg = _make_g1_flat_cfg(weight=1.5, stepping_gate_time=0.10)
    cfg.capture_transitions = True
    env = WarpVelocityEnv(
        cfg,
        num_envs=2,
        seed=7,
        device="cuda:0",
        collect_training_stats=True,
    )
    try:
        assert "track_turn_in_place" in env._reward_term_names
        idx = env._reward_term_names.index("track_turn_in_place")
        env.reset()
        zeros = torch.zeros((2, env.num_actions), device="cuda:0", dtype=torch.float32)
        env.set_command(torch.tensor([[0.0, 0.0, 0.3], [0.6, 0.0, 0.4]], device="cuda:0"))

        # Step 1: ungated -> env 0 matches exact kernel * weight, env 1 is 0
        st1 = env.step(zeros)
        rt1 = st1.info["training_stats"]["reward_terms"][:, idx].detach().cpu().numpy()
        trans1 = st1.info["transition_state"]
        expected_k = turn_in_place_velocity_tracking_kernel(
            np,
            command=trans1["command"].detach().cpu().numpy(),
            linear_velocity_body=trans1["base_linear_velocity_body"].detach().cpu().numpy(),
            angular_velocity_body=trans1["base_angular_velocity_body"].detach().cpu().numpy(),
            lin_std=0.10,
            yaw_std=0.25,
            min_command=0.04,
            max_command=None,
            combine="product",
        )
        np.testing.assert_allclose(rt1, 1.5 * expected_k, atol=1.0e-5, rtol=0.0)
        assert float(rt1[0]) > 0.0
        assert float(rt1[1]) == 0.0
        assert "turn_in_place_kernel_sums" in st1.info["training_stats"]

        # Step until double-support exceeds 0.10 s -> stepping gate zeroes track_turn_in_place
        gated_seen = False
        for _ in range(15):
            st = env.step(zeros)
            ct = env._current_contact_time[0].amin().item()
            rt = float(st.info["training_stats"]["reward_terms"][0, idx].item())
            if ct > 0.10:
                assert rt == 0.0
                gated_seen = True
                break
        assert gated_seen, "Expected env 0 standing still under +0.3 turn to trigger stepping gate"
    finally:
        env.close()
