"""Unit, physics-invariance, and PPO integration tests for locomotion left-right symmetry."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from tensordict import TensorDict

from gobot.rl.locomotion.eval.diagnostics import _ActiveLandingCounter
from gobot.rl.locomotion.experiment import RunConfig
from gobot.rl.locomotion.gait_clock import BipedalGaitClockCfg
from gobot.rl.locomotion.observation import (
    velocity_actor_observation_schema,
    velocity_critic_observation_schema,
)
from gobot.rl.locomotion.presets import Experiment, task_config
from gobot.rl.locomotion.symmetry import (
    LocomotionSymmetrySpec,
    derive_foot_mirror_map,
    derive_height_scan_mirror_map,
    derive_joint_mirror_map,
    locomotion_symmetry_augmentation,
    symmetry_spec_from_env,
)
from gobot.rl.locomotion.training import agent_config, run
from gobot.rl.spec import ObservationSpec, SpecField


def _g1_joint_names() -> tuple[str, ...]:
    return tuple(task_config(Experiment(robot="g1", stage="flat"), play=True).robot.joint_names)


def test_double_mirror_identity_and_field_signs_all_schemas():
    """Double sagittal mirroring is the exact identity across v1/v2/v3, history_v3, critic, and actions."""
    joint_names = _g1_joint_names()
    j_idx, j_sign = derive_joint_mirror_map(joint_names)
    f_idx = derive_foot_mirror_map(("left", "right"))
    assert f_idx == (1, 0)

    # 3x5 yaw-aligned height-scan grid (nx=5, ny=3, x changes fastest)
    offsets = [
        (x, y, 0.0)
        for y in (-0.2, 0.0, 0.2)
        for x in (-0.4, -0.2, 0.0, 0.2, 0.4)
    ]
    h_idx = derive_height_scan_mirror_map(offsets)
    assert len(h_idx) == 15
    assert h_idx[0] == 10 and h_idx[10] == 0 and h_idx[5] == 5

    rng = torch.Generator().manual_seed(1234)
    for include_lin, include_clock, h_dim, hist_len in (
        (True, False, 0, 1),
        (False, False, 15, 1),
        (True, True, 0, 1),
        (False, True, 15, 4),
    ):
        frame_spec = velocity_actor_observation_schema(
            len(joint_names),
            h_dim,
            include_base_lin_vel=include_lin,
            include_gait_clock=include_clock,
        )
        critic_spec = velocity_critic_observation_schema(
            len(joint_names),
            h_dim,
            2,
            include_gait_clock=include_clock,
        )
        if hist_len > 1:
            from gobot.rl.locomotion.observation import proprioception_dim, tail_observation_fields

            actor_spec = ObservationSpec(
                "gobot_velocity_history_v3",
                (
                    SpecField("proprio_history", hist_len * proprioception_dim(frame_spec)),
                    *tail_observation_fields(frame_spec),
                ),
            )
        else:
            actor_spec = frame_spec

        spec = LocomotionSymmetrySpec(
            actor_spec=actor_spec,
            critic_spec=critic_spec,
            actor_frame_spec=frame_spec,
            history_length=hist_len,
            joint_mirror_index=j_idx,
            joint_mirror_sign=j_sign,
            foot_mirror_index=f_idx,
            height_scan_mirror_index=h_idx if h_dim else None,
        )
        actor = torch.randn(7, actor_spec.dim, generator=rng)
        critic = torch.randn(7, critic_spec.dim, generator=rng)
        actions = torch.randn(7, len(joint_names), generator=rng)

        # Involution: mirror(mirror(x)) == x
        assert torch.allclose(spec.mirror_actor_obs(spec.mirror_actor_obs(actor)), actor, atol=1e-6)
        assert torch.allclose(spec.mirror_critic_obs(spec.mirror_critic_obs(critic)), critic, atol=1e-6)
        assert torch.allclose(spec.mirror_actions(spec.mirror_actions(actions)), actions, atol=1e-6)

        # Verify key field sign rules explicitly on single-frame v3
        if include_clock and hist_len == 1:
            from gobot.rl.locomotion.observation import observation_field_slices

            a_mir = spec.mirror_actor_obs(actor)
            a_sl = observation_field_slices(actor_spec)
            assert torch.allclose(a_mir[:, a_sl["command"]], actor[:, a_sl["command"]] * torch.tensor([1.0, -1.0, -1.0]))
            assert torch.allclose(
                a_mir[:, a_sl["gait_clock"]],
                actor[:, a_sl["gait_clock"]] * torch.tensor([-1.0, -1.0, 1.0]),
            )
            assert torch.allclose(
                a_mir[:, a_sl["base_ang_vel_b"]],
                actor[:, a_sl["base_ang_vel_b"]] * torch.tensor([-1.0, 1.0, -1.0]),
            )

            c_mir = spec.mirror_critic_obs(critic)
            c_sl = observation_field_slices(critic_spec)
            f_orig = critic[:, c_sl["foot_contact_forces_log"]].reshape(7, 2, 3)
            f_mir = c_mir[:, c_sl["foot_contact_forces_log"]].reshape(7, 2, 3)
            expected_f = f_orig[:, [1, 0], :] * torch.tensor([1.0, -1.0, 1.0])
            assert torch.allclose(f_mir, expected_f)


def test_g1_physical_sagittal_mirror_invariance_warp_cuda():
    """Mirrored states + actions + commands + gait clock at yaw=+-pi/3 stay mirrored through physics."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for Warp sagittal mirror physics test")

    from gobot.rl.locomotion import make_velocity_env
    from gobot.rl.locomotion.eval.assessment import fixed_commands

    exp = Experiment(robot="g1", recipe="baseline", stage="flat", seed=42, num_envs=2)
    cfg = task_config(exp, play=True)
    fixed_commands(cfg)
    cfg.gait_clock = BipedalGaitClockCfg(enabled=True, randomize_start_foot=False)
    cfg.rewards.gait_contact_match = 1.5

    env = make_velocity_env(cfg, backend="mujoco-warp", num_envs=2, device="cuda:0", seed=42)
    try:
        spec = symmetry_spec_from_env(env)
        env.reset()

        # Place env 0 at yaw = +pi/3 and env 1 at yaw = -pi/3 with mirrored joints & actions.
        qpos = env._arrays["qpos"].clone()
        qpos[1, 0:3] = qpos[0, 0:3]
        yaw = math.pi / 3.0
        qpos[0, 3:7] = torch.tensor([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)], device="cuda:0")
        qpos[1, 3:7] = torch.tensor([math.cos(yaw / 2), 0.0, 0.0, -math.sin(yaw / 2)], device="cuda:0")

        rng = np.random.default_rng(99)
        dpos = torch.tensor(cfg.robot.default_joint_pos, dtype=torch.float32, device="cuda:0")
        dq0 = torch.tensor(rng.uniform(-0.10, 0.10, size=29), dtype=torch.float32, device="cuda:0")
        dq1 = spec.mirror_actions(dq0)
        qpos[0, 7:] = dpos + dq0
        qpos[1, 7:] = dpos + dq1
        env._arrays["qpos"].copy_(qpos)
        env._arrays["qvel"].zero_()
        env.provider.forward()

        act0 = torch.tensor(rng.uniform(-0.35, 0.35, size=29), dtype=torch.float32, device="cuda:0")
        act1 = spec.mirror_actions(act0)
        acts = torch.stack((act0, act1), dim=0)

        cmds = np.array([[0.35, 0.12, 0.40], [0.35, -0.12, -0.40]], dtype=np.float32)
        env.set_command(cmds)
        env._gait_clock.phase[1] = (env._gait_clock.phase[0] + 0.5) % 1.0
        if getattr(env, "_gait_clock_snapshot", None) is not None:
            env._gait_clock_snapshot["phase"][1] = (env._gait_clock_snapshot["phase"][0] + 0.5) % 1.0

        for _ in range(10):
            state = env.step(acts)

        # G1 URDF torso_link has a 0.34 mm lateral COM offset, so tolerances reflect physical ~1e-2.
        assert abs(float(state.reward[0] - state.reward[1])) < 5e-3
        actor_mir = spec.mirror_actor_obs(state.obs["actor"][0:1])[0]
        critic_mir = spec.mirror_critic_obs(state.obs["critic"][0:1])[0]
        assert torch.max(torch.abs(actor_mir - state.obs["actor"][1])).item() < 2e-2
        assert torch.max(torch.abs(critic_mir - state.obs["critic"][1])).item() < 0.15

        # Also verify locomotion_symmetry_augmentation TensorDict contract.
        td = TensorDict(
            {"actor": state.obs["actor"], "critic": state.obs["critic"]},
            batch_size=[2],
            device="cuda:0",
        )
        td_aug, act_aug = locomotion_symmetry_augmentation(env, td, acts)
        assert td_aug is not None and act_aug is not None
        assert td_aug.batch_size[0] == 4 and act_aug.shape == (4, 29)
        assert torch.allclose(td_aug["actor"][:2], td["actor"])
        assert torch.allclose(td_aug["actor"][2:], spec.mirror_actor_obs(td["actor"]))
        assert torch.allclose(act_aug[2:], spec.mirror_actions(acts))
    finally:
        env.close()


def test_ppo_symmetry_augmentation_training_and_signature_contract(tmp_path: Path):
    """Data-augmentation-only symmetry integrates with RSL-RL PPO and preserves legacy signatures when off."""
    base_exp = Experiment(
        robot="g1",
        recipe="baseline",
        stage="flat",
        seed=17,
        num_envs=4,
        iterations=2,
        save_interval=2,
        eval_interval=10,
        hours=0.25,
    )
    assert agent_config(base_exp)["algorithm"]["symmetry_cfg"] is None

    sym_exp = Experiment(
        robot="g1",
        recipe="baseline",
        stage="flat",
        seed=17,
        num_envs=4,
        iterations=2,
        save_interval=2,
        eval_interval=10,
        hours=0.25,
        use_symmetry_augmentation=True,
        symmetry_mirror_loss_coeff=0.0,
    )
    sym_agent = agent_config(sym_exp)
    assert sym_agent["algorithm"]["symmetry_cfg"] == {
        "data_augmentation_func": "gobot.rl.locomotion.symmetry:locomotion_symmetry_augmentation",
        "use_data_augmentation": True,
        "use_mirror_loss": False,
        "mirror_loss_coeff": 0.0,
    }
    sym_agent["num_steps_per_env"] = 4
    sym_agent["algorithm"]["num_learning_epochs"] = 1
    sym_agent["algorithm"]["num_mini_batches"] = 2

    cfg = task_config(sym_exp, play=False)
    cfg.gait_clock = BipedalGaitClockCfg(enabled=True)
    cfg.rewards.gait_contact_match = 1.5

    run_dir = tmp_path / "sym_run"
    summary = run(
        sym_exp,
        run_dir,
        task_cfg=cfg,
        agent_cfg=sym_agent,
        backend="mujoco-cpu",
        device="cpu",
        no_eval=True,
    )
    assert summary["completed_updates"] == 2
    lines = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines() if line.strip()]
    assert len(lines) == 2
    assert "symmetry" in lines[-1] and math.isfinite(float(lines[-1]["symmetry"]))

    # Resume with identical symmetry config succeeds; toggling symmetry off must fail signature check.
    ckpt = run_dir / "model_final.pt"
    resume_ok = tmp_path / "sym_resume_ok"
    res = run(
        sym_exp,
        resume_ok,
        task_cfg=cfg,
        agent_cfg=sym_agent,
        backend="mujoco-cpu",
        device="cpu",
        resume=ckpt,
        no_eval=True,
    )
    assert res["last_iteration"] == 3

    base_agent = agent_config(base_exp)
    base_agent["num_steps_per_env"] = 4
    base_agent["algorithm"]["num_learning_epochs"] = 1
    base_agent["algorithm"]["num_mini_batches"] = 2
    with pytest.raises(ValueError, match="resume configuration signature changed"):
        run(
            base_exp,
            tmp_path / "sym_resume_reject",
            task_cfg=cfg,
            agent_cfg=base_agent,
            backend="mujoco-cpu",
            device="cpu",
            resume=ckpt,
            no_eval=True,
        )


def test_landing_counter_sustained_swing_and_alternation_rate():
    """_ActiveLandingCounter separates 1-frame unloads from >=60ms swings and tracks L/R alternation."""
    counter = _ActiveLandingCounter(num_envs=1, force_threshold=10.0, step_dt=0.02, min_effective_swing_s=0.06)
    active = np.array([True])

    def step(left_on: bool, right_on: bool) -> None:
        force = np.array(
            [[[0.0, 0.0, 100.0 if left_on else 0.0], [0.0, 0.0, 100.0 if right_on else 0.0]]],
            dtype=np.float64,
        )
        counter.update({"foot_force": force}, active, count_now=True)

    # t=0.00: planted
    step(True, True)
    # t=0.02: 1-frame micro-unload on RIGHT (20 ms < 60 ms -> NOT sustained swing)
    step(True, False)
    step(True, True)
    # t=0.06..0.10: sustained 60ms (3 frames) swing on LEFT, land at t=0.12
    step(False, True)
    step(False, True)
    step(False, True)
    step(True, True)
    # t=0.14..0.18: sustained 60ms swing on RIGHT, land at t=0.20
    step(True, False)
    step(True, False)
    step(True, False)
    step(True, True)
    # t=0.22..0.26: sustained 60ms swing on LEFT, land at t=0.28
    step(False, True)
    step(False, True)
    step(False, True)
    step(True, True)

    ep = counter.episode_metrics(0)
    assert ep["first_lift_time_s"] == pytest.approx(0.02)
    assert ep["first_sustained_swing_time_s"] == pytest.approx(0.06)
    assert ep["first_sustained_swing_foot"] == "left"
    assert ep["effective_landing_sequence_head"] == ["L", "R", "L"]
    assert ep["landing_alternation_rate"] == pytest.approx(1.0)
    summary = counter.summary_metrics()
    assert summary["first_sustained_swing_left_count"] == 1
    assert summary["first_sustained_swing_right_count"] == 0
    assert summary["landing_alternation_rate"]["mean"] == pytest.approx(1.0)
