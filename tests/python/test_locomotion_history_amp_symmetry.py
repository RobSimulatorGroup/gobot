"""Integration tests for history_length=4 with gait clock, symmetry, conditional AMP, eval, ONNX, and command-band telemetry."""
from __future__ import annotations

from dataclasses import asdict
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from examples.g1_velocity.prepare_conditional_motion import DEFAULT_STATE_LINK_NAMES
from gobot.rl import RslRlVecEnvWrapper
from gobot.rl.checkpoint_policy import CheckpointPolicy
from gobot.rl.export import export_actor
from gobot.rl.locomotion import make_velocity_env
from gobot.rl.locomotion.eval.diagnostics import DiagnosticScenarioSpec, evaluate_diagnostics
from gobot.rl.locomotion.gait_clock import BipedalGaitClockCfg
from gobot.rl.locomotion.motion import (
    CONDITIONAL_AMP_LABEL_NAMES,
    CONDITIONAL_AMP_MODE_TO_ID,
    MotionFeatureSpec,
    MotionPriorCfg,
)
from gobot.rl.locomotion.observation import (
    VelocityActorObservationAssembler,
    observation_field_slices,
)
from gobot.rl.locomotion.ops.training_log import (
    TrainingStatistics,
    command_band_statistics,
    format_training_log,
)
from gobot.rl.locomotion.presets import Experiment, task_config
from gobot.rl.locomotion.robot_model import robot_physics_digest
from gobot.rl.locomotion.symmetry import (
    MotionFeatureMirrorSpec,
    locomotion_symmetry_augmentation,
    symmetry_spec_from_env,
)
from gobot.rl.locomotion.training import agent_config, run
from gobot.rl.policy import policy_manifest_from_checkpoint
from gobot.rl.training.distributed import DistributedTraining


def _make_synthetic_v3_dataset(
    path: Path,
    feature_spec: MotionFeatureSpec,
    *,
    robot_digest: str,
    dt: float = 0.02,
) -> Path:
    """Create a small, exact gobot_motion_v3 archive covering all 5 AMP modes."""
    d = feature_spec.dim
    vx_i, vy_i, wz_i = feature_spec.velocity_indices
    rng = np.random.default_rng(7)
    mirror_spec = MotionFeatureMirrorSpec.from_feature_spec(feature_spec)

    specs = [
        ("stand_clip", "stand", (0.0, 0.0, 0.0), 20),
        ("walk_fwd_slow", "walk", (0.2, 0.0, 0.0), 20),
        ("walk_fwd_fast", "walk", (0.6, 0.0, 0.0), 20),
        ("walk_back", "walk", (-0.25, 0.0, 0.0), 20),
        ("walk_curve_pos", "walk", (0.6, 0.0, 0.4), 20),
        ("run_fast", "run", (1.5, 0.0, 0.0), 20),
        ("turn_slow_pos", "turn", (0.0, 0.0, 0.30), 20),
        ("turn_fast_pos", "turn", (0.0, 0.0, 0.62), 20),
        ("side_pos", "side", (0.0, 0.30, 0.0), 20),
    ]
    arrays: dict[str, np.ndarray] = {}
    clips: list[dict] = []
    idx = 0
    for name, mode_name, (vx, vy, wz), length in specs:
        feats = rng.normal(scale=0.1, size=(length, d)).astype(np.float32)
        feats[:, vx_i] = vx + rng.uniform(-0.02, 0.02, size=length).astype(np.float32)
        feats[:, vy_i] = vy + rng.uniform(-0.01, 0.01, size=length).astype(np.float32)
        feats[:, wz_i] = wz + rng.uniform(-0.02, 0.02, size=length).astype(np.float32)
        valid = np.ones(length, dtype=bool)
        pair_mode = np.full(length - 1, CONDITIONAL_AMP_MODE_TO_ID[mode_name], dtype=np.int8)
        for mirrored, f_arr in ((False, feats), (True, mirror_spec.mirror_features(feats).astype(np.float32))):
            arrays[f"features_{idx}"] = f_arr
            arrays[f"valid_{idx}"] = valid.copy()
            arrays[f"pair_mode_{idx}"] = pair_mode.copy()
            clips.append({
                "name": f"{name}__mirror" if mirrored else name,
                "base_stem": name,
                "mirrored": mirrored,
                "split": "train",
                "allowed_modes": [mode_name],
                "frames": length,
                "valid_frames": length,
            })
            idx += 1

    meta = {
        "schema": "gobot_motion_v3",
        "dt": dt,
        "label_names": list(CONDITIONAL_AMP_LABEL_NAMES),
        "feature_spec": feature_spec.metadata(),
        "robot_digest": robot_digest,
        "clips": clips,
    }
    arrays["metadata"] = np.array(json.dumps(meta))
    np.savez(path, **arrays)
    return path


def test_command_band_statistics_parity_and_logging():
    commands = [
        [0.0, 0.0, 0.0],    # stand -> none
        [0.04, 0.0, 0.0],   # spd == 0.04 -> NOT low08 (strict >)
        [0.0, 0.0, 0.3],    # spd = 0.30 -> low08
        [0.8, 0.0, 0.0],    # spd = 0.80 -> low08 (<=)
        [0.8, 0.0, 0.5],    # spd = 1.30 -> spd_gt_1_2 only (vx=0.8 <= 1.2)
        [1.2, 0.0, 0.0],    # spd = 1.20, vx = 1.20 -> none (strict >)
        [1.5, 0.0, 0.0],    # spd = 1.50, vx = 1.50 -> spd_gt_1_2 & vx_gt_1_2
        [2.0, 0.0, 0.0],    # spd = 2.00, vx = 2.00 -> spd_gt_1_2 & vx_gt_1_2 (not > 2.0)
        [2.4, 0.0, 0.0],    # spd = 2.40, vx = 2.40 -> spd_gt_1_2 & vx_gt_1_2 & vx_gt_2_0
        [-1.8, 0.0, 0.0],   # spd = 1.80, vx = -1.80 -> spd_gt_1_2 only (negative vx)
    ]
    expected = np.array([10.0, 2.0, 5.0, 3.0, 1.0], dtype=np.float32)
    for xp, to_arr in (
        (np, lambda v: np.asarray(v, dtype=np.float32)),
        (torch, lambda v: torch.as_tensor(v, dtype=torch.float32)),
    ):
        res = command_band_statistics(xp, command=to_arr(commands))
        np.testing.assert_allclose(res, expected, atol=1e-6)

    cfg = task_config(Experiment(robot="g1", stage="flat"))
    log = TrainingStatistics(len(commands), 1, ("upright",), cfg, "cpu")
    metrics = torch.zeros(len(commands), 9)
    metrics[:, 8] = 1.0
    step_stats = {
        "reward_terms": torch.ones(len(commands), 1),
        "metrics": metrics,
        "reset_reason": torch.zeros(len(commands), dtype=torch.long),
        "command_band_sums": command_band_statistics(torch, command=torch.tensor(commands, dtype=torch.float32)),
    }
    with torch.inference_mode():
        log.record(
            torch.zeros(len(commands), 1),
            torch.zeros(len(commands)),
            torch.zeros(len(commands), dtype=torch.bool),
            step_stats,
        )
    env_stub = SimpleNamespace(
        cfg_obj=cfg,
        terrain_assignments=([0] * len(commands), [0] * len(commands)),
        terrain_type_names=("flat",),
    )
    summary = log.summarize(DistributedTraining("cpu"), env_stub)["log"]
    log.begin_update()
    assert summary["Command/low08_frames"] == 2
    assert summary["Command/low08_fraction"] == pytest.approx(0.2)
    assert summary["Command/spd_gt_1_2_frames"] == 5
    assert summary["Command/spd_gt_1_2_fraction"] == pytest.approx(0.5)
    assert summary["Command/vx_gt_1_2_frames"] == 3
    assert summary["Command/vx_gt_1_2_fraction"] == pytest.approx(0.3)
    assert summary["Command/vx_gt_2_0_frames"] == 1
    assert summary["Command/vx_gt_2_0_fraction"] == pytest.approx(0.1)

    rendered = format_training_log(
        dict(
            iteration=1,
            total_steps=10,
            steps_per_second=100.0,
            collection_s=0.1,
            learning_s=0.1,
            episode_reward=None,
            episode_steps=None,
            action_std=1.0,
            learning_rate=1e-3,
            world_size=1,
            total_num_envs=10,
            episodes_completed=0,
            log=summary,
            action_clip_fraction=0.0,
            joint_effort_saturation_fraction=None,
            iteration_s=0.2,
            elapsed_s=1.0,
        ),
        target_iteration=10,
        remaining_iterations=9,
        average_iteration_s=0.2,
    )
    assert "Command/low08_frames" in rendered
    assert "Command/vx_gt_2_0_fraction" in rendered


def test_history4_symmetry_spec_and_augmentation_with_gait_clock_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for Warp history_length=4 symmetry test")

    cfg = task_config(Experiment(robot="g1", stage="flat"))
    cfg.observations.history_length = 4
    cfg.capture_transitions = True
    cfg.gait_clock = BipedalGaitClockCfg(enabled=True, period=0.65, fast_period=0.58)
    cfg.domain_randomization.enabled = False
    cfg.push_enabled = False

    env = make_velocity_env(
        cfg,
        backend="mujoco-warp",
        num_envs=4,
        device="cuda:0",
        seed=23,
        collect_step_extras=False,
        collect_training_stats=True,
    )
    try:
        wrapper = RslRlVecEnvWrapper(env, device="cuda:0")
        assert env.observation_spec.version == "gobot_velocity_history_v3"
        assert env.num_obs == 4 * 96 + 6
        assert env.num_privileged_obs == 114

        spec = symmetry_spec_from_env(wrapper)
        assert spec.history_length == 4
        assert spec.actor_spec.dim == 390
        assert spec.actor_frame_spec.dim == 102
        assert spec.critic_spec.dim == 114

        obs = wrapper.get_observations()
        actions = torch.randn(4, env.num_actions, device="cuda:0")
        for _ in range(5):
            obs, _, _, extras = wrapper.step(actions)
            assert "command_band_sums" in extras["training_stats"]

        obs_aug, act_aug = locomotion_symmetry_augmentation(wrapper, obs, actions)
        assert obs_aug is not None and act_aug is not None
        assert obs_aug["actor"].shape == (8, 390)
        assert obs_aug["critic"].shape == (8, 114)
        assert act_aug.shape == (8, env.num_actions)

        # Involution on live rollout observations and actions
        torch.testing.assert_close(
            spec.mirror_actor_obs(obs_aug["actor"][4:]), obs["actor"], atol=1e-6, rtol=1e-6
        )
        torch.testing.assert_close(
            spec.mirror_critic_obs(obs_aug["critic"][4:]), obs["critic"], atol=1e-6, rtol=1e-6
        )
        torch.testing.assert_close(
            spec.mirror_actions(act_aug[4:]), actions, atol=1e-6, rtol=1e-6
        )

        # Verify tail signs (command and gait_clock) explicitly
        sl = observation_field_slices(spec.actor_spec)
        torch.testing.assert_close(
            obs_aug["actor"][4:, sl["command"]],
            obs["actor"][:, sl["command"]] * torch.tensor([1.0, -1.0, -1.0], device="cuda:0"),
            atol=1e-6,
            rtol=1e-6,
        )
        torch.testing.assert_close(
            obs_aug["actor"][4:, sl["gait_clock"]],
            obs["actor"][:, sl["gait_clock"]] * torch.tensor([-1.0, -1.0, 1.0], device="cuda:0"),
            atol=1e-6,
            rtol=1e-6,
        )
    finally:
        env.close()


def test_history4_conditional_amp_symmetry_train_resume_eval_onnx_cuda(tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for Warp history_length=4 full stack integration test")
    import onnxruntime as ort

    exp = Experiment(
        robot="g1",
        recipe="baseline",
        stage="flat",
        seed=42,
        num_envs=8,
        iterations=2,
        save_interval=2,
        eval_interval=10,
        hours=0.5,
        minimum_action_std=0.1,
        maximum_action_std_schedule=((0, 0.65), (1, 0.2)),
        action_std_bounds_start_iteration=0,
        use_symmetry_augmentation=True,
        symmetry_mirror_loss_coeff=0.0,
    )
    cfg = task_config(exp)
    cfg.observations.history_length = 4
    cfg.gait_clock = BipedalGaitClockCfg(
        enabled=True,
        period=0.65,
        fast_period=0.58,
        period_magnitude_range=(1.0, 2.4),
        fast_weight=1.0,
        swing_ratio=0.3,
        fast_swing_ratio=0.4,
        reference=(0.25, 0.15, 0.6),
        amp_magnitude=1.8,
        blend_time_constant=0.3,
        stand_threshold=0.05,
        start_hold_time=0.2,
        finish_step_on_stop=True,
        closing_step_on_stop=False,
        run_speed=1.2,
        run_resume_time=0.02,
        require_feet_down_on_run_resume=True,
        randomize_start_foot=True,
        default_start_foot="left",
    )
    cfg.rewards.track_velocity_low_speed = 2.5
    cfg.rewards.stepping_gate_time = 0.5
    cfg.rewards.gait_contact_match = 1.5
    cfg.capture_transitions = True
    cfg.state_link_names = DEFAULT_STATE_LINK_NAMES

    # Obtain exact compiled robot digest for synthetic v3 dataset
    probe_env = make_velocity_env(cfg, backend="mujoco-warp", num_envs=2, device="cuda:0", seed=42)
    try:
        digest = robot_physics_digest(probe_env.compiled_artifact, cfg.robot_name)
    finally:
        probe_env.close()

    dataset_path = _make_synthetic_v3_dataset(
        tmp_path / "synth_v3.npz",
        MotionFeatureSpec(cfg.joint_names, cfg.state_link_names),
        robot_digest=digest,
        dt=cfg.physics_dt * cfg.decimation,
    )

    agent = agent_config(exp, experiment_name=cfg.name)
    agent["num_steps_per_env"] = 4
    agent["algorithm"]["num_learning_epochs"] = 1
    agent["algorithm"]["num_mini_batches"] = 2
    agent["algorithm"].update(
        class_name="gobot.rl.locomotion.amp:MotionPriorPPO",
        motion_prior_cfg=asdict(
            MotionPriorCfg(
                dataset=str(dataset_path.resolve()),
                prior_mode="conditional_v1",
                weight=1.5,
                fall_penalty=0.0,
                learning_rate=1e-4,
                gradient_penalty=10.0,
                replay_capacity=2048,
                batch_size=16,
                updates_per_iteration=2,
                warmup_updates=1,
                seed=42,
                hidden_dims=(64, 32),
                activation="elu",
                trunk_weight_decay=1e-3,
                head_weight_decay=1e-1,
                terminal_value_bootstrap=False,
                terrain_level_scaling=False,
                mirror_discriminator_batches=True,
            )
        ),
    )

    run_dir = tmp_path / "a10_smoke"
    summary = run(
        exp,
        run_dir,
        backend="mujoco-warp",
        device="cuda:0",
        task_cfg=cfg,
        agent_cfg=agent,
        no_eval=True,
    )
    assert summary["completed_updates"] == 2
    metrics = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines() if line.strip()]
    assert len(metrics) == 2
    last = metrics[-1]
    assert math.isfinite(float(last["value"]))
    assert math.isfinite(float(last["surrogate"]))
    assert math.isfinite(float(last["symmetry"]))
    assert "explained_variance" in last
    assert "Command/low08_fraction" in last["log"]
    assert "Command/spd_gt_1_2_fraction" in last["log"]
    assert "Command/vx_gt_1_2_fraction" in last["log"]
    assert "Command/vx_gt_2_0_fraction" in last["log"]

    # Resume must restore HistoryVelocityEnv + AMP + symmetry cleanly
    ckpt = run_dir / "model_final.pt"
    resume_exp = Experiment(**{**exp.metadata(), "iterations": 1, "save_interval": 1})
    resume_dir = tmp_path / "a10_resume"
    res = run(
        resume_exp,
        resume_dir,
        backend="mujoco-warp",
        device="cuda:0",
        task_cfg=cfg,
        agent_cfg=agent,
        resume=ckpt,
        no_eval=True,
    )
    assert res["last_iteration"] == 2

    # Diagnostics evaluation restores history_length=4 from manifest and passes validate_policy
    diag_spec = DiagnosticScenarioSpec(
        name="yaw_pos_0.3_smoke",
        kind="turn_in_place",
        command=(0.0, 0.0, 0.3),
        steps=20,
        steady_start_s=0.1,
        sequence=((0.0, (0.0, 0.0, 0.0)), (0.1, (0.0, 0.0, 0.3))),
    )
    report = evaluate_diagnostics(
        ckpt,
        scenarios=(diag_spec,),
        num_envs=2,
        seed=71,
        backend="mujoco-warp",
        device="cuda:0",
        terrain="flat",
        start_foot="left",
    )
    assert len(report["scenarios"]) == 1
    assert report["gait_clock_enabled"] is True

    # ONNX export + VelocityActorObservationAssembler frame-exact parity with HistoryVelocityEnv
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    manifest = policy_manifest_from_checkpoint(payload)
    assert manifest.extras["history_length"] == 4
    assert manifest.observation_spec["version"] == "gobot_velocity_history_v3"
    assert manifest.observation_spec["dim"] == 390

    onnx_path = tmp_path / "a10_smoke.onnx"
    export_actor(payload["actor_state_dict"], manifest, onnx_path)
    ckpt_policy = CheckpointPolicy(payload["actor_state_dict"], manifest).eval()
    ort_session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    eval_cfg = task_config(Experiment(robot="g1", stage="flat"), play=True)
    eval_cfg.observations.history_length = 4
    eval_cfg.observations.actor_noise = False
    eval_cfg.capture_transitions = True
    eval_cfg.command.source = "external"
    eval_cfg.gait_clock = cfg.gait_clock
    eval_cfg.gait_clock.randomize_start_foot = False
    eval_cfg.gait_clock.default_start_foot = "left"
    eval_cfg.domain_randomization.enabled = False
    eval_cfg.push_enabled = False

    env_eval = make_velocity_env(eval_cfg, backend="mujoco-warp", num_envs=2, device="cuda:0", seed=71)
    try:
        assembler = VelocityActorObservationAssembler.from_manifest(manifest)
        env_eval.reset(seed=71)
        assembler.reset()
        last_act = np.zeros((2, env_eval.num_actions), dtype=np.float32)
        for step_idx in range(6):
            cmd = (0.0, 0.0, 0.3) if step_idx >= 2 else (0.0, 0.0, 0.0)
            env_eval.set_command(cmd)
            env_obs = env_eval.get_observations()["actor"].detach().cpu().numpy()
            st = env_eval.locomotion_state()
            quat = st["base_quaternion"].detach().cpu().numpy()
            # Projected gravity from wxyz quaternion rotating world [0, 0, -1] into body frame
            w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
            proj_g = np.stack((
                -2.0 * (x * z - w * y),
                -2.0 * (y * z + w * x),
                -(1.0 - 2.0 * (x * x + y * y)),
            ), axis=-1).astype(np.float32)
            cmd_arr = np.broadcast_to(np.asarray(cmd, dtype=np.float32), (2, 3)).copy()
            feet_down = (
                (torch.linalg.vector_norm(st["foot_force"], dim=-1) > 10.0)
                .detach()
                .cpu()
                .numpy()
            )
            sensordata = env_eval._arrays["sensordata"]
            imu_lin = sensordata[:, env_eval._sensor_slices[0]].detach().cpu().numpy()
            imu_ang = sensordata[:, env_eval._sensor_slices[1]].detach().cpu().numpy()
            asm_obs = assembler.assemble(
                base_lin_vel_b=imu_lin,
                base_ang_vel_b=imu_ang,
                projected_gravity=proj_g,
                joint_pos=st["joint_position"].detach().cpu().numpy(),
                joint_vel=st["joint_velocity"].detach().cpu().numpy(),
                last_action=last_act,
                command=cmd_arr,
                feet_down=feet_down,
                advance_history=(step_idx > 0),
                advance_clock=False,
                gait_clock=st["gait_clock"].detach().cpu().numpy(),
            )
            np.testing.assert_allclose(asm_obs, env_obs, atol=1e-5, rtol=1e-5)

            with torch.inference_mode():
                pt_out = ckpt_policy(torch.from_numpy(env_obs)).numpy()
            ort_out = ort_session.run(None, {ort_session.get_inputs()[0].name: env_obs})[0]
            np.testing.assert_allclose(ort_out, pt_out, atol=1e-5, rtol=1e-5)
            clipped = np.clip(pt_out, -eval_cfg.action_clip, eval_cfg.action_clip) if eval_cfg.action_clip else pt_out
            last_act = clipped.astype(np.float32, copy=True)
            env_eval.step(torch.from_numpy(pt_out).to("cuda:0"))
    finally:
        env_eval.close()
