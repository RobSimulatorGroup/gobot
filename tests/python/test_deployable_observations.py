"""Tests for deployable actor observations, asymmetric critic decoupling, history, and deployment assembly."""

from __future__ import annotations

from copy import deepcopy
import subprocess
import sys

import numpy as np
import pytest
import torch

from gobot.rl import RslRlVecEnvWrapper
from gobot.rl.checkpoint_policy import CheckpointPolicy
from gobot.rl.export import export_actor
from gobot.rl.locomotion import (
    VELOCITY_DEPLOYABLE_OBS_SCHEMA_VERSION,
    VELOCITY_OBS_SCHEMA_VERSION,
    VelocityActorObservationAssembler,
    build_velocity_actor_observation,
    make_velocity_env,
    observation_field_slices,
    proprioception_dim,
    velocity_actor_observation_schema,
    velocity_critic_observation_schema,
)
from gobot.rl.locomotion.manifest import build_policy_manifest, validate_policy
from gobot.rl.locomotion.presets import Experiment, task_config
from gobot.rl.locomotion.training import _build_training_signature_data, _training_signature_hash, agent_config, run
from gobot.rl.policy import policy_manifest_from_onnx_metadata


def _quat_rotate_inv_batch(vectors: np.ndarray, quaternions: np.ndarray) -> np.ndarray:
    v = np.asarray(vectors, dtype=np.float32)
    q = np.asarray(quaternions, dtype=np.float32)
    q_w = q[..., 0:1]
    q_xyz = -q[..., 1:4]
    t = 2.0 * np.cross(q_xyz, v)
    return v + q_w * t + np.cross(q_xyz, t)


def _deployable_g1_cfg(*, history_length: int = 4, critic_height_scan: bool = True, actor_noise: bool = False):
    cfg = task_config(Experiment(robot="g1", recipe="baseline", stage="rough"), play=True)
    cfg.capture_transitions = True
    cfg.observations.include_base_lin_vel = False
    cfg.observations.include_height_scan = False
    cfg.observations.critic_include_height_scan = critic_height_scan
    cfg.observations.history_length = history_length
    cfg.observations.actor_noise = actor_noise
    cfg.command.source = "external"
    cfg.domain_randomization.enabled = False
    cfg.push_enabled = False
    cfg.terrain_curriculum = False
    cfg.terrain_out_of_bounds = False
    cfg.spawn_jitter = 0.0
    cfg.randomize_reset_yaw = False
    return cfg


def test_observation_module_imports_without_torch():
    code = (
        "import sys; "
        "import gobot.rl.locomotion.observation; "
        "assert 'torch' not in sys.modules"
    )
    cmd = [sys.executable, *(["-S"] if sys.flags.no_site else []), "-c", code]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_decoupled_actor_and_critic_schemas_and_builder():
    actor_v1 = velocity_actor_observation_schema(29, 187, include_base_lin_vel=True)
    assert actor_v1.version == VELOCITY_OBS_SCHEMA_VERSION
    assert proprioception_dim(actor_v1) == 9 + 3 * 29

    actor_v2 = velocity_actor_observation_schema(29, 0, include_base_lin_vel=False)
    assert actor_v2.version == VELOCITY_DEPLOYABLE_OBS_SCHEMA_VERSION
    assert proprioception_dim(actor_v2) == 6 + 3 * 29
    actor_slices = observation_field_slices(actor_v2)
    assert "base_lin_vel_b" not in actor_slices
    assert "height_scan" not in actor_slices
    assert actor_slices["command"] == slice(93, 96)

    # Critic retains base_lin_vel_b and height_scan independently of actor settings.
    critic = velocity_critic_observation_schema(29, 187, 2)
    critic_slices = observation_field_slices(critic)
    assert critic.version == VELOCITY_OBS_SCHEMA_VERSION
    assert critic_slices["base_lin_vel_b"] == slice(0, 3)
    assert critic_slices["height_scan"] == slice(99, 286)
    assert critic.dim == 298

    obs = build_velocity_actor_observation(
        base_ang_vel_b=[1.0, 2.0, 3.0],
        projected_gravity=[0.0, 0.0, -1.0],
        joint_pos_rel=np.zeros(4, dtype=np.float32),
        joint_vel=np.ones(4, dtype=np.float32),
        last_action=np.full(4, 0.5, dtype=np.float32),
        command=[0.4, -0.1, 0.2],
    )
    assert obs.shape == (6 + 3 * 4 + 3,)
    np.testing.assert_allclose(obs[-3:], [0.4, -0.1, 0.2])


def test_asymmetric_encoder_bias_and_actor_noise_do_not_corrupt_command_or_critic():
    cfg = _deployable_g1_cfg(history_length=1, critic_height_scan=True, actor_noise=True)
    cfg.domain_randomization.enabled = True
    cfg.domain_randomization.randomize_foot_friction = False
    cfg.domain_randomization.random_com = False
    cfg.domain_randomization.encoder_bias_range = (0.05, 0.05)

    env = make_velocity_env(cfg, backend="mujoco-cpu", num_envs=2, seed=13, collect_step_extras=False)
    try:
        assert env.observation_spec.version == VELOCITY_DEPLOYABLE_OBS_SCHEMA_VERSION
        assert "base_lin_vel_b" not in observation_field_slices(env.observation_spec)
        assert "height_scan" not in observation_field_slices(env.observation_spec)
        critic_slices = observation_field_slices(env.critic_observation_spec)
        assert "base_lin_vel_b" in critic_slices
        assert "height_scan" in critic_slices

        cmd = np.array([[0.35, -0.15, 0.25], [-0.2, 0.1, -0.4]], dtype=np.float32)
        env.set_command(cmd)
        obs = env.get_observations()
        actor = np.asarray(obs["actor"])
        critic = np.asarray(obs["critic"])
        actor_slices = observation_field_slices(env.observation_spec)

        # Command stays exact (uncorrupted by noise or encoder bias).
        np.testing.assert_allclose(actor[:, actor_slices["command"]], cmd, atol=1e-6)
        np.testing.assert_allclose(critic[:, critic_slices["command"]], cmd, atol=1e-6)

        # Encoder bias shifts actor joint_pos_rel by +0.05, while critic joint_pos_rel remains unbiased.
        # Disable noise check via transition_observation (noise-free snapshot).
        st = env.step(np.zeros((2, env.num_actions), dtype=np.float32))
        t_actor = np.asarray(st.info["transition_observation"]["actor"])
        t_critic = np.asarray(st.info["transition_observation"]["critic"])
        diff = t_actor[:, actor_slices["joint_pos_rel"]] - t_critic[:, critic_slices["joint_pos_rel"]]
        np.testing.assert_allclose(diff, 0.05, atol=1e-6)
    finally:
        env.close()


def test_history_terminal_partial_reset_and_train_deploy_field_parity(tmp_path):
    """Same sensor+command sequence must match field-by-field between training env and deployment assembler."""
    import onnxruntime as ort

    cfg = _deployable_g1_cfg(history_length=4, critic_height_scan=True, actor_noise=False)
    cfg.episode_length_s = 0.08  # 4 steps -> guarantees a timeout terminal frame on step 3
    env = make_velocity_env(cfg, backend="mujoco-cpu", num_envs=3, seed=29, collect_step_extras=False)
    try:
        assert env.observation_spec.version == "gobot_velocity_history_v3"
        assert env.frame_observation_spec.version == VELOCITY_DEPLOYABLE_OBS_SCHEMA_VERSION
        assert env.proprio_dim == 6 + 3 * env.num_actions
        assert env.num_obs == 4 * env.proprio_dim + 3
        assert "height_scan" not in observation_field_slices(env.observation_spec)
        assert "height_scan" in observation_field_slices(env.critic_observation_spec)

        wrapper = RslRlVecEnvWrapper(env, device="cpu")
        exp = Experiment(robot="g1", recipe="baseline", stage="rough", iterations=1, num_envs=3, hours=0.1)
        train_cfg = agent_config(exp, experiment_name=cfg.name)
        train_cfg["actor"]["hidden_dims"] = [32, 32]
        manifest = build_policy_manifest(wrapper, cfg, train_cfg, cfg.project_path)
        validate_policy(manifest, env, cfg)

        # Mismatched privilege flags must fail manifest validation.
        bad_cfg = deepcopy(cfg)
        bad_cfg.observations.include_base_lin_vel = True
        with pytest.raises((RuntimeError, ValueError)):
            validate_policy(manifest, env, bad_cfg)

        # Export dummy actor weights to ONNX and reconstruct assembler purely from embedded ONNX manifest.
        from rsl_rl.models import MLPModel
        actor_model = MLPModel(
            {"actor": torch.zeros(1, env.num_obs)},
            {"actor": ["actor"]},
            "actor",
            env.num_actions,
            hidden_dims=[32, 32],
            activation="elu",
            obs_normalization=True,
        ).eval()
        onnx_path = tmp_path / "deployable_g1.onnx"
        export_actor(actor_model.state_dict(), manifest, onnx_path)

        session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        loaded_manifest = policy_manifest_from_onnx_metadata(
            session.get_modelmeta().custom_metadata_map
        )
        assert loaded_manifest is not None
        assembler = VelocityActorObservationAssembler.from_manifest(loaded_manifest)
        assert not assembler.include_base_lin_vel
        assert not assembler.include_height_scan
        assert assembler.history_length == 4
        assert assembler.proprio_dim == env.proprio_dim

        def _extract_sensors(loco_state, last_action_arr):
            quat = np.asarray(loco_state["base_quaternion"], dtype=np.float32)
            gravity = _quat_rotate_inv_batch(
                np.broadcast_to(np.array([0.0, 0.0, -1.0], dtype=np.float32), (3, 3)),
                quat,
            )
            return dict(
                base_ang_vel_b=np.asarray(loco_state["base_angular_velocity_body"], dtype=np.float32),
                projected_gravity=gravity,
                joint_pos=np.asarray(loco_state["joint_position"], dtype=np.float32),
                joint_vel=np.asarray(loco_state["joint_velocity"], dtype=np.float32),
                last_action=np.asarray(last_action_arr, dtype=np.float32),
                command=np.asarray(loco_state["command"], dtype=np.float32),
            )

        # 1. Initial reset parity.
        env.reset(seed=29)
        cmd0 = np.array([[0.2, 0.0, 0.0], [0.0, 0.0, 0.3], [-0.1, 0.1, 0.0]], dtype=np.float32)
        env.set_command(cmd0)
        init_train = env.get_observations()["actor"].detach().cpu().numpy()
        init_deploy = assembler.assemble(
            **_extract_sensors(env.locomotion_state(), np.zeros((3, env.num_actions), dtype=np.float32))
        )
        np.testing.assert_allclose(init_deploy, init_train, atol=1e-6, rtol=0.0)
        # Command must only appear in the trailing 3 entries, never inside proprio_history.
        np.testing.assert_allclose(init_train[:, -3:], cmd0, atol=1e-6)

        # 2. Multi-step rollout with distinct actions and commands per step + ONNX vs Torch check.
        torch_policy = CheckpointPolicy(actor_model.state_dict(), loaded_manifest).eval()
        rng = np.random.default_rng(7)
        for step in range(3):
            action = rng.uniform(-0.2, 0.2, size=(3, env.num_actions)).astype(np.float32)
            cmd = np.array(
                [[0.1 * (step + 1), 0.0, 0.05 * step], [0.0, 0.1 * step, -0.2], [-0.15, 0.0, 0.1]],
                dtype=np.float32,
            )
            env.set_command(cmd)
            st = env.step(action)

            # Pre-reset terminal/transition observation parity.
            term_train = st.info["transition_observation"]["actor"].detach().cpu().numpy()
            term_deploy = assembler.assemble_terminal(
                **_extract_sensors(st.info["transition_state"], action)
            )
            np.testing.assert_allclose(term_deploy, term_train, atol=1e-6, rtol=0.0)

            # Post-step observation parity.
            done = np.asarray(st.terminated) | np.asarray(st.truncated)
            assert not done.any()
            next_train = st.obs["actor"].detach().cpu().numpy()
            next_deploy = assembler.assemble(
                **_extract_sensors(env.locomotion_state(), action),
                reset_mask=done,
            )
            np.testing.assert_allclose(next_deploy, next_train, atol=1e-6, rtol=0.0)

            # ONNXRuntime matches Torch on deployment-assembled observations.
            onnx_out = session.run(None, {session.get_inputs()[0].name: next_deploy})[0]
            with torch.inference_mode():
                torch_out = torch_policy(torch.as_tensor(next_deploy)).numpy()
            np.testing.assert_allclose(onnx_out, torch_out, atol=1e-5)

        # 3. Partial reset of env 1 ONLY: envs 0 and 2 keep rolling history, env 1 refills.
        before_partial = env.get_observations()["actor"].detach().cpu().numpy().copy()
        env.reset([1])
        after_partial_train = env.get_observations()["actor"].detach().cpu().numpy()
        # Envs 0 and 2 history slots must remain identical; env 1 slots must all equal its latest proprio frame.
        np.testing.assert_allclose(after_partial_train[[0, 2], :-3], before_partial[[0, 2], :-3], atol=1e-6)
        env1_hist = after_partial_train[1, : 4 * env.proprio_dim].reshape(4, env.proprio_dim)
        for slot in range(3):
            np.testing.assert_allclose(env1_hist[slot], env1_hist[3], atol=1e-6)

        # Sync assembler on partial reset using exact post-reset state for env 1.
        post_last_action = np.asarray(env.env.backend.state.last_action, dtype=np.float32)
        env1_frame, _ = assembler.assemble_frame(**_extract_sensors(env.locomotion_state(), post_last_action))
        assembler._history[1] = env1_frame[1, None, : env.proprio_dim]
        after_partial_deploy = assembler._render_with_history(assembler._history, env1_frame)
        np.testing.assert_allclose(after_partial_deploy, after_partial_train, atol=1e-6, rtol=0.0)

        # 4. Timeout terminal frame on step 3 (envs 0 and 2 hit episode_length_s=0.08 while env 1 was reset!).
        action_final = rng.uniform(-0.15, 0.15, size=(3, env.num_actions)).astype(np.float32)
        st_final = env.step(action_final)
        done_final = np.asarray(st_final.terminated) | np.asarray(st_final.truncated)
        assert done_final.tolist() == [True, False, True]

        term_train_f = st_final.info["final_observation"]["actor"].detach().cpu().numpy()
        term_deploy_f = assembler.assemble_terminal(
            **_extract_sensors(st_final.info["transition_state"], action_final)
        )
        np.testing.assert_allclose(term_deploy_f, term_train_f, atol=1e-6, rtol=0.0)

        # Post-timeout observation: envs 0 and 2 refilled with fresh post-reset frames, env 1 rolled normally.
        post_last_action_f = np.asarray(env.env.backend.state.last_action, dtype=np.float32)
        next_train_f = st_final.obs["actor"].detach().cpu().numpy()
        next_deploy_f = assembler.assemble(
            **_extract_sensors(env.locomotion_state(), post_last_action_f),
            reset_mask=done_final,
        )
        np.testing.assert_allclose(next_deploy_f, next_train_f, atol=1e-6, rtol=0.0)
    finally:
        env.close()


def test_opt_in_deployable_obs_generates_distinct_training_signature(tmp_path):
    exp = Experiment(robot="g1", recipe="baseline", stage="flat", iterations=1, num_envs=2, hours=0.1, save_interval=1)
    legacy_cfg = task_config(exp)
    agent = agent_config(exp, experiment_name=legacy_cfg.name)
    agent["num_steps_per_env"] = 4

    deploy_cfg = deepcopy(legacy_cfg)
    deploy_cfg.observations.include_base_lin_vel = False

    asym_critic_cfg = deepcopy(legacy_cfg)
    asym_critic_cfg.observations.critic_include_height_scan = True

    sig_legacy = _training_signature_hash(
        _build_training_signature_data(exp, legacy_cfg, agent, backend="mujoco-cpu", use_amp=False)
    )
    sig_deploy = _training_signature_hash(
        _build_training_signature_data(exp, deploy_cfg, agent, backend="mujoco-cpu", use_amp=False)
    )
    sig_asym = _training_signature_hash(
        _build_training_signature_data(exp, asym_critic_cfg, agent, backend="mujoco-cpu", use_amp=False)
    )
    assert sig_deploy != sig_legacy
    assert sig_asym != sig_legacy
    assert sig_deploy != sig_asym

    # Training with deployable actor obs succeeds and rejects cross-resume with legacy privileged obs.
    deploy_dir = tmp_path / "deploy_run"
    run(exp, deploy_dir, task_cfg=deploy_cfg, agent_cfg=agent, backend="mujoco-cpu", device="cpu", no_eval=True)
    deploy_ckpt = deploy_dir / "model_final.pt"
    with pytest.raises((RuntimeError, ValueError)):
        run(exp, tmp_path / "cross_resume", task_cfg=legacy_cfg, agent_cfg=agent,
            backend="mujoco-cpu", device="cpu", resume=deploy_ckpt, no_eval=True)
