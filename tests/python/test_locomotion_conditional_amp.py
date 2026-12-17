"""Unit and integration tests for Step 3 5-class conditional AMP."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
import torch
from tensordict import TensorDict

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from examples.g1_velocity.prepare_conditional_motion import DEFAULT_STATE_LINK_NAMES
from gobot.rl.locomotion import make_velocity_env
from gobot.rl.locomotion.amp import MotionPriorPPO
from gobot.rl.locomotion.experiment import RunConfig
from gobot.rl.locomotion.presets import Experiment, task_config
from gobot.rl.locomotion.motion import (
    CONDITIONAL_AMP_LABEL_NAMES,
    CONDITIONAL_AMP_MODE_TO_ID,
    ConditionalVelocityReferenceIndex,
    MotionDataset,
    MotionFeatureSpec,
    MotionPriorCfg,
    classify_conditional_amp_mode,
    motion_features,
    resolve_conditional_amp_conditioning,
)
from gobot.rl.locomotion.scene import prepare_velocity_scene
from gobot.rl.locomotion.symmetry import MotionFeatureMirrorSpec, derive_joint_mirror_map
from gobot.rl.locomotion.training import (
    _build_training_signature_data,
    _training_signature_hash,
    agent_config,
    validate_task_config,
)
from gobot.sim.providers import CompiledSceneArtifact
import gobot


def _make_synthetic_v3_dataset(path: Path, feature_spec: MotionFeatureSpec, *, dt: float = 0.02) -> Path:
    """Create a small, exact gobot_motion_v3 archive covering all 5 AMP modes."""
    d = feature_spec.dim
    vx_i, vy_i, wz_i = feature_spec.velocity_indices
    rng = np.random.default_rng(7)
    mirror_spec = MotionFeatureMirrorSpec.from_feature_spec(feature_spec)

    # (name, mode, velocity_mean, frames)
    specs = [
        ("stand_clip", "stand", (0.0, 0.0, 0.0), 24),
        ("walk_fwd_slow", "walk", (0.2, 0.0, 0.0), 24),
        ("walk_fwd_fast", "walk", (0.6, 0.0, 0.0), 24),
        ("walk_back", "walk", (-0.25, 0.0, 0.0), 24),
        ("walk_curve_pos", "walk", (0.6, 0.0, 0.4), 24),
        ("run_fast", "run", (1.5, 0.0, 0.0), 24),
        ("turn_slow_pos", "turn", (0.0, 0.0, 0.30), 24),
        ("turn_fast_pos", "turn", (0.0, 0.0, 0.62), 24),
        ("side_pos", "side", (0.0, 0.30, 0.0), 24),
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
        "robot_digest": "synthetic",
        "clips": clips,
    }
    arrays["metadata"] = np.array(json.dumps(meta))
    np.savez(path, **arrays)
    return path


def test_classify_mode_and_braking_decoupling():
    cmds = np.array([
        [0.0, 0.0, 0.0],     # stand (4)
        [0.02, 0.0, 0.02],   # stand (4)
        [0.2, 0.0, 0.0],     # walk (0)
        [-0.2, 0.0, 0.0],    # walk (0)
        [0.6, 0.0, 0.4],     # walk (0) curve
        [1.5, 0.0, 0.0],     # run (1)
        [0.0, 0.0, 0.3],     # turn (2)
        [0.0, 0.0, -0.6],    # turn (2)
        [0.0, 0.3, 0.0],     # side (3)
        [0.0, -0.35, 0.0],   # side (3)
    ], dtype=np.float32)
    expected = np.array([4, 4, 0, 0, 0, 1, 2, 2, 3, 3], dtype=np.int64)
    np_modes = classify_conditional_amp_mode(cmds)
    th_modes = classify_conditional_amp_mode(torch.from_numpy(cmds)).numpy()
    np.testing.assert_array_equal(np_modes, expected)
    np.testing.assert_array_equal(th_modes, expected)

    # Braking decoupling checks (6 distinct edge cases):
    # 0: normal moving with stop_time==0 -> NOT braking, match_cmd == cmd
    # 1: post-reset standing (pre_stop==0, stop_time==0) -> NOT braking, stand
    # 2: walk 0.8 -> 0 inside 0.6s hold, actual vx=0.35 -> braking, mode=walk, match_cmd=(0.35, 0, 0)
    # 3: walk 0.8 -> 0 past 0.6s hold, clock closing (active & weight>0), slight reverse overshoot vx=-0.05
    #    -> braking, mode=walk, match_cmd clamped to (0.0, 0, 0) (never opposite sign!)
    # 4: run 1.5 -> 0 past 0.6s hold, gait_weight==0 -> NOT braking, switches to stand
    # 5: turn -0.6 -> 0 inside 0.6s hold, actual wz=-0.28 -> braking, mode=turn, match_cmd=(0, 0, -0.28)
    command = torch.tensor([
        [0.8, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
    ], dtype=torch.float32)
    actual_vel = torch.tensor([
        [0.75, 0.0, 0.0],
        [0.01, 0.0, 0.0],
        [0.35, 0.02, -0.01],
        [-0.05, 0.0, 0.0],
        [0.40, 0.0, 0.0],
        [0.02, -0.01, -0.28],
    ], dtype=torch.float32)
    pre_stop = torch.tensor([
        [0.8, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.8, 0.0, 0.0],
        [0.8, 0.0, 0.0],
        [1.5, 0.0, 0.0],
        [0.0, 0.0, -0.6],
    ], dtype=torch.float32)
    stop_time = torch.tensor([0.0, 0.0, 0.25, 0.75, 0.65, 0.20], dtype=torch.float32)
    gait_active = torch.tensor([True, False, True, True, False, True], dtype=torch.bool)
    gait_weight = torch.tensor([1.0, 0.0, 1.0, 0.8, 0.0, 1.0], dtype=torch.float32)

    modes, match_cmd, braking = resolve_conditional_amp_conditioning(
        command,
        actual_velocity=actual_vel,
        pre_stop_command=pre_stop,
        stop_time=stop_time,
        gait_active=gait_active,
        gait_weight=gait_weight,
        stop_label_hold_time=0.6,
    )
    assert braking.tolist() == [False, False, True, True, False, True]
    assert modes.tolist() == [0, 4, 0, 0, 4, 2]
    torch.testing.assert_close(
        match_cmd,
        torch.tensor([
            [0.8, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.35, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, -0.28],
        ], dtype=torch.float32),
        atol=1e-6,
        rtol=0.0,
    )


def test_conditional_reference_index_sign_matching_and_gating(tmp_path):
    cfg = task_config(Experiment(robot="g1", recipe="baseline", stage="flat"))
    spec = MotionFeatureSpec(cfg.joint_names, DEFAULT_STATE_LINK_NAMES)
    path = _make_synthetic_v3_dataset(tmp_path / "cond.npz", spec)
    ds = MotionDataset(path, device="cpu", seed=19, tolerances=(0.25, 0.15, 0.25))
    assert ds.schema == "gobot_motion_v3"
    assert isinstance(ds.index, ConditionalVelocityReferenceIndex)
    assert ds.mean.shape == (spec.dim,) and ds.std.shape == (spec.dim,)

    vel_idx = list(spec.velocity_indices)
    d = spec.dim

    # Fast vs slow turns must stay sign-matched AND velocity-separated
    for target_wz in (0.3, -0.3, 0.6, -0.6):
        labels = torch.full((256,), CONDITIONAL_AMP_MODE_TO_ID["turn"], dtype=torch.long)
        cmds = torch.tensor([[0.0, 0.0, target_wz]], dtype=torch.float32).expand(256, 3)
        pairs, sup = ds.sample_matching(labels, cmds)
        assert bool(sup.all())
        wz0 = pairs[:, vel_idx[2]]
        wz1 = pairs[:, vel_idx[2] + d]
        assert bool(((wz0 * target_wz) > 0.0).all())
        assert bool(((wz1 * target_wz) > 0.0).all())
        assert abs(float((0.5 * (wz0 + wz1)).mean()) - target_wz) < 0.05

    # Pure turn left/right counts must be strictly symmetric
    q_labels = torch.tensor([2, 2, 2, 2], dtype=torch.long)
    q_cmds = torch.tensor([[0, 0, 0.3], [0, 0, -0.3], [0, 0, 0.6], [0, 0, -0.6]], dtype=torch.float32)
    counts = ds.index.bucket_counts(q_labels, q_cmds)
    assert int(counts[0]) == int(counts[1]) > 0
    assert int(counts[2]) == int(counts[3]) > 0

    # Walk backward & curve sign matching; unsupported high-speed backward gated out
    w_labels = torch.tensor([0, 0, 0, 3, 3, 4, 0, 1], dtype=torch.long)
    w_cmds = torch.tensor([
        [-0.25, 0.0, 0.0],   # supported backward walk
        [0.6, 0.0, 0.4],     # supported +curve
        [0.6, 0.0, -0.4],    # supported -curve (mirror)
        [0.0, 0.3, 0.0],     # supported +side
        [0.0, -0.3, 0.0],    # supported -side (mirror)
        [0.0, 0.0, 0.0],     # supported stand
        [-1.8, 0.0, 0.0],    # unsupported fast backward
        [0.7, 0.0, 0.0],     # run decelerated below run pool -> unsupported
    ], dtype=torch.float32)
    sup = ds.supported_for(w_labels, w_cmds)
    assert sup.tolist() == [True, True, True, True, True, True, False, False]

    pairs, sampled_sup = ds.sample_matching(w_labels, w_cmds)
    assert sampled_sup.tolist() == [True, True, True, True, True, True, False, False]
    assert float(pairs[0, vel_idx[0]]) < 0.0
    assert float(pairs[1, vel_idx[2]]) > 0.0
    assert float(pairs[2, vel_idx[2]]) < 0.0
    assert float(pairs[3, vel_idx[1]]) > 0.0
    assert float(pairs[4, vel_idx[1]]) < 0.0


def test_motion_mirror_spec_matches_g1_mujoco_fk():
    import mujoco

    cfg = task_config(Experiment(robot="g1", recipe="baseline", stage="flat"))
    cfg.state_link_names = DEFAULT_STATE_LINK_NAMES
    feature_spec = MotionFeatureSpec(cfg.joint_names, cfg.state_link_names)

    context, _, _ = prepare_velocity_scene(cfg)
    try:
        artifact = CompiledSceneArtifact.from_mapping(
            context.compile_scene_artifact(gobot.PhysicsBackendType.MuJoCoCpu)
        )
        model = mujoco.MjModel.from_xml_string(artifact.content)
        data = mujoco.MjData(model)
        prefix = artifact.robot_prefix("g1")
        joint_ids = [model.joint(prefix + name).id for name in feature_spec.joint_names]
        qpos_ids = model.jnt_qposadr[joint_ids]
        link_ids = [model.body(prefix + name).id for name in feature_spec.link_names]
        root_id = model.body(prefix + cfg.base_link).id

        # Fallback (no mj_model) signs must match compiled G1 MuJoCo joint axes 29/29
        idx_mj, sign_mj = derive_joint_mirror_map(
            feature_spec.joint_names, mj_model=model, default_joint_pos=cfg.robot.default_joint_pos
        )
        idx_fb, sign_fb = derive_joint_mirror_map(
            feature_spec.joint_names, mj_model=None, default_joint_pos=cfg.robot.default_joint_pos
        )
        assert idx_mj == idx_fb and sign_mj == sign_fb

        mirror_spec = MotionFeatureMirrorSpec.from_feature_spec(
            feature_spec, mj_model=model, default_joint_pos=cfg.robot.default_joint_pos
        )
        rng = np.random.default_rng(42)
        n = 6
        lo, hi = model.jnt_range[joint_ids].T
        q_rand = np.asarray(cfg.robot.default_joint_pos, dtype=np.float64)[None, :] + rng.uniform(-0.25, 0.25, (n, 29))
        q_rand = np.clip(q_rand, lo + 0.05, hi - 0.05)
        qd_rand = rng.normal(scale=0.5, size=(n, 29))
        base_pos = np.column_stack((rng.uniform(-1, 1, n), rng.uniform(-1, 1, n), rng.uniform(0.7, 0.85, n)))
        euler = rng.uniform(-0.3, 0.3, size=(n, 3))
        rot = Rotation.from_euler("xyz", euler)
        quat_wxyz = rot.as_quat()[:, [3, 0, 1, 2]]
        lin_b = rng.normal(scale=0.6, size=(n, 3))
        ang_b = rng.normal(scale=0.6, size=(n, 3))

        # Reflect physical state across world XZ plane (y -> -y):
        # position (x, -y, z), rotation S R S (roll -> -roll, pitch -> pitch, yaw -> -yaw).
        S = np.diag([1.0, -1.0, 1.0])
        rot_mir = Rotation.from_matrix(np.einsum("ij,njk,kl->nil", S, rot.as_matrix(), S))
        quat_mir_wxyz = rot_mir.as_quat()[:, [3, 0, 1, 2]]
        base_pos_mir = base_pos * np.array([1.0, -1.0, 1.0])
        q_mir = q_rand[:, list(idx_mj)] * np.asarray(sign_mj)[None, :]
        qd_mir = qd_rand[:, list(idx_mj)] * np.asarray(sign_mj)[None, :]
        lin_b_mir = lin_b * np.array([1.0, -1.0, 1.0])
        ang_b_mir = ang_b * np.array([-1.0, 1.0, -1.0])

        def fk_links(pos_arr, quat_arr, q_arr):
            links_out = np.empty((n, len(link_ids), 3), dtype=np.float64)
            root_out = np.empty((n, 3), dtype=np.float64)
            for i in range(n):
                data.qpos[:] = model.qpos0
                data.qpos[:3] = pos_arr[i]
                data.qpos[3:7] = quat_arr[i]
                data.qpos[qpos_ids] = q_arr[i]
                mujoco.mj_kinematics(model, data)
                links_out[i] = data.xpos[link_ids]
                root_out[i] = data.xpos[root_id]
            return root_out, links_out

        root_a, links_a = fk_links(base_pos, quat_wxyz, q_rand)
        root_b, links_b = fk_links(base_pos_mir, quat_mir_wxyz, q_mir)

        feat_a = motion_features(
            dict(
                base_position=root_a,
                base_quaternion=quat_wxyz,
                joint_position=q_rand,
                joint_velocity=qd_rand,
                base_linear_velocity_body=lin_b,
                base_angular_velocity_body=ang_b,
                link_position=links_a,
            ),
            spec=feature_spec,
        )
        feat_b = motion_features(
            dict(
                base_position=root_b,
                base_quaternion=quat_mir_wxyz,
                joint_position=q_mir,
                joint_velocity=qd_mir,
                base_linear_velocity_body=lin_b_mir,
                base_angular_velocity_body=ang_b_mir,
                link_position=links_b,
            ),
            spec=feature_spec,
        )
        mirrored_a = mirror_spec.mirror_features(feat_a)
        torch.testing.assert_close(mirrored_a, feat_b, atol=1e-5, rtol=1e-5)
        # Double mirror is exact identity
        torch.testing.assert_close(mirror_spec.mirror_features(mirrored_a), feat_a, atol=1e-6, rtol=0.0)
    finally:
        context.clear_scene()


def _build_pair_of_algorithms(dataset_path: Path, *, weight: float, mirror_batches: bool = False):
    from rsl_rl.algorithms import PPO
    from rsl_rl.models import MLPModel
    from rsl_rl.storage import RolloutStorage

    num_envs = 8
    obs_dim = 12
    act_dim = 4
    sample_obs = TensorDict(
        {"actor": torch.zeros(num_envs, obs_dim), "critic": torch.zeros(num_envs, obs_dim)},
        batch_size=[num_envs],
    )
    obs_groups = {"actor": ["actor"], "critic": ["critic"]}

    def make_models():
        torch.manual_seed(101)
        actor = MLPModel(
            sample_obs,
            obs_groups,
            "actor",
            act_dim,
            hidden_dims=[32, 32],
            activation="elu",
            obs_normalization=False,
            distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.5, "std_type": "scalar"},
        )
        critic = MLPModel(
            sample_obs,
            obs_groups,
            "critic",
            1,
            hidden_dims=[32, 32],
            activation="elu",
            obs_normalization=False,
        )
        return actor, critic

    ppo_actor, ppo_critic = make_models()
    amp_actor, amp_critic = make_models()
    ppo_storage = RolloutStorage("rl", num_envs, 6, sample_obs, (act_dim,), device="cpu")
    amp_storage = RolloutStorage("rl", num_envs, 6, sample_obs, (act_dim,), device="cpu")
    common_kwargs = dict(
        num_learning_epochs=2,
        num_mini_batches=2,
        clip_param=0.2,
        gamma=0.99,
        lam=0.95,
        value_loss_coef=1.0,
        entropy_coef=0.01,
        learning_rate=1e-3,
        max_grad_norm=1.0,
        use_clipped_value_loss=True,
        schedule="fixed",
        desired_kl=0.01,
        device="cpu",
    )
    ppo = PPO(actor=ppo_actor, critic=ppo_critic, storage=ppo_storage, **common_kwargs)
    prior_cfg = asdict(
        MotionPriorCfg(
            dataset=str(dataset_path),
            prior_mode="conditional_v1",
            weight=weight,
            fall_penalty=0.0,
            terminal_value_bootstrap=False,
            terrain_level_scaling=False,
            updates_per_iteration=4,
            batch_size=32,
            warmup_updates=1,
            trunk_weight_decay=1e-3,
            head_weight_decay=1e-1,
            yaw_tolerance=0.25,
            mirror_discriminator_batches=mirror_batches,
            seed=42,
        )
    )
    amp = MotionPriorPPO(actor=amp_actor, critic=amp_critic, storage=amp_storage, motion_prior_cfg=prior_cfg, **common_kwargs)
    return ppo, amp, num_envs, obs_dim


def test_zero_weight_conditional_amp_matches_ppo_training_objective(tmp_path):
    """weight=0 conditional AMP must match vanilla PPO on storage rewards, returns, advantages, losses & weights."""
    cfg = task_config(Experiment(robot="g1", recipe="baseline", stage="flat"))
    spec = MotionFeatureSpec(cfg.joint_names, DEFAULT_STATE_LINK_NAMES)
    path = _make_synthetic_v3_dataset(tmp_path / "cond.npz", spec)
    ppo, amp, num_envs, obs_dim = _build_pair_of_algorithms(path, weight=0.0, mirror_batches=True)

    disc_before = [p.detach().clone() for p in amp.discriminator.parameters()]
    rng = torch.Generator().manual_seed(77)
    d = spec.dim

    for step in range(6):
        obs = TensorDict(
            {
                "actor": torch.randn(num_envs, obs_dim, generator=rng),
                "critic": torch.randn(num_envs, obs_dim, generator=rng),
            },
            batch_size=[num_envs],
        )
        # Keep identical action sampling by fixing RNG state before each act()
        st = torch.get_rng_state()
        act_ppo = ppo.act(obs)
        torch.set_rng_state(st)
        act_amp = amp.act(obs)
        torch.testing.assert_close(act_amp, act_ppo, atol=0.0, rtol=0.0)

        rewards = torch.randn(num_envs, generator=rng)
        dones = torch.zeros(num_envs, dtype=torch.bool)
        time_outs = torch.zeros(num_envs, dtype=torch.bool)
        if step == 2:
            dones[0] = True  # terminated
            dones[1] = True
            time_outs[1] = True  # timeout
        if step == 5:
            dones[3] = True
            time_outs[3] = True

        extras_ppo = {"time_outs": time_outs.clone()}
        extras_amp = {
            "time_outs": time_outs.clone(),
            "motion_pair": torch.randn(num_envs, 2 * d, generator=rng),
            "transition_state": {
                "command": torch.tensor([[0.0, 0.0, 0.3]] * num_envs, dtype=torch.float32),
                "base_linear_velocity_body": torch.zeros(num_envs, 3),
                "base_angular_velocity_body": torch.tensor([[0.0, 0.0, 0.25]] * num_envs, dtype=torch.float32),
                "pre_stop_command": torch.zeros(num_envs, 3),
                "stop_time": torch.zeros(num_envs),
                "terrain_level": torch.zeros(num_envs, dtype=torch.long),
            },
        }
        ppo.process_env_step(obs, rewards.clone(), dones.clone(), extras_ppo)
        amp.process_env_step(obs, rewards.clone(), dones.clone(), extras_amp)

    torch.testing.assert_close(amp.storage.rewards, ppo.storage.rewards, atol=0.0, rtol=0.0)
    torch.testing.assert_close(amp.storage.dones, ppo.storage.dones, atol=0.0, rtol=0.0)
    torch.testing.assert_close(amp.storage.values, ppo.storage.values, atol=0.0, rtol=0.0)

    last_obs = TensorDict(
        {"actor": torch.randn(num_envs, obs_dim, generator=rng), "critic": torch.randn(num_envs, obs_dim, generator=rng)},
        batch_size=[num_envs],
    )
    ppo.compute_returns(last_obs)
    amp.compute_returns(last_obs)
    torch.testing.assert_close(amp.storage.returns, ppo.storage.returns, atol=1e-7, rtol=0.0)
    torch.testing.assert_close(amp.storage.advantages, ppo.storage.advantages, atol=1e-7, rtol=0.0)

    st = torch.get_rng_state()
    losses_ppo = ppo.update()
    torch.set_rng_state(st)
    losses_amp = amp.update()

    assert losses_amp["amp"] == 0.0 and losses_amp["amp_reward"] == 0.0
    assert amp.replay_size == 0
    for key in ("value", "surrogate", "entropy"):
        assert losses_amp[key] == pytest.approx(losses_ppo[key], abs=1e-6)
    for p_a, p_p in zip(amp.actor.parameters(), ppo.actor.parameters(), strict=True):
        torch.testing.assert_close(p_a, p_p, atol=1e-6, rtol=1e-6)
    for p_a, p_p in zip(amp.critic.parameters(), ppo.critic.parameters(), strict=True):
        torch.testing.assert_close(p_a, p_p, atol=1e-6, rtol=1e-6)
    for p_after, p_before in zip(amp.discriminator.parameters(), disc_before, strict=True):
        torch.testing.assert_close(p_after, p_before, atol=0.0, rtol=0.0)


def test_conditional_amp_gating_braking_symmetry_and_resume(tmp_path):
    cfg = task_config(Experiment(robot="g1", recipe="baseline", stage="flat"))
    spec = MotionFeatureSpec(cfg.joint_names, DEFAULT_STATE_LINK_NAMES)
    path = _make_synthetic_v3_dataset(tmp_path / "cond.npz", spec)
    _, amp, num_envs, obs_dim = _build_pair_of_algorithms(path, weight=1.5, mirror_batches=True)

    # Verify optimizer parameter groups (trunk_weight_decay=1e-3, head_weight_decay=1e-1)
    assert len(amp.disc_optimizer.param_groups) == 2
    assert amp.disc_optimizer.param_groups[0]["weight_decay"] == pytest.approx(1e-3)
    assert amp.disc_optimizer.param_groups[1]["weight_decay"] == pytest.approx(1e-1)

    amp.update_count = 10  # Past warmup_updates=1 so ramp == 1.0
    rng = torch.Generator().manual_seed(99)
    d = spec.dim
    obs = TensorDict(
        {"actor": torch.randn(num_envs, obs_dim, generator=rng), "critic": torch.randn(num_envs, obs_dim, generator=rng)},
        batch_size=[num_envs],
    )

    # Env layout (8 envs):
    # 0: turn +0.3, alive, supported -> gets style & enters replay
    # 1: turn -0.6, alive, supported -> gets style & enters replay
    # 2: unsupported backward -1.8, alive -> ZERO style & SKIPPED from replay
    # 3: turn +0.3, DONE (terminated) -> ZERO style & SKIPPED from replay
    # 4: walk 0.6->0 braking (stop_time=0.2, actual vx=0.22) -> mode=walk, match_cmd=(0.22,0,0), supported!
    # 5: run 1.5->0 braking decelerated to vx=0.7 -> mode=run, match_cmd=(0.7,0,0), unsupported -> ZERO style & SKIPPED
    # 6: stand, alive -> supported
    # 7: curve (0.6, 0, -0.4), alive -> supported
    commands = torch.tensor([
        [0.0, 0.0, 0.3],
        [0.0, 0.0, -0.6],
        [-1.8, 0.0, 0.0],
        [0.0, 0.0, 0.3],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.6, 0.0, -0.4],
    ], dtype=torch.float32)
    pre_stop = torch.tensor([
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.6, 0.0, 0.0],
        [1.5, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
    ], dtype=torch.float32)
    stop_time = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.2, 0.2, 0.0, 0.0], dtype=torch.float32)
    actual_lin = torch.tensor([
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [-1.7, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.22, 0.0, 0.0],
        [0.70, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.6, 0.0, 0.0],
    ], dtype=torch.float32)
    actual_ang = torch.tensor([
        [0.0, 0.0, 0.3],
        [0.0, 0.0, -0.6],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.3],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, -0.4],
    ], dtype=torch.float32)
    dones = torch.tensor([False, False, False, True, False, False, False, False], dtype=torch.bool)

    for step in range(6):
        amp.act(obs)
        # Seed discriminator output around 0.5 -> style > 0
        pair = torch.randn(num_envs, 2 * d, generator=rng) * 0.1
        extras = {
            "time_outs": torch.zeros(num_envs, dtype=torch.bool),
            "motion_pair": pair,
            "transition_state": {
                "command": commands,
                "pre_stop_command": pre_stop,
                "stop_time": stop_time,
                "base_linear_velocity_body": actual_lin,
                "base_angular_velocity_body": actual_ang,
                "terrain_level": torch.zeros(num_envs, dtype=torch.long),
            },
        }
        amp.process_env_step(obs, torch.zeros(num_envs), dones, extras)
        if step == 0:
            stored_rew = amp.storage.rewards[0].squeeze(-1)
            # Unsupported (2), terminated (3), decelerated run (5) must get strictly 0.0 addition
            assert float(stored_rew[2]) == 0.0
            assert float(stored_rew[3]) == 0.0
            assert float(stored_rew[5]) == 0.0
            # Supported alive envs (0, 1, 4, 6, 7) must enter replay (5 per step)
            assert amp.replay_size == 5
            # Verify braking env 4 stored match_cmd=(0.22, 0, 0) instead of cruising 0.6
            torch.testing.assert_close(amp.replay_command[2], torch.tensor([0.22, 0.0, 0.0]), atol=1e-6, rtol=0.0)
            assert int(amp.replay_gait[2]) == CONDITIONAL_AMP_MODE_TO_ID["walk"]

    amp.compute_returns(obs)
    losses = amp.update()
    assert losses["amp"] > 0.0
    assert losses["AMP/braking_hold_frac"] == pytest.approx(2.0 / 8.0)
    assert losses["AMP/supported_frac/turn"] == pytest.approx(1.0)
    assert losses["AMP/supported_frac/run"] == pytest.approx(0.0)
    assert "AMP/disc_mirror_score_diff" in losses

    # Compare discriminator symmetry on asymmetric turn replay:
    # mirror_discriminator_batches=True vs False (P2 paired score-difference test).
    _, amp_nomir, _, _ = _build_pair_of_algorithms(path, weight=1.5, mirror_batches=False)
    amp_nomir.update_count = 10
    mirror_spec = amp._motion_mirror
    asym_cmd = torch.tensor([[0.0, 0.0, 0.3]] * num_envs, dtype=torch.float32)  # Only +turn in fake replay!
    turn_ids = torch.where(amp.reference.labels == CONDITIONAL_AMP_MODE_TO_ID["turn"])[0]
    for _ in range(16):
        for _step in range(6):
            amp.act(obs)
            amp_nomir.act(obs)
            fake_pair = torch.randn(num_envs, 2 * d, generator=rng) * 0.25 + 0.15
            ext = {
                "time_outs": torch.zeros(num_envs, dtype=torch.bool),
                "motion_pair": fake_pair,
                "transition_state": {
                    "command": asym_cmd,
                    "pre_stop_command": torch.zeros(num_envs, 3),
                    "stop_time": torch.zeros(num_envs),
                    "base_linear_velocity_body": torch.zeros(num_envs, 3),
                    "base_angular_velocity_body": torch.tensor([[0.0, 0.0, 0.3]] * num_envs, dtype=torch.float32),
                    "terrain_level": torch.zeros(num_envs, dtype=torch.long),
                },
            }
            amp.process_env_step(obs, torch.zeros(num_envs), torch.zeros(num_envs, dtype=torch.bool), ext)
            amp_nomir.process_env_step(obs, torch.zeros(num_envs), torch.zeros(num_envs, dtype=torch.bool), ext)
        amp.compute_returns(obs)
        amp_nomir.compute_returns(obs)
        losses = amp.update()
        amp_nomir.update()

    with torch.no_grad():
        test_pairs = amp.reference.pairs[turn_ids[:64]]
        test_modes = amp.reference.labels[turn_ids[:64]]
        mir_pairs = mirror_spec.mirror_pair(test_pairs)
        s_orig = amp.discriminator(amp._conditional_disc_input(test_pairs, test_modes)).squeeze(-1)
        s_mir = amp.discriminator(amp._conditional_disc_input(mir_pairs, test_modes)).squeeze(-1)
        paired_diff_mir = float((s_orig - s_mir).abs().mean())

        sn_orig = amp_nomir.discriminator(amp_nomir._conditional_disc_input(test_pairs, test_modes)).squeeze(-1)
        sn_mir = amp_nomir.discriminator(amp_nomir._conditional_disc_input(mir_pairs, test_modes)).squeeze(-1)
        paired_diff_nomir = float((sn_orig - sn_mir).abs().mean())
        assert paired_diff_mir < 0.05, f"expected paired mirror score diff < 0.05, got {paired_diff_mir}"
        assert paired_diff_mir < 0.5 * paired_diff_nomir, (
            f"mirrored discriminator batches ({paired_diff_mir:.4f}) should be substantially more symmetric "
            f"than unmirrored ({paired_diff_nomir:.4f})"
        )

    # Verify save/load checkpoint round-trip restores discriminator, normalizer, replay & RNG
    saved = amp.save()
    _, restored, _, _ = _build_pair_of_algorithms(path, weight=1.5, mirror_batches=True)
    restored.load(saved, None, True)
    torch.testing.assert_close(restored.reference.mean, amp.reference.mean)
    torch.testing.assert_close(restored.reference.std, amp.reference.std)
    assert restored.replay_size == amp.replay_size and restored.update_count == amp.update_count
    draw_a, _ = amp.reference.sample(32)
    draw_b, _ = restored.reference.sample(32)
    torch.testing.assert_close(draw_a, draw_b)


def test_single_frame_motion_pair_cpu_and_zero_drift():
    base_cfg = task_config(Experiment(robot="g1", recipe="baseline", stage="flat"))
    base_cfg.observations.actor_noise = False
    base_cfg.randomize_reset_yaw = False
    base_cfg.spawn_jitter = 0.0

    amp_cfg = deepcopy(base_cfg)
    amp_cfg.capture_transitions = True
    amp_cfg.state_link_names = DEFAULT_STATE_LINK_NAMES

    env_base = make_velocity_env(base_cfg, backend="mujoco-cpu", num_envs=2, seed=23, max_episode_length=4)
    env_amp = make_velocity_env(amp_cfg, backend="mujoco-cpu", num_envs=2, seed=23, max_episode_length=4)
    try:
        assert env_amp.cfg_obj.observations.history_length == 1
        assert env_amp.num_obs == env_base.num_obs
        obs_b, _ = env_base.reset(seed=23)
        obs_a, _ = env_amp.reset(seed=23)
        np.testing.assert_allclose(obs_a["actor"], obs_b["actor"], atol=0.0, rtol=0.0)

        zero = np.zeros((2, env_base.num_actions), dtype=np.float32)
        st_b1 = env_base.step(zero)
        st_a1 = env_amp.step(zero)
        assert "motion_pair" in st_a1.info
        pair1 = st_a1.info["motion_pair"].clone()
        assert pair1.shape == (2, 158)
        np.testing.assert_allclose(st_a1.obs["actor"], st_b1.obs["actor"], atol=0.0, rtol=0.0)
        np.testing.assert_allclose(st_a1.reward, st_b1.reward, atol=0.0, rtol=0.0)

        st_a2 = env_amp.step(zero)
        pair2 = st_a2.info["motion_pair"].clone()
        assert torch.isfinite(pair1).all() and torch.isfinite(pair2).all()
        torch.testing.assert_close(pair1[:, 79:], pair2[:, :79], atol=1e-5, rtol=1e-5)

        # Partial reset isolates env 1
        env1_before = env_amp.state.obs["actor"][1].copy()
        env_amp.reset(np.array([0]))
        np.testing.assert_allclose(env_amp.state.obs["actor"][1], env1_before, atol=0.0, rtol=0.0)
    finally:
        env_base.close()
        env_amp.close()


def test_single_frame_motion_pair_warp_and_zero_drift():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for Warp single-frame motion_pair test")
    base_cfg = task_config(Experiment(robot="g1", recipe="baseline", stage="flat"))
    base_cfg.observations.actor_noise = False
    base_cfg.randomize_reset_yaw = False
    base_cfg.spawn_jitter = 0.0

    amp_cfg = deepcopy(base_cfg)
    amp_cfg.capture_transitions = True
    amp_cfg.state_link_names = DEFAULT_STATE_LINK_NAMES

    env_base = make_velocity_env(base_cfg, backend="mujoco-warp", num_envs=2, device="cuda:0", seed=29, max_episode_length=4)
    env_amp = make_velocity_env(amp_cfg, backend="mujoco-warp", num_envs=2, device="cuda:0", seed=29, max_episode_length=4)
    try:
        assert env_amp.cfg_obj.observations.history_length == 1
        assert env_amp.num_obs == env_base.num_obs
        obs_b, _ = env_base.reset(seed=29)
        obs_a, _ = env_amp.reset(seed=29)
        torch.testing.assert_close(obs_a["actor"], obs_b["actor"], atol=0.0, rtol=0.0)

        zero = torch.zeros((2, env_base.num_actions), device="cuda:0")
        st_b1 = env_base.step(zero)
        st_a1 = env_amp.step(zero)
        assert "motion_pair" in st_a1.info
        pair1 = st_a1.info["motion_pair"].clone()
        assert pair1.shape == (2, 158) and pair1.device.type == "cuda"
        torch.testing.assert_close(st_a1.obs["actor"], st_b1.obs["actor"], atol=0.0, rtol=0.0)
        torch.testing.assert_close(st_a1.reward, st_b1.reward, atol=0.0, rtol=0.0)

        st_a2 = env_amp.step(zero)
        pair2 = st_a2.info["motion_pair"].clone()
        torch.testing.assert_close(pair1[:, 79:], pair2[:, :79], atol=1e-5, rtol=1e-5)

        env1_before = env_amp.state.obs["actor"][1].clone()
        env_amp.reset(torch.tensor([0], dtype=torch.long, device="cuda:0"))
        torch.testing.assert_close(env_amp.state.obs["actor"][1], env1_before, atol=0.0, rtol=0.0)
    finally:
        env_base.close()
        env_amp.close()


def test_training_signature_and_task_validation():
    exp = RunConfig(recipe="baseline", stage="flat", seed=42, num_envs=2, iterations=1)
    cfg = task_config(Experiment(robot="g1", recipe="baseline", stage="flat"))
    agent_base = agent_config(exp, experiment_name=cfg.name)

    # Conditional AMP agent on baseline recipe requires capture_transitions + state_link_names
    agent_cond = deepcopy(agent_base)
    agent_cond["algorithm"].update(
        class_name="gobot.rl.locomotion.amp:MotionPriorPPO",
        motion_prior_cfg=asdict(MotionPriorCfg(
            dataset="/tmp/dummy.npz",
            prior_mode="conditional_v1",
            weight=1.5,
            fall_penalty=0.0,
            terminal_value_bootstrap=False,
            terrain_level_scaling=False,
        )),
    )
    with pytest.raises(ValueError, match="capture_transitions"):
        validate_task_config(exp, cfg, agent_cond)

    cfg_cap = deepcopy(cfg)
    cfg_cap.capture_transitions = True
    with pytest.raises(ValueError, match="state_link_names"):
        validate_task_config(exp, cfg_cap, agent_cond)

    cfg_cap.state_link_names = DEFAULT_STATE_LINK_NAMES
    validate_task_config(exp, cfg_cap, agent_cond)

    # Signature reflects terminal_value_bootstrap accurately
    sig_cond = _build_training_signature_data(exp, cfg_cap, agent_cond, backend="mujoco-warp", use_amp=True)
    assert sig_cond["timeout_bootstrap"] == "rollout_value"

    # Legacy AMP signature omits newly added default fields
    exp_legacy = RunConfig(recipe="amp", stage="flat", motion_dataset="/tmp/dummy.npz", seed=42, num_envs=2, iterations=1)
    agent_legacy = agent_config(exp_legacy, experiment_name=cfg.name)
    sig_legacy = _build_training_signature_data(exp_legacy, cfg_cap, agent_legacy, backend="mujoco-warp", use_amp=True)
    assert sig_legacy["timeout_bootstrap"] == "terminal_value"
    assert "prior_mode" not in sig_legacy["agent"]["algorithm"]["motion_prior_cfg"]
    assert _training_signature_hash(sig_cond) != _training_signature_hash(sig_legacy)
