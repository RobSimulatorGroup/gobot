"""State and checkpoint contracts exercised with real velocity environments."""
from copy import deepcopy
import os

import numpy as np
import pytest
import torch

from gobot.rl.locomotion import make_velocity_env
from gobot.rl.locomotion.command import VelocityCommandStage
from gobot.rl.locomotion.presets import Experiment, task_config

BACKENDS = ['mujoco-cpu', pytest.param('mujoco-warp', marks=pytest.mark.skipif(
    os.environ.get('GOBOT_RUN_LOCOMOTION_NUMERICS_GPU_TEST') != '1', reason='requires CUDA'))]


def array(value):
    return value.detach().cpu().numpy().copy() if isinstance(value, torch.Tensor) else np.asarray(value).copy()


def config(stage='rough'):
    cfg = task_config(Experiment(robot='g1', stage=stage))
    cfg.domain_randomization.enabled = cfg.push_enabled = False
    cfg.command.source = 'external'
    cfg.spawn_jitter = 0.
    cfg.randomize_reset_yaw = False
    return cfg


@pytest.mark.parametrize('backend', BACKENDS)
def test_resume_preserves_curriculum_and_replays_fresh_episodes(backend):
    cfg = config()
    cfg.run_command_curriculum = (
        VelocityCommandStage(step=0, run_velocity_x=(1., 2.)),
        VelocityCommandStage(step=100, run_velocity_x=(2., 3.)),
    )
    env = make_velocity_env(cfg, backend=backend, num_envs=2, seed=11, collect_step_extras=False)
    try:
        env.set_command((.5, 0., 0.))
        env.profile_step_counter = 123
        env.set_training_progress(150000)
        env.set_terrain_assignments([3, 4], [0, 0], fixed=False)
        saved = deepcopy(env.training_state_dict())
        env.profile_step_counter = 0
        env.set_training_progress(0)
        assert cfg.command.run_velocity_x == (1., 2.)
        result = env.load_training_state_dict(saved)
        assert env.profile_step_counter == 123
        assert cfg.command.run_velocity_x == (2., 3.)
        np.testing.assert_array_equal(array(env.terrain_assignments[0]), [3, 4])
        assert result['terrain_curriculum'] == 'exact'
        assert env.common_step_counter == 150000
        np.testing.assert_array_equal(array(env.episode_length_buf), 0)
        observation = array(env.get_observations()['actor'])
        env.step(np.zeros((2, env.num_actions), dtype=np.float32))
        env.load_training_state_dict(saved)
        np.testing.assert_array_equal(array(env.terrain_assignments[0]), [3, 4])
        np.testing.assert_allclose(array(env.get_observations()['actor']), observation, atol=1e-6)
        for version in (0, 1, 2):
            with pytest.raises(RuntimeError, match='checkpoint version'):
                env.load_training_state_dict({**saved, 'version': version})
    finally:
        env.close()


@pytest.mark.parametrize('backend', BACKENDS)
def test_timeout_diagnostics_keep_transition_and_reset_clears_targets(backend):
    cfg = config('flat')
    cfg.capture_transitions = True
    cfg.observations.actor_noise = False
    env = make_velocity_env(cfg, backend=backend, num_envs=2, seed=11,
                            max_episode_length=2, collect_step_extras=False)
    try:
        env.set_command((.5, 0., 0.))
        for _ in range(2):
            result = env.step(np.full((2, env.num_actions), .1, dtype=np.float32))
        assert array(result.truncated).all() and not array(result.terminated).any()
        final = result.info['final_observation']
        physical = result.info['transition_state']
        expected = array(physical['base_linear_velocity_body']) + np.cross(
            array(physical['base_angular_velocity_body']), [.04525, 0., -.08339])
        np.testing.assert_allclose(array(final['actor'])[:, :3], expected, atol=2e-5)
        np.testing.assert_allclose(array(final['actor'])[:, 9:38],
                                   array(physical['joint_position']) - env.default_joint_pos, atol=1e-6)
        np.testing.assert_allclose(array(result.obs['actor'])[:, :6], 0., atol=1e-6)
        assert not np.allclose(array(final['critic']), array(result.obs['critic']))
        if backend == 'mujoco-warp':
            targets = array(env.provider.arrays['ctrl'])[:, env._layout.actuator_ids]
            np.testing.assert_allclose(targets, np.zeros_like(targets))
    finally:
        env.close()


@pytest.mark.skipif(os.environ.get('GOBOT_RUN_LOCOMOTION_NUMERICS_GPU_TEST') != '1', reason='requires CUDA')
def test_environment_reset_shares_policy_rng_like_mjlab():
    env = make_velocity_env(config('flat'), backend='mujoco-warp', num_envs=2,
                            seed=11, collect_step_extras=False)
    try:
        torch.cuda.manual_seed(791)
        before = torch.cuda.get_rng_state().clone()
        env.reset(seed=53)
        assert not torch.equal(torch.cuda.get_rng_state(), before)
        after = torch.cuda.get_rng_state().clone()
        env.reset(seed=53)
        assert torch.equal(torch.cuda.get_rng_state(), after)
    finally:
        env.close()


@pytest.mark.parametrize('backend', BACKENDS)
def test_partial_reset_preserves_unselected_world_observations_and_state(backend):
    cfg = config('flat')
    cfg.capture_transitions = True
    assert cfg.observations.actor_noise
    env = make_velocity_env(cfg, backend=backend, num_envs=2, seed=41, collect_step_extras=False)
    try:
        env.set_command((.5, 0., 0.))
        env.step(np.full((2, env.num_actions), .1, dtype=np.float32))
        observations = {key: array(value)[1] for key, value in env.get_observations().items()}
        state = {key: array(value)[1] for key, value in env.locomotion_state().items()}
        steps = array(env.episode_length_buf)
        returned, _ = env.reset([0])
        assert returned['actor'].shape[0] == 1
        assert array(env.episode_length_buf).tolist() == [0, int(steps[1])]
        for key, expected in observations.items():
            np.testing.assert_array_equal(array(env.get_observations()[key])[1], expected, err_msg=key)
        for key, expected in state.items():
            np.testing.assert_allclose(array(env.locomotion_state()[key])[1], expected, atol=1e-6, err_msg=key)
    finally:
        env.close()


@pytest.mark.parametrize('robot', ['go1', 'g1'])
def test_real_timeout_uses_unmodified_rsl_ppo_bootstrap(robot):
    from gobot.rl import RslRlVecEnvWrapper
    from gobot.rl.training.distributed import DistributedTraining
    from gobot.rl.locomotion.training import agent_config, build_algorithm

    experiment = Experiment(robot=robot, stage='flat', num_envs=2)
    cfg = task_config(experiment)
    cfg.domain_randomization.enabled = cfg.observations.actor_noise = cfg.push_enabled = False
    cfg.command.source = 'external'
    cfg.spawn_jitter = 0.
    cfg.randomize_reset_yaw = False
    env = make_velocity_env(cfg, backend='mujoco-cpu', num_envs=2, seed=11,
                            max_episode_length=1, collect_step_extras=False)
    wrapper = RslRlVecEnvWrapper(env, device='cpu')
    try:
        env.set_command((.5, 0., 0.))
        config = agent_config(experiment)
        config['actor']['hidden_dims'] = config['critic']['hidden_dims'] = [16, 8]
        config['num_steps_per_env'] = 1
        torch.manual_seed(31)
        algorithm = build_algorithm(wrapper, config, 'cpu', DistributedTraining('cpu'))
        with torch.inference_mode():
            action = algorithm.act(wrapper.get_observations())
            previous_value = algorithm.transition.values.squeeze(-1).clone()
            observation, reward, done, extras = wrapper.step(action)
            assert done.all() and extras['time_outs'].all()
            reset_value = algorithm.critic(observation).squeeze(-1)
            expected = reward + algorithm.gamma * previous_value
            algorithm.process_env_step(observation, reward, done, extras)
        torch.testing.assert_close(algorithm.storage.rewards[0, :, 0], expected)
        assert not torch.allclose(previous_value, reset_value)
    finally:
        wrapper.close()


@pytest.mark.skipif(os.environ.get('GOBOT_RUN_LOCOMOTION_NUMERICS_GPU_TEST') != '1', reason='requires CUDA')
def test_cpu_warp_agree_through_landing_with_current_contact_observations():
    traces = []
    for backend in ('mujoco-cpu', 'mujoco-warp'):
        cfg = config('flat')
        cfg.capture_transitions = True
        cfg.observations.actor_noise = False
        cfg.reset_z_range = (.03, .03)
        env = make_velocity_env(cfg, backend=backend, num_envs=2, seed=19, collect_step_extras=False)
        try:
            env.set_terrain_assignments([0, 0], [0, 0], fixed=True)
            env.reset(seed=19)
            env.set_command((.5, 0., 0.))
            trace = []
            for step in range(32):
                action = np.zeros((2, env.num_actions), dtype=np.float32)
                action[:, 0] = .1 * np.sin(step * .2)
                result = env.step(action)
                assert not array(result.terminated).any() and not array(result.truncated).any()
                state = result.info['transition_state']
                trace.append({**{key: array(state[key]) for key in (
                    'base_position', 'joint_position', 'joint_velocity', 'foot_contact', 'foot_force')},
                    'actor': array(result.info['final_observation']['actor']),
                    'critic': array(result.info['final_observation']['critic']),
                    'reward': array(result.reward)})
            traces.append(trace)
        finally:
            env.close()
    contact = np.stack([frame['foot_contact'] for frame in traces[0]])
    assert (contact == 0).any() and (contact > 0).any(), 'the regression must include the landing boundary'
    for cpu, gpu in zip(*traces, strict=True):
        np.testing.assert_array_equal(cpu['foot_contact'], gpu['foot_contact'])
        for key in ('base_position', 'joint_position', 'joint_velocity', 'actor'):
            np.testing.assert_allclose(cpu[key], gpu[key], atol=2e-3, rtol=5e-3, err_msg=key)
        # Contact impulses differ slightly between native and Warp solvers.
        np.testing.assert_allclose(cpu['foot_force'], gpu['foot_force'], atol=.03, rtol=5e-3)
        np.testing.assert_allclose(cpu['critic'], gpu['critic'], atol=.02, rtol=5e-3)
        np.testing.assert_allclose(cpu['reward'], gpu['reward'], atol=1e-4, rtol=5e-3)


def test_non_amp_resume_accepts_legacy_signatures_and_rejects_behavior_changes(tmp_path):
    from dataclasses import replace
    import hashlib
    import json
    from gobot.rl.locomotion.training import _canonical_task_identity, agent_config, run

    base_exp = Experiment(robot='go1', recipe='baseline', stage='flat',
                          iterations=1, num_envs=2, hours=.1, save_interval=1)
    base_task = task_config(base_exp)
    base_agent = agent_config(base_exp, experiment_name=base_task.name)
    base_agent['num_steps_per_env'] = 4

    initial_dir = tmp_path / 'initial'
    run(base_exp, initial_dir, task_cfg=base_task, agent_cfg=base_agent,
        backend='mujoco-cpu', device='cpu', no_eval=True)
    checkpoint_path = initial_dir / 'model_final.pt'
    original = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    current_signature = original['infos']['training_signature']

    def legacy_signature_for(exp):
        task_identity = _canonical_task_identity(base_task)
        semantic = exp.metadata()
        for name in ('num_envs', 'iterations', 'hours', 'budget_hours', 'save_interval',
                     'eval_interval', 'eval_envs', 'eval_steps', 'eval_seed'):
            semantic.pop(name, None)
        if semantic.get('minimum_action_std') is None:
            semantic.pop('minimum_action_std', None)
        if semantic.get('maximum_action_std_schedule') is None:
            semantic.pop('maximum_action_std_schedule', None)
        if semantic.get('action_std_bounds_start_iteration') == 0:
            semantic.pop('action_std_bounds_start_iteration', None)
        if semantic.get('use_symmetry_augmentation') is False:
            semantic.pop('use_symmetry_augmentation', None)
        if semantic.get('symmetry_mirror_loss_coeff') == 0.0:
            semantic.pop('symmetry_mirror_loss_coeff', None)
        legacy_data = {
            'experiment': semantic, 'task': task_identity,
            'backend': 'mujoco-cpu', 'agent': base_agent, 'contact_timing': 'physics_dt',
            'transition_observation_noise': False, 'sampling': 'numpy',
            'state_timing': 'mjlab_pre_forward_rewards', 'reward_numerics': 'weighted_nonfinite_to_zero',
            'timeout_bootstrap': 'rollout_value', 'reset_actuator_targets': 'zero',
            'terrain_sha256': None,
        }
        return hashlib.sha256(json.dumps(legacy_data, sort_keys=True, default=str).encode()).hexdigest()

    for tag, legacy_dataset in (
        ('legacy_json_path', 'examples/g1_velocity/assets/motions/locomotion.npz'),
        ('legacy_none', None),
    ):
        legacy_exp = replace(base_exp, motion_dataset=legacy_dataset)
        legacy_sig = legacy_signature_for(legacy_exp)
        assert legacy_sig != current_signature
        legacy_payload = deepcopy(original)
        legacy_payload['infos']['experiment'] = legacy_exp.metadata()
        legacy_payload['infos']['training_signature'] = legacy_sig
        legacy_ckpt = tmp_path / f'{tag}.pt'
        torch.save(legacy_payload, legacy_ckpt)

        resumed_dir = tmp_path / f'resumed_{tag}'
        run(base_exp, resumed_dir, task_cfg=base_task, agent_cfg=base_agent,
            backend='mujoco-cpu', device='cpu', resume=legacy_ckpt, no_eval=True)
        restored = torch.load(resumed_dir / 'model_final.pt', map_location='cpu', weights_only=False)
        assert restored['iter'] == original['iter'] + 1

        # Changing real training behavior must still be rejected.
        changed_exp = replace(base_exp, learning_rate=2.e-4)
        changed_agent = deepcopy(base_agent)
        changed_agent['algorithm']['learning_rate'] = 2.e-4
        with pytest.raises(ValueError, match='resume configuration signature changed'):
            run(changed_exp, tmp_path / f'reject_lr_{tag}', task_cfg=base_task, agent_cfg=changed_agent,
                backend='mujoco-cpu', device='cpu', resume=legacy_ckpt, no_eval=True)

        changed_task = deepcopy(base_task)
        changed_task.rewards.foot_slip = base_task.rewards.foot_slip - 0.25
        with pytest.raises(ValueError, match='resume configuration signature changed'):
            run(base_exp, tmp_path / f'reject_reward_{tag}', task_cfg=changed_task, agent_cfg=base_agent,
                backend='mujoco-cpu', device='cpu', resume=legacy_ckpt, no_eval=True)


def test_frozen_910f09b_signatures_and_checkpoint_resume(tmp_path):
    """Independent commit-910f09b signature fixture must keep old Go1/G1 recipes resumable."""
    from dataclasses import replace
    import json
    from pathlib import Path
    from gobot.rl.locomotion.training import (
        _build_training_signature_data,
        _matches_resume_signature,
        _training_signature_hash,
        agent_config,
        run,
    )

    fixture_path = Path(__file__).parent / 'fixtures' / 'locomotion_signatures_910f09b.json'
    fixture = json.loads(fixture_path.read_text(encoding='utf-8'))
    assert fixture['commit'] == '910f09b'
    signatures = fixture['signatures']

    for key, entry in signatures.items():
        assert _training_signature_hash(entry['signature_data']) == entry['signature'], key

    # Verify Warp signature compatibility without requiring CUDA in CPU CTest.
    for robot in ('go1', 'g1'):
        entry = signatures[f'{robot}_flat_mujoco-warp']
        exp = Experiment(robot=robot, recipe='baseline', stage='flat',
                         iterations=1, num_envs=2, hours=.1, save_interval=1)
        cfg = task_config(exp)
        agent = agent_config(exp, experiment_name=cfg.name)
        agent['num_steps_per_env'] = 4
        live_data = _build_training_signature_data(
            exp, cfg, agent, backend='mujoco-warp', use_amp=False, terrain_sha256=None)
        live_sig = _training_signature_hash(live_data)
        saved_info = {'training_signature': entry['signature'], 'experiment': entry['signature_data']['experiment']}
        assert _matches_resume_signature(saved_info, live_sig, live_data, use_amp=False, exp=exp), robot

    # Verify end-to-end resume of a checkpoint stamped with the hardcoded 910f09b signature.
    for robot in ('go1', 'g1'):
        entry = signatures[f'{robot}_flat_mujoco-cpu']
        exp = Experiment(robot=robot, recipe='baseline', stage='flat',
                         iterations=1, num_envs=2, hours=.1, save_interval=1)
        cfg = task_config(exp)
        agent = agent_config(exp, experiment_name=cfg.name)
        agent['num_steps_per_env'] = 4

        initial_dir = tmp_path / f'{robot}_initial'
        run(exp, initial_dir, task_cfg=cfg, agent_cfg=agent,
            backend='mujoco-cpu', device='cpu', no_eval=True)
        original = torch.load(initial_dir / 'model_final.pt', map_location='cpu', weights_only=False)

        frozen_payload = deepcopy(original)
        frozen_payload['infos']['training_signature'] = entry['signature']
        frozen_payload['infos']['experiment'] = deepcopy(entry['signature_data']['experiment'])
        frozen_ckpt = tmp_path / f'{robot}_910f09b.pt'
        torch.save(frozen_payload, frozen_ckpt)

        resumed_dir = tmp_path / f'{robot}_resumed'
        run(exp, resumed_dir, task_cfg=cfg, agent_cfg=agent,
            backend='mujoco-cpu', device='cpu', resume=frozen_ckpt, no_eval=True)
        restored = torch.load(resumed_dir / 'model_final.pt', map_location='cpu', weights_only=False)
        assert restored['iter'] == original['iter'] + 1

        changed_exp = replace(exp, learning_rate=2.e-4)
        changed_agent = deepcopy(agent)
        changed_agent['algorithm']['learning_rate'] = 2.e-4
        with pytest.raises(ValueError, match='resume configuration signature changed'):
            run(changed_exp, tmp_path / f'{robot}_reject_lr', task_cfg=cfg, agent_cfg=changed_agent,
                backend='mujoco-cpu', device='cpu', resume=frozen_ckpt, no_eval=True)

        changed_task = deepcopy(cfg)
        changed_task.rewards.foot_slip = cfg.rewards.foot_slip - 0.25
        with pytest.raises(ValueError, match='resume configuration signature changed'):
            run(exp, tmp_path / f'{robot}_reject_reward', task_cfg=changed_task, agent_cfg=agent,
                backend='mujoco-cpu', device='cpu', resume=frozen_ckpt, no_eval=True)

        low_speed_task = deepcopy(cfg)
        low_speed_task.rewards.track_velocity_low_speed = 2.5
        low_speed_data = _build_training_signature_data(
            exp, low_speed_task, agent, backend='mujoco-cpu', use_amp=False, terrain_sha256=None)
        low_speed_sig = _training_signature_hash(low_speed_data)
        saved_info = {'training_signature': entry['signature'], 'experiment': entry['signature_data']['experiment']}
        assert not _matches_resume_signature(saved_info, low_speed_sig, low_speed_data, use_amp=False, exp=exp)

        gate_task = deepcopy(cfg)
        gate_task.rewards.stepping_gate_time = 0.50
        gate_data = _build_training_signature_data(
            exp, gate_task, agent, backend='mujoco-cpu', use_amp=False, terrain_sha256=None)
        gate_sig = _training_signature_hash(gate_data)
        assert not _matches_resume_signature(saved_info, gate_sig, gate_data, use_amp=False, exp=exp)

        debounce_task = deepcopy(cfg)
        debounce_task.rewards.stepping_gate_debounce_s = 0.04
        debounce_task.rewards.stepping_gate_debounce_start_step = 120000
        debounce_data = _build_training_signature_data(
            exp, debounce_task, agent, backend='mujoco-cpu', use_amp=False, terrain_sha256=None)
        debounce_sig = _training_signature_hash(debounce_data)
        assert not _matches_resume_signature(saved_info, debounce_sig, debounce_data, use_amp=False, exp=exp)

        anchor_start_task = deepcopy(cfg)
        anchor_start_task.rewards.turn_in_place_anchor = -1.0
        anchor_start_task.rewards.turn_in_place_anchor_saturation = 0.80
        anchor_start_task.rewards.turn_in_place_anchor_start_step = 240000
        anchor_start_data = _build_training_signature_data(
            exp, anchor_start_task, agent, backend='mujoco-cpu', use_amp=False, terrain_sha256=None)
        anchor_start_sig = _training_signature_hash(anchor_start_data)
        assert not _matches_resume_signature(saved_info, anchor_start_sig, anchor_start_data, use_amp=False, exp=exp)

        yaw_std_task = deepcopy(cfg)
        yaw_std_task.rewards.yaw_vel_std = 0.5
        yaw_std_data = _build_training_signature_data(
            exp, yaw_std_task, agent, backend='mujoco-cpu', use_amp=False, terrain_sha256=None)
        yaw_std_sig = _training_signature_hash(yaw_std_data)
        assert not _matches_resume_signature(saved_info, yaw_std_sig, yaw_std_data, use_amp=False, exp=exp)

        std_exp = replace(
            exp,
            minimum_action_std=0.10,
            maximum_action_std_schedule=((5000, 0.65), (6000, 0.20)),
            action_std_bounds_start_iteration=5000,
        )
        std_data = _build_training_signature_data(
            std_exp, cfg, agent, backend='mujoco-cpu', use_amp=False, terrain_sha256=None)
        std_sig = _training_signature_hash(std_data)
        assert not _matches_resume_signature(saved_info, std_sig, std_data, use_amp=False, exp=std_exp)


@pytest.mark.skipif(os.environ.get('GOBOT_RUN_LOCOMOTION_NUMERICS_GPU_TEST') != '1', reason='requires CUDA')
def test_deployable_asymmetric_history_cpu_warp_parity():
    """Blind deployable actor + privileged critic + history must agree across CPU, Warp, and deployment assembler."""
    from gobot.rl.locomotion import VelocityActorObservationAssembler, observation_field_slices

    def _quat_rotate_inv(vectors, quaternions):
        q = np.asarray(quaternions, dtype=np.float32)
        v = np.asarray(vectors, dtype=np.float32)
        q_w = q[..., 0:1]
        q_xyz = -q[..., 1:4]
        t = 2.0 * np.cross(q_xyz, v)
        return v + q_w * t + np.cross(q_xyz, t)

    traces = []
    for backend in ('mujoco-cpu', 'mujoco-warp'):
        cfg = config('flat')
        cfg.capture_transitions = True
        cfg.observations.include_base_lin_vel = False
        cfg.observations.include_height_scan = False
        cfg.observations.critic_include_height_scan = True
        cfg.observations.history_length = 4
        cfg.observations.actor_noise = False
        cfg.command.source = 'external'
        cfg.domain_randomization.enabled = False
        cfg.push_enabled = False
        cfg.terrain_curriculum = False
        cfg.terrain_out_of_bounds = False
        cfg.spawn_jitter = 0.0
        cfg.randomize_reset_yaw = False
        cfg.reset_z_range = (0.03, 0.03)
        cfg.episode_length_s = 0.10  # 5 steps -> triggers timeout terminal frame
        env = make_velocity_env(cfg, backend=backend, num_envs=2, seed=23, collect_step_extras=False)
        try:
            assert env.observation_spec.version == 'gobot_velocity_history_v3'
            assert env.proprio_dim == 6 + 3 * env.num_actions
            assert 'height_scan' not in observation_field_slices(env.observation_spec)
            assert 'base_lin_vel_b' in observation_field_slices(env.critic_observation_spec)
            assert 'height_scan' in observation_field_slices(env.critic_observation_spec)
            assembler = VelocityActorObservationAssembler(
                env.frame_observation_spec,
                default_joint_pos=cfg.default_joint_pos,
                history_length=4,
                height_scan_max_distance=cfg.observations.terrain_scan_max_distance,
                expected_spec=env.observation_spec,
            )

            def _sensors(loco_state, last_action_arr):
                gravity = _quat_rotate_inv(
                    np.broadcast_to(np.array([0.0, 0.0, -1.0], dtype=np.float32), (2, 3)),
                    array(loco_state['base_quaternion']),
                )
                return dict(
                    base_ang_vel_b=array(loco_state['base_angular_velocity_body']),
                    projected_gravity=gravity,
                    joint_pos=array(loco_state['joint_position']),
                    joint_vel=array(loco_state['joint_velocity']),
                    last_action=last_action_arr,
                    command=array(loco_state['command']),
                )

            env.set_terrain_assignments([0, 0], [0, 0], fixed=True)
            env.reset(seed=23)
            env.set_command((0.4, 0.0, 0.15))
            init_obs = array(env.get_observations()['actor'])
            init_deploy = assembler.assemble(
                **_sensors(env.locomotion_state(), np.zeros((2, env.num_actions), dtype=np.float32))
            )
            np.testing.assert_allclose(init_deploy, init_obs, atol=1e-5, rtol=0.0)

            trace = []
            for step in range(5):
                action = np.zeros((2, env.num_actions), dtype=np.float32)
                action[:, 0] = 0.05 * np.sin(step * 0.4)
                st = env.step(action)
                done = array(st.terminated) | array(st.truncated)
                term_deploy = assembler.assemble_terminal(**_sensors(st.info['transition_state'], action))
                np.testing.assert_allclose(term_deploy, array(st.info['final_observation']['actor']), atol=1e-5, rtol=0.0)
                post_action = np.where(done[:, None], 0.0, action)
                post_deploy = assembler.assemble(**_sensors(env.locomotion_state(), post_action), reset_mask=done)
                np.testing.assert_allclose(post_deploy, array(st.obs['actor']), atol=1e-5, rtol=0.0)
                trace.append({
                    'actor': array(st.obs['actor']),
                    'critic': array(st.obs['critic']),
                    'final_actor': array(st.info['final_observation']['actor']),
                    'final_critic': array(st.info['final_observation']['critic']),
                    'truncated': array(st.truncated),
                })
            traces.append(trace)
        finally:
            env.close()

    for step, (cpu, gpu) in enumerate(zip(*traces, strict=True)):
        np.testing.assert_array_equal(cpu['truncated'], gpu['truncated'])
        np.testing.assert_allclose(cpu['actor'], gpu['actor'], atol=5e-3, rtol=5e-3, err_msg=f'actor@{step}')
        np.testing.assert_allclose(cpu['final_actor'], gpu['final_actor'], atol=5e-3, rtol=5e-3, err_msg=f'final_actor@{step}')
        np.testing.assert_allclose(cpu['critic'], gpu['critic'], atol=3e-2, rtol=5e-3, err_msg=f'critic@{step}')
        np.testing.assert_allclose(cpu['final_critic'], gpu['final_critic'], atol=3e-2, rtol=5e-3, err_msg=f'final_critic@{step}')


def test_action_std_bounds_schedule_distribution_and_training_loop(tmp_path):
    import json
    from rsl_rl.modules import GaussianDistribution
    from gobot.rl.locomotion.presets import Experiment, task_config
    from gobot.rl.locomotion.training import (
        agent_config,
        apply_action_std_bounds,
        resolve_action_std_bounds,
        run,
    )

    with pytest.raises(ValueError, match='minimum_action_std'):
        Experiment(robot='g1', stage='flat', minimum_action_std=0.0)
    with pytest.raises(ValueError, match='strictly increasing'):
        Experiment(robot='g1', stage='flat', maximum_action_std_schedule=((5000, 0.65), (5000, 0.20)))
    with pytest.raises(ValueError, match='>= minimum_action_std'):
        Experiment(
            robot='g1', stage='flat',
            minimum_action_std=0.25,
            maximum_action_std_schedule=((5000, 0.65), (6000, 0.20)),
        )

    exp_sched = Experiment(
        robot='g1', stage='flat',
        minimum_action_std=0.10,
        maximum_action_std_schedule=[[5000, 0.65], [6000, 0.20]],  # list input normalized to tuple
        action_std_bounds_start_iteration=5000,
    )
    assert exp_sched.maximum_action_std_schedule == ((5000, 0.65), (6000, 0.20))
    assert resolve_action_std_bounds(exp_sched, 4999) == (1.0e-6, 1.0e6, False)
    assert resolve_action_std_bounds(exp_sched, 5000) == (0.10, 0.65, True)
    lo_mid, hi_mid, act_mid = resolve_action_std_bounds(exp_sched, 5500)
    assert (lo_mid, act_mid) == (0.10, True)
    assert hi_mid == pytest.approx(0.425, abs=1e-7)
    assert resolve_action_std_bounds(exp_sched, 6000) == (0.10, 0.20, True)
    assert resolve_action_std_bounds(exp_sched, 17999) == (0.10, 0.20, True)

    # Verify GaussianDistribution enforces std_range across mid-update param excursions for both scalar and log types.
    for std_type in ('scalar', 'log'):
        dist = GaussianDistribution(4, init_std=0.8, std_type=std_type)
        eff = apply_action_std_bounds(dist, (0.10, 0.20), clamp_param=True)
        np.testing.assert_allclose(eff.numpy(), 0.20, atol=1e-6)
        # Simulate an intermediate minibatch optimizer step pushing param past upper/lower bounds.
        with torch.no_grad():
            if std_type == 'scalar':
                dist.std_param.copy_(torch.tensor([0.02, 0.15, 0.35, 0.90]))
            else:
                dist.log_std_param.copy_(torch.log(torch.tensor([0.02, 0.15, 0.35, 0.90])))
        dist.update(torch.zeros(2, 4))
        np.testing.assert_allclose(dist.std[0].detach().numpy(), [0.10, 0.15, 0.20, 0.20], atol=1e-6)

    # End-to-end 3-iteration CPU training run checking pre-start inactive, ramp, final clamp, and metrics logging.
    exp = Experiment(
        robot='g1', recipe='baseline', stage='flat',
        iterations=3, num_envs=2, hours=.1, save_interval=3,
        initial_action_std=0.8,
        minimum_action_std=0.10,
        maximum_action_std_schedule=((1, 0.50), (2, 0.20)),
        action_std_bounds_start_iteration=1,
    )
    cfg = task_config(exp)
    agent = agent_config(exp, experiment_name=cfg.name)
    agent['num_steps_per_env'] = 4
    out_dir = tmp_path / 'std_bounds_run'
    run(exp, out_dir, task_cfg=cfg, agent_cfg=agent, backend='mujoco-cpu', device='cpu', no_eval=True)

    rows = [json.loads(line) for line in (out_dir / 'metrics.jsonl').read_text().splitlines() if line.strip()]
    assert len(rows) == 3
    assert rows[0]['action_std_bounds_active'] is False
    assert rows[0]['action_std_bound_max'] is None
    assert rows[0]['sampling_action_std'] == pytest.approx(0.8, abs=1e-5)
    assert rows[0]['sampling_action_std_at_max_count'] == 0

    assert rows[1]['action_std_bounds_active'] is True
    assert rows[1]['action_std_bound_min'] == pytest.approx(0.10)
    assert rows[1]['action_std_bound_max'] == pytest.approx(0.50)
    assert rows[1]['sampling_action_std_max'] <= 0.50 + 1e-6
    assert rows[1]['sampling_action_std_at_max_count'] == len(cfg.joint_names)

    assert rows[2]['action_std_bounds_active'] is True
    assert rows[2]['action_std_bound_max'] == pytest.approx(0.20)
    assert rows[2]['sampling_action_std_max'] <= 0.20 + 1e-6
    assert rows[2]['action_std_max'] <= 0.20 + 1e-6
    assert rows[2]['sampling_action_std_legs_max'] <= 0.20 + 1e-6

    ckpt = torch.load(out_dir / 'model_final.pt', map_location='cpu', weights_only=False)
    saved_std = ckpt['actor_state_dict']['distribution.std_param'].detach().numpy()
    assert float(saved_std.min()) >= 0.10 - 1e-6
    assert float(saved_std.max()) <= 0.20 + 1e-6
