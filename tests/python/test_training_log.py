"""Episode boundaries, weighted rank reduction, and pre-reset logging data."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gobot.rl.training.distributed import DistributedTraining
from gobot.rl.locomotion.presets import Experiment, task_config
from gobot.rl.locomotion.ops.training_log import (
    LOW_SPEED_KERNEL_TIERS,
    TrainingStatistics,
    command_step_statistics,
    format_training_log,
    low_speed_kernel_statistics,
    step_statistics,
    stepping_gate_statistics,
)
from gobot.rl.locomotion.terms import (
    low_speed_velocity_tracking_kernel,
    stepping_gate_factor,
)


def environment(cfg, levels=(0, 4), kinds=(0, 1)):
    return SimpleNamespace(cfg_obj=cfg, terrain_assignments=(levels, kinds), terrain_type_names=('flat', 'stairs'))


def stats(rates, reasons):
    count = len(rates)
    metrics = torch.zeros(count, 9)
    metrics[:, 6:8] = torch.tensor([.3, .1])
    metrics[:, 8] = 1
    return {'reward_terms': torch.tensor(rates, dtype=torch.float32).reshape(count, 1),
            'metrics': metrics, 'reset_reason': torch.tensor(reasons)}


def test_episode_sums_survive_update_and_reset_only_finished_worlds():
    cfg = task_config(Experiment(robot='g1', stage='flat'))
    log = TrainingStatistics(2, 1, ('upright',), cfg, 'cpu')
    action = torch.ones(2, 1)
    log.record(action, torch.tensor([1., 3.]), torch.tensor([True, False]), stats([2., 4.], [1, 0]))
    first = log.summarize(DistributedTraining('cpu'), environment(cfg))
    assert first['episodes_completed'] == 1 and first['episode_reward'] == 1.
    assert first['log']['Episode_Reward/upright'] == pytest.approx(2 * .02 / 20)
    assert first['log']['Episode_Termination/fell_over'] == 1
    assert first['log']['Metrics/landing_force_mean'] is None
    log.begin_update()
    log.record(action, torch.tensor([5., 7.]), torch.tensor([True, True]), stats([6., 8.], [2, 3]))
    second = log.summarize(DistributedTraining('cpu'), environment(cfg))
    assert second['episode_reward'] == 7.5  # New world 0: 5; world 1: 3+7.
    assert second['episode_steps'] == 1.5
    assert second['log']['Episode_Reward/upright'] == pytest.approx((6 + 4 + 8) * .02 / 2 / 20)
    assert second['log']['Episode_Metrics/mean_action_acc'] == 1.
    assert second['log']['Metrics/twist/error_vel_xy'] == pytest.approx(.3)
    assert second['log']['Episode_Termination/time_out'] == 1
    assert second['log']['Episode_Termination/out_of_terrain_bounds'] == 1
    log.begin_update()
    empty = log.summarize(DistributedTraining('cpu'), environment(cfg))
    assert empty['episode_reward'] is None and empty['episodes_completed'] == 0
    assert empty['log']['Episode_Reward/upright'] is None


def test_rank_reduction_weights_episodes_contacts_and_terrain_population():
    cfg = task_config(Experiment(robot='g1'))
    worker = TrainingStatistics(2, 1, ('upright',), cfg, 'cpu')
    worker.record(torch.zeros(2, 1), torch.tensor([2., 0.]), torch.tensor([True, False]), stats([1., 0.], [1, 0]))
    remote = deepcopy(worker)
    remote.completed *= 8  # Different completed reward total on the peer.
    remote.terminations *= 2  # Two completions, rather than one.

    class Workers:
        def reduce(self, value, maximum=False):
            if maximum:
                return [9.]
            other = torch.cat((remote.completed, remote.step_sums, remote.terminations,
                               torch.tensor([12., 0., 2., 0.])))
            return (value + other).tolist()

    result = worker.summarize(Workers(), environment(cfg))
    assert result['episodes_completed'] == 3
    assert result['episode_reward'] == 6.  # (2+16)/3, not mean(2,8).
    assert result['log']['Curriculum/terrain_levels/flat'] == 4.  # (0+12)/(1+2).
    assert result['log']['Curriculum/terrain_levels/stairs'] == 4.
    assert result['log']['Curriculum/terrain_levels/max'] == 9.


def test_numpy_and_torch_step_statistics_use_landing_and_contact_counts():
    values = dict(momentum=[[3., 4., 0.]], foot_velocity=[[[3., 4., 0.], [0., 2., 0.]]],
                  contact=[[True, False]], first_contact=[[False, True]], peak_height=[[.1, .3]],
                  foot_force=[[[3., 4., 0.], [0., 0., 20.]]],
                  linear_velocity=[[.8, .3, 1.]], angular_velocity=[[1., 2., .4]], command=[[.8, 0., .6]])
    expected = np.array([[5., .3, 5., 20., 1., 1., .3, .2, 1.]])
    for xp, array in ((np, np.asarray), (torch, torch.as_tensor)):
        result = step_statistics(xp, **{key: array(value) for key, value in values.items()})
        np.testing.assert_allclose(result, expected, rtol=1e-6)


def test_cpu_training_statistics_keep_terminal_rewards_before_reset():
    from gobot.rl import RslRlVecEnvWrapper
    from gobot.rl.locomotion import make_velocity_env
    cfg = task_config(Experiment(robot='g1', stage='flat'))
    env = make_velocity_env(cfg, backend='mujoco-cpu', num_envs=2, seed=13, max_episode_length=2,
                            collect_step_extras=False, collect_training_stats=True)
    try:
        wrapper = RslRlVecEnvWrapper(env)
        for index in range(2):
            _, reward, done, extras = wrapper.step(torch.zeros(2, env.num_actions))
            training = extras['training_stats']
            torch.testing.assert_close(training['reward_terms'].sum(1) * env.step_dt, reward)
            assert torch.isfinite(training['metrics']).all()
            assert training['reset_reason'].tolist() == [2 if index else 0] * 2
        assert done.all()
    finally:
        env.close()


def test_console_shows_global_steps_and_missing_samples():
    metrics = dict(iteration=67, total_steps=13369344, steps_per_second=309618., collection_s=.535,
                   learning_s=.1, episode_reward=None, episode_steps=None, action_std=.87,
                   learning_rate=.001, world_size=8, total_num_envs=8192, episodes_completed=0,
                   log={'Episode_Reward/upright': None, 'Episode_Termination/fell_over': 0},
                   action_clip_fraction=0., joint_effort_saturation_fraction=.01,
                   iteration_s=.64, elapsed_s=46.)
    text = format_training_log(metrics, target_iteration=18000, remaining_iterations=17932, average_iteration_s=.64)
    assert 'Learning iteration 67/18000' in text and '13,369,344' in text
    assert 'Mean reward: —' in text and 'Episode_Reward/upright: —' in text
    assert 'nan' not in text.lower()


def test_command_step_statistics_and_training_log_command_coverage():
    commands = [
        [0.0, 0.0, 0.0],    # standing
        [0.0, 0.0, 0.3],    # pure turn left low (< 0.45)
        [0.0, 0.0, 0.6],    # pure turn left high (>= 0.45)
        [0.0, 0.0, -0.3],   # pure turn right low
        [0.0, 0.0, -0.6],   # pure turn right high
        [0.6, 0.0, 0.4],    # moving turn
        [0.6, 0.0, 0.0],    # straight walk
    ]
    expected = np.array([
        [1, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0],
        [0, 0, 1, 0, 0, 0],
        [0, 0, 0, 1, 0, 0],
        [0, 0, 0, 0, 1, 0],
        [0, 0, 0, 0, 0, 1],
        [0, 0, 0, 0, 0, 0],
    ], dtype=np.float32)
    for xp, array in ((np, lambda v: np.asarray(v, dtype=np.float32)), (torch, lambda v: torch.as_tensor(v, dtype=torch.float32))):
        result = command_step_statistics(xp, command=array(commands))
        np.testing.assert_allclose(result, expected)

    cfg = task_config(Experiment(robot='g1', stage='flat'))
    log = TrainingStatistics(7, 1, ('upright',), cfg, 'cpu')
    step_stats = stats([1.0] * 7, [0] * 7)
    step_stats['command_metrics'] = command_step_statistics(torch, command=torch.tensor(commands, dtype=torch.float32))
    step_stats['command_events'] = torch.tensor([5.0, 2.0, 1.0])
    log.record(torch.zeros(7, 1), torch.zeros(7), torch.zeros(7, dtype=torch.bool), step_stats)
    summary = log.summarize(DistributedTraining('cpu'), environment(cfg, levels=[0] * 7, kinds=[0] * 7))
    assert summary['log']['Command/stand_exit_eligible'] == 5
    assert summary['log']['Command/stand_exit_turn_left'] == 2
    assert summary['log']['Command/stand_exit_turn_right'] == 1
    for key in (
        'Command/standing_s',
        'Command/turn_in_place_left_low_s',
        'Command/turn_in_place_left_high_s',
        'Command/turn_in_place_right_low_s',
        'Command/turn_in_place_right_high_s',
        'Command/moving_turn_s',
    ):
        assert summary['log'][key] == pytest.approx(0.02)

    text = format_training_log(
        dict(iteration=1, total_steps=7, steps_per_second=100.0, collection_s=0.1, learning_s=0.1,
             episode_reward=None, episode_steps=None, action_std=1.0, learning_rate=1e-3,
             world_size=1, total_num_envs=7, episodes_completed=0, log=summary['log'],
             action_clip_fraction=0.0, joint_effort_saturation_fraction=None, iteration_s=0.2, elapsed_s=1.0),
        target_iteration=10, remaining_iterations=9, average_iteration_s=0.2,
    )
    assert 'Command/stand_exit_eligible' in text
    assert '0.02 s' in text


def test_warp_training_stats_report_stand_exit_events_and_command_durations():
    if not torch.cuda.is_available():
        pytest.skip('CUDA required for mujoco-warp training stats test')
    from gobot.rl.locomotion import make_velocity_env

    for prob in (0.0, 0.5):
        cfg = task_config(Experiment(robot='g1', stage='flat'))
        cfg.command.resampling_time_range = (0.02, 0.02)
        cfg.command.rel_standing_envs = 0.25
        cfg.command.stand_exit_turn_in_place_prob = prob
        cfg.domain_randomization.enabled = False
        cfg.push_enabled = False
        env = make_velocity_env(cfg, backend='mujoco-warp', num_envs=32, device='cuda:0', seed=17,
                                collect_step_extras=False, collect_training_stats=True)
        try:
            log = TrainingStatistics(32, env.num_actions, env._reward_term_names, cfg, 'cuda:0')
            actions = torch.zeros(32, env.num_actions, device='cuda:0')
            for _ in range(12):
                state = env.step(actions)
                done = state.terminated | state.truncated
                log.record(actions, state.reward, done, state.info['training_stats'])
            summary = log.summarize(DistributedTraining('cuda:0'), env)['log']
            assert summary['Command/stand_exit_eligible'] > 0
            assert summary['Command/standing_s'] > 0.0
            if prob == 0.0:
                assert summary['Command/stand_exit_turn_left'] == 0
                assert summary['Command/stand_exit_turn_right'] == 0
            else:
                assert summary['Command/stand_exit_turn_left'] + summary['Command/stand_exit_turn_right'] > 0
                turn_s = (
                    summary['Command/turn_in_place_left_low_s']
                    + summary['Command/turn_in_place_left_high_s']
                    + summary['Command/turn_in_place_right_low_s']
                    + summary['Command/turn_in_place_right_high_s']
                )
                assert turn_s > 0.0
        finally:
            env.close()


def test_low_speed_velocity_tracking_kernel_uses_planar_and_yaw_only_and_gates_command_speed():
    import math
    from gobot.rl.locomotion.config import VelocityRewardCfg

    commands = [
        [0.0, 0.0, 0.0],    # standing -> gated off
        [0.0, 0.0, 0.3],    # pure turn low, stationary -> exp(-4)
        [0.0, 0.0, 0.6],    # pure turn high, stationary -> exp(-16)
        [0.0, 0.0, 0.6],    # pure turn high, tracked wz=0.6 with huge vz/wx/wy -> 1.0
        [0.2, 0.0, 0.0],    # low-speed linear, stationary -> exp(-4)
        [0.6, 0.0, 0.4],    # mag=1.0 > 0.8 -> gated off
        [0.04, 0.0, 0.0],   # mag=0.04 <= min_command -> gated off
        [0.8, 0.0, 0.0],    # mag=0.8 <= max_command -> active (1.0 when matched)
    ]
    lin_vel = [
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.8],    # non-zero vz must not penalize narrow kernel
        [0.0, 0.0, 0.0],
        [0.6, 0.0, 0.0],
        [0.04, 0.0, 0.0],
        [0.8, 0.0, -0.5],
    ]
    ang_vel = [
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [1.5, -1.2, 0.6],   # non-zero wx, wy must not penalize narrow kernel
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.4],
        [0.0, 0.0, 0.0],
        [0.9, -0.7, 0.0],
    ]
    expected_product = np.array([
        0.0,
        math.exp(-4.0),
        math.exp(-16.0),
        1.0,
        math.exp(-4.0),
        0.0,
        0.0,
        1.0,
    ], dtype=np.float32)

    for xp, to_arr in (
        (np, lambda v: np.asarray(v, dtype=np.float32)),
        (torch, lambda v: torch.as_tensor(v, dtype=torch.float32)),
    ):
        result = low_speed_velocity_tracking_kernel(
            xp,
            command=to_arr(commands),
            linear_velocity_body=to_arr(lin_vel),
            angular_velocity_body=to_arr(ang_vel),
            lin_std=0.10,
            yaw_std=0.15,
            min_command=0.04,
            max_command=0.8,
            combine="product",
        )
        np.testing.assert_allclose(result, expected_product, rtol=1e-5, atol=1e-7)

        mean_result = low_speed_velocity_tracking_kernel(
            xp,
            command=to_arr([[0.0, 0.0, 0.3]]),
            linear_velocity_body=to_arr([[0.0, 0.0, 0.0]]),
            angular_velocity_body=to_arr([[0.0, 0.0, 0.0]]),
            lin_std=0.10,
            yaw_std=0.15,
            combine="mean",
        )
        np.testing.assert_allclose(mean_result, [0.5 * (1.0 + math.exp(-4.0))], rtol=1e-5)

    with pytest.raises(ValueError, match="low_speed_combine"):
        VelocityRewardCfg(low_speed_combine="sum")
    with pytest.raises(ValueError, match="low_speed_lin_vel_std"):
        VelocityRewardCfg(low_speed_lin_vel_std=0.0)
    with pytest.raises(ValueError, match="low_speed_max_command"):
        VelocityRewardCfg(low_speed_min_command=0.5, low_speed_max_command=0.5)


def test_low_speed_kernel_statistics_and_training_log_distribution():
    commands = [
        [0.0, 0.0, 0.0],    # standing -> ignored
        [0.0, 0.0, 0.3],    # turn_left_low, kernel=0.02
        [0.0, 0.0, 0.3],    # turn_left_low, kernel=0.50 (>0.05 and >0.25)
        [0.0, 0.0, 0.6],    # turn_left_high, kernel=0.10 (>0.05, <=0.25)
        [0.0, 0.0, -0.6],   # turn_right_high, kernel=0.00
        [0.2, 0.0, 0.0],    # low_speed_linear, kernel=0.80 (>0.05 and >0.25)
        [1.0, 0.0, 0.0],    # out of max_command -> ignored
    ]
    kernels = [0.0, 0.02, 0.50, 0.10, 0.00, 0.80, 0.0]

    for xp, to_arr in (
        (np, lambda v: np.asarray(v, dtype=np.float32)),
        (torch, lambda v: torch.as_tensor(v, dtype=torch.float32)),
    ):
        sums, maxima = low_speed_kernel_statistics(
            xp, command=to_arr(commands), kernel=to_arr(kernels)
        )
        # Tiers: turn_left_low, turn_left_high, turn_right_low, turn_right_high, low_speed_linear
        expected_sums = np.array([
            2.0, 0.52, 1.0, 1.0,
            1.0, 0.10, 1.0, 0.0,
            0.0, 0.00, 0.0, 0.0,
            1.0, 0.00, 0.0, 0.0,
            1.0, 0.80, 1.0, 1.0,
        ], dtype=np.float32)
        expected_max = np.array([0.50, 0.10, 0.00, 0.00, 0.80], dtype=np.float32)
        np.testing.assert_allclose(sums, expected_sums, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(maxima, expected_max, rtol=1e-6, atol=1e-6)

    cfg = task_config(Experiment(robot='g1', stage='flat'))
    cfg.rewards.track_velocity_low_speed = 2.5
    log = TrainingStatistics(7, 1, ('upright', 'track_velocity_low_speed'), cfg, 'cpu')
    step_stats = stats([1.0] * 7, [0] * 7)
    step_stats['reward_terms'] = torch.ones(7, 2)
    ls_sums, ls_max = low_speed_kernel_statistics(
        torch,
        command=torch.tensor(commands, dtype=torch.float32),
        kernel=torch.tensor(kernels, dtype=torch.float32),
    )
    step_stats['low_speed_kernel_sums'] = ls_sums
    step_stats['low_speed_kernel_max'] = ls_max
    with torch.inference_mode():
        log.record(torch.zeros(7, 1), torch.zeros(7), torch.zeros(7, dtype=torch.bool), step_stats)
    summary = log.summarize(DistributedTraining('cpu'), environment(cfg, levels=[0] * 7, kinds=[0] * 7))['log']
    # Must remain a normal tensor so next update's begin_update().zero_() outside inference_mode succeeds.
    log.begin_update()
    assert summary['LowSpeedKernel/turn_left_low_mean'] == pytest.approx(0.26)
    assert summary['LowSpeedKernel/turn_left_low_gt005'] == pytest.approx(0.5)
    assert summary['LowSpeedKernel/turn_left_low_gt025'] == pytest.approx(0.5)
    assert summary['LowSpeedKernel/turn_left_low_max'] == pytest.approx(0.50)
    assert summary['LowSpeedKernel/turn_left_high_mean'] == pytest.approx(0.10)
    assert summary['LowSpeedKernel/turn_left_high_gt005'] == pytest.approx(1.0)
    assert summary['LowSpeedKernel/turn_left_high_gt025'] == pytest.approx(0.0)
    assert summary['LowSpeedKernel/turn_left_high_max'] == pytest.approx(0.10)
    assert summary['LowSpeedKernel/turn_right_low_mean'] is None
    assert summary['LowSpeedKernel/turn_right_low_max'] is None
    assert summary['LowSpeedKernel/turn_right_high_mean'] == pytest.approx(0.0)
    assert summary['LowSpeedKernel/turn_right_high_max'] == pytest.approx(0.0)
    assert summary['LowSpeedKernel/low_speed_linear_mean'] == pytest.approx(0.80)
    assert len(LOW_SPEED_KERNEL_TIERS) == 5


def test_cpu_env_low_speed_narrow_kernel_reward_and_training_stats():
    from gobot.rl import RslRlVecEnvWrapper
    from gobot.rl.locomotion import make_velocity_env

    cfg_off = task_config(Experiment(robot='g1', stage='flat'))
    cfg_on = task_config(Experiment(robot='g1', stage='flat'))
    cfg_on.rewards.track_velocity_low_speed = 2.5

    env_off = make_velocity_env(cfg_off, backend='mujoco-cpu', num_envs=2, seed=13,
                                collect_step_extras=False, collect_training_stats=True)
    env_on = make_velocity_env(cfg_on, backend='mujoco-cpu', num_envs=2, seed=13,
                               collect_step_extras=True, collect_training_stats=True)
    try:
        assert 'track_velocity_low_speed' not in env_off._reward_term_names
        assert 'track_velocity_low_speed' in env_on._reward_term_names
        env_on.set_command([0.0, 0.0, 0.3])
        wrapper = RslRlVecEnvWrapper(env_on)
        _, reward, done, extras = wrapper.step(torch.zeros(2, env_on.num_actions))
        training = extras['training_stats']
        torch.testing.assert_close(training['reward_terms'].sum(1) * env_on.step_dt, reward)
        assert 'low_speed_kernel_sums' in training and 'low_speed_kernel_max' in training
        log = TrainingStatistics(2, env_on.num_actions, env_on._reward_term_names, cfg_on, 'cpu')
        log.record(torch.zeros(2, env_on.num_actions), reward, done, training)
        summary = log.summarize(DistributedTraining('cpu'), env_on)['log']
        assert 'Episode_Reward/track_velocity_low_speed' in summary
        assert summary['LowSpeedKernel/turn_left_low_mean'] is not None
        assert summary['LowSpeedKernel/turn_left_low_mean'] >= 0.0
    finally:
        env_off.close()
        env_on.close()


def test_warp_low_speed_narrow_kernel_reward_and_training_stats():
    if not torch.cuda.is_available():
        pytest.skip('CUDA required for mujoco-warp low-speed narrow kernel test')
    from gobot.rl.locomotion import make_velocity_env

    cfg = task_config(Experiment(robot='g1', stage='flat'))
    cfg.rewards.track_velocity_low_speed = 2.5
    cfg.domain_randomization.enabled = False
    cfg.push_enabled = False
    env = make_velocity_env(cfg, backend='mujoco-warp', num_envs=4, device='cuda:0', seed=17,
                            collect_step_extras=True, collect_training_stats=True)
    try:
        assert 'track_velocity_low_speed' in env._reward_term_names
        env.set_command([0.0, 0.0, 0.3])
        actions = torch.zeros(4, env.num_actions, device='cuda:0')
        state = env.step(actions)
        training = state.info['training_stats']
        assert 'low_speed_kernel_sums' in training and 'low_speed_kernel_max' in training
        log = TrainingStatistics(4, env.num_actions, env._reward_term_names, cfg, 'cuda:0')
        log.record(actions, state.reward, state.terminated | state.truncated, training)
        summary = log.summarize(DistributedTraining('cuda:0'), env)['log']
        assert 'Episode_Reward/track_velocity_low_speed' in summary
        assert summary['LowSpeedKernel/turn_left_low_mean'] is not None
        assert 0.0 <= summary['LowSpeedKernel/turn_left_low_mean'] <= 1.0
    finally:
        env.close()


def test_stepping_gate_factor_and_training_stats_boundaries():
    from gobot.rl.locomotion.config import VelocityRewardCfg

    commands = [
        [0.0, 0.0, 0.0],    # standing -> ungated even when double_support=1.5s
        [0.05, 0.0, 0.0],   # mag == min_command (0.05) -> ungated
        [0.0, 0.0, 0.3],    # stand -> turn first frame (both feet 1.5s > 0.5s) -> gated (0.0)
        [0.0, 0.0, -0.6],   # single foot lifted (left=1.5s, right=0.0s) -> ungated (1.0)
        [0.2, 0.0, 0.0],    # low-speed linear, double_support == 0.50s (strict >) -> ungated (1.0)
        [0.2, 0.0, 0.0],    # low-speed linear, double_support == 0.52s > 0.50s -> gated (0.0)
        [0.8, 0.0, 0.0],    # mag == max_command (0.8), double_support=1.0s -> gated (0.0)
        [0.6, 0.0, 0.4],    # curve turn mag=1.0 > 0.8, double_support=1.0s -> ungated (1.0)
    ]
    contact_time = [
        [1.5, 1.5],
        [1.5, 1.5],
        [1.5, 1.5],
        [1.5, 0.0],
        [0.50, 0.80],
        [0.52, 0.80],
        [1.0, 1.0],
        [1.0, 1.0],
    ]
    expected = np.array([1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0], dtype=np.float32)
    # Slow indices: 2 (turn, gated), 3 (turn, open), 4 (lin, open), 5 (lin, gated), 6 (lin, gated)
    expected_stats = np.array([5.0, 3.0, 2.0, 1.0, 3.0, 2.0], dtype=np.float32)

    for xp, to_arr in (
        (np, lambda v: np.asarray(v, dtype=np.float32)),
        (torch, lambda v: torch.as_tensor(v, dtype=torch.float32)),
    ):
        gate = stepping_gate_factor(
            xp,
            command=to_arr(commands),
            foot_contact_time=to_arr(contact_time),
            gate_time=0.50,
            min_command=0.05,
            max_command=0.8,
        )
        np.testing.assert_allclose(gate, expected, atol=1e-6)
        gate_off = stepping_gate_factor(
            xp,
            command=to_arr(commands),
            foot_contact_time=to_arr(contact_time),
            gate_time=None,
            min_command=0.05,
            max_command=0.8,
        )
        np.testing.assert_allclose(gate_off, np.ones(len(commands), dtype=np.float32))
        sg = stepping_gate_statistics(
            xp,
            command=to_arr(commands),
            foot_contact_time=to_arr(contact_time),
            gate_time=0.50,
            min_command=0.05,
            max_command=0.8,
        )
        np.testing.assert_allclose(sg, expected_stats, atol=1e-6)

    cfg = task_config(Experiment(robot='g1', stage='flat'))
    log = TrainingStatistics(len(commands), 1, ('upright',), cfg, 'cpu')
    step_stats = stats([1.0] * len(commands), [0] * len(commands))
    step_stats['stepping_gate_sums'] = stepping_gate_statistics(
        torch,
        command=torch.tensor(commands, dtype=torch.float32),
        foot_contact_time=torch.tensor(contact_time, dtype=torch.float32),
        gate_time=0.50,
        min_command=0.05,
        max_command=0.8,
    )
    with torch.inference_mode():
        log.record(
            torch.zeros(len(commands), 1),
            torch.zeros(len(commands)),
            torch.zeros(len(commands), dtype=torch.bool),
            step_stats,
        )
    summary = log.summarize(
        DistributedTraining('cpu'),
        environment(cfg, levels=[0] * len(commands), kinds=[0] * len(commands)),
    )['log']
    log.begin_update()
    assert summary['SteppingGate/low_speed_gated_fraction'] == pytest.approx(3.0 / 5.0)
    assert summary['SteppingGate/pure_turn_gated_fraction'] == pytest.approx(1.0 / 2.0)
    assert summary['SteppingGate/low_speed_linear_gated_fraction'] == pytest.approx(2.0 / 3.0)

    with pytest.raises(ValueError, match='stepping_gate_time'):
        VelocityRewardCfg(stepping_gate_time=0.0)
    with pytest.raises(ValueError, match='stepping_gate_max_command'):
        VelocityRewardCfg(stepping_gate_min_command=0.8, stepping_gate_max_command=0.8)


def test_cpu_env_stepping_gate_boundaries_stand_to_turn_and_stop():
    from gobot.rl.locomotion import make_velocity_env

    cfg = task_config(Experiment(robot='g1', stage='flat'))
    cfg.command.source = 'external'
    cfg.domain_randomization.enabled = False
    cfg.push_enabled = False
    cfg.rewards.track_velocity_low_speed = 2.5
    cfg.rewards.stepping_gate_time = 0.50
    cfg.rewards.stepping_gate_min_command = 0.05
    cfg.rewards.stepping_gate_max_command = 0.8

    env = make_velocity_env(
        cfg,
        backend='mujoco-cpu',
        num_envs=2,
        seed=13,
        collect_step_extras=True,
        collect_training_stats=True,
    )
    try:
        actions = np.zeros((2, env.num_actions), dtype=np.float32)
        env.set_command([0.0, 0.0, 0.0])
        for _ in range(40):
            state = env.step(actions)
        contact_time = np.asarray(env.backend.state.foot_contact_time, dtype=np.float32)
        assert np.min(contact_time) > 0.50

        idx_lin = env._reward_term_names.index('track_linear_velocity')
        idx_ang = env._reward_term_names.index('track_angular_velocity')
        idx_low = env._reward_term_names.index('track_velocity_low_speed')
        idx_up = env._reward_term_names.index('upright')

        # Standing (> 0.50s double support) must remain ungated.
        stand_terms = np.asarray(state.info['training_stats']['reward_terms'])
        assert (stand_terms[:, idx_lin] > 0.0).all()
        assert (stand_terms[:, idx_ang] > 0.0).all()

        # Stand -> pure turn: first frame immediately zeroes all three tracking rewards.
        env.set_command([0.0, 0.0, 0.3])
        turn_state = env.step(actions)
        turn_terms = np.asarray(turn_state.info['training_stats']['reward_terms'])
        np.testing.assert_allclose(turn_terms[:, idx_lin], 0.0, atol=1e-7)
        np.testing.assert_allclose(turn_terms[:, idx_ang], 0.0, atol=1e-7)
        np.testing.assert_allclose(turn_terms[:, idx_low], 0.0, atol=1e-7)
        assert (turn_terms[:, idx_up] > 0.0).all()
        sg = np.asarray(turn_state.info['training_stats']['stepping_gate_sums'])
        assert sg[2] == pytest.approx(2.0) and sg[3] == pytest.approx(2.0)

        # Curve turn (mag = 1.0 > 0.8) must remain ungated.
        env.set_command([0.6, 0.0, 0.4])
        curve_state = env.step(actions)
        curve_terms = np.asarray(curve_state.info['training_stats']['reward_terms'])
        assert (curve_terms[:, idx_lin] > 0.0).all()
        assert (curve_terms[:, idx_ang] > 0.0).all()

        # Turn -> stop ([0, 0, 0]) must immediately restore tracking rewards.
        env.set_command([0.0, 0.0, 0.0])
        stop_state = env.step(actions)
        stop_terms = np.asarray(stop_state.info['training_stats']['reward_terms'])
        assert (stop_terms[:, idx_lin] > 0.0).all()
        assert (stop_terms[:, idx_ang] > 0.0).all()
    finally:
        env.close()


def test_warp_env_stepping_gate_boundaries_stand_to_turn_single_lift_and_stop():
    if not torch.cuda.is_available():
        pytest.skip('CUDA required for mujoco-warp stepping gate test')
    from gobot.rl.locomotion import make_velocity_env

    cfg = task_config(Experiment(robot='g1', stage='flat'))
    cfg.command.source = 'external'
    cfg.domain_randomization.enabled = False
    cfg.push_enabled = False
    cfg.rewards.track_velocity_low_speed = 2.5
    cfg.rewards.stepping_gate_time = 0.50
    cfg.rewards.stepping_gate_min_command = 0.05
    cfg.rewards.stepping_gate_max_command = 0.8

    env = make_velocity_env(
        cfg,
        backend='mujoco-warp',
        num_envs=4,
        device='cuda:0',
        seed=17,
        collect_step_extras=False,
        collect_training_stats=True,
    )
    try:
        actions = torch.zeros(4, env.num_actions, device='cuda:0')
        env.set_command([0.0, 0.0, 0.0])
        for _ in range(40):
            state = env.step(actions)
        assert float(env._current_contact_time.amin().item()) > 0.50

        idx_lin = env._reward_term_names.index('track_linear_velocity')
        idx_ang = env._reward_term_names.index('track_angular_velocity')
        idx_low = env._reward_term_names.index('track_velocity_low_speed')
        idx_up = env._reward_term_names.index('upright')

        # Stand -> pure turn: first frame immediately gates all three tracking rewards.
        env.set_command([0.0, 0.0, 0.3])
        turn_state = env.step(actions)
        turn_terms = turn_state.info['training_stats']['reward_terms']
        assert float(turn_terms[:, idx_lin].abs().max().item()) == 0.0
        assert float(turn_terms[:, idx_ang].abs().max().item()) == 0.0
        assert float(turn_terms[:, idx_low].abs().max().item()) == 0.0
        assert float(turn_terms[:, idx_up].min().item()) > 0.0
        sg = turn_state.info['training_stats']['stepping_gate_sums']
        assert float(sg[2].item()) == pytest.approx(4.0)
        assert float(sg[3].item()) == pytest.approx(4.0)

        # Lifting a single foot on envs 0..1 immediately restores their tracking rewards only.
        env._current_contact_time[:2, 0] = 0.0
        env._compute_rewards()
        assert float(env._reward_terms[:2, idx_lin].min().item()) > 0.0
        assert float(env._reward_terms[:2, idx_ang].min().item()) > 0.0
        assert float(env._reward_terms[:2, idx_low].min().item()) > 0.0
        assert float(env._reward_terms[2:, idx_lin].abs().max().item()) == 0.0
        assert float(env._reward_terms[2:, idx_ang].abs().max().item()) == 0.0
        assert float(env._reward_terms[2:, idx_low].abs().max().item()) == 0.0

        # Curve turn (mag = 1.0 > 0.8) must remain ungated.
        env.set_command([0.6, 0.0, 0.4])
        curve_state = env.step(actions)
        curve_terms = curve_state.info['training_stats']['reward_terms']
        assert float(curve_terms[:, idx_lin].min().item()) > 0.0
        assert float(curve_terms[:, idx_ang].min().item()) > 0.0

        # Turn -> stop must remain ungated.
        env.set_command([0.0, 0.0, 0.0])
        stop_state = env.step(actions)
        stop_terms = stop_state.info['training_stats']['reward_terms']
        assert float(stop_terms[:, idx_lin].min().item()) > 0.0
        assert float(stop_terms[:, idx_ang].min().item()) > 0.0
    finally:
        env.close()


def test_stepping_gate_debounce_chatter_reset_and_start_step():
    from gobot.rl.locomotion import make_velocity_env
    from gobot.rl.locomotion.config import VelocityRewardCfg

    with pytest.raises(ValueError, match='stepping_gate_debounce_s'):
        VelocityRewardCfg(stepping_gate_debounce_s=-0.01)
    with pytest.raises(ValueError, match='stepping_gate_debounce_start_step'):
        VelocityRewardCfg(stepping_gate_debounce_start_step=-1)
    with pytest.raises(ValueError, match='stepping_gate_debounce_start_step'):
        VelocityRewardCfg(stepping_gate_debounce_start_step=True)

    # Verify CPU env debounced vs raw timer switching across start_step and shared reward/telemetry mask.
    cfg_cpu = task_config(Experiment(robot='g1', stage='flat'))
    cfg_cpu.command.source = 'external'
    cfg_cpu.domain_randomization.enabled = False
    cfg_cpu.push_enabled = False
    cfg_cpu.rewards.track_velocity_low_speed = 2.5
    cfg_cpu.rewards.stepping_gate_time = 0.50
    cfg_cpu.rewards.stepping_gate_debounce_s = 0.04
    cfg_cpu.rewards.stepping_gate_debounce_start_step = 50

    env_cpu = make_velocity_env(
        cfg_cpu,
        backend='mujoco-cpu',
        num_envs=2,
        seed=19,
        collect_step_extras=True,
        collect_training_stats=True,
    )
    try:
        actions = np.zeros((2, env_cpu.num_actions), dtype=np.float32)
        env_cpu.set_command([0.0, 0.0, 0.0])
        for _ in range(40):
            env_cpu.step(actions)
        state = env_cpu.backend.state
        assert np.min(state.foot_contact_time) > 0.50
        assert np.min(state.foot_stepping_gate_contact_time) > 0.50

        # Simulate brief micro-chatter: raw foot_contact_time reset on foot 0, while debounced stayed > 0.50.
        raw_ct = np.asarray(state.foot_contact_time, dtype=np.float32).copy()
        deb_ct = np.asarray(state.foot_stepping_gate_contact_time, dtype=np.float32).copy()
        raw_ct[:, 0] = 0.0
        deb_ct[:, :] = 0.80
        env_cpu.backend._arrays['foot_contact_time'] = raw_ct
        env_cpu.backend._arrays['foot_stepping_gate_contact_time'] = deb_ct
        env_cpu.set_command([0.0, 0.0, 0.3])
        idx_lin = env_cpu._reward_term_names.index('track_linear_velocity')
        idx_ang = env_cpu._reward_term_names.index('track_angular_velocity')
        idx_low = env_cpu._reward_term_names.index('track_velocity_low_speed')

        # Before start_step (common_step_counter=40 <= 50): debounce is OFF -> raw timer=0 -> ungated.
        env_cpu._run_task_runtime(advance_time=False)
        terms_before = np.asarray(state.reward_terms, dtype=np.float32)
        assert (terms_before[:, idx_lin] > 0.0).all()
        assert (terms_before[:, idx_ang] > 0.0).all()
        assert env_cpu._last_stepping_gate_sums[3] == pytest.approx(0.0)

        # Past start_step (common_step_counter=51 > 50): debounce is ON -> debounced=0.80 -> gated in BOTH rewards & telemetry.
        env_cpu.common_step_counter = 51
        env_cpu._run_task_runtime(advance_time=False)
        terms_after = np.asarray(state.reward_terms, dtype=np.float32)
        np.testing.assert_allclose(terms_after[:, idx_lin], 0.0, atol=1e-7)
        np.testing.assert_allclose(terms_after[:, idx_ang], 0.0, atol=1e-7)
        np.testing.assert_allclose(terms_after[:, idx_low], 0.0, atol=1e-7)
        assert env_cpu._last_stepping_gate_sums[2] == pytest.approx(2.0)
        assert env_cpu._last_stepping_gate_sums[3] == pytest.approx(2.0)
    finally:
        env_cpu.close()

    if not torch.cuda.is_available():
        return

    # Verify Warp substep-level debounce semantics (chatter < 40ms bridged, >= 40ms reset, airborne after reset stays 0,
    # raw _current_contact_time & _current_air_time untouched, start_step gating).
    cfg_warp = task_config(Experiment(robot='g1', stage='flat'))
    cfg_warp.command.source = 'external'
    cfg_warp.domain_randomization.enabled = False
    cfg_warp.push_enabled = False
    cfg_warp.rewards.track_velocity_low_speed = 2.5
    cfg_warp.rewards.stepping_gate_time = 0.50
    cfg_warp.rewards.stepping_gate_debounce_s = 0.04
    cfg_warp.rewards.stepping_gate_debounce_start_step = 50

    env = make_velocity_env(
        cfg_warp,
        backend='mujoco-warp',
        num_envs=2,
        device='cuda:0',
        seed=21,
        collect_step_extras=False,
        collect_training_stats=True,
    )
    try:
        # 1. Airborne immediately after reset (ct==0) must NOT accumulate debounced contact time.
        env._reset_contact_state(env._all_env_ids)
        env._raw_feet_contact['found'].zero_()
        for _ in range(4):
            env._update_contact_state_substep()
        assert float(env._stepping_gate_contact_time.abs().max().item()) == 0.0
        assert float(env._current_air_time.amin().item()) == pytest.approx(4 * env.physics_dt, abs=1e-6)

        # 2. Plant both feet for 0.60s (120 substeps at 5ms), then inject 7-substep (35ms < 40ms) chatter on foot 0.
        env._reset_contact_state(env._all_env_ids)
        env._raw_feet_contact['found'].fill_(1.0)
        for _ in range(120):
            env._update_contact_state_substep()
        assert float(env._current_contact_time.amin().item()) == pytest.approx(0.60, abs=1e-4)
        assert float(env._stepping_gate_contact_time.amin().item()) == pytest.approx(0.60, abs=1e-4)

        # Drop foot 0 for 7 substeps (35ms < 40ms): raw contact resets to 0, debounced stays bridged!
        foot0_mask = (
            slice(0, 1)
            if env._singleton_feet
            else (env._foot_shape_index == 0)
        )
        env._raw_feet_contact['found'][:, foot0_mask] = 0.0
        for _ in range(7):
            env._update_contact_state_substep()
        assert float(env._current_contact_time[:, 0].abs().max().item()) == 0.0
        assert float(env._current_air_time[:, 0].amin().item()) == pytest.approx(0.035, abs=1e-5)
        assert float(env._stepping_gate_contact_time[:, 0].amin().item()) == pytest.approx(0.635, abs=1e-4)

        # Verify start_step switch: at common_step_counter=50 debounce is OFF (ungated); at 51 debounce is ON (gated).
        env.set_command([0.0, 0.0, 0.3])
        idx_lin = env._reward_term_names.index('track_linear_velocity')
        idx_ang = env._reward_term_names.index('track_angular_velocity')
        idx_low = env._reward_term_names.index('track_velocity_low_speed')

        env.common_step_counter = 50
        env._compute_rewards()
        assert float(env._reward_terms[:, idx_lin].min().item()) > 0.0
        assert float(env._training_stepping_gate_sums[3].item()) == pytest.approx(0.0)

        env.common_step_counter = 51
        env._compute_rewards()
        assert float(env._reward_terms[:, idx_lin].abs().max().item()) == 0.0
        assert float(env._reward_terms[:, idx_ang].abs().max().item()) == 0.0
        assert float(env._reward_terms[:, idx_low].abs().max().item()) == 0.0
        assert float(env._training_stepping_gate_sums[2].item()) == pytest.approx(2.0)
        assert float(env._training_stepping_gate_sums[3].item()) == pytest.approx(2.0)

        # 8th consecutive off-ground substep (40ms >= 40ms) confirms lift-off -> debounced resets to 0 -> ungated!
        env._update_contact_state_substep()
        assert float(env._current_air_time[:, 0].amin().item()) == pytest.approx(0.040, abs=1e-5)
        assert float(env._stepping_gate_contact_time[:, 0].abs().max().item()) == 0.0
        env._compute_rewards()
        assert float(env._reward_terms[:, idx_lin].min().item()) > 0.0
        assert float(env._reward_terms[:, idx_ang].min().item()) > 0.0
        assert float(env._training_stepping_gate_sums[3].item()) == pytest.approx(0.0)
    finally:
        env.close()


def test_yaw_vel_std_cpu_warp_parity_and_pure_turn_telemetry():
    """yaw_vel_std narrows only the yaw axis while keeping roll/pitch on ang_vel_std."""
    import math
    from gobot.rl.locomotion.config import VelocityRewardCfg
    from gobot.rl.locomotion.ops.training_log import (
        TrainingStatistics,
        pure_turn_tracking_statistics,
    )
    from gobot.rl.locomotion.presets import Experiment, task_config
    from gobot.rl.locomotion import make_velocity_env

    for bad in (0.0, -0.5, float('nan'), float('inf')):
        with pytest.raises(ValueError, match='yaw_vel_std'):
            VelocityRewardCfg(yaw_vel_std=bad)

    # Pure-turn telemetry (NumPy & Torch) + TrainingStatistics aggregation.
    cmd_np = np.array(
        [[0.0, 0.0, 0.3], [0.0, 0.0, -0.6], [0.4, 0.0, 0.3], [0.0, 0.0, 0.0]],
        dtype=np.float32,
    )
    ang_np = np.array(
        [[0.1, -0.2, 0.15], [0.3, 0.4, -0.40], [0.5, 0.5, 0.25], [0.1, 0.1, 0.0]],
        dtype=np.float32,
    )
    rew_np = np.array([1.2, 1.6, 1.9, 2.0], dtype=np.float32)
    pt_np = pure_turn_tracking_statistics(
        np, command=cmd_np, angular_velocity_body=ang_np, track_angular_reward=rew_np
    )
    pt_th = pure_turn_tracking_statistics(
        torch,
        command=torch.from_numpy(cmd_np),
        angular_velocity_body=torch.from_numpy(ang_np),
        track_angular_reward=torch.from_numpy(rew_np),
    )
    np.testing.assert_allclose(pt_th.numpy(), pt_np, atol=1e-6)
    np.testing.assert_allclose(
        pt_np,
        [1.0, 0.15, 0.05, 1.2, 1.0, -0.40, 0.25, 1.6],
        atol=1e-6,
    )

    cfg = task_config(Experiment(robot='g1', stage='flat'))
    ts = TrainingStatistics(4, 1, ('track_linear_velocity', 'track_angular_velocity'), cfg, 'cpu')
    ts.record(
        torch.zeros(4, 1),
        torch.zeros(4),
        torch.zeros(4, dtype=torch.bool),
        {
            'reward_terms': torch.zeros(4, 2),
            'metrics': torch.zeros(4, 9),
            'reset_reason': torch.zeros(4, dtype=torch.int64),
            'pure_turn_tracking_sums': pt_th,
        },
    )

    class _Dist:
        def reduce(self, values, maximum=False):
            del maximum
            return [float(v) for v in values]

    class _FakeEnv:
        terrain_assignments = (np.zeros(4, dtype=int), np.zeros(4, dtype=int))
        terrain_type_names = ('flat',)
        cfg_obj = cfg

    summary_log = ts.summarize(_Dist(), _FakeEnv())['log']
    assert summary_log['PureTurn/pos_wz_mean'] == pytest.approx(0.15, abs=1e-6)
    assert summary_log['PureTurn/pos_roll_pitch_sq_mean'] == pytest.approx(0.05, abs=1e-6)
    assert summary_log['PureTurn/pos_track_ang_vel_mean'] == pytest.approx(1.2, abs=1e-6)
    assert summary_log['PureTurn/neg_wz_mean'] == pytest.approx(-0.40, abs=1e-6)
    assert summary_log['PureTurn/neg_roll_pitch_sq_mean'] == pytest.approx(0.25, abs=1e-6)
    assert summary_log['PureTurn/neg_track_ang_vel_mean'] == pytest.approx(1.6, abs=1e-6)

    # Exact formula check on CPU backend: (wx^2+wy^2)/0.50 + (wz-cmd_wz)^2/0.25.
    def _eval_cpu(yaw_vel_std):
        c = task_config(Experiment(robot='g1', stage='flat'))
        c.command.source = 'external'
        c.domain_randomization.enabled = False
        c.push_enabled = False
        c.rewards.ang_vel_std = math.sqrt(0.5)
        c.rewards.yaw_vel_std = yaw_vel_std
        env = make_velocity_env(
            c, backend='mujoco-cpu', num_envs=2, seed=7, collect_training_stats=True
        )
        try:
            env.set_command([0.0, 0.0, 0.6])
            state = env.backend.state
            env.backend._arrays['base_quaternion'] = np.array(
                [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=np.float32
            )
            env.backend._arrays['base_angular_velocity'] = np.array(
                [[0.3, -0.4, 0.2], [0.0, 0.0, 0.2]], dtype=np.float32
            )
            env._run_task_runtime(advance_time=False)
            idx_ang = env._reward_term_names.index('track_angular_velocity')
            return np.asarray(state.reward_terms[:, idx_ang], dtype=np.float64).copy(), env._last_pure_turn_tracking.copy()
        finally:
            env.close()

    rew_default, _ = _eval_cpu(None)
    rew_same, _ = _eval_cpu(math.sqrt(0.5))
    rew_narrow, pt_cpu = _eval_cpu(0.5)
    np.testing.assert_allclose(rew_same, rew_default, atol=1e-6)
    expected_default = np.array([
        2.0 * math.exp(-(0.3**2 + 0.4**2 + 0.4**2) / 0.5),
        2.0 * math.exp(-(0.4**2) / 0.5),
    ])
    expected_narrow = np.array([
        2.0 * math.exp(-(0.3**2 + 0.4**2) / 0.5 - (0.4**2) / 0.25),
        2.0 * math.exp(-(0.4**2) / 0.25),
    ])
    np.testing.assert_allclose(rew_default, expected_default, atol=1e-5)
    np.testing.assert_allclose(rew_narrow, expected_narrow, atol=1e-5)
    assert pt_cpu[0] == pytest.approx(2.0)
    assert pt_cpu[1] == pytest.approx(0.4, abs=1e-5)
    assert pt_cpu[2] == pytest.approx(0.25, abs=1e-5)
    assert pt_cpu[3] == pytest.approx(float(expected_narrow.sum()), abs=1e-5)

    if not torch.cuda.is_available():
        return

    # Exact formula & parity check on Warp CUDA backend.
    def _eval_warp(yaw_vel_std):
        c = task_config(Experiment(robot='g1', stage='flat'))
        c.command.source = 'external'
        c.domain_randomization.enabled = False
        c.push_enabled = False
        c.rewards.ang_vel_std = math.sqrt(0.5)
        c.rewards.yaw_vel_std = yaw_vel_std
        env = make_velocity_env(
            c, backend='mujoco-warp', device='cuda:0', num_envs=2, seed=7, collect_training_stats=True
        )
        try:
            env.set_command([0.0, 0.0, 0.6])
            env._arrays['xquat'][:, env._base_body_id] = torch.tensor(
                [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], device='cuda:0'
            )
            env._arrays['cvel'][:, env._base_body_id, :3] = torch.tensor(
                [[0.3, -0.4, 0.2], [0.0, 0.0, 0.2]], device='cuda:0'
            )
            env._compute_rewards()
            idx_ang = env._reward_term_names.index('track_angular_velocity')
            return env._reward_terms[:, idx_ang].detach().cpu().numpy().copy(), env._training_pure_turn_tracking.detach().cpu().numpy().copy()
        finally:
            env.close()

    w_default, _ = _eval_warp(None)
    w_same, _ = _eval_warp(math.sqrt(0.5))
    w_narrow, pt_warp = _eval_warp(0.5)
    np.testing.assert_allclose(w_same, w_default, atol=1e-6)
    np.testing.assert_allclose(w_default, expected_default, atol=1e-5)
    np.testing.assert_allclose(w_narrow, expected_narrow, atol=1e-5)
    np.testing.assert_allclose(pt_warp, pt_cpu, atol=1e-5)
