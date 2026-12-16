"""Bounded, resumable PPO/AMP experiments from Gobot-authored scenes."""
from __future__ import annotations
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import socket
import subprocess
import sys
import time
import traceback
import numpy as np
import torch
from gobot.rl import RslRlVecEnvWrapper
from gobot.rl.common.io import atomic_json
from gobot.rl.locomotion import make_velocity_env
from gobot.rl.locomotion.ops.budget import TrainingBudget
from gobot.rl.locomotion.manifest import (
    build_policy_manifest,
    validate_obs_expansion_source,
    validate_policy,
)
from gobot.rl.locomotion.ppo import rsl_rl_train_cfg
from gobot.rl.locomotion.motion import MotionPriorCfg, ReferenceStateInitializer
from gobot.rl.policy import POLICY_MANIFEST_KEY, policy_manifest_from_checkpoint, write_policy_manifest_sidecar
from gobot.rl.training.rsl_rl_loop import update_policy
from .experiment import RunConfig


_NON_AMP_UNUSED_EXPERIMENT_FIELDS = ('motion_dataset', 'style_weight', 'reference_reset_probability')


def _training_signature_hash(signature_data):
    return hashlib.sha256(json.dumps(signature_data, sort_keys=True, default=str).encode()).hexdigest()


def _canonical_task_identity(cfg):
    task_identity = asdict(cfg)
    task_identity.pop('project_path', None)
    if task_identity.get('terrain_type_proportions') is None:
        task_identity.pop('terrain_type_proportions', None)
    observations = task_identity.get('observations')
    if isinstance(observations, dict):
        # Omit newly introduced backward-compatible defaults so unchanged legacy
        # recipes keep their commit-910f09b training signature while opt-in
        # observation layout changes produce a distinct signature.
        if observations.get('include_base_lin_vel') is True:
            observations.pop('include_base_lin_vel', None)
        if observations.get('critic_include_height_scan') is None:
            observations.pop('critic_include_height_scan', None)
    command = task_identity.get('command')
    if isinstance(command, dict):
        # Omit opt-in Step 2B command sampling defaults so unchanged legacy
        # recipes retain their commit-910f09b training signature.
        if command.get('rel_turn_in_place_envs') == 0.0:
            command.pop('rel_turn_in_place_envs', None)
        if command.get('stand_exit_turn_in_place_prob') == 0.0:
            command.pop('stand_exit_turn_in_place_prob', None)
        if command.get('stand_exit_run_prob') == 0.0:
            command.pop('stand_exit_run_prob', None)
        if (
            isinstance(command.get('stand_exit_run_velocity_x'), (tuple, list))
            and tuple(command['stand_exit_run_velocity_x']) == (1.2, 2.2)
        ):
            command.pop('stand_exit_run_velocity_x', None)
        if command.get('stand_exit_run_start_step') == 0:
            command.pop('stand_exit_run_start_step', None)
        if command.get('turn_in_place_deadband') == 0.2:
            command.pop('turn_in_place_deadband', None)
        if command.get('rel_low_speed_straight_envs') == 0.0:
            command.pop('rel_low_speed_straight_envs', None)
        if (
            isinstance(command.get('low_speed_straight_speed_range'), (tuple, list))
            and tuple(command['low_speed_straight_speed_range']) == (0.08, 0.25)
        ):
            command.pop('low_speed_straight_speed_range', None)
        if command.get('low_speed_straight_start_step') == 0:
            command.pop('low_speed_straight_start_step', None)
        if command.get('rel_low_speed_envs') == 0.0:
            command.pop('rel_low_speed_envs', None)
        if command.get('low_speed_start_step') == 0:
            command.pop('low_speed_start_step', None)
        for key, default_tuple in (
            ('low_speed_mode_probabilities', (0.40, 0.40, 0.10, 0.10)),
            ('low_speed_straight_range', (0.08, 0.30)),
            ('low_speed_turn_range', (0.18, 0.65)),
            ('low_speed_lateral_range', (0.15, 0.28)),
            ('low_speed_mixed_lin_vel_x', (-0.30, 0.40)),
            ('low_speed_mixed_lin_vel_y', (-0.20, 0.20)),
            ('low_speed_mixed_ang_vel_z', (-0.40, 0.40)),
        ):
            if (
                isinstance(command.get(key), (tuple, list))
                and tuple(command[key]) == default_tuple
            ):
                command.pop(key, None)
        if command.get('low_speed_straight_backward_prob') == 0.5:
            command.pop('low_speed_straight_backward_prob', None)
        if command.get('low_speed_min_magnitude') == 0.10:
            command.pop('low_speed_min_magnitude', None)
    rewards = task_identity.get('rewards')
    if isinstance(rewards, dict):
        # Omit opt-in Step 2C low-speed narrow-kernel defaults so unchanged
        # legacy recipes retain their commit-910f09b training signature.
        if rewards.get('track_velocity_low_speed') == 0.0:
            rewards.pop('track_velocity_low_speed', None)
        if rewards.get('low_speed_lin_vel_std') == 0.10:
            rewards.pop('low_speed_lin_vel_std', None)
        if rewards.get('low_speed_ang_vel_std') == 0.15:
            rewards.pop('low_speed_ang_vel_std', None)
        if rewards.get('low_speed_min_command') == 0.04:
            rewards.pop('low_speed_min_command', None)
        if rewards.get('low_speed_max_command') == 0.8:
            rewards.pop('low_speed_max_command', None)
        if rewards.get('low_speed_combine') == 'product':
            rewards.pop('low_speed_combine', None)
        # Omit opt-in Step 2C Group 2 stepping-gate defaults so unchanged
        # legacy recipes retain their commit-910f09b training signature.
        if rewards.get('stepping_gate_time') is None:
            rewards.pop('stepping_gate_time', None)
        if rewards.get('stepping_gate_min_command') == 0.05:
            rewards.pop('stepping_gate_min_command', None)
        if rewards.get('stepping_gate_max_command') == 0.8:
            rewards.pop('stepping_gate_max_command', None)
        if rewards.get('stepping_gate_debounce_s') == 0.0:
            rewards.pop('stepping_gate_debounce_s', None)
        if rewards.get('stepping_gate_debounce_start_step') == 0:
            rewards.pop('stepping_gate_debounce_start_step', None)
        # Omit opt-in Step 2C Group 4 gait-contact-match defaults so unchanged
        # legacy recipes retain their commit-910f09b training signature.
        if rewards.get('gait_contact_match') == 0.0:
            rewards.pop('gait_contact_match', None)
        if rewards.get('gait_stance_lift_penalty') == 1.0:
            rewards.pop('gait_stance_lift_penalty', None)
        if rewards.get('gait_swing_contact_penalty') == 0.5:
            rewards.pop('gait_swing_contact_penalty', None)
        if rewards.get('gait_swing_contact_grace') == 0.20:
            rewards.pop('gait_swing_contact_grace', None)
        if rewards.get('gait_contact_use_debounced') is False:
            rewards.pop('gait_contact_use_debounced', None)
        # Omit opt-in yaw-only tracking std override so unchanged legacy
        # recipes retain their commit-910f09b training signature.
        if rewards.get('yaw_vel_std') is None:
            rewards.pop('yaw_vel_std', None)
        # Omit opt-in pure-turn position anchor defaults so unchanged legacy
        # recipes retain their commit-910f09b training signature.
        if rewards.get('turn_in_place_anchor') == 0.0:
            rewards.pop('turn_in_place_anchor', None)
        if rewards.get('turn_in_place_anchor_deadband') == 0.02:
            rewards.pop('turn_in_place_anchor_deadband', None)
        if rewards.get('turn_in_place_anchor_saturation') == 0.3:
            rewards.pop('turn_in_place_anchor_saturation', None)
        if rewards.get('turn_in_place_anchor_braking_time') == 0.8:
            rewards.pop('turn_in_place_anchor_braking_time', None)
        if rewards.get('turn_in_place_anchor_min_command') == 0.04:
            rewards.pop('turn_in_place_anchor_min_command', None)
        if rewards.get('turn_in_place_anchor_start_step') == 0:
            rewards.pop('turn_in_place_anchor_start_step', None)
        # Omit opt-in straight-motion heading anchor defaults so unchanged
        # legacy recipes retain their commit-910f09b training signature.
        if rewards.get('straight_heading_anchor') == 0.0:
            rewards.pop('straight_heading_anchor', None)
        if rewards.get('straight_heading_anchor_deadband') == 0.05:
            rewards.pop('straight_heading_anchor_deadband', None)
        if rewards.get('straight_heading_anchor_saturation') == 0.80:
            rewards.pop('straight_heading_anchor_saturation', None)
        if rewards.get('straight_heading_anchor_settling_time') == 0.5:
            rewards.pop('straight_heading_anchor_settling_time', None)
        if rewards.get('straight_heading_anchor_min_command') == 0.05:
            rewards.pop('straight_heading_anchor_min_command', None)
        if rewards.get('straight_heading_anchor_start_step') == 0:
            rewards.pop('straight_heading_anchor_start_step', None)
        # Omit opt-in pure-turn velocity-tracking kernel defaults so unchanged
        # legacy recipes retain their commit-910f09b training signature.
        if rewards.get('track_turn_in_place') == 0.0:
            rewards.pop('track_turn_in_place', None)
        if rewards.get('turn_in_place_lin_vel_std') == 0.10:
            rewards.pop('turn_in_place_lin_vel_std', None)
        if rewards.get('turn_in_place_ang_vel_std') == 0.25:
            rewards.pop('turn_in_place_ang_vel_std', None)
        if rewards.get('turn_in_place_min_command') == 0.04:
            rewards.pop('turn_in_place_min_command', None)
        if rewards.get('turn_in_place_max_command') is None:
            rewards.pop('turn_in_place_max_command', None)
        if rewards.get('turn_in_place_combine') == 'product':
            rewards.pop('turn_in_place_combine', None)
        # Omit opt-in causal 1-cycle velocity-tracking defaults so unchanged
        # legacy recipes retain their commit-910f09b training signature.
        if rewards.get('track_velocity_cycle_mean') == 0.0:
            rewards.pop('track_velocity_cycle_mean', None)
        if rewards.get('cycle_mean_lin_vel_std') == 0.10:
            rewards.pop('cycle_mean_lin_vel_std', None)
        if rewards.get('cycle_mean_ang_vel_std') == 0.15:
            rewards.pop('cycle_mean_ang_vel_std', None)
        if rewards.get('cycle_mean_min_command') == 0.04:
            rewards.pop('cycle_mean_min_command', None)
        if rewards.get('cycle_mean_max_command') == 0.8:
            rewards.pop('cycle_mean_max_command', None)
        if rewards.get('cycle_mean_max_vx') is None:
            rewards.pop('cycle_mean_max_vx', None)
        if rewards.get('cycle_mean_combine') == 'product':
            rewards.pop('cycle_mean_combine', None)
        if rewards.get('cycle_mean_default_period_s') == 0.65:
            rewards.pop('cycle_mean_default_period_s', None)
        if rewards.get('cycle_mean_min_steps') == 20:
            rewards.pop('cycle_mean_min_steps', None)
        if rewards.get('cycle_mean_max_steps') == 60:
            rewards.pop('cycle_mean_max_steps', None)
    gait_clock = task_identity.get('gait_clock')
    if isinstance(gait_clock, dict) and gait_clock.get('enabled') is False:
        task_identity.pop('gait_clock', None)
    elif isinstance(gait_clock, dict):
        if gait_clock.get('turn_period') is None and gait_clock.get('turn_fast_period') is None:
            gait_clock.pop('turn_period', None)
            gait_clock.pop('turn_fast_period', None)
            gait_clock.pop('turn_yaw_range', None)
        if float(gait_clock.get('run_launch_clock_s', 0.0)) == 0.0:
            gait_clock.pop('run_launch_clock_s', None)
    return task_identity


def resolve_action_std_bounds(
    exp: RunConfig,
    iteration: int,
    *,
    default_range: tuple[float, float] = (1.0e-6, 1.0e6),
) -> tuple[float, float, bool]:
    """Return ``(min_std, max_std, active)`` for the given PPO iteration.

    Before ``exp.action_std_bounds_start_iteration`` (or when neither
    ``minimum_action_std`` nor ``maximum_action_std_schedule`` is configured),
    returns ``(default_range[0], default_range[1], False)``.
    """
    has_bounds = (
        exp.minimum_action_std is not None
        or exp.maximum_action_std_schedule is not None
    )
    if not has_bounds or iteration < exp.action_std_bounds_start_iteration:
        return (float(default_range[0]), float(default_range[1]), False)
    lo = float(exp.minimum_action_std) if exp.minimum_action_std is not None else float(default_range[0])
    schedule = exp.maximum_action_std_schedule
    if schedule is None:
        hi = float(default_range[1])
    elif iteration <= schedule[0][0]:
        hi = float(schedule[0][1])
    elif iteration >= schedule[-1][0]:
        hi = float(schedule[-1][1])
    else:
        hi = float(schedule[-1][1])
        for (i0, v0), (i1, v1) in zip(schedule[:-1], schedule[1:]):
            if i0 <= iteration <= i1:
                alpha = (iteration - i0) / float(i1 - i0)
                hi = float(v0 + alpha * (v1 - v0))
                break
    return (lo, max(lo, hi), True)


def _effective_distribution_std(distribution) -> torch.Tensor:
    std_range = getattr(distribution, 'std_range', (1.0e-6, 1.0e6))
    lo, hi = float(std_range[0]), float(std_range[1])
    std_type = getattr(distribution, 'std_type', None)
    if std_type == 'scalar' and hasattr(distribution, 'std_param'):
        return distribution.std_param.detach().clamp(lo, hi)
    if std_type == 'log' and hasattr(distribution, 'log_std_param'):
        log_range = getattr(distribution, 'log_std_range', (math.log(lo), math.log(hi)))
        return torch.exp(distribution.log_std_param.detach().clamp(float(log_range[0]), float(log_range[1])))
    return distribution.std.detach()


def apply_action_std_bounds(
    distribution,
    bounds: tuple[float, float],
    *,
    clamp_param: bool = True,
) -> torch.Tensor:
    """Configure GaussianDistribution ``std_range`` (and optionally clamp params in place).

    Updating ``std_range`` before rollout ensures rollout sampling AND every
    PPO minibatch forward pass (``log_prob``, ``entropy``, ``kl_divergence``)
    evaluate the exact bounded distribution. Clamping the underlying parameter
    prevents it from drifting outside the active interval where ``clamp`` has
    zero gradient.
    """
    lo, hi = max(float(bounds[0]), 1.0e-6), max(float(bounds[1]), 1.0e-6)
    if hi < lo:
        hi = lo
    log_lo, log_hi = float(math.log(lo)), float(math.log(hi))
    distribution.std_range = [lo, hi]
    distribution.log_std_range = [log_lo, log_hi]
    if clamp_param:
        std_type = getattr(distribution, 'std_type', None)
        with torch.no_grad():
            if std_type == 'scalar' and hasattr(distribution, 'std_param'):
                distribution.std_param.clamp_(lo, hi)
            elif std_type == 'log' and hasattr(distribution, 'log_std_param'):
                distribution.log_std_param.clamp_(log_lo, log_hi)
    return _effective_distribution_std(distribution).clone()


def _build_training_signature_data(exp, cfg, effective_agent_config, *, backend, use_amp, terrain_sha256=None):
    task_identity = _canonical_task_identity(cfg)
    semantic = exp.metadata()
    for name in ('num_envs', 'iterations', 'hours', 'budget_hours', 'save_interval',
                 'eval_interval', 'eval_envs', 'eval_steps', 'eval_seed'):
        semantic.pop(name, None)
    if not use_amp and exp.recipe != 'amp':
        for name in _NON_AMP_UNUSED_EXPERIMENT_FIELDS:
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
    agent_identity = deepcopy(effective_agent_config)
    mp_cfg = agent_identity.get('algorithm', {}).get('motion_prior_cfg') if isinstance(agent_identity, dict) else None
    use_terminal_bootstrap = bool(use_amp)
    if isinstance(mp_cfg, dict):
        use_terminal_bootstrap = bool(use_amp and mp_cfg.get('terminal_value_bootstrap', True))
        if mp_cfg.get('prior_mode', 'legacy_two_head') == 'legacy_two_head':
            for key, default in (
                ('prior_mode', 'legacy_two_head'),
                ('hidden_dims', (512, 256)),
                ('activation', 'elu'),
                ('trunk_weight_decay', 0.0),
                ('head_weight_decay', 0.0),
                ('terminal_value_bootstrap', True),
                ('terrain_level_scaling', True),
                ('step_dt', None),
                ('stand_threshold', 0.05),
                ('run_speed', 1.2),
                ('stop_label_hold_time', 0.6),
                ('mirror_discriminator_batches', False),
            ):
                value = mp_cfg.get(key)
                if value == default or (key == 'hidden_dims' and tuple(value or ()) == default):
                    mp_cfg.pop(key, None)
    return {'experiment': semantic, 'task': task_identity,
            'backend': backend, 'agent': agent_identity, 'contact_timing': 'physics_dt',
            'transition_observation_noise': False,
            'sampling': 'shared_torch_generator' if backend == 'mujoco-warp' else 'numpy',
            'state_timing': 'mjlab_pre_forward_rewards', 'reward_numerics': 'weighted_nonfinite_to_zero',
            'timeout_bootstrap': 'terminal_value' if use_terminal_bootstrap else 'rollout_value',
            'reset_actuator_targets': 'zero',
            'terrain_sha256': terrain_sha256}


def _matches_resume_signature(saved_info, signature, signature_data, *, use_amp, exp):
    saved_signature = saved_info.get('training_signature')
    if saved_signature == signature:
        return True
    if use_amp or exp.recipe == 'amp' or not saved_signature:
        return False
    saved_experiment = saved_info.get('experiment')
    if not isinstance(saved_experiment, dict) or saved_experiment.get('reference_reset_probability'):
        return False
    # Legacy non-AMP checkpoints hashed unused AMP experiment fields before
    # velocity/gait presets dropped them; recompute using current settings plus
    # only those three unused fields from the checkpoint.
    legacy_experiment = dict(signature_data['experiment'])
    for name in _NON_AMP_UNUSED_EXPERIMENT_FIELDS:
        if name in saved_experiment:
            legacy_experiment[name] = saved_experiment[name]
    return saved_signature == _training_signature_hash({**signature_data, 'experiment': legacy_experiment})


def agent_config(exp, *, experiment_name='velocity'):
    """Return independent PPO/AMP settings for the built-in experiment recipe."""
    config = rsl_rl_train_cfg(experiment_name=experiment_name, obs_normalization=True)
    for name in ('max_iterations', 'save_interval', 'clip_actions'):
        config.pop(name)
    config['actor']['distribution_cfg']['init_std'] = exp.initial_action_std
    config['algorithm'].update(
        learning_rate=exp.learning_rate,
        schedule='adaptive', entropy_coef=exp.entropy_coef)
    if exp.use_symmetry_augmentation or exp.symmetry_mirror_loss_coeff > 0.0:
        config['algorithm']['symmetry_cfg'] = {
            'data_augmentation_func': 'gobot.rl.locomotion.symmetry:locomotion_symmetry_augmentation',
            'use_data_augmentation': bool(exp.use_symmetry_augmentation),
            'use_mirror_loss': bool(exp.symmetry_mirror_loss_coeff > 0.0),
            'mirror_loss_coeff': float(exp.symmetry_mirror_loss_coeff),
        }
    if exp.recipe == 'amp':
        dataset = Path(exp.motion_dataset)
        config['algorithm'].update(
            class_name='gobot.rl.locomotion.amp:MotionPriorPPO',
            motion_prior_cfg=asdict(MotionPriorCfg(
                dataset=str(dataset.resolve()), weight=exp.style_weight, seed=exp.seed)))
    return config


def validate_agent_config(exp, config):
    """Check the custom runner's contracts before constructing a physics world.

    This loop owns iteration limits, checkpoint cadence and action clipping.
    Accepting RSL runner fields the loop never reads would silently ignore
    part of the requested recipe.
    """
    if not isinstance(config, dict):
        raise ValueError('agent configuration must be an object')
    configurable = {'actor', 'critic', 'algorithm', 'num_steps_per_env', 'obs_groups', 'experiment_name'}
    for name in config:
        if name not in configurable:
            target = {'max_iterations': 'experiment.iterations',
                      'save_interval': 'experiment.save_interval',
                      'clip_actions': 'env.action_clip'}.get(name)
            detail = f'; configure {target} instead' if target else '; use a custom TrainingSpec for another runner'
            raise ValueError(f'agent.{name} is not used by the locomotion training loop{detail}')

    def finite_values(value, path='agent'):
        if isinstance(value, dict):
            for key, item in value.items():
                finite_values(item, f'{path}.{key}')
        elif isinstance(value, (tuple, list)):
            for index, item in enumerate(value):
                finite_values(item, f'{path}[{index}]')
        elif isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f'{path} must be finite')
    finite_values(config)

    def positive_integer(value, name):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f'{name} must be a positive integer')

    def positive_number(value, name):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f'{name} must be finite and positive')

    positive_integer(config.get('num_steps_per_env'), 'num_steps_per_env')
    distribution = config.get('actor', {}).get('distribution_cfg', {})
    if (distribution.get('class_name') not in {
            'rsl_rl.modules.GaussianDistribution', 'rsl_rl.modules:GaussianDistribution'}
            or distribution.get('std_type') not in {'scalar', 'log'}):
        raise ValueError('the locomotion trainer requires a scalar or log GaussianDistribution')
    positive_number(distribution.get('init_std'), 'agent.actor.distribution_cfg.init_std')
    algorithm = config.get('algorithm', {})
    for name in ('num_learning_epochs', 'num_mini_batches'):
        positive_integer(algorithm.get(name), f'agent.algorithm.{name}')
    for name in ('learning_rate', 'max_grad_norm'):
        positive_number(algorithm.get(name), f'agent.algorithm.{name}')
    for name in ('gamma', 'lam', 'clip_param'):
        value = algorithm.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
            raise ValueError(f'agent.algorithm.{name} must be between zero and one')
    if int(os.environ.get('WORLD_SIZE', '1')) > 1 and algorithm.get('class_name') not in {
            'rsl_rl.algorithms.PPO'}:
        raise ValueError('synchronized locomotion training supports PPO; AMP discriminator synchronization is not enabled')
    if algorithm.get('class_name') not in {
            'rsl_rl.algorithms.PPO',
            'gobot.rl.locomotion.amp:MotionPriorPPO'}:
        raise ValueError('locomotion training requires RSL-RL PPO or the explicit AMP extension')
    if 'motion_prior_cfg' in algorithm:
        MotionPriorCfg(**algorithm['motion_prior_cfg'])
    symmetry_cfg = algorithm.get('symmetry_cfg')
    if symmetry_cfg is not None:
        if not isinstance(symmetry_cfg, dict):
            raise ValueError('agent.algorithm.symmetry_cfg must be an object or None')
        if not symmetry_cfg.get('data_augmentation_func'):
            raise ValueError('agent.algorithm.symmetry_cfg.data_augmentation_func is required')
        for flag in ('use_data_augmentation', 'use_mirror_loss'):
            if flag in symmetry_cfg and not isinstance(symmetry_cfg[flag], bool):
                raise ValueError(f'agent.algorithm.symmetry_cfg.{flag} must be a boolean')
        coeff = symmetry_cfg.get('mirror_loss_coeff', 0.0)
        if isinstance(coeff, bool) or not isinstance(coeff, (int, float)) or not math.isfinite(coeff) or coeff < 0:
            raise ValueError('agent.algorithm.symmetry_cfg.mirror_loss_coeff must be finite and nonnegative')


def validate_task_config(exp, cfg, agent=None):
    """Validate state and action contracts required by this PPO/AMP workflow."""
    import math
    if not math.isfinite(cfg.physics_dt) or cfg.physics_dt <= 0:
        raise ValueError('env.physics_dt must be finite and positive')
    if isinstance(cfg.decimation, bool) or not isinstance(cfg.decimation, int) or cfg.decimation < 1:
        raise ValueError('env.decimation must be a positive integer')
    uses_amp = exp.recipe == 'amp' or (
        isinstance(agent, dict) and 'motion_prior_cfg' in agent.get('algorithm', {})
    )
    if uses_amp and not cfg.capture_transitions:
        raise ValueError('AMP requires env.capture_transitions=true for motion transitions')
    if uses_amp and not cfg.state_link_names:
        raise ValueError('AMP requires non-empty env.state_link_names for motion features')


def restore_rng(rng, device):
    random.setstate(rng['python'])
    np.random.set_state(rng['numpy'])
    torch.set_rng_state(rng['torch'].cpu())
    if rng['cuda'] is not None:
        torch.cuda.set_rng_state(rng['cuda'].cpu(), device)


def build_algorithm(environment, config, device, distributed):
    """Construct RSL-RL directly: this module already owns the training loop."""
    from rsl_rl.utils import resolve_callable
    config = deepcopy(config)
    config['multi_gpu'] = distributed.algorithm_config
    algorithm_class = resolve_callable(config['algorithm']['class_name'])
    algorithm = algorithm_class.construct_algorithm(environment.get_observations(), environment, config, device)
    return algorithm


def _evaluate_checkpoint(exp, candidate, output, *, distributed, backend, budget,
                         budget_file, stop_requested, report, completed, iteration, evaluation_command):
    """Evaluate on rank 0 while every worker participates in stop checks."""
    process = stream = None

    def start():
        nonlocal process, stream
        command = [*evaluation_command,
                   '--checkpoint', str(candidate), '--output', str(output),
                   '--seed', str(exp.eval_seed), '--steps', str(exp.eval_steps),
                   '--num-envs', str(exp.eval_envs), '--device', distributed.device,
                   '--backend', backend, '--budget-file', str(budget_file.resolve()),
                   '--budget-parent-pid', str(os.getpid())]
        environ = {key: value for key, value in os.environ.items()
                   if key not in {'RANK', 'LOCAL_RANK', 'WORLD_SIZE', 'LOCAL_WORLD_SIZE',
                                  'GROUP_RANK', 'ROLE_RANK', 'ROLE_WORLD_SIZE', 'MASTER_ADDR', 'MASTER_PORT'}}
        stream = (candidate.parent / 'evaluation.log').open('a', buffering=1)
        process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, env=environ)

    def poll():
        try:
            result = process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            result = None
        budget.update(updates=completed, last_iteration=iteration)
        report('evaluating', checkpoint=str(candidate))
        return result

    try:
        distributed.on_main(start)
        while True:
            reason = distributed.stop_reason(stop_requested(), budget)
            if reason:
                return None, reason
            result = distributed.on_main(poll)
            if result is not None:
                if result:
                    raise RuntimeError(f'evaluator exited {result}; see {candidate.parent / "evaluation.log"}')
                return distributed.on_main(lambda: json.loads(output.read_text())), None
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        if stream is not None:
            stream.close()


def expand_actor_state_dict_for_obs_prefix(
    source_actor_state: dict[str, torch.Tensor],
    target_actor_state: dict[str, torch.Tensor],
    *,
    source_obs_dim: int,
    target_obs_dim: int,
    normalizer_max_count: int = 1_000_000,
) -> dict[str, torch.Tensor]:
    """Migrate a prefix-compatible actor state_dict into an expanded observation space.

    The first MLP layer copies columns ``[:, :source_obs_dim]`` verbatim and zero-initializes
    the newly appended columns ``[:, source_obs_dim:target_obs_dim]`` so step-0 deterministic
    actions match the source policy regardless of appended values. The freshly initialized
    action distribution parameters from ``target_actor_state`` are preserved so warm-start
    and from-scratch runs share an identical exploration schedule. Observation normalizer
    statistics are copied for ``[:source_obs_dim]`` and ``count`` is capped at
    ``normalizer_max_count`` so new dimensions can adapt smoothly.
    """
    if source_obs_dim <= 0 or target_obs_dim <= source_obs_dim:
        raise ValueError(
            f"invalid obs expansion dimensions: source={source_obs_dim}, target={target_obs_dim}"
        )
    if isinstance(normalizer_max_count, bool) or int(normalizer_max_count) < 1:
        raise ValueError("normalizer_max_count must be a positive integer")
    src_keys = set(source_actor_state.keys())
    dst_keys = set(target_actor_state.keys())
    if src_keys != dst_keys:
        raise ValueError(
            f"actor_state_dict keys mismatch for obs expansion: "
            f"missing={sorted(dst_keys - src_keys)}, extra={sorted(src_keys - dst_keys)}"
        )

    expanded: dict[str, torch.Tensor] = {}
    for key, dst in target_actor_state.items():
        if key.startswith("distribution."):
            expanded[key] = dst.clone()
            continue
        src = source_actor_state[key]
        if key == "mlp.0.weight":
            if (
                src.ndim != 2
                or dst.ndim != 2
                or src.shape[0] != dst.shape[0]
                or src.shape[1] != source_obs_dim
                or dst.shape[1] != target_obs_dim
            ):
                raise ValueError(
                    f"incompatible mlp.0.weight shapes for obs expansion: "
                    f"source={tuple(src.shape)}, target={tuple(dst.shape)}"
                )
            weight = torch.zeros_like(dst)
            weight[:, :source_obs_dim].copy_(src.to(device=dst.device, dtype=dst.dtype))
            expanded[key] = weight
        elif key in ("obs_normalizer._mean", "obs_normalizer._var", "obs_normalizer._std"):
            if src.shape != (1, source_obs_dim) or dst.shape != (1, target_obs_dim):
                raise ValueError(
                    f"incompatible {key} shapes for obs expansion: "
                    f"source={tuple(src.shape)}, target={tuple(dst.shape)}"
                )
            tensor = torch.zeros_like(dst) if key == "obs_normalizer._mean" else torch.ones_like(dst)
            tensor[:, :source_obs_dim].copy_(src.to(device=dst.device, dtype=dst.dtype))
            expanded[key] = tensor
        elif key == "obs_normalizer.count":
            capped = min(int(src.item()), int(normalizer_max_count))
            expanded[key] = torch.tensor(capped, dtype=dst.dtype, device=dst.device)
        else:
            if src.shape != dst.shape:
                raise ValueError(
                    f"incompatible actor tensor {key!r} shapes: "
                    f"source={tuple(src.shape)}, target={tuple(dst.shape)}"
                )
            expanded[key] = src.to(device=dst.device, dtype=dst.dtype).clone()
    return expanded


def warmup_expanded_obs_normalizer(
    alg,
    wrapper: RslRlVecEnvWrapper,
    *,
    source_obs_dim: int,
    target_obs_dim: int,
    warmup_steps: int,
    distributed,
) -> dict:
    """Calibrate only the newly appended observation normalizer slice on live rollouts.

    Runs deterministic actions without mutating the source prefix statistics or advancing
    ``obs_normalizer.count``. Caller is responsible for restoring environment state after
    warmup so iteration 0 starts clean.
    """
    if isinstance(warmup_steps, bool) or int(warmup_steps) < 1:
        raise ValueError("warmup_steps must be a positive integer")
    normalizer = getattr(alg.actor, "obs_normalizer", None)
    if not getattr(alg.actor, "obs_normalization", False) or normalizer is None:
        raise ValueError("obs-expansion warmup requires actor obs_normalization=True")
    new_dim = int(target_obs_dim - source_obs_dim)
    if new_dim <= 0:
        raise ValueError(f"invalid expanded slice [{source_obs_dim}:{target_obs_dim}]")

    was_training = bool(alg.actor.training)
    alg.actor.eval()
    device = normalizer._mean.device
    sum_x = torch.zeros(new_dim, dtype=torch.float64, device=device)
    sum_x2 = torch.zeros(new_dim, dtype=torch.float64, device=device)
    local_samples = 0
    try:
        with torch.inference_mode():
            obs = wrapper.get_observations()
            for _ in range(int(warmup_steps)):
                tail = obs["actor"][..., source_obs_dim:target_obs_dim].detach().to(
                    device=device, dtype=torch.float64
                )
                if not bool(torch.isfinite(tail).all()):
                    raise ValueError("non-finite expanded observations encountered during normalizer warmup")
                sum_x.add_(tail.sum(dim=0))
                sum_x2.add_((tail * tail).sum(dim=0))
                local_samples += int(tail.shape[0])
                action = alg.actor(obs, stochastic_output=False)
                obs, _, _, _ = wrapper.step(action)
    finally:
        alg.actor.train(was_training)

    packed = torch.cat((sum_x, sum_x2, torch.tensor([float(local_samples)], dtype=torch.float64, device=device)))
    reduced = distributed.reduce(packed)
    reduced_t = torch.as_tensor(reduced, dtype=torch.float64, device=device)
    total_samples = float(reduced_t[-1].item())
    if total_samples <= 0.0:
        raise ValueError("obs-expansion normalizer warmup collected zero samples")
    mean = reduced_t[:new_dim] / total_samples
    var = torch.clamp(reduced_t[new_dim : 2 * new_dim] / total_samples - mean * mean, min=0.0)
    std = torch.sqrt(var)
    if not bool(torch.isfinite(mean).all() and torch.isfinite(std).all()):
        raise ValueError("non-finite normalizer statistics computed during obs-expansion warmup")

    with torch.no_grad():
        normalizer._mean[:, source_obs_dim:target_obs_dim].copy_(mean.to(dtype=normalizer._mean.dtype))
        normalizer._var[:, source_obs_dim:target_obs_dim].copy_(var.to(dtype=normalizer._var.dtype))
        normalizer._std[:, source_obs_dim:target_obs_dim].copy_(std.to(dtype=normalizer._std.dtype))

    return {
        "warmup_steps": int(warmup_steps),
        "total_samples": int(round(total_samples)),
        "mean_min": float(mean.min().item()),
        "mean_max": float(mean.max().item()),
        "std_min": float(std.min().item()),
        "std_max": float(std.max().item()),
        "normalizer_count": int(normalizer.count.item()),
    }


def run(exp: RunConfig, directory, *, backend='mujoco-warp', device=None, budget_file=None,
        task_cfg, resume=None, initialize=None, fork_from=None,
        initialize_obs_expansion: bool = False,
        obs_expansion_warmup_steps: int = 50,
        obs_expansion_normalizer_max_count: int = 1_000_000,
        no_eval=True, agent_cfg=None,
        terrain_reference=None, evaluation_command=()):
    """Train velocity PPO, one environment batch per process under torchrun.

    RSL-RL synchronizes PPO gradients, adaptive learning rates and observation
    statistics. Checkpoints keep a shared algorithm and each worker's curriculum
    and RNG state. Resuming restarts physics episodes, as on a single GPU.
    """
    from contextlib import ExitStack
    from gobot.rl.common.distributed import cpu_state
    from gobot.rl.training.distributed import DistributedTraining
    from .ops.training_log import TrainingStatistics, format_training_log

    if backend not in {'mujoco-cpu', 'mujoco-warp'}:
        raise ValueError(f'unsupported locomotion training backend {backend!r}')
    if not no_eval and not evaluation_command:
        raise ValueError('evaluation requires an explicit evaluation_command')
    if terrain_reference is not None and (exp.stage != 'rough' or exp.recipe != 'baseline'):
        raise ValueError('--terrain-reference requires rough baseline training')
    if sum(bool(source) for source in (resume, initialize, fork_from)) > 1:
        raise ValueError('choose at most one of resume, initialize, or fork_from')
    if initialize_obs_expansion:
        if not initialize:
            raise ValueError('initialize_obs_expansion requires initialize')
        if isinstance(obs_expansion_warmup_steps, bool) or int(obs_expansion_warmup_steps) < 0:
            raise ValueError('obs_expansion_warmup_steps must be a non-negative integer')
        if (
            isinstance(obs_expansion_normalizer_max_count, bool)
            or int(obs_expansion_normalizer_max_count) < 1
        ):
            raise ValueError('obs_expansion_normalizer_max_count must be a positive integer')
    cfg = deepcopy(task_cfg)
    config = deepcopy(agent_cfg) if agent_cfg is not None else agent_config(exp, experiment_name=cfg.name)
    validate_agent_config(exp, config)
    validate_task_config(exp, cfg, config)
    effective_agent_config = deepcopy(config)
    distributed = DistributedTraining.from_environment(device or ('cuda:0' if backend == 'mujoco-warp' else 'cpu'))
    device = distributed.device
    seed = exp.seed + distributed.rank
    directory = Path(directory)
    budget_file = Path(budget_file or directory / 'gpu_budget.json')
    status = {'state': 'starting', 'pid': os.getpid(), 'host': socket.gethostname(),
              'started_unix': time.time(), 'pid_namespace': os.readlink('/proc/self/ns/pid'),
              'process_start_ticks': Path('/proc/self/stat').read_text().split()[21],
              'experiment': exp.metadata(), 'world_size': distributed.world_size,
              'num_envs_per_rank': exp.num_envs, 'total_num_envs': exp.num_envs * distributed.world_size}
    stop_requested = False

    def stop(*_):
        nonlocal stop_requested
        stop_requested = True

    old_signals = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    for sig in old_signals:
        signal.signal(sig, stop)
    budget = env = wrapper = trace = None
    iteration = -1
    best = last_validation = None
    completed = 0
    reason = 'iterations'
    prepared = False
    resources = ExitStack()

    def report(state, **values):
        if distributed.main and prepared:
            status.update(state=state, heartbeat_unix=time.time(), iteration=iteration, **values)
            atomic_json(directory / 'status.json', status)

    def prepare():
        nonlocal budget, prepared
        if directory.is_dir() and any(directory.iterdir()) and resume is None:
            raise ValueError(f'output directory is not empty: {directory}; choose a new output or resume explicitly')
        directory.mkdir(parents=True, exist_ok=True)
        prepared = True
        report('starting')
        budget = TrainingBudget(
            budget_file, total_hours=exp.budget_hours, run_hours=exp.hours * distributed.world_size,
            allocated_gpus=distributed.world_size,
            metadata={'task': cfg.name, 'stage': exp.stage, 'log_dir': str(directory)})
        atomic_json(directory / 'experiment.json', exp.metadata())
        config_payload = {
            'experiment': exp.metadata(), 'task': asdict(cfg), 'ppo': effective_agent_config,
            'world_size': distributed.world_size,
            'num_envs_per_rank': exp.num_envs, 'total_num_envs': exp.num_envs * distributed.world_size}
        if fork_from is not None:
            config_payload['fork_from'] = str(Path(fork_from).resolve())
        if initialize is not None:
            config_payload['initialize'] = str(Path(initialize).resolve())
            if initialize_obs_expansion:
                config_payload['initialize_obs_expansion'] = {
                    'enabled': True,
                    'warmup_steps': int(obs_expansion_warmup_steps),
                    'normalizer_max_count': int(obs_expansion_normalizer_max_count),
                }
        atomic_json(directory / 'config.json', config_payload)

    try:
        distributed.initialize()
        distributed.on_main(prepare)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
        if backend == 'mujoco-warp':
            import warp as wp
            resources.enter_context(wp.ScopedDevice(device))
        env = make_velocity_env(cfg, backend=backend, num_envs=exp.num_envs, device=device,
                                seed=seed, collect_step_extras=False, collect_training_stats=True,
                                **({'reset_on_create': False} if backend == 'mujoco-warp' else {}))
        terrain_info = None
        if terrain_reference is not None:
            from .terrain_reference import load, verify_environment, assignment_digest
            terrain_data = distributed.on_main(lambda: load(terrain_reference))
            error = None
            try:
                verify_environment(env, terrain_data)
            except Exception as caught:
                error = caught
            distributed.check_error(error, phase='training terrain')
            levels, types = env.terrain_assignments
            if isinstance(levels, torch.Tensor):
                levels, types = levels.cpu().numpy(), types.cpu().numpy()
            assignments = distributed.gather(assignment_digest(levels, types))
            terrain_info = {'sha256': terrain_data['sha256'], 'seed': terrain_data['seed'],
                            'initial_assignments': assignments}
            distributed.on_main(lambda: atomic_json(directory / 'terrain.json', terrain_info))
            distributed.on_main(lambda: atomic_json(directory / 'training_terrain.json', terrain_data))
        if backend == 'mujoco-warp':
            env.reset()
        elif terrain_reference is not None:
            env.reset(seed=seed)
        use_amp = 'motion_prior_cfg' in config['algorithm']
        wrapper = RslRlVecEnvWrapper(env, device=device)
        manifest = build_policy_manifest(wrapper, cfg, config, Path(cfg.project_path))
        alg = build_algorithm(wrapper, config, device, distributed)
        if use_amp:
            from .motion import MotionFeatureSpec
            if alg.reference.feature_spec != MotionFeatureSpec(cfg.joint_names, cfg.state_link_names):
                raise ValueError('motion feature layout does not match the task joint/link order')
            if not math.isclose(alg.reference.dt, env.step_dt, rel_tol=0., abs_tol=1.e-8):
                raise ValueError('motion dataset timestep does not match the control timestep')
        if exp.reference_reset_probability:
            if backend != 'mujoco-warp' or not exp.stage.startswith('flat'):
                raise ValueError('reference reset requires flat Warp training and a matching motion dataset')
            library = alg.reference if use_amp else exp.motion_dataset
            env.set_reference_initializer(ReferenceStateInitializer(
                library, device=device, probability=exp.reference_reset_probability))
            env.reset(seed=seed)
        signature_data = _build_training_signature_data(
            exp, cfg, effective_agent_config, backend=backend, use_amp=use_amp,
            terrain_sha256=terrain_info['sha256'] if terrain_info else None)
        signature = _training_signature_hash(signature_data)
        distributed.on_main(lambda: atomic_json(directory / 'training_signature.json', {'signature': signature}))
        if use_amp and alg.reference.metadata['robot_digest'] != manifest.scene_digest:
            raise ValueError('reference dataset physics differs from authored robot')
        first = 0
        obs_expansion_summary = None
        if resume or initialize or fork_from:
            source_path = resume or fork_from or initialize
            payload = torch.load(source_path, map_location='cpu', weights_only=False)
            source_manifest = policy_manifest_from_checkpoint(payload)
            if initialize and initialize_obs_expansion:
                expansion_info = validate_obs_expansion_source(
                    source_manifest,
                    env,
                    cfg,
                    target_model_cfg=manifest.model,
                )
                expanded_actor = expand_actor_state_dict_for_obs_prefix(
                    payload['actor_state_dict'],
                    alg.actor.state_dict(),
                    source_obs_dim=expansion_info['source_obs_dim'],
                    target_obs_dim=expansion_info['target_obs_dim'],
                    normalizer_max_count=obs_expansion_normalizer_max_count,
                )
                alg.actor.load_state_dict(expanded_actor)
                warmup_summary = None
                if int(obs_expansion_warmup_steps) > 0:
                    pre_warmup_state = deepcopy(wrapper.training_state_dict())
                    warmup_summary = warmup_expanded_obs_normalizer(
                        alg,
                        wrapper,
                        source_obs_dim=expansion_info['source_obs_dim'],
                        target_obs_dim=expansion_info['target_obs_dim'],
                        warmup_steps=int(obs_expansion_warmup_steps),
                        distributed=distributed,
                    )
                    wrapper.load_training_state_dict(pre_warmup_state)
                obs_expansion_summary = {
                    'source_checkpoint': str(Path(initialize).resolve()),
                    'source_obs_dim': expansion_info['source_obs_dim'],
                    'target_obs_dim': expansion_info['target_obs_dim'],
                    'appended_fields': list(expansion_info['appended_fields']),
                    'normalizer_max_count': int(obs_expansion_normalizer_max_count),
                    'warmup': warmup_summary,
                }
                distributed.on_main(
                    lambda: atomic_json(directory / 'obs_expansion_init.json', obs_expansion_summary)
                )
            else:
                validate_policy(
                    source_manifest,
                    env,
                    cfg,
                    allow_fork_run_launch_clock_change=bool(fork_from),
                )
                if resume or fork_from:
                    info = payload['infos']
                    if resume and not _matches_resume_signature(info, signature, signature_data, use_amp=use_amp, exp=exp):
                        raise ValueError('resume configuration signature changed; use initialize or fork_from to start a new experiment')
                    if info.get('world_size') != distributed.world_size or info.get('num_envs_per_rank') != exp.num_envs:
                        mode = 'resume' if resume else 'fork_from'
                        raise ValueError(f'{mode} requires the same world size and num_envs per rank; use initialize to start a new experiment')
                    if len(info['rank_states']) != distributed.world_size:
                        raise ValueError('checkpoint is missing worker states')
                    alg.load(payload, None, True)
                    local_state = info['rank_states'][distributed.rank]
                    wrapper.load_training_state_dict(local_state['env_state'])
                    restore_rng(local_state['rng'], device)
                    first = int(payload['iter']) + 1
                    if resume:
                        best = info.get('best_score')
                        last_validation = info.get('validation')
                else:
                    distribution_state = deepcopy(alg.actor.distribution.state_dict())
                    alg.actor.load_state_dict(payload['actor_state_dict'])
                    alg.actor.distribution.load_state_dict(distribution_state)
        if not resume:
            wrapper.episode_length_buf = torch.randint_like(
                wrapper.episode_length_buf, high=wrapper.max_episode_length)
        alg.train_mode()
        if distributed.world_size > 1:
            alg.broadcast_parameters()
        iteration = first - 1
        if distributed.main:
            trace = (directory / 'metrics.jsonl').open('a', buffering=1)
        statistics = TrainingStatistics(exp.num_envs, env.num_actions, env._reward_term_names, cfg, device)
        initial_std_range = tuple(float(v) for v in getattr(alg.actor.distribution, 'std_range', (1.0e-6, 1.0e6)))
        has_action_std_bounds = (
            exp.minimum_action_std is not None
            or exp.maximum_action_std_schedule is not None
        )
        leg_joint_indices = [
            idx for idx, name in enumerate(cfg.joint_names)
            if any(token in str(name) for token in ('hip', 'knee', 'ankle'))
        ]
        iteration_seconds = 0.
        observation = wrapper.get_observations()

        def save(*paths):
            local_state = cpu_state({'env_state': wrapper.training_state_dict(),
                                     'rng': {'python': random.getstate(), 'numpy': np.random.get_state(),
                                             'torch': torch.get_rng_state(),
                                             'cuda': torch.cuda.get_rng_state(device) if device.startswith('cuda') else None}})
            rank_states = distributed.gather(local_state)

            def write():
                payload = alg.save()
                save_infos = {
                    POLICY_MANIFEST_KEY: manifest.metadata(), 'rank_states': rank_states,
                    'world_size': distributed.world_size, 'num_envs_per_rank': exp.num_envs,
                    'experiment': exp.metadata(), 'best_score': best,
                    'validation': last_validation, 'training_signature': signature,
                    'terrain_sha256': terrain_info['sha256'] if terrain_info else None}
                if fork_from is not None:
                    save_infos['fork_from'] = str(Path(fork_from).resolve())
                    save_infos['fork_from_iter'] = first - 1
                if initialize is not None:
                    save_infos['initialize'] = str(Path(initialize).resolve())
                if obs_expansion_summary is not None:
                    save_infos['initialize_obs_expansion'] = obs_expansion_summary
                payload.update(iter=iteration, infos=save_infos)
                for path in paths:
                    temporary = path.with_suffix('.tmp')
                    torch.save(payload, temporary)
                    temporary.replace(path)
                    write_policy_manifest_sidecar(path, manifest)
            distributed.on_main(write)

        report('running')
        for iteration in range(first, first + exp.iterations):
            stopped = distributed.stop_reason(stop_requested, budget)
            if stopped:
                iteration -= 1
                reason = stopped
                break
            clip_rates, saturation, action_peaks = [], [], []
            statistics.begin_update()

            def record(action, reward, done, extras):
                action_peaks.append(action.detach().abs().max())
                if cfg.action_clip:
                    clip_rates.append((action.abs() >= cfg.action_clip).float().mean())
                if 'transition_state' in extras:
                    effort = extras['transition_state']['joint_effort']
                    limits = effort.new_tensor(cfg.robot.effort_limit)
                    saturation.append((effort.abs() >= .95 * limits).float().mean())
                statistics.record(action, reward, done, extras['training_stats'])

            timings = {}
            std_lo, std_hi, std_bounds_active = resolve_action_std_bounds(
                exp, iteration, default_range=initial_std_range
            )
            if has_action_std_bounds:
                sampling_std = apply_action_std_bounds(
                    alg.actor.distribution, (std_lo, std_hi), clamp_param=std_bounds_active
                )
            else:
                sampling_std = _effective_distribution_std(alg.actor.distribution).clone()
            observation, losses = update_policy(alg, wrapper, observation, config['num_steps_per_env'], record, distributed, timings)
            if std_bounds_active:
                apply_action_std_bounds(
                    alg.actor.distribution, (std_lo, std_hi), clamp_param=True
                )
            completed += 1
            effective_std = _effective_distribution_std(alg.actor.distribution)
            averaged = {'action_std': float(effective_std.mean()),
                        'action_clip_fraction': float(torch.stack(clip_rates).mean()) if clip_rates else 0.,
                        **losses}
            if saturation:
                averaged['joint_effort_saturation_fraction'] = float(torch.stack(saturation).mean())
            sums = distributed.reduce(list(averaged.values()))
            summary = statistics.summarize(distributed, env)
            duration, std_max, collection_s, learning_s, action_max = distributed.reduce(
                [timings['collection_s'] + timings['learning_s'], float(effective_std.max()),
                 timings['collection_s'], timings['learning_s'], float(torch.stack(action_peaks).max())], maximum=True)
            iteration_seconds += duration
            steps_per_update = exp.num_envs * distributed.world_size * config['num_steps_per_env']
            metrics = {'iteration': iteration, 'total_steps': (iteration + 1) * steps_per_update,
                       'steps_per_second': steps_per_update / duration, 'iteration_s': duration,
                       'collection_s': collection_s, 'learning_s': learning_s,
                       **summary,
                       'action_std_min': float(effective_std.min()),
                       'action_std_max': std_max,
                       'sampling_action_std': float(sampling_std.mean()),
                       'sampling_action_std_min': float(sampling_std.min()),
                       'sampling_action_std_max': float(sampling_std.max()),
                       'action_abs_max': action_max, 'learning_rate': alg.learning_rate,
                       'world_size': distributed.world_size, 'total_num_envs': exp.num_envs * distributed.world_size,
                       **{key: value / distributed.world_size for key, value in zip(averaged, sums, strict=True)}}
            if leg_joint_indices:
                leg_sampling_std = sampling_std[leg_joint_indices]
                metrics['sampling_action_std_legs_mean'] = float(leg_sampling_std.mean())
                metrics['sampling_action_std_legs_min'] = float(leg_sampling_std.min())
                metrics['sampling_action_std_legs_max'] = float(leg_sampling_std.max())
            if has_action_std_bounds:
                metrics['action_std_bounds_active'] = bool(std_bounds_active)
                metrics['action_std_bound_min'] = float(std_lo) if std_bounds_active else None
                metrics['action_std_bound_max'] = float(std_hi) if std_bounds_active else None
                metrics['sampling_action_std_at_min_count'] = (
                    int((sampling_std <= std_lo + 1.0e-6).sum().item()) if std_bounds_active else 0
                )
                metrics['sampling_action_std_at_max_count'] = (
                    int((sampling_std >= std_hi - 1.0e-6).sum().item()) if std_bounds_active else 0
                )
            metrics.setdefault('joint_effort_saturation_fraction', None)

            def log():
                metrics['elapsed_s'] = budget.elapsed
                trace.write(json.dumps(metrics) + '\n')
                print(format_training_log(metrics, target_iteration=first + exp.iterations,
                    remaining_iterations=first + exp.iterations - iteration - 1,
                    average_iteration_s=iteration_seconds / completed), flush=True)
                budget.update(updates=completed, last_iteration=iteration)
                report('running', updates_completed=completed, elapsed_s=budget.elapsed, latest_metrics=metrics)
            distributed.on_main(log)
            if (iteration + 1) % exp.save_interval == 0:
                save(directory / f'model_{iteration:06d}.pt', directory / 'latest.pt')
            if not no_eval and (iteration + 1) % exp.eval_interval == 0:
                candidate = directory / f'candidate_{iteration:06d}.pt'
                save(candidate)
                validation, stopped = _evaluate_checkpoint(
                    exp, candidate, directory / f'eval_{iteration:06d}.json', distributed=distributed,
                    backend=backend, budget=budget, budget_file=budget_file,
                    stop_requested=lambda: stop_requested, report=report, completed=completed, iteration=iteration,
                    evaluation_command=evaluation_command)
                if stopped:
                    reason = stopped
                    break
                last_validation = validation
                score = validation['score']
                if best is None or tuple(score) > tuple(best):
                    best = score
                    save(directory / 'best.pt')
                    distributed.on_main(lambda: atomic_json(directory / 'best_eval.json', validation))
                save(candidate)
                if distributed.main:
                    print('VALIDATION', json.dumps({'iteration': iteration, 'score': score,
                                                  'passed': validation['passed']}), flush=True)
        save(directory / 'latest.pt', directory / 'model_final.pt')

        def finish():
            summary = {'completed_updates': completed, 'last_iteration': iteration, 'stop_reason': reason,
                       'best_score': best, 'checkpoint': str(directory / 'model_final.pt'),
                       'elapsed_s': budget.elapsed, 'world_size': distributed.world_size,
                       'total_num_envs': exp.num_envs * distributed.world_size,
                       'admitted': bool(last_validation and last_validation.get('passed')),
                       'stage_passed': bool(last_validation and last_validation.get('stage_passed', last_validation.get('passed')))}
            atomic_json(directory / 'summary.json', summary)
            report('stopped' if reason == 'signal' else 'completed', **summary)
            print('FINISHED', json.dumps(summary), flush=True)
            return summary
        return distributed.on_main(finish)
    except BaseException as error:
        report('failed', error=str(error), traceback=traceback.format_exc())
        raise
    finally:
        try:
            if trace is not None:
                trace.close()
            if wrapper is not None:
                wrapper.close()
            elif env is not None:
                env.close()
        finally:
            try:
                resources.close()
                if budget is not None:
                    budget.close(updates=completed, last_iteration=iteration)
            finally:
                for sig, handler in old_signals.items():
                    signal.signal(sig, handler)
                distributed.close()
