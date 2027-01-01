"""Evaluation counts first-episode outcomes and checks spawn collisions."""
from pathlib import Path
from types import SimpleNamespace as NS
import os
import tempfile

import numpy as np
import pytest
import torch

from gobot.rl.locomotion.eval.assessment import evaluation_scene, fixed_commands, rollout
from gobot.rl.locomotion import make_velocity_env
from gobot.rl.locomotion.presets import Experiment, task_config


@pytest.mark.parametrize('robot', ['g1', 'go1'])
def test_baseline_assessment_keeps_terminal_metrics_before_reset(robot):
    cfg = task_config(Experiment(robot=robot, stage='flat'), play=True)
    fixed_commands(cfg)
    cfg.episode_length_s = .02
    env = make_velocity_env(cfg, num_envs=2, backend='mujoco-cpu', device='cpu')
    try:
        result = rollout(env, lambda obs: torch.zeros((env.num_envs, env.num_actions)),
                         command=(0., 0., 0.), steps=3)
        assert result['failure_reasons'] == {'2': 2}
        np.testing.assert_allclose(result['episode_metrics']['duration_s'], [.02, .02])
        assert result['tracking_episodes'] == 0
        assert result['fall_rate'] == 0.
    finally:
        env.close()


def test_route_outcomes_distinguish_falls_departures_and_boundaries():
    class Env:
        num_envs = 5
        step_dt = .02
        cfg_obj = NS(robot=NS(feet=('left', 'right')))
        terrain_grid_shape = (1, 1)
        terrain_type_names = ('flat',)
        terrain_origins = np.zeros((1, 3))
        terrain_assignments = (np.zeros(5, int), np.zeros(5, int))

        def reset(self, seed=None):
            self.steps = 0

        def set_command(self, command):
            pass

        def get_observations(self):
            return {'actor': np.zeros((5, 1))}

        def locomotion_state(self):
            return {'base_position': np.tile([-3.25, 0, .76], (5, 1)),
                    'base_quaternion': np.tile([1., 0., 0., 0.], (5, 1))}

        def step(self, action):
            self.steps += 1
            position = np.array([[3.26, 0, .76], [0, 0, .1], [0, 3.6, .76], [0, 0, .76], [-3.25, 0, .76]])
            state = {'base_position': position, 'base_quaternion': np.tile([1.,0.,0.,0.], (5,1)), 'base_linear_velocity_body': np.tile([.8, 0, 0], (5, 1)),
                     'base_angular_velocity_body': np.zeros((5, 3)), 'foot_force': np.zeros((5, 2, 3)),
                     'foot_position': np.zeros((5, 2, 3)), 'foot_velocity': np.zeros((5, 2, 3)),
                     'base_clearance': np.full(5, .76)}
            return NS(terminated=np.array([False, True, False, False, False]), truncated=np.array([False, False, False, True, False]),
                      info={'transition_state': state, 'reset_reason': np.array([0, 1, 0, 3, 0])})

    result = rollout(Env(), lambda obs: np.zeros((5, 1)), command=(.8, 0, 0), steps=4, route=True)
    assert result['terrain_pass_rate'] == .2
    assert result['fall_rate'] == .2
    assert result['off_route_rate'] == .2
    assert result['failure_reasons'] == {'0': 3, '1': 1, '3': 1}
    assert result['tracking_episodes'] == 0
    assert result['velocity_error_after_warmup'] is None
    assert result['episode_metrics']['reached'] == [True, False, False, False, False]
    # Reset episodes must never add successes, failures or velocity samples.
    assert result['episode_metrics']['duration_s'] == [.02, .02, .02, .02, .08]


@pytest.mark.parametrize('backend', ['mujoco-cpu', 'mujoco-warp'])
def test_all_terrain_cells_have_valid_evaluation_spawns(backend):
    if backend == 'mujoco-warp' and os.environ.get('GOBOT_RUN_WARP_IPC_GPU_TEST') != '1':
        pytest.skip('set GOBOT_RUN_WARP_IPC_GPU_TEST=1 for CUDA spawn regression')
    cfg = task_config(Experiment(robot='g1'), play=True)
    fixed_commands(cfg)
    folder = Path(cfg.project_path)/'assets/evaluation'
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder, prefix='test-spawn-') as directory:
        cfg.scene_path = evaluation_scene(cfg, directory, 71)
        env = make_velocity_env(cfg, num_envs=70, backend=backend,
                                device='cuda:0' if backend.endswith('warp') else 'cpu')
        try:
            env.set_terrain_assignments(np.arange(70)//7, np.arange(70)%7, fixed=True)
            for offset in ((-3.25, 0), (3.25, 0), (0, -3.25), (0, 3.25)):
                cfg.spawn_offset_xy = offset
                observations, _ = env.reset(seed=71)
                assert bool(torch.isfinite(torch.as_tensor(observations['actor'])).all())
                state = env.locomotion_state()
                clearance = torch.tensor(np.array(state['base_clearance'])) if backend == 'mujoco-cpu' else state['base_clearance']
                assert bool(((clearance > .7) & (clearance < 1.35)).all())
                # Base height alone misses toes intersecting an uphill surface.
                import mujoco
                model = mujoco.MjModel.from_xml_string(env.compiled_artifact.content)
                data = mujoco.MjData(model)
                prefix = env.compiled_artifact.robot_prefix(cfg.robot_name)
                joint_qpos = [model.jnt_qposadr[model.joint(prefix + name).id] for name in env.joint_names]
                def numpy(value):
                    return value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)
                for position, quaternion, joints in zip(numpy(state['base_position']),
                        numpy(state['base_quaternion']), numpy(state['joint_position']), strict=True):
                    data.qpos[:] = model.qpos0
                    data.qpos[:3], data.qpos[3:7], data.qpos[joint_qpos] = position, quaternion, joints
                    mujoco.mj_fwdPosition(model, data)
                    ground = [c.dist for c in data.contact if 0 in model.geom_bodyid[c.geom]]
                    assert min(ground, default=0.) >= -1.e-5
        finally:
            env.close()


def test_model_transfer_is_explicit_and_keeps_control_checks():
    from dataclasses import replace
    from gobot.rl.locomotion.manifest import build_policy_manifest, validate_policy
    from gobot.rl.locomotion.training import agent_config
    from gobot.rl.rsl_rl import RslRlVecEnvWrapper
    experiment = Experiment(robot='g1', stage='flat')
    cfg = task_config(experiment, play=True)
    env = make_velocity_env(cfg, num_envs=1, backend='mujoco-cpu', device='cpu')
    try:
        wrapper = RslRlVecEnvWrapper(env)
        manifest = build_policy_manifest(wrapper, cfg, agent_config(experiment), Path(cfg.project_path))
        changed = replace(manifest, scene_digest='different_robot')
        with pytest.raises(RuntimeError, match='scene digest mismatch'):
            validate_policy(changed, env, cfg)
        validate_policy(changed, env, cfg, allow_model_change=True)
        wrong_control = replace(changed, control={**changed.control, 'kp': [1.]*29})
        with pytest.raises(ValueError, match='kp'):
            validate_policy(wrong_control, env, cfg, allow_model_change=True)
    finally:
        env.close()


def test_signed_turn_bias_and_unwrapped_heading_stop_at_first_episode_end():
    class Env:
        num_envs = 2
        step_dt = 1.
        cfg_obj = NS(robot=NS(feet=('left', 'right')))
        terrain_grid_shape = (1, 1)
        terrain_type_names = ('flat',)
        terrain_origins = np.zeros((1, 3))
        terrain_assignments = (np.zeros(2, int), np.zeros(2, int))

        @staticmethod
        def quaternion(degrees):
            half = np.deg2rad(degrees) / 2
            return np.stack((np.cos(half), np.zeros(2), np.zeros(2), np.sin(half)), 1)

        def reset(self, seed=None):
            self.steps = 0

        def set_command(self, command):
            pass

        def get_observations(self):
            return {'actor': np.zeros((2, 1))}

        def locomotion_state(self):
            return {'base_position': np.tile([-3.25, 0, .76], (2, 1)),
                    'base_quaternion': self.quaternion([179., -179.])}

        def step(self, action):
            self.steps += 1
            # World 0 ends after two steps, then autoresets to a different heading.
            angle = [-179., 179.] if self.steps == 1 else [-177., 177.] if self.steps == 2 else [30., 175.]
            state = {'base_position': np.tile([-3.25, 0, .76], (2, 1)),
                     'base_quaternion': self.quaternion(angle),
                     'base_linear_velocity_body': np.tile([.8,0,0], (2,1)),
                     'base_angular_velocity_body': np.array([[0,0,.1], [0,0,-.1]]),
                     'foot_force': np.zeros((2,2,3)), 'foot_position': np.zeros((2,2,3)),
                     'foot_velocity': np.zeros((2,2,3)), 'base_clearance': np.ones(2)*.76}
            ended = self.steps == 2
            return NS(terminated=np.array([ended,False]), truncated=np.zeros(2,bool),
                      info={'transition_state':state,'reset_reason':np.array([1 if ended else 0,0])})

    report = rollout(Env(), lambda obs: np.zeros((2,1)), command=(.8,0,0), steps=3)
    np.testing.assert_allclose(report['episode_metrics']['heading_change_deg'], [4.,-6.], atol=1e-6)
    np.testing.assert_allclose(report['episode_metrics']['heading_change_max_deg'], [4.,6.], atol=1e-6)
    assert report['heading_drift_deg'] == pytest.approx(-1.)
    assert report['heading_drift_abs_deg'] == pytest.approx(5.)
    assert report['heading_drift_max_deg'] == pytest.approx(6.)
    np.testing.assert_allclose(report['episode_metrics']['yaw_rate_bias_rad_s'], [.1,-.1])
    assert report['yaw_rate_bias_rad_s'] == pytest.approx(0.)
    assert report['yaw_error'] == pytest.approx(.1)
    # Deliberate turning is not classified as straight-line heading drift.
    turning = rollout(Env(), lambda obs: np.zeros((2,1)), command=(.8,0,.2), steps=3)
    assert turning['heading_drift_deg'] is None
    assert turning['heading_drift_max_deg'] is None


def test_fixed_turn_commands_are_passed_without_rewriting(monkeypatch, capsys):
    from contextlib import nullcontext
    from gobot.rl.locomotion.eval import assessment
    calls=[]
    monkeypatch.setattr(assessment,'evaluation_budget',lambda *a,**k:nullcontext())
    monkeypatch.setattr(assessment,'evaluate',lambda *a,**kw:(calls.append(kw) or {'scenarios':[]}))
    monkeypatch.setattr('sys.argv',['assessment','--checkpoint','unused.pt','--output','unused.json',
        '--commands','.8','0','.5','--commands','.8','0','-.5','--commands','.8','0','0'])
    assessment.main()
    assert calls[0]['commands']==[[.8,0.,.5],[.8,0.,-.5],[.8,0.,0.]]
    capsys.readouterr()


def test_deployment_checks_authored_assets_and_runtime_robot_snapshot():
    from copy import deepcopy
    from dataclasses import replace
    from gobot.rl.locomotion.manifest import build_policy_manifest, deployment_manifest, validate_policy
    from gobot.rl.locomotion.training import agent_config
    from gobot.rl.rsl_rl import RslRlVecEnvWrapper
    experiment = Experiment(robot='g1', stage='flat')
    cfg = task_config(experiment, play=True)
    env = make_velocity_env(cfg, num_envs=1, backend='mujoco-cpu', device='cpu')
    try:
        original = build_policy_manifest(RslRlVecEnvWrapper(env), cfg,
                                         agent_config(experiment), Path(cfg.project_path))
        # Text hashes can differ across compilers while all source bytes match.
        original = replace(original, scene_digest='training-compiler-digest')
        deployed = deployment_manifest(original, env, cfg)
        import gobot
        assert deployed.extras['scene_digest_kind'] == 'robot_snapshot_v1'
        assert deployed.extras['snapshot_precision'] == gobot.get_build_real_precision()
        assert deployed.extras['training_robot_digest'] == original.scene_digest
        validate_policy(deployed, env, cfg)
        wrong_source = replace(original, extras={**original.extras, 'training_scene_digest': 'different'})
        with pytest.raises(ValueError, match='unchanged training scene'):
            deployment_manifest(wrong_source, env, cfg)
        wrong_control = replace(original, control={**original.control, 'kp': [1.] * 29})
        with pytest.raises(ValueError, match='kp'):
            deployment_manifest(wrong_control, env, cfg)
        extras = deepcopy(deployed.extras)
        extras['robot_snapshot']['links'][0]['mass'] += 1.e-8
        with pytest.raises(ValueError, match='mass'):
            validate_policy(replace(deployed, extras=extras), env, cfg)
    finally:
        env.close()


def test_robot_snapshot_v1_precision_contract_and_digest_order():
    from copy import deepcopy
    from dataclasses import replace
    from types import SimpleNamespace
    import gobot
    from gobot.rl.locomotion.manifest import (
        build_policy_manifest,
        deployment_manifest,
        validate_obs_expansion_source,
        validate_policy,
    )
    from gobot.rl.locomotion.training import agent_config
    from gobot.rl.rsl_rl import RslRlVecEnvWrapper

    experiment = Experiment(robot='g1', stage='flat')
    cfg = task_config(experiment, play=True)
    env = make_velocity_env(cfg, num_envs=1, backend='mujoco-cpu', device='cpu')
    try:
        original = build_policy_manifest(
            RslRlVecEnvWrapper(env),
            cfg,
            agent_config(experiment),
            Path(cfg.project_path),
        )
        deployed = deployment_manifest(original, env, cfg)
        assert deployed.extras['snapshot_precision'] == gobot.get_build_real_precision()
        validate_policy(deployed, env, cfg)

        # Construct a deterministic f64 runtime snapshot proxy so cross-precision checks
        # run identically on both f32 and f64 native builds without mutating AppContext.
        f64_raw_snapshot = deepcopy(env.context.compile_physics_scene_snapshot())
        f64_robot = next(item for item in f64_raw_snapshot['robots'] if item['name'] == cfg.robot_name)
        f64_robot['joints'][0]['limit_impedance'] = [0.9, 0.95, 0.001, 0.5, 2.0]
        f64_robot['joints'][0]['armature'] = 0.003609725
        f64_robot['links'][0]['shapes'][0]['material']['contact_impedance'] = [0.9, 0.95, 0.001, 0.5, 2.0]

        class _SnapshotEnvProxy:
            def __init__(self, inner, raw_snapshot):
                self._inner = inner
                self.context = SimpleNamespace(compile_physics_scene_snapshot=lambda: deepcopy(raw_snapshot))

            def __getattr__(self, name):
                return getattr(self._inner, name)

        proxy_env = _SnapshotEnvProxy(env, f64_raw_snapshot)

        # Build a legacy f32-quantized robot_snapshot_v1 (no snapshot_precision marker).
        legacy_extras = deepcopy(deployed.extras)
        legacy_extras.pop('snapshot_precision', None)
        snap = legacy_extras['robot_snapshot']
        snap['joints'][0]['limit_impedance'] = [float(np.float32(v)) for v in (0.9, 0.95, 0.001, 0.5, 2.0)]
        snap['joints'][0]['armature'] = float(np.float32(0.003609725))
        snap['links'][0]['shapes'][0]['material']['contact_impedance'] = [
            float(np.float32(v)) for v in (0.9, 0.95, 0.001, 0.5, 2.0)
        ]
        snap['links'][0]['inertia_orientation'][1] = float(snap['links'][0]['inertia_orientation'][1]) + 5.0e-8
        legacy_manifest = replace(deployed, extras=legacy_extras)

        # 1. Matching scene_digest + legacy format -> PASS.
        validate_policy(legacy_manifest, proxy_env, cfg)

        # 2. Explicit snapshot_precision="f32" + matching scene_digest -> PASS.
        f32_tagged = replace(deployed, extras={**legacy_extras, 'snapshot_precision': 'f32'})
        validate_policy(f32_tagged, proxy_env, cfg)

        # 3. Explicit snapshot_precision="f64" MUST NEVER downgrade to legacy f32 quantization.
        f64_tagged = replace(deployed, extras={**legacy_extras, 'snapshot_precision': 'f64'})
        with pytest.raises(ValueError, match='limit_impedance/0|contact_impedance/0|armature'):
            validate_policy(f64_tagged, proxy_env, cfg)

        # 4. Unknown snapshot_precision marker is rejected even under allow_model_change=True.
        for bad_precision in ('f16', 'float32', '', None, 64):
            bad_manifest = replace(deployed, extras={**legacy_extras, 'snapshot_precision': bad_precision})
            with pytest.raises(ValueError, match='unsupported snapshot_precision'):
                validate_policy(bad_manifest, proxy_env, cfg)
            with pytest.raises(ValueError, match='unsupported snapshot_precision'):
                validate_policy(bad_manifest, proxy_env, cfg, allow_model_change=True)

        # 5. Digest verification MUST run BEFORE snapshot comparison.
        tampered_both_extras = deepcopy(legacy_extras)
        tampered_both_extras['robot_snapshot']['links'][0]['mass'] += 10.0
        tampered_both = replace(
            legacy_manifest,
            scene_digest='sha256:0000000000000000000000000000000000000000000000000000000000000000',
            extras=tampered_both_extras,
        )
        with pytest.raises(RuntimeError, match='scene digest mismatch'):
            validate_policy(tampered_both, proxy_env, cfg)

        # 6. Empty scene_digest is rejected on robot_snapshot_v1 before snapshot comparison.
        empty_digest = replace(legacy_manifest, scene_digest='')
        with pytest.raises(ValueError, match='non-empty scene_digest'):
            validate_policy(empty_digest, proxy_env, cfg)

        # 7. allow_model_change=True with non-matching scene_digest MUST NOT auto-grant legacy f32 quantization.
        changed_digest = replace(
            legacy_manifest,
            scene_digest='sha256:1111111111111111111111111111111111111111111111111111111111111111',
        )
        with pytest.raises(ValueError, match='limit_impedance/0|contact_impedance/0|armature'):
            validate_policy(changed_digest, proxy_env, cfg, allow_model_change=True)

        # 7b. Whitespace-padded or newline-suffixed scene_digest MUST NOT match via strip()
        # and MUST NOT grant legacy f32 quantization under allow_model_change=True (or False).
        for padded_digest in (
            f' {legacy_manifest.scene_digest} ',
            f' {legacy_manifest.scene_digest}',
            f'{legacy_manifest.scene_digest} ',
            f'{legacy_manifest.scene_digest}\n',
        ):
            for candidate in (legacy_manifest, f32_tagged):
                padded_manifest = replace(candidate, scene_digest=padded_digest)
                with pytest.raises(RuntimeError, match='scene digest mismatch'):
                    validate_policy(padded_manifest, proxy_env, cfg)
                with pytest.raises(ValueError, match='limit_impedance/0|contact_impedance/0|armature'):
                    validate_policy(padded_manifest, proxy_env, cfg, allow_model_change=True)
                with pytest.raises(ValueError, match='robot physics digest mismatch'):
                    validate_obs_expansion_source(padded_manifest, proxy_env, cfg)

        # 8. Mass / friction / gain perturbations remain strictly rejected even in legacy mode.
        tampered_mass = deepcopy(legacy_extras)
        tampered_mass['robot_snapshot']['links'][0]['mass'] += 1.0e-8
        with pytest.raises(ValueError, match='mass'):
            validate_policy(replace(legacy_manifest, extras=tampered_mass), proxy_env, cfg)

        # 9. validate_obs_expansion_source checks scene_digest BEFORE snapshot comparison too.
        with pytest.raises(ValueError, match='robot physics digest mismatch'):
            validate_obs_expansion_source(tampered_both, proxy_env, cfg)
    finally:
        env.close()


def test_robot_snapshot_keeps_internal_paths_when_editor_adds_a_wrapper():
    from copy import deepcopy
    from gobot.rl.locomotion.robot_model import relative_robot_snapshot
    source = dict(name='g1', path='/root/world/g1', stable_id=1,
                  links=[dict(name='pelvis', path='/root/world/g1/base/pelvis', stable_id=2, mass=3.8)])
    editor = deepcopy(source)
    editor.update(path='/root/Editor/Runtime/world/g1', stable_id=10)
    editor['links'][0].update(path='/root/Editor/Runtime/world/g1/base/pelvis', stable_id=20)
    assert relative_robot_snapshot(source) == relative_robot_snapshot(editor)
    editor['links'][0]['path'] = '/root/Editor/Runtime/world/g1/other/pelvis'
    assert relative_robot_snapshot(source) != relative_robot_snapshot(editor)
