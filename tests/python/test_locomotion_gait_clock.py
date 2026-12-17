"""Tests for BipedalGaitClock, gait_contact_match, v3 schema, manifest recovery, and parity."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from gobot.rl.locomotion import (
    VELOCITY_GAIT_CLOCK_OBS_SCHEMA_VERSION,
    VELOCITY_OBS_SCHEMA_VERSION,
    VelocityActorObservationAssembler,
    make_velocity_env,
    observation_field_slices,
    velocity_actor_observation_schema,
    velocity_critic_observation_schema,
)
from gobot.rl.locomotion.eval.diagnostics import (
    RUN_TRANSITION_DIAGNOSTIC_SCENARIOS,
    RunTransitionDiagnosticObserver,
    StopTransitionDiagnosticObserver,
    DiagnosticScenarioSpec,
    _ActiveLandingCounter,
)
from gobot.rl.locomotion.gait_clock import (
    BipedalGaitClock,
    BipedalGaitClockCfg,
    NumpyBipedalGaitClock,
)
from gobot.rl.locomotion.manifest import (
    apply_manifest_runtime_overrides,
    build_policy_manifest,
    validate_policy,
)
from gobot.rl.locomotion.ops.training_log import (
    TrainingStatistics,
    low_speed_straight_statistics,
)
from gobot.rl.locomotion.presets import Experiment, task_config
from gobot.rl.locomotion.terms import gait_contact_match_reward
from gobot.rl.locomotion.training import _build_training_signature_data, _canonical_task_identity
from gobot.rl.training.distributed import DistributedTraining


def _make_g1_flat_clock_cfg(
    *,
    external: bool = True,
    start_foot: str = "left",
    history_length: int = 1,
    gait_contact_match: float = 1.5,
):
    cfg = task_config(Experiment(robot="g1", stage="flat"), play=external)
    cfg.observations.actor_noise = False
    cfg.observations.history_length = history_length
    cfg.capture_transitions = True
    cfg.domain_randomization.enabled = False
    cfg.push_enabled = False
    cfg.spawn_jitter = 0.0
    cfg.randomize_reset_yaw = False
    cfg.gait_clock = BipedalGaitClockCfg(
        enabled=True,
        randomize_start_foot=False,
        default_start_foot=start_foot,
    )
    cfg.rewards.gait_contact_match = gait_contact_match
    if external:
        cfg.command.source = "external"
        cfg.command.heading_command = False
        cfg.command.resampling_time_range = (1.0e9, 1.0e9)
        cfg.command.rel_standing_envs = 0.0
        cfg.command.rel_heading_envs = 0.0
        cfg.command.rel_forward_envs = 0.0
        cfg.command.rel_turn_in_place_envs = 0.0
        cfg.command.stand_exit_turn_in_place_prob = 0.0
        cfg.command.ranges.lin_vel_x = (0.0, 0.0)
        cfg.command.ranges.lin_vel_y = (0.0, 0.0)
        cfg.command.ranges.ang_vel_z = (0.0, 0.0)
    return cfg


@pytest.mark.parametrize("start_foot", ["left", "right"])
@pytest.mark.parametrize("closing_step", [False, True])
def test_numpy_and_torch_bipedal_gait_clock_parity(start_foot, closing_step):
    cfg = BipedalGaitClockCfg(
        enabled=True,
        randomize_start_foot=False,
        default_start_foot=start_foot,
        closing_step_on_stop=closing_step,
        run_speed=1.2,
        run_resume_time=0.02,
    )
    np_clock = NumpyBipedalGaitClock(cfg, num_envs=2, step_dt=0.02, seed=42)
    th_clock = BipedalGaitClock(cfg, num_envs=2, step_dt=0.02, device="cpu", seed=42)

    # Sequence exercises stand -> turn -> opposite turn -> walk -> run -> flight -> double-support resume -> stop.
    steps = [
        (0.0, [[0.0, 0.0, 0.0], [0.0, 0.0, 0.3]], [True, True]),
        *[(0.02, [[0.0, 0.0, 0.3], [0.0, 0.0, 0.3]], [True, True]) for _ in range(30)],
        *[(0.02, [[0.0, 0.0, -0.3], [0.6, 0.0, 0.4]], [True, True]) for _ in range(25)],
        *[(0.02, [[1.5, 0.0, 0.0], [1.5, 0.0, 0.0]], [False, True]) for _ in range(10)],
        # Drop back to walk 0.8: env 0 in flight first (must stay blocked), then lands.
        (0.02, [[0.8, 0.0, 0.0], [0.8, 0.0, 0.0]], [False, True]),
        (0.02, [[0.8, 0.0, 0.0], [0.8, 0.0, 0.0]], [False, True]),
        (0.02, [[0.8, 0.0, 0.0], [0.8, 0.0, 0.0]], [True, True]),
        *[(0.02, [[0.8, 0.0, 0.0], [0.8, 0.0, 0.0]], [True, True]) for _ in range(20)],
        *[(0.02, [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], [True, True]) for _ in range(45)],
    ]
    saw_run_off = False
    saw_env0_blocked_in_flight = False
    saw_env0_resumed = False
    for idx, (dt, cmd, feet_down) in enumerate(steps):
        np_clock.advance(cmd, dt, feet_down=feet_down)
        th_clock.advance(cmd, dt, feet_down=feet_down)
        np.testing.assert_allclose(np_clock.observation(), th_clock.observation().numpy(), atol=1e-6)
        w_n, s_n, p_n = np_clock.schedule()
        w_t, s_t, p_t = th_clock.schedule()
        np.testing.assert_allclose(w_n, w_t.numpy(), atol=1e-6)
        np.testing.assert_array_equal(s_n, s_t.numpy())
        np.testing.assert_allclose(p_n, p_t.numpy(), atol=1e-6)
        if idx == 60:  # during vx=1.5 run
            assert np_clock.weight[0] == 0.0 and np_clock.from_run[0]
            saw_run_off = True
        if idx == 67:  # env 0 still in flight right after run->walk
            assert np_clock.weight[0] == 0.0 and np_clock.from_run[0]
            saw_env0_blocked_in_flight = True
        if idx == 68:  # env 0 lands for 0.02s >= run_resume_time=0.02
            assert np_clock.weight[0] == 1.0 and not np_clock.from_run[0]
            saw_env0_resumed = True
    assert saw_run_off and saw_env0_blocked_in_flight and saw_env0_resumed
    # After 45 stop steps (0.90 s) both finish_step and closing_step must settle to w == 0.
    assert np.all(np_clock.weight == 0.0)


def test_gait_contact_match_reward_values_and_parity():
    # Env 0: perfect match (L swing airborne, R stance grounded) -> +1.0
    # Env 1: wrong-foot lift (L stance airborne, R stance grounded) -> 0.5 - 1.0*0.5 = 0.0
    # Env 2: late stance (L swing grounded past grace=0.20, R stance grounded) -> 0.5 - 0.5*0.5 = 0.25
    # Env 3: within grace (L swing grounded at progress=0.10, R stance grounded) -> 0.5
    # Env 4: clock off (weight=0.0) -> 0.0
    contact_time = np.array(
        [[0.0, 0.1], [0.0, 0.1], [0.1, 0.1], [0.1, 0.1], [0.1, 0.1]],
        dtype=np.float32,
    )
    weight = np.array([1.0, 1.0, 1.0, 1.0, 0.0], dtype=np.float32)
    swing = np.array(
        [[True, False], [False, False], [True, False], [True, False], [True, False]],
        dtype=bool,
    )
    progress = np.array(
        [[0.5, 0.0], [0.0, 0.0], [0.5, 0.0], [0.1, 0.0], [0.5, 0.0]],
        dtype=np.float32,
    )
    expected = np.array([1.0, 0.0, 0.25, 0.5, 0.0], dtype=np.float32)

    r_np = gait_contact_match_reward(
        np,
        foot_contact_time=contact_time,
        weight=weight,
        swing=swing,
        progress=progress,
    )
    r_th = gait_contact_match_reward(
        torch,
        foot_contact_time=torch.as_tensor(contact_time),
        weight=torch.as_tensor(weight),
        swing=torch.as_tensor(swing),
        progress=torch.as_tensor(progress),
    ).numpy()
    np.testing.assert_allclose(r_np, expected, atol=1e-6)
    np.testing.assert_allclose(r_th, expected, atol=1e-6)


def test_gait_clock_schema_v3_and_history_layout_and_legacy_signature():
    actor_v1 = velocity_actor_observation_schema(29, 187, include_base_lin_vel=True, include_gait_clock=False)
    assert actor_v1.version == VELOCITY_OBS_SCHEMA_VERSION

    actor_v3 = velocity_actor_observation_schema(29, 187, include_base_lin_vel=True, include_gait_clock=True)
    critic_v3 = velocity_critic_observation_schema(29, 187, 2, include_gait_clock=True)
    assert actor_v3.version == VELOCITY_GAIT_CLOCK_OBS_SCHEMA_VERSION
    assert critic_v3.version == VELOCITY_GAIT_CLOCK_OBS_SCHEMA_VERSION
    assert actor_v3.dim == actor_v1.dim + 3
    slices = observation_field_slices(actor_v3)
    assert slices["gait_clock"].start == slices["command"].stop
    assert slices["height_scan"].start == slices["gait_clock"].stop
    assert slices["height_scan"].stop - slices["height_scan"].start == 187

    # Legacy default config must omit gait_clock and new reward defaults from canonical task identity.
    legacy_cfg = task_config(Experiment(robot="g1", stage="flat"))
    canon = _canonical_task_identity(legacy_cfg)
    assert "gait_clock" not in canon
    assert "gait_contact_match" not in canon["rewards"]
    # Enabling gait_clock changes the signature.
    clock_cfg = _make_g1_flat_clock_cfg(external=False)
    exp = Experiment(robot="g1", stage="flat")
    sig_legacy = _build_training_signature_data(
        exp, legacy_cfg, {"seed": 42}, backend="mujoco-warp", use_amp=False
    )
    sig_clock = _build_training_signature_data(
        exp, clock_cfg, {"seed": 42}, backend="mujoco-warp", use_amp=False
    )
    assert sig_legacy != sig_clock


def test_cpu_env_gait_clock_idempotency_snapshot_replay_partial_reset_and_assembler():
    cfg = _make_g1_flat_clock_cfg(external=True, start_foot="left", history_length=1)
    env = make_velocity_env(cfg, backend="mujoco-cpu", num_envs=2, seed=17, collect_step_extras=True)
    try:
        assert env.observation_spec.version == VELOCITY_GAIT_CLOCK_OBS_SCHEMA_VERSION
        slices = observation_field_slices(env.observation_spec)
        manifest = build_policy_manifest(env, cfg, {"actor": {"activation": "elu", "hidden_dims": (64, 64)}}, Path(cfg.project_path))
        assembler = VelocityActorObservationAssembler.from_manifest(manifest)

        # Verify manifest override restores clock config on a fresh default G1 config.
        fresh_cfg = task_config(Experiment(robot="g1", stage="flat"), play=True)
        assert not fresh_cfg.gait_clock.enabled
        apply_manifest_runtime_overrides(fresh_cfg, manifest, play=True)
        assert fresh_cfg.gait_clock.enabled and not fresh_cfg.gait_clock.randomize_start_foot
        validate_policy(manifest, env, fresh_cfg)

        # Mismatched clock period must fail validation.
        bad_cfg = task_config(Experiment(robot="g1", stage="flat"), play=True)
        apply_manifest_runtime_overrides(bad_cfg, manifest, play=True)
        bad_cfg.gait_clock.period = 1.5
        with pytest.raises(ValueError, match="bipedal gait clock"):
            validate_policy(manifest, env, bad_cfg)

        env.reset()
        assembler.reset()
        zero_actions = np.zeros((2, env.num_actions), dtype=np.float32)

        # Step 0: repeated set_command must be 100% idempotent.
        env.set_command((0.0, 0.0, 0.3))
        obs_first = env.get_observations()["actor"].copy()
        for _ in range(5):
            env.set_command((0.0, 0.0, 0.3))
        obs_repeat = env.get_observations()["actor"].copy()
        np.testing.assert_allclose(obs_first, obs_repeat, atol=1e-7)

        # Compare CPU env frame-by-frame against standalone VelocityActorObservationAssembler.
        sequence = [
            (0.0, 0.0, 0.3),
            *[(0.0, 0.0, 0.3)] * 15,
            *[(0.0, 0.0, -0.3)] * 5,
            *[(1.5, 0.0, 0.0)] * 5,
            *[(0.8, 0.0, 0.0)] * 8,
            *[(0.0, 0.0, 0.0)] * 10,
        ]
        for step_idx, cmd in enumerate(sequence):
            if step_idx == 16:
                # Mid-step overwrite cmd_A -> cmd_B must match direct cmd_B via snapshot replay.
                env.set_command((0.6, 0.0, 0.0))
            env.set_command(cmd)
            obs_env = env.get_observations()["actor"]
            st = env.locomotion_state()
            feet_down = np.all(np.asarray(st["foot_contact"]) > 0.0, axis=1)
            obs_asm = assembler.assemble(
                base_lin_vel_b=st["base_linear_velocity_body"],
                base_ang_vel_b=st["base_angular_velocity_body"],
                projected_gravity=obs_env[:, slices["projected_gravity"]],
                joint_pos=st["joint_position"],
                joint_vel=st["joint_velocity"],
                last_action=obs_env[:, slices["last_action"]],
                command=st["command"],
                feet_down=feet_down,
            )
            np.testing.assert_allclose(
                obs_env[:, slices["gait_clock"]],
                obs_asm[:, slices["gait_clock"]],
                atol=1e-6,
            )
            state = env.step(zero_actions)
            assert np.isfinite(state.reward).all()
            assert "gait_contact_match" in state.info["reward_terms"]

        # Partial reset of env 0 must preserve env 1 phase/weight/hold.
        env.set_command((0.0, 0.0, 0.6))
        for _ in range(15):
            env.step(zero_actions)
        env1_before = env.get_observations()["actor"][1, slices["gait_clock"]].copy()
        env1_phase_before = float(env.locomotion_state()["gait_phase"][1])
        env0_phase_before = float(env.locomotion_state()["gait_phase"][0])
        assert env0_phase_before != pytest.approx(0.8)  # advanced past start_phase=0.8
        env.reset(np.array([0], dtype=np.int64))
        env1_after = env.get_observations()["actor"][1, slices["gait_clock"]].copy()
        env1_phase_after = float(env.locomotion_state()["gait_phase"][1])
        np.testing.assert_allclose(env1_before, env1_after, atol=1e-7)
        assert env1_phase_before == pytest.approx(env1_phase_after)
        # External command (0, 0, 0.6) stays set on env 0, so reset re-initializes env 0 to start_phase=0.80 & hold=10.
        assert float(env.locomotion_state()["gait_phase"][0]) == pytest.approx(0.8, abs=1e-6)
        assert int(env._gait_clock.hold[0]) == 10 and int(env._gait_clock.hold[1]) == 0
    finally:
        env.close()


def test_cpu_env_history_with_gait_clock_preserves_tail_and_terminal_obs():
    cfg = _make_g1_flat_clock_cfg(external=True, start_foot="right", history_length=4)
    env = make_velocity_env(cfg, backend="mujoco-cpu", num_envs=2, seed=19, max_episode_length=3)
    try:
        assert env.observation_spec.version == "gobot_velocity_history_v3"
        slices = observation_field_slices(env.observation_spec)
        assert "gait_clock" in slices
        assert slices["gait_clock"].stop - slices["gait_clock"].start == 3
        env.set_command((0.0, 0.0, 0.3))
        for _ in range(3):
            state = env.step(np.zeros((2, env.num_actions), dtype=np.float32))
        assert state.final_observation is not None
        assert np.isfinite(state.final_observation["actor"].numpy()).all()
        assert state.final_observation["actor"].shape == (2, env.num_obs)
    finally:
        env.close()


def test_onnx_export_and_diagnostics_observers_with_gait_clock(tmp_path):
    import onnxruntime as ort
    from rsl_rl.models import MLPModel
    from tensordict import TensorDict
    from gobot.rl.export import export_actor
    from gobot.rl.checkpoint_policy import CheckpointPolicy

    cfg = _make_g1_flat_clock_cfg(external=True, start_foot="left", history_length=1)
    env = make_velocity_env(cfg, backend="mujoco-cpu", num_envs=2, seed=23, collect_step_extras=False)
    try:
        manifest = build_policy_manifest(
            env,
            cfg,
            {"actor": {"activation": "elu", "hidden_dims": (32, 32)}},
            Path(cfg.project_path),
        )
        dummy_obs = TensorDict({"actor": torch.zeros(2, env.num_obs)}, batch_size=[2])
        actor = MLPModel(
            dummy_obs,
            {"actor": ["actor"]},
            "actor",
            env.num_actions,
            hidden_dims=[32, 32],
            activation="elu",
            obs_normalization=True,
        ).eval()
        policy = CheckpointPolicy(actor.state_dict(), manifest).eval()
        onnx_path = tmp_path / "g1_clock_test.onnx"
        export_actor(actor.state_dict(), manifest, onnx_path)

        session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        env.reset()
        batches = []
        for step in range(12):
            env.set_command((0.0, 0.0, 0.3) if step >= 2 else (0.0, 0.0, 0.0))
            obs = torch.as_tensor(np.array(env.get_observations()["actor"], copy=True))
            batches.append(obs)
            with torch.inference_mode():
                act = policy(obs).numpy()
            env.step(act)
        batch = torch.cat(batches)
        with torch.inference_mode():
            ref = policy(batch).numpy()
        actual = session.run(None, {session.get_inputs()[0].name: batch.numpy()})[0]
        assert float(np.max(np.abs(actual - ref))) < 1e-5
    finally:
        env.close()

    # Low-speed straight telemetry & diagnostic observers (foot spacing, first lift, run transition).
    cmds = np.array([[0.15, 0.0, 0.0], [-0.2, 0.02, -0.02], [0.4, 0.0, 0.0], [0.0, 0.0, 0.3]], dtype=np.float32)
    assert float(low_speed_straight_statistics(np, command=cmds)) == 2.0
    assert float(low_speed_straight_statistics(torch, command=torch.as_tensor(cmds))) == 2.0

    counter = _ActiveLandingCounter(1, step_dt=0.02)
    for step in range(6):
        f_left = 0.0 if step in (2, 3, 4) else 50.0
        counter.update({"foot_force": np.array([[[0.0, 0.0, f_left], [0.0, 0.0, 50.0]]])}, np.array([True]), count_now=True)
    assert counter.episode_metrics(0)["first_lift_time_s"] == pytest.approx(0.04)

    stop_spec = DiagnosticScenarioSpec(
        "stop_test", "stop_transition", (0.4, 0.0, 0.0), steps=20,
        sequence=((0.0, (0.4, 0.0, 0.0)), (0.1, (0.0, 0.0, 0.0))), settle_hold_s=0.04,
    )
    stop_obs = StopTransitionDiagnosticObserver(stop_spec, 1, 0.02)
    stop_obs.bind_initial_state({"base_position": np.zeros((1, 3))})
    for step in range(12):
        stop_obs(
            step=step, time_s=step * 0.02, command=np.zeros((1, 3)),
            physical={
                "base_position": np.zeros((1, 3)),
                "base_linear_velocity_body": np.array([[0.4 if step < 5 else 0.0, 0.0, 0.0]]),
                "base_angular_velocity_body": np.zeros((1, 3)),
                "foot_position": np.array([[[0.0, 0.12, 0.0], [0.0, -0.12, 0.0]]]),
            },
            alive=np.array([True]), terminated=np.array([False]), truncated=np.array([False]), reason=np.array([0]),
        )
    stop_summary = stop_obs.finalize()["summary"]
    assert stop_summary["post_stop_foot_spacing_m"]["mean"] == pytest.approx(0.24)

    rt_spec = RUN_TRANSITION_DIAGNOSTIC_SCENARIOS[2]  # run_1.5_to_walk_0.8 (target onset 4.5s)
    rt_obs = RunTransitionDiagnosticObserver(rt_spec, 2, 0.02)
    for step in range(320):
        t = step * 0.02
        gw = np.array([1.0 if t >= 4.54 else 0.0, 0.0])  # env 0 resumes at +0.04s, env 1 never resumes
        rt_obs(
            step=step, time_s=t, command=np.zeros((2, 3)),
            physical={
                "base_linear_velocity_body": np.array([[0.8, 0.0, 0.0], [0.8, 0.0, 0.0]]),
                "base_angular_velocity_body": np.zeros((2, 3)),
                "foot_position": np.array([[[0.0, 0.1, 0.0], [0.0, -0.1, 0.0]]] * 2),
                "foot_force": np.array([[[0.0, 0.0, 50.0], [0.0, 0.0, 50.0]]] * 2),
                "gait_weight": gw,
            },
            alive=np.array([True, True]), terminated=np.array([False, False]),
            truncated=np.array([False, False]), reason=np.array([0, 0]),
        )
    rt_summary = rt_obs.finalize()["summary"]
    assert rt_summary["clock_resume_latency_s"]["mean"] == pytest.approx(0.04)
    assert rt_summary["clock_non_resume_rate"] == pytest.approx(0.5)


def test_turn_cadence_blending_parity_manifest_and_signature():
    f2_cfg = BipedalGaitClockCfg(enabled=True, period=0.90, fast_period=0.80, randomize_start_foot=False)
    g1_cfg = BipedalGaitClockCfg(enabled=True, period=0.65, fast_period=0.58, randomize_start_foot=False)
    g3_cfg = BipedalGaitClockCfg(
        enabled=True,
        period=0.90,
        fast_period=0.80,
        turn_period=0.65,
        turn_fast_period=0.58,
        turn_yaw_range=(0.05, 0.25),
        randomize_start_foot=False,
    )

    # Default turn cadence is omitted from manifest dicts for backward compatibility with F2/G1 checkpoints.
    f2_manifest = f2_cfg.to_manifest_dict()
    assert "turn_period" not in f2_manifest
    assert "turn_fast_period" not in f2_manifest
    assert "turn_yaw_range" not in f2_manifest
    assert BipedalGaitClockCfg.from_mapping(f2_manifest) == f2_cfg

    g3_manifest = g3_cfg.to_manifest_dict()
    assert g3_manifest["turn_period"] == 0.65
    assert g3_manifest["turn_fast_period"] == 0.58
    assert g3_manifest["turn_yaw_range"] == [0.05, 0.25]
    assert BipedalGaitClockCfg.from_mapping(g3_manifest) == g3_cfg

    # Verify steady periods & swing ratios across straight, pure turn, curve, and intermediate yaw.
    cmds = np.array(
        [
            [0.1, 0.0, 0.0],
            [-0.2, 0.0, 0.0],
            [-0.4, 0.0, 0.0],
            [0.6, 0.0, 0.0],
            [0.0, 0.0, 0.3],
            [0.0, 0.0, -0.3],
            [0.0, 0.0, 0.6],
            [0.0, 0.0, -0.6],
            [0.6, 0.0, 0.4],
            [0.6, 0.0, -0.4],
            [0.0, 0.0, 0.15],
            [0.0, 0.0, -0.15],
        ],
        dtype=np.float32,
    )
    n = cmds.shape[0]
    c_f2 = NumpyBipedalGaitClock(f2_cfg, num_envs=n, step_dt=0.02, seed=42)
    c_g1 = NumpyBipedalGaitClock(g1_cfg, num_envs=n, step_dt=0.02, seed=42)
    c_g3_np = NumpyBipedalGaitClock(g3_cfg, num_envs=n, step_dt=0.02, seed=42)
    c_g3_th = BipedalGaitClock(g3_cfg, num_envs=n, step_dt=0.02, device="cpu", seed=42)

    for c in (c_f2, c_g1, c_g3_np, c_g3_th):
        c.advance(cmds, 0.0)
    # Slow/mid/fast pure straight (indices 0..3) reproduce exact F2 period.
    np.testing.assert_allclose(c_g3_np.frequency[:4], c_f2.frequency[:4], atol=1e-6)
    # Pure +-0.3, +-0.6 turns and standard +-0.4 curves (indices 4..9) reproduce exact G1 period.
    np.testing.assert_allclose(c_g3_np.frequency[4:10], c_g1.frequency[4:10], atol=1e-6)
    # Intermediate |wz|=0.15 is strictly between F2 and G1 and mirror-symmetric.
    assert c_f2.frequency[10] < c_g3_np.frequency[10] < c_g1.frequency[10]
    assert c_g3_np.frequency[10] == pytest.approx(c_g3_np.frequency[11], abs=1e-6)
    # Swing ratio is unchanged vs F2/G1 for every command.
    np.testing.assert_allclose(
        c_g3_np._swing_ratio(c_g3_np.speed), c_f2._swing_ratio(c_f2.speed), atol=1e-6
    )
    # NumPy vs Torch parity across straight -> curve -> run -> resume -> stop + snapshot/restore.
    for step in range(40):
        step_cmd = cmds.copy()
        if step >= 15:
            step_cmd[3] = [0.6, 0.0, 0.4]  # straight 0.6 -> curve transition
        if step == 20:
            snap_np = c_g3_np.snapshot()
            snap_th = c_g3_th.snapshot()
            c_g3_np.advance(np.zeros_like(step_cmd), 0.02)
            c_g3_th.advance(np.zeros_like(step_cmd), 0.02)
            c_g3_np.restore(snap_np)
            c_g3_th.restore(snap_th)
        prev_phase = c_g3_np.phase[3]
        c_g3_np.advance(step_cmd, 0.02)
        c_g3_th.advance(step_cmd, 0.02)
        if step >= 15:
            # Phase advances smoothly without jump on straight -> curve entry.
            delta = (c_g3_np.phase[3] - prev_phase) % 1.0
            assert 0.0 <= delta <= 0.05
        np.testing.assert_allclose(c_g3_np.frequency, c_g3_th.frequency.numpy(), atol=1e-6)
        np.testing.assert_allclose(c_g3_np.turn_blend, c_g3_th.turn_blend.numpy(), atol=1e-6)
        np.testing.assert_allclose(c_g3_np.observation(), c_g3_th.observation().numpy(), atol=1e-6)
    # Partial reset only clears requested env.
    before_env1 = float(c_g3_np.turn_blend[4])
    c_g3_np.reset(np.array([0, 4]))
    c_g3_th.reset(torch.tensor([0, 4]))
    assert before_env1 == pytest.approx(1.0)
    assert c_g3_np.turn_blend[4] == 0.0 and c_g3_th.turn_blend[4].item() == 0.0
    assert c_g3_np.turn_blend[5] == pytest.approx(1.0)

    # Canonical task identity: legacy unchanged, F2 unchanged, G3 distinct.
    legacy = task_config(Experiment(robot="g1", stage="flat"))
    assert "gait_clock" not in _canonical_task_identity(legacy)
    f2_task = _make_g1_flat_clock_cfg(external=False)
    f2_canon = _canonical_task_identity(f2_task)
    assert "turn_period" not in f2_canon["gait_clock"]
    g3_task = _make_g1_flat_clock_cfg(external=False)
    g3_task.gait_clock.turn_period = 0.65
    g3_task.gait_clock.turn_fast_period = 0.58
    g3_canon = _canonical_task_identity(g3_task)
    assert g3_canon["gait_clock"]["turn_period"] == 0.65
    assert g3_canon != f2_canon

    # Manifest validate_policy enforces turn_period/turn_fast_period/turn_yaw_range mismatch.
    env = make_velocity_env(_make_g1_flat_clock_cfg(external=True), backend="mujoco-cpu", num_envs=1, seed=7)
    try:
        g3_env_cfg = _make_g1_flat_clock_cfg(external=True)
        g3_env_cfg.gait_clock.turn_period = 0.65
        g3_env_cfg.gait_clock.turn_fast_period = 0.58
        manifest = build_policy_manifest(
            env, g3_env_cfg, {"actor": {"activation": "elu", "hidden_dims": (32, 32)}}, Path(g3_env_cfg.project_path)
        )
        restored = task_config(Experiment(robot="g1", stage="flat"), play=True)
        apply_manifest_runtime_overrides(restored, manifest, play=True)
        assert restored.gait_clock.turn_period == 0.65
        assert restored.gait_clock.turn_fast_period == 0.58
        assert restored.gait_clock.turn_yaw_range == (0.05, 0.25)
        validate_policy(manifest, env, restored)
        restored.gait_clock.turn_period = 0.70
        with pytest.raises(ValueError, match="bipedal gait clock"):
            validate_policy(manifest, env, restored)
    finally:
        env.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Warp/CPU parity check")
def test_warp_and_cpu_gait_clock_frame_by_frame_parity_and_partial_reset():
    cfg_cpu = _make_g1_flat_clock_cfg(external=True, start_foot="left", history_length=1)
    cfg_warp = _make_g1_flat_clock_cfg(external=True, start_foot="left", history_length=1)
    env_cpu = make_velocity_env(cfg_cpu, backend="mujoco-cpu", num_envs=2, seed=31, collect_step_extras=True)
    env_warp = make_velocity_env(
        cfg_warp, backend="mujoco-warp", num_envs=2, device="cuda:0", seed=31,
        collect_step_extras=True, capture_graphs=True,
    )
    try:
        slices = observation_field_slices(env_cpu.observation_spec)
        env_cpu.reset()
        env_warp.reset()
        zero_actions = np.zeros((2, env_cpu.num_actions), dtype=np.float32)

        cmds = [
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.3),
            *[(0.0, 0.0, 0.3)] * 14,
            *[(0.0, 0.0, -0.3)] * 5,
            *[(1.5, 0.0, 0.0)] * 4,
            *[(0.8, 0.0, 0.0)] * 6,
            *[(0.0, 0.0, 0.0)] * 6,
        ]
        for step_idx, cmd in enumerate(cmds):
            if step_idx == 1:
                # Repeated set_command must be idempotent on Warp too.
                for _ in range(3):
                    env_warp.set_command(cmd)
            env_cpu.set_command(cmd)
            env_warp.set_command(cmd)
            obs_c = env_cpu.get_observations()["actor"][:, slices["gait_clock"]]
            obs_w = env_warp.get_observations()["actor"][:, slices["gait_clock"]].detach().cpu().numpy()
            np.testing.assert_allclose(obs_c, obs_w, atol=1e-6)
            st_c = env_cpu.step(zero_actions)
            st_w = env_warp.step(torch.zeros((2, env_warp.num_actions), device="cuda:0"))
            assert torch.isfinite(st_w.reward).all()
            assert "gait_contact_match" in st_w.info["reward_terms"]

        # Partial reset isolation on Warp with capture_graphs=True (including after inference_mode rollout).
        env_warp.set_command((0.0, 0.0, 0.6))
        with torch.inference_mode():
            for _ in range(15):
                env_warp.step(torch.zeros((2, env_warp.num_actions), device="cuda:0"))
        env1_before = env_warp.get_observations()["actor"][1, slices["gait_clock"]].detach().cpu().numpy()
        env0_phase_before = float(env_warp.locomotion_state()["gait_phase"][0])
        assert env0_phase_before != pytest.approx(0.8)
        env_warp.reset(torch.tensor([0], dtype=torch.long, device="cuda:0"))
        env1_after = env_warp.get_observations()["actor"][1, slices["gait_clock"]].detach().cpu().numpy()
        np.testing.assert_allclose(env1_before, env1_after, atol=1e-7)
        assert float(env_warp.locomotion_state()["gait_phase"][0]) == pytest.approx(0.8, abs=1e-6)
        assert int(env_warp._gait_clock.hold[0]) == 10 and int(env_warp._gait_clock.hold[1]) == 0
    finally:
        env_cpu.close()
        env_warp.close()


@pytest.mark.parametrize("start_foot", ["left", "right"])
def test_run_launch_clock_exact_20_frames_edge_cases_and_parity(start_foot):
    cfg = BipedalGaitClockCfg(
        enabled=True,
        period=0.65,
        fast_period=0.58,
        swing_ratio=0.30,
        fast_swing_ratio=0.40,
        start_hold_time=0.20,
        run_speed=1.2,
        run_resume_time=0.02,
        run_launch_clock_s=0.40,
        randomize_start_foot=False,
        default_start_foot=start_foot,
    )
    cfg_zero = BipedalGaitClockCfg(
        enabled=True,
        period=0.65,
        fast_period=0.58,
        swing_ratio=0.30,
        fast_swing_ratio=0.40,
        start_hold_time=0.20,
        run_speed=1.2,
        run_resume_time=0.02,
        run_launch_clock_s=0.0,
        randomize_start_foot=False,
        default_start_foot=start_foot,
    )
    np_clk = NumpyBipedalGaitClock(cfg, num_envs=4, step_dt=0.02, seed=42)
    th_clk = BipedalGaitClock(cfg, num_envs=4, step_dt=0.02, device="cpu", seed=42)
    ref_zero = NumpyBipedalGaitClock(cfg_zero, num_envs=1, step_dt=0.02, seed=42)

    def _assert_parity():
        np.testing.assert_allclose(np_clk.observation(), th_clk.observation().numpy(), atol=1e-6)
        np.testing.assert_allclose(np_clk.weight, th_clk.weight.numpy(), atol=1e-6)
        np.testing.assert_array_equal(np_clk.from_run, th_clk.from_run.numpy())
        np.testing.assert_allclose(np_clk.run_launch_remaining, th_clk.run_launch_remaining.numpy(), atol=1e-6)

    # Stand 5 frames: all envs inactive, env 2 starts walking at 0.8 (so walk->run must NOT launch).
    np_clk.advance([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.8, 0.0, 0.0], [0.0, 0.0, 0.0]], 0.0)
    th_clk.advance([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.8, 0.0, 0.0], [0.0, 0.0, 0.0]], 0.0)
    ref_zero.advance([[0.0, 0.0, 0.0]], 0.0)
    for _ in range(4):
        np_clk.advance([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.8, 0.0, 0.0], [0.0, 0.0, 0.0]], 0.02)
        th_clk.advance([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.8, 0.0, 0.0], [0.0, 0.0, 0.0]], 0.02)
        ref_zero.advance([[0.0, 0.0, 0.0]], 0.02)
    _assert_parity()

    # Step into run:
    # - env 0: stand -> run 1.5 sustained for 25 frames -> exact 20 active frames, frame 21 switches to from_run=True
    # - env 1: stand -> run 2.0 for 5 frames -> early decel walk 0.8 for 3 frames -> run 2.0 again (must NOT re-launch)
    # - env 2: already walking 0.8 -> run 1.5 (must NOT launch, immediately from_run=True, weight=0.0)
    # - env 3: stand -> run 1.5 for 12 frames -> stop (0,0,0) until settled -> re-launch run 1.5 (fresh 20 frames)
    env0_weights = []
    env0_from_run = []
    env0_rem = []
    env3_relaunch_weights = []
    for k in range(52):
        c0 = [1.5, 0.0, 0.0]
        if k < 5:
            c1 = [2.0, 0.0, 0.0]
        elif k < 8:
            c1 = [0.8, 0.0, 0.0]
        else:
            c1 = [2.0, 0.0, 0.0]
        c2 = [1.5, 0.0, 0.0]
        if k < 12:
            c3 = [1.5, 0.0, 0.0]
        elif k < 30:
            c3 = [0.0, 0.0, 0.0]
        else:
            c3 = [1.5, 0.0, 0.0]
        cmd = [c0, c1, c2, c3]
        if k == 7:
            # Snapshot/restore mid-launch must preserve exact remaining countdown.
            snap_np = np_clk.snapshot()
            snap_th = th_clk.snapshot()
            np_clk.advance([[0.0, 0.0, 0.0]] * 4, 0.02)
            th_clk.advance([[0.0, 0.0, 0.0]] * 4, 0.02)
            np_clk.restore(snap_np)
            th_clk.restore(snap_th)
        np_clk.advance(cmd, 0.02)
        th_clk.advance(cmd, 0.02)
        ref_zero.advance([[1.5, 0.0, 0.0]], 0.02)
        _assert_parity()

        # Legacy 0.0 immediately blocks.
        assert ref_zero.weight[0] == 0.0 and ref_zero.from_run[0]
        # Env 2 (walk -> run) immediately blocks.
        assert np_clk.weight[2] == 0.0 and np_clk.from_run[2] and np_clk.run_launch_remaining[2] == 0.0

        if k < 25:
            env0_weights.append(float(np_clk.weight[0]))
            env0_from_run.append(bool(np_clk.from_run[0]))
            env0_rem.append(float(np_clk.run_launch_remaining[0]))
        if k == 0:
            expected_start_phase = 0.4 if start_foot == "right" else 0.9
            assert float(np_clk.phase[0]) == pytest.approx(expected_start_phase, abs=1e-6)
            assert int(np_clk.hold[0]) == 10
        if k == 5:
            # Env 1 decelerated to 0.8: clears launch timer, stays walking without from_run.
            assert np_clk.weight[1] == pytest.approx(1.0)
            assert not np_clk.from_run[1]
            assert np_clk.run_launch_remaining[1] == 0.0
        if k == 8:
            # Env 1 accelerated back to 2.0 while already walking: immediately enters from_run.
            assert np_clk.weight[1] == 0.0 and np_clk.from_run[1]
        if k == 12:
            # Env 3 stopped mid-launch: clears launch timer immediately and does not latch from_run.
            assert np_clk.run_launch_remaining[3] == 0.0
            assert not np_clk.from_run[3]
        if k == 29:
            # By end of stop window, env 3 has finished step and settled to inactive.
            assert np_clk.weight[3] == 0.0 and not np_clk.active[3] and not np_clk.from_run[3]
        if k >= 30:
            env3_relaunch_weights.append(float(np_clk.weight[3]))

    # Env 0: EXACTLY 20 policy decision frames (k=0..19) active, frame 21 (k=20) off & from_run=True.
    assert sum(w > 0.5 for w in env0_weights) == 20
    assert all(w == pytest.approx(1.0) for w in env0_weights[:20])
    assert all(not fr for fr in env0_from_run[:20])
    assert env0_rem[0] == pytest.approx(0.40, abs=1e-6)
    assert env0_rem[19] == pytest.approx(0.02, abs=1e-5)
    assert all(w == 0.0 for w in env0_weights[20:])
    assert all(fr for fr in env0_from_run[20:])
    assert all(r == 0.0 for r in env0_rem[20:])

    # Env 3 re-launch after stop: ALSO exact 20 active frames (k=10..29), frame 21 (k=30) off!
    assert len(env3_relaunch_weights) == 22
    assert all(w == pytest.approx(1.0) for w in env3_relaunch_weights[:20])
    assert all(w == 0.0 for w in env3_relaunch_weights[20:])

    # Run -> stop -> settled -> re-launch on env 0: gets a fresh 20-frame launch window.
    np_clk.advance([[0.0, 0.0, 0.0]] * 4, 0.02)
    th_clk.advance([[0.0, 0.0, 0.0]] * 4, 0.02)
    assert not np_clk.from_run[0] and not np_clk.active[0]
    np_clk.advance([[1.5, 0.0, 0.0]] * 4, 0.02)
    th_clk.advance([[1.5, 0.0, 0.0]] * 4, 0.02)
    _assert_parity()
    assert np_clk.weight[0] == pytest.approx(1.0) and np_clk.run_launch_remaining[0] == pytest.approx(0.40, abs=1e-6)

    # Partial reset mid-launch clears env 0 only, keeping env 1 untouched.
    np_clk.advance([[1.5, 0.0, 0.0]] * 4, 0.02)
    th_clk.advance([[1.5, 0.0, 0.0]] * 4, 0.02)
    assert np_clk.run_launch_remaining[1] == pytest.approx(0.38, abs=1e-5)
    np_clk.reset(np.array([0], dtype=np.int64))
    th_clk.reset(torch.tensor([0], dtype=torch.long))
    assert np_clk.run_launch_remaining[0] == 0.0 and th_clk.run_launch_remaining[0].item() == 0.0
    assert np_clk.run_launch_remaining[1] == pytest.approx(0.38, abs=1e-5)
    assert th_clk.run_launch_remaining[1].item() == pytest.approx(0.38, abs=1e-5)

    # After launch expires, run -> walk_0.8 respects feet_down resume gating.
    for _ in range(25):
        np_clk.advance([[1.5, 0.0, 0.0]] * 4, 0.02, feet_down=[False] * 4)
        th_clk.advance([[1.5, 0.0, 0.0]] * 4, 0.02, feet_down=[False] * 4)
    assert np.all(np_clk.from_run) and np.all(np_clk.weight == 0.0)
    np_clk.advance([[0.8, 0.0, 0.0]] * 4, 0.02, feet_down=[False, True, False, True])
    th_clk.advance([[0.8, 0.0, 0.0]] * 4, 0.02, feet_down=[False, True, False, True])
    _assert_parity()
    assert np_clk.from_run[0] and np_clk.weight[0] == 0.0
    assert (not np_clk.from_run[1]) and np_clk.weight[1] == pytest.approx(1.0)


def test_run_launch_clock_manifest_fork_signature_and_onnx_input_parity(tmp_path):
    import onnxruntime as ort
    from rsl_rl.models import MLPModel
    from tensordict import TensorDict
    from gobot.rl.checkpoint_policy import CheckpointPolicy
    from gobot.rl.export import export_actor
    from gobot.rl.policy import policy_manifest_from_onnx_metadata

    base_cfg = _make_g1_flat_clock_cfg(external=False)
    launch_cfg = _make_g1_flat_clock_cfg(external=False)
    launch_cfg.gait_clock.run_launch_clock_s = 0.40

    # Default 0.0 omitted from manifest dict & canonical training signature; 0.40 included.
    base_dict = base_cfg.gait_clock.to_manifest_dict()
    assert "run_launch_clock_s" not in base_dict
    assert BipedalGaitClockCfg.from_mapping(base_dict).run_launch_clock_s == 0.0
    launch_dict = launch_cfg.gait_clock.to_manifest_dict()
    assert launch_dict["run_launch_clock_s"] == pytest.approx(0.40)
    assert BipedalGaitClockCfg.from_mapping(launch_dict).run_launch_clock_s == pytest.approx(0.40)

    assert "run_launch_clock_s" not in _canonical_task_identity(base_cfg)["gait_clock"]
    assert _canonical_task_identity(launch_cfg)["gait_clock"]["run_launch_clock_s"] == pytest.approx(0.40)
    exp = Experiment(robot="g1", stage="flat")
    sig_base = _build_training_signature_data(exp, base_cfg, {"seed": 42}, backend="mujoco-warp", use_amp=False)
    sig_launch = _build_training_signature_data(exp, launch_cfg, {"seed": 42}, backend="mujoco-warp", use_amp=False)
    assert sig_base != sig_launch

    # Strict manifest validation vs explicit fork_from 0.0 -> 0.40 allowance.
    env_cfg = _make_g1_flat_clock_cfg(external=True, start_foot="left")
    env_cfg.gait_clock.run_launch_clock_s = 0.40
    env = make_velocity_env(env_cfg, backend="mujoco-cpu", num_envs=2, seed=29, collect_step_extras=True)
    env.collect_training_stats = True
    try:
        base_ext_cfg = _make_g1_flat_clock_cfg(external=True, start_foot="left")
        manifest_base = build_policy_manifest(
            env, base_ext_cfg, {"actor": {"activation": "elu", "hidden_dims": (32, 32)}}, Path(env_cfg.project_path)
        )
        manifest_launch = build_policy_manifest(
            env, env_cfg, {"actor": {"activation": "elu", "hidden_dims": (32, 32)}}, Path(env_cfg.project_path)
        )
        assert "run_launch_clock_s" not in manifest_base.extras["bipedal_gait_clock"]
        assert manifest_launch.extras["bipedal_gait_clock"]["run_launch_clock_s"] == pytest.approx(0.40)

        # Strict resume/eval/deploy rejects 0.0 parent vs 0.40 runtime AND 0.40 manifest vs 0.0 runtime.
        with pytest.raises(ValueError, match="bipedal gait clock"):
            validate_policy(manifest_base, env, env_cfg)
        with pytest.raises(ValueError, match="bipedal gait clock"):
            validate_policy(manifest_launch, env, base_ext_cfg)
        with pytest.raises(ValueError, match="bipedal gait clock"):
            validate_policy(manifest_launch, env, base_ext_cfg, allow_fork_run_launch_clock_change=True)

        # Explicit fork_from allows ONLY 0.0 -> >0.0 for run_launch_clock_s.
        validate_policy(manifest_base, env, env_cfg, allow_fork_run_launch_clock_change=True)
        bad_fork_cfg = _make_g1_flat_clock_cfg(external=True, start_foot="left")
        bad_fork_cfg.gait_clock.run_launch_clock_s = 0.40
        bad_fork_cfg.gait_clock.period = 0.70
        with pytest.raises(ValueError, match="bipedal gait clock"):
            validate_policy(manifest_base, env, bad_fork_cfg, allow_fork_run_launch_clock_change=True)
        bad_rechange_cfg = _make_g1_flat_clock_cfg(external=True, start_foot="left")
        bad_rechange_cfg.gait_clock.run_launch_clock_s = 0.20
        with pytest.raises(ValueError, match="bipedal gait clock"):
            validate_policy(manifest_launch, env, bad_rechange_cfg, allow_fork_run_launch_clock_change=True)

        # apply_manifest_runtime_overrides restores run_launch_clock_s=0.40 cleanly.
        fresh_cfg = task_config(Experiment(robot="g1", stage="flat"), play=True)
        apply_manifest_runtime_overrides(fresh_cfg, manifest_launch, play=True)
        assert fresh_cfg.gait_clock.run_launch_clock_s == pytest.approx(0.40)
        validate_policy(manifest_launch, env, fresh_cfg)

        # Export ONNX & verify exact 20-frame launch clock input + ONNX/Torch parity + telemetry.
        dummy_obs = TensorDict({"actor": torch.zeros(2, env.num_obs)}, batch_size=[2])
        actor = MLPModel(
            dummy_obs,
            {"actor": ["actor"]},
            "actor",
            env.num_actions,
            hidden_dims=[32, 32],
            activation="elu",
            obs_normalization=True,
        ).eval()
        policy = CheckpointPolicy(actor.state_dict(), manifest_launch).eval()
        onnx_path = tmp_path / "g1_launch_clock.onnx"
        export_actor(actor.state_dict(), manifest_launch, onnx_path)

        session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        onnx_manifest = policy_manifest_from_onnx_metadata(session.get_modelmeta().custom_metadata_map)
        assert onnx_manifest is not None
        assert onnx_manifest.extras["bipedal_gait_clock"]["run_launch_clock_s"] == pytest.approx(0.40)
        assembler = VelocityActorObservationAssembler.from_manifest(onnx_manifest)
        slices = observation_field_slices(env.observation_spec)

        env.reset()
        assembler.reset()
        stats = TrainingStatistics(2, env.num_actions, env._reward_term_names, env_cfg, torch.device("cpu"))
        stats.begin_update()
        launch_weights = []
        launch_gm_rewards = []
        onnx_batches = []
        for step_idx in range(30):
            cmd = (0.0, 0.0, 0.0) if step_idx < 5 else (1.5, 0.0, 0.0)
            if step_idx == 5:
                # Repeated set_command on onset frame must be idempotent.
                for _ in range(3):
                    env.set_command(cmd)
            elif step_idx == 10:
                # Same-frame speed overwrite during launch must NOT restart launch countdown.
                env.set_command((1.8, 0.0, 0.0))
            env.set_command(cmd)
            obs_env = env.get_observations()["actor"].copy()
            st = env.locomotion_state()
            feet_down = np.all(np.asarray(st["foot_contact"]) > 0.0, axis=1)
            obs_asm = assembler.assemble(
                base_lin_vel_b=st["base_linear_velocity_body"],
                base_ang_vel_b=st["base_angular_velocity_body"],
                projected_gravity=obs_env[:, slices["projected_gravity"]],
                joint_pos=st["joint_position"],
                joint_vel=st["joint_velocity"],
                last_action=obs_env[:, slices["last_action"]],
                command=st["command"],
                feet_down=feet_down,
            )
            np.testing.assert_allclose(obs_env[:, slices["gait_clock"]], obs_asm[:, slices["gait_clock"]], atol=1e-6)
            onnx_batches.append(obs_asm)
            with torch.inference_mode():
                act_t = policy(torch.as_tensor(obs_asm))
            act_onnx = session.run(None, {session.get_inputs()[0].name: obs_asm})[0]
            np.testing.assert_allclose(act_onnx, act_t.numpy(), atol=1e-5)

            step_state = env.step(act_onnx)
            ts_torch = {
                k: torch.as_tensor(v) if isinstance(v, np.ndarray) else v
                for k, v in step_state.info["training_stats"].items()
            }
            ts_torch["reset_reason"] = torch.zeros(2, dtype=torch.long)
            stats.record(
                act_t,
                torch.as_tensor(step_state.reward),
                torch.as_tensor(step_state.terminated | step_state.truncated),
                ts_torch,
            )
            if step_idx >= 5:
                launch_weights.append(float(obs_asm[0, slices["gait_clock"]][2]))
                launch_gm_rewards.append(float(step_state.info["reward_terms"]["gait_contact_match"][0]))

        # Exact 20 active frames (k=0..19) then 5 zero frames (k=20..24) in ONNX input!
        assert len(launch_weights) == 25
        assert all(w == pytest.approx(1.0) for w in launch_weights[:20])
        assert all(w == 0.0 for w in launch_weights[20:])
        assert all(r == 0.0 for r in launch_gm_rewards[20:])
        assert any(r != 0.0 for r in launch_gm_rewards[:20])
        summary = stats.summarize(DistributedTraining(0, 1, 0), env)["log"]
        assert summary["RunLaunchClock/active_frames"] == 40  # 20 frames * 2 envs
        assert summary["RunLaunchClock/active_of_run_fraction"] == pytest.approx(20.0 / 25.0, abs=1e-5)
    finally:
        env.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Warp/CPU run launch parity check")
def test_warp_cpu_run_launch_clock_parity_and_partial_reset():
    cfg_cpu = _make_g1_flat_clock_cfg(external=True, start_foot="right", history_length=1)
    cfg_warp = _make_g1_flat_clock_cfg(external=True, start_foot="right", history_length=1)
    cfg_cpu.gait_clock.run_launch_clock_s = 0.40
    cfg_warp.gait_clock.run_launch_clock_s = 0.40
    env_cpu = make_velocity_env(cfg_cpu, backend="mujoco-cpu", num_envs=2, seed=37, collect_step_extras=True)
    env_warp = make_velocity_env(
        cfg_warp, backend="mujoco-warp", num_envs=2, device="cuda:0", seed=37,
        collect_step_extras=True, capture_graphs=True,
    )
    env_warp.collect_training_stats = True
    try:
        slices = observation_field_slices(env_cpu.observation_spec)
        env_cpu.reset()
        env_warp.reset()
        zero_np = np.zeros((2, env_cpu.num_actions), dtype=np.float32)
        zero_t = torch.zeros((2, env_warp.num_actions), device="cuda:0")

        # 3 stand -> 24 run 1.5 (exact 20 active + 4 off) -> 3 stop -> 22 run 2.0 (exact 20 active + 2 off)
        cmds = (
            [(0.0, 0.0, 0.0)] * 3
            + [(1.5, 0.0, 0.0)] * 24
            + [(0.0, 0.0, 0.0)] * 3
            + [(2.0, 0.0, 0.0)] * 22
        )
        run1_weights = []
        run2_weights = []
        launch_frames_warp = 0
        for step_idx, cmd in enumerate(cmds):
            if step_idx in (3, 12, 30):
                for _ in range(3):
                    env_warp.set_command(cmd)
            if step_idx == 10:
                env_cpu.set_command((1.9, 0.0, 0.0))
                env_warp.set_command((1.9, 0.0, 0.0))
            env_cpu.set_command(cmd)
            env_warp.set_command(cmd)
            obs_c = env_cpu.get_observations()["actor"][:, slices["gait_clock"]]
            obs_w = env_warp.get_observations()["actor"][:, slices["gait_clock"]].detach().cpu().numpy()
            np.testing.assert_allclose(obs_c, obs_w, atol=1e-6)
            if 3 <= step_idx < 27:
                run1_weights.append(float(obs_w[0, 2]))
            if step_idx >= 30:
                run2_weights.append(float(obs_w[0, 2]))
            env_cpu.step(zero_np)
            st_w = env_warp.step(zero_t)
            rlc = st_w.info["training_stats"]["run_launch_clock_sums"]
            launch_frames_warp += int(round(float(rlc[2].item())))

        assert sum(w > 0.5 for w in run1_weights) == 20
        assert all(w == pytest.approx(1.0) for w in run1_weights[:20])
        assert all(w == 0.0 for w in run1_weights[20:])
        assert sum(w > 0.5 for w in run2_weights) == 20
        assert all(w == pytest.approx(1.0) for w in run2_weights[:20])
        assert all(w == 0.0 for w in run2_weights[20:])
        assert launch_frames_warp == 80  # (20 + 20) * 2 envs

        # Partial reset isolation mid-launch on Warp with capture_graphs=True.
        env_warp.reset()
        env_warp.set_command((0.0, 0.0, 0.0))
        env_warp.step(zero_t)
        env_warp.set_command((1.5, 0.0, 0.0))
        with torch.inference_mode():
            for _ in range(5):
                env_warp.step(zero_t)
        rem1_before = float(env_warp.locomotion_state()["gait_run_launch_remaining"][1].item())
        assert rem1_before == pytest.approx(0.30, abs=1e-5)
        env_warp.reset(torch.tensor([0], dtype=torch.long, device="cuda:0"))
        # Env 0 resets then re-initializes on external command (1.5,0,0) -> fresh 0.40s; env 1 stays 0.30s.
        rem_after = env_warp.locomotion_state()["gait_run_launch_remaining"].detach().cpu().numpy()
        assert rem_after[0] == pytest.approx(0.40, abs=1e-5)
        assert rem_after[1] == pytest.approx(0.30, abs=1e-5)
    finally:
        env_cpu.close()
        env_warp.close()
