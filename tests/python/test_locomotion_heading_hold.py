"""Unit and integration tests for the opt-in Route A heading-hold outer loop."""

from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from gobot.rl.locomotion.eval.assessment import rollout
from gobot.rl.locomotion.heading_hold import (
    HeadingHoldCfg,
    HeadingHoldController,
    HeadingPerturbationCfg,
    HeadingSensorPerturber,
    wrap_angle_rad,
    yaw_from_quaternion,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _quat_from_yaw(yaw_rad: float | np.ndarray) -> np.ndarray:
    arr = np.asarray(yaw_rad, dtype=np.float64)
    half = 0.5 * arr
    q = np.stack((np.cos(half), np.zeros_like(half), np.zeros_like(half), np.sin(half)), axis=-1)
    return q


def test_heading_hold_module_imports_without_torch():
    code = (
        "import sys; "
        "import gobot.rl.locomotion.heading_hold; "
        "assert 'torch' not in sys.modules"
    )
    cmd = [sys.executable, *(["-S"] if sys.flags.no_site else []), "-c", code]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_heading_hold_config_defaults_off_and_validation():
    default_cfg = HeadingHoldCfg()
    assert default_cfg.enabled is False
    assert default_cfg.kp == 1.5
    assert default_cfg.max_yaw_rate == 0.6
    assert default_cfg.lock_on_reset is False
    assert HeadingHoldCfg.from_mapping(default_cfg.to_dict()) == default_cfg

    with pytest.raises(ValueError, match="kp"):
        HeadingHoldCfg(kp=-0.1)
    with pytest.raises(ValueError, match="kp"):
        HeadingHoldCfg(kp=float("nan"))
    with pytest.raises(ValueError, match="max_yaw_rate"):
        HeadingHoldCfg(max_yaw_rate=0.0)
    with pytest.raises(ValueError, match="deadband_rad"):
        HeadingHoldCfg(deadband_rad=-0.01)
    with pytest.raises(ValueError, match="min_linear_speed"):
        HeadingHoldCfg(min_linear_speed=-0.05)
    with pytest.raises(ValueError, match="max_stale_steps"):
        HeadingHoldCfg(max_stale_steps=0)
    with pytest.raises(ValueError, match="reengage_valid_steps"):
        HeadingHoldCfg(reengage_valid_steps=0)
    with pytest.raises(ValueError, match="enabled"):
        HeadingHoldCfg(enabled=1)  # type: ignore[arg-type]


def test_heading_hold_disabled_is_exact_noop():
    ctrl = HeadingHoldController(HeadingHoldCfg(enabled=False), num_envs=2)
    cmd = np.array([[0.8, 0.0, 0.0], [0.5, -0.1, 0.25]], dtype=np.float32)
    cmd_orig = cmd.copy()
    out, info = ctrl.apply(cmd, yaw=np.array([0.4, -0.7]))
    np.testing.assert_array_equal(out, cmd_orig)
    np.testing.assert_array_equal(cmd, cmd_orig)
    assert not np.any(info.active)
    assert not np.any(info.locked)
    assert not np.any(info.faulted)


def test_heading_hold_wrap_pi_deadband_and_saturation():
    cfg = HeadingHoldCfg(enabled=True, kp=2.0, max_yaw_rate=0.6, deadband_rad=0.05)
    ctrl = HeadingHoldController(cfg, num_envs=1)

    # First straight step near +pi locks target cleanly with zero correction.
    start_yaw = math.pi - 0.02
    cmd = np.array([0.8, 0.0, 0.0], dtype=np.float32)
    out0, info0 = ctrl.apply(cmd, quaternion=_quat_from_yaw(start_yaw))
    assert out0.shape == (3,)
    assert info0.active[0] and info0.locked[0]
    assert abs(float(out0[2])) < 1e-7
    assert cmd[2] == 0.0  # caller buffer never mutated

    # Small drift across +pi -> -pi boundary (+0.04 rad total, inside 0.05 deadband).
    yaw_in_deadband = wrap_angle_rad(start_yaw + 0.04)
    out1, info1 = ctrl.apply(cmd, quaternion=_quat_from_yaw(yaw_in_deadband))
    assert info1.active[0]
    assert math.isclose(float(info1.heading_error_rad[0]), 0.04, abs_tol=1e-6)
    assert abs(float(out1[2])) < 1e-7

    # Drift +0.20 rad across pi boundary -> effective error +0.15 rad -> wz = -2.0 * 0.15 = -0.30 rad/s.
    yaw_drift = wrap_angle_rad(start_yaw + 0.20)
    out2, info2 = ctrl.apply(cmd, quaternion=_quat_from_yaw(yaw_drift))
    assert math.isclose(float(info2.heading_error_rad[0]), 0.20, abs_tol=1e-6)
    assert math.isclose(float(out2[2]), -0.30, abs_tol=1e-5)

    # Large negative drift -1.0 rad -> clipped cleanly to +max_yaw_rate (+0.6 rad/s).
    yaw_large = wrap_angle_rad(start_yaw - 1.0)
    out3, info3 = ctrl.apply(cmd, quaternion=_quat_from_yaw(yaw_large))
    assert math.isclose(float(out3[2]), 0.6, abs_tol=1e-6)
    assert math.isclose(float(info3.wz_correction[0]), 0.6, abs_tol=1e-6)


def test_heading_hold_steering_takeover_and_clean_relock():
    ctrl = HeadingHoldController(HeadingHoldCfg(enabled=True, kp=1.0, max_yaw_rate=0.6), num_envs=1)

    # Lock straight at yaw=0.0, then verify correction when drifting to +0.25.
    out0, _ = ctrl.apply((0.8, 0.0, 0.0), yaw=0.0)
    assert abs(float(out0[2])) < 1e-7
    out1, info1 = ctrl.apply((0.8, 0.0, 0.0), yaw=0.25)
    assert info1.active[0]
    assert math.isclose(float(out1[2]), -0.25, abs_tol=1e-6)

    # User requests steering turn (+0.5 rad/s): immediate takeover, lock cleared, zero fighting.
    out2, info2 = ctrl.apply((0.8, 0.0, 0.5), yaw=0.40)
    assert info2.takeover[0]
    assert not info2.active[0]
    assert not info2.locked[0]
    assert math.isclose(float(out2[2]), 0.5, abs_tol=1e-6)

    # User finishes turn at yaw=1.10 rad and returns to straight: re-locks cleanly to 1.10 rad!
    out3, info3 = ctrl.apply((0.8, 0.0, 0.0), yaw=1.10)
    assert info3.active[0] and info3.locked[0]
    assert math.isclose(float(info3.target_yaw_rad[0]), 1.10, abs_tol=1e-6)
    assert abs(float(out3[2])) < 1e-7

    # Subsequent drift to 1.25 rad corrects relative to NEW heading (1.10), not old 0.0.
    out4, _ = ctrl.apply((0.8, 0.0, 0.0), yaw=1.25)
    assert math.isclose(float(out4[2]), -0.15, abs_tol=1e-6)


def test_heading_hold_standing_lock_modes_and_partial_reset_isolation():
    # Interactive mode (lock_on_reset=False): standing unlocks heading.
    ctrl_int = HeadingHoldController(HeadingHoldCfg(enabled=True, kp=1.0, lock_on_reset=False), num_envs=2)
    ctrl_int.apply(np.array([[0.8, 0.0, 0.0], [0.8, 0.0, 0.0]], dtype=np.float32), yaw=np.array([0.0, 0.5]))
    assert np.all(ctrl_int.locked)
    out_stand, info_stand = ctrl_int.apply(
        np.array([[0.0, 0.0, 0.0], [0.8, 0.0, 0.0]], dtype=np.float32),
        yaw=np.array([0.2, 0.7]),
    )
    assert not info_stand.locked[0] and not info_stand.active[0]
    assert abs(float(out_stand[0, 2])) < 1e-7
    assert info_stand.locked[1] and info_stand.active[1]
    assert math.isclose(float(out_stand[1, 2]), -0.2, abs_tol=1e-6)

    # Partial reset clears only env 1 and never perturbs env 0.
    ctrl_route = HeadingHoldController(HeadingHoldCfg(enabled=True, kp=1.0, lock_on_reset=True), num_envs=2)
    ctrl_route.reset(initial_yaw=np.array([0.0, 0.0]))
    # Standing preserves route lock while keeping active=False and wz=0.
    out_s, info_s = ctrl_route.apply(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32), yaw=np.array([0.1, -0.1]))
    assert np.all(info_s.locked) and not np.any(info_s.active)
    np.testing.assert_allclose(out_s[:, 2], [0.0, 0.0])
    # Partial reset env 1 to new spawn heading 1.2 rad; env 0 stays locked at 0.0 rad.
    ctrl_route.reset(env_ids=[1], initial_yaw=np.array([1.2]))
    out_go, info_go = ctrl_route.apply(
        np.array([[0.8, 0.0, 0.0], [0.8, 0.0, 0.0]], dtype=np.float32),
        yaw=np.array([0.15, 1.30]),
    )
    assert np.all(info_go.active)
    assert math.isclose(float(out_go[0, 2]), -0.15, abs_tol=1e-6)
    assert math.isclose(float(out_go[1, 2]), -0.10, abs_tol=1e-6)


def test_heading_hold_dropout_nan_invalid_zero_quat_and_frozen_stale_exit():
    cfg = HeadingHoldCfg(enabled=True, kp=1.0, max_yaw_rate=0.6, max_stale_steps=3, reengage_valid_steps=2)
    ctrl = HeadingHoldController(cfg, num_envs=3)
    cmd = np.tile(np.array([0.8, 0.0, 0.0], dtype=np.float32), (3, 1))

    # Lock all 3 envs at yaw=0.0 with seq=1.
    ctrl.apply(cmd, quaternion=_quat_from_yaw(np.zeros(3)), sample_seq=np.array([1, 1, 1]))
    assert np.all(ctrl.locked)

    # Inject 3 distinct failure modes on step 2:
    # env 0: NaN yaw; env 1: zero-norm quaternion; env 2: valid=False flag.
    bad_q = np.array(
        [[float("nan"), 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
        dtype=np.float64,
    )
    out_bad, info_bad = ctrl.apply(cmd, quaternion=bad_q, valid=np.array([True, True, False]), sample_seq=np.array([2, 2, 2]))
    assert np.all(np.isfinite(out_bad))
    np.testing.assert_allclose(out_bad[:, 2], 0.0)
    assert np.all(info_bad.faulted)
    assert not np.any(info_bad.active)
    assert not np.any(info_bad.locked)

    # Recovery requires reengage_valid_steps=2 fresh steps, then re-locks cleanly to CURRENT yaw (0.9 rad), not old 0.0!
    q_rec = _quat_from_yaw(np.full(3, 0.9))
    out_r1, info_r1 = ctrl.apply(cmd, quaternion=q_rec, sample_seq=np.array([3, 3, 3]))
    assert np.all(info_r1.faulted) and not np.any(info_r1.active)
    np.testing.assert_allclose(out_r1[:, 2], 0.0)

    out_r2, info_r2 = ctrl.apply(cmd, quaternion=q_rec, sample_seq=np.array([4, 4, 4]))
    assert not np.any(info_r2.faulted) and np.all(info_r2.active) and np.all(info_r2.locked)
    np.testing.assert_allclose(info_r2.target_yaw_rad, 0.9, atol=1e-6)
    np.testing.assert_allclose(out_r2[:, 2], 0.0, atol=1e-6)  # zero violent snap!

    # Frozen-stale sensor test: keep sample_seq stuck at 4 for 3 consecutive steps -> triggers stale dropout on 3rd.
    q_drift = _quat_from_yaw(np.full(3, 1.1))
    for stale_idx in range(1, 3):
        _, info_s = ctrl.apply(cmd, quaternion=q_drift, sample_seq=np.array([4, 4, 4]))
        assert not np.any(info_s.faulted), f"should not fault at stale_steps={stale_idx}"
    out_stale, info_stale = ctrl.apply(cmd, quaternion=q_drift, sample_seq=np.array([4, 4, 4]))
    assert np.all(info_stale.faulted) and not np.any(info_stale.active)
    np.testing.assert_allclose(out_stale[:, 2], 0.0)


def test_heading_sensor_perturber_bias_step_drift_latency_and_dropouts():
    # Verify FIFO latency, post-lock bias step, and frozen_stale dropout windows.
    pcfg = HeadingPerturbationCfg(
        yaw_bias_rad=0.1,
        post_lock_bias_rad=0.2,
        post_lock_bias_time_s=0.06,
        latency_steps=2,
        dropout_windows_s=((0.10, 0.16),),
        dropout_mode="frozen_stale",
        seed=7,
    )
    pert = HeadingSensorPerturber(pcfg, num_envs=1)
    pert.reset(initial_yaw=np.array([0.0]))
    assert math.isclose(float(pert.initial_measured_yaw[0]), 0.1, abs_tol=1e-6)

    # Step 0..2: latency=2 returns initial biased yaw for steps 0,1 then step 0's reading.
    y0, v0, s0 = pert.observe(np.array([0.05]), time_s=0.00)
    y1, v1, s1 = pert.observe(np.array([0.10]), time_s=0.02)
    y2, v2, s2 = pert.observe(np.array([0.15]), time_s=0.04)
    assert bool(v0[0] and v1[0] and v2[0])
    assert int(s0[0]) == 1 and int(s1[0]) == 2 and int(s2[0]) == 3
    assert math.isclose(float(y0[0]), 0.1, abs_tol=1e-6)
    assert math.isclose(float(y2[0]), 0.15, abs_tol=1e-6)  # 0.05 + 0.1 bias delayed by 2 steps

    # Dropout window [0.10, 0.16) keeps sample_seq frozen.
    yd1, vd1, sd1 = pert.observe(np.array([0.50]), time_s=0.10)
    yd2, vd2, sd2 = pert.observe(np.array([0.60]), time_s=0.12)
    assert bool(vd1[0] and vd2[0])
    assert int(sd1[0]) == int(s2[0]) and int(sd2[0]) == int(s2[0])
    np.testing.assert_allclose(yd1, yd2)


def test_rollout_open_loop_invariance_and_heading_hold_with_mock_env():
    class DriftingYawEnv:
        num_envs = 2
        step_dt = 0.02
        cfg_obj = NS(robot=NS(feet=("left", "right")))
        terrain_grid_shape = (1, 1)
        terrain_type_names = ("flat",)
        terrain_origins = np.zeros((1, 3))
        terrain_assignments = (np.zeros(2, int), np.zeros(2, int))

        def reset(self, seed=None):
            self.yaw = np.zeros(2, dtype=np.float64)
            self.cmd = np.zeros((2, 3), dtype=np.float32)
            self.pos = np.zeros((2, 3), dtype=np.float64)

        def set_command(self, command):
            arr = np.asarray(command, dtype=np.float32)
            self.cmd = np.broadcast_to(arr, (2, 3)).copy()

        def get_observations(self):
            return {"actor": np.zeros((2, 1), dtype=np.float32)}

        def locomotion_state(self):
            return {
                "base_position": self.pos.copy(),
                "base_quaternion": _quat_from_yaw(self.yaw),
            }

        def step(self, action):
            # Constant +0.35 rad/s external yaw disturbance + policy tracks applied cmd wz.
            wz = 0.35 + self.cmd[:, 2].astype(np.float64)
            self.yaw = wrap_angle_rad(self.yaw + wz * self.step_dt)
            self.pos[:, 0] += 0.8 * np.cos(self.yaw) * self.step_dt
            self.pos[:, 1] += 0.8 * np.sin(self.yaw) * self.step_dt
            state = {
                "base_position": self.pos.copy(),
                "base_quaternion": _quat_from_yaw(self.yaw),
                "base_linear_velocity_body": np.tile([0.8, 0.0, 0.0], (2, 1)),
                "base_angular_velocity_body": np.stack((np.zeros(2), np.zeros(2), wz), axis=1),
                "foot_force": np.zeros((2, 2, 3)),
                "foot_position": np.zeros((2, 2, 3)),
                "foot_velocity": np.zeros((2, 2, 3)),
                "base_clearance": np.full(2, 0.76),
            }
            return NS(
                terminated=np.zeros(2, dtype=bool),
                truncated=np.zeros(2, dtype=bool),
                info={"transition_state": state, "reset_reason": np.zeros(2, dtype=int)},
            )

    zero_policy = lambda obs: np.zeros((2, 1), dtype=np.float32)
    res_ol = rollout(DriftingYawEnv(), zero_policy, command=(0.8, 0.0, 0.0), steps=100, seed=71)
    res_off = rollout(
        DriftingYawEnv(),
        zero_policy,
        command=(0.8, 0.0, 0.0),
        steps=100,
        seed=71,
        heading_hold=HeadingHoldCfg(enabled=False),
    )
    assert res_ol["heading_hold"]["enabled"] is False
    assert res_ol["heading_hold"]["mode"] == "open_loop"
    assert res_ol["heading_drift_abs_deg"] == pytest.approx(res_off["heading_drift_abs_deg"])
    assert res_ol["heading_drift_abs_deg"] > 35.0

    res_hf = rollout(
        DriftingYawEnv(),
        zero_policy,
        command=(0.8, 0.0, 0.0),
        steps=100,
        seed=71,
        heading_hold=HeadingHoldCfg(enabled=True, kp=1.5, max_yaw_rate=0.6, lock_on_reset=True),
    )
    assert res_hf["heading_hold"]["enabled"] is True
    assert res_hf["heading_hold"]["mode"] == "heading_assisted"
    assert res_hf["heading_hold"]["active_fraction"] == pytest.approx(1.0)
    assert res_hf["heading_drift_abs_deg"] < 15.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for VelocityPolicyPlayback test")
def test_playback_heading_hold_default_off_and_opt_in_with_286_and_289_onnx():
    import gobot
    from gobot.rl.locomotion.playback import VelocityPolicyPlayback
    from gobot.rl.locomotion.presets import Experiment, task_config

    project = REPO_ROOT / "examples/g1_velocity"
    shipped_onnx = project / "policies/g1_velocity.onnx"
    if not shipped_onnx.is_file():
        pytest.skip("bundled g1_velocity.onnx not present")

    ctx = gobot.app.context()
    ctx.set_project_path(str(project))
    ctx.load_scene("res://g1_velocity_scene.jscn")

    class PlayLockedContext:
        def __init__(self, inner):
            object.__setattr__(self, "_inner", inner)

        def _reject(self, action: str) -> None:
            raise RuntimeError(f"cannot {action} while a scene play session is active")

        @property
        def fixed_time_step(self):
            return self._inner.fixed_time_step

        @fixed_time_step.setter
        def fixed_time_step(self, value):
            self._inner.fixed_time_step = value

        @property
        def backend_type(self):
            return self._inner.backend_type

        @backend_type.setter
        def backend_type(self, _value):
            self._reject("change physics backend")

        def set_project_path(self, _path):
            self._reject("change project path")

        def load_scene(self, _path):
            self._reject("load scene")

        def clear_scene(self):
            self._reject("clear scene")

        def mark_scene_clean(self):
            self._reject("mark scene clean")

        def build_world(self, *_args, **_kwargs):
            self._reject("build physics world")

        def rebuild_world(self, *_args, **_kwargs):
            self._reject("rebuild physics world")

        def clear_world(self):
            self._reject("clear physics world")

        def __getattr__(self, name):
            return getattr(self._inner, name)

    locked_ctx = PlayLockedContext(ctx)
    cfg = task_config(Experiment(robot="g1", recipe="baseline", stage="rough"), play=True)
    cfg.project_path = project
    playback = VelocityPolicyPlayback(locked_ctx, ctx.root, cfg, shipped_onnx, device="cuda:0")
    try:
        # Provider metadata and frame-0 contact state must be published cleanly for the Physics panel.
        assert playback.capabilities is not None
        assert playback.capabilities.name == "MuJoCoWarp"
        assert playback.capabilities.device == "cuda:0"
        assert playback.num_envs == 1
        assert playback.controlled_joint_count == len(cfg.joint_names)
        assert playback.graph_captured is True
        assert playback.capacities["nconmax"] > 0
        assert ctx.get_physics_state()["contacts"] == []

        # Default MUST be OFF, with bundled 289-dim ccd=50 & 0.40s launch clock restored.
        assert playback.heading_hold_enabled is False
        assert playback.heading_hold_cfg.kp == pytest.approx(1.5)
        assert cfg.mujoco_solver_settings["convex_collision_iterations"] == 50
        assert cfg.observations.include_height_scan is True
        assert cfg.gait_clock.enabled is True
        assert cfg.gait_clock.run_launch_clock_s == pytest.approx(0.40)

        # Stepping through SimulationServer must populate live contact snapshots for Debug Visualization
        # and survive rough-terrain grazing contacts across a sustained rollout without failing.
        playback.command = (0.0, 0.0, 0.0)
        ctx.step(100)
        playback.command = (0.8, 0.0, 0.0)
        ctx.step(20)
        assert playback.last_applied_command == (0.8, 0.0, 0.0)
        assert playback.last_heading_hold_info is None
        stepped_state = ctx.get_physics_state()
        assert len(stepped_state["contacts"]) > 0
        assert all(c["robot_name"] == cfg.robot_name for c in stepped_state["contacts"])
        assert all(
            all(math.isfinite(v) for v in (*c["position"], *c["normal"], *c["force"]))
            for c in stepped_state["contacts"]
        )
        assert ctx.get_physics_state_view()["tick"] == 120

        # Opt-in toggle ON engages heading hold, preserves takeover on non-zero wz, and clears on reset.
        assert playback.set_heading_hold(True) is True
        playback.command = (0.8, 0.0, 0.0)
        playback.step(nsteps=5)
        assert playback.last_heading_hold_info is not None
        assert bool(playback.last_heading_hold_info.active[0])
        assert abs(playback.last_applied_command[2]) <= 0.6

        # User turn command immediately takes over.
        playback.command = (0.8, 0.0, 0.4)
        playback.step(nsteps=2)
        assert bool(playback.last_heading_hold_info.takeover[0])
        assert math.isclose(playback.last_applied_command[2], 0.4, abs_tol=1e-6)

        # Session reset clears both locked heading-hold state and contact visualization frame.
        playback.session.reset()
        assert not bool(playback._heading_hold.locked[0])
        assert ctx.get_physics_state()["contacts"] == []
        assert ctx.get_physics_state_view()["tick"] == 0
    finally:
        playback.close()
        ctx.clear_world()
        ctx.clear_scene()


def test_g1_editor_script_heading_hold_env_and_key_toggle(monkeypatch):
    import runpy

    script_mod = runpy.run_path(str(REPO_ROOT / "examples/g1_velocity/scripts/g1.py"))
    Script = script_mod["Script"]
    created = []

    class FakePlayback:
        def __init__(self, context, root, cfg, policy_path, *, heading_hold=None):
            self.heading_hold_enabled = bool(heading_hold.enabled) if heading_hold is not None else False
            self.command = (0.0, 0.0, 0.0)
            self.session = NS(reset=lambda: None)
            created.append(self)

        def set_heading_hold(self, enabled: bool) -> bool:
            self.heading_hold_enabled = bool(enabled)
            return self.heading_hold_enabled

        def close(self):
            pass

    monkeypatch.setitem(Script._ready.__globals__, "VelocityPolicyPlayback", FakePlayback)

    class FakeInput:
        def __init__(self, pressed=()):
            self._pressed = set(pressed)
            self.has_control_focus = False

        def is_key_pressed(self, k):
            return k in self._pressed

        def is_key_held(self, k):
            return False

    project_dir = REPO_ROOT / "examples/g1_velocity"
    if not (project_dir / "policies/g1_velocity.onnx").is_file():
        pytest.skip("bundled g1_velocity.onnx missing")

    # Default env (unset) -> heading_hold OFF, 'H' key toggles ON then OFF.
    monkeypatch.delenv("GOBOT_HEADING_HOLD", raising=False)
    s = Script()
    s.context = NS(project_path=str(project_dir), input=FakeInput(pressed=("H",)))
    s.get_root = lambda: None
    s._ready()
    assert s.playback.heading_hold_enabled is False
    s._physics_process(0.02)
    assert s.playback.heading_hold_enabled is True
    s._physics_process(0.02)
    assert s.playback.heading_hold_enabled is False

    # Opt-in via GOBOT_HEADING_HOLD=1 -> heading_hold ON.
    monkeypatch.setenv("GOBOT_HEADING_HOLD", "1")
    s2 = Script()
    s2.context = NS(project_path=str(project_dir), input=FakeInput())
    s2.get_root = lambda: None
    s2._ready()
    assert s2.playback.heading_hold_enabled is True
