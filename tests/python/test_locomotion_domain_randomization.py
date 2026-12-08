"""Unit and GPU physics tests for locomotion startup domain randomization."""

from __future__ import annotations

import copy

import mujoco
import numpy as np
import pytest

from gobot.rl.locomotion.config import VelocityDomainRandomizationCfg
from gobot.rl.locomotion.domain_randomization import (
    COM_DERIVED_WARP_FIELDS,
    MASS_DERIVED_WARP_FIELDS,
    MIN_BODY_MASS,
    apply_warp_startup_domain_randomization,
    required_warp_dr_fields,
    validate_position_actuators,
    validate_range,
)


# Pre-refactor (feat/rl-locomotion-base @ fdc1c403) fixed-seed startup DR &
# rollout fingerprints with default DR flags (random_com=True,
# randomize_foot_friction=True, randomize_kp=False, randomize_kd=False,
# randomize_base_mass=False).
_LEGACY_DR_BASELINE = {
    "go1": {
        "actor_sum": -10.875607527807006,
        "reward": [
            0.07725762575864792,
            0.06357771158218384,
            0.06917901337146759,
            0.07384197413921356,
        ],
        "friction": "a754a73ebd3b8f394f143039a754a73ebd3b8f394f143039a754a73ebd3b8f39",
        "ipos": "c031543bc6997e3cc624e0bb00bac13cddb8bc3ccb2c7f3cc3e0853c27be94bc",
        "enc_bias": "281321bcd92d5cbc6d52023cd80772bc2c6d8abb0050f2b6547f24bb0f9f2c3c",
    },
    "g1": {
        "actor_sum": 11.604332675837213,
        "reward": [
            0.07762154191732407,
            0.07217977941036224,
            0.060830775648355484,
            0.07190419733524323,
        ],
        "friction": "0afee83e0ad7a33b17b7d1380afee83e0ad7a33b17b7d1380afee83e0ad7a33b",
        "ipos": "3a1e7f3c9800a2bb94a61f3e17fbbc3cae09613c2140463eed7b94bc60f287bb",
        "enc_bias": "86633bbc3010543ae0416abb344357bcfac62bbc58c2c0bb56e9c13be78b443c",
    },
}


def _require_cuda_torch():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for MuJoCo Warp domain randomization tests")
    return torch


def _make_flat_cfg(robot: str):
    from gobot.rl.locomotion.presets import Experiment, task_config

    cfg = task_config(Experiment(robot=robot, stage="flat"))
    cfg.observations.actor_noise = False
    cfg.push_enabled = False
    return cfg


def _set_uniform_robot_state(env, *, qpos_base, qvel_base, ctrl_base):
    """Write identical qpos/qvel/ctrl into every environment and run forward()."""
    arrays = env.provider.arrays
    arrays["qpos"].copy_(qpos_base.unsqueeze(0).expand_as(arrays["qpos"]))
    arrays["qvel"].copy_(qvel_base.unsqueeze(0).expand_as(arrays["qvel"]))
    arrays["ctrl"].copy_(ctrl_base.unsqueeze(0).expand_as(arrays["ctrl"]))
    arrays["xfrc_applied"].zero_()
    arrays["qfrc_applied"].zero_()
    env.provider.forward()


# ---------------------------------------------------------------------------
# Pure CPU helper tests (run under CTest with -k "not warp")
# ---------------------------------------------------------------------------


def test_required_dr_fields_for_kp_kd():
    disabled = VelocityDomainRandomizationCfg(enabled=False, randomize_kp=True, randomize_kd=True)
    assert required_warp_dr_fields(disabled) == ()

    kp_only = VelocityDomainRandomizationCfg(
        enabled=True,
        random_com=False,
        randomize_foot_friction=False,
        randomize_kp=True,
        randomize_kd=False,
    )
    assert required_warp_dr_fields(kp_only) == ("actuator_gainprm", "actuator_biasprm")

    kd_only = VelocityDomainRandomizationCfg(
        enabled=True,
        random_com=False,
        randomize_foot_friction=False,
        randomize_kp=False,
        randomize_kd=True,
    )
    assert required_warp_dr_fields(kd_only) == ("actuator_biasprm",)

    both = VelocityDomainRandomizationCfg(
        enabled=True,
        random_com=True,
        randomize_foot_friction=True,
        randomize_base_mass=True,
        randomize_kp=True,
        randomize_kd=True,
    )
    assert required_warp_dr_fields(both) == (
        "body_ipos",
        *COM_DERIVED_WARP_FIELDS,
        "geom_friction",
        "body_mass",
        "body_subtreemass",
        "actuator_gainprm",
        "actuator_biasprm",
    )

    mass_only = VelocityDomainRandomizationCfg(
        enabled=True,
        random_com=False,
        randomize_foot_friction=False,
        randomize_base_mass=True,
        randomize_kp=False,
        randomize_kd=False,
    )
    assert required_warp_dr_fields(mass_only) == ("body_mass", *MASS_DERIVED_WARP_FIELDS)


def test_combined_com_and_mass_expands_and_recomputes_constants_once():
    torch = pytest.importorskip("torch")

    class _FakeProvider:
        def __init__(self, num_envs: int):
            self.num_envs = num_envs
            self.expand_calls: list[tuple[str, ...]] = []
            self.recompute_calls: list[str] = []
            self._constants = {
                "body_ipos": torch.zeros((4, 3), dtype=torch.float32),
                "body_mass": torch.tensor([0.0, 3.0, 7.0, 1.0], dtype=torch.float32),
            }
            self._arrays = {
                "body_ipos": torch.zeros((num_envs, 4, 3), dtype=torch.float32),
                "body_mass": torch.zeros((num_envs, 4), dtype=torch.float32),
            }

        def expand_model_fields(self, names):
            self.expand_calls.append(tuple(names))

        def model_array(self, name: str):
            return self._arrays[name]

        def model_constant(self, name: str):
            return self._constants[name]

        def recompute_constants(self, level: str = "set_const"):
            self.recompute_calls.append(level)

    dr = VelocityDomainRandomizationCfg(
        enabled=True,
        random_com=True,
        randomize_foot_friction=False,
        randomize_base_mass=True,
        added_mass_range=(1.5, 1.5),
        randomize_kp=False,
        randomize_kd=False,
        encoder_bias_range=(0.0, 0.0),
    )
    provider = _FakeProvider(num_envs=2)
    encoder_bias = torch.zeros((2, 3), dtype=torch.float32)

    apply_warp_startup_domain_randomization(
        dr_cfg=dr,
        provider=provider,
        num_envs=2,
        device=torch.device("cpu"),
        encoder_bias=encoder_bias,
        foot_geom_ids=torch.tensor([0], dtype=torch.long),
        torso_body_id=2,
        actuator_ids=torch.tensor([0, 1, 2], dtype=torch.long),
        actuator_modes=("position", "position", "position"),
        sample_uniform=lambda shape, lo, hi: torch.full(tuple(shape), float(lo), dtype=torch.float32),
        sample_log_uniform=lambda shape, lo, hi: torch.full(tuple(shape), float(lo), dtype=torch.float32),
    )

    assert len(provider.expand_calls) == 1
    assert provider.expand_calls[0] == (
        "body_ipos",
        *COM_DERIVED_WARP_FIELDS,
        "body_mass",
        "body_subtreemass",
    )
    assert provider.recompute_calls == ["set_const"]
    torch.testing.assert_close(
        provider._arrays["body_mass"],
        torch.tensor([[0.0, 3.0, 8.5, 1.0], [0.0, 3.0, 8.5, 1.0]]),
    )


def test_validate_position_actuators_rejects_non_position_modes():
    validate_position_actuators(("position", "position"), context="randomize_kp")
    with pytest.raises(ValueError, match="velocity"):
        validate_position_actuators(("position", "velocity"), context="randomize_kp")
    with pytest.raises(ValueError, match="at least one"):
        validate_position_actuators((), context="randomize_kd")


def test_validate_range_rejects_invalid_bounds():
    assert validate_range("kp_multiplier_range", (0.8, 1.2), min_value=0.0) == (0.8, 1.2)
    with pytest.raises(ValueError, match=">= 0.0"):
        validate_range("kp_multiplier_range", (-0.1, 1.2), min_value=0.0)
    with pytest.raises(ValueError, match="low bound"):
        validate_range("kd_multiplier_range", (1.2, 0.8), min_value=0.0)
    with pytest.raises(ValueError, match="finite"):
        validate_range("added_mass_range", (float("nan"), 1.0))


# ---------------------------------------------------------------------------
# MuJoCo Warp CUDA physics & lifecycle tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("robot", ["go1", "g1"])
def test_warp_kp_randomization_signed_spring_torque_and_reset_isolation(robot: str):
    torch = _require_cuda_torch()
    from gobot.rl.locomotion.warp_env import WarpVelocityEnv

    cfg = _make_flat_cfg(robot)
    cfg.domain_randomization.enabled = True
    cfg.domain_randomization.random_com = False
    cfg.domain_randomization.randomize_foot_friction = False
    cfg.domain_randomization.encoder_bias_range = (0.0, 0.0)
    cfg.domain_randomization.randomize_kp = True
    cfg.domain_randomization.kp_multiplier_range = (0.5, 1.5)
    cfg.domain_randomization.randomize_kd = False

    env = WarpVelocityEnv(cfg, num_envs=2, device="cuda", seed=7, capture_graphs=True)
    try:
        aids = env._actuator_ids
        gainprm = env.provider.model_array("actuator_gainprm")
        biasprm = env.provider.model_array("actuator_biasprm")
        default_gain = env.provider.model_constant("actuator_gainprm").to(dtype=gainprm.dtype)[aids, 0]
        default_bias_kd = env.provider.model_constant("actuator_biasprm").to(dtype=biasprm.dtype)[aids, 2]

        assert gainprm.shape[0] == 2
        assert biasprm.shape[0] == 2

        sampled_kp = gainprm[:, aids, 0].clone()
        sampled_bias_kp = biasprm[:, aids, 1].clone()
        sampled_bias_kd = biasprm[:, aids, 2].clone()

        # Underlying Warp model storage matches the torch views in-place.
        np.testing.assert_allclose(
            env.provider._model.actuator_gainprm.numpy()[:, aids.cpu().numpy(), 0],
            sampled_kp.cpu().numpy(),
            rtol=0.0,
            atol=0.0,
        )
        # Position servo contract: biasprm[1] == -gainprm[0], kd untouched.
        torch.testing.assert_close(sampled_bias_kp, -sampled_kp, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(
            sampled_bias_kd,
            default_bias_kd.unsqueeze(0).expand_as(sampled_bias_kd),
            rtol=1e-6,
            atol=1e-6,
        )
        # Per-env scalar broadcast across all controlled joints, distinct across envs.
        ratios = sampled_kp / default_gain.unsqueeze(0)
        assert float((ratios - ratios[:, :1]).abs().max().item()) < 1e-6
        assert float(ratios.min().item()) >= 0.5 - 1e-6
        assert float(ratios.max().item()) <= 1.5 + 1e-6
        assert abs(float(ratios[0, 0].item() - ratios[1, 0].item())) > 1e-3

        # Same physical instant: zero velocity, small unsaturated +/- position error on joint 0.
        joint_idx = 0
        aid = int(aids[joint_idx].item())
        qpos_addr = int(env._joint_qpos_ids[joint_idx].item())
        dof_addr = int(env._joint_dof_ids[joint_idx].item())
        qpos_base = env.provider.model_constant("qpos0").to(dtype=env.provider.arrays["qpos"].dtype)
        qpos_base[2] += 1.0  # Airborne so no contact forces interfere.
        qpos_base[env._joint_qpos_ids] = env._default_joint_pos
        qvel_base = torch.zeros_like(env.provider.arrays["qvel"][0])

        def _check_signed_spring_torque():
            for delta_q in (0.02, -0.02):
                ctrl_base = torch.zeros_like(env.provider.arrays["ctrl"][0])
                ctrl_base[aids] = env._default_joint_pos
                ctrl_base[aid] = qpos_base[qpos_addr] + delta_q
                _set_uniform_robot_state(env, qpos_base=qpos_base, qvel_base=qvel_base, ctrl_base=ctrl_base)
                expected = sampled_kp[:, joint_idx] * delta_q
                actual_force = env.provider.arrays["actuator_force"][:, aid]
                actual_qfrc = env.provider.arrays["qfrc_actuator"][:, dof_addr]
                torch.testing.assert_close(actual_force, expected, rtol=1e-4, atol=1e-4)
                torch.testing.assert_close(actual_qfrc, expected, rtol=1e-4, atol=1e-4)
                assert float((actual_force[0] / actual_force[1]).item()) == pytest.approx(
                    float((sampled_kp[0, joint_idx] / sampled_kp[1, joint_idx]).item()),
                    rel=1e-4,
                )

        _check_signed_spring_torque()

        # Partial reset must preserve per-env gains and signed torque response.
        env.reset([0])
        torch.testing.assert_close(env.provider.model_array("actuator_gainprm")[:, aids, 0], sampled_kp)
        torch.testing.assert_close(env.provider.model_array("actuator_biasprm")[:, aids, 1], -sampled_kp)
        _check_signed_spring_torque()
    finally:
        env.close()


@pytest.mark.parametrize("robot", ["go1", "g1"])
def test_warp_kd_randomization_signed_damping_torque_and_reset_isolation(robot: str):
    torch = _require_cuda_torch()
    from gobot.rl.locomotion.warp_env import WarpVelocityEnv

    cfg = _make_flat_cfg(robot)
    cfg.domain_randomization.enabled = True
    cfg.domain_randomization.random_com = False
    cfg.domain_randomization.randomize_foot_friction = False
    cfg.domain_randomization.encoder_bias_range = (0.0, 0.0)
    cfg.domain_randomization.randomize_kp = False
    cfg.domain_randomization.randomize_kd = True
    cfg.domain_randomization.kd_multiplier_range = (0.5, 1.5)

    env = WarpVelocityEnv(cfg, num_envs=2, device="cuda", seed=11, capture_graphs=True)
    try:
        aids = env._actuator_ids
        gainprm = env.provider.model_array("actuator_gainprm")
        biasprm = env.provider.model_array("actuator_biasprm")
        default_bias_kp = env.provider.model_constant("actuator_biasprm").to(dtype=biasprm.dtype)[aids, 1]
        default_kd = -env.provider.model_constant("actuator_biasprm").to(dtype=biasprm.dtype)[aids, 2]

        # Only biasprm needs expansion when randomize_kp is disabled.
        assert gainprm.shape[0] == 1
        assert biasprm.shape[0] == 2

        sampled_kd = (-biasprm[:, aids, 2]).clone()
        torch.testing.assert_close(
            biasprm[:, aids, 1],
            default_bias_kp.unsqueeze(0).expand_as(biasprm[:, aids, 1]),
            rtol=1e-6,
            atol=1e-6,
        )
        ratios = sampled_kd / default_kd.unsqueeze(0)
        assert float((ratios - ratios[:, :1]).abs().max().item()) < 1e-6
        assert float(ratios.min().item()) >= 0.5 - 1e-6
        assert float(ratios.max().item()) <= 1.5 + 1e-6
        assert abs(float(ratios[0, 0].item() - ratios[1, 0].item())) > 1e-3

        # Same physical instant: zero position error, small unsaturated +/- joint velocity.
        joint_idx = 0
        aid = int(aids[joint_idx].item())
        dof_addr = int(env._joint_dof_ids[joint_idx].item())
        qpos_base = env.provider.model_constant("qpos0").to(dtype=env.provider.arrays["qpos"].dtype)
        qpos_base[2] += 1.0
        qpos_base[env._joint_qpos_ids] = env._default_joint_pos
        ctrl_base = torch.zeros_like(env.provider.arrays["ctrl"][0])
        ctrl_base[aids] = env._default_joint_pos

        def _check_signed_damping_torque():
            for qd in (0.5, -0.5):
                qvel_base = torch.zeros_like(env.provider.arrays["qvel"][0])
                qvel_base[dof_addr] = qd
                _set_uniform_robot_state(env, qpos_base=qpos_base, qvel_base=qvel_base, ctrl_base=ctrl_base)
                expected = -sampled_kd[:, joint_idx] * qd
                actual_force = env.provider.arrays["actuator_force"][:, aid]
                actual_qfrc = env.provider.arrays["qfrc_actuator"][:, dof_addr]
                torch.testing.assert_close(actual_force, expected, rtol=1e-4, atol=1e-4)
                torch.testing.assert_close(actual_qfrc, expected, rtol=1e-4, atol=1e-4)
                assert float((actual_force[0] / actual_force[1]).item()) == pytest.approx(
                    float((sampled_kd[0, joint_idx] / sampled_kd[1, joint_idx]).item()),
                    rel=1e-4,
                )

        _check_signed_damping_torque()

        env.reset([0])
        torch.testing.assert_close(-env.provider.model_array("actuator_biasprm")[:, aids, 2], sampled_kd)
        _check_signed_damping_torque()
    finally:
        env.close()


@pytest.mark.parametrize("robot", ["go1", "g1"])
def test_warp_kp_kd_disabled_preserves_legacy_startup_draws(robot: str):
    torch = _require_cuda_torch()
    from gobot.rl.locomotion.warp_env import WarpVelocityEnv

    cfg = _make_flat_cfg(robot)
    env = WarpVelocityEnv(cfg, num_envs=4, device="cuda", seed=123, capture_graphs=False)
    try:
        assert env.provider.model_array("actuator_gainprm").shape[0] == 1
        assert env.provider.model_array("actuator_biasprm").shape[0] == 1

        env.reset(seed=123)
        action = torch.full((4, env.num_actions), 0.05, device="cuda")
        for _ in range(3):
            state = env.step(action)
            assert torch.isfinite(state.obs["actor"]).all()
            assert torch.isfinite(state.reward).all()

        expected = _LEGACY_DR_BASELINE[robot]
        assert env.provider.model_array("geom_friction")[:, env._foot_geom_ids].cpu().numpy().tobytes().hex()[:64] == expected["friction"]
        assert env.provider.model_array("body_ipos")[:, env._torso_body_id].cpu().numpy().tobytes().hex()[:64] == expected["ipos"]
        assert env._encoder_bias.cpu().numpy().tobytes().hex()[:64] == expected["enc_bias"]
    finally:
        env.close()


@pytest.mark.parametrize("robot", ["go1", "g1"])
def test_warp_random_com_per_env_derived_constants_match_mujoco(robot: str):
    torch = _require_cuda_torch()
    from gobot.rl.locomotion.warp_env import WarpVelocityEnv

    cfg = _make_flat_cfg(robot)
    cfg.domain_randomization.enabled = True
    cfg.domain_randomization.random_com = True
    cfg.domain_randomization.com_offset_x = (-0.05, 0.05)
    cfg.domain_randomization.com_offset_y = (-0.04, 0.04)
    cfg.domain_randomization.com_offset_z = (-0.05, 0.05)
    cfg.domain_randomization.randomize_foot_friction = False
    cfg.domain_randomization.encoder_bias_range = (0.0, 0.0)
    cfg.domain_randomization.randomize_kp = False
    cfg.domain_randomization.randomize_kd = False

    env = WarpVelocityEnv(cfg, num_envs=2, device="cuda", seed=23, capture_graphs=True)
    try:
        body_ipos = env.provider.model_array("body_ipos").clone()
        body_invweight0 = env.provider.model_array("body_invweight0").clone()
        dof_invweight0 = env.provider.model_array("dof_invweight0").clone()
        actuator_acc0 = env.provider.model_array("actuator_acc0").clone()

        assert body_ipos.shape[0] == 2
        assert body_invweight0.shape[0] == 2
        assert dof_invweight0.shape[0] == 2
        assert actuator_acc0.shape[0] == 2

        # Environments must have distinct COM offsets and distinct derived constants.
        assert float((body_ipos[0, env._torso_body_id] - body_ipos[1, env._torso_body_id]).abs().max().item()) > 1e-3
        assert float((body_invweight0[0] - body_invweight0[1]).abs().max().item()) > 1e-3
        assert float((dof_invweight0[0] - dof_invweight0[1]).abs().max().item()) > 1e-3
        assert float((actuator_acc0[0] - actuator_acc0[1]).abs().max().item()) > 1e-3

        # Each Warp world must match an independent native MuJoCo mj_setConst model.
        for env_id in range(2):
            m_ref = copy.copy(env.provider._mj_model)
            m_ref.body_ipos[env._torso_body_id] = body_ipos[env_id, env._torso_body_id].cpu().numpy()
            d_ref = mujoco.MjData(m_ref)
            mujoco.mj_setConst(m_ref, d_ref)

            np.testing.assert_allclose(
                body_invweight0[env_id].cpu().numpy(),
                m_ref.body_invweight0,
                rtol=1e-4,
                atol=1e-4,
            )
            np.testing.assert_allclose(
                dof_invweight0[env_id].cpu().numpy(),
                m_ref.dof_invweight0,
                rtol=1e-4,
                atol=1e-4,
            )
            np.testing.assert_allclose(
                actuator_acc0[env_id].cpu().numpy(),
                m_ref.actuator_acc0,
                rtol=1e-4,
                atol=1e-4,
            )

        # Partial reset under capture_graphs=True must keep COM and derived constants isolated.
        env.reset([0])
        zeros = torch.zeros((2, env.num_actions), device="cuda")
        for _ in range(2):
            state = env.step(zeros)
            assert torch.isfinite(state.obs["actor"]).all()
            assert torch.isfinite(state.reward).all()
        torch.testing.assert_close(env.provider.model_array("body_ipos"), body_ipos)
        torch.testing.assert_close(env.provider.model_array("body_invweight0"), body_invweight0)
        torch.testing.assert_close(env.provider.model_array("dof_invweight0"), dof_invweight0)
        torch.testing.assert_close(env.provider.model_array("actuator_acc0"), actuator_acc0)
    finally:
        env.close()


def test_warp_kp_and_kd_combined_with_capture_graphs_and_partial_reset():
    torch = _require_cuda_torch()
    from gobot.rl.locomotion.warp_env import WarpVelocityEnv

    cfg = _make_flat_cfg("g1")
    cfg.domain_randomization.enabled = True
    cfg.domain_randomization.randomize_kp = True
    cfg.domain_randomization.kp_multiplier_range = (0.85, 1.15)
    cfg.domain_randomization.randomize_kd = True
    cfg.domain_randomization.kd_multiplier_range = (0.8, 1.2)

    env = WarpVelocityEnv(cfg, num_envs=4, device="cuda", seed=19, capture_graphs=True)
    try:
        aids = env._actuator_ids
        kp_before = env.provider.model_array("actuator_gainprm")[:, aids, 0].clone()
        kd_before = (-env.provider.model_array("actuator_biasprm")[:, aids, 2]).clone()

        env.reset(seed=19)
        zeros = torch.zeros((4, env.num_actions), device="cuda")
        for _ in range(3):
            state = env.step(zeros)
            assert torch.isfinite(state.obs["actor"]).all()
            assert torch.isfinite(state.reward).all()

        env.reset([0, 2])
        state = env.step(zeros)
        assert torch.isfinite(state.obs["actor"]).all()
        assert torch.isfinite(state.reward).all()
        torch.testing.assert_close(env.provider.model_array("actuator_gainprm")[:, aids, 0], kp_before)
        torch.testing.assert_close(-env.provider.model_array("actuator_biasprm")[:, aids, 2], kd_before)
    finally:
        env.close()


@pytest.mark.parametrize("robot", ["go1", "g1"])
def test_warp_base_mass_airborne_xfrc_acceleration_and_mujoco_parity(robot: str):
    torch = _require_cuda_torch()
    from gobot.rl.locomotion.warp_env import WarpVelocityEnv

    cfg = _make_flat_cfg(robot)
    cfg.domain_randomization.enabled = True
    cfg.domain_randomization.random_com = False
    cfg.domain_randomization.randomize_foot_friction = False
    cfg.domain_randomization.encoder_bias_range = (0.0, 0.0)
    cfg.domain_randomization.randomize_base_mass = True
    cfg.domain_randomization.added_mass_range = (-1.5, 4.5)
    cfg.domain_randomization.randomize_kp = False
    cfg.domain_randomization.randomize_kd = False

    env = WarpVelocityEnv(cfg, num_envs=2, device="cuda", seed=31, capture_graphs=True)
    try:
        body_mass = env.provider.model_array("body_mass").clone()
        body_subtreemass = env.provider.model_array("body_subtreemass").clone()
        body_invweight0 = env.provider.model_array("body_invweight0").clone()
        dof_invweight0 = env.provider.model_array("dof_invweight0").clone()
        actuator_acc0 = env.provider.model_array("actuator_acc0").clone()
        default_mass = env.provider.model_constant("body_mass").to(dtype=body_mass.dtype)

        assert body_mass.shape[0] == 2
        assert body_subtreemass.shape[0] == 2
        assert body_invweight0.shape[0] == 2
        assert dof_invweight0.shape[0] == 2
        assert actuator_acc0.shape[0] == 2
        # Matches CPU semantics: body_inertia is preserved rather than rescaled.
        assert env.provider.model_array("body_inertia").shape[0] == 1

        # Only torso_body_id changes; every other body (including G1 pelvis) stays unchanged.
        other_mask = torch.ones(body_mass.shape[1], dtype=torch.bool, device=body_mass.device)
        other_mask[env._torso_body_id] = False
        torch.testing.assert_close(
            body_mass[:, other_mask],
            default_mass[other_mask].unsqueeze(0).expand(2, -1),
            rtol=0.0,
            atol=0.0,
        )
        delta_mass = body_mass[:, env._torso_body_id] - default_mass[env._torso_body_id]
        assert float(delta_mass.min().item()) >= -1.5 - 1e-5
        assert float(delta_mass.max().item()) <= 4.5 + 1e-5
        assert abs(float((delta_mass[0] - delta_mass[1]).item())) > 0.2

        # Each Warp world must match an independent native MuJoCo mj_setConst model.
        for env_id in range(2):
            m_ref = copy.copy(env.provider._mj_model)
            m_ref.body_mass[env._torso_body_id] = float(body_mass[env_id, env._torso_body_id].item())
            d_ref = mujoco.MjData(m_ref)
            mujoco.mj_setConst(m_ref, d_ref)

            np.testing.assert_allclose(
                body_subtreemass[env_id].cpu().numpy(),
                m_ref.body_subtreemass,
                rtol=1e-4,
                atol=1e-4,
            )
            np.testing.assert_allclose(
                body_invweight0[env_id].cpu().numpy(),
                m_ref.body_invweight0,
                rtol=1e-4,
                atol=1e-4,
            )
            np.testing.assert_allclose(
                dof_invweight0[env_id].cpu().numpy(),
                m_ref.dof_invweight0,
                rtol=1e-4,
                atol=1e-4,
            )
            np.testing.assert_allclose(
                actuator_acc0[env_id].cpu().numpy(),
                m_ref.actuator_acc0,
                rtol=1e-4,
                atol=1e-4,
            )

        # Airborne horizontal external force test: whole-body COM x acceleration == F_x / M_total.
        qpos_base = env.provider.model_constant("qpos0").to(dtype=env.provider.arrays["qpos"].dtype)
        qpos_base[2] += 3.0
        qpos_base[env._joint_qpos_ids] = env._default_joint_pos
        qvel_base = torch.zeros_like(env.provider.arrays["qvel"][0])
        ctrl_base = torch.zeros_like(env.provider.arrays["ctrl"][0])
        ctrl_base[env._actuator_ids] = env._default_joint_pos
        dt = float(env.provider._mj_model.opt.timestep)
        fx = 120.0
        total_mass = body_subtreemass[:, env._base_body_id]
        expected_acc_x = fx / total_mass

        def _check_airborne_horizontal_acc():
            _set_uniform_robot_state(env, qpos_base=qpos_base, qvel_base=qvel_base, ctrl_base=ctrl_base)
            com0 = env.provider.arrays["subtree_com"][:, env._base_body_id, 0].clone()
            env.provider.arrays["xfrc_applied"].zero_()
            env.provider.arrays["xfrc_applied"][:, env._torso_body_id, 0] = fx
            env.provider.step()
            com1 = env.provider.arrays["subtree_com"][:, env._base_body_id, 0].clone()
            env.provider.step()
            com2 = env.provider.arrays["subtree_com"][:, env._base_body_id, 0].clone()
            env.provider.arrays["xfrc_applied"].zero_()

            # Second finite difference of whole-body COM x over two constant-force physics substeps.
            actual_acc_x = (com2 - 2.0 * com1 + com0) / (dt * dt)
            torch.testing.assert_close(actual_acc_x, expected_acc_x, rtol=2e-3, atol=2e-3)
            assert float((actual_acc_x[0] / actual_acc_x[1]).item()) == pytest.approx(
                float((total_mass[1] / total_mass[0]).item()),
                rel=2e-3,
            )

        _check_airborne_horizontal_acc()

        # Partial reset under capture_graphs=True must preserve per-env mass, derived arrays, and response.
        env.reset([0])
        torch.testing.assert_close(env.provider.model_array("body_mass"), body_mass)
        torch.testing.assert_close(env.provider.model_array("body_subtreemass"), body_subtreemass)
        torch.testing.assert_close(env.provider.model_array("body_invweight0"), body_invweight0)
        torch.testing.assert_close(env.provider.model_array("dof_invweight0"), dof_invweight0)
        torch.testing.assert_close(env.provider.model_array("actuator_acc0"), actuator_acc0)
        _check_airborne_horizontal_acc()
    finally:
        env.close()


def test_warp_base_mass_clamps_to_min_body_mass():
    torch = _require_cuda_torch()
    from gobot.rl.locomotion.warp_env import WarpVelocityEnv

    cfg = _make_flat_cfg("go1")
    cfg.domain_randomization.enabled = True
    cfg.domain_randomization.random_com = False
    cfg.domain_randomization.randomize_foot_friction = False
    cfg.domain_randomization.encoder_bias_range = (0.0, 0.0)
    cfg.domain_randomization.randomize_base_mass = True
    cfg.domain_randomization.added_mass_range = (-100.0, -100.0)

    env = WarpVelocityEnv(cfg, num_envs=2, device="cuda", seed=3, capture_graphs=False)
    try:
        torso_mass = env.provider.model_array("body_mass")[:, env._torso_body_id]
        torch.testing.assert_close(
            torso_mass,
            torch.full_like(torso_mass, MIN_BODY_MASS),
            rtol=0.0,
            atol=0.0,
        )
        assert torch.isfinite(env.provider.model_array("body_subtreemass")).all()
        assert torch.isfinite(env.provider.model_array("body_invweight0")).all()
    finally:
        env.close()


def test_warp_and_cpu_fixed_dr_semantics_parity():
    torch = _require_cuda_torch()
    from gobot.rl.locomotion.cpu_env import CpuVelocityEnv
    from gobot.rl.locomotion.warp_env import WarpVelocityEnv

    def _fixed_dr_cfg():
        cfg = _make_flat_cfg("go1")
        cfg.spawn_jitter = 0.0
        cfg.randomize_reset_yaw = False
        cfg.reset_z_range = (0.0, 0.0)
        cfg.domain_randomization.enabled = True
        cfg.domain_randomization.random_com = True
        cfg.domain_randomization.com_offset_x = (0.02, 0.02)
        cfg.domain_randomization.com_offset_y = (-0.01, -0.01)
        cfg.domain_randomization.com_offset_z = (0.015, 0.015)
        cfg.domain_randomization.randomize_foot_friction = True
        cfg.domain_randomization.foot_friction_slide_range = (0.9, 0.9)
        cfg.domain_randomization.foot_friction_spin_range = (0.005, 0.005)
        cfg.domain_randomization.foot_friction_roll_range = (0.001, 0.001)
        cfg.domain_randomization.encoder_bias_range = (0.0, 0.0)
        cfg.domain_randomization.randomize_base_mass = True
        cfg.domain_randomization.added_mass_range = (2.0, 2.0)
        cfg.domain_randomization.randomize_kp = True
        cfg.domain_randomization.kp_multiplier_range = (1.15, 1.15)
        cfg.domain_randomization.randomize_kd = True
        cfg.domain_randomization.kd_multiplier_range = (0.85, 0.85)
        return cfg

    cpu_env = CpuVelocityEnv(_fixed_dr_cfg(), num_envs=2, device="cpu", seed=5, max_episode_length=64)
    warp_env = WarpVelocityEnv(_fixed_dr_cfg(), num_envs=2, device="cuda", seed=5, capture_graphs=False)
    try:
        cpu_env.reset(seed=5)
        warp_env.reset(seed=5)
        action_np = np.full((2, cpu_env.num_actions), 0.05, dtype=np.float32)
        action_th = torch.as_tensor(action_np, device="cuda")
        for _ in range(3):
            cpu_state = cpu_env.step(action_np)
            warp_state = warp_env.step(action_th)
        # Joint positions/velocities and projected gravity in actor obs (skip command slice).
        cpu_obs = np.asarray(cpu_state.obs["actor"], dtype=np.float32)
        warp_obs = warp_state.obs["actor"].cpu().numpy()
        # Compare base_lin_vel (0:3), base_ang_vel (3:6), projected_gravity (6:9), joint_pos (12:24), joint_vel (24:36).
        for sl in (slice(0, 9), slice(12, 36)):
            np.testing.assert_allclose(warp_obs[:, sl], cpu_obs[:, sl], rtol=5e-2, atol=5e-2)
    finally:
        cpu_env.close()
        warp_env.close()


def test_warp_all_startup_randomizers_combined_with_capture_graphs():
    torch = _require_cuda_torch()
    from gobot.rl.locomotion.warp_env import WarpVelocityEnv

    cfg = _make_flat_cfg("g1")
    cfg.domain_randomization.enabled = True
    cfg.domain_randomization.random_com = True
    cfg.domain_randomization.randomize_foot_friction = True
    cfg.domain_randomization.randomize_base_mass = True
    cfg.domain_randomization.added_mass_range = (-1.5, 1.5)
    cfg.domain_randomization.randomize_kp = True
    cfg.domain_randomization.kp_multiplier_range = (0.85, 1.15)
    cfg.domain_randomization.randomize_kd = True
    cfg.domain_randomization.kd_multiplier_range = (0.85, 1.15)

    env = WarpVelocityEnv(cfg, num_envs=4, device="cuda", seed=41, capture_graphs=True)
    try:
        aids = env._actuator_ids
        mass_before = env.provider.model_array("body_mass").clone()
        subtreemass_before = env.provider.model_array("body_subtreemass").clone()
        ipos_before = env.provider.model_array("body_ipos").clone()
        kp_before = env.provider.model_array("actuator_gainprm")[:, aids, 0].clone()
        kd_before = (-env.provider.model_array("actuator_biasprm")[:, aids, 2]).clone()

        env.reset(seed=41)
        zeros = torch.zeros((4, env.num_actions), device="cuda")
        for _ in range(4):
            state = env.step(zeros)
            assert torch.isfinite(state.obs["actor"]).all()
            assert torch.isfinite(state.reward).all()

        env.reset([0, 2])
        state = env.step(zeros)
        assert torch.isfinite(state.obs["actor"]).all()
        assert torch.isfinite(state.reward).all()

        torch.testing.assert_close(env.provider.model_array("body_mass"), mass_before)
        torch.testing.assert_close(env.provider.model_array("body_subtreemass"), subtreemass_before)
        torch.testing.assert_close(env.provider.model_array("body_ipos"), ipos_before)
        torch.testing.assert_close(env.provider.model_array("actuator_gainprm")[:, aids, 0], kp_before)
        torch.testing.assert_close(-env.provider.model_array("actuator_biasprm")[:, aids, 2], kd_before)
    finally:
        env.close()
