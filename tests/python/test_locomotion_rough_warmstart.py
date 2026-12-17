"""Unit and integration tests for Step 4B rough warm-start and manifest/export/playback parity."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from gobot.rl.checkpoint_policy import CheckpointPolicy
from gobot.rl.locomotion import make_velocity_env
from gobot.rl.locomotion.eval.assessment import (
    describe_scene_terrain_resource,
    evaluate as evaluate_assessment,
    resolve_evaluation_scene_path,
)
from gobot.rl.locomotion.eval.diagnostics import (
    DiagnosticScenarioSpec,
    _ActiveLandingCounter,
    _build_env_cfg_for_manifest,
    evaluate_diagnostics,
)
from gobot.rl.locomotion.eval.verify_export import verify_export
from gobot.rl.locomotion.manifest import (
    apply_manifest_runtime_overrides,
    build_policy_manifest,
    deployment_manifest,
    validate_obs_expansion_source,
    validate_policy,
)
from gobot.rl.locomotion.observation import VelocityActorObservationAssembler
from gobot.rl.locomotion.presets import Experiment, task_config
from gobot.rl.locomotion.symmetry import symmetry_spec_from_env
from gobot.rl.locomotion.training import (
    agent_config,
    expand_actor_state_dict_for_obs_prefix,
    run,
)
from gobot.rl.policy import (
    policy_manifest_from_checkpoint,
    policy_manifest_from_onnx_metadata,
)
from gobot.rl.rsl_rl import RslRlVecEnvWrapper


REPO_ROOT = Path(__file__).resolve().parents[2]


def _configure_a16_clock(cfg, *, run_launch_clock_s: float = 0.40) -> None:
    cfg.gait_clock.enabled = True
    cfg.gait_clock.period = 0.65
    cfg.gait_clock.fast_period = 0.58
    cfg.gait_clock.period_magnitude_range = (1.0, 2.4)
    cfg.gait_clock.fast_weight = 1.0
    cfg.gait_clock.swing_ratio = 0.3
    cfg.gait_clock.fast_swing_ratio = 0.4
    cfg.gait_clock.reference = (0.25, 0.15, 0.6)
    cfg.gait_clock.amp_magnitude = 1.8
    cfg.gait_clock.blend_time_constant = 0.3
    cfg.gait_clock.stand_threshold = 0.05
    cfg.gait_clock.start_hold_time = 0.2
    cfg.gait_clock.finish_step_on_stop = True
    cfg.gait_clock.closing_step_on_stop = False
    cfg.gait_clock.run_speed = 1.2
    cfg.gait_clock.run_resume_time = 0.02
    cfg.gait_clock.run_launch_clock_s = float(run_launch_clock_s)
    cfg.gait_clock.require_feet_down_on_run_resume = True
    cfg.gait_clock.randomize_start_foot = True
    cfg.gait_clock.default_start_foot = "left"


def _make_tiny_flat_parent(tmp_path: Path) -> tuple[Path, dict]:
    exp = Experiment(
        robot="g1",
        recipe="baseline",
        stage="flat",
        seed=42,
        num_envs=2,
        iterations=1,
        hours=0.1,
        save_interval=1,
        use_symmetry_augmentation=True,
    )
    cfg = task_config(exp)
    _configure_a16_clock(cfg, run_launch_clock_s=0.40)
    agent = agent_config(exp, experiment_name=cfg.name)
    agent["num_steps_per_env"] = 4
    agent["actor"]["hidden_dims"] = [64, 32]
    agent["critic"]["hidden_dims"] = [64, 32]

    out_dir = tmp_path / "flat_parent"
    run(
        exp,
        out_dir,
        task_cfg=cfg,
        agent_cfg=agent,
        backend="mujoco-cpu",
        device="cpu",
        no_eval=True,
    )
    ckpt_path = out_dir / "model_final.pt"
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    # Simulate an 18k flat checkpoint with high EmpiricalNormalization count (~4.42e8).
    payload["actor_state_dict"]["obs_normalizer.count"] = torch.tensor(442_368_000, dtype=torch.int64)
    torch.save(payload, ckpt_path)
    return ckpt_path, payload


def _make_rough_cfg(exp: Experiment, *, ccd_iters: int = 50, run_launch_clock_s: float = 0.40):
    cfg = task_config(exp)
    cfg.scene_path = "res://g1_scene.jscn"
    cfg.observations.include_height_scan = True
    cfg.mujoco_solver_settings = {
        **cfg.mujoco_solver_settings,
        "convex_collision_iterations": int(ccd_iters),
    }
    cfg.running_terrain_types = (0, 3, 4)
    cfg.max_running_terrain_level = 2
    _configure_a16_clock(cfg, run_launch_clock_s=run_launch_clock_s)
    return cfg


def test_obs_expansion_weight_migration_and_step0_action_identity(tmp_path):
    """102 -> 289 zero-padded actor migration matches step-0 deterministic actions identically."""
    ckpt_path, payload = _make_tiny_flat_parent(tmp_path)
    source_manifest = policy_manifest_from_checkpoint(payload)
    assert source_manifest is not None
    assert source_manifest.observation_spec["dim"] == 102

    rough_exp = Experiment(
        robot="g1",
        recipe="baseline",
        stage="rough",
        seed=43,
        num_envs=2,
        iterations=1,
        hours=0.1,
        save_interval=1,
        use_symmetry_augmentation=True,
    )
    rough_cfg = _make_rough_cfg(rough_exp, ccd_iters=50)
    rough_agent = agent_config(rough_exp, experiment_name=rough_cfg.name)
    rough_agent["num_steps_per_env"] = 4
    rough_agent["actor"]["hidden_dims"] = [64, 32]
    rough_agent["critic"]["hidden_dims"] = [64, 32]

    env = make_velocity_env(rough_cfg, backend="mujoco-cpu", num_envs=2, device="cpu", seed=43)
    try:
        wrapper = RslRlVecEnvWrapper(env, device="cpu")
        target_manifest = build_policy_manifest(wrapper, rough_cfg, rough_agent, Path(rough_cfg.project_path))
        assert target_manifest.observation_spec["dim"] == 289

        info = validate_obs_expansion_source(
            source_manifest, env, rough_cfg, target_model_cfg=target_manifest.model
        )
        assert info["source_obs_dim"] == 102
        assert info["target_obs_dim"] == 289
        assert info["appended_fields"] == ("height_scan",)

        # Build dummy target state_dict matching 289-dim actor with distinct fresh distribution std.
        src_actor = payload["actor_state_dict"]
        target_actor = {}
        for k, v in src_actor.items():
            if k == "mlp.0.weight":
                target_actor[k] = torch.randn(v.shape[0], 289, dtype=v.dtype)
            elif k in ("obs_normalizer._mean", "obs_normalizer._var", "obs_normalizer._std"):
                target_actor[k] = torch.full((1, 289), 9.0, dtype=v.dtype)
            elif k == "obs_normalizer.count":
                target_actor[k] = torch.tensor(0, dtype=v.dtype)
            elif k == "distribution.std_param":
                target_actor[k] = torch.full_like(v, 1.0)
            else:
                target_actor[k] = torch.randn_like(v)

        expanded = expand_actor_state_dict_for_obs_prefix(
            src_actor,
            target_actor,
            source_obs_dim=102,
            target_obs_dim=289,
            normalizer_max_count=1_000_000,
        )

        # Verify weight zero-padding, preserved prefix, capped count, and fresh distribution std.
        assert torch.equal(expanded["mlp.0.weight"][:, :102], src_actor["mlp.0.weight"])
        assert torch.equal(expanded["mlp.0.weight"][:, 102:], torch.zeros(64, 187))
        assert torch.equal(expanded["mlp.2.weight"], src_actor["mlp.2.weight"])
        assert torch.equal(expanded["mlp.4.weight"], src_actor["mlp.4.weight"])
        assert torch.equal(expanded["obs_normalizer._mean"][:, :102], src_actor["obs_normalizer._mean"])
        assert torch.equal(expanded["obs_normalizer._std"][:, :102], src_actor["obs_normalizer._std"])
        assert int(expanded["obs_normalizer.count"].item()) == 1_000_000
        assert torch.equal(expanded["distribution.std_param"], target_actor["distribution.std_param"])

        # Step-0 deterministic action identity across arbitrary height_scan tails.
        parent_policy = CheckpointPolicy(src_actor, source_manifest).eval()
        expanded_policy = CheckpointPolicy(expanded, target_manifest).eval()
        rng = torch.Generator().manual_seed(77)
        obs_102 = torch.randn(32, 102, generator=rng)
        height_wild = torch.randn(32, 187, generator=rng) * 50.0 + 12.0
        obs_289 = torch.cat((obs_102, height_wild), dim=-1)
        with torch.inference_mode():
            act_parent = parent_policy(obs_102)
            act_expanded = expanded_policy(obs_289)
        max_err = float((act_parent - act_expanded).abs().max().item())
        assert max_err <= 1.0e-6, f"step-0 action mismatch: {max_err}"

        # Verify CPU 289-dim symmetry spec derivation (height_scan involution).
        sym = symmetry_spec_from_env(wrapper)
        assert sym.height_scan_mirror_index is not None
        assert len(sym.height_scan_mirror_index) == 187
        assert torch.allclose(sym.mirror_actor_obs(sym.mirror_actor_obs(obs_289)), obs_289, atol=1e-6)
    finally:
        env.close()


def test_obs_expansion_strict_contract_rejections(tmp_path):
    """Strict guardrails reject mismatched solver, clock, control, model, or disabled expansion flag."""
    ckpt_path, payload = _make_tiny_flat_parent(tmp_path)
    source_manifest = policy_manifest_from_checkpoint(payload)
    assert source_manifest is not None

    rough_exp = Experiment(
        robot="g1",
        recipe="baseline",
        stage="rough",
        seed=43,
        num_envs=2,
        iterations=1,
        hours=0.1,
        save_interval=1,
    )
    rough_cfg = _make_rough_cfg(rough_exp, ccd_iters=50)
    rough_agent = agent_config(rough_exp, experiment_name=rough_cfg.name)
    rough_agent["num_steps_per_env"] = 4
    rough_agent["actor"]["hidden_dims"] = [64, 32]
    rough_agent["critic"]["hidden_dims"] = [64, 32]

    # Default initialize (initialize_obs_expansion=False) MUST still reject 102 -> 289.
    with pytest.raises((ValueError, RuntimeError)):
        run(
            rough_exp,
            tmp_path / "reject_default_init",
            task_cfg=rough_cfg,
            agent_cfg=rough_agent,
            backend="mujoco-cpu",
            device="cpu",
            initialize=ckpt_path,
            initialize_obs_expansion=False,
            no_eval=True,
        )

    # initialize_obs_expansion=True without initialize MUST fail.
    with pytest.raises(ValueError, match="initialize_obs_expansion requires initialize"):
        run(
            rough_exp,
            tmp_path / "reject_no_source",
            task_cfg=rough_cfg,
            agent_cfg=rough_agent,
            backend="mujoco-cpu",
            device="cpu",
            initialize=None,
            initialize_obs_expansion=True,
            no_eval=True,
        )

    # Mismatched convex_collision_iterations=500 MUST fail physics digest / solver check.
    bad_solver_cfg = _make_rough_cfg(rough_exp, ccd_iters=500)
    env_bad_solver = make_velocity_env(bad_solver_cfg, backend="mujoco-cpu", num_envs=1, device="cpu", seed=43)
    try:
        with pytest.raises(ValueError, match="physics digest|solver settings"):
            validate_obs_expansion_source(source_manifest, env_bad_solver, bad_solver_cfg)
    finally:
        env_bad_solver.close()

    # Mismatched gait_clock.run_launch_clock_s, kp, and hidden_dims MUST fail.
    env_ok = make_velocity_env(rough_cfg, backend="mujoco-cpu", num_envs=1, device="cpu", seed=43)
    try:
        bad_clock_cfg = deepcopy(rough_cfg)
        bad_clock_cfg.gait_clock.run_launch_clock_s = 0.0
        with pytest.raises(ValueError, match="bipedal gait clock"):
            validate_obs_expansion_source(source_manifest, env_ok, bad_clock_cfg)

        bad_kp_cfg = deepcopy(rough_cfg)
        bad_kp_cfg.kp = tuple(v * 1.1 for v in rough_cfg.kp)
        with pytest.raises(ValueError, match="control 'kp'"):
            validate_obs_expansion_source(source_manifest, env_ok, bad_kp_cfg)

        with pytest.raises(ValueError, match="hidden_dims"):
            validate_obs_expansion_source(
                source_manifest,
                env_ok,
                rough_cfg,
                target_model_cfg={"type": "mlp", "activation": "elu", "hidden_dims": (128, 64), "obs_normalizer_eps": 1e-2},
            )

        # Empty or whitespace-only robot physics scene_digest MUST be rejected.
        for empty_digest in ("", "   "):
            empty_digest_manifest = replace(source_manifest, scene_digest=empty_digest)
            with pytest.raises(ValueError, match="non-empty robot physics scene_digest"):
                validate_obs_expansion_source(empty_digest_manifest, env_ok, rough_cfg)
    finally:
        env_ok.close()


def test_eval_scene_resolution_no_silent_fallback_and_resource_hashes(tmp_path):
    """Same-stage missing scene fails loudly, cross-stage flat->rough requires explicit scene_path, and reports log resource hashes."""
    flat_ckpt, flat_payload = _make_tiny_flat_parent(tmp_path)
    flat_manifest = policy_manifest_from_checkpoint(flat_payload)
    assert flat_manifest is not None
    flat_exp = Experiment(**flat_payload["infos"]["experiment"])
    flat_cfg = task_config(flat_exp, play=True)

    # 1. Cross-stage flat -> rough WITHOUT explicit scene_path MUST raise ValueError (no silent fallback to g1_velocity_scene).
    with pytest.raises(ValueError, match="cross-stage evaluation.*explicit scene_path"):
        resolve_evaluation_scene_path(flat_cfg, flat_manifest, exp=flat_exp, terrain="rough")
    with pytest.raises(ValueError, match="cross-stage evaluation.*explicit scene_path"):
        _build_env_cfg_for_manifest(
            flat_manifest, robot="g1", terrain="rough", experiment_info=flat_payload["infos"]["experiment"]
        )
    with pytest.raises(ValueError, match="cross-stage evaluation.*explicit scene_path"):
        evaluate_assessment(
            flat_ckpt,
            tmp_path / "reject_cross_stage.json",
            steps=2,
            count=2,
            backend="mujoco-cpu",
            device="cpu",
            terrain="rough",
        )

    # 2. Cross-stage flat -> rough WITH explicit scene_path binds directly to g1_scene.jscn (rough_terrain.jres).
    _, explicit_cfg = _build_env_cfg_for_manifest(
        flat_manifest,
        robot="g1",
        terrain="rough",
        experiment_info=flat_payload["infos"]["experiment"],
        scene_path="res://g1_scene.jscn",
    )
    assert explicit_cfg.scene_path == "res://g1_scene.jscn"
    meta = describe_scene_terrain_resource(explicit_cfg.project_path, explicit_cfg.scene_path)
    assert meta["scene_path"] == "res://g1_scene.jscn"
    assert meta["terrain_resource_path"] == "res://terrain/rough_terrain.jres"
    assert meta["scene_sha256"] and meta["scene_sha256"].startswith("sha256:")
    assert meta["terrain_resource_sha256"] and meta["terrain_resource_sha256"].startswith("sha256:")

    # 3. Same-stage missing scene file MUST raise FileNotFoundError instead of falling back to another terrain.
    missing_flat_manifest = replace(flat_manifest, scene_path="res://nonexistent_flat_scene.jscn")
    with pytest.raises(FileNotFoundError, match="same-stage evaluation scene from manifest is missing"):
        _build_env_cfg_for_manifest(
            missing_flat_manifest,
            robot="g1",
            terrain="flat",
            experiment_info=flat_payload["infos"]["experiment"],
        )
    missing_rough_exp = replace(flat_exp, stage="rough")
    missing_rough_manifest = replace(
        flat_manifest,
        task_name="g1_rough_velocity",
        scene_path="res://nonexistent_rough_scene.jscn",
    )
    with pytest.raises(FileNotFoundError, match="same-stage evaluation scene from manifest is missing"):
        _build_env_cfg_for_manifest(
            missing_rough_manifest,
            robot="g1",
            terrain="rough",
            experiment_info={**flat_payload["infos"]["experiment"], "stage": "rough"},
        )
    # Missing explicit scene_path also raises FileNotFoundError.
    with pytest.raises(FileNotFoundError, match="explicit evaluation scene not found"):
        resolve_evaluation_scene_path(
            flat_cfg, flat_manifest, exp=missing_rough_exp, terrain="rough", scene_path="res://does_not_exist.jscn"
        )

    # 3b. Empty or whitespace manifest.scene_path MUST NOT silently fall back to g1_velocity_scene.jscn;
    #     it must raise ValueError unless an explicit scene_path is supplied.
    for empty_scene in ("", "   "):
        empty_rough_manifest = replace(
            flat_manifest,
            task_name="g1_rough_velocity",
            scene_path=empty_scene,
        )
        with pytest.raises(ValueError, match="empty manifest scene_path.*explicit scene_path"):
            resolve_evaluation_scene_path(flat_cfg, empty_rough_manifest, exp=missing_rough_exp, terrain="rough")
        with pytest.raises(ValueError, match="empty manifest scene_path.*explicit scene_path"):
            _build_env_cfg_for_manifest(
                empty_rough_manifest,
                robot="g1",
                terrain="rough",
                experiment_info={**flat_payload["infos"]["experiment"], "stage": "rough"},
            )
        # Supplying an explicit scene_path resolves cleanly for legacy manifests with empty scene_path.
        assert (
            resolve_evaluation_scene_path(
                flat_cfg,
                empty_rough_manifest,
                exp=missing_rough_exp,
                terrain="rough",
                scene_path="res://g1_scene.jscn",
            )
            == "res://g1_scene.jscn"
        )
        # Same-stage flat manifest with empty scene_path also requires explicit scene_path.
        empty_flat_manifest = replace(flat_manifest, scene_path=empty_scene)
        with pytest.raises(ValueError, match="empty manifest scene_path.*explicit scene_path"):
            resolve_evaluation_scene_path(flat_cfg, empty_flat_manifest, exp=flat_exp, terrain="flat")

    # 3c. build_policy_manifest rejects empty cfg.scene_path for newly authored manifests.
    from gobot.rl.locomotion.manifest import build_policy_manifest

    bad_cfg = task_config(flat_exp, play=True)
    bad_cfg.scene_path = "   "
    with pytest.raises(ValueError, match="non-empty cfg.scene_path"):
        build_policy_manifest(None, bad_cfg, {}, Path(bad_cfg.project_path))

    # 4. End-to-end diagnostics and assessment reports record resolved scene/terrain paths and SHA-256 digests.
    short_spec = (
        DiagnosticScenarioSpec(
            "smoke_fwd",
            "low_speed",
            (0.2, 0.0, 0.0),
            steps=8,
            sequence=((0.0, (0.0, 0.0, 0.0)), (0.04, (0.2, 0.0, 0.0))),
            steady_start_s=0.06,
        ),
    )
    diag_rep = evaluate_diagnostics(
        flat_ckpt,
        tmp_path / "diag_smoke.json",
        scenarios=short_spec,
        num_envs=2,
        seed=71,
        backend="mujoco-cpu",
        device="cpu",
        terrain="flat",
    )
    assert diag_rep["source_scene_path"] == "res://g1_flat_scene.jscn"
    assert diag_rep["terrain_resource_path"] == "res://terrain/flat_terrain.jres"
    assert diag_rep["source_scene_sha256"].startswith("sha256:")
    assert diag_rep["terrain_resource_sha256"].startswith("sha256:")
    assert diag_rep["evaluation_terrain_resource_sha256"].startswith("sha256:")

    assess_rep = evaluate_assessment(
        flat_ckpt,
        tmp_path / "assess_smoke.json",
        steps=5,
        count=2,
        seed=71,
        backend="mujoco-cpu",
        device="cpu",
        terrain="flat",
        commands=[(0.0, 0.0, 0.0)],
    )
    assert assess_rep["source_scene_path"] == "res://g1_flat_scene.jscn"
    assert assess_rep["terrain_resource_path"] == "res://terrain/flat_terrain.jres"
    assert assess_rep["source_scene_sha256"].startswith("sha256:")
    assert assess_rep["terrain_resource_sha256"].startswith("sha256:")
    assert assess_rep["evaluation_terrain_resource_sha256"].startswith("sha256:")


def test_active_landing_counter_records_auxiliary_foot_clearance_and_duration():
    """Auxiliary peak sole clearance distinguishes shallow unload from true swing without altering official hard gate."""
    counter = _ActiveLandingCounter(num_envs=2, force_threshold=10.0, step_dt=0.02, min_effective_swing_s=0.06)
    active = np.array([True, True], dtype=bool)
    # 12 steps at 50 Hz:
    # Env 0: right foot (idx=1) has early shallow unload at steps 2..4 (0.06s, peak 0.0012 m);
    #        left foot (idx=0) swings cleanly at steps 6..10 (0.10s, peak 0.032 m).
    # Env 1: left foot (idx=0) swings cleanly at steps 3..7 (0.10s, peak 0.028 m), right stays planted.
    for step in range(12):
        forces = np.full((2, 2, 3), 200.0, dtype=np.float64)
        heights = np.zeros((2, 2), dtype=np.float64)
        if 2 <= step <= 4:
            forces[0, 1] = 0.0
            heights[0, 1] = [0.0005, 0.0012, 0.0008][step - 2]
        if 6 <= step <= 10:
            forces[0, 0] = 0.0
            heights[0, 0] = [0.010, 0.025, 0.032, 0.022, 0.008][step - 6]
        if 3 <= step <= 7:
            forces[1, 0] = 0.0
            heights[1, 0] = [0.008, 0.020, 0.028, 0.019, 0.005][step - 3]
        counter.update({"foot_force": forces, "foot_height": heights}, active, count_now=True)

    e0 = counter.episode_metrics(0)
    # Official hard gate still records the early right-foot sustained low-force event at t=0.04 s.
    assert e0["first_sustained_swing_foot"] == "right"
    assert e0["first_sustained_swing_time_s"] == pytest.approx(0.04)
    assert e0["first_sustained_swing_duration_s"] == pytest.approx(0.06)
    assert e0["first_sustained_swing_peak_clearance_m"] == pytest.approx(0.0012)
    # Per-foot auxiliary metrics also capture the subsequent designated left-foot true swing.
    assert e0["per_foot_first_sustained_swing_time_s"][0] == pytest.approx(0.12)
    assert e0["per_foot_first_sustained_swing_duration_s"][0] == pytest.approx(0.10)
    assert e0["per_foot_first_sustained_swing_peak_clearance_m"][0] == pytest.approx(0.032)

    e1 = counter.episode_metrics(1)
    assert e1["first_sustained_swing_foot"] == "left"
    assert e1["first_sustained_swing_time_s"] == pytest.approx(0.06)
    assert e1["first_sustained_swing_duration_s"] == pytest.approx(0.10)
    assert e1["first_sustained_swing_peak_clearance_m"] == pytest.approx(0.028)

    # Graceful behavior when synthetic physical dict omits foot_height.
    counter_no_fh = _ActiveLandingCounter(num_envs=1, force_threshold=10.0, step_dt=0.02, min_effective_swing_s=0.06)
    for step in range(5):
        f = np.full((1, 2, 3), 200.0)
        if 1 <= step <= 3:
            f[0, 0] = 0.0
        counter_no_fh.update({"foot_force": f}, np.array([True]), count_now=True)
    em = counter_no_fh.episode_metrics(0)
    assert em["first_sustained_swing_foot"] == "left"
    assert em["first_sustained_swing_duration_s"] == pytest.approx(0.06)
    assert em["first_sustained_swing_peak_clearance_m"] is None


def test_obs_expansion_end_to_end_train_verify_export_and_manifest_restoration(tmp_path):
    """End-to-end 102 -> 289 warm-start training, 50-step warmup, verify_export, and runtime restoration."""
    import onnxruntime as ort

    flat_ckpt, flat_payload = _make_tiny_flat_parent(tmp_path)
    rough_exp = Experiment(
        robot="g1",
        recipe="baseline",
        stage="rough",
        seed=43,
        num_envs=2,
        iterations=2,
        hours=0.1,
        save_interval=2,
        use_symmetry_augmentation=True,
    )
    rough_cfg = _make_rough_cfg(rough_exp, ccd_iters=50, run_launch_clock_s=0.40)
    rough_agent = agent_config(rough_exp, experiment_name=rough_cfg.name)
    rough_agent["num_steps_per_env"] = 4
    rough_agent["actor"]["hidden_dims"] = [64, 32]
    rough_agent["critic"]["hidden_dims"] = [64, 32]

    rough_dir = tmp_path / "rough_warmstart"
    run(
        rough_exp,
        rough_dir,
        task_cfg=rough_cfg,
        agent_cfg=rough_agent,
        backend="mujoco-cpu",
        device="cpu",
        initialize=flat_ckpt,
        initialize_obs_expansion=True,
        obs_expansion_warmup_steps=6,
        obs_expansion_normalizer_max_count=1_000_000,
        no_eval=True,
    )

    # 1. Verify warmup summary & step counter reset cleanly before iter 0.
    init_meta = json.loads((rough_dir / "obs_expansion_init.json").read_text(encoding="utf-8"))
    assert init_meta["source_obs_dim"] == 102
    assert init_meta["target_obs_dim"] == 289
    assert init_meta["warmup"]["warmup_steps"] == 6
    assert init_meta["warmup"]["total_samples"] == 12
    assert init_meta["warmup"]["normalizer_count"] == 1_000_000
    assert np.isfinite(init_meta["warmup"]["mean_min"])
    assert np.isfinite(init_meta["warmup"]["std_max"])

    rough_ckpt = rough_dir / "model_final.pt"
    rough_payload = torch.load(rough_ckpt, map_location="cpu", weights_only=False)
    # 2 iterations * 4 steps_per_env == 8 (warmup did NOT advance common_step_counter).
    assert rough_payload["infos"]["rank_states"][0]["env_state"]["common_step_counter"] == 8
    # Normalizer count started capped at 1_000_000, NOT 442_368_000.
    assert 1_000_000 <= int(rough_payload["actor_state_dict"]["obs_normalizer.count"].item()) < 1_001_000
    # MLP height_scan columns learned non-zero gradients during PPO updates.
    assert float(rough_payload["actor_state_dict"]["mlp.0.weight"][:, 102:].abs().max().item()) > 0.0

    # 2. Official verify_export MUST pass cleanly without manual scene/solver hacks.
    onnx_out = tmp_path / "exported" / "g1_rough_r1.onnx"
    report = verify_export(rough_ckpt, onnx_out)
    assert report["passed"] is True
    assert report["maximum_absolute_action_error"] <= 1.0e-5
    assert onnx_out.is_file()
    assert onnx_out.with_name(onnx_out.name + ".manifest.json").is_file()

    # 3. Inspect embedded ONNX manifest & test VelocityActorObservationAssembler parity.
    sess = ort.InferenceSession(str(onnx_out), providers=["CPUExecutionProvider"])
    deployed = policy_manifest_from_onnx_metadata(sess.get_modelmeta().custom_metadata_map)
    assert deployed is not None
    assert deployed.task_name == "g1_rough_velocity"
    assert deployed.scene_path == "res://g1_scene.jscn"
    assert deployed.observation_spec["dim"] == 289
    assert deployed.extras["scene_digest_kind"] == "robot_snapshot_v1"
    assert deployed.extras["include_height_scan"] is True
    assert deployed.extras["solver_settings"]["convex_collision_iterations"] == 50
    assert deployed.extras["bipedal_gait_clock"]["run_launch_clock_s"] == pytest.approx(0.40)

    # 4. Verify apply_manifest_runtime_overrides restores scene, solver, height_scan, and clock.
    restored_cfg = task_config(Experiment(robot="g1", recipe="baseline", stage="rough"), play=True)
    assert restored_cfg.scene_path == "res://g1_velocity_scene.jscn"
    assert restored_cfg.mujoco_solver_settings["convex_collision_iterations"] == 500
    apply_manifest_runtime_overrides(restored_cfg, deployed, play=True, restore_scene_path=True)
    assert restored_cfg.scene_path == "res://g1_scene.jscn"
    assert restored_cfg.mujoco_solver_settings["convex_collision_iterations"] == 50
    assert restored_cfg.observations.include_height_scan is True
    assert restored_cfg.gait_clock.enabled is True
    assert restored_cfg.gait_clock.run_launch_clock_s == pytest.approx(0.40)
    assert restored_cfg.gait_clock.randomize_start_foot is False

    # 5. Verify diagnostics config builder preserves g1_scene.jscn on rough & ccd=50 on flat/rough.
    _, diag_rough_cfg = _build_env_cfg_for_manifest(
        deployed, robot="g1", terrain="rough", experiment_info=rough_payload["infos"]["experiment"]
    )
    assert diag_rough_cfg.scene_path == "res://g1_scene.jscn"
    assert diag_rough_cfg.mujoco_solver_settings["convex_collision_iterations"] == 50
    _, diag_flat_cfg = _build_env_cfg_for_manifest(
        deployed, robot="g1", terrain="flat", experiment_info=rough_payload["infos"]["experiment"]
    )
    assert diag_flat_cfg.scene_path == "res://g1_flat_scene.jscn"
    assert diag_flat_cfg.mujoco_solver_settings["convex_collision_iterations"] == 50

    # 6. Verify deployment_manifest STILL rejects modified training_scene_digest.
    raw_manifest = policy_manifest_from_checkpoint(rough_payload)
    env_check = make_velocity_env(restored_cfg, backend="mujoco-cpu", num_envs=1, device="cpu", seed=71)
    try:
        validate_policy(deployed, env_check, restored_cfg)
        tampered = replace(raw_manifest, extras={**raw_manifest.extras, "training_scene_digest": "tampered"})
        with pytest.raises(ValueError, match="unchanged training scene"):
            deployment_manifest(tampered, env_check, restored_cfg)

        # Verify VelocityActorObservationAssembler builds valid 289-dim input for ONNX.
        assembler = VelocityActorObservationAssembler.from_manifest(deployed)
        assert assembler.expected_spec is not None and assembler.expected_spec.dim == 289
        assert assembler.include_height_scan is True
        assert assembler.height_scan_dim == 187
        assert assembler.include_gait_clock is True
        assert assembler.gait_clock_cfg is not None
        assert assembler.gait_clock_cfg.run_launch_clock_s == pytest.approx(0.40)
        env_check.reset(seed=71)
        env_check.set_command((0.8, 0.0, 0.0))
        obs_env = np.asarray(env_check.get_observations()["actor"], dtype=np.float32)
        onnx_act = sess.run(None, {sess.get_inputs()[0].name: obs_env})[0]
        assert onnx_act.shape == (1, 29) and np.isfinite(onnx_act).all()
    finally:
        env_check.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for VelocityPolicyPlayback Warp test")
def test_editor_play_velocity_policy_playback_accepts_new_and_legacy_onnx(tmp_path):
    """VelocityPolicyPlayback (Editor Play path) loads both ccd=50 v3 rough ONNX and legacy ccd=500 ONNX."""
    import gobot
    from gobot.rl.locomotion.playback import VelocityPolicyPlayback

    flat_ckpt, _ = _make_tiny_flat_parent(tmp_path)
    rough_exp = Experiment(
        robot="g1",
        recipe="baseline",
        stage="rough",
        seed=43,
        num_envs=2,
        iterations=1,
        hours=0.1,
        save_interval=1,
    )
    rough_cfg = _make_rough_cfg(rough_exp, ccd_iters=50, run_launch_clock_s=0.40)
    rough_agent = agent_config(rough_exp, experiment_name=rough_cfg.name)
    rough_agent["num_steps_per_env"] = 4
    rough_agent["actor"]["hidden_dims"] = [64, 32]
    rough_agent["critic"]["hidden_dims"] = [64, 32]

    rough_dir = tmp_path / "rough_for_playback"
    run(
        rough_exp,
        rough_dir,
        task_cfg=rough_cfg,
        agent_cfg=rough_agent,
        backend="mujoco-cpu",
        device="cpu",
        initialize=flat_ckpt,
        initialize_obs_expansion=True,
        obs_expansion_warmup_steps=4,
        no_eval=True,
    )
    onnx_out = tmp_path / "g1_rough_playback.onnx"
    verify_export(rough_dir / "model_final.pt", onnx_out)

    project = REPO_ROOT / "examples/g1_velocity"
    # Test new ccd=50 289-dim ONNX on BOTH g1_scene.jscn and g1_velocity_scene.jscn via Editor Play path.
    for scene_path in ("res://g1_scene.jscn", "res://g1_velocity_scene.jscn"):
        ctx = gobot.app.context()
        ctx.set_project_path(str(project))
        ctx.load_scene(scene_path)
        cfg = task_config(Experiment(robot="g1", recipe="baseline", stage="rough"), play=True)
        cfg.project_path = project
        playback = VelocityPolicyPlayback(ctx, ctx.root, cfg, onnx_out, device="cuda:0")
        try:
            assert cfg.mujoco_solver_settings["convex_collision_iterations"] == 50
            assert cfg.observations.include_height_scan is True
            assert cfg.gait_clock.enabled is True
            playback.command = (0.8, 0.0, 0.0)
            playback.step(nsteps=5)
            playback.command = (1.5, 0.0, 0.0)
            playback.step(nsteps=5)
        finally:
            playback.close()
            ctx.clear_world()
            ctx.clear_scene()

    # Shipped default ONNX (289-dim, ccd=50, height_scan=True, run_launch_clock_s=0.40) MUST load cleanly
    # on BOTH default Editor Play scene (g1_velocity_scene.jscn) and training scene (g1_scene.jscn).
    shipped_onnx = project / "policies/g1_velocity.onnx"
    if shipped_onnx.is_file():
        for scene_path in ("res://g1_velocity_scene.jscn", "res://g1_scene.jscn"):
            ctx = gobot.app.context()
            ctx.set_project_path(str(project))
            ctx.load_scene(scene_path)
            cfg = task_config(Experiment(robot="g1", recipe="baseline", stage="rough"), play=True)
            cfg.project_path = project
            playback = VelocityPolicyPlayback(ctx, ctx.root, cfg, shipped_onnx, device="cuda:0")
            try:
                assert cfg.mujoco_solver_settings["convex_collision_iterations"] == 50
                assert cfg.observations.include_height_scan is True
                assert cfg.gait_clock.enabled is True
                assert cfg.gait_clock.run_launch_clock_s == pytest.approx(0.40)
                playback.command = (0.8, 0.0, 0.0)
                playback.step(nsteps=5)
            finally:
                playback.close()
                ctx.clear_world()
                ctx.clear_scene()

    # Legacy 286-dim (ccd=500, gait_clock disabled) ONNX MUST continue loading cleanly in Editor Play.
    legacy_exp = Experiment(
        robot="g1",
        recipe="baseline",
        stage="rough",
        seed=44,
        num_envs=2,
        iterations=1,
        hours=0.1,
        save_interval=1,
    )
    legacy_cfg = task_config(legacy_exp)
    legacy_cfg.mujoco_solver_settings["convex_collision_iterations"] = 500
    legacy_cfg.gait_clock.enabled = False
    legacy_agent = agent_config(legacy_exp, experiment_name=legacy_cfg.name)
    legacy_agent["num_steps_per_env"] = 4
    legacy_agent["actor"]["hidden_dims"] = [64, 32]
    legacy_agent["critic"]["hidden_dims"] = [64, 32]
    legacy_dir = tmp_path / "legacy_286_for_playback"
    run(
        legacy_exp,
        legacy_dir,
        task_cfg=legacy_cfg,
        agent_cfg=legacy_agent,
        backend="mujoco-cpu",
        device="cpu",
        no_eval=True,
    )
    legacy_onnx = tmp_path / "g1_legacy_286_playback.onnx"
    verify_export(legacy_dir / "model_final.pt", legacy_onnx)
    ctx = gobot.app.context()
    ctx.set_project_path(str(project))
    ctx.load_scene("res://g1_velocity_scene.jscn")
    cfg = task_config(Experiment(robot="g1", recipe="baseline", stage="rough"), play=True)
    cfg.project_path = project
    playback = VelocityPolicyPlayback(ctx, ctx.root, cfg, legacy_onnx, device="cuda:0")
    try:
        assert cfg.mujoco_solver_settings["convex_collision_iterations"] == 500
        assert cfg.observations.include_height_scan is True
        assert cfg.gait_clock.enabled is False
        playback.command = (0.8, 0.0, 0.0)
        playback.step(nsteps=5)
    finally:
        playback.close()
        ctx.clear_world()
        ctx.clear_scene()
