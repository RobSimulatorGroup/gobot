"""Unit tests for backend-agnostic locomotion terrain grid, curriculum, and training-state helpers."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from gobot.rl.locomotion.command import UniformVelocityCommandCfg, VelocityCommandStage
from gobot.rl.locomotion.curriculum import (
    apply_command_curriculum,
    next_terrain_level_scalar,
    next_terrain_levels_batch,
    running_terrain_allowed_mask,
)
from gobot.rl.locomotion.terrain_grid import (
    TerrainGridSpec,
    assign_curriculum_terrain_types,
    infer_spawn_grid_shape,
    parse_terrain_patch_size,
    proportional_counts,
    spawn_difficulty_scores,
    terrain_bounds_limits,
    validate_terrain_assignments,
)
from gobot.rl.locomotion.training_state import (
    ENV_TRAINING_STATE_VERSION,
    build_env_training_state,
    env_training_restore_summary,
    restore_env_training_state,
)


def test_shared_modules_import_without_torch():
    code = (
        "import sys; "
        "import gobot.rl.locomotion.terrain_grid; "
        "import gobot.rl.locomotion.curriculum; "
        "import gobot.rl.locomotion.training_state; "
        "assert 'torch' not in sys.modules"
    )
    cmd = [sys.executable, *(["-S"] if sys.flags.no_site else []), "-c", code]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_infer_spawn_grid_shape_regular_and_irregular():
    regular = np.array(
        [[x, y, 0.0] for x in (0.0, 8.0, 16.0) for y in (0.0, 8.0)],
        dtype=np.float64,
    )
    assert infer_spawn_grid_shape(regular) == (3, 2)

    irregular = np.array([[0.0, 0.0, 0.0], [8.0, 0.0, 0.0], [8.0, 8.0, 0.0]], dtype=np.float64)
    assert infer_spawn_grid_shape(irregular) == (3, 1)


def test_parse_terrain_patch_size_validation():
    assert parse_terrain_patch_size({"patch_size": [6.5, 9.0]}) == (6.5, 9.0)
    assert parse_terrain_patch_size({}) == (8.0, 8.0)

    with pytest.raises(RuntimeError, match="invalid patch_size"):
        parse_terrain_patch_size({"patch_size": [8.0]})

    with pytest.raises(RuntimeError, match="invalid patch_size"):
        parse_terrain_patch_size({"patch_size": [float("nan"), 8.0]}, require_finite=True)

    assert parse_terrain_patch_size({"patch_size": [float("inf"), 8.0]}, require_finite=False)[1] == 8.0


def test_proportional_counts_and_curriculum_fallback_modes():
    assert proportional_counts(0, []).tolist() == []
    assert proportional_counts(6, [0.5, 0.5]).tolist() == [3, 3]
    assert proportional_counts(3, [0.1, 0.6, 0.3, 0.0]).tolist() == [0, 2, 1, 0]
    assert proportional_counts(4, [0.0, -1.0]).tolist() == [2, 2]

    # When sub_terrain proportions do not match cols, CPU ("proportional") and Warp ("floor")
    # preserve their exact legacy column assignments.
    cfg_missing = {"sub_terrains": []}
    cpu_types = assign_curriculum_terrain_types(6, 4, cfg_missing, fallback="proportional")
    warp_types = assign_curriculum_terrain_types(6, 4, cfg_missing, fallback="floor")
    assert cpu_types.tolist() == [0, 0, 1, 1, 2, 3]
    assert warp_types.tolist() == [0, 0, 1, 2, 2, 3]

    cfg_weighted = {"sub_terrains": [{"proportion": 0.25}, {"proportion": 0.75}]}
    # Each column receives 1 base slot, then remaining 6 slots split [1.5, 4.5] -> [2, 4] + tie to col 0 = [3, 5].
    expected_weighted = [0, 0, 0, 1, 1, 1, 1, 1]
    assert assign_curriculum_terrain_types(8, 2, cfg_weighted, fallback="proportional").tolist() == expected_weighted
    assert assign_curriculum_terrain_types(8, 2, cfg_weighted, fallback="floor").tolist() == expected_weighted


def test_terrain_grid_spec_bounds_and_validation():
    origins = np.array(
        [[x, y, 0.0] for x in (0.0, 8.0) for y in (0.0, 8.0, 16.0)],
        dtype=np.float64,
    )
    cfg = {
        "patch_size": (8.0, 10.0),
        "border_width": 2.0,
        "sub_terrains": [{"name": "flat"}, {"name": "rough"}, {"name": "stairs"}],
    }
    spec = TerrainGridSpec.from_terrain_data(cfg, origins)
    assert (spec.rows, spec.cols) == (2, 3)
    assert spec.type_names == ("flat", "rough", "stairs")
    assert spec.difficulty_scores().tolist() == [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
    assert spawn_difficulty_scores(2, 3, 5).tolist() == [0.0] * 5
    assert spec.bounds_limits(1.5) == terrain_bounds_limits(2, 3, (8.0, 10.0), 2.0, 1.5)
    assert spec.bounds_limits(1.5) == (8.5, 15.5)

    levels, types = validate_terrain_assignments([0, 1], [2, 0], num_envs=2, rows=2, cols=3)
    assert levels.tolist() == [0, 1]
    assert types.tolist() == [2, 0]

    with pytest.raises(ValueError, match="valid cell per environment"):
        validate_terrain_assignments([0, 2], [0, 0], num_envs=2, rows=2, cols=3)
    with pytest.raises(ValueError, match="valid cell per environment"):
        validate_terrain_assignments([0], [0], num_envs=2, rows=2, cols=3)


def test_apply_command_curriculum():
    cmd_cfg = UniformVelocityCommandCfg()
    stages = (
        VelocityCommandStage(step=0),
        VelocityCommandStage(step=100, lin_vel_x=(-1.5, 2.0), ang_vel_z=(-0.7, 0.7)),
        VelocityCommandStage(step=200, lin_vel_x=(-2.0, 3.0), lin_vel_y=(-0.5, 0.5)),
    )
    run_stages = (
        VelocityCommandStage(step=0, run_velocity_x=(1.5, 2.0)),
        VelocityCommandStage(step=50, run_velocity_x=(2.0, 3.0)),
    )
    stage, run_stage = apply_command_curriculum(
        cmd_cfg, stages, run_stages, common_step_counter=150, profile_step_counter=60
    )
    assert (stage, run_stage) == (1, 1)
    assert cmd_cfg.ranges.lin_vel_x == (-1.5, 2.0)
    assert cmd_cfg.ranges.ang_vel_z == (-0.7, 0.7)
    assert cmd_cfg.run_velocity_x == (2.0, 3.0)


def test_running_terrain_allowed_mask_numpy_and_torch():
    torch = pytest.importorskip("torch")
    types_np = np.array([0, 0, 1, 3, 3, 4], dtype=np.int64)
    levels_np = np.array([0, 9, 0, 2, 3, 1], dtype=np.int64)
    mask_np = running_terrain_allowed_mask(
        types_np, levels_np, allowed_types=(0, 3, 4), max_running_level=2
    )
    assert mask_np.tolist() == [True, True, False, True, False, True]

    mask_pt = running_terrain_allowed_mask(
        torch.as_tensor(types_np),
        torch.as_tensor(levels_np),
        allowed_types=(0, 3, 4),
        max_running_level=2,
    )
    assert mask_pt.tolist() == mask_np.tolist()


def test_next_terrain_levels_scalar_and_batch_semantics():
    torch = pytest.importorskip("torch")
    calls = 0

    def sample():
        nonlocal calls
        calls += 1
        return 3

    # Step 0 freezes transitions and does not consume RNG.
    assert (
        next_terrain_level_scalar(
            9, True, False, rows=10, max_terrain_level=None, common_step_counter=0, sample_random_level=sample
        )
        == 9
    )
    assert calls == 0

    # Normal promotion does not consume RNG.
    assert (
        next_terrain_level_scalar(
            4, True, False, rows=10, max_terrain_level=None, common_step_counter=10, sample_random_level=sample
        )
        == 5
    )
    assert calls == 0

    # Overflow invokes sampler once, then respects max_terrain_level.
    assert (
        next_terrain_level_scalar(
            9, True, False, rows=10, max_terrain_level=2, common_step_counter=10, sample_random_level=sample
        )
        == 2
    )
    assert calls == 1

    # Batch Torch path matches promotion, demotion clamp, overflow random reset, and max cap.
    cur = torch.tensor([0, 4, 9, 5], dtype=torch.long)
    up = torch.tensor([False, True, True, True], dtype=torch.bool)
    down = torch.tensor([True, False, False, False], dtype=torch.bool)
    rand = torch.tensor([7, 7, 3, 7], dtype=torch.long)
    out = next_terrain_levels_batch(
        cur, up, down, rand, rows=10, max_terrain_level=5, common_step_counter=10
    )
    assert out.tolist() == [0, 5, 3, 5]


def test_env_training_state_roundtrip_and_validation():
    state = build_env_training_state(
        backend="mujoco-cpu",
        num_envs=3,
        common_step_counter=120,
        training_profile="balanced",
        profile_step_counter=40,
        levels=[0, 2, 1],
        terrain_types=[0, 1, 2],
        rows=5,
        cols=3,
        extra={"rng_state": {"k": 1}},
    )
    assert state["version"] == ENV_TRAINING_STATE_VERSION
    assert state["rng_state"] == {"k": 1}

    restored = restore_env_training_state(
        state,
        backend="mujoco-cpu",
        num_envs=3,
        training_profile="balanced",
        current_levels=[0, 0, 0],
        current_types=[0, 0, 0],
        rows=5,
        cols=3,
    )
    assert restored.common_step_counter == 120
    assert restored.profile_step_counter == 40
    assert restored.levels.tolist() == [0, 2, 1]
    assert restored.terrain_types.tolist() == [0, 1, 2]
    assert env_training_restore_summary(restored) == {
        "common_step_counter": 120,
        "profile_curriculum": "exact",
        "terrain_curriculum": "exact",
        "mean_terrain_level": pytest.approx(1.0),
    }

    with pytest.raises(RuntimeError, match="checkpoint backend does not match"):
        restore_env_training_state(
            state,
            backend="mujoco-warp",
            num_envs=3,
            training_profile="balanced",
            current_levels=[0, 0, 0],
            current_types=[0, 0, 0],
            rows=5,
            cols=3,
        )

    bad = dict(state, terrain_curriculum="invalid")
    with pytest.raises(ValueError, match="checkpoint requires terrain curriculum state"):
        restore_env_training_state(
            bad,
            backend="mujoco-cpu",
            num_envs=3,
            training_profile="balanced",
            current_levels=[0, 0, 0],
            current_types=[0, 0, 0],
            rows=5,
            cols=3,
        )


def test_terrain_type_proportions_override_and_signature_compatibility():
    from gobot.rl.locomotion.config import VelocityTaskCfg
    from gobot.rl.locomotion.presets import Experiment, task_config
    from gobot.rl.locomotion.training import (
        _build_training_signature_data,
        _canonical_task_identity,
        _training_signature_hash,
    )

    step4c2_props = (0.30, 0.175, 0.175, 0.0875, 0.0875, 0.0875, 0.0875)
    cfg_dummy = {"sub_terrains": [{"proportion": 0.2}] * 3 + [{"proportion": 0.1}] * 4}
    default_types = assign_curriculum_terrain_types(1024, 7, cfg_dummy, fallback="floor")
    assert np.bincount(default_types, minlength=7).tolist() == [204, 204, 204, 103, 103, 103, 103]

    override_types = assign_curriculum_terrain_types(
        1024, 7, cfg_dummy, fallback="floor", proportions=step4c2_props
    )
    assert np.bincount(override_types, minlength=7).tolist() == [306, 179, 179, 90, 90, 90, 90]
    override_cpu = assign_curriculum_terrain_types(
        1024, 7, cfg_dummy, fallback="proportional", proportions=step4c2_props
    )
    assert np.array_equal(override_types, override_cpu)

    with pytest.raises(ValueError, match="length"):
        assign_curriculum_terrain_types(16, 7, cfg_dummy, proportions=(0.5, 0.5))
    with pytest.raises(ValueError, match="finite, non-negative"):
        assign_curriculum_terrain_types(16, 2, cfg_dummy, proportions=(-0.1, 1.1))
    with pytest.raises(ValueError, match="non-empty"):
        VelocityTaskCfg(terrain_type_proportions=())
    with pytest.raises(ValueError, match="positive"):
        VelocityTaskCfg(terrain_type_proportions=(0.0, 0.0))
    with pytest.raises(ValueError, match="finite non-negative"):
        VelocityTaskCfg(terrain_type_proportions=(True, 0.5))

    exp = Experiment(robot="g1", recipe="baseline", stage="rough", seed=42, num_envs=16, iterations=10)
    cfg_default = task_config(exp)
    assert "terrain_type_proportions" not in _canonical_task_identity(cfg_default)
    cfg_override = task_config(exp)
    cfg_override.terrain_type_proportions = step4c2_props
    assert _canonical_task_identity(cfg_override)["terrain_type_proportions"] == step4c2_props
    sig_default = _training_signature_hash(
        _build_training_signature_data(exp, cfg_default, {"algorithm": {}}, backend="warp", use_amp=False)
    )
    sig_override = _training_signature_hash(
        _build_training_signature_data(exp, cfg_override, {"algorithm": {}}, backend="warp", use_amp=False)
    )
    assert sig_default != sig_override


def test_terrain_type_proportions_runtime_cpu_and_warp():
    import torch
    from gobot.rl.locomotion import make_velocity_env
    from gobot.rl.locomotion.presets import Experiment, task_config

    step4c2_props = (0.30, 0.175, 0.175, 0.0875, 0.0875, 0.0875, 0.0875)
    expected_64 = proportional_counts(64, step4c2_props).tolist()

    for backend in ("mujoco-cpu", "mujoco-warp"):
        if backend == "mujoco-warp" and not torch.cuda.is_available():
            continue
        cfg = task_config(Experiment(robot="g1", recipe="baseline", stage="rough"), play=False)
        cfg.scene_path = "res://g1_scene.jscn"
        cfg.terrain_curriculum = True
        cfg.terrain_type_proportions = step4c2_props
        cfg.mujoco_solver_settings = {**cfg.mujoco_solver_settings, "convex_collision_iterations": 50}
        device = "cuda:0" if backend == "mujoco-warp" else "cpu"
        env = make_velocity_env(
            cfg,
            backend=backend,
            num_envs=64,
            device=device,
            seed=42,
            collect_step_extras=False,
        )
        try:
            _, types = env.terrain_assignments
            types_np = types.detach().cpu().numpy() if isinstance(types, torch.Tensor) else np.asarray(types)
            assert np.bincount(types_np, minlength=7).tolist() == expected_64
        finally:
            env.close()
