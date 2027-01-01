"""Model information and parameter checks for velocity policies."""
from __future__ import annotations
from pathlib import Path
from dataclasses import asdict, replace
import math
import numpy as np
import json
from gobot.rl.policy import (
    PolicyManifest,
    current_build_snapshot_precision,
    resolve_snapshot_legacy_f32_quantization,
    scene_bundle_digest,
    validate_physics_snapshot,
)
from gobot.rl.rsl_rl import RslRlVecEnvWrapper
from gobot.rl.spec import validate_spec_metadata
from .gait_clock import BipedalGaitClockCfg, MANIFEST_IGNORED_CLOCK_KEYS
from .observation import observation_spec_from_metadata
from .robot_model import relative_robot_snapshot

def build_policy_manifest(
    env: RslRlVecEnvWrapper,
    cfg,
    train_cfg: dict,
    project_path: Path,
) -> PolicyManifest:
    scene_path = str(getattr(cfg, "scene_path", "") or "").strip()
    if not scene_path:
        raise ValueError("velocity policy manifest requires a non-empty cfg.scene_path")
    task_metadata = env.task_runtime_metadata
    scene_digest = scene_bundle_digest(project_path, scene_path)
    robot_digest = scene_digest
    if cfg.robot_resource_path:
        from .robot_model import robot_physics_digest
        robot_digest = robot_physics_digest(env.compiled_artifact, cfg.robot_name)
    return PolicyManifest(
        task_name=str(cfg.name),
        observation_spec=env.observation_spec.metadata(),
        action_spec=env.action_spec.metadata(),
        joint_names=tuple(env.joint_names),
        physics_dt=float(env.physics_dt),
        decimation=int(env.decimation),
        control={
            "mode": "position_offset",
            "default_joint_position": np.asarray(env.default_joint_pos, dtype=np.float32),
            "action_scale": np.asarray(env.action_scale, dtype=np.float32),
            "action_clip": cfg.action_clip,
            "kp": cfg.kp,
            "kd": cfg.kd,
            "reset_base_height": float(cfg.base_clearance),
        },
        model={
            "type": "mlp",
            "obs_normalizer_eps": 1.e-2,
            "activation": str(train_cfg.get("actor", {}).get("activation", "elu")),
            "hidden_dims": tuple(train_cfg.get("actor", {}).get("hidden_dims", ())),
        },
        scene_path=scene_path,
        scene_digest=robot_digest,
        extras={
            "robot_name": str(cfg.robot_name),
            "scene_digest_kind": "robot_physics_v1" if cfg.robot_resource_path else "scene_bundle",
            "training_scene_digest": scene_digest,
            "history_length": cfg.observations.history_length,
            "include_base_lin_vel": bool(cfg.observations.include_base_lin_vel),
            "include_height_scan": bool(cfg.observations.include_height_scan),
            "actor_frame_observation_spec": getattr(
                env, "frame_observation_spec", env.observation_spec
            ).metadata(),
            "natural_gait": asdict(cfg.gait) if cfg.gait.enabled else None,
            "bipedal_gait_clock": (
                cfg.gait_clock.to_manifest_dict() if cfg.gait_clock.enabled else None
            ),

            "state_timing": "post_step",
            "base_link": str(cfg.base_link),
            "training_backend": str(task_metadata.backend),
            "critic_observation_spec": env.critic_observation_spec.metadata(),
            "solver_settings": dict(cfg.mujoco_solver_settings),
            "height_scan_max_distance": float(cfg.observations.terrain_scan_max_distance),
            "training_profile": str(cfg.training_profile),
            "run_environment_ratio": float(cfg.command.rel_run_envs),
            "run_velocity_x": tuple(float(value) for value in cfg.command.run_velocity_x),
            "run_velocity_curriculum": tuple(
                {
                    "step": int(stage.step),
                    "run_velocity_x": tuple(float(value) for value in stage.run_velocity_x),
                }
                for stage in cfg.run_command_curriculum
                if stage.run_velocity_x is not None
            ),
            "bound_gait_reward": float(cfg.rewards.bound_gait),
            "run_progress_reward": float(cfg.rewards.run_progress),
        },
    )


def apply_manifest_runtime_overrides(
    cfg,
    manifest,
    *,
    play: bool = True,
    restore_scene_path: bool = False,
) -> None:
    """Restore manifest-bound scene, solver, observation, and gait-clock settings before env construction."""
    extras = manifest.extras or {}
    if restore_scene_path and getattr(manifest, "scene_path", None):
        cfg.scene_path = str(manifest.scene_path)
    if "include_height_scan" in extras:
        cfg.observations.include_height_scan = bool(extras["include_height_scan"])
    if "include_base_lin_vel" in extras:
        cfg.observations.include_base_lin_vel = bool(extras["include_base_lin_vel"])
    if "history_length" in extras:
        cfg.observations.history_length = int(extras["history_length"])
    if "height_scan_max_distance" in extras:
        cfg.observations.terrain_scan_max_distance = float(extras["height_scan_max_distance"])
    saved_solver = extras.get("solver_settings")
    if isinstance(saved_solver, dict) and saved_solver:
        cfg.mujoco_solver_settings = dict(saved_solver)
    if isinstance(manifest.control, dict) and "action_clip" in manifest.control:
        cfg.action_clip = manifest.control["action_clip"]
    saved_clock = extras.get("bipedal_gait_clock")
    if saved_clock is not None:
        clock_cfg = BipedalGaitClockCfg.from_mapping(saved_clock)
        if play:
            clock_cfg.randomize_start_foot = False
        cfg.gait_clock = clock_cfg
    else:
        cfg.gait_clock = BipedalGaitClockCfg(enabled=False)


def validate_policy(
    manifest,
    env,
    cfg,
    *,
    allow_model_change=False,
    allow_fork_run_launch_clock_change=False,
):
    kind = manifest.extras.get("scene_digest_kind")
    if kind == "robot_snapshot_v1":
        resource = manifest.extras["robot_resource_path"]
        if resource != cfg.robot_resource_path:
            raise ValueError("policy robot resource differs from the runtime")
        if not allow_model_change and not str(manifest.scene_digest or "").strip():
            raise ValueError("robot_snapshot_v1 policy manifest requires a non-empty scene_digest")
        digest = scene_bundle_digest(Path(cfg.project_path), resource)
    elif kind == "robot_physics_v1":
        from .robot_model import robot_physics_digest
        digest = robot_physics_digest(env.compiled_artifact, cfg.robot_name)
    else:
        digest = scene_bundle_digest(Path(cfg.project_path), cfg.scene_path)
    manifest.validate_runtime(
        observation_spec=env.observation_spec,
        action_spec=env.action_spec,
        joint_names=env.joint_names,
        physics_dt=env.physics_dt,
        decimation=env.decimation,
        task_name=cfg.name,
        scene_digest=None if allow_model_change else digest,
    )
    if kind == "robot_snapshot_v1":
        manifest_digest = str(manifest.scene_digest or "").strip()
        scene_digest_verified = bool(manifest_digest) and manifest_digest == str(digest)
        legacy_f32_quantization = resolve_snapshot_legacy_f32_quantization(
            manifest.extras,
            scene_digest_verified=scene_digest_verified,
            legacy_format_supported=True,
        )
        snapshot = env.context.compile_physics_scene_snapshot()
        robot = next(item for item in snapshot["robots"] if item["name"] == cfg.robot_name)
        validate_physics_snapshot(
            manifest.extras["robot_snapshot"],
            relative_robot_snapshot(robot),
            legacy_f32_quantization=legacy_f32_quantization,
        )
    saved_gait = manifest.extras.get("natural_gait")
    if saved_gait is not None:
        # Reward weight does not affect inference; phase scheduling does.
        expected = json.loads(json.dumps(asdict(cfg.gait)))
        saved_gait = json.loads(json.dumps(saved_gait))
        if any(saved_gait.get(k) != v for k, v in expected.items() if k != "weight"):
            raise ValueError("policy natural gait clock does not match the runtime")
    elif cfg.gait.enabled:
        raise ValueError("policy has no gait clock information")
    saved_clock = manifest.extras.get("bipedal_gait_clock")
    if saved_clock is not None:
        expected_clock = json.loads(json.dumps(cfg.gait_clock.to_manifest_dict()))
        saved_clock_norm = json.loads(json.dumps(saved_clock))
        if not cfg.gait_clock.enabled:
            raise ValueError("policy bipedal gait clock does not match the runtime")
        clock_keys = (set(expected_clock.keys()) | set(saved_clock_norm.keys())) - MANIFEST_IGNORED_CLOCK_KEYS
        for k in clock_keys:
            saved_val = saved_clock_norm.get(k)
            expected_val = expected_clock.get(k)
            if saved_val == expected_val:
                continue
            if (
                allow_fork_run_launch_clock_change
                and k == "run_launch_clock_s"
                and float(saved_val or 0.0) == 0.0
                and float(expected_val or 0.0) > 0.0
            ):
                continue
            raise ValueError("policy bipedal gait clock does not match the runtime")
    elif cfg.gait_clock.enabled:
        raise ValueError("policy has no bipedal gait clock information")
    if manifest.control.get("action_clip") != cfg.action_clip:
        raise ValueError("policy action clipping does not match the runtime")
    if int(manifest.extras.get("history_length", 1)) != cfg.observations.history_length:
        raise ValueError("policy observation history does not match the runtime")
    if "include_base_lin_vel" in manifest.extras and bool(manifest.extras["include_base_lin_vel"]) != bool(cfg.observations.include_base_lin_vel):
        raise ValueError("policy base linear velocity setting does not match the runtime")
    if "include_height_scan" in manifest.extras and bool(manifest.extras["include_height_scan"]) != bool(cfg.observations.include_height_scan):
        raise ValueError("policy height scan setting does not match the runtime")
    frame_meta = manifest.extras.get("actor_frame_observation_spec")
    if frame_meta is not None:
        validate_spec_metadata(
            frame_meta,
            getattr(env, "frame_observation_spec", env.observation_spec),
            kind="actor_frame_observation",
        )
    if manifest.extras.get("state_timing") != "post_step":
        raise ValueError("policy sensor timing does not match the task")
    if dict(manifest.extras.get("solver_settings", {})) != dict(cfg.mujoco_solver_settings):
        raise ValueError("policy solver settings do not match the task")
    for key, values in (("kp", cfg.kp), ("kd", cfg.kd), ("default_joint_position", cfg.default_joint_pos), ("action_scale", env.action_scale)):
        actual = np.asarray(manifest.control.get(key, ()), dtype=np.float32)
        expected = np.asarray(values, dtype=np.float32)
        if actual.shape != expected.shape or not np.allclose(actual, expected, rtol=1e-6, atol=1e-7):
            raise ValueError(f"policy control {key!r} does not match the robot profile")


def validate_obs_expansion_source(
    source_manifest,
    env,
    cfg,
    *,
    target_model_cfg: dict | None = None,
) -> dict:
    """Strictly validate a flat-to-rough prefix observation expansion warm-start source.

    Every robot physics, solver, control, history, and gait-clock contract must match
    strictly; the ONLY permitted delta is appending ``height_scan`` to the tail of the
    actor observation specification for the same robot across terrain stages.
    """
    if source_manifest is None:
        raise ValueError("warm-start source checkpoint has no Gobot policy manifest")
    extras = source_manifest.extras or {}
    source_robot = extras.get("robot_name")
    if source_robot is not None and str(source_robot) != str(cfg.robot_name):
        raise ValueError(
            f"obs-expansion robot mismatch: source={source_robot!r}, target={cfg.robot_name!r}"
        )

    kind = extras.get("scene_digest_kind")
    if kind == "robot_snapshot_v1":
        resource = extras["robot_resource_path"]
        if resource != cfg.robot_resource_path:
            raise ValueError("policy robot resource differs from the runtime")
        digest = scene_bundle_digest(Path(cfg.project_path), resource)
    elif kind == "robot_physics_v1":
        from .robot_model import robot_physics_digest
        digest = robot_physics_digest(env.compiled_artifact, cfg.robot_name)
    else:
        raise ValueError(
            "obs-expansion warm-start requires a robot-bound scene digest "
            f"(robot_physics_v1 or robot_snapshot_v1), got {kind!r}"
        )
    if not str(source_manifest.scene_digest or "").strip():
        raise ValueError(
            "obs-expansion source manifest requires a non-empty robot physics scene_digest"
        )
    if str(digest) != str(source_manifest.scene_digest):
        raise ValueError(
            f"obs-expansion robot physics digest mismatch: source={source_manifest.scene_digest}, "
            f"target={digest}"
        )
    if kind == "robot_snapshot_v1":
        legacy_f32_quantization = resolve_snapshot_legacy_f32_quantization(
            extras,
            scene_digest_verified=True,
            legacy_format_supported=True,
        )
        snapshot = env.context.compile_physics_scene_snapshot()
        robot = next(item for item in snapshot["robots"] if item["name"] == cfg.robot_name)
        validate_physics_snapshot(
            extras["robot_snapshot"],
            relative_robot_snapshot(robot),
            legacy_f32_quantization=legacy_f32_quantization,
        )

    validate_spec_metadata(source_manifest.action_spec, env.action_spec, kind="action")
    runtime_joint_names = tuple(str(name) for name in env.joint_names)
    if runtime_joint_names != tuple(source_manifest.joint_names):
        raise ValueError("obs-expansion joint order does not match the runtime")
    if not math.isclose(float(env.physics_dt), float(source_manifest.physics_dt), rel_tol=0.0, abs_tol=1.0e-12):
        raise ValueError("obs-expansion physics_dt does not match the runtime")
    if int(env.decimation) != int(source_manifest.decimation):
        raise ValueError("obs-expansion decimation does not match the runtime")

    if bool(extras.get("include_height_scan", False)):
        raise ValueError("obs-expansion source must have include_height_scan=False")
    if not bool(cfg.observations.include_height_scan):
        raise ValueError("obs-expansion target must have include_height_scan=True")

    source_obs_spec = observation_spec_from_metadata(source_manifest.observation_spec)
    target_obs_spec = env.observation_spec
    if source_obs_spec.version != target_obs_spec.version:
        raise ValueError(
            f"obs-expansion schema version mismatch: source={source_obs_spec.version!r}, "
            f"target={target_obs_spec.version!r}"
        )
    prefix_len = len(source_obs_spec.fields)
    if (
        prefix_len >= len(target_obs_spec.fields)
        or source_obs_spec.fields != target_obs_spec.fields[:prefix_len]
    ):
        raise ValueError("obs-expansion requires source observation fields to be an exact prefix of target")
    appended_fields = tuple(field.name for field in target_obs_spec.fields[prefix_len:])
    if appended_fields != ("height_scan",):
        raise ValueError(
            f"obs-expansion only supports appending ('height_scan',), got {appended_fields!r}"
        )

    frame_meta = extras.get("actor_frame_observation_spec")
    if frame_meta is not None:
        source_frame_spec = observation_spec_from_metadata(frame_meta)
        target_frame_spec = getattr(env, "frame_observation_spec", env.observation_spec)
        frame_prefix = len(source_frame_spec.fields)
        if (
            source_frame_spec.version != target_frame_spec.version
            or frame_prefix >= len(target_frame_spec.fields)
            or source_frame_spec.fields != target_frame_spec.fields[:frame_prefix]
            or tuple(f.name for f in target_frame_spec.fields[frame_prefix:]) != ("height_scan",)
        ):
            raise ValueError("obs-expansion actor_frame_observation_spec does not match prefix + height_scan")

    saved_gait = extras.get("natural_gait")
    if saved_gait is not None:
        expected = json.loads(json.dumps(asdict(cfg.gait)))
        saved_gait_norm = json.loads(json.dumps(saved_gait))
        if any(saved_gait_norm.get(k) != v for k, v in expected.items() if k != "weight"):
            raise ValueError("obs-expansion natural gait clock does not match the runtime")
    elif cfg.gait.enabled:
        raise ValueError("obs-expansion source has no natural gait clock information")

    saved_clock = extras.get("bipedal_gait_clock")
    if saved_clock is not None:
        if not cfg.gait_clock.enabled:
            raise ValueError("obs-expansion bipedal gait clock does not match the runtime")
        expected_clock = json.loads(json.dumps(cfg.gait_clock.to_manifest_dict()))
        saved_clock_norm = json.loads(json.dumps(saved_clock))
        clock_keys = (set(expected_clock.keys()) | set(saved_clock_norm.keys())) - MANIFEST_IGNORED_CLOCK_KEYS
        if any(saved_clock_norm.get(k) != expected_clock.get(k) for k in clock_keys):
            raise ValueError("obs-expansion bipedal gait clock does not match the runtime")
    elif cfg.gait_clock.enabled:
        raise ValueError("obs-expansion source has no bipedal gait clock information")

    if source_manifest.control.get("action_clip") != cfg.action_clip:
        raise ValueError("obs-expansion action clipping does not match the runtime")
    if int(extras.get("history_length", 1)) != int(cfg.observations.history_length):
        raise ValueError("obs-expansion observation history does not match the runtime")
    if "include_base_lin_vel" in extras and bool(extras["include_base_lin_vel"]) != bool(cfg.observations.include_base_lin_vel):
        raise ValueError("obs-expansion base linear velocity setting does not match the runtime")
    if extras.get("state_timing") != "post_step":
        raise ValueError("obs-expansion sensor timing does not match the task")
    if dict(extras.get("solver_settings", {})) != dict(cfg.mujoco_solver_settings):
        raise ValueError("obs-expansion solver settings do not match the task")
    for key, values in (
        ("kp", cfg.kp),
        ("kd", cfg.kd),
        ("default_joint_position", cfg.default_joint_pos),
        ("action_scale", env.action_scale),
    ):
        actual = np.asarray(source_manifest.control.get(key, ()), dtype=np.float32)
        expected = np.asarray(values, dtype=np.float32)
        if actual.shape != expected.shape or not np.allclose(actual, expected, rtol=1e-6, atol=1e-7):
            raise ValueError(f"obs-expansion control {key!r} does not match the robot profile")

    if target_model_cfg is not None:
        src_model = source_manifest.model or {}
        if str(src_model.get("type", "mlp")) != str(target_model_cfg.get("type", "mlp")):
            raise ValueError("obs-expansion model type does not match target")
        if str(src_model.get("activation", "")) != str(target_model_cfg.get("activation", "")):
            raise ValueError("obs-expansion actor activation does not match target")
        if tuple(src_model.get("hidden_dims", ())) != tuple(target_model_cfg.get("hidden_dims", ())):
            raise ValueError("obs-expansion actor hidden_dims do not match target")
        if not math.isclose(
            float(src_model.get("obs_normalizer_eps", 1.0e-2)),
            float(target_model_cfg.get("obs_normalizer_eps", 1.0e-2)),
            rel_tol=0.0,
            abs_tol=1.0e-12,
        ):
            raise ValueError("obs-expansion obs_normalizer_eps does not match target")

    return {
        "source_obs_dim": int(source_obs_spec.dim),
        "target_obs_dim": int(target_obs_spec.dim),
        "appended_slice": (int(source_obs_spec.dim), int(target_obs_spec.dim)),
        "appended_fields": appended_fields,
    }


def deployment_manifest(manifest, env, cfg):
    """Bind a verified trained actor to authored assets and physical parameters."""
    if not cfg.robot_resource_path:
        raise ValueError("velocity deployment requires an authored robot resource")
    training_scene = manifest.extras.get("training_scene_digest")
    if cfg.scene_path != manifest.scene_path or not training_scene or training_scene != scene_bundle_digest(
            Path(cfg.project_path), cfg.scene_path):
        raise ValueError("export requires the unchanged training scene and assets")
    # The checkpoint's authoring hash is exact; compiled XML string hashes can
    # vary with compiler floating-point rounding. Every other contract stays strict.
    validate_policy(manifest, env, cfg, allow_model_change=True)
    snapshot = env.context.compile_physics_scene_snapshot()
    robot = next(item for item in snapshot["robots"] if item["name"] == cfg.robot_name)
    extras = dict(manifest.extras)
    extras.update(
        scene_digest_kind="robot_snapshot_v1",
        robot_snapshot=relative_robot_snapshot(robot),
        snapshot_precision=current_build_snapshot_precision(),
        robot_resource_path=cfg.robot_resource_path,
        training_robot_digest=manifest.scene_digest,
    )
    return replace(manifest,
                   scene_digest=scene_bundle_digest(Path(cfg.project_path), cfg.robot_resource_path),
                   extras=extras)
