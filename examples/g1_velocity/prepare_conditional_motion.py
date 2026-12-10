"""Compile a 5-class conditional AMP dataset (gobot_motion_v3) for Unitree G1.

Builds directly from locally retargeted 50 Hz G1 motion archives
(``lafan1_gobot_50hz`` and ``bones_gobot_e8_50hz``), deduplicating pre-mirrored
``*_M.npz`` variants, grouping BONES takes by canonical base action stem before
train/validation/holdout splitting, filtering transition pairs by both clip
``allowed_modes`` and endpoint kinematic mode agreement, and generating exact
sagittal-plane mirrors inside each split using compiled Gobot MuJoCo joint axes.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from gobot.rl.locomotion.presets import Experiment, task_config
from gobot.rl.locomotion.motion import (
    CONDITIONAL_AMP_LABEL_NAMES,
    CONDITIONAL_AMP_MODE_TO_ID,
    CONDITIONAL_AMP_NUM_CLASSES,
    MotionDataset,
    MotionFeatureSpec,
    classify_conditional_amp_mode,
    motion_features,
)
from gobot.rl.locomotion.robot_model import robot_physics_digest
from gobot.rl.locomotion.scene import prepare_velocity_scene
from gobot.rl.locomotion.symmetry import MotionFeatureMirrorSpec
from gobot.sim.providers import CompiledSceneArtifact
import gobot


DEFAULT_STATE_LINK_NAMES: tuple[str, ...] = (
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "left_wrist_yaw_link",
    "right_wrist_yaw_link",
)


@dataclass(frozen=True)
class BonesStemRule:
    base_stem: str
    split: str
    allowed_modes: tuple[str, ...]
    max_variants: int | None = None


DEFAULT_BONES_RULES: tuple[BonesStemRule, ...] = (
    # Pure in-place turning (Step_Rotate_Reaction_Idle: 5 independent stems)
    BonesStemRule("Step_Rotate_Reaction_Idle_0135_001", "train", ("turn",)),
    BonesStemRule("Step_Rotate_Reaction_Idle_0225_001", "train", ("turn",)),
    BonesStemRule("Step_Rotate_Reaction_Idle_0270_001", "train", ("turn",)),
    BonesStemRule("Step_Rotate_Reaction_Idle_0315_001", "train", ("turn",)),
    BonesStemRule("Step_Rotate_Reaction_Idle_0360_002", "holdout", ("turn",)),
    # Forward & backward loop walking (neutral arms)
    BonesStemRule("Loop_Forward_Walk_001", "train", ("walk",)),
    BonesStemRule("Loop_Backward_Walk_001", "train", ("walk",)),
    BonesStemRule("walk_backward_loop_001", "train", ("walk",), max_variants=6),
    BonesStemRule("walk_backward_loop_002", "train", ("walk",), max_variants=6),
    BonesStemRule("walk_backward_loop_003", "train", ("walk",), max_variants=6),
    BonesStemRule("walk_backward_loop_004", "train", ("walk",)),
    BonesStemRule("walk_backward_loop_005", "train", ("walk",)),
    BonesStemRule("walk_backward_loop_006", "holdout", ("walk",)),
    BonesStemRule("walk_backward_loop_007", "holdout", ("walk",)),
    # Pure sidestepping (neutral arms, excluding sweep_floor)
    BonesStemRule("Sideway_Walk_Left_001", "train", ("side",)),
    BonesStemRule("Sideway_Walk_Right_001", "train", ("side",)),
    BonesStemRule("Sideway_Walk_Right_002", "holdout", ("side",)),
    # Neutral quiet standing (capped per stem to avoid dominating file size)
    BonesStemRule("Idle_Left_001", "train", ("stand",), max_variants=4),
    BonesStemRule("Idle_Right_001", "train", ("stand",), max_variants=4),
    BonesStemRule("idle_loop_001", "train", ("stand",), max_variants=4),
    BonesStemRule("idle_loop_002", "train", ("stand",), max_variants=4),
    BonesStemRule("idle_loop_004", "train", ("stand",), max_variants=4),
    BonesStemRule("idle_loop_003", "holdout", ("stand",), max_variants=4),
    BonesStemRule("idle_loop_005", "holdout", ("stand",), max_variants=4),
)


def canonical_bones_base_stem(file_stem: str) -> str:
    """Strip pre-mirror suffix ``_M`` and take suffix ``__Axxx`` to recover base action stem."""
    stem = file_stem[:-2] if file_stem.endswith("_M") else file_stem
    return stem.split("__A", 1)[0]


def _lafan_split(stem: str) -> str:
    if "subject5" in stem:
        return "holdout"
    if "subject4" in stem:
        return "validation"
    return "train"


def _lafan_allowed_modes(stem: str) -> tuple[str, ...]:
    if stem.startswith(("run", "sprint")):
        return ("run", "walk")
    return ("walk", "turn", "side", "stand")


def _extract_features_and_valid(
    npz_path: Path,
    *,
    feature_spec: MotionFeatureSpec,
    joint_limits: tuple[np.ndarray, np.ndarray],
    velocity_limits: np.ndarray,
    expected_dt: float = 0.02,
    mj_check_model=None,
    mj_check_data=None,
    mj_qpos_ids=None,
    mj_link_ids=None,
    mj_root_id=None,
    fk_check_frames: int = 0,
) -> tuple[np.ndarray, np.ndarray, float]:
    with np.load(npz_path, allow_pickle=False) as raw:
        fps = float(np.asarray(raw["fps"]).reshape(-1)[0])
        if not np.isclose(1.0 / fps, expected_dt, atol=1e-5):
            raise ValueError(f"{npz_path.name}: expected dt={expected_dt}, got fps={fps}")
        src_joints = [str(x) for x in raw["joint_names"]]
        src_bodies = [str(x) for x in raw["body_names"]]
        j_map = [src_joints.index(name) for name in feature_spec.joint_names]
        b_map = [src_bodies.index(name) for name in feature_spec.link_names]
        pelvis_idx = src_bodies.index("pelvis")

        joints = np.asarray(raw["joint_pos"][:, j_map], dtype=np.float32)
        qd = np.asarray(raw["joint_vel"][:, j_map], dtype=np.float32)
        body_pos_w = np.asarray(raw["body_pos_w"], dtype=np.float32)
        body_quat_w = np.asarray(raw["body_quat_w"], dtype=np.float32)
        body_lin_w = np.asarray(raw["body_lin_vel_w"], dtype=np.float32)
        body_ang_w = np.asarray(raw["body_ang_vel_w"], dtype=np.float32)

    base_pos = body_pos_w[:, pelvis_idx]
    base_quat_wxyz = body_quat_w[:, pelvis_idx]
    link_pos = body_pos_w[:, b_map]
    base_lin_w = body_lin_w[:, pelvis_idx]
    base_ang_w = body_ang_w[:, pelvis_idx]

    # Convert wxyz -> xyzw for scipy Rotation
    rot = Rotation.from_quat(base_quat_wxyz[:, [1, 2, 3, 0]])
    inv_rot = rot.inv()
    lin_b = inv_rot.apply(base_lin_w).astype(np.float32)
    ang_b = inv_rot.apply(base_ang_w).astype(np.float32)

    fk_err = 0.0
    if fk_check_frames > 0 and mj_check_model is not None:
        import mujoco

        sample_idx = np.linspace(0, len(base_pos) - 1, min(fk_check_frames, len(base_pos)), dtype=int)
        for fi in sample_idx:
            mj_check_data.qpos[:] = mj_check_model.qpos0
            mj_check_data.qpos[:3] = base_pos[fi]
            mj_check_data.qpos[3:7] = base_quat_wxyz[fi]
            mj_check_data.qpos[mj_qpos_ids] = joints[fi]
            mujoco.mj_kinematics(mj_check_model, mj_check_data)
            rel_mj = inv_rot[fi].apply(mj_check_data.xpos[mj_link_ids] - mj_check_data.xpos[mj_root_id])
            rel_npz = inv_rot[fi].apply(link_pos[fi] - base_pos[fi])
            fk_err = max(fk_err, float(np.max(np.abs(rel_mj - rel_npz))))

    state = {
        "base_position": base_pos,
        "base_quaternion": base_quat_wxyz,
        "joint_position": joints,
        "joint_velocity": qd,
        "base_linear_velocity_body": lin_b,
        "base_angular_velocity_body": ang_b,
        "link_position": link_pos,
    }
    features = motion_features(state, spec=feature_spec).numpy().astype(np.float32)
    lo, hi = joint_limits
    valid = np.isfinite(features).all(axis=1)
    valid &= ((joints >= lo - 0.15) & (joints <= hi + 0.15)).all(axis=1)
    valid &= (np.abs(qd) <= 2.5 * velocity_limits).all(axis=1)
    valid &= rot.as_matrix()[:, 2, 2] > 0.7
    ankle_z = link_pos[:, :2, 2].min(axis=1)
    valid &= (ankle_z > -0.15) & (ankle_z < 0.55)
    return features, valid, fk_err


def _compute_pair_modes(
    features: np.ndarray,
    valid: np.ndarray,
    *,
    feature_spec: MotionFeatureSpec,
    allowed_modes: Sequence[str],
    stand_threshold: float = 0.05,
    run_speed: float = 1.2,
) -> np.ndarray:
    """Label each adjacent transition pair ``(t, t+1)`` with 0..4 or -1 if filtered out."""
    if len(features) < 2:
        return np.zeros(0, dtype=np.int8)
    vel_idx = np.asarray(feature_spec.velocity_indices, dtype=np.int64)
    v0 = features[:-1, vel_idx]
    v1 = features[1:, vel_idx]
    vm = 0.5 * (v0 + v1)
    m0 = classify_conditional_amp_mode(v0, stand_threshold=stand_threshold, run_speed=run_speed)
    m1 = classify_conditional_amp_mode(v1, stand_threshold=stand_threshold, run_speed=run_speed)
    mm = classify_conditional_amp_mode(vm, stand_threshold=stand_threshold, run_speed=run_speed)
    allowed_ids = np.array([CONDITIONAL_AMP_MODE_TO_ID[name] for name in allowed_modes], dtype=np.int64)
    keep = valid[:-1] & valid[1:] & (m0 == mm) & (m1 == mm) & np.isin(mm, allowed_ids)
    # Extra kinematic guard against near-zero velocity jitter entering turn/side
    if 2 in allowed_ids:
        is_turn = mm == 2
        keep &= (~is_turn) | ((np.abs(v0[:, 2]) > stand_threshold) & (np.abs(v1[:, 2]) > stand_threshold) & (v0[:, 2] * v1[:, 2] > 0.0))
    if 3 in allowed_ids:
        is_side = mm == 3
        keep &= (~is_side) | ((np.abs(v0[:, 1]) >= 0.15) & (np.abs(v1[:, 1]) >= 0.15) & (v0[:, 1] * v1[:, 1] > 0.0))
    return np.where(keep, mm, -1).astype(np.int8)


def _select_source_clips(
    lafan_dir: Path | None,
    bones_dir: Path | None,
    bones_rules: Sequence[BonesStemRule] = DEFAULT_BONES_RULES,
) -> list[dict]:
    selected: list[dict] = []
    if lafan_dir is not None and lafan_dir.is_dir():
        for path in sorted(lafan_dir.glob("*.npz")):
            if not path.name.startswith(("walk", "run", "sprint")):
                continue
            stem = path.stem
            selected.append({
                "path": path,
                "name": f"lafan1/{stem}",
                "source_group": "lafan1",
                "base_stem": f"lafan1/{stem}",
                "split": _lafan_split(stem),
                "allowed_modes": _lafan_allowed_modes(stem),
            })

    if bones_dir is not None and bones_dir.is_dir():
        npz_root = bones_dir / "npz" if (bones_dir / "npz").is_dir() else bones_dir
        by_stem: dict[str, list[Path]] = defaultdict(list)
        rule_map = {rule.base_stem: rule for rule in bones_rules}
        for path in sorted(npz_root.glob("*.npz")):
            if path.stem.endswith("_M"):
                continue  # Never ingest pre-mirrored files; generate exact mirrors per split.
            base = canonical_bones_base_stem(path.stem)
            if base in rule_map:
                by_stem[base].append(path)

        for rule in bones_rules:
            candidates = sorted(by_stem.get(rule.base_stem, ()))
            if rule.max_variants is not None:
                candidates = candidates[: rule.max_variants]
            for path in candidates:
                selected.append({
                    "path": path,
                    "name": f"bones/{path.stem}",
                    "source_group": "bones",
                    "base_stem": f"bones/{rule.base_stem}",
                    "split": rule.split,
                    "allowed_modes": rule.allowed_modes,
                })

    # Verify zero canonical base-stem leakage across splits
    split_stems: dict[str, set[str]] = defaultdict(set)
    for item in selected:
        split_stems[item["split"]].add(item["base_stem"])
    splits = list(split_stems.keys())
    for i, a in enumerate(splits):
        for b in splits[i + 1 :]:
            overlap = split_stems[a] & split_stems[b]
            if overlap:
                raise ValueError(f"base_stem leakage between {a} and {b}: {sorted(overlap)[:5]}")
    return selected


def prepare_conditional_dataset(
    output: Path,
    *,
    lafan_dir: Path | None,
    bones_dir: Path | None,
    stand_threshold: float = 0.05,
    run_speed: float = 1.2,
    fk_check_frames: int = 8,
    max_fk_error_m: float = 1.0e-3,
) -> Path:
    import mujoco

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    selected = _select_source_clips(lafan_dir, bones_dir)
    if not selected:
        raise ValueError("no source motion clips matched the configured archives")

    cfg = task_config(Experiment(robot="g1", recipe="baseline", stage="flat"))
    cfg.state_link_names = DEFAULT_STATE_LINK_NAMES
    feature_spec = MotionFeatureSpec(cfg.joint_names, cfg.state_link_names)

    context, _, _ = prepare_velocity_scene(cfg)
    try:
        artifact = CompiledSceneArtifact.from_mapping(
            context.compile_scene_artifact(gobot.PhysicsBackendType.MuJoCoCpu)
        )
        model = mujoco.MjModel.from_xml_string(artifact.content)
        data = mujoco.MjData(model)
        prefix = artifact.robot_prefix("g1")
        joint_ids = [model.joint(prefix + name).id for name in feature_spec.joint_names]
        qpos_ids = model.jnt_qposadr[joint_ids]
        link_ids = [model.body(prefix + name).id for name in feature_spec.link_names]
        root_id = model.body(prefix + cfg.base_link).id
        joint_limits = tuple(model.jnt_range[joint_ids].T)
        velocity_limits = np.asarray(cfg.robot.velocity_limit, dtype=np.float32)
        mirror_spec = MotionFeatureMirrorSpec.from_feature_spec(
            feature_spec,
            mj_model=model,
            default_joint_pos=cfg.robot.default_joint_pos,
        )
        robot_digest = robot_physics_digest(artifact, "g1")

        arrays: dict[str, np.ndarray] = {}
        clips_meta: list[dict] = []
        max_fk_err = 0.0
        clip_idx = 0

        # Per-split, per-mode stem and duration accounting (pre-mirror & with-mirror)
        summary: dict[str, dict[str, dict]] = defaultdict(
            lambda: {
                name: {"stems": set(), "orig_pairs": 0, "total_pairs": 0}
                for name in CONDITIONAL_AMP_LABEL_NAMES
            }
        )

        for entry in selected:
            features, valid, fk_err = _extract_features_and_valid(
                entry["path"],
                feature_spec=feature_spec,
                joint_limits=joint_limits,
                velocity_limits=velocity_limits,
                expected_dt=0.02,
                mj_check_model=model,
                mj_check_data=data,
                mj_qpos_ids=qpos_ids,
                mj_link_ids=link_ids,
                mj_root_id=root_id,
                fk_check_frames=fk_check_frames,
            )
            max_fk_err = max(max_fk_err, fk_err)
            if fk_err > max_fk_error_m:
                raise ValueError(
                    f"FK parity violation in {entry['name']}: max error {fk_err:.6f} m > {max_fk_error_m}"
                )
            pair_mode = _compute_pair_modes(
                features,
                valid,
                feature_spec=feature_spec,
                allowed_modes=entry["allowed_modes"],
                stand_threshold=stand_threshold,
                run_speed=run_speed,
            )
            usable = int((pair_mode >= 0).sum())
            if usable == 0:
                continue

            mode_counts = {
                name: int((pair_mode == mid).sum())
                for mid, name in enumerate(CONDITIONAL_AMP_LABEL_NAMES)
            }
            for name, cnt in mode_counts.items():
                if cnt > 0:
                    summary[entry["split"]][name]["stems"].add(entry["base_stem"])
                    summary[entry["split"]][name]["orig_pairs"] += cnt
                    summary[entry["split"]][name]["total_pairs"] += 2 * cnt

            # Store original clip
            arrays[f"features_{clip_idx}"] = features
            arrays[f"valid_{clip_idx}"] = valid
            arrays[f"pair_mode_{clip_idx}"] = pair_mode
            clips_meta.append({
                "name": entry["name"],
                "source_group": entry["source_group"],
                "base_stem": entry["base_stem"],
                "mirrored": False,
                "split": entry["split"],
                "allowed_modes": list(entry["allowed_modes"]),
                "frames": int(len(features)),
                "valid_frames": int(valid.sum()),
                "usable_pairs": usable,
                "mode_pair_counts": mode_counts,
            })
            clip_idx += 1

            # Store exact sagittal mirror inside the same split
            mir_features = mirror_spec.mirror_features(features).astype(np.float32)
            arrays[f"features_{clip_idx}"] = mir_features
            arrays[f"valid_{clip_idx}"] = valid.copy()
            arrays[f"pair_mode_{clip_idx}"] = pair_mode.copy()
            clips_meta.append({
                "name": f"{entry['name']}__mirror",
                "source_group": entry["source_group"],
                "base_stem": entry["base_stem"],
                "mirrored": True,
                "split": entry["split"],
                "allowed_modes": list(entry["allowed_modes"]),
                "frames": int(len(mir_features)),
                "valid_frames": int(valid.sum()),
                "usable_pairs": usable,
                "mode_pair_counts": mode_counts,
            })
            clip_idx += 1

        audit_summary = {}
        for split_name, per_mode in summary.items():
            audit_summary[split_name] = {
                name: {
                    "unique_base_stems": len(rec["stems"]),
                    "orig_seconds": round(rec["orig_pairs"] * 0.02, 2),
                    "total_seconds_with_mirror": round(rec["total_pairs"] * 0.02, 2),
                }
                for name, rec in per_mode.items()
            }

        metadata = {
            "schema": "gobot_motion_v3",
            "dt": 0.02,
            "label_names": list(CONDITIONAL_AMP_LABEL_NAMES),
            "stand_threshold": float(stand_threshold),
            "run_speed": float(run_speed),
            "feature_spec": feature_spec.metadata(),
            "robot_digest": robot_digest,
            "max_fk_error_m": float(max_fk_err),
            "audit_summary": audit_summary,
            "clips": clips_meta,
        }
        arrays["metadata"] = np.array(json.dumps(metadata))
        np.savez_compressed(output, **arrays)
        print(
            f"Prepared {output} ({len(clips_meta)} clips incl. mirrors, max_fk_err={max_fk_err:.6f} m)",
            flush=True,
        )
        return output
    finally:
        context.clear_scene()


DIAGNOSTIC_TARGET_COMMANDS: tuple[tuple[str, tuple[float, float, float]], ...] = (
    ("stand", (0.0, 0.0, 0.0)),
    ("yaw_+0.3", (0.0, 0.0, 0.3)),
    ("yaw_-0.3", (0.0, 0.0, -0.3)),
    ("yaw_+0.6", (0.0, 0.0, 0.6)),
    ("yaw_-0.6", (0.0, 0.0, -0.6)),
    ("curve_0.6_yaw_+0.4", (0.6, 0.0, 0.4)),
    ("curve_0.6_yaw_-0.4", (0.6, 0.0, -0.4)),
    ("forward_0.1", (0.1, 0.0, 0.0)),
    ("forward_0.2", (0.2, 0.0, 0.0)),
    ("forward_0.4", (0.4, 0.0, 0.0)),
    ("forward_0.8", (0.8, 0.0, 0.0)),
    ("backward_0.1", (-0.1, 0.0, 0.0)),
    ("backward_0.2", (-0.2, 0.0, 0.0)),
    ("backward_0.4", (-0.4, 0.0, 0.0)),
    ("side_+0.3", (0.0, 0.3, 0.0)),
    ("side_-0.3", (0.0, -0.3, 0.0)),
    ("run_1.0", (1.0, 0.0, 0.0)),
    ("run_1.5", (1.5, 0.0, 0.0)),
    ("run_2.0", (2.0, 0.0, 0.0)),
)


def audit_conditional_dataset(
    path: Path,
    *,
    tolerances: tuple[float, float, float] = (0.25, 0.15, 0.25),
    draws: int = 2048,
    seed: int = 123,
    output_json: Path | None = None,
) -> dict:
    """Audit split isolation, unique base stems, diagnostic bucket counts, and sampled velocities."""
    ds = MotionDataset(path, device="cpu", seed=seed, split="train", tolerances=tolerances)
    meta = ds.metadata
    # Verify zero base_stem overlap across splits from stored metadata
    split_stems: dict[str, set[str]] = defaultdict(set)
    for clip in meta["clips"]:
        split_stems[clip["split"]].add(clip["base_stem"])
    overlaps = {}
    split_names = sorted(split_stems)
    for i, a in enumerate(split_names):
        for b in split_names[i + 1 :]:
            ov = sorted(split_stems[a] & split_stems[b])
            if ov:
                overlaps[f"{a}&{b}"] = ov

    vel_idx = list(ds.feature_spec.velocity_indices)
    d = ds.feature_spec.dim
    diag_report: dict[str, dict] = {}
    print(f"\n=== Conditional AMP Dataset Audit: {path} (tolerances={tolerances}) ===")
    print("Split stem counts:", {k: len(v) for k, v in split_stems.items()}, "overlaps:", overlaps)
    print("\n--- Per-split unique base stems & effective seconds ---")
    for split_name, per_mode in sorted(meta.get("audit_summary", {}).items()):
        print(f"  [{split_name}]")
        for mname, stats in per_mode.items():
            print(
                f"    {mname:6s}: stems={stats['unique_base_stems']:2d}  "
                f"orig={stats['orig_seconds']:7.2f}s  with_mirror={stats['total_seconds_with_mirror']:7.2f}s"
            )

    print("\n--- Diagnostic target command coverage & actual sampled expert velocities ---")
    header = f"{'Target':20s} {'Mode':6s} {'Cand':>6s} {'Supp%':>6s} {'vx_mean':>8s} {'vy_mean':>8s} {'wz_mean':>8s} {'wz_med':>8s} {'wz_p10':>8s} {'wz_p90':>8s}"
    print(header)
    for label_name, cmd_tuple in DIAGNOSTIC_TARGET_COMMANDS:
        cmd_t = torch.tensor([cmd_tuple], dtype=torch.float32)
        mode_t = classify_conditional_amp_mode(
            cmd_t,
            stand_threshold=float(meta.get("stand_threshold", 0.05)),
            run_speed=float(meta.get("run_speed", 1.2)),
        )
        mode_id = int(mode_t[0])
        mode_str = CONDITIONAL_AMP_LABEL_NAMES[mode_id]
        cand = int(ds.index.bucket_counts(mode_t, cmd_t)[0])
        rep_modes = mode_t.expand(draws)
        rep_cmds = cmd_t.expand(draws, 3)
        pairs, sup = ds.sample_matching(rep_modes, rep_cmds)
        sup_rate = float(sup.float().mean())
        if bool(sup.any()):
            sel = pairs[sup]
            vm = 0.5 * (sel[:, vel_idx] + sel[:, [i + d for i in vel_idx]]).numpy()
            vx_m, vy_m, wz_m = float(vm[:, 0].mean()), float(vm[:, 1].mean()), float(vm[:, 2].mean())
            wz_p10, wz_med, wz_p90 = [float(x) for x in np.percentile(vm[:, 2], [10, 50, 90])]
        else:
            vx_m = vy_m = wz_m = wz_p10 = wz_med = wz_p90 = float("nan")
        diag_report[label_name] = {
            "command": list(cmd_tuple),
            "mode": mode_str,
            "bucket_candidates": cand,
            "sampled_supported_rate": round(sup_rate, 4),
            "sampled_vx_mean": vx_m,
            "sampled_vy_mean": vy_m,
            "sampled_wz_mean": wz_m,
            "sampled_wz_median": wz_med,
            "sampled_wz_p10": wz_p10,
            "sampled_wz_p90": wz_p90,
        }
        print(
            f"{label_name:20s} {mode_str:6s} {cand:6d} {100.0 * sup_rate:6.1f} "
            f"{vx_m:8.3f} {vy_m:8.3f} {wz_m:8.3f} {wz_med:8.3f} {wz_p10:8.3f} {wz_p90:8.3f}"
        )

    # Check F2 3-stage curriculum command coverage
    rng = np.random.default_rng(seed)
    stages = {
        "stage0_0_5k": ((-1.0, 1.0), (-0.5, 0.5), (-1.0, 1.0)),
        "stage1_5k_10k": ((-1.5, 2.0), (-0.75, 0.75), (-1.2, 1.2)),
        "stage2_10k_18k": ((-2.0, 3.0), (-1.0, 1.0), (-1.4, 1.4)),
    }
    curriculum_report = {}
    print("\n--- F2 3-stage curriculum coverage (N=20000 uniform commands/stage) ---")
    for sname, (rx, ry, rz) in stages.items():
        n = 20000
        cmds = np.stack((
            rng.uniform(rx[0], rx[1], n),
            rng.uniform(ry[0], ry[1], n),
            rng.uniform(rz[0], rz[1], n),
        ), axis=1).astype(np.float32)
        cmds_t = torch.as_tensor(cmds)
        modes_t = classify_conditional_amp_mode(
            cmds_t,
            stand_threshold=float(meta.get("stand_threshold", 0.05)),
            run_speed=float(meta.get("run_speed", 1.2)),
        )
        sup_t = ds.supported_for(modes_t, cmds_t)
        per_m = {}
        for mid, mname in enumerate(CONDITIONAL_AMP_LABEL_NAMES):
            mask = modes_t == mid
            cnt = int(mask.sum())
            per_m[mname] = {
                "frac": round(cnt / n, 4),
                "supported_frac": round(float(sup_t[mask].float().mean()), 4) if cnt > 0 else None,
            }
        overall = round(float(sup_t.float().mean()), 4)
        curriculum_report[sname] = {"overall_supported_frac": overall, "per_mode": per_m}
        parts = "  ".join(
            f"{m}:{v['frac']*100:4.1f}%({(v['supported_frac'] or 0)*100:4.1f}%)"
            for m, v in per_m.items()
        )
        print(f"  {sname:15s} overall={overall*100:5.1f}% | {parts}")

    report = {
        "dataset": str(path),
        "digest": ds.digest,
        "robot_digest": meta.get("robot_digest"),
        "tolerances": list(tolerances),
        "split_unique_stems": {k: len(v) for k, v in split_stems.items()},
        "split_overlaps": overlaps,
        "audit_summary": meta.get("audit_summary"),
        "diagnostic_targets": diag_report,
        "curriculum_coverage": curriculum_report,
    }
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Output gobot_motion_v3 .npz path")
    parser.add_argument("--lafan-dir", type=Path, default=None, help="Directory of 50 Hz LAFAN1 G1 .npz clips")
    parser.add_argument("--bones-dir", type=Path, default=None, help="Directory of 50 Hz BONES G1 archives")
    parser.add_argument("--audit-only", action="store_true", help="Skip compilation and audit existing --output")
    parser.add_argument("--audit-json", type=Path, default=None, help="Optional path to save audit JSON")
    parser.add_argument("--tol-vx", type=float, default=0.25)
    parser.add_argument("--tol-vy", type=float, default=0.15)
    parser.add_argument("--tol-wz", type=float, default=0.25)
    args = parser.parse_args()

    if not args.audit_only:
        prepare_conditional_dataset(
            args.output,
            lafan_dir=args.lafan_dir,
            bones_dir=args.bones_dir,
        )
    audit_conditional_dataset(
        args.output,
        tolerances=(args.tol_vx, args.tol_vy, args.tol_wz),
        output_json=args.audit_json,
    )


if __name__ == "__main__":
    main()
