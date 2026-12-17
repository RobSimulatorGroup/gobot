# G1 velocity training and playback

A trained 29-action G1 velocity policy is bundled. Open the project and press Play:

```bash
uv run gobot_editor --path examples/g1_velocity
```

The default bundled policy (`policies/g1_velocity.onnx`, `289`-dim `gobot_velocity_v3`) is the
Step 4C-4 verified G1 rough simulation v1 release (`4C3_ctrl_fork s42 18k`, `18,000` updates,
`height_scan` `187`-dim, MuJoCo `convex_collision_iterations=50`, bipedal gait clock with
`run_launch_clock_s=0.40 s`). Its actor weights and observation normalizer are unchanged, and the
ONNX metadata embeds the full robot physical snapshot (`robot_snapshot_v1`) and runtime overrides;
export parity (`1.43e-6`), held-out 3-seed metrics, explicit exceptions, and playback smoke are
recorded in `policies/g1_velocity.verification.json`.

### Release vs. training recipe governance

| Purpose | Frozen Selection | Notes |
|---|---|---|
| Default bundled simulation policy | `4C3_ctrl_fork s42 18k` | Selected for highest complex-terrain, perturbation, push, and practical-turn robustness (`14/15` unrelaxed hard gates; 1 explicit curve exception below). |
| Recommended training recipe (future runs) | `4C3_s3_yaw030` | Dual-seed `16k–18k` merged window passed all flat gates; do not infer cross-seed recipe superiority from the single `4C3_ctrl_fork s42` weight. |
| Flat-precision alternate archive | `4C3_s3_yaw030 s42 18k` | `12/12` curve (`max 0.0750 rad/s`), lower `15°` uphill speed (`0.612 m/s`) and `200 N` rear-diagonal push (`78–80%`). |
| Historical rollback targets | `R1 s42 18k` / legacy `286`-dim ONNX (`master @ 6d91126`) | Restorable via `git checkout 6d91126 -- examples/g1_velocity/policies/` (Format v1 compatible; pre-v1 `910f09b` also preserved in git history). |

### Verified capability boundaries & formal release exception (held-out seeds `107 / 211 / 307`)

- **Formal Release Exception (`FAIL — accepted release exception`)**: Flat curve tracking
  (`curve_0.6_yaw_pm0.4`, pre-locked gate `|wz_err| <= 0.1000 rad/s` on `>= 67%` cells) passes
  `6/12` cells across the three held-out seeds. Opposite-foot cells systematically measure
  `0.1022` (`+0.4|R`) and `0.1013–0.1015` (`-0.4|L`), exceeding `0.1000` by `0.0013–0.0022 rad/s`
  (12-cell mean `0.0976 rad/s`, `vx = 0.580 m/s`, `0` falls). The original threshold is retained
  without post-hoc relaxation and accepted in favor of complex-terrain and perturbation safety.
- **Default Open-Loop (`OL`, `heading_hold=False`)**:
  - Flat: `±0.3` `12/12` (mean drift `0.040 m`), `±0.6` `12/12` (`min 0.4854`), slow walk
    `±0.1 / ±0.2` `100%` (`0` misses), `run_2.0` `0/48` falls (`1.882 m/s`), `0/768` wrong first
    swing, practical `90°/180°` turns `768/768 (100%) <= 15 cm` (`180°@0.3` mean peak drift `5.00 cm`).
  - Rough terrain (`OL`): `6–10 cm` stairs `99.5% (0f)`, `12–15 cm` stairs `93.2% (0f, worst 31/32)`,
    `pyramid_slope` `73.5% (0f)`, `random_rough` falls `2/480`; continuous `10°–15°` slopes drift
    in yaw without heading hold.
  - Push (`OL`, `384` eps/level, randomized phase): `150 N` `100.0%`, `200 N` `99.5%` (rear-diagonal
    `96/96`), `250 N` `69.8%`; friction zero-fall `μ >= 0.25` (walk `0.8`: `>= 0.15`).
- **Optional Simulation Heading-Hold Outer Loop (`HF`, default OFF, recommended sim `kp=1.5`)**:
  - Enable in Editor Play with `GOBOT_HEADING_HOLD=1` or by pressing `H` (or `--heading-hold --heading-hold-kp 1.5` in `eval/record.py`).
  - **Scope disclaimer**: Reads simulation base quaternion only — **not** hardware IMU or real-robot
    state estimation. Real hardware deployment and IMU validation are a separate follow-up project.
  - Rough terrain (`HF kp=1.5`): `pyramid_slope` `99.0% (0f)`, `6–10 cm` & `12–15 cm` stairs
    `100.0% (0f, worst 32/32)`, `15°` uphill `0.6753 m/s` (`3/3` seeds `>= 0.65`, `dz = 1.134 m`),
    11-regime sensor perturbations `0/2,112` falls (`15 cm` stairs `1,056/1,056`), randomized-phase
    `200 N` push `384/384 (100.0%)`.

### Rollback to previous bundled `286`-dim ONNX

```bash
git checkout 6d91126 -- examples/g1_velocity/policies/g1_velocity.onnx \
  examples/g1_velocity/policies/g1_velocity.onnx.manifest.json \
  examples/g1_velocity/policies/g1_velocity.verification.json
```

`VelocityPolicyPlayback` automatically restores `ccd=500` and the `286`-dim contract from the
embedded legacy ONNX manifest.

G1 supports velocity PPO, motion-prior AMP, BeyondMimic tracking, and SuperMimic through
[one training entry](../../doc/gobot_training.md). The robot and terrain are Gobot
`.jscn` / `.jres` resources. MuJoCo CPU is the control/state reference; MuJoCo Warp
runs batched CUDA training. G1 assets, sensor placement and presets live in this
example and `python/gobot/rl/locomotion/presets.py`. The shared trainer consumes a typed
task configuration and does not select robot models.

See the [reference/data tools](../g1_supermimic/README.md) for preparing and evaluating
SuperMimic motion tracking.

The single-motion player is [G1 tracking](../g1_track/README.md).
BeyondMimic preparation, synchronized training and editor inference: [Tracking guide](../../doc/gobot_tracking.md).

## Locomotion model and AMP data

The checked-in `g1.jscn` and `g1.meshes/` contain the 29-joint G1 with rigid palms
from mjlab `dcdf6ce5`. Training, evaluation and playback use this same asset.
Masses, inertias, collision shapes, drives and the pelvis IMU placement are checked against the reference;
there are no finger actuators. No separate mesh download is needed.

Authored scenes in this project serve distinct training/evaluation terrains:
- `g1_velocity_scene.jscn`: standard rough-terrain velocity PPO baseline and default Editor Play scene (`terrain/velocity_terrain.jres`, step height up to 0.10 m).
- `g1_scene.jscn`: rough/mixed AMP terrain scene (`terrain/rough_terrain.jres`, step height up to 0.15 m).
- `g1_flat_scene.jscn`: flat-ground scene (`terrain/flat_terrain.jres`).

To deliberately regenerate the robot from that reference checkout:

```bash
uv run python -m examples.g1_velocity.prepare --source mjlab/src/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml
```

AMP motion data records named joints and tracked links. The trainer validates
their layout, control period and robot physics identity. Standard velocity PPO
does not need a motion dataset:

```bash
uv run python -m examples.g1_velocity.prepare_motion
uv run python -m examples.g1_velocity.reference_gaits
```

Standard velocity PPO uses one observation frame; its flat task omits the terrain scan.
AMP adds ten proprioceptive frames and the terrain scan. The critic has privileged
state. Physics runs at 200 Hz and control at 50 Hz. The standard velocity task uses
the mjlab event order and RSL-RL PPO; AMP uses terminal observations for timeout
bootstrapping. See the [training guide](../../doc/gobot_training.md) for state timing,
randomness, numerical handling and checkpoint contracts.

## Train

```bash
uv run python -m gobot.rl.train g1-velocity \
  --backend mujoco-cpu --num-envs 4 --iterations 10 --no-eval --output logs/g1_velocity_cpu

uv run python -m gobot.rl.train g1-amp \
  --backend mujoco-warp --num-envs 1024 --dataset /data/g1/locomotion.npz \
  --iterations 2000 --hours 1 --output logs/g1_amp

uv run python -m gobot.rl.train g1-amp \
  --backend mujoco-warp --num-envs 1024 --dataset /data/g1/locomotion.npz \
  --resume logs/g1_amp/latest.pt --iterations 1000 --output logs/g1_amp_resume
```

Use `--terrain flat|rough` for standard velocity PPO. AMP also supports `mixed`.
Resume restores optimizer, discriminator, normalization, curriculum and RNG state, then
starts new physics episodes without changing saved terrain assignments. Resume
requires the same world size and environments per rank.

Use `--set env.rewards.NAME=VALUE` and `--set agent.algorithm.NAME=VALUE` for task and
learner settings; `--dry-run` validates configuration before simulation. A custom
environment requires `--no-eval` and a matching independent evaluator. Details,
including custom robot factories returning `VelocityTaskCfg`, are in the training
guide. A new robot supplies its own scene, joint/control profile and named sensors;
the training loop does not need a new robot branch.

## Evaluate, export and play

```bash
uv run python -m gobot.rl.locomotion.eval.assessment \
  --checkpoint logs/g1_velocity/model_final.pt --output logs/g1_velocity/validation.json
uv run python -m gobot.rl.locomotion.eval.record \
  --checkpoint logs/g1_velocity/model_final.pt --continuous --seconds 20 \
  --output logs/g1_velocity/walk.mp4
uv run python -m gobot.rl.locomotion.eval.verify_export \
  --checkpoint logs/g1_velocity/model_final.pt --output logs/g1_velocity/candidate.onnx
GOBOT_G1_POLICY="$PWD/logs/g1_velocity/candidate.onnx" \
  uv run gobot_editor --path examples/g1_velocity
```

Evaluation measures physical velocity/yaw errors, traversal, clearance, contact and
footfall metrics. A failure ends the recorded rollout; automatic reset is never
presented as recovery. Export checks Torch/ONNX inference with the observation
normalizer and embeds the policy metadata.

For a custom policy, export a trained `g1-velocity` checkpoint and set
`GOBOT_G1_POLICY` to its ONNX path before starting the editor. Without that variable,
Play uses the bundled `policies/g1_velocity.onnx`.
AMP and tracking policies use different observation contracts
and cannot be used by this velocity playback script. W/S controls forward velocity, Q/E strafe, A/D yaw, T running command, H optional simulation
heading-hold toggle (off by default, `kp=1.5`), and R reset. Play uses a runtime clone and does
not modify the edited scene. Running is intended for flat and gentle terrain. See
[shared locomotion](../../doc/gobot_training.md) for full admission criteria.

## Validation

```bash
uv run python tests/python/test_g1_amp.py
uv run python tests/python/test_g1_amp.py --backend mujoco-cpu
uv run python tests/python/test_shared_velocity_gpu.py
uv run python -m pytest -q tests/python/test_motion_schema.py tests/python/test_velocity_reliability.py
uv run python tests/python/test_locomotion_training.py --backend mujoco-cpu
```

The tests cover task contracts and short optimization/resume runs; policy admission
is measured separately. Reference repositories and licensing are described in `NOTICE`.

SuperMimic 世界模型动作跟踪的独立入口见 [SuperMimic 指南](../g1_supermimic/README.md)。
