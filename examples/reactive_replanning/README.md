# Reactive Replanning Demo (7-DOF Franka Panda, 20 Hz)

Interactive editor scene and closed-loop 20 Hz reactive replanning benchmark using `MotionPlanner.replan(...)` against a moving obstacle in both **Coal convex/mesh** mode and **live 3D point-cloud ESDF** mode.

## Open in Editor

Open the project from the repository root and click **Play**:

```bash
uv run gobot_editor --path examples/reactive_replanning/
```

The hand starts at the green **Start** marker in both Edit and Play. The demo uses the same simplified collision hulls as [Panda TrajOpt](../panda_trajopt/README.md). For reference meshes and joint limits, see the [Franka robot description](https://github.com/frankarobotics/franka_ros/tree/develop/franka_description) and the [MuJoCo Menagerie Panda](https://github.com/google-deepmind/mujoco_menagerie/tree/main/franka_emika_panda).

In **Play** mode, `scripts/play.py` smoothly sweeps **MovingObstacle** into the workspace corridor between **Start** and **Goal** while running 20 Hz `MotionPlanner.replan(...)` with strict CCD and continuous $C^1$ boundary handoff:

- **Cyan curve**: live replanned end-effector trajectory
- **Yellow trail**: executed end-effector path
- **Red segments**: active collision witnesses

The editor replans every 50 ms of playback time. It checks the box at the midpoint of each straight sweep and adds half its travel distance to the clearance margin, covering the box positions drawn between updates. A solver retry can pause playback. If planning fails, the editor Console reports the cause and the script stops advancing the robot.

In **Edit** mode (without clicking Play), you can also use the **Motion Planning** panel to plan a path, drag **MovingObstacle** into the corridor to observe the trajectory turn **Stale**, and click **Re-Plan**.

## What the Benchmark Verifies

- **3-tier replanning hierarchy** on one pinned `WorldSnapshot`:
  1. `reused_prev`: exact Hermite suffix slicing + atomic bounds/CCD/manifold validation when the obstacle is clear and state matches within numerical rounding tolerances.
  2. `warm_start`: shifted warm-start SQP seeded from the remaining suffix with exact start-velocity (`q(0) = q_now, dq(0) = dq_now`, and optional quintic `ddq(0) = ddq_now`).
  3. `global_fallback`: time-budgeted BiRRT/CBiRRT fallback preserving the exact start boundary when the previous homotopy class is blocked.
- **Scheduled switch-time continuity**. Each simulated tick validates the exact Hermite interval that the controller will execute up to the next switch. The planner starts the new trajectory at that interval’s endpoint. A result arriving after the switch is discarded.
- **Snapshot `world_version` consistency**: checks `result.world_version == world.version` before committing and re-validates against the current snapshot if the world changed during planning.
- **Time budget**. The native planner rejects results completed after its deadline. An in-flight collision query or numerical solve can return control after the budget expires. The demo measures per-path (`reused_prev`, `warm_start`, `global_fallback`) plus full-tick (`perception + replan + handoff`) P50/P95 latency reporting.

## Run Headless Benchmark

```bash
uv run python examples/reactive_replanning/demo.py --mode both --hz 20 --spline-order 3
uv run python examples/reactive_replanning/demo.py --mode coal --hz 20 --spline-order 5
```
