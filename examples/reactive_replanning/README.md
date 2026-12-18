# Reactive Replanning Demo (7-DOF Franka Panda, 20 Hz)

Interactive editor scene and closed-loop 20 Hz reactive replanning benchmark using `MotionPlanner.replan(...)` against a moving obstacle in both **Coal convex/mesh** mode and **live 3D point-cloud ESDF** mode.

## Open in Editor

Open the project from the repository root and click **Play**:

```bash
uv run gobot_editor --path examples/reactive_replanning/
```

In **Play** mode, `scripts/play.py` visualizes mid-motion obstacle interception with an original-plan ghost arm:

- **Departure**: draws the full **pink** original end-effector path and hides the ghost arm while it overlaps the live Panda.
- **Mid-motion intercept**: once the end-effector covers 28% of the original arc length, **MovingObstacle** (8 cm wide) sweeps over 0.30 s to the workspace midline offset 16 cm toward the destination.
- **Divergence & collision feedback**: the translucent **pink ghost** continues along the departure trajectory on the original clock and briefly flashes colliding links **red** on first real contact with the obstacle, while the solid Panda replans at 20 Hz (strict CCD, jerk-limited quintic splines with continuous joint position, velocity and acceleration at each handoff) onto the **cyan** avoidance path and leaves a **yellow** executed trail.
- **Arrival & mirror**: pauses briefly at the destination keeping the **pink** original path and **yellow** executed trail visible for side-by-side comparison, then mirrors on the return leg.

In **Edit** mode (without clicking Play), you can also use the **Motion Planning** panel to plan a path, drag **MovingObstacle** into the corridor to observe the trajectory turn **Stale**, and click **Re-Plan**.

## What the Benchmark Verifies

- **3-tier replanning hierarchy** on one pinned `WorldSnapshot`:
  1. `reused_prev`: exact Hermite suffix slicing + atomic bounds/CCD/manifold validation when the obstacle is clear and state matches within numerical rounding tolerances.
  2. `warm_start`: shifted warm-start SQP seeded from the remaining suffix with exact start-velocity (`q(0) = q_now, dq(0) = dq_now`, and optional quintic `ddq(0) = ddq_now`).
  3. `global_fallback`: time-budgeted BiRRT/CBiRRT fallback preserving the exact start boundary when the previous homotopy class is blocked.
- **Scheduled switch-time continuity**. Each simulated tick validates the exact Hermite interval that the controller will execute up to the next switch. The planner starts the new trajectory at that interval’s endpoint. A result arriving after the switch is discarded.
- **Snapshot `world_version` consistency**: checks `result.world_version == world.version` before committing (`OnlineTrajectoryExecutor` strictly discards stale `world_version` results when the environment mutates during planning).
- **Fixed-snapshot capability boundary**: `MotionPlanner.replan(...)` and `OnlineTrajectoryExecutor` plan and certify against immutable `WorldSnapshot` instances pinned at query time. They provide reactive re-validation when obstacles move between snapshots, **not** predictive trajectory forecasting of continuously moving obstacles. Callers must certify the `[t_now, t_handoff]` execution prefix before handoff and fall back to dynamics- and continuous-collision-certified braking (`MotionPlanner.plan_braking_trajectory` / `OnlineTrajectoryExecutor`, latching to `ExecutionState.EMERGENCY_STOP` if braking cannot be certified).
- **Time budget**. The native planner rejects results completed after its deadline. An in-flight collision query or numerical solve can return control after the budget expires. The demo measures per-path (`reused_prev`, `warm_start`, `global_fallback`) plus full-tick (`perception + replan + handoff`) P50/P95 latency reporting.

## Run Headless Benchmark

```bash
uv run python examples/reactive_replanning/demo.py --mode both --hz 20 --spline-order 3
uv run python examples/reactive_replanning/demo.py --mode coal --hz 20 --spline-order 5
```
