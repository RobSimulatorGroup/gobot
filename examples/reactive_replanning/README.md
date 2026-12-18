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
- **Zero-trust online execution & staged timing (`OnlineTrajectoryExecutor`)**: every `start_trajectory()` and `commit_replan()` enforces execution-state guards, certifies the `[t_now, t_handoff]` execution prefix, re-certifies candidate dynamics/collision/CCD/manifold/continuity against the current pinned `WorldSnapshot`, rejects stale `world_version` results, and falls back to certified braking (or latching `EMERGENCY_STOP`). Per-stage timing (`perception`, `replan`, `prefix_validate`, `candidate_certify`, `suffix_validate`, `braking_certify`, `executor_total`, and end-to-end `FULL_TICK`) is reported as **P50 / P95 / P99 / max** alongside 50 ms overrun rate, TOPP-RA fallback rate, and planning success rate.
- **6-scenario 20 Hz benchmark suite (`--scenario all`)**:
  1. `static`: static-obstacle continuous replanning on fixed simulated `dt_tick` (baseline latency & C¹/C² continuity).
  2. `dynamic_intrusion`: moving obstacle avoidance & braking trigger rate on fixed simulated `dt_tick` (Coal & ESDF).
  3. `high_freq_version`: concurrent high-frequency `world_version` mutations & stale-result discard rate.
  4. `timeout_cancel`: forced budget timeouts & cooperative cancellations with safe continuation / braking fallback.
  5. `brake_recover`: multi-cycle `Executing -> Braking -> Stopped -> recover Executing` + `EmergencyStop` latch/reset stability.
  6. `wallclock_overrun`: **real wall-clock `> 50 ms` overrun & late-handoff verification** (advances active execution time by real elapsed wall-clock `dt_actual > 50 ms`, passing live `t_actual` to `commit_replan(...)`, verifying late-candidate `HANDOFF_DISCONTINUITY` rejection, backdated `INVALID_EXECUTION_TIME` rejection with `prefix_safe=False`, safe continuation, and both blocked-suffix and upcoming-prefix-collision certified braking anchored continuously at live `t_actual` + recovery).

## Run Headless Benchmark

```bash
# Default dynamic-intrusion demo (Coal + ESDF):
uv run python examples/reactive_replanning/demo.py --mode both --hz 20 --spline-order 3
uv run python examples/reactive_replanning/demo.py --mode coal --hz 20 --spline-order 5

# Full 6-scenario 20 Hz TOPP-RA benchmark suite (including full OnlineTrajectoryExecutor certification):
uv run python examples/reactive_replanning/demo.py --retimer toppra --spline-order 3 --scenario all
uv run python examples/reactive_replanning/demo.py --retimer toppra --spline-order 5 --jerk-limit 80 --scenario all
```
