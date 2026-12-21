# Legacy LEAP workcell

These notes describe the earlier floating-LEAP scene. To use the commands below,
first generate that scene explicitly:

```bash
uv run python examples/conveyor_packages/build_scene.py --hand-model leap
```

Regenerate with `--hand-model sharpa` to return to the articulated workcell.

# Newton package workcell

The default backend is **Newton VBD on CUDA**. Gobot compiles the authored
`conveyor_packages.jscn` into an owned physics snapshot; Newton solves the
LEAP hand joints, rigid cartons, closed film shells and tetrahedral contents
in one world. The same recipe runs in editor Play and from ordinary Python.
The reference sequence is pressing/releasing a soft parcel, pinching its edge,
lifting it over an already running conveyor, then releasing it from stationary
hands so it drops onto the belt. Two cartons start 25 cm higher for flat and
tilted drop trials.

The white and yellow mailers have rounded contents supporting both sides of a
closed film shell, a narrow raised weld, shallow corner folds and printed
shipping labels. The white pouch is about 8 cm thick after settling. Its softer
contents allow local fingertip compression while the film retains a filled
outline after release. These are authored scene meshes and materials, shared
by editor Play and video capture.

The yellow and white film materials use separate front/back UV panels, soft
crease normal maps and varying roughness. The 1024-by-512 atlases combine
short seam wrinkles with longer, curved folds across each face. Labels are printed only on the front
and use a matte finish. These maps change lighting, not collision geometry,
mass, stiffness or motion; the physical shell supplies the larger folds.
The scene includes its environment and key light so the same plastic finish
is visible in editor Play and captured video.

```bash
uv run gobot_editor --path examples/conveyor_packages

# Headless physics and measurement report
uv run python examples/conveyor_packages/conveyor_packages_batch.py \
  --backend newton --output /tmp/conveyor-newton.json

# Gobot-rendered MP4; --validate returns failure unless all acceptance checks pass
uv run python examples/conveyor_packages/conveyor_packages_batch.py \
  --backend newton --video /tmp/conveyor-newton.mp4 \
  --output /tmp/conveyor-newton.json --validate

# Short settling/carton-drop diagnostic
uv run python examples/conveyor_packages/conveyor_packages_batch.py \
  --backend newton --drop-only --output /tmp/conveyor-drop.json
```

Rebuild/install Gobot after changing the C++ snapshot or rendering code. The
project dependency currently pins Newton 1.7.0 and Warp 1.17.0. CUDA is required
by the default configuration; there is no silent CPU fallback. First startup
compiles Warp kernels and SDF contact assets. Subsequent runs reuse the cache.
Accuracy takes priority over real time: the default outer step is 2 ms with
8 solver substeps and 20 VBD iterations. `--substeps`, `--iterations`, `--device`,
`--steps`, `--fps`, `--width` and `--height` are explicit batch options.
After adding Python modules, refresh an existing editable installation with
`uv pip install --no-deps --no-build-isolation --reinstall -e .` from the repository
root. An old editable loader can otherwise mix source files with stale installed
copies; setting `PYTHONPATH` alone does not repair its module map.

Play builds and steps Newton on the simulation worker. Stop releases that
runtime; P requests a reset. Render snapshots update the Play clone only.
The normal scene render pass draws the deformed surfaces, so screenshots,
video and the editor consume the same geometry. Hidden contents remain hidden.

`conveyor_newton_runtime.py` owns the shared controller and runtime factory.
`conveyor_newton_batch.py` records measurements and video. Controllers submit
named hand-joint targets; they never prescribe a parcel pose, pin its vertices,
or add an attachment. Belt traction is applied only at measured contacts and
is limited by the contact normal load and friction. Soft parcels use the belt's
tangential velocity directly in Newton's implicit contact-friction solve,
including friction when the belt is stopped. The reported soft belt forces
are diagnostic resultants, not an extra force applied on the next step. Rigid
cartons retain explicit traction limited by their measured normal contact load.
The provider implementation
lives in `python/gobot/sim/providers/newton_vbd.py`; Newton-specific arrays and
contact details stay below the scene API.

The index and thumb pads enter above and below the raised front weld before
closing; their opposed faces support the film without piercing it. The white
film concentrates mesh rows near the sealed edges so a fingertip contacts
several rows instead of balancing on a few loose flange vertices. The hands
lift the pouch, hold it, and carry it 1.13 m over the running belt. They stop
with the pouch bottom about 19 cm above the belt, pause for 0.4 seconds, and
open the pads over 0.35 seconds at a fixed wrist pose. The pouch falls under
gravity and lands on the moving belt. Once the pads have opened,
the wrists retreat and rise over 1 second while the pouch lands, then wait
1.65 seconds for it to settle before extending the remaining fingers. The hands
do not follow the belt. No parcel coordinates or velocities are prescribed.

The belt accelerates smoothly to 0.12 m/s over 0.5 seconds at the start of
carrying, before the pouch reaches it, and keeps running through release,
landing and outfeed. Its visual markers use the integrated motor motion at
the completed simulation time, including editor reset and skipped presentation
frames. Hand trajectories use quintic interpolation with zero endpoint velocity
and acceleration; carrying takes 3 seconds.

The hand housings use friction 0.4 while the grasp pads retain friction 3.0.
The 4.6 m conveyor gives the preceding cartons room to move ahead instead of
backing into the pouch at the end stop.

The report samples compression/recovery, continuous lifted hold, maximum soft
contact penetration, reset error and wall time every 20 completed ticks and at
phase boundaries. Signed tetrahedron volume and peak rigid/soft penetration
are accumulated on every solver substep, so transient failures cannot disappear
between report samples. Local compression uses the mean height of the top-film
vertices under the six fingertip footprints, measured against their settled
height above the table. The broader central patch's 90th percentile compression
and each body's bounding height are reported separately. The full acceptance
thresholds are 10% local height compression, 80% local height recovery, the entire
film and its contents 10 cm above the table for 1 second and still held at
the end of the hold phase, at most
1 mm soft contact penetration, positive tetrahedron volumes and an exact
reset within 1 micrometre. Recovery also requires less than 2 cm horizontal
drift from the settled position, and shell/contents RMS speed below 3 cm/s
(maximum vertex speed 25 cm/s) over its final 0.2 seconds. A bag that launches
or keeps fluttering therefore cannot pass simply by regaining height.
The unattended yellow mailer is checked across the recording after the first
second: center drift must remain below 3 mm, height variation below 2 mm,
shell/contents RMS speed below 1 cm/s, RMS vertex displacement from rest below
2 mm and each vertex's displacement between samples below 1 mm. Instantaneous
maximum vertex speed is also reported, while acceptance bounds actual motion
to distinguish corner contact impulses from visible flutter.
At least two seconds of these samples are required; delayed oscillation cannot
be hidden by checking only the initial settling or the final frame.
A shortened run does not certify the whole motion.
The full run also requires the white parcel to reach the belt and travel at
least 20 cm along it during outfeed, rejecting a failed belt placement.
Every sample from the airborne pause through outfeed must have a commanded
belt speed of at least 0.10 m/s; starting only after release fails this check.
The drop must begin with at least 10 cm clearance and make contact within
1 second of opening. After first contact, the lowest point may rise at most
1.5 cm above the belt, and the parcel center may rebound at most 2.5 cm above
its running minimum. These checks include the impact and prevent hiding a
second launch inside the settling phase.

A pouch dropped edge first can stand briefly before toppling. Quiet-transport
checks start 0.2 seconds after its first broad-face landing: the first sample
whose bounding height is at most 1.5 times the original settled thickness.
This boundary depends on geometry, not low velocity or a scripted phase, and
never restarts after later motion. At least 1 second of quiet transport must
be recorded; an upright parcel or a shortened final settling cannot pass.
The center may rise at most 1.5 cm and the highest point at most 2.5 cm above
the first quiet-transport sample. The lowest point must stay within 5 mm of
the belt/table surface. Instantaneous RMS vertical vertex speed must stay below
15 cm/s. Between measurement samples, no vertex may rise more than 5 mm, and
RMS vertical displacement must stay below 2 mm. This catches a moving fold
even when the overall bounds are falling. The 0.2-second RMS is diagnostic
only; averaging does not excuse a velocity spike. A transient jump after
settling still fails even if the pouch is flat in the final frame. The separate
post-contact clearance and rebound checks cover the entire landing/toppling
interval as well.
A detected solver failure is recorded in `failure` and makes the CLI exit with
an error; its partial measurements are retained. Drop-only runs check contact,
volume, completion and reset without claiming a successful grasp.

Rigid shape contacts, particle contacts, and rigid/film contacts use separate
stiffness and damping (`contact_damping=1000`, `rigid_soft_contact_stiffness=8000 N/m`,
`rigid_soft_contact_damping=0.5`, `soft_contact_damping=0.3`). The stronger
rigid contact stiffness (`2.0e5 N/m`) and carton impact damping must not be
averaged into the gram-scale film contacts; a provider-local Newton adapter
enforces that split by updating both `body_particle_contact_penalty_k` and
`body_particle_contact_material_ke/kd` (`rigid_soft_contact_stiffness=None`
retains Newton's native averaging for generic callers). Strain relaxation is
split across tetrahedral fill (`strain_relaxation_time=0.002 s`), cloth
membrane (`membrane_strain_relaxation_time=0.0 s`), and cloth bending
(`bending_relaxation_time=0.04 s`), damping shape/fold oscillations without
resisting rigid translation or introducing excessive in-plane membrane Kelvin
stiffness. Joint constraint damping reduces oscillation of the floating wrist stages. Static
table boxes retain vertex, edge and face contacts, including when a bag crosses
an edge. Opposing fingertip pads also collide with one another, preventing
the jaws from crossing through a closed film fold. The pinching poses were
fitted against the actual fingertip pad faces and palm collision geometry,
with non-overlapping jaws that open under compliant joint loads.
The yellow mailer's opposing film sheets have a 2.25 mm seam gap, clearing the
2 mm self-contact margin. Scaling the gap with its smaller bag height formerly
left only 1.95 mm, causing the weld to fight self-contact and develop motion
several seconds after settling. Its film mass remains 14 g and its initial
underside clearance remains 1 mm.
Its loaded underside uses shallower geometric wrinkles (at most 0.31 mm)
so the pre-shaped corrugations do not buckle against the table after settling.
Density is adjusted to retain the 14 g film mass; the visible face geometry
and the material's fine crease maps are retained.

The Newton adapter also makes edge-edge exclusion lists reciprocal before
capturing CUDA graphs. Newton 1.7's topological filter can treat the same pair
differently in the two query directions because bending adjacency contains
opposite hinge vertices as well as edge endpoints. Its edge-contact solver
evaluates each side separately, so an asymmetric filter can leave a force
without its reaction. Folded film could then start moving even with the belt
and hands stopped. The adapter preserves each exclusion in both directions
(including when `rigid_soft_dat=True` uses the solver-owned self-contact
detector, failing explicitly if a required detector or edge-filtering list is
missing); non-neighbor self-contact and shell/contents contacts remain enabled.
Bending hinges also participate in particle coloring, including both opposite vertices.
The folded-film regression evaluates loaded internal contacts at a common pose
and checks both reciprocal pairs and zero resultant force. Before the repair,
that fixture produced a spurious resultant of about 3.7 N.

CUDA regression tests exercise flat and tilted carton drops, require their
post-impact rebound to stay below 1 cm and 2.5 cm respectively, and check that
a resting lightweight shell/contents pair loses motion energy. A moving/stopped
belt test checks transport distance, height and residual speed. An eight-second
yellow-mailer regression samples the full delayed-instability window, and an
in-process `Carton -> Blue -> Yellow` cross-scene regression checks stability
after preceding rigid/soft worlds and Warp mempool churn. GPU CI runs
`tests/python/test_newton_vbd_provider.py` in a single unfiltered process. Full
motion recordings still need visual review for grasp slip and oscillation.

Validation status (RTX 4070, Newton 1.7.0 / Warp 1.17.0, frozen production
config with `deterministic="none"` and `capture_graph=True`; isolated 8 s and
full 21.0 s LEAP metrics are reported separately):

- **Isolated 8 s unattended yellow mailer (`10 × 8 s` stress matrix across
  isolated processes, same-process rebuilds, 1.2 GiB dirty-VRAM churn, and
  preceding `Carton+Blue` / `Sharpa+Blue` scenes)**: 10/10 passed all hard
  thresholds (worst `peak_ke = 8.68e-9 J` vs `1e-6 J` limit [115× margin],
  worst `sample_max_displacement = 0.3388 mm` vs `1.00 mm` limit [2.95× margin],
  worst `rms_speed = 9.07e-4 m/s` vs `0.01 m/s`, worst `center_drift = 0.0640 mm`
  vs `3.0 mm`, worst `height_variation = 0.0093 mm` vs `2.0 mm`, worst
  `rest_rms = 0.1496 mm` vs `2.0 mm`, worst `max_soft_penetration = 0.0212 mm`
  vs `1.0 mm`, worst `min_tet_volume_ratio = 0.9959 > 0.5`). Two of the ten runs
  (`0.2334 mm` at `t = 1.04 s` and `0.3388 mm` at `t = 1.16 s`) exceeded the
  stricter internal `0.20 mm` (5×) calibration target within the first 160 ms
  after the `t >= 1.0 s` window opened; all original hard thresholds, assets,
  sampling period, and 8 s observation window remain unchanged.
- **Full 21.0 s LEAP headless acceptance**: 13/13 checks passed
  (`accepted=true`), with `conveyor_stability.maximum_sample_vertex_rise =
  3.281 mm <= 5.0 mm`, `maximum_soft_penetration = 0.646 mm <= 1.0 mm`, and
  yellow `maximum_sample_vertex_displacement = 0.2174 mm <= 1.0 mm`.

These checks establish motion stability, not exact energy conservation. VBD
solves an implicit-Euler variational objective, which is not the physical sum
of kinetic, gravitational and elastic energy. Friction and damping dissipate
energy, while hand drives and the moving belt can supply it. The isolated
yellow regression disables those drives and records kinetic energy throughout
eight seconds; after the first second it must stay below 1 microjoule. It does
not account for elastic/contact potential or motor work, so this is a delayed
motion-growth check rather than a complete energy budget.

`NewtonVBDConfig.deterministic` exposes four modes: `"none"` (default
high-speed path with CUDA Graph capture), `"contacts"` (`CollisionPipeline(deterministic=True)`),
`"run_to_run"` (`wp.DeterministicMode.RUN_TO_RUN`), and `"gpu_to_gpu"`
(`wp.DeterministicMode.GPU_TO_GPU`). Exact Newton 1.7 / Warp 1.17 scope limits:
`run_to_run` and `gpu_to_gpu` reject `self_contact=True` combined with
`capture_graph=True` up front to avoid Warp deterministic workspace OOM inside
graph capture; `CollisionPipeline(deterministic=True)` orders rigid contacts
only, while `soft_contacts_sdf` (rigid-soft contacts) and diagnostic peak
kernels remain unsorted GPU atomic reductions. Process-wide Warp deterministic
options (`wp.config.deterministic`, `wp.config.deterministic_max_records`) are
scoped under a module-level `threading.RLock` during provider init, non-graphed
stepping, and reset while keeping captured CUDA Graph replays lock-free;
external callers mutating `wp.config.deterministic` directly outside
`NewtonVBDProvider` are outside that lock boundary. Seven device-side contact
and collision channels accumulate per-episode peaks across solver refreshes
(`capacity_usage()`) so transient overflows cannot hide before `read_state()`.
`reset()` restores both the captured graph's ping-pong initial state pair and
baseline joint drive gains; `close()` releases CUDA graphs and device buffers
idempotently.

Current provider scope is one environment with primitive/mesh rigid shapes,
fixed/prismatic/revolute joints, shells and tetrahedral solids. Unsupported
heightfields, couplings, sensors and kinematic deformables fail explicitly.
Newton 1.7 VBD does not impose exact actuator effort limits: this adapter
limits target slew and the requested PD drive impedance, but the implicit
constraint reaction can exceed that request. `exact_effort_limits` is therefore
false; reported drive efforts are estimates, not force-sensor measurements.

The experimental native SuperDex backend and its legacy entry-point flags have
been removed; use the Newton VBD backend (`--backend newton`) or the opt-in
MuJoCo Warp + libuipc trial below.

## Scene composition and package models

This legacy LEAP scene is a parcel-sorting station with a static manipulation
table, a separate outfeed conveyor, two floating LEAP Hands, three rigid
cartons, two closed-film mailers, and two tetrahedral fill bodies.

The hands are the left and right Carnegie Mellon University LEAP Hand models
from Google DeepMind's MuJoCo Menagerie. Their source MJCF and meshes are
vendored unchanged under `assets/leap_hand`; `SOURCE.md` records the upstream
commit and license. Each hand retains all 16 finger joints. A hidden six-DOF
Cartesian wrist stage follows the demo trajectory without adding a visible
arm.

The scene has no `PhysicsCoupling` nodes or duplicate physics assets. Gobot's
SceneTree and `.jscn` remain the only authoring source. Scene definitions live
in `conveyor_config.py`, motion timing in `conveyor_profile.py`, and parcel
mesh generation in `conveyor_meshes.py`. `build_scene.py` composes and saves
the scene; it attaches the Play script with
`root.set("script", "res://conveyor_packages_play.py")` before saving.

The blue parcel is a 1,820-vertex closed thin shell with separate top and
bottom sheets, a sealed perimeter, asymmetric fullness, and deterministic
wrinkles, with white film and a barcode label. The continuous pillow curvature,
thin heat-sealed border and rounded contents give the parcel volume above and
below its weld. The contents support the shoulders, keeping the seam on the
side of the bag instead of letting a wide empty flange spread across the table.
Its 0.03 kg film surrounds a 0.32 kg soft tetrahedral fill. The yellow pouch
uses a 2,072-vertex shell (0.014 kg) around 0.151 kg of contents. Both fills
use 189 vertices and rounded edges with finite thickness to avoid sliver
tetrahedra at the film seam. Both films use Neo-Hookean membrane behavior and
authored shell bending stiffness.

## MuJoCo Warp + libuipc Grasp Acceptance

An opt-in headless trial reuses the existing two-way coupled provider. It is
separate from the Newton default and currently **does not pass
physical grasp/flip acceptance**. Changing solvers alone does not make the
authored trajectory a successful grasp.

With a CUDA-capable MuJoCo Warp installation and Gobot's native libuipc module:

```bash
uv run --no-sync python examples/conveyor_packages/conveyor_mujoco_ipc.py \
  --report build/benchmarks/conveyor-ipc-acceptance/blue.json
```

The default contact controller requires 3,020 motion ticks plus up to 1,000
extra physics ticks waiting for a confirmed grasp. It stops early on acquisition
timeout or loss of grasp. `--controller open-loop` reproduces the original
3,020-tick trajectory without that safety gate.
It privately selects the blue film/fill, both hands, the worktable and the
stationary outfeed conveyor from this `.jscn`. It retains 2,600 soft nodes and
shell self-contact, adds explicit two-way couplings for all 34 hand collision
links, and uses one-way couplings for the stationary supports. No changes are
saved to the scene. There are no attachments, runtime vertex/pose writes,
conveyor traction, or extra package-driving forces.

`--compile-only` checks scene compilation and fingertip kinematics without
running CUDA. `--steps 2` checks the real GPU integration, but an incomplete
cycle always has `passed=false`. The process exits with code 1 on a physical
acceptance failure, incomplete trial, or solver error; inspect `failed_gates`,
`task_failure` and `error` separately. Compile-only success exits 0 but is not
physical success.

The original SuperDex pose leaves a 20.5 mm nominal gap for that solver's
contact radius. The contact controller aligns the thumb with all three regular
fingers in the air, descends toward a measured crest on the settled upper sheet,
then closes from a 50 mm opening toward a 2.5 mm unloaded gap. Grasp-point
tracking is limited to 50 mm/s and 60 mm total correction. Each hand stops
closing when it carries opposing loads; lifting requires both hands to maintain
at least 0.15 N on every fingertip for 100 ms, with proxy tracking within 1 mm
and fingertip forces below 20 N. Wrist rotation remains zero. These are
candidate joint commands, not a validated grasp; no film vertices are attached.
`--grasp-height-offset` and `--grasp-wait-steps` control acquisition placement
and timeout. `--controller open-loop --pinch-gap 0.0205` tests the original pose.

`--grip-feedback continuous` (default) adds bounded, independently filtered
force feedback for all four fingers after acquisition and throughout carrying.
Short contact loss pauses the trajectory while the fingers keep regulating;
20 ms sustained loss still fails. `--grip-feedback fixed` retains the previous
post-acquisition commands for comparison. The current candidate still loses
the grasp during lift; this is not yet a validated bag-flip controller.

The report includes per-finger reaction vectors, airborne pinch duration,
authored-face orientation, release/settling, proxy displacement bounds,
solver diagnostics, per-phase median/p95 step times, and sampled whole-device
memory use. See [acceptance criteria and results](../../doc/conveyor_ipc_acceptance.md)
for measurement limits and the next physical validation requirements. The
current runner does not validate cartons, multiple environments, or independent
batch resets.
The separate [coupling and 1/2/4/8 contact-stage benchmarks](../../doc/ipc_manipulation_benchmarks.md)
measure diagnostic workloads, not completed grasp throughput.

`--snapshot-dir build/benchmarks/conveyor-ipc-acceptance/states` additionally
saves measured vertices, velocities, hand/proxy transforms, wrenches and joint
positions as compressed NPZ files at the report trace boundaries.

The libuipc SDK must include the velocity-only state-update fix: older builds
discard friction history on every coupled step, even with friction enabled in
the scene. Rebuild/install both the native module and CUDA SDK after updating
the fork; the regression below tests device and host staging with and without
checkpoint rewind.

```bash
uv run --no-sync python -m pytest tests/python/test_conveyor_mujoco_ipc.py -q
GOBOT_RUN_CONVEYOR_IPC_GPU_TEST=1 uv run --no-sync python -m pytest \
  tests/python/test_conveyor_mujoco_ipc.py -q
GOBOT_RUN_LIBUIPC_BATCH_GPU_TEST=1 uv run --no-sync python -m pytest \
  tests/python/test_libuipc_batch_gpu.py -q -k velocity_staging
```
