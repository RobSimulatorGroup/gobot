"""Unified Newton VBD simulation of Gobot rigid and deformable scene data."""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
import inspect
import math
import threading
from typing import Any

import numpy as np

from .. import ProviderCapabilities, ProviderUnavailableError
from ._newton_vbd_model import ModelCompiler

_DETERMINISTIC_MODES = ("none", "contacts", "run_to_run", "gpu_to_gpu")
# Serializes temporary mutations to process-global wp.config.deterministic /
# deterministic_max_records and shared Warp module-option switches across
# NewtonVBDProvider threads. This lock coordinates callers participating in
# this provider protocol only; it cannot isolate arbitrary external Warp calls
# that mutate wp.config or module options directly. Already-captured CUDA
# graphs replayed via wp.capture_launch() retain their compiled ModuleExec
# handles and do not acquire this lock on the microstep hot path.
_WARP_DETERMINISTIC_LOCK = threading.RLock()


@dataclass(frozen=True)
class NewtonVBDConfig:
    device: str = "cuda:0"
    fixed_time_step: float = .002
    substeps: int = 4
    iterations: int = 20
    particle_radius: float = .001
    contact_gap: float = .002
    contact_stiffness: float = 2.e5
    contact_damping: float = 10.
    # Particle contacts act on grams of film and need separate impedance
    # from the rigid bodies. Newton averages these
    # particle material values with shape materials for rigid/soft contacts.
    soft_contact_stiffness: float = 1.e3
    soft_contact_damping: float = .1
    # Optional separate impedance for gram-scale film contacting rigid shapes.
    # None retains Newton's arithmetic mean of particle and shape damping.
    rigid_soft_contact_damping: float | None = None
    # Kelvin strain damping in seconds, scaled by each body's elastic modulus.
    # Unlike mass damping this dissipates deformation, not rigid translation.
    strain_relaxation_time: float = 0.
    soft_friction: float = .85
    belt_friction: float = .92
    joint_limit_stiffness: float = 1.e5
    joint_linear_damping: float = 0.
    joint_angular_damping: float = 0.
    rigid_contact_capacity: int = 16384
    soft_contact_capacity: int = 131072
    body_particle_contact_capacity: int = 32768
    self_contact: bool = True
    capture_graph: bool = True
    rigid_soft_dat: bool = False
    # Appended after existing fields to preserve positional-argument compatibility.
    # Optional separate stiffness for gram-scale film contacting rigid shapes.
    # None retains Newton's arithmetic mean of particle and shape stiffness.
    rigid_soft_contact_stiffness: float | None = None
    # Explicit determinism policy (never inherits global wp.config.deterministic):
    # - "none": fast default path (CollisionPipeline deterministic=False, SolverVBD NOT_GUARANTEED).
    # - "contacts": deterministic rigid contact sorting only; safe with CUDA graphs + self-contact.
    # - "run_to_run": deterministic contact pipeline + SolverVBD / provider kernels RUN_TO_RUN.
    # - "gpu_to_gpu": deterministic contact pipeline + SolverVBD / provider kernels GPU_TO_GPU.
    # Scope boundary (Newton 1.7 / Warp 1.17): rigid contacts, moving-belt rigid traction, and
    # thin-shell self-contact are repeatable under run_to_run/gpu_to_gpu; Newton's soft_contacts_sdf
    # does not sort emitted body-particle contact slots, so multi-contact rigid-soft stick-slip
    # can still exhibit floating-point summation-order drift across runs.
    deterministic: str = "none"
    # Optional separate Kelvin relaxation times (seconds) for cloth in-plane membrane
    # stretch/shear (tri_kd) and out-of-plane dihedral bending (edge_kd).
    # None inherits strain_relaxation_time for backward compatibility.
    membrane_strain_relaxation_time: float | None = None
    bending_relaxation_time: float | None = None

    def __post_init__(self):
        for name in ("fixed_time_step", "particle_radius", "contact_gap", "contact_stiffness", "soft_contact_stiffness", "joint_limit_stiffness"):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("contact_damping", "soft_contact_damping", "strain_relaxation_time", "soft_friction", "belt_friction",
                     "joint_linear_damping", "joint_angular_damping"):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.rigid_soft_contact_damping is not None and (
                isinstance(self.rigid_soft_contact_damping, bool)
                or not math.isfinite(self.rigid_soft_contact_damping)
                or self.rigid_soft_contact_damping < 0):
            raise ValueError("rigid_soft_contact_damping must be finite and nonnegative")
        if self.rigid_soft_contact_stiffness is not None and (
                isinstance(self.rigid_soft_contact_stiffness, bool)
                or not math.isfinite(self.rigid_soft_contact_stiffness)
                or self.rigid_soft_contact_stiffness <= 0):
            raise ValueError("rigid_soft_contact_stiffness must be finite and positive")
        for name in ("membrane_strain_relaxation_time", "bending_relaxation_time"):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or not math.isfinite(value) or value < 0):
                raise ValueError(f"{name} must be finite and nonnegative")
        for name in ("substeps", "iterations", "rigid_contact_capacity", "soft_contact_capacity", "body_particle_contact_capacity"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(self.deterministic, str) or self.deterministic not in _DETERMINISTIC_MODES:
            raise ValueError(f"deterministic must be one of {_DETERMINISTIC_MODES}")
        if self.deterministic in ("run_to_run", "gpu_to_gpu") and self.self_contact and self.capture_graph:
            raise ValueError(
                "deterministic='run_to_run' or 'gpu_to_gpu' with self_contact=True and capture_graph=True "
                "is unsupported due to Warp CUDA graph deterministic self-contact workspace growth; "
                "set capture_graph=False or deterministic='contacts'"
            )


class NewtonVBDProvider:
    """One worker-owned Newton world, with Gobot names and SI units at its boundary.

    The snapshot is an owned copy from AppContext.compile_physics_scene_snapshot().
    Presentation copies are explicit; simulation never reads or mutates scene nodes.
    """
    num_envs = 1

    def __init__(self, snapshot: dict[str, Any], *, config: NewtonVBDConfig | None = None):
        self.config = config or NewtonVBDConfig()
        if snapshot.get("schema_version") != 1:
            raise ValueError("unsupported physics snapshot schema")
        self.snapshot = deepcopy(snapshot)
        self.fixed_time_step = self.config.fixed_time_step
        self.session_substeps = self.config.substeps
        self.tick = 0
        self.microsteps = 0
        self.closed = False
        try:
            import newton
            import warp as wp
            from . import _newton_vbd_kernels as kernels
        except (ImportError, AttributeError) as exc:
            raise ProviderUnavailableError("Newton VBD requires Newton 1.6 with full-surface soft contacts") from exc
        wp.init()
        if self.config.device.startswith("cuda") and not wp.is_cuda_available():
            raise ProviderUnavailableError("Newton VBD requested CUDA but no CUDA device is available")
        self.wp, self.newton, self.kernels = wp, newton, kernels
        from .warp_cache import prepare_warp_kernel_cache
        prepare_warp_kernel_cache(wp)
        pipeline_deterministic = self.config.deterministic != "none"
        has_det_enum = hasattr(wp, "DeterministicMode")
        if self.config.deterministic in ("run_to_run", "gpu_to_gpu"):
            if not has_det_enum:
                raise ProviderUnavailableError("deterministic solver modes require Warp with wp.DeterministicMode")
            self._solver_deterministic = (
                wp.DeterministicMode.RUN_TO_RUN
                if self.config.deterministic == "run_to_run"
                else wp.DeterministicMode.GPU_TO_GPU
            )
        else:
            self._solver_deterministic = wp.DeterministicMode.NOT_GUARANTEED if has_det_enum else None
        solver_params = inspect.signature(newton.solvers.SolverVBD).parameters
        if self.config.deterministic in ("run_to_run", "gpu_to_gpu") and "deterministic" not in solver_params:
            raise ProviderUnavailableError("deterministic solver modes require Newton 1.7 or newer")
        with self._scoped_deterministic(), wp.ScopedDevice(self.config.device):
            self.compiler = ModelCompiler(self.snapshot, self.config, newton, wp)
            self.model = self.compiler.compile()
            pipeline_options = {}
            if "deterministic" in inspect.signature(newton.CollisionPipeline).parameters:
                pipeline_options["deterministic"] = pipeline_deterministic
            elif pipeline_deterministic:
                raise ProviderUnavailableError("deterministic contact sorting requires Newton 1.7 or newer")
            self.pipeline = newton.CollisionPipeline(self.model, broad_phase="sap",
                    rigid_contact_max=self.config.rigid_contact_capacity,
                    soft_contact_max=self.config.soft_contact_capacity,
                    soft_contact_gap=self.config.contact_gap,
                    enable_rigid_soft_full_surface_contact=True,
                    **pipeline_options)
            self.compiler.filter_contacts(self.pipeline)
            self.contacts = None if self.config.rigid_soft_dat else self.pipeline.contacts()
            # Device-side peak and overflow accumulators updated on every refresh/microstep
            # inside CUDA graphs so transient overflows between read_state() calls are caught.
            # Slots: [0]=rigid_contacts, [1]=soft_contacts, [2]=body_body_max, [3]=body_particle_max.
            self.peak_contact_counts = wp.zeros(4, dtype=int)
            # Slots: [0]=vertex_colliding_triangles, [1]=triangle_colliding_vertices, [2]=edge_colliding_edges.
            self.peak_self_contact_counts = wp.zeros(3, dtype=int)
            self.self_contact_overflow = wp.zeros(3, dtype=int)
            vf, ee = self.compiler.self_contact_filters() if self.config.self_contact else ({}, {})
            solver_options = {}
            if self.config.rigid_soft_dat:
                if "rigid_soft_enable_dat" not in solver_params:
                    raise ProviderUnavailableError("rigid_soft_dat requires Newton 1.7 or newer")
                solver_options.update(collision_pipeline=self.pipeline, rigid_soft_enable_dat=True,
                                      rigid_soft_contact_use_log_barrier=True)
            if self._solver_deterministic is not None and "deterministic" in solver_params:
                solver_options["deterministic"] = self._solver_deterministic
            solver_type = newton.solvers.SolverVBD
            owner = self
            override_ke = 1 if self.config.rigid_soft_contact_stiffness is not None else 0
            rigid_soft_stiffness = float(self.config.rigid_soft_contact_stiffness or 0.0)
            override_kd = 1 if self.config.rigid_soft_contact_damping is not None else 0
            rigid_soft_damping = float(self.config.rigid_soft_contact_damping or 0.0)

            class SurfaceContactVBD(solver_type):
                # Keep Newton-specific contact material, surface-velocity, and
                # per-refresh capacity tracking below the provider boundary, inside captured steps.
                def _refresh_rigid_contact_state(self, contacts, refresh, *, restore_history=False):
                    super()._refresh_rigid_contact_state(contacts, refresh, restore_history=restore_history)
                    if owner.peak_contact_counts is not None and contacts is not None:
                        wp.launch(kernels.track_scalar_peak, 1,
                                  [contacts.rigid_contact_count, owner.peak_contact_counts, 0], device=self.device)
                        if self._integrates_rigid_bodies and self.model.body_count:
                            if getattr(self, "body_body_contact_overflow_max", None) is not None:
                                wp.launch(kernels.track_scalar_peak, 1,
                                          [self.body_body_contact_overflow_max, owner.peak_contact_counts, 2],
                                          device=self.device)
                            if getattr(self, "body_body_contact_counts", None) is not None:
                                wp.launch(kernels.track_array_peak, self.model.body_count,
                                          [self.body_body_contact_counts, owner.peak_contact_counts, 2],
                                          device=self.device)

                def _refresh_body_particle_contact_state(self, contacts, refresh):
                    did_refresh = bool(
                        self.model.particle_count
                        and contacts is not None
                        and contacts.soft_contact_max
                        and (
                            refresh
                            or self.body_particle_contact_penalty_k.shape[0] < contacts.soft_contact_max
                            or not self._particle_contact_adjacency_initialized
                        )
                    )
                    super()._refresh_body_particle_contact_state(contacts, refresh)
                    if self.model.particle_count and contacts is not None and contacts.soft_contact_max:
                        if did_refresh and (override_ke or override_kd):
                            wp.launch(kernels.set_rigid_soft_material, contacts.soft_contact_max,
                                      [contacts.soft_contact_count,
                                       self.body_particle_contact_penalty_k,
                                       self.body_particle_contact_material_ke,
                                       self.body_particle_contact_material_kd,
                                       override_ke, rigid_soft_stiffness,
                                       override_kd, rigid_soft_damping], device=self.device)
                        wp.launch(kernels.set_soft_surface_velocity, contacts.soft_contact_max,
                                  [contacts.soft_contact_count, contacts.soft_contact_shape, owner.surface_active,
                                   owner.surface_velocity, self.model.shape_body, owner.state.body_q,
                                   contacts.soft_contact_normal, contacts.soft_contact_body_vel,
                                   self.body_particle_contact_material_mu, owner.config.belt_friction], device=self.device)
                        if owner.peak_contact_counts is not None:
                            wp.launch(kernels.track_scalar_peak, 1,
                                      [contacts.soft_contact_count, owner.peak_contact_counts, 1], device=self.device)
                            if self._integrates_rigid_bodies and self.model.body_count:
                                if getattr(self, "body_particle_contact_overflow_max", None) is not None:
                                    wp.launch(kernels.track_scalar_peak, 1,
                                              [self.body_particle_contact_overflow_max, owner.peak_contact_counts, 3],
                                              device=self.device)
                                if getattr(self, "body_particle_contact_counts", None) is not None:
                                    wp.launch(kernels.track_array_peak, self.model.body_count,
                                              [self.body_particle_contact_counts, owner.peak_contact_counts, 3],
                                              device=self.device)

                def _collision_detection_penetration_free(self, current_state, *, reset_reference=True):
                    super()._collision_detection_penetration_free(current_state, reset_reference=reset_reference)
                    owner._record_self_contact_peaks()

            solver_type = SurfaceContactVBD
            self.solver = solver_type(self.model,
                    iterations=self.config.iterations, rigid_compliant_alm=True,
                    rigid_joint_linear_kd=self.config.joint_linear_damping,
                    rigid_joint_angular_kd=self.config.joint_angular_damping,
                    particle_enable_self_contact=bool(self.model.particle_count and self.config.self_contact),
                    particle_self_contact_margin=2 * self.config.particle_radius,
                    particle_self_contact_gap=self.config.contact_gap,
                    particle_external_vertex_contact_filtering_map=vf,
                    particle_external_edge_contact_filtering_map=ee,
                    rigid_body_contact_buffer_size=512,
                    rigid_body_particle_contact_buffer_size=self.config.body_particle_contact_capacity,
                    particle_vertex_contact_buffer_size=64, particle_edge_contact_buffer_size=128,
                    **solver_options)
            if self._solver_deterministic is not None and hasattr(self.solver, "_set_module_options"):
                self.solver._set_module_options(
                    {"deterministic": self._solver_deterministic, "deterministic_max_records": 0},
                    module=kernels,
                )
            if self.config.rigid_soft_dat:
                self.contacts = self.solver.contacts
            if self.solver.particle_enable_self_contact:
                self.compiler.finalize_self_contact_filters(self._self_contact_detector())
            self.state = self.model.state()
            self.next_state = self.model.state()
            # Record graph-0 (state_in, state_out) before any warmup/capture swap so
            # reset() always restores exact ping-pong parity regardless of odd microsteps.
            self._initial_states = (self.state, self.next_state)
            self.control = self.model.control()
            self.body_previous = (wp.clone(self.model.body_q) if self.model.body_count
                                  else wp.empty(0, dtype=wp.transform))
            m, capacity = self.model, self.config.soft_contact_capacity
            self.contact_force = wp.zeros(capacity, dtype=wp.vec3)
            self.contact_position = wp.zeros(capacity, dtype=wp.vec3)
            self.nodal_force = wp.zeros(m.particle_count, dtype=wp.vec3)
            self.minimum_tet_volume = wp.ones(1, dtype=float)
            self.maximum_soft_penetration = wp.zeros(1, dtype=float)
            self.soft_drive = wp.zeros(m.particle_count, dtype=wp.vec3)
            self.particle_external = wp.zeros(m.particle_count, dtype=wp.vec3)
            self.body_external = wp.zeros(m.body_count, dtype=wp.spatial_vector)
            self.body_drive = wp.zeros(m.body_count, dtype=wp.spatial_vector)
            self.surface_velocity = wp.zeros(m.shape_count, dtype=wp.vec3)
            self.surface_active = wp.zeros(m.shape_count, dtype=int)
            damping = [body["damping"] for body in self.compiler.soft_bodies
                       for _ in range(body["element_count"])]
            self.damping = wp.array(damping, dtype=float)
            self._targets = (self.control.joint_target_q.numpy() if self.control.joint_target_q is not None
                             else np.empty(0, dtype=np.float32))
            self.requested_targets = (wp.clone(self.control.joint_target_q) if self.control.joint_target_q is not None
                                      else wp.empty(0, dtype=float))
            joints = list(self.compiler.joints.values())
            self.joint_q_indices = wp.array([j["q"] for j in joints], dtype=int)
            self.joint_dofs = wp.array([j["dof"] for j in joints], dtype=int)
            self.joint_kinds = wp.array([j["type"] for j in joints], dtype=int)
            self.joint_gains = wp.array([(j["drive_stiffness"] if j["drive_mode"] == 2 else 0.,
                                         j["drive_damping"] if j["drive_mode"] == 2 else j["damping"],
                                         j["effective_mass"]) for j in joints], dtype=wp.vec3)
            limits = []
            for joint in joints:
                maximum = joint["effort_limit"] if joint["effort_limit"] > 0 else 1.e20
                lower, upper = -maximum, maximum
                if joint["force_lower_limit"] < joint["force_upper_limit"]:
                    lower, upper = max(lower, joint["force_lower_limit"]), min(upper, joint["force_upper_limit"])
                limits.append((lower, upper, joint["velocity_limit"]))
            self.joint_limits = wp.array(limits, dtype=wp.vec3)
            self.limited_targets = wp.zeros(len(joints), dtype=float)
            self.rigid_contact_output = None
            self.graphs = []
            self.graph_states = []
            self.reset()
            if self.config.capture_graph and self.model.device.is_cuda:
                # Warm lazy SDK allocations before capture; keep the two ping-pong graphs
                # explicit so published state always points at the last completed solve.
                self._simulate(self.fixed_time_step / self.session_substeps)
                wp.synchronize_device(self.model.device)
                self.reset()
                for _ in range(2):
                    with wp.ScopedCapture(device=self.model.device) as capture:
                        self._simulate(self.fixed_time_step / self.session_substeps)
                    self.graphs.append(capture.graph)
                    self.graph_states.append((self.state, self.next_state))
                self.reset()
        self.capabilities = ProviderCapabilities(name="NewtonVBD", device=str(self.model.device),
                device_native=self.model.device.is_cuda, graph_capture=bool(self.graphs), masked_reset=False,
                fixed_capacity=True, solver_substeps=True, exact_contact_wrench=False)
        self.capacities = {"rigid_contacts": self.config.rigid_contact_capacity,
                           "soft_contacts": self.config.soft_contact_capacity}
        self.graph_captured = bool(self.graphs)
        self.exact_effort_limits = False

    def _require_open(self):
        if self.closed:
            raise RuntimeError("Newton VBD provider is closed")

    @contextmanager
    def _scoped_deterministic(self):
        """Serialize Warp global determinism config and shared module-option switches.

        Explicit ``SolverVBD(deterministic=...)`` and ``_set_module_options()`` do not
        cover Newton's lazy ``module="unique"`` kernels (which snapshot
        ``wp.config.deterministic`` and ``deterministic_max_records`` on creation), and
        ``SolverBase._apply_module_options()`` mutates process-shared Warp module
        options without internal locking.

        This reentrant module-level lock serializes save/modify/use/restore across
        ``NewtonVBDProvider`` threads while leaving already-captured
        ``wp.capture_launch()`` replays lock-free. It coordinates callers following
        this lock protocol only and cannot isolate arbitrary external Warp calls.
        """
        wp = self.wp
        mode = self._solver_deterministic
        with _WARP_DETERMINISTIC_LOCK:
            if mode is None or not hasattr(wp.config, "deterministic"):
                yield
                return
            saved_mode = wp.config.deterministic
            has_max_records = hasattr(wp.config, "deterministic_max_records")
            saved_max_records = wp.config.deterministic_max_records if has_max_records else None
            try:
                wp.config.deterministic = mode
                if has_max_records:
                    wp.config.deterministic_max_records = 0
                yield
            finally:
                wp.config.deterministic = saved_mode
                if has_max_records:
                    wp.config.deterministic_max_records = saved_max_records

    def _self_contact_detector(self):
        if not self.solver.particle_enable_self_contact:
            return None
        if self.config.rigid_soft_dat:
            detector = getattr(self.pipeline, "_soft_self_contact_detector", None)
        else:
            detector = getattr(self.solver, "trimesh_collision_detector", None)
        if detector is None:
            raise RuntimeError("Newton VBD self-contact is enabled without a tri-mesh collision detector")
        return detector

    def _self_contact_info(self):
        if not self.solver.particle_enable_self_contact:
            return None
        if self.config.rigid_soft_dat:
            info = getattr(self.contacts, "soft_self_contact_data", None)
            if info is None:
                info = getattr(self._self_contact_detector(), "collision_info", None)
        else:
            info = getattr(self._self_contact_detector(), "collision_info", None)
        if info is None:
            raise RuntimeError("Newton VBD self-contact is enabled without collision_info storage")
        return info

    def _record_self_contact_peaks(self):
        if self.peak_self_contact_counts is None or not self.solver.particle_enable_self_contact:
            return
        info = self._self_contact_info()
        wp, k, dev = self.wp, self.kernels, self.model.device
        for slot, kind in ((0, "vertex_colliding_triangles"),
                           (1, "triangle_colliding_vertices"),
                           (2, "edge_colliding_edges")):
            counts = getattr(info, kind + "_count", None)
            caps = getattr(info, kind + "_buffer_sizes", None)
            if counts is not None and caps is not None and counts.size > 0:
                wp.launch(k.track_self_contact_peaks, counts.size,
                          [counts, caps, self.peak_self_contact_counts, self.self_contact_overflow, slot],
                          device=dev)

    def set_joint_position_targets(self, robot_name, joint_names, values):
        self._require_open()
        values = np.asarray(values, dtype=np.float64).reshape(-1)
        if len(values) != len(joint_names) or not np.isfinite(values).all():
            raise ValueError("joint targets must match named joints and be finite")
        resolved = [self.compiler.joints[(robot_name, name)] for name in joint_names]
        for joint, target in zip(resolved, values, strict=True):
            if joint["type"] != 2:
                target = np.clip(target, joint["lower_limit"], joint["upper_limit"])
            self._targets[joint["dof"]] = target - joint["offset"]
        self.requested_targets.assign(self._targets)

    def set_surface_velocity(self, robot_name, link_name, velocity):
        self._require_open()
        value = np.asarray(velocity, dtype=np.float32)
        if value.shape != (3,) or not np.isfinite(value).all():
            raise ValueError("surface velocity must be a finite world-space vector")
        ids = [i for i, (_, names) in enumerate(self.compiler.shapes) if names == (robot_name, link_name)]
        if not ids:
            raise KeyError((robot_name, link_name))
        velocities = self.surface_velocity.numpy()
        velocities[ids] = value
        self.surface_velocity.assign(velocities)
        active = self.surface_active.numpy()
        active[ids] = 1
        self.surface_active.assign(active)

    def _simulate(self, dt):
        wp, k, m, c, s = self.wp, self.kernels, self.model, self.contacts, self.solver
        with self._scoped_deterministic():
            if hasattr(s, "_apply_module_options"):
                s._apply_module_options()
            self.state.clear_forces()
            if self.compiler.joints:
                self.newton.eval_ik(m, self.state, self.state.joint_q, self.state.joint_qd)
                wp.launch(k.joint_drive_targets, len(self.compiler.joints),
                        [dt, self.joint_q_indices, self.joint_dofs, self.joint_kinds, self.joint_gains, self.joint_limits,
                         self.state.joint_q, self.state.joint_qd, self.requested_targets,
                         self.limited_targets, self.control.joint_target_q, m.joint_target_ke, m.joint_target_kd], device=m.device)
            if m.body_count:
                wp.launch(k.copy_body_forces, m.body_count,
                          [self.body_drive, self.body_external, self.state.body_f], device=m.device)
                wp.copy(self.body_previous, self.state.body_q)
            if m.particle_count:
                wp.launch(k.soft_external_forces, m.particle_count,
                        [self.state.particle_qd, m.particle_mass, self.damping,
                         self.particle_external, self.state.particle_f], device=m.device)
            if not self.config.rigid_soft_dat:
                self.pipeline.collide(self.state, c)
            s.step(self.state, self.next_state, self.control, None if self.config.rigid_soft_dat else c, dt)
            self.state, self.next_state = self.next_state, self.state
            if m.tet_count:
                wp.launch(k.track_tet_volume, m.tet_count,
                          [self.state.particle_q, m.tet_indices, m.tet_poses, self.minimum_tet_volume], device=m.device)
            self.nodal_force.zero_()
            self.soft_drive.zero_()
            self.body_drive.zero_()
            if m.particle_count and m.shape_count:
                wp.launch(k.soft_contact_forces, self.config.soft_contact_capacity,
                        [dt, c.soft_contact_count, c.soft_contact_indices, c.soft_contact_barycentric,
                         c.soft_contact_shape, c.soft_contact_body_pos, c.soft_contact_body_vel, c.soft_contact_normal,
                         self.state.particle_q, s.particle_q_prev, m.particle_radius,
                         self.state.body_q, self.body_previous, self.state.body_qd, m.body_com, m.shape_body,
                         m.shape_margin, s.body_particle_contact_penalty_k, s.body_particle_contact_material_kd,
                         s.body_particle_contact_material_mu, float(s.friction_epsilon), self.config.rigid_soft_dat,
                         self.contact_force, self.nodal_force, self.contact_position,
                         self.maximum_soft_penetration], device=m.device)
                wp.launch(k.soft_belt_traction, self.config.soft_contact_capacity,
                        [c.soft_contact_count, c.soft_contact_indices, c.soft_contact_barycentric, c.soft_contact_shape,
                         c.soft_contact_normal, self.contact_force, self.surface_active, self.soft_drive], device=m.device)
            if m.body_count:
                self.rigid_contact_output = s.collect_rigid_contact_forces(self.state.body_q, self.body_previous, c, dt)
                b0, b1, p0, p1, force, count = self.rigid_contact_output
                wp.launch(k.rigid_belt_load, self.config.rigid_contact_capacity,
                        [dt, count, c.rigid_contact_shape0, c.rigid_contact_shape1, b0, b1, p0, p1,
                         c.rigid_contact_normal, force, self.surface_velocity, self.surface_active, self.state.body_q,
                         self.state.body_qd, m.body_com, m.body_mass, self.config.belt_friction,
                         self.body_drive], device=m.device)
            if self.peak_contact_counts is not None:
                wp.launch(k.track_scalar_peak, 1, [c.rigid_contact_count, self.peak_contact_counts, 0], device=m.device)
                wp.launch(k.track_scalar_peak, 1, [c.soft_contact_count, self.peak_contact_counts, 1], device=m.device)
            if s.particle_enable_self_contact:
                self._record_self_contact_peaks()

    def advance_microstep(self, dt, actions=None):
        from ..._core import SimulationMicrostepResult
        self._require_open()
        expected = self.fixed_time_step / self.session_substeps
        if not math.isclose(dt, expected, rel_tol=1e-6):
            raise ValueError("Newton VBD microstep differs from its fixed-step configuration")
        if actions is not None:
            raise ValueError("use named joint targets for Newton VBD actions")
        if self.graphs:
            index = self.microsteps % 2
            self.wp.capture_launch(self.graphs[index])
            self.state, self.next_state = self.graph_states[index]
        else:
            self._simulate(dt)
        self.microsteps += 1
        self.tick = self.microsteps // self.session_substeps
        result = SimulationMicrostepResult()
        result.completed, result.advanced_time = True, dt
        return [result]

    def step(self, actions=None, *, nsteps=1):
        self._require_open()
        if not isinstance(nsteps, int) or isinstance(nsteps, bool) or nsteps <= 0:
            raise ValueError("nsteps must be a positive integer")
        for _ in range(nsteps * self.session_substeps):
            self.advance_microstep(self.fixed_time_step / self.session_substeps, actions)

    def reset(self, reset_mask=None, **state):
        self._require_open()
        if state:
            raise ValueError("Newton VBD reset restores the authored snapshot")
        if reset_mask is not None and not bool(np.asarray(reset_mask).reshape(-1)[0]):
            return
        wp = self.wp
        # Restore graph-0 (state_in, state_out) parity before resetting both states so
        # subsequent microstep 0 always reads from self.state and writes to self.next_state.
        self.state, self.next_state = self._initial_states
        with self._scoped_deterministic():
            if hasattr(self.solver, "_apply_module_options"):
                self.solver._apply_module_options()
            self.solver.reset(self.state)
            self.solver.reset(self.next_state)
            if hasattr(self.pipeline, "reset_contact_matching"):
                self.pipeline.reset_contact_matching()
            if self.solver.particle_enable_self_contact and self.model.tri_count > 0:
                self.solver.rebuild_bvh(self.state)
            self.microsteps = self.tick = 0
            self._targets.fill(0.)
            if self.control.joint_target_q is not None:
                self.requested_targets.assign(self._targets)
                self.control.joint_target_q.zero_()
                self.control.joint_target_qd.zero_()
                self.control.joint_f.zero_()
            self.limited_targets.zero_()
            if self.compiler.joints:
                wp.launch(self.kernels.restore_joint_drive_gains, len(self.compiler.joints),
                          [self.joint_dofs, self.joint_gains, self.model.joint_target_ke, self.model.joint_target_kd],
                          device=self.model.device)
            for value in (self.nodal_force, self.soft_drive,
                          self.particle_external, self.body_external, self.body_drive, self.surface_velocity, self.surface_active,
                          self.contact_force, self.contact_position,
                          self.peak_contact_counts, self.peak_self_contact_counts, self.self_contact_overflow):
                value.zero_()
            for attr in ("body_body_contact_counts", "body_body_contact_overflow_max",
                         "body_particle_contact_counts", "body_particle_contact_overflow_max"):
                arr = getattr(self.solver, attr, None)
                if arr is not None:
                    arr.zero_()
            if self.solver.particle_enable_self_contact:
                info = self._self_contact_info()
                for kind in ("vertex_colliding_triangles", "triangle_colliding_vertices", "edge_colliding_edges"):
                    counts = getattr(info, kind + "_count", None)
                    if counts is not None:
                        counts.zero_()
            self.contacts.soft_contact_count.zero_()
            self.contacts.rigid_contact_count.zero_()
            self.minimum_tet_volume.fill_(1.)
            self.maximum_soft_penetration.zero_()
            if self.model.body_count:
                wp.copy(self.body_previous, self.model.body_q)
            self.rigid_contact_output = None

    def snapshot_arrays(self, fields, environments):
        self._require_open()
        environments = tuple(environments)
        if environments != (0,):
            raise ValueError("Newton VBD currently exports environment 0 only")
        requested = set(fields)
        output = {}
        poses = None
        for robot in self.snapshot["robots"]:
            key = f"robot.{robot['name']}.link_pose"
            if key in requested:
                if poses is None:
                    poses = self.state.body_q.numpy()
                ids = [self.compiler.links[(robot["name"], link["name"])] for link in robot["links"]]
                output[key] = poses[ids][None].copy()
        if "deformable.local_vertices" in requested:
            world = self.state.particle_q.numpy() if self.model.particle_count else np.empty((0, 3))
            bodies = self.compiler.soft_bodies
            width = max((b["element_count"] for b in bodies), default=0)
            local = np.zeros((1, len(bodies), width, 3), dtype=np.float64)
            for i, body in enumerate(bodies):
                start, count = body["element_offset"], body["element_count"]
                inverse = body["inverse_transform"]
                local[0, i, :count] = world[start:start + count] @ inverse[:3, :3].T + inverse[:3, 3]
            output["deformable.local_vertices"] = local
        unknown = requested - output.keys()
        if unknown:
            raise KeyError(f"unknown Newton VBD snapshot fields: {sorted(unknown)}")
        if any(not np.isfinite(value).all() for value in output.values()):
            raise RuntimeError("Newton VBD produced non-finite simulation state; reset required")
        self._check_capacity()
        if float(self.minimum_tet_volume.numpy()[0]) <= 0:
            raise RuntimeError("Newton VBD tetrahedron inversion; reset required")
        return output

    def capacity_usage(self) -> dict[str, dict[str, int | bool]]:
        """Return current and since-reset peak contact buffer usage and overflow flags."""
        self._require_open()
        peaks = self.peak_contact_counts.numpy()
        cur_rigid = int(self.contacts.rigid_contact_count.numpy()[0])
        peak_rigid = max(cur_rigid, int(peaks[0]))
        cur_soft = int(self.contacts.soft_contact_count.numpy()[0])
        peak_soft = max(cur_soft, int(peaks[1]))

        bb_cap = int(getattr(self.solver, "body_body_contact_buffer_pre_alloc", 0)) if self.model.body_count else 0
        cur_bb = 0
        if bb_cap > 0:
            bb_counts = getattr(self.solver, "body_body_contact_counts", None)
            bb_ovf = getattr(self.solver, "body_body_contact_overflow_max", None)
            if bb_counts is not None and bb_counts.size:
                cur_bb = max(cur_bb, int(bb_counts.numpy().max()))
            if bb_ovf is not None:
                cur_bb = max(cur_bb, int(bb_ovf.numpy()[0]))
        peak_bb = max(cur_bb, int(peaks[2])) if bb_cap > 0 else 0

        bp_cap = self.config.body_particle_contact_capacity if (self.model.body_count and self.model.particle_count) else 0
        cur_bp = 0
        if bp_cap > 0:
            bp_counts = getattr(self.solver, "body_particle_contact_counts", None)
            bp_ovf = getattr(self.solver, "body_particle_contact_overflow_max", None)
            if bp_counts is not None and bp_counts.size:
                cur_bp = max(cur_bp, int(bp_counts.numpy().max()))
            if bp_ovf is not None:
                cur_bp = max(cur_bp, int(bp_ovf.numpy()[0]))
        peak_bp = max(cur_bp, int(peaks[3])) if bp_cap > 0 else 0

        usage: dict[str, dict[str, int | bool]] = {
            "rigid_contacts": {
                "current": cur_rigid,
                "peak": peak_rigid,
                "capacity": self.config.rigid_contact_capacity,
                "overflowed": peak_rigid >= self.config.rigid_contact_capacity,
            },
            "soft_contacts": {
                "current": cur_soft,
                "peak": peak_soft,
                "capacity": self.config.soft_contact_capacity,
                "overflowed": peak_soft >= self.config.soft_contact_capacity,
            },
            "body_body_contacts": {
                "current_max": cur_bb,
                "peak_max": peak_bb,
                "capacity": bb_cap,
                "overflowed": bb_cap > 0 and peak_bb > bb_cap,
            },
            "body_particle_contacts": {
                "current_max": cur_bp,
                "peak_max": peak_bp,
                "capacity": bp_cap,
                "overflowed": bp_cap > 0 and peak_bp > bp_cap,
            },
        }

        self_peaks = self.peak_self_contact_counts.numpy()
        self_ovf = self.self_contact_overflow.numpy()
        info = self._self_contact_info() if self.solver.particle_enable_self_contact else None
        for slot, kind in ((0, "vertex_colliding_triangles"),
                           (1, "triangle_colliding_vertices"),
                           (2, "edge_colliding_edges")):
            counts_arr = getattr(info, kind + "_count", None) if info is not None else None
            caps_arr = getattr(info, kind + "_buffer_sizes", None) if info is not None else None
            if counts_arr is None or caps_arr is None or counts_arr.size == 0:
                usage[kind] = {"current_max": 0, "peak_max": 0, "capacity": 0, "overflowed": False}
                continue
            counts_np = counts_arr.numpy()
            caps_np = caps_arr.numpy()
            cur_max = int(counts_np.max())
            peak_max = max(cur_max, int(self_peaks[slot]))
            cap_max = int(caps_np.max())
            overflowed = bool(int(self_ovf[slot]) > 0 or np.any(counts_np > caps_np))
            usage[kind] = {
                "current_max": cur_max,
                "peak_max": peak_max,
                "capacity": cap_max,
                "overflowed": overflowed,
            }
        return usage

    def _check_capacity(self):
        peaks = self.peak_contact_counts.numpy()
        cur_soft = int(self.contacts.soft_contact_count.numpy()[0])
        if max(cur_soft, int(peaks[1])) >= self.config.soft_contact_capacity:
            raise RuntimeError(
                f"Newton VBD soft contact capacity exhausted ({self.config.soft_contact_capacity}); increase capacity"
            )
        cur_rigid = int(self.contacts.rigid_contact_count.numpy()[0])
        if max(cur_rigid, int(peaks[0])) >= self.config.rigid_contact_capacity:
            raise RuntimeError(
                f"Newton VBD rigid contact capacity exhausted ({self.config.rigid_contact_capacity}); increase capacity"
            )
        if self.model.body_count:
            bb_cap = int(getattr(self.solver, "body_body_contact_buffer_pre_alloc", 0))
            if bb_cap > 0:
                bb_ovf = getattr(self.solver, "body_body_contact_overflow_max", None)
                bb_counts = getattr(self.solver, "body_body_contact_counts", None)
                cur_bb = max(
                    int(bb_ovf.numpy()[0]) if bb_ovf is not None else 0,
                    int(bb_counts.numpy().max()) if (bb_counts is not None and bb_counts.size) else 0,
                )
                if max(cur_bb, int(peaks[2])) > bb_cap:
                    raise RuntimeError("Newton VBD per-body rigid contact capacity exhausted")
        if self.model.body_count and self.model.particle_count:
            bp_ovf = getattr(self.solver, "body_particle_contact_overflow_max", None)
            bp_counts = getattr(self.solver, "body_particle_contact_counts", None)
            cur_bp = max(
                int(bp_ovf.numpy()[0]) if bp_ovf is not None else 0,
                int(bp_counts.numpy().max()) if (bp_counts is not None and bp_counts.size) else 0,
            )
            if max(cur_bp, int(peaks[3])) > self.config.body_particle_contact_capacity:
                raise RuntimeError(
                    "Newton VBD per-body soft contact capacity exhausted; increase body_particle_contact_capacity"
                )
        if self.solver.particle_enable_self_contact:
            self_ovf = self.self_contact_overflow.numpy()
            info = self._self_contact_info()
            for slot, kind in ((0, "vertex_colliding_triangles"),
                               (1, "triangle_colliding_vertices"),
                               (2, "edge_colliding_edges")):
                if int(self_ovf[slot]) > 0:
                    raise RuntimeError(f"Newton VBD {kind} capacity exhausted; rebuild with larger self-contact buffers")
                counts = getattr(info, kind + "_count", None)
                caps = getattr(info, kind + "_buffer_sizes", None)
                if counts is None or caps is None:
                    continue  # This SDK solve path does not allocate the inverse adjacency.
                if counts.size > 0 and np.any(counts.numpy() > caps.numpy()):
                    raise RuntimeError(f"Newton VBD {kind} capacity exhausted; rebuild with larger self-contact buffers")

    @property
    def scene_fields(self):
        return tuple(f"robot.{robot['name']}.link_pose" for robot in self.snapshot["robots"]) + ("deformable.local_vertices",)

    def read_state(self):
        """Explicit CPU copy for diagnostics, in world meters, seconds and newtons.

        Soft ``drive_forces`` report the moving-surface tangent component already
        included in ``contact_forces``; they are not an additional applied load.
        """
        self._require_open()
        self._check_capacity()
        q = self.state.particle_q.numpy() if self.model.particle_count else np.empty((0, 3))
        velocity = self.state.particle_qd.numpy() if self.model.particle_count else np.empty((0, 3))
        forces, drive = self.nodal_force.numpy(), self.soft_drive.numpy()
        poses = self.state.body_q.numpy() if self.model.body_count else np.empty((0, 7))
        if not all(np.isfinite(value).all() for value in (q, velocity, forces, poses)):
            raise RuntimeError("Newton VBD produced non-finite state; reset required")
        bodies = {}
        for body in self.compiler.soft_bodies:
            start, count = body["element_offset"], body["element_count"]
            selection = slice(start, start + count)
            bodies[body["name"]] = {"positions": q[selection].copy(), "velocities": velocity[selection].copy(),
                                    "contact_forces": forces[selection].copy(), "drive_forces": drive[selection].copy()}
        contacts = self.contacts
        count = min(int(contacts.soft_contact_count.numpy()[0]), self.config.soft_contact_capacity)
        indices = contacts.soft_contact_indices.numpy()[:count]
        weights = contacts.soft_contact_barycentric.numpy()[:count]
        points = np.sum(q[np.maximum(indices, 0)] * weights[:, :, None] * (indices >= 0)[:, :, None], axis=1)
        radius = self.model.particle_radius.numpy() if self.model.particle_count else np.empty(0)
        radii = np.max(radius[np.maximum(indices, 0)] * (indices >= 0), axis=1) if count else np.empty(0)
        rigid_points = self.contact_position.numpy()[:count]
        normals = contacts.soft_contact_normal.numpy()[:count]
        shape_indices = contacts.soft_contact_shape.numpy()[:count]
        margins = self.model.shape_margin.numpy()[shape_indices]
        gap = np.sum((points - rigid_points) * normals, axis=1) - radii - margins
        efforts = np.zeros(self.model.joint_dof_count)
        joints = {}
        if self.compiler.joints:
            self.newton.eval_ik(self.model, self.state, self.state.joint_q, self.state.joint_qd)
            joint_q, joint_qd = self.state.joint_q.numpy(), self.state.joint_qd.numpy()
            targets = self.control.joint_target_q.numpy()
            ke, kd = self.model.joint_target_ke.numpy(), self.model.joint_target_kd.numpy()
            for (robot, name), joint in self.compiler.joints.items():
                dof, qi = joint["dof"], joint["q"]
                error = targets[dof] - joint_q[qi]
                if joint["type"] != 3:
                    error = math.atan2(math.sin(error), math.cos(error))
                efforts[dof] = ke[dof] * error - kd[dof] * joint_qd[dof]
                joints[f"{robot}/{name}"] = {"position": float(joint_q[qi] + joint["offset"]),
                    "velocity": float(joint_qd[dof]), "target": float(targets[dof] + joint["offset"]),
                    "tracking_error": float(error), "estimated_drive_effort": float(efforts[dof])}
        return {"time": self.microsteps * self.fixed_time_step / self.session_substeps,
                "minimum_tet_volume_ratio": float(self.minimum_tet_volume.numpy()[0]),
                "peak_soft_penetration": float(self.maximum_soft_penetration.numpy()[0]),
                "deformables": bodies,
                "links": {f"{robot}/{link}": poses[i].copy()
                          for i, (robot, link) in enumerate(self.compiler.body_names)},
                "soft_contact_count": count,
                "max_soft_penetration": float(max(0., -np.min(gap))) if count else 0.,
                "soft_contact_forces": self.contact_force.numpy()[:count],
                "soft_contact_shapes": tuple(self.compiler.shapes[i][1] for i in shape_indices),
                "joints": joints, "estimated_drive_efforts": efforts}

    def close(self):
        if self.closed:
            return
        if self.model is not None:
            self.wp.synchronize_device(self.model.device)
        self.closed = True
        self.graphs.clear()
        self.graph_states.clear()
        self._initial_states = None
        if self.compiler is not None:
            self.compiler.meshes.clear()
            self.compiler.model = None
            self.compiler.builder = None
        for attr in ("solver", "pipeline", "contacts", "state", "next_state", "control", "model",
                     "body_previous", "contact_force", "contact_position", "nodal_force",
                     "minimum_tet_volume", "maximum_soft_penetration", "soft_drive",
                     "particle_external", "body_external", "body_drive",
                     "surface_velocity", "surface_active", "damping",
                     "requested_targets", "joint_q_indices", "joint_dofs", "joint_kinds",
                     "joint_gains", "joint_limits", "limited_targets", "rigid_contact_output",
                     "peak_contact_counts", "peak_self_contact_counts", "self_contact_overflow"):
            setattr(self, attr, None)
