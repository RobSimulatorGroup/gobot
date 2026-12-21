"""Device-buffer contract for batched native libuipc simulation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import importlib
import json
import math
import operator
from types import MappingProxyType
from typing import Any, Mapping

from gobot import _core
from gobot.sim import ProviderCapabilities, ProviderUnavailableError

from ._artifact import CompiledIpcSceneArtifact, validate_ipc_artifact
from ._libuipc_provider import (
    LibuipcConfig,
    LibuipcProviderAvailability,
    _preload_libuipc_cuda_libraries,
)


_OUTPUT_DEFORMABLE_STATE = 1 << 0
_OUTPUT_AFFINE_STATE = 1 << 1
_OUTPUT_DEFORMABLE_CONTACT_FORCES = 1 << 2
_OUTPUT_AFFINE_CONTACT_WRENCHES = 1 << 3
_OUTPUT_ALL = (
    _OUTPUT_DEFORMABLE_STATE
    | _OUTPUT_AFFINE_STATE
    | _OUTPUT_DEFORMABLE_CONTACT_FORCES
    | _OUTPUT_AFFINE_CONTACT_WRENCHES
)


@dataclass(frozen=True)
class LibuipcBatchConfig:
    """Configuration for a fixed-capacity native libuipc batch.

    One native world owns ``environments_per_shard`` isolated libuipc
    subscenes. Multiple worlds are used when ``num_envs`` exceeds that shard
    size. The first implementation intentionally supports full-batch reset
    only; storage and subscene IDs therefore remain stable for its lifetime.
    """

    solver: LibuipcConfig = field(default_factory=LibuipcConfig)
    environments_per_shard: int = 64
    contact_constitution: str = "ipc"
    al_ipc_mu_scale_fem: float = 5.0e7
    al_ipc_mu_scale_abd: float = 1.0e5
    al_ipc_toi_threshold: float = 0.1
    al_ipc_alpha_lower_bound: float = 1.0e-6
    al_ipc_decay_factor: float = 0.3
    newton_max_iterations: int = 16
    line_search_max_iterations: int = 8
    linear_system_tolerance_rate: float = 1.0e-3
    strict_convergence: bool = False
    # Synchronized diagnostic capture; do not use its timings as throughput.
    enable_stage_profiling: bool = False
    export_deformable_state: bool = True
    export_affine_state: bool = True
    export_deformable_contact_forces: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.solver, LibuipcConfig):
            raise TypeError("solver must be a LibuipcConfig")
        try:
            shard_size = operator.index(self.environments_per_shard)
        except TypeError as error:
            raise TypeError("environments_per_shard must be an integer") from error
        if isinstance(self.environments_per_shard, bool) or shard_size <= 0:
            raise ValueError("environments_per_shard must be positive")
        object.__setattr__(self, "environments_per_shard", shard_size)
        for name in (
            "newton_max_iterations",
            "line_search_max_iterations",
        ):
            value = getattr(self, name)
            try:
                count = operator.index(value)
            except TypeError as error:
                raise TypeError(f"{name} must be an integer") from error
            if isinstance(value, bool) or count <= 0:
                raise ValueError(f"{name} must be positive")
            object.__setattr__(self, name, count)
        tolerance = float(self.linear_system_tolerance_rate)
        if not math.isfinite(tolerance) or tolerance <= 0.0:
            raise ValueError(
                "linear_system_tolerance_rate must be finite and positive"
            )
        object.__setattr__(self, "linear_system_tolerance_rate", tolerance)
        for name in (
            "strict_convergence",
            "enable_stage_profiling",
            "export_deformable_state",
            "export_affine_state",
            "export_deformable_contact_forces",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a bool")
        constitution = str(self.contact_constitution).lower()
        if constitution not in ("ipc", "al-ipc"):
            raise ValueError("contact_constitution must be 'ipc' or 'al-ipc'")
        object.__setattr__(self, "contact_constitution", constitution)
        for name in ("al_ipc_mu_scale_fem", "al_ipc_mu_scale_abd"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
            object.__setattr__(self, name, value)
        for name in (
            "al_ipc_toi_threshold",
            "al_ipc_alpha_lower_bound",
            "al_ipc_decay_factor",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or not 0.0 < value <= 1.0:
                raise ValueError(f"{name} must be finite and in (0, 1]")
            object.__setattr__(self, name, value)

    def solver_mapping(self, num_envs: int) -> Mapping[str, Any]:
        values = dict(self.solver.solver_mapping())
        output_flags = _OUTPUT_ALL
        if not self.export_deformable_state:
            output_flags &= ~_OUTPUT_DEFORMABLE_STATE
        if not self.export_affine_state:
            output_flags &= ~_OUTPUT_AFFINE_STATE
        if not self.export_deformable_contact_forces:
            output_flags &= ~_OUTPUT_DEFORMABLE_CONTACT_FORCES
        values.update(
            {
                "environment_count": int(num_envs),
                "environments_per_shard": self.environments_per_shard,
                "external_affine_proxies": True,
                "contact_constitution": self.contact_constitution,
                "al_ipc_mu_scale_fem": self.al_ipc_mu_scale_fem,
                "al_ipc_mu_scale_abd": self.al_ipc_mu_scale_abd,
                "al_ipc_toi_threshold": self.al_ipc_toi_threshold,
                "al_ipc_alpha_lower_bound": self.al_ipc_alpha_lower_bound,
                "al_ipc_decay_factor": self.al_ipc_decay_factor,
                "newton_max_iterations": self.newton_max_iterations,
                "line_search_max_iterations": self.line_search_max_iterations,
                "linear_system_tolerance_rate": (
                    self.linear_system_tolerance_rate
                ),
                "strict_convergence": self.strict_convergence,
                "enable_stage_profiling": self.enable_stage_profiling,
                "output_flags": output_flags,
            }
        )
        return values


class LibuipcBatchSolver:
    """Fixed-capacity libuipc solver over externally-owned device tensors.

    The native session receives the tensors once during construction. Neither
    :meth:`step` nor :meth:`set_affine_targets` is allowed to replace their
    storage, which makes the contract suitable for a CUDA-only coupler.
    """

    accepts_device_targets = True
    wrench_source = "direct"

    def __enter__(self) -> "LibuipcBatchSolver":
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> bool:
        self.close()
        return False

    def __init__(
        self,
        artifact: Mapping[str, Any] | CompiledIpcSceneArtifact,
        *,
        num_envs: int,
        config: LibuipcBatchConfig | None = None,
        device: str | None = None,
        _session: Any | None = None,
        _torch: Any | None = None,
    ) -> None:
        try:
            environment_count = operator.index(num_envs)
        except TypeError as error:
            raise TypeError("num_envs must be an integer") from error
        if isinstance(num_envs, bool) or environment_count <= 0:
            raise ValueError("num_envs must be positive")
        if config is not None and not isinstance(config, LibuipcBatchConfig):
            raise TypeError("config must be a LibuipcBatchConfig")

        self.artifact = validate_ipc_artifact(artifact)
        self.config = config or LibuipcBatchConfig()
        if environment_count % self.config.environments_per_shard != 0:
            raise ValueError(
                "num_envs must be divisible by environments_per_shard so shard "
                "storage remains fixed"
            )
        if self.artifact.tactile_sensors:
            raise ValueError(
                "the libuipc batch solver does not yet render tactile images"
            )
        self._num_envs = environment_count
        self._device_name = str(
            device
            if device is not None
            else f"cuda:{self.config.solver.device_index}"
        )
        self._torch = _torch if _torch is not None else importlib.import_module("torch")
        self._device = self._torch.device(self._device_name)
        self._closed = False
        self._generation = 1
        self._frame = 0
        self._checkpoint_frame: int | None = None
        self._deformable_contact_force_frame = 0
        self.wrench_source = (
            "pose_error"
            if self.config.contact_constitution == "al-ipc"
            else "direct"
        )

        self._deformable_bodies = self._build_deformable_layout()
        self._affine_bodies = self._build_affine_layout()
        vertex_count = sum(
            int(body["element_count"]) for body in self._deformable_bodies
        )
        affine_count = len(self._affine_bodies)
        dtype = self._torch.float64
        native_affine_transforms = self._torch.empty(
            (self._num_envs, affine_count, 4, 4),
            dtype=dtype,
            device=self._device,
        )
        arrays = {
            "positions": self._torch.empty(
                (self._num_envs, vertex_count, 3), dtype=dtype, device=self._device
            ),
            "velocities": self._torch.empty(
                (self._num_envs, vertex_count, 3), dtype=dtype, device=self._device
            ),
            "external_forces": self._torch.zeros(
                (self._num_envs, vertex_count, 3), dtype=dtype, device=self._device
            ),
            "contact_forces": self._torch.empty(
                (self._num_envs, vertex_count, 3), dtype=dtype, device=self._device
            ),
            "affine_targets": self._torch.zeros(
                (self._num_envs, affine_count, 4, 4),
                dtype=dtype,
                device=self._device,
            ),
            "affine_target_twists": self._torch.zeros(
                (self._num_envs, affine_count, 6),
                dtype=dtype,
                device=self._device,
            ),
            # Eigen matrices are written column-major by libuipc. Expose the
            # logical row-major transform without another device copy.
            "affine_transforms": native_affine_transforms.transpose(-1, -2),
            "affine_contact_wrenches": self._torch.zeros(
                (self._num_envs, affine_count, 6),
                dtype=dtype,
                device=self._device,
            ),
        }
        if affine_count:
            identity = self._torch.eye(4, dtype=dtype, device=self._device)
            arrays["affine_targets"].copy_(identity)
        self._arrays = MappingProxyType(arrays)
        native_buffers = dict(arrays)
        native_buffers["affine_transforms"] = native_affine_transforms
        self._native_buffers = MappingProxyType(native_buffers)

        self._session = _session if _session is not None else self._create_session()
        self._supports_shard_reset = callable(
            getattr(self._session, "reset_shards", None)
        )
        try:
            self._set_execution_context()
            bind = getattr(self._session, "bind_device_buffers", None)
            if not callable(bind):
                raise RuntimeError(
                    "native libuipc batch session has no device-buffer binding API"
                )
            bind(dict(self._native_buffers))
            self._validate_native_layout()
        except Exception:
            self._close_session()
            raise

        fingerprint = {
            "artifact": self.artifact.digest,
            "config": {
                "solver": asdict(self.config.solver),
                "environments_per_shard": self.config.environments_per_shard,
                "contact_constitution": self.config.contact_constitution,
                "al_ipc_mu_scale_fem": self.config.al_ipc_mu_scale_fem,
                "al_ipc_mu_scale_abd": self.config.al_ipc_mu_scale_abd,
                "al_ipc_toi_threshold": self.config.al_ipc_toi_threshold,
                "al_ipc_alpha_lower_bound": self.config.al_ipc_alpha_lower_bound,
                "al_ipc_decay_factor": self.config.al_ipc_decay_factor,
                "newton_max_iterations": self.config.newton_max_iterations,
                "line_search_max_iterations": (
                    self.config.line_search_max_iterations
                ),
                "linear_system_tolerance_rate": (
                    self.config.linear_system_tolerance_rate
                ),
                "strict_convergence": self.config.strict_convergence,
                "export_deformable_state": self.config.export_deformable_state,
                "export_affine_state": self.config.export_affine_state,
                "export_deformable_contact_forces": (
                    self.config.export_deformable_contact_forces
                ),
            },
            "device": self._device_name,
            "num_envs": self._num_envs,
            "provider": "libuipc-batch",
            "schema_version": 5,
        }
        self._runtime_fingerprint = "sha256:" + hashlib.sha256(
            json.dumps(
                fingerprint, sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode("utf-8")
        ).hexdigest()

    @classmethod
    def availability(
        cls, config: LibuipcBatchConfig | None = None
    ) -> LibuipcProviderAvailability:
        resolved = config or LibuipcBatchConfig()
        session_type = getattr(_core, "_IpcBatchSolverSession", None)
        if session_type is None:
            return LibuipcProviderAvailability(
                False, "this Gobot build has no native IPC batch bindings"
            )
        try:
            _preload_libuipc_cuda_libraries()
            available = bool(
                session_type.is_module_available(resolved.solver.module_path)
            )
        except Exception as error:
            return LibuipcProviderAvailability(False, str(error))
        if not available:
            module = (
                resolved.solver.module_path
                or "the bundled libuipc batch solver module"
            )
            return LibuipcProviderAvailability(
                False, f"{module} does not expose the IPC batch ABI"
            )
        return LibuipcProviderAvailability(True)

    @classmethod
    def from_context(cls, context: Any, **kwargs: Any) -> "LibuipcBatchSolver":
        compile_artifact = getattr(context, "compile_ipc_scene_artifact", None)
        if not callable(compile_artifact):
            raise RuntimeError(
                "this Gobot build does not expose IPC scene compilation"
            )
        return cls(compile_artifact(), **kwargs)

    def _create_session(self) -> Any:
        availability = self.availability(self.config)
        if not availability.available:
            raise ProviderUnavailableError(availability.reason)
        return _core._IpcBatchSolverSession(
            dict(self.artifact.to_mapping()),
            dict(self.config.solver_mapping(self._num_envs)),
            self.config.solver.module_path,
        )

    def _set_execution_context(self) -> None:
        if self._device.type != "cuda":
            return
        setter = getattr(self._session, "set_cuda_stream", None)
        if not callable(setter):
            return
        stream = self._torch.cuda.current_stream(self._device)
        setter(int(stream.cuda_stream))

    def _build_deformable_layout(self) -> tuple[Mapping[str, Any], ...]:
        offset = 0
        result = []
        for body in self.artifact.deformable_bodies:
            count = int(body["vertex_count"])
            result.append(
                MappingProxyType(
                    {
                        "path": str(body["path"]),
                        "element_offset": offset,
                        "element_count": count,
                    }
                )
            )
            offset += count
        return tuple(result)

    def _build_affine_layout(self) -> tuple[Mapping[str, Any], ...]:
        links_by_path = {
            str(link["path"]): link
            for robot in self.artifact.robots
            for link in robot["links"]
        }
        result = []
        for coupling in self.artifact.couplings:
            link = links_by_path[str(coupling["link_path"])]
            result.append(
                MappingProxyType(
                    {
                        "path": str(link["path"]),
                        "coupling_path": str(coupling["coupling_path"]),
                        "mode": str(coupling["mode"]),
                        "force_scale": float(coupling["force_scale"]),
                        "torque_scale": float(coupling["torque_scale"]),
                        "element_offset": int(coupling["proxy_index"]),
                        "element_count": 1,
                        "mass": max(float(link.get("mass", 0.0)), 1.0e-6),
                        "center_of_mass": tuple(
                            float(value)
                            for value in link.get(
                                "center_of_mass", (0.0, 0.0, 0.0)
                            )
                        ),
                        "inertia_diagonal": tuple(
                            float(value)
                            for value in link.get(
                                "inertia_diagonal", (1.0e-6,) * 3
                            )
                        ),
                        "inertia_off_diagonal": tuple(
                            float(value)
                            for value in link.get(
                                "inertia_off_diagonal", (0.0,) * 3
                            )
                        ),
                    }
                )
            )
        return tuple(result)

    def _validate_native_layout(self) -> None:
        for name, expected in (
            ("deformable_bodies", self._deformable_bodies),
            ("affine_bodies", self._affine_bodies),
        ):
            actual = getattr(self._session, name, None)
            if actual is None:
                continue
            normalized = tuple(
                (
                    str(value["path"]),
                    int(value["element_offset"]),
                    int(value["element_count"]),
                )
                for value in actual
            )
            expected_values = tuple(
                (
                    str(value["path"]),
                    int(value["element_offset"]),
                    int(value["element_count"]),
                )
                for value in expected
            )
            if normalized != expected_values:
                raise RuntimeError(
                    f"native libuipc batch {name} layout does not match the artifact"
                )

    @property
    def capabilities(self) -> ProviderCapabilities:
        if self._supports_shard_reset and self.config.environments_per_shard == 1:
            masked_reset = True
            reset_scope = "masked"
        elif (
            self._supports_shard_reset
            and self.config.environments_per_shard > 1
            and self.shard_count > 1
        ):
            masked_reset = False
            reset_scope = "shard_aligned"
        else:
            masked_reset = False
            reset_scope = "full_batch_only"
        return ProviderCapabilities(
            name="libuipc-batch",
            device=self._device_name,
            device_native=self._device.type == "cuda",
            graph_capture=False,
            masked_reset=masked_reset,
            fixed_capacity=True,
            runtime_checkpoint=True,
            exact_contact_wrench=self.config.contact_constitution == "ipc",
            sensor_batch=False,
            solver_substeps=True,
            graph_capture_reason=(
                "libuipc World::advance remains an external CUDA graph boundary"
            ),
            reset_scope=reset_scope,
        )

    @property
    def num_envs(self) -> int:
        return self._num_envs

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def frame(self) -> int:
        self._require_open()
        return self._frame

    @property
    def fixed_time_step(self) -> float:
        return self.config.solver.fixed_time_step

    @property
    def gravity(self) -> tuple[float, float, float]:
        return self.config.solver.gravity

    @property
    def runtime_fingerprint(self) -> str:
        return self._runtime_fingerprint

    @property
    def graph_captured(self) -> bool:
        return False

    @property
    def shard_count(self) -> int:
        return self._num_envs // self.config.environments_per_shard

    @property
    def arrays(self) -> Mapping[str, Any]:
        self._require_open()
        return self._arrays

    @property
    def deformable_bodies(self) -> tuple[Mapping[str, Any], ...]:
        return self._deformable_bodies

    @property
    def affine_bodies(self) -> tuple[Mapping[str, Any], ...]:
        return self._affine_bodies

    @property
    def capacities(self) -> Mapping[str, int]:
        static_collider_count = sum(
            not bool(collider["disabled"])
            for collider in self.artifact.static_colliders
        )
        return MappingProxyType(
            {
                "environments": self._num_envs,
                "shards": self.shard_count,
                "environments_per_shard": self.config.environments_per_shard,
                "deformable_bodies_per_env": len(self._deformable_bodies),
                "deformable_vertices_per_env": self._arrays["positions"].shape[1],
                "affine_bodies_per_env": len(self._affine_bodies),
                "static_colliders_per_env": static_collider_count,
            }
        )

    def shard_diagnostics(self) -> tuple[Mapping[str, Any], ...]:
        """Fetch per-shard diagnostics on demand via a single native call."""

        self._require_open()
        fetch_all = getattr(self._session, "all_shard_diagnostics", None)
        if callable(fetch_all):
            return tuple(MappingProxyType(dict(item)) for item in fetch_all())
        fetch_one = getattr(self._session, "shard_diagnostics", None)
        if callable(fetch_one):
            return tuple(
                MappingProxyType(dict(fetch_one(index)))
                for index in range(self.shard_count)
            )
        return ()

    @property
    def diagnostics(self) -> Mapping[str, Any]:
        self._require_open()
        native = getattr(self._session, "diagnostics", {})
        values = dict(native() if callable(native) else native)
        shards = self.shard_diagnostics()
        if shards:
            shard_frames = tuple(int(item.get("frame", 0)) for item in shards)
            faulted_shards = tuple(
                int(item.get("shard_index", idx))
                for idx, item in enumerate(shards)
                if not bool(item.get("valid", True))
                or str(item.get("status", "healthy")) != "healthy"
            )
        else:
            shard_frames = ()
            failing_index = values.get("failing_shard_index")
            faulted_shards = (
                (int(failing_index),) if failing_index is not None else ()
            )
        device_native_coupling = bool(
            values.get("device_native_coupling", False)
        )
        values.update(
            {
                "provider": "libuipc-batch",
                "device": self._device_name,
                "num_envs": self._num_envs,
                "shard_count": self.shard_count,
                "frame": int(values.get("frame", self._frame)),
                "shard_frames": shard_frames,
                "failure_scope": str(values.get("failure_scope", "none")),
                "faulted_shard_indices": faulted_shards,
                "failing_shard_indices": faulted_shards,
                "shards": shards,
                "graph_captured": False,
                "graph_capture_reason": self.capabilities.graph_capture_reason,
                "affine_target_staging": (
                    "per_shard_device_to_device"
                    if device_native_coupling
                    else "per_shard_device_host_device"
                ),
                "contact_wrench_staging": (
                    "per_shard_device_reduction"
                    if device_native_coupling
                    else "per_shard_device_host_device"
                ),
                "contact_constitution": self.config.contact_constitution,
                "feedback_source": (
                    "proxy_constraint"
                    if self.wrench_source == "pose_error"
                    else "native_contact_wrench"
                ),
                "exact_contact_wrench": self.capabilities.exact_contact_wrench,
                "checkpoint_active": bool(
                    values.get(
                        "checkpoint_active", self._checkpoint_frame is not None
                    )
                ),
                "export_deformable_state": self.config.export_deformable_state,
                "export_affine_state": self.config.export_affine_state,
                "export_deformable_contact_forces": (
                    self.config.export_deformable_contact_forces
                ),
                "deformable_contact_force_frame": int(
                    values.get(
                        "deformable_contact_force_frame",
                        self._deformable_contact_force_frame,
                    )
                ),
                "static_collider_count": sum(
                    not bool(collider["disabled"])
                    for collider in self.artifact.static_colliders
                ),
                "reset_scope": self.capabilities.reset_scope,
                "stable_storage": True,
            }
        )
        return MappingProxyType(values)

    def set_affine_targets(self, targets: Any) -> None:
        self._require_open()
        target = self._torch.as_tensor(
            targets,
            dtype=self._arrays["affine_targets"].dtype,
            device=self._device,
        )
        expected = tuple(self._arrays["affine_targets"].shape)
        if tuple(target.shape) != expected:
            raise ValueError(
                f"libuipc affine targets must have shape {expected}, "
                f"got {tuple(target.shape)}"
            )
        storage = self._arrays["affine_targets"]
        if target is not storage:
            storage.copy_(target)

    def set_affine_target_twists(self, twists: Any) -> None:
        self._require_open()
        target = self._torch.as_tensor(
            twists,
            dtype=self._arrays["affine_target_twists"].dtype,
            device=self._device,
        )
        expected = tuple(self._arrays["affine_target_twists"].shape)
        if tuple(target.shape) != expected:
            raise ValueError(
                f"libuipc affine target twists must have shape {expected}, "
                f"got {tuple(target.shape)}"
            )
        storage = self._arrays["affine_target_twists"]
        if target is not storage:
            storage.copy_(target)

    def step(self, *, nsteps: int = 1) -> Mapping[str, Any]:
        self._require_open()
        try:
            count = operator.index(nsteps)
        except TypeError as error:
            raise TypeError("libuipc batch step count must be an integer") from error
        if isinstance(nsteps, bool) or count <= 0:
            raise ValueError("libuipc batch step count must be positive")
        self._set_execution_context()
        self._session.step(count)
        self._frame += count
        if self.config.export_deformable_contact_forces:
            self._deformable_contact_force_frame = min(
                self._frame, self._deformable_contact_force_frame + count
            )
        return self._arrays

    def set_runtime_solver_options(
        self,
        *,
        newton_max_iterations: int,
        line_search_max_iterations: int,
        linear_system_tolerance_rate: float,
        strict_convergence: bool,
    ) -> None:
        """Update convergence limits between physics steps."""

        self._require_open()
        values = LibuipcBatchConfig(
            solver=self.config.solver,
            environments_per_shard=self.config.environments_per_shard,
            contact_constitution=self.config.contact_constitution,
            newton_max_iterations=newton_max_iterations,
            line_search_max_iterations=line_search_max_iterations,
            linear_system_tolerance_rate=linear_system_tolerance_rate,
            strict_convergence=strict_convergence,
        )
        setter = getattr(self._session, "set_runtime_options", None)
        if not callable(setter):
            raise RuntimeError(
                "native libuipc batch session has no runtime solver API"
            )
        try:
            setter(
                values.newton_max_iterations,
                values.line_search_max_iterations,
                values.linear_system_tolerance_rate,
                values.strict_convergence,
            )
        except Exception:
            self._sync_checkpoint_state_from_native()
            raise

    def refresh_deformable_contact_forces(self) -> Any:
        """Refresh the per-vertex force buffer without advancing physics."""

        self._require_open()
        refresh = getattr(self._session, "refresh_outputs", None)
        if callable(refresh):
            self._set_execution_context()
            refresh(_OUTPUT_DEFORMABLE_CONTACT_FORCES)
        elif not self.config.export_deformable_contact_forces:
            raise RuntimeError(
                "native libuipc batch session has no lazy output refresh API"
            )
        self._deformable_contact_force_frame = self._frame
        self._sync_checkpoint_state_from_native()
        return self._arrays["contact_forces"]

    def refresh_state(self) -> Mapping[str, Any]:
        """Refresh deformable and affine state without advancing physics."""

        self._require_open()
        refresh = getattr(self._session, "refresh_outputs", None)
        state_is_immediate = (
            self.config.export_deformable_state and self.config.export_affine_state
        )
        if callable(refresh) and not state_is_immediate:
            self._set_execution_context()
            refresh(_OUTPUT_DEFORMABLE_STATE | _OUTPUT_AFFINE_STATE)
        elif not callable(refresh) and not state_is_immediate:
            raise RuntimeError(
                "native libuipc batch session has no lazy state refresh API"
            )
        return MappingProxyType(
            {
                "positions": self._arrays["positions"],
                "velocities": self._arrays["velocities"],
                "affine_transforms": self._arrays["affine_transforms"],
            }
        )

    def _sync_checkpoint_state_from_native(self, *, sync_frame: bool = False) -> None:
        native = getattr(self._session, "diagnostics", None)
        if native is None:
            return
        try:
            values = dict(native() if callable(native) else native)
        except Exception:
            return
        if sync_frame and "frame" in values:
            self._frame = int(values["frame"])
        if "checkpoint_active" in values and not bool(
            values["checkpoint_active"]
        ):
            self._checkpoint_frame = None
        if "deformable_contact_force_frame" in values:
            self._deformable_contact_force_frame = int(
                values["deformable_contact_force_frame"]
            )

    def capture_checkpoint(self) -> None:
        self._require_open()
        if self._checkpoint_frame is not None:
            raise RuntimeError("libuipc batch checkpoint slot is already active")
        capture = getattr(self._session, "capture_checkpoint", None)
        if not callable(capture):
            raise RuntimeError("native libuipc batch session has no checkpoint API")
        self._set_execution_context()
        try:
            capture()
        except Exception:
            self._sync_checkpoint_state_from_native()
            raise
        self._checkpoint_frame = self._frame

    def rewind_checkpoint(self) -> Mapping[str, Any]:
        self._require_open()
        if self._checkpoint_frame is None:
            raise RuntimeError("libuipc batch checkpoint slot is not active")
        rewind = getattr(self._session, "rewind_checkpoint", None)
        if not callable(rewind):
            raise RuntimeError("native libuipc batch session has no checkpoint API")
        self._set_execution_context()
        try:
            rewind()
        except Exception:
            self._sync_checkpoint_state_from_native()
            raise
        self._frame = self._checkpoint_frame
        self._sync_checkpoint_state_from_native()
        return self._arrays

    def commit_checkpoint(self) -> None:
        self._require_open()
        if self._checkpoint_frame is None:
            raise RuntimeError("libuipc batch checkpoint slot is not active")
        commit = getattr(self._session, "commit_checkpoint", None)
        if not callable(commit):
            raise RuntimeError("native libuipc batch session has no checkpoint API")
        self._set_execution_context()
        try:
            commit()
        except Exception:
            self._sync_checkpoint_state_from_native()
            raise
        self._checkpoint_frame = None

    def _has_config_split(self, native_diag: Mapping[str, Any]) -> bool:
        if bool(native_diag.get("valid", True)):
            return False
        for item in self.shard_diagnostics():
            if str(item.get("status", "")) == "needs_config_repair":
                return True
        return False

    def _parse_and_validate_reset_mask(
        self, reset_mask: Any | None = None
    ) -> tuple[Any | None, tuple[int, ...], bool]:
        self._require_open()
        native = getattr(self._session, "diagnostics", None)
        native_diag = dict(native() if callable(native) else (native or {}))
        if reset_mask is None:
            if self._has_config_split(native_diag):
                raise RuntimeError(
                    "cannot reset libuipc batch session while shard "
                    "configuration is split; restore uniform configuration "
                    "first or rebuild the session"
                )
            return None, tuple(range(self.shard_count)), True

        mask = self._torch.as_tensor(
            reset_mask, dtype=self._torch.bool, device=self._device
        )
        if tuple(mask.shape) != (self._num_envs,):
            raise ValueError(
                f"reset mask must have shape ({self._num_envs},), "
                f"got {tuple(mask.shape)}"
            )
        if not bool(mask.any().item()):
            return mask, (), False
        if bool(mask.all().item()):
            if self._has_config_split(native_diag):
                raise RuntimeError(
                    "cannot reset libuipc batch session while shard "
                    "configuration is split; restore uniform configuration "
                    "first or rebuild the session"
                )
            return mask, tuple(range(self.shard_count)), True

        grouped = mask.view(self.shard_count, self.config.environments_per_shard)
        shard_any = grouped.any(dim=1)
        shard_all = grouped.all(dim=1)
        if bool((shard_any != shard_all).any().item()) or not self._supports_shard_reset:
            raise NotImplementedError(
                "partial reset is unsupported because libuipc cannot restore "
                "individual environments within a shard"
            )
        selected_shards = tuple(
            index for index, flag in enumerate(shard_all.tolist()) if flag
        )
        checkpoint_active = self._checkpoint_frame is not None or bool(
            native_diag.get("checkpoint_active", False)
        )
        if checkpoint_active:
            raise RuntimeError(
                "cannot partially reset shards while a libuipc batch "
                "checkpoint is active; rewind or commit checkpoint first, or "
                "perform a full reset"
            )
        if self._has_config_split(native_diag):
            raise RuntimeError(
                "cannot reset libuipc batch shards while shard configuration "
                "is split; restore uniform configuration first or rebuild the "
                "session"
            )
        return mask, selected_shards, False

    def validate_reset_mask(
        self, reset_mask: Any | None = None
    ) -> tuple[int, ...]:
        """Validate a reset mask with zero side effects and return target shards."""

        _, selected_shards, _ = self._parse_and_validate_reset_mask(reset_mask)
        return selected_shards

    def reset(self, reset_mask: Any | None = None) -> Mapping[str, Any]:
        mask, selected_shards, is_full_reset = (
            self._parse_and_validate_reset_mask(reset_mask)
        )
        if not selected_shards:
            return self._arrays
        self._set_execution_context()
        if is_full_reset:
            try:
                self._session.reset()
            except Exception:
                self._sync_checkpoint_state_from_native(sync_frame=True)
                raise
            self._frame = 0
            self._checkpoint_frame = None
            self._deformable_contact_force_frame = 0
            self._arrays["affine_target_twists"].zero_()
            self._arrays["external_forces"].zero_()
            self._arrays["contact_forces"].zero_()
            self._arrays["affine_contact_wrenches"].zero_()
            return self._arrays

        try:
            self._session.reset_shards(list(selected_shards))
        except Exception:
            self._sync_checkpoint_state_from_native(sync_frame=True)
            raise
        env_mask_3d = mask.view(self._num_envs, 1, 1)
        self._arrays["affine_target_twists"].masked_fill_(env_mask_3d, 0.0)
        self._arrays["external_forces"].masked_fill_(env_mask_3d, 0.0)
        self._arrays["contact_forces"].masked_fill_(env_mask_3d, 0.0)
        self._arrays["affine_contact_wrenches"].masked_fill_(env_mask_3d, 0.0)
        self._sync_checkpoint_state_from_native(sync_frame=True)
        return self._arrays

    def synchronize(self) -> None:
        self._require_open()
        synchronize = getattr(self._session, "synchronize", None)
        if callable(synchronize):
            self._set_execution_context()
            synchronize()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._generation += 1
        self._close_session()
        self._arrays = MappingProxyType({})
        self._native_buffers = MappingProxyType({})

    def _close_session(self) -> None:
        session = getattr(self, "_session", None)
        self._session = None
        if session is not None:
            session.close()

    def _require_open(self) -> None:
        if self._closed or self._session is None:
            raise RuntimeError("libuipc batch solver is closed")


__all__ = [
    "LibuipcBatchConfig",
    "LibuipcBatchSolver",
]
