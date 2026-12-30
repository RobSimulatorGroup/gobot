"""Backend-neutral simulation helpers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import json
import math
import operator
import importlib
from typing import Any

from .._core import (
    BundleRuntimeCheckpoint, BundleRuntimeStepResult,
    JointControllerCommand, JointControllerGains, PhysicsJointControlMode,
    SceneBundleLoadErrorCode, SceneBundleRuntime, SceneBundleRuntimeLoadResult,
    SimulationCompletion, SimulationEnvironmentClock,
    SimulationEnvironmentProgress, SimulationMicrostepResult, SimulationRuntimeInfo,
    SimulationSnapshot, SimulationStepResult,
)


class ProviderUnavailableError(RuntimeError):
    """Raised when an explicitly requested simulation provider is unavailable."""


@dataclass(frozen=True)
class ProviderCapabilities:
    """Backend-neutral capabilities reported by an external simulation provider."""

    name: str
    device: str
    device_native: bool
    graph_capture: bool
    masked_reset: bool
    fixed_capacity: bool
    runtime_checkpoint: bool = False
    exact_contact_wrench: bool = False
    sensor_batch: bool = False
    solver_substeps: bool = False
    graph_capture_reason: str = ""
    reset_scope: str = "full"


def _iter_provider_chain(root: Any) -> tuple[Any, ...]:
    """Return ``root`` followed by wrapped simulation providers without duplicates."""
    chain: list[Any] = []
    seen: set[int] = set()
    pending: list[Any] = [root]
    while pending:
        candidate = pending.pop()
        if candidate is None or id(candidate) in seen:
            continue
        seen.add(id(candidate))
        chain.append(candidate)
        next_candidates: list[Any] = []
        provider = getattr(candidate, "provider", None)
        if provider is not None:
            next_candidates.append(provider)
        env = getattr(candidate, "env", None)
        if env is not None:
            for attr in ("provider", "batch"):
                nested = getattr(env, attr, None)
                if nested is not None:
                    next_candidates.append(nested)
        for nested in reversed(next_candidates):
            if id(nested) not in seen:
                pending.append(nested)
    return tuple(chain)


def _resolve_contact_source(
    root: Any, *, enable: bool = True
) -> Callable[[Any], Any] | None:
    """Resolve ``contact_snapshot(environments)`` across wrapped providers."""
    chain = _iter_provider_chain(root)
    capture: Callable[[Any], Any] | None = None
    for candidate in chain:
        method = getattr(candidate, "contact_snapshot", None)
        if callable(method):
            capture = method
            break
    if capture is not None and enable:
        for candidate in chain:
            enabler = getattr(candidate, "enable_contact_snapshots", None)
            if callable(enabler):
                enabler()
                break
    return capture


def _resolve_provider_diagnostics(
    root: Any, *, default_graph_captured_from_enabled: bool
) -> dict[str, Any]:
    """Collect backend-neutral provider diagnostics across wrapped Play objects."""
    chain = _iter_provider_chain(root)

    capabilities = None
    capabilities_owner = root
    for candidate in chain:
        value = getattr(candidate, "capabilities", None)
        if value is not None:
            capabilities = value
            capabilities_owner = candidate
            break

    capacities_map: dict[str, Any] = {}
    for candidate in chain:
        raw = getattr(candidate, "capacities", None)
        if callable(raw):
            raw = raw()
        if raw:
            capacities_map = dict(raw)
            break

    environment_count = 0
    for candidate in chain:
        raw = getattr(candidate, "num_envs", None)
        if raw is not None:
            count = int(raw)
            if count > 0:
                environment_count = count
                break

    controlled_joint_count = 0
    for candidate in chain:
        for attr in ("controlled_joint_count", "_last_robot_view_joint_count"):
            raw = getattr(candidate, attr, None)
            if raw is not None:
                count = int(raw)
                if count > 0:
                    controlled_joint_count = count
                    break
        if controlled_joint_count > 0:
            break

    graph_enabled = bool(getattr(capabilities, "graph_capture", False))
    graph_captured: bool | None = None
    for candidate in (root, capabilities_owner, *chain):
        if hasattr(candidate, "graph_captured"):
            graph_captured = bool(getattr(candidate, "graph_captured"))
            break
    if graph_captured is None:
        graph_captured = graph_enabled if default_graph_captured_from_enabled else False

    if graph_captured:
        graph_status = "Captured"
    elif graph_enabled:
        graph_status = "Pending"
    else:
        graph_status = "Disabled"

    return {
        "provider_name": str(getattr(capabilities, "name", type(root).__name__)),
        "device": str(getattr(capabilities, "device", "")),
        "environment_count": environment_count,
        "controlled_joint_count": controlled_joint_count,
        "capacities": capacities_map,
        "graph_status": graph_status,
    }


class ProviderPlaySession:
    """Connect a Python physics provider to Gobot's fixed-step Play lifecycle."""

    def __init__(
        self,
        context: Any,
        provider: Any,
        *,
        fixed_dt: float,
        max_sub_steps: int = 8,
        before_step: Callable[[float], Any] | None = None,
        reset: Callable[[], None] | None = None,
        sync_scene: Callable[..., None] | None = None,
        close_provider: bool = True,
        contact_roots: Any = None,
        contact_snapshot: Callable[[Any], Any] | None = None,
        enable_contacts: bool = True,
    ) -> None:
        normalized_fixed_dt = float(fixed_dt)
        if not math.isfinite(normalized_fixed_dt) or normalized_fixed_dt <= 0.0:
            raise ValueError("fixed_dt must be finite and greater than zero")
        try:
            normalized_max_sub_steps = operator.index(max_sub_steps)
        except TypeError as error:
            raise TypeError("max_sub_steps must be an integer") from error
        if isinstance(max_sub_steps, bool) or normalized_max_sub_steps <= 0:
            raise ValueError("max_sub_steps must be a positive integer")
        from .runtime import AsyncSimulationSession
        self._asynchronous = isinstance(provider, AsyncSimulationSession)
        if not self._asynchronous and not callable(getattr(provider, "step", None)):
            raise TypeError("provider must define step(...)")
        if self._asynchronous and reset is not None:
            raise TypeError("asynchronous reset belongs to the runtime controller")
        if self._asynchronous and contact_snapshot is not None:
            raise TypeError("asynchronous contact snapshots belong to the runtime provider")
        if contact_snapshot is not None and not callable(contact_snapshot):
            raise TypeError("contact_snapshot must be callable")
        self.contact_roots = dict(contact_roots or {})
        self.context = context
        self.provider = provider
        self.fixed_dt = normalized_fixed_dt
        self.max_sub_steps = normalized_max_sub_steps
        self.before_step = before_step
        self.reset_callback = reset
        self.sync_callback = sync_scene
        self.close_provider = bool(close_provider)
        self.enable_contacts = bool(enable_contacts)
        self._contact_snapshot_callback = contact_snapshot
        self._resolved_contact_snapshot: Callable[[Any], Any] | None = None
        self._token: int | None = None
        self._closed = False
        self._provider_closed = False
        self._status = "Starting"
        self._snapshot = None

    @property
    def running(self) -> bool:
        return self._token is not None and not self._closed

    def start(self) -> "ProviderPlaySession":
        if self._closed:
            raise RuntimeError("provider play session is closed")
        if self._token is not None:
            return self
        begin = getattr(self.context, "_begin_external_simulation", None)
        if not callable(begin):
            raise RuntimeError("this Gobot build does not support external simulation sessions")
        extra_callbacks: dict[str, Any] = {}
        if self._asynchronous:
            extra_callbacks["poll"] = self._poll
            extra_callbacks["ready"] = self._ready
            if self.contact_roots:
                extra_callbacks["contact_roots"] = self.contact_roots
        else:
            contact_callback = self._contact_snapshot_callback
            if contact_callback is None and self.enable_contacts:
                contact_callback = _resolve_contact_source(self.provider, enable=True)
            self._resolved_contact_snapshot = contact_callback
            if self.contact_roots and contact_callback is None:
                raise ValueError(
                    "Contact snapshots require an asynchronous provider or a provider with contact_snapshot(...)"
                )
            if contact_callback is not None:
                extra_callbacks["contact_snapshot"] = self._contact_snapshot
                if self.contact_roots:
                    extra_callbacks["contact_roots"] = self.contact_roots
        self._token = int(
            begin(
                self._step,
                self._reset,
                self._sync_scene,
                self._close_from_engine,
                self.fixed_dt,
                self.max_sub_steps,
                **extra_callbacks,
            )
        )
        self._publish_diagnostics()
        return self

    def set_status(self, status: str) -> None:
        """Publish a human-readable provider state without touching device data."""

        normalized = str(status).strip()
        if not normalized:
            raise ValueError("provider session status must not be empty")
        self._status = normalized
        if self.running:
            self._publish_diagnostics()

    def _publish_diagnostics(self) -> None:
        publish = getattr(self.context, "_set_external_simulation_diagnostics", None)
        if not callable(publish) or self._token is None:
            return
        if self._asynchronous:
            info = self.provider.info
            values = {
                "provider_name": info.provider_name if info else "Initializing",
                "device": info.device if info else "",
                "environment_count": info.environment_count if info else 0,
                "controlled_joint_count": info.controlled_joint_count if info else 0,
                "capacities": json.dumps(dict(info.capacities) if info else {}, sort_keys=True),
                "graph_status": info.graph_status if info else "Pending",
                "status": self._status,
            }
            publish(self._token, values)
            return
        diagnostics = _resolve_provider_diagnostics(
            self.provider, default_graph_captured_from_enabled=True
        )
        publish(
            self._token,
            {
                "provider_name": diagnostics["provider_name"],
                "device": diagnostics["device"],
                "environment_count": diagnostics["environment_count"],
                "controlled_joint_count": diagnostics["controlled_joint_count"],
                "capacities": json.dumps(
                    diagnostics["capacities"], sort_keys=True, separators=(",", ":")
                ),
                "graph_status": diagnostics["graph_status"],
                "status": self._status,
            },
        )

    def reset(self) -> None:
        if not self.running:
            raise RuntimeError("provider play session is not running")
        reset_external = getattr(self.context, "_reset_external_simulation", None)
        if not callable(reset_external) or not reset_external(self._token):
            raise RuntimeError("external simulation session reset failed")

    def sync_scene(self) -> None:
        if not self.running:
            raise RuntimeError("provider play session is not running")
        sync_external = getattr(self.context, "_sync_external_simulation", None)
        if not callable(sync_external) or not sync_external(self._token):
            raise RuntimeError("external simulation scene sync failed")

    def close(self) -> None:
        if self._closed:
            return
        token, self._token = self._token, None
        try:
            if token is not None:
                end = getattr(self.context, "_end_external_simulation", None)
                if callable(end):
                    end(token)
        finally:
            self._close_from_engine()

    def __enter__(self) -> "ProviderPlaySession":
        return self.start()

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> bool:
        self.close()
        return False

    def _step(self, fixed_dt: float) -> bool | None:
        if self._closed:
            raise RuntimeError("provider play session is closed")
        if self._asynchronous:
            commands = self.before_step(float(fixed_dt)) if self.before_step else None
            return self.provider.submit(commands)
        if self.before_step is not None:
            self.before_step(float(fixed_dt))
        self.provider.step(nsteps=1)

    def _reset(self) -> bool | None:
        if self._asynchronous:
            self._snapshot = None
            return self.provider.reset()
        if self.reset_callback is None:
            raise RuntimeError("provider play session has no reset callback")
        self.reset_callback()

    def _sync_scene(self) -> None:
        if self._asynchronous:
            snapshot, self._snapshot = self._snapshot, None
            if self.sync_callback is not None and snapshot is not None:
                self.sync_callback(snapshot)
            return
        if self.sync_callback is not None:
            self.sync_callback()

    def _contact_snapshot(self, environments: Any) -> Any:
        if self._closed or self._resolved_contact_snapshot is None:
            return None
        return self._resolved_contact_snapshot(environments)

    def _ready(self) -> bool:
        return self.provider.ready

    def _poll(self):
        completion = self.provider.poll()
        if completion is not None:
            self._snapshot = completion.snapshot
            if completion.operation == "install" and not completion.error:
                if not math.isclose(completion.info.fixed_time_step, self.fixed_dt, rel_tol=1e-7, abs_tol=1e-12):
                    raise ValueError("Play timestep differs from the installed simulation runtime")
                self.set_status("Running")
        return completion

    def _close_from_engine(self) -> None:
        if self._provider_closed:
            self._closed = True
            self._token = None
            self._resolved_contact_snapshot = None
            return
        self._closed = True
        self._token = None
        self._snapshot = None
        self._resolved_contact_snapshot = None
        if self.close_provider:
            self._provider_closed = True
            self.provider.close()


__all__ = [
    "BundleRuntimeCheckpoint",
    "BundleRuntimeStepResult",
    "JointControllerCommand",
    "JointControllerGains",
    "PhysicsJointControlMode",
    "ProviderCapabilities",
    "ProviderPlaySession",
    "ProviderUnavailableError",
    "SceneBundleLoadErrorCode",
    "SceneBundleRuntime",
    "SceneBundleRuntimeLoadResult",
    "SimulationSession",
    "SimulationStepError",
    "AsyncSimulationSession",
    "SimulationRuntimeSpec",
    "RuntimeComponents",
    "SceneStateOutput",
    "SceneSnapshotSync",
    "SimulationCompletion",
    "SimulationEnvironmentClock",
    "SimulationEnvironmentProgress",
    "SimulationMicrostepResult",
    "SimulationRuntimeInfo",
    "SimulationSnapshot",
    "SimulationStepResult",
]


def __getattr__(name):
    if name in ("SceneStateOutput", "SceneSnapshotSync"):
        return getattr(importlib.import_module(__name__ + ".scene_snapshot"), name)
    if name in ("AsyncSimulationSession", "SimulationRuntimeSpec", "RuntimeComponents"):
        return getattr(importlib.import_module(__name__ + ".runtime"), name)
    if name in ("SimulationSession", "SimulationStepError"):
        return getattr(importlib.import_module(__name__ + ".session"), name)
    if name == "providers":
        return importlib.import_module(__name__ + ".providers")
    providers = importlib.import_module(__name__ + ".providers")
    if name in providers.__all__:
        return getattr(providers, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
