from collections.abc import Callable
from typing import Any

from .._core import (
    BundleRuntimeCheckpoint as BundleRuntimeCheckpoint,
    BundleRuntimeStepResult as BundleRuntimeStepResult,
    JointControllerCommand as JointControllerCommand,
    JointControllerGains as JointControllerGains,
    PhysicsJointControlMode as PhysicsJointControlMode,
    SceneBundleLoadErrorCode as SceneBundleLoadErrorCode,
    SceneBundleRuntime as SceneBundleRuntime,
    SceneBundleRuntimeLoadResult as SceneBundleRuntimeLoadResult,
    SimulationCompletion as SimulationCompletion,
    SimulationEnvironmentClock as SimulationEnvironmentClock,
    SimulationEnvironmentProgress as SimulationEnvironmentProgress,
    SimulationMicrostepResult as SimulationMicrostepResult,
    SimulationRuntimeInfo as SimulationRuntimeInfo,
    SimulationSnapshot as SimulationSnapshot,
    SimulationStepResult as SimulationStepResult,
)
from .session import (
    SimulationSession as SimulationSession,
    SimulationStepError as SimulationStepError,
)
from .runtime import (
    AsyncSimulationSession as AsyncSimulationSession,
    SimulationRuntimeSpec as SimulationRuntimeSpec,
    RuntimeComponents as RuntimeComponents,
)
from .scene_snapshot import (
    SceneStateOutput as SceneStateOutput,
    SceneSnapshotSync as SceneSnapshotSync,
)
from .providers import (
    BatchPhysicsProvider as BatchPhysicsProvider,
    CompiledSceneArtifact as CompiledSceneArtifact,
    CompiledMuJoCoIpcArtifact as CompiledMuJoCoIpcArtifact,
    MuJoCoWarpProvider as MuJoCoWarpProvider,
    MuJoCoIpcProvider as MuJoCoIpcProvider,
    MuJoCoIpcConfig as MuJoCoIpcConfig,
    RobotBatchSpec as RobotBatchSpec,
    RobotBatchState as RobotBatchState,
    RobotBatchView as RobotBatchView,
    SensorBatchSpec as SensorBatchSpec,
    SensorBatchState as SensorBatchState,
    SensorBatchView as SensorBatchView,
)

class ProviderUnavailableError(RuntimeError): ...

class ProviderCapabilities:
    name: str
    device: str
    device_native: bool
    graph_capture: bool
    masked_reset: bool
    fixed_capacity: bool
    runtime_checkpoint: bool
    exact_contact_wrench: bool
    sensor_batch: bool
    solver_substeps: bool
    graph_capture_reason: str
    reset_scope: str
    def __init__(
        self,
        name: str,
        device: str,
        device_native: bool,
        graph_capture: bool,
        masked_reset: bool,
        fixed_capacity: bool,
        runtime_checkpoint: bool = False,
        exact_contact_wrench: bool = False,
        sensor_batch: bool = False,
        solver_substeps: bool = False,
        graph_capture_reason: str = "",
        reset_scope: str = "full",
    ) -> None: ...

class ProviderPlaySession:
    context: Any
    provider: Any
    fixed_dt: float
    max_sub_steps: int
    close_provider: bool
    def __init__(
        self,
        context: Any,
        provider: Any,
        *,
        fixed_dt: float,
        max_sub_steps: int = ...,
        before_step: Callable[[float], Any] | None = ...,
        reset: Callable[[], None] | None = ...,
        sync_scene: Callable[..., None] | None = ...,
        close_provider: bool = ...,
        contact_roots: dict[int, Any] | None = ...,
        contact_snapshot: Callable[[Any], Any] | None = ...,
        enable_contacts: bool = ...,
    ) -> None: ...
    @property
    def running(self) -> bool: ...
    def start(self) -> ProviderPlaySession: ...
    def set_status(self, status: str) -> None: ...
    def reset(self) -> None: ...
    def sync_scene(self) -> None: ...
    def close(self) -> None: ...
    def __enter__(self) -> ProviderPlaySession: ...
    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> bool: ...

__all__: list[str]
