"""Worker-owned policy inference and physics for the SuperMimic editor player."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import torch

from gobot.rl.kinematics import SceneKinematics
from gobot.rl.supermimic.config import Config
from gobot.rl.supermimic.env import SceneKinematicsAdapter, TrackingEnv
from gobot.rl.supermimic.evaluate import FrozenPolicy


def resolve_device_and_backend(device: str = "auto", backend: str | None = None) -> tuple[str, str]:
    """Select the lowest-latency backend for single-robot live editor playback.

    For ``num_envs=1`` without CUDA graph capture, ``mujoco-cpu`` starts ~5x
    faster and sustains full 50 Hz realtime playback, whereas ungraphed
    ``mujoco-warp`` incurs per-step kernel launch overhead. Explicit ``cuda``
    devices or ``backend="mujoco-warp"`` still select GPU Warp when available.
    """
    if device == "auto":
        if backend == "mujoco-warp":
            has_warp = importlib.util.find_spec("mujoco_warp") is not None
            if torch.cuda.is_available() and has_warp:
                return "cuda:0", "mujoco-warp"
            return "cpu", "mujoco-cpu"
        return "cpu", backend or "mujoco-cpu"
    chosen_backend = backend or ("mujoco-warp" if str(device).startswith("cuda") else "mujoco-cpu")
    return str(device), chosen_backend


class SuperMimicPolicy:
    """AsyncSimulationSession provider cycling through SuperMimic showcase motions."""

    num_envs = 1

    def __init__(
        self,
        checkpoint,
        library,
        project_path,
        *,
        scene: str = "res://g1_29dof_flat_scene.jscn",
        device: str = "auto",
        backend: str | None = None,
        clip_index: int = 0,
        auto_cycle: bool = True,
        hold_seconds: float = 0.4,
    ):
        self.checkpoint_path = Path(checkpoint)
        self.library_path = Path(library)
        self.project_path = Path(project_path)
        self.scene = scene
        self.auto_cycle = bool(auto_cycle)

        chosen_device, chosen_backend = resolve_device_and_backend(device, backend)
        self.env = self._build_env(chosen_device, chosen_backend, fallback_cpu=(device == "auto"))
        try:
            ck = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
            self.policy = FrozenPolicy(ck, self.env)
            if (
                ck["identity"]["profile"] != self.env.profile_digest
                or ck["identity"]["scene"] != self.env.batch.artifact.content_digest
            ):
                raise ValueError("SuperMimic policy checkpoint does not match the scene/profile")
            del ck

            self.fixed_time_step = self.env.step_dt
            self.hold_limit = max(0, int(round(float(hold_seconds) / self.fixed_time_step)))
            self.names = self.env.batch.presentation_link_names
            p = self.env.profile
            self.ref_fk = SceneKinematicsAdapter(
                SceneKinematics(
                    self.env.batch.snapshot,
                    robot_name=p["robot_name"],
                    base_link=p["base_link"],
                    joint_names=self.env.joint_names,
                    tracked_links=self.names,
                    device=self.env.device,
                )
            )
            self.env.batch.enable_contact_snapshots()
            self._last_robot_view_joint_count = 29

            ends = self.env.motion.motion_ends.cpu().numpy().astype(np.int64)
            starts = np.concatenate(([0], ends[:-1]))
            self.clip_starts = starts
            self.clip_ends = ends
            self.clip_lengths = ends - starts
            self.num_clips = len(ends)
            self.initial_clip = int(clip_index) % self.num_clips
            self.clip_index = self.initial_clip
            self.empty_ids = torch.empty(0, dtype=torch.long, device=self.env.device)
            self.zero_ids = torch.zeros(1, dtype=torch.long, device=self.env.device)
            self.reset([True])
        except BaseException:
            self.env.close()
            raise

    def _build_env(self, device: str, backend: str, *, fallback_cpu: bool) -> TrackingEnv:
        def _make(dev: str, bkd: str) -> TrackingEnv:
            cfg = Config(
                project=self.project_path,
                scene=self.scene,
                library=self.library_path,
                backend=bkd,
                device=dev,
                num_envs=1,
                domain_randomization=False,
                reset_noise=False,
                sampling_mode="start",
                episode_length_s=1.0e9,
                compile=False,
                capture_graphs=False,
                capture_updates=False,
                verify_data=True,
                nconmax=128,
                njmax=500,
            )
            return TrackingEnv(cfg)

        try:
            return _make(device, backend)
        except Exception:
            if not fallback_cpu or backend == "mujoco-cpu":
                raise
            return _make("cpu", "mujoco-cpu")

    @property
    def capabilities(self):
        from gobot.sim import ProviderCapabilities

        is_cuda = str(self.env.device).startswith("cuda")
        return ProviderCapabilities(
            name="SuperMimic Showcase",
            device=self.env.device,
            device_native=is_cuda,
            graph_capture=False,
            masked_reset=True,
            fixed_capacity=True,
        )

    @property
    def graph_captured(self):
        return False

    @property
    def capacities(self):
        return dict(nconmax=self.env.cfg.nconmax, njmax=self.env.cfg.njmax)

    def _poses_from_state(self, state: torch.Tensor) -> np.ndarray:
        pos, quat_wxyz, _, _ = self.ref_fk(
            state[:, :3],
            state[:, 3:7],
            state[:, 7:36],
            state[:, 36:39],
            state[:, 39:42],
            state[:, 42:],
        )
        quat_xyzw = quat_wxyz[..., (1, 2, 3, 0)]
        return torch.cat((pos, quat_xyzw), -1).cpu().numpy()

    def _reference_poses(self, frame_index: int) -> np.ndarray:
        indices = torch.tensor([frame_index], dtype=torch.long, device=self.env.device)
        return self._poses_from_state(self.env.motion.full_state(indices))

    def _start_clip(self, index: int) -> None:
        self.clip_index = int(index) % self.num_clips
        start_frame = int(self.clip_starts[self.clip_index])
        self.state = self.env.reset(frames=[start_frame])
        self.policy.history = None
        self.reset_ids = self.zero_ids
        self.steps = 0
        self.reward_sum = 0.0
        self.pelvis_error = 0.0
        self.finished = False
        self.failed = False
        self.hold_ticks = 0
        policy_poses = self.env.batch.read_presentation_poses().cpu().numpy().copy()
        ref_poses = self._reference_poses(start_frame)
        self._publish(policy_poses, ref_poses)

    def _publish(self, policy_poses: np.ndarray, ref_poses: np.ndarray) -> None:
        clip_frames = int(self.clip_lengths[self.clip_index])
        duration = max(1, clip_frames - 1) * self.fixed_time_step
        mean_return = (self.reward_sum / (0.1 * self.steps)) if self.steps > 0 else 1.0
        self.arrays = dict(
            policy=policy_poses,
            reference=ref_poses,
            status=np.array(
                [
                    [
                        float(self.clip_index),
                        float(self.num_clips),
                        float(self.steps),
                        self.steps * self.fixed_time_step,
                        duration,
                        self.pelvis_error,
                        mean_return,
                        float(self.finished),
                        float(self.failed),
                    ]
                ],
                dtype=np.float64,
            ),
        )

    @torch.inference_mode()
    def reset(self, mask):
        if not any(mask):
            return
        self._start_clip(self.initial_clip)

    @torch.inference_mode()
    def step(self, *, nsteps=1):
        for _ in range(nsteps):
            if self.finished:
                if not self.auto_cycle:
                    break
                if self.hold_ticks > 0:
                    self.hold_ticks -= 1
                    continue
                self._start_clip((self.clip_index + 1) % self.num_clips)
                continue

            actions = self.policy(self.env, self.state, self.reset_ids)
            self.reset_ids = self.empty_ids
            state, reward, term, trunc, info = self.env.step(actions)
            self.state = state
            self.steps += 1
            self.reward_sum += float(reward[0])

            target_frame = int(info["target_frame"][0])
            ref_poses = self._reference_poses(target_frame)
            done = bool(term[0] or trunc[0])
            if done:
                # Render the true pre-reset terminal landing pose without 1-frame flicker.
                policy_poses = self._poses_from_state(info["terminal_state"])
                self.failed = bool(term[0])
                self.finished = True
                self.hold_ticks = self.hold_limit
            else:
                policy_poses = self.env.batch.read_presentation_poses().cpu().numpy().copy()

            self.pelvis_error = float(np.linalg.norm(ref_poses[0, 0, :3] - policy_poses[0, 0, :3]))
            self._publish(policy_poses, ref_poses)

    def contact_snapshot(self, environments):
        return self.env.batch.contact_snapshot(environments)

    def close(self):
        self.env.close()


def create(
    checkpoint,
    library,
    project_path,
    *,
    scene="res://g1_29dof_flat_scene.jscn",
    device="auto",
    backend=None,
    clip_index=0,
    auto_cycle=True,
    hold_seconds=0.4,
):
    return SuperMimicPolicy(
        checkpoint,
        library,
        project_path,
        scene=scene,
        device=device,
        backend=backend,
        clip_index=clip_index,
        auto_cycle=auto_cycle,
        hold_seconds=hold_seconds,
    )
