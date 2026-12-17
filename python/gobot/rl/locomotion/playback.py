"""Policy playback through the shared velocity task and external Play session."""
from pathlib import Path
import numpy as np
import gobot
from . import make_velocity_env
from .heading_hold import HeadingHoldCfg, HeadingHoldController
from .manifest import apply_manifest_runtime_overrides, validate_policy
from gobot.rl.policy import policy_manifest_from_onnx_metadata

class VelocityPolicyPlayback:
    def __init__(self, context, root, cfg, policy_path, *, device='cuda:0', heading_hold=None):
        import onnxruntime as ort
        import torch
        self.session = None
        self.env = None
        self.context = context
        self.cfg = cfg
        self.command = (0., 0., 0.)
        self.last_applied_command = (0., 0., 0.)
        self.last_heading_hold_info = None
        if heading_hold is None or heading_hold is False:
            self.heading_hold_cfg = HeadingHoldCfg(enabled=False)
        elif heading_hold is True:
            self.heading_hold_cfg = HeadingHoldCfg(enabled=True)
        elif isinstance(heading_hold, HeadingHoldCfg):
            self.heading_hold_cfg = heading_hold
        else:
            raise TypeError(f'heading_hold must be None, bool, or HeadingHoldCfg, got {type(heading_hold)!r}')
        self._heading_hold = HeadingHoldController(self.heading_hold_cfg, num_envs=1)
        self.actor = ort.InferenceSession(str(policy_path), providers=['CPUExecutionProvider'])
        manifest = policy_manifest_from_onnx_metadata(self.actor.get_modelmeta().custom_metadata_map)
        if manifest is None:
            raise ValueError('policy has no Gobot manifest')
        apply_manifest_runtime_overrides(cfg, manifest, play=True)
        cfg.command.source = "external"
        cfg.randomize_reset_yaw = False
        cfg.spawn_jitter = 0.
        cfg.command.rel_standing_envs = cfg.command.rel_heading_envs = cfg.command.rel_forward_envs = 0.
        cfg.command.rel_turn_in_place_envs = cfg.command.stand_exit_turn_in_place_prob = cfg.command.stand_exit_run_prob = 0.
        cfg.command.rel_low_speed_straight_envs = cfg.command.rel_low_speed_envs = 0.
        cfg.command.heading_command = False
        cfg.command.resampling_time_range = (1.e9, 1.e9)
        cfg.command.ranges.lin_vel_x = cfg.command.ranges.lin_vel_y = cfg.command.ranges.ang_vel_z = (0., 0.)
        # Compile the active Play clone; only the provider owns simulation state.
        self.env = make_velocity_env(cfg, backend='mujoco-warp', num_envs=1, device=device,
                                     context=context, reuse_scene=True, collect_step_extras=False)
        try:
            validate_policy(manifest, self.env, cfg)
            # Keep reset near the authored origin and camera rather than sampling
            # a distant training cell on each reset.
            origins = self.env.terrain_origins.detach().cpu().numpy()
            cell = int(np.argmin(np.square(origins[:, :2]).sum(axis=1)))
            _, columns = self.env.terrain_grid_shape
            self.env.set_terrain_assignments([cell // columns], [cell % columns], fixed=True)
            self.env.reset()
            self._heading_hold.reset(initial_quaternion=self._base_quaternion())
            links = []
            stack = [root]
            while stack:
                node = stack.pop()
                if node.type_name == 'Link3D':
                    links.append(node)
                stack.extend(node.children)
            self.view = self.env.provider.create_robot_view(robot_name=cfg.robot_name, base_link=cfg.base_link,
                joint_names=cfg.joint_names, link_names=tuple(link.name for link in links),
                scene_context=context, scene_links=tuple(links))
            self.enable_contact_snapshots()
            self.session = gobot.sim.ProviderPlaySession(context, self, fixed_dt=self.env.step_dt,
                reset=self.reset, sync_scene=self.view.sync_scene, close_provider=False).start()
            self.session.set_status("Running")
            self.session.sync_scene()
        except Exception:
            self.close()
            raise

    @property
    def provider(self):
        return self.env.provider if self.env is not None else None

    @property
    def capabilities(self):
        provider = self.provider
        return provider.capabilities if provider is not None else None

    @property
    def capacities(self):
        provider = self.provider
        return provider.capacities if provider is not None else {}

    @property
    def num_envs(self) -> int:
        provider = self.provider
        return int(provider.num_envs) if provider is not None else 0

    @property
    def graph_captured(self) -> bool:
        provider = self.provider
        return bool(provider.graph_captured) if provider is not None else False

    @property
    def controlled_joint_count(self) -> int:
        return len(self.cfg.joint_names)

    def enable_contact_snapshots(self) -> None:
        provider = self.provider
        if provider is not None and callable(getattr(provider, "enable_contact_snapshots", None)):
            provider.enable_contact_snapshots()

    def contact_snapshot(self, environments):
        provider = self.provider
        if provider is None:
            return None
        capture = getattr(provider, "contact_snapshot", None)
        return capture(environments) if callable(capture) else None
    def _base_quaternion(self):
        quat = self.env.locomotion_state()['base_quaternion']
        if hasattr(quat, 'detach'):
            quat = quat.detach().cpu().numpy()
        return np.asarray(quat, dtype=np.float64)

    @property
    def heading_hold_enabled(self) -> bool:
        return self._heading_hold.enabled

    def set_heading_hold(self, enabled: bool) -> bool:
        state = self._heading_hold.set_enabled(bool(enabled))
        if state and self.env is not None:
            self._heading_hold.reset(initial_quaternion=self._base_quaternion())
        return state

    def step(self, *, nsteps=1):
        import torch
        for _ in range(nsteps):
            if self._heading_hold.enabled:
                applied, info = self._heading_hold.apply(
                    self.command,
                    quaternion=self._base_quaternion(),
                )
                self.last_heading_hold_info = info
                self.last_applied_command = tuple(float(v) for v in applied)
                self.env.set_command(applied)
            else:
                self.last_heading_hold_info = None
                self.last_applied_command = tuple(float(v) for v in self.command)
                self.env.set_command(self.command)
            observation = self.env.get_observations()['actor'].detach().cpu().numpy()
            action = self.actor.run(None, {self.actor.get_inputs()[0].name: observation})[0]
            self.env.step(action)
    def reset(self):
        self.env.reset()
        self._heading_hold.reset(initial_quaternion=self._base_quaternion())
    def close(self):
        session, self.session = self.session, None
        if session is not None:
            session.close()
        env, self.env = self.env, None
        if env is not None:
            env.close()
