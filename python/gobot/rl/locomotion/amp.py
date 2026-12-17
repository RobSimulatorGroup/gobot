"""PPO with legacy two-head or 5-class conditional adversarial locomotion prior.

AMP losses follow Peng et al., SIGGRAPH 2021, equations 7-8. Dynamics remain in
Gobot's scene-compiled simulation; the discriminator is a training-only module.
"""
from __future__ import annotations
from dataclasses import asdict
import torch
from torch import nn
import torch.nn.functional as F
from tensordict import TensorDict
from rsl_rl.algorithms import PPO
from rsl_rl.utils import check_nan
from .motion import (
    CONDITIONAL_AMP_LABEL_NAMES,
    CONDITIONAL_AMP_NUM_CLASSES,
    MotionDataset,
    MotionPriorCfg,
    resolve_conditional_amp_conditioning,
)
from .symmetry import MotionFeatureMirrorSpec


def _build_discriminator(input_dim: int, hidden_dims: tuple[int, ...], output_dim: int, activation: str) -> nn.Sequential:
    act_cls = nn.ELU if activation == "elu" else nn.ReLU
    layers: list[nn.Module] = []
    in_dim = int(input_dim)
    for hidden in hidden_dims:
        layers.append(nn.Linear(in_dim, int(hidden)))
        layers.append(act_cls())
        in_dim = int(hidden)
    layers.append(nn.Linear(in_dim, int(output_dim)))
    return nn.Sequential(*layers)


class MotionPriorPPO(PPO):
    def __init__(self, *args, motion_prior_cfg=None, **kwargs):
        self.prior_cfg = MotionPriorCfg(**motion_prior_cfg)
        super().__init__(*args, **kwargs)
        cfg = self.prior_cfg
        self.reference = MotionDataset(
            cfg.dataset,
            device=self.device,
            seed=cfg.seed,
            tolerances=(cfg.speed_tolerance, cfg.lateral_tolerance, cfg.yaw_tolerance),
        )
        self._is_conditional = cfg.prior_mode == "conditional_v1"
        if self._is_conditional:
            if self.reference.schema != "gobot_motion_v3":
                raise ValueError("conditional_v1 motion prior requires a gobot_motion_v3 dataset")
            self._feature_dim = int(self.reference.feature_spec.dim)
            self._num_classes = CONDITIONAL_AMP_NUM_CLASSES
            disc_in = 2 * (self._feature_dim + self._num_classes)
            self.discriminator = _build_discriminator(disc_in, cfg.hidden_dims, 1, cfg.activation).to(self.device)
            trunk_params = list(self.discriminator[:-1].parameters())
            head_params = list(self.discriminator[-1].parameters())
            param_groups = [
                {"params": trunk_params, "weight_decay": float(cfg.trunk_weight_decay)},
                {"params": head_params, "weight_decay": float(cfg.head_weight_decay)},
            ]
            self.disc_optimizer = torch.optim.Adam(param_groups, lr=cfg.learning_rate)
            self._motion_mirror = (
                MotionFeatureMirrorSpec.from_feature_spec(self.reference.feature_spec)
                if cfg.mirror_discriminator_batches
                else None
            )
            self._reset_conditional_rollout_stats()
        else:
            if self.reference.schema != "gobot_motion_v2":
                raise ValueError("legacy_two_head motion prior requires a gobot_motion_v2 dataset")
            self._feature_dim = int(self.reference.feature_spec.dim)
            self._num_classes = 2
            self.discriminator = _build_discriminator(
                self.reference.pairs.shape[1], cfg.hidden_dims, 2, cfg.activation
            ).to(self.device)
            self.disc_optimizer = torch.optim.Adam(self.discriminator.parameters(), lr=cfg.learning_rate)
            self._motion_mirror = None
        self.replay = torch.empty(cfg.replay_capacity, self.reference.pairs.shape[1], device=self.device)
        self.replay_gait = torch.empty(cfg.replay_capacity, dtype=torch.long, device=self.device)
        self.replay_size = self.replay_cursor = 0
        self.motion_reward_mean = 0.0
        self.style_raw_mean = 0.0
        self.update_count = 0
        self.replay_command = torch.empty(cfg.replay_capacity, 3, device=self.device)

    def _reset_conditional_rollout_stats(self):
        self._cond_mode_counts = torch.zeros(CONDITIONAL_AMP_NUM_CLASSES, dtype=torch.float64, device=self.device)
        self._cond_supported_counts = torch.zeros(CONDITIONAL_AMP_NUM_CLASSES, dtype=torch.float64, device=self.device)
        self._cond_style_raw_sums = torch.zeros(CONDITIONAL_AMP_NUM_CLASSES, dtype=torch.float64, device=self.device)
        self._cond_style_rew_rate_sums = torch.zeros(CONDITIONAL_AMP_NUM_CLASSES, dtype=torch.float64, device=self.device)
        self._cond_braking_count = 0.0
        self._cond_total_count = 0.0
        self._cond_addition_sum = 0.0
        self._cond_valid_count = 0.0

    def _normalize(self, pairs):
        return ((pairs - self.reference.mean) / self.reference.std).clamp(-10, 10)

    def _normalize_frame(self, frames):
        return ((frames - self.reference.mean) / self.reference.std).clamp(-10.0, 10.0)

    def _conditional_disc_input(self, pairs, mode_ids):
        d = self._feature_dim
        s0 = self._normalize_frame(pairs[:, :d])
        s1 = self._normalize_frame(pairs[:, d:])
        oh = F.one_hot(mode_ids.long(), num_classes=self._num_classes).to(dtype=s0.dtype)
        return torch.cat((s0, oh, s1, oh), dim=-1)

    def _remember(self, pair, gait, command):
        count = min(len(pair), len(self.replay))
        ids = (torch.arange(count, device=self.device) + self.replay_cursor) % len(self.replay)
        self.replay[ids] = pair[-count:]
        self.replay_gait[ids] = gait[-count:]
        self.replay_command[ids] = command[-count:]
        self.replay_cursor = (self.replay_cursor + count) % len(self.replay)
        self.replay_size = min(len(self.replay), self.replay_size + count)

    def _process_env_step_conditional(self, obs, rewards, dones, extras):
        pair = extras["motion_pair"]
        state = extras["transition_state"]
        command = state["command"]
        cfg = self.prior_cfg
        lin_b = state["base_linear_velocity_body"]
        ang_b = state["base_angular_velocity_body"]
        actual_vel = torch.stack((lin_b[:, 0], lin_b[:, 1], ang_b[:, 2]), dim=-1)
        mode_ids, match_cmd, braking = resolve_conditional_amp_conditioning(
            command,
            actual_velocity=actual_vel,
            pre_stop_command=state.get("pre_stop_command"),
            stop_time=state.get("stop_time"),
            gait_active=state.get("gait_active"),
            gait_weight=state.get("gait_weight"),
            stand_threshold=cfg.stand_threshold,
            run_speed=cfg.run_speed,
            stop_label_hold_time=cfg.stop_label_hold_time,
        )
        done_bool = dones.bool()
        supported = self.reference.supported_for(mode_ids, match_cmd)
        valid = (~done_bool) & supported
        step_dt = float(cfg.step_dt if cfg.step_dt is not None else self.reference.dt)

        with torch.no_grad():
            self._cond_total_count += float(len(mode_ids))
            self._cond_braking_count += float(braking.sum())
            ones = torch.ones_like(mode_ids, dtype=torch.float64)
            self._cond_mode_counts.scatter_add_(0, mode_ids, ones)
            self._cond_supported_counts.scatter_add_(0, mode_ids, supported.to(torch.float64))

            if cfg.weight == 0.0 and cfg.fall_penalty == 0.0 and not cfg.terminal_value_bootstrap:
                self.motion_reward_mean = 0.0
                self.style_raw_mean = 0.0
                super().process_env_step(obs, rewards, dones, extras)
                return

            score = self.discriminator(self._conditional_disc_input(pair, mode_ids)).squeeze(-1)
            style = (1.0 - 0.25 * (score - 1.0).square()).clamp(min=0.0)
            if cfg.terrain_level_scaling and "terrain_level" in state:
                level_weight = 1.0 - 0.75 * (state["terrain_level"].float() / 9.0).clamp(0.0, 1.0)
            else:
                level_weight = 1.0
            ramp = min(1.0, getattr(self, "update_count", 0) / max(cfg.warmup_updates, 1))
            style_rate = cfg.weight * ramp * style * valid.float() * level_weight
            addition = style_rate * step_dt
            self.motion_reward_mean = float(addition.mean())
            self.style_raw_mean = float(style[valid].mean()) if bool(valid.any()) else 0.0
            self._cond_addition_sum += float(addition.sum())
            self._cond_valid_count += float(valid.sum())
            self._cond_style_raw_sums.scatter_add_(0, mode_ids, (style * valid.float()).to(torch.float64))
            self._cond_style_rew_rate_sums.scatter_add_(0, mode_ids, style_rate.to(torch.float64))
            if cfg.weight > 0.0 and bool(valid.any()):
                self._remember(pair[valid], mode_ids[valid], match_cmd[valid])

        timeouts = extras.get("time_outs", torch.zeros_like(dones)).bool()
        terminated = extras.get("terminated", done_bool & ~timeouts).bool()
        combined = rewards + addition
        if cfg.fall_penalty > 0.0:
            combined = combined - cfg.fall_penalty * terminated.float()
        if cfg.terminal_value_bootstrap:
            with torch.no_grad():
                if bool(timeouts.any()):
                    final = TensorDict(extras["final_observation"], batch_size=[len(rewards)], device=self.device)[timeouts]
                    check_nan(final, combined[timeouts], dones[timeouts])
                    combined[timeouts] += self.gamma * self.critic(final).squeeze(-1)
            super().process_env_step(obs, combined, dones, {k: v for k, v in extras.items() if k != "time_outs"})
        else:
            super().process_env_step(obs, combined, dones, extras)

    def process_env_step(self, obs, rewards, dones, extras):
        if getattr(self, "_is_conditional", False):
            self._process_env_step_conditional(obs, rewards, dones, extras)
            return
        pair = extras["motion_pair"]
        state = extras["transition_state"]
        command = state["command"]
        cfg = self.prior_cfg
        blend = ((command[:, 0] - cfg.run_blend_start) / (cfg.run_blend_end - cfg.run_blend_start)).clamp(0, 1)
        with torch.no_grad():
            score = self.discriminator(self._normalize(pair))
            style = (1 - .25 * (score - 1).square()).clamp(min=0)
            if hasattr(self.reference, "supported_heads"):
                style = style * self.reference.supported_heads(command)
            style = style[:, 0] * (1 - blend) + style[:, 1] * blend
            active = (command[:, 0] >= .2) & (command[:, 1].abs() <= .15) & (command[:, 2].abs() <= .35)
            level_weight = (
                1 - .75 * (state["terrain_level"].float() / 9).clamp(0, 1)
                if getattr(cfg, "terrain_level_scaling", True)
                else 1.0
            )
            ramp = min(1., getattr(self, 'update_count', 0) / max(cfg.warmup_updates, 1))
            step_dt = float(cfg.step_dt) if getattr(cfg, "step_dt", None) is not None else 0.02
            addition = cfg.weight * step_dt * ramp * style * active * level_weight
            self.motion_reward_mean = float(addition.mean())
            self.style_raw_mean = float(style[active].mean()) if bool(active.any()) else 0.
            gait = (torch.rand(blend.shape, device=self.device, generator=self.reference.generator) < blend).long()
            if bool(active.any()):
                self._remember(pair[active], gait[active], command[active])
        # Terminal-state bootstrapping belongs to this explicit motion-prior
        # extension. The standard velocity baseline uses unmodified RSL-RL PPO.
        timeouts = extras.get('time_outs', torch.zeros_like(dones)).bool()
        terminated = extras.get('terminated', dones & ~timeouts)
        combined = rewards + addition - cfg.fall_penalty * terminated.bool()
        if getattr(cfg, "terminal_value_bootstrap", True):
            with torch.no_grad():
                if bool(timeouts.any()):
                    final = TensorDict(extras['final_observation'], batch_size=[len(rewards)], device=self.device)[timeouts]
                    check_nan(final, combined[timeouts], dones[timeouts])
                    combined[timeouts] += self.gamma * self.critic(final).squeeze(-1)
            super().process_env_step(obs, combined, dones, {k: v for k, v in extras.items() if k != 'time_outs'})
        else:
            super().process_env_step(obs, combined, dones, extras)

    def _collect_conditional_metrics(self) -> dict[str, float]:
        total = max(self._cond_total_count, 1.0)
        mode_counts = self._cond_mode_counts.detach().cpu().tolist()
        sup_counts = self._cond_supported_counts.detach().cpu().tolist()
        raw_sums = self._cond_style_raw_sums.detach().cpu().tolist()
        rew_sums = self._cond_style_rew_rate_sums.detach().cpu().tolist()
        out: dict[str, float] = {
            "AMP/braking_hold_frac": float(self._cond_braking_count / total),
            "AMP/supported_frac_all": float(sum(sup_counts) / total),
            "AMP/valid_frac_all": float(self._cond_valid_count / total),
            "amp_reward": float(self._cond_addition_sum / total),
            "amp_style_raw": float(sum(raw_sums) / max(self._cond_valid_count, 1.0)) if self._cond_valid_count > 0.0 else 0.0,
        }
        for idx, name in enumerate(CONDITIONAL_AMP_LABEL_NAMES):
            mc = float(mode_counts[idx])
            sc = float(sup_counts[idx])
            out[f"AMP/mode_frac/{name}"] = float(mc / total)
            out[f"AMP/supported_frac/{name}"] = float(sc / mc) if mc > 0.0 else 0.0
            out[f"AMP/style_raw/{name}"] = float(raw_sums[idx] / sc) if sc > 0.0 else 0.0
            out[f"AMP/style_reward_rate/{name}"] = float(rew_sums[idx] / mc) if mc > 0.0 else 0.0
        self._reset_conditional_rollout_stats()
        return out

    def _update_conditional(self, result):
        cond_metrics = self._collect_conditional_metrics()
        cfg = self.prior_cfg
        if cfg.weight == 0 or self.replay_size == 0:
            return {
                **result,
                "amp": 0.0,
                "amp_expert_score": 0.0,
                "amp_policy_score": 0.0,
                "amp_grad_pen": 0.0,
                "AMP/disc_mirror_score_diff": 0.0,
                **cond_metrics,
            }
        loss_sum = real_sum = fake_sum = gp_sum = mirror_diff_sum = 0.0
        effective_updates = 0
        d = self._feature_dim
        use_mirror = self._motion_mirror is not None
        draw_size = max(1, cfg.batch_size // 2) if use_mirror else cfg.batch_size

        for step_idx in range(cfg.updates_per_iteration):
            ids = torch.randint(self.replay_size, (draw_size,), device=self.device, generator=self.reference.generator)
            labels = self.replay_gait[ids]
            real, supported = self.reference.sample_matching(labels, self.replay_command[ids])
            if not bool(supported.any()):
                continue
            ids = ids[supported]
            labels = labels[supported]
            real = real[supported]
            fake_raw = self.replay[ids]

            if use_mirror:
                real_mir = self._motion_mirror.mirror_pair(real)
                fake_mir = self._motion_mirror.mirror_pair(fake_raw)
                real = torch.cat((real, real_mir), dim=0)
                fake_raw = torch.cat((fake_raw, fake_mir), dim=0)
                labels = torch.cat((labels, labels), dim=0)

            if step_idx == 0:
                with torch.no_grad():
                    mixture = torch.cat((real.reshape(-1, d), fake_raw.reshape(-1, d)), dim=0)
                    mean = mixture.mean(0)
                    variance = mixture.var(0, unbiased=False)
                    delta = mean - self.reference.mean
                    running_var = 0.99 * self.reference.std.square() + 0.01 * variance + 0.0099 * delta.square()
                    self.reference.mean.lerp_(mean, 0.01)
                    self.reference.std.copy_(running_var.sqrt().clamp_min(0.05))

            real_s0 = self._normalize_frame(real[:, :d]).detach().requires_grad_(True)
            real_s1 = self._normalize_frame(real[:, d:]).detach().requires_grad_(True)
            oh = F.one_hot(labels, num_classes=self._num_classes).to(dtype=real_s0.dtype)
            real_in = torch.cat((real_s0, oh, real_s1, oh), dim=-1)
            real_score = self.discriminator(real_in).squeeze(-1)
            fake_score = self.discriminator(self._conditional_disc_input(fake_raw, labels)).squeeze(-1)
            g0, g1 = torch.autograd.grad(real_score.sum(), (real_s0, real_s1), create_graph=True)
            gp_val = (g0.square().sum(1) + g1.square().sum(1)).mean()
            loss = 0.5 * ((real_score - 1.0).square().mean() + (fake_score + 1.0).square().mean())
            loss = loss + 0.5 * cfg.gradient_penalty * gp_val
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("non-finite AMP discriminator loss")
            self.disc_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.discriminator.parameters(), 1.0)
            self.disc_optimizer.step()

            loss_sum += float(loss.detach())
            real_sum += float(real_score.detach().mean())
            fake_sum += float(fake_score.detach().mean())
            gp_sum += float(gp_val.detach())
            if use_mirror:
                half = len(fake_raw) // 2
                with torch.no_grad():
                    post_scores = self.discriminator(self._conditional_disc_input(fake_raw, labels)).squeeze(-1)
                    mirror_diff_sum += float((post_scores[:half] - post_scores[half:]).abs().mean())
            effective_updates += 1

        denom = float(max(effective_updates, 1))
        result.update(
            amp=loss_sum / denom,
            amp_expert_score=real_sum / denom,
            amp_policy_score=fake_sum / denom,
            amp_grad_pen=gp_sum / denom,
            **{"AMP/disc_mirror_score_diff": mirror_diff_sum / denom},
            **cond_metrics,
        )
        return result

    def update(self):
        result = super().update()
        self.update_count += 1
        if getattr(self, "_is_conditional", False):
            return self._update_conditional(result)
        if self.prior_cfg.weight == 0 or self.replay_size == 0:
            return {**result, "amp": 0., "amp_reward": 0.}
        loss_sum = real_sum = fake_sum = 0.
        cfg = self.prior_cfg
        for _ in range(cfg.updates_per_iteration):
            ids = torch.randint(self.replay_size, (cfg.batch_size,), device=self.device, generator=self.reference.generator)
            labels = self.replay_gait[ids]
            real, supported = self.reference.sample_matching(labels, self.replay_command[ids])
            if not bool(supported.any()):
                continue
            ids, labels, real = ids[supported], labels[supported], real[supported]
            fake_raw = self.replay[ids]
            # Both distributions must set the feature scale. Expert-only scaling
            # lets constant mocap wrists trivially identify every noisy policy.
            with torch.no_grad():
                mixture = torch.cat((real, fake_raw), 0)
                mean = mixture.mean(0)
                variance = mixture.var(0, unbiased=False)
                delta = mean - self.reference.mean
                running_var = .99 * self.reference.std.square() + .01 * variance + .0099 * delta.square()
                if _ == 0:
                    self.reference.mean.lerp_(mean, .01)
                    self.reference.std.copy_(running_var.sqrt().clamp_min(.05))
            real = self._normalize(real).detach().requires_grad_(True)
            fake = self._normalize(fake_raw)
            rows = torch.arange(len(real), device=self.device)
            real_score = self.discriminator(real)[rows, labels]
            fake_score = self.discriminator(fake)[rows, self.replay_gait[ids]]
            gradient = torch.autograd.grad(real_score.sum(), real, create_graph=True)[0]
            loss = .5 * ((real_score - 1).square().mean() + (fake_score + 1).square().mean())
            loss = loss + .5 * cfg.gradient_penalty * gradient.square().sum(1).mean()
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("non-finite AMP discriminator loss")
            self.disc_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.discriminator.parameters(), 1.)
            self.disc_optimizer.step()
            loss_sum += float(loss.detach())
            real_sum += float(real_score.detach().mean())
            fake_sum += float(fake_score.detach().mean())
        result.update(amp=loss_sum / cfg.updates_per_iteration,
                      amp_expert_score=real_sum / cfg.updates_per_iteration,
                      amp_policy_score=fake_sum / cfg.updates_per_iteration,
                      amp_reward=self.motion_reward_mean, amp_style_raw=self.style_raw_mean)
        return result

    def save(self):
        return {**super().save(), "motion_prior": {
            "cfg": asdict(self.prior_cfg), "ppo_learning_rate": self.learning_rate, "dataset_digest": self.reference.digest,
            "discriminator": self.discriminator.state_dict(), "optimizer": self.disc_optimizer.state_dict(),
            "mean": self.reference.mean, "std": self.reference.std,
            "replay": self.replay[:self.replay_size].clone(), "replay_gait": self.replay_gait[:self.replay_size].clone(),
            "replay_size": self.replay_size, "replay_cursor": self.replay_cursor,
            "replay_command": self.replay_command[:self.replay_size].clone(), "update_count": self.update_count,
            "sampler_signature": self.reference.sampler_signature,
            "sampler_rng": self.reference.generator.get_state(),
        }}

    def load(self, loaded_dict, load_cfg=None, strict=True):
        restored = super().load(loaded_dict, load_cfg, strict)
        saved = loaded_dict.get("motion_prior")
        if saved is None:
            raise ValueError("AMP resume requires discriminator and replay state")
        if saved.get("sampler_signature") != self.reference.sampler_signature:
            raise ValueError("AMP sampler configuration changed; use an explicit fork")
        if saved["dataset_digest"] != self.reference.digest:
            raise ValueError("AMP checkpoint motion dataset mismatch")
        if len(saved["replay"]) > len(self.replay):
            raise ValueError("AMP resume replay capacity is smaller than saved buffer")
        self.learning_rate = float(saved.get("ppo_learning_rate", self.learning_rate))
        self.discriminator.load_state_dict(saved["discriminator"])
        self.disc_optimizer.load_state_dict(saved["optimizer"])
        self.reference.mean.copy_(saved["mean"]); self.reference.std.copy_(saved["std"])
        self.replay_size = int(saved["replay_size"])
        self.replay_cursor = int(saved["replay_cursor"])
        self.replay[:self.replay_size] = saved["replay"]
        self.replay_gait[:self.replay_size] = saved["replay_gait"]
        self.replay_command[:self.replay_size] = saved["replay_command"]
        self.update_count = int(saved["update_count"])
        self.reference.generator.set_state(saved["sampler_rng"].cpu())
        return restored
