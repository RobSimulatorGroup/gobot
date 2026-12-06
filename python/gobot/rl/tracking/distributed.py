"""Tracking coordination; RSL-RL owns synchronous PPO gradients/normalizers."""

from dataclasses import replace

from gobot.rl.common.distributed import cpu_state, state_digest
from gobot.rl.training.distributed import DistributedTraining


def resolve_config(cfg, group):
    local = replace(cfg, device=group.device, seed=cfg.seed + group.rank)
    local.validate()
    return local


__all__ = ["DistributedTraining", "cpu_state", "resolve_config", "state_digest"]
