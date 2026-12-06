"""Compatibility re-export of shared PPO process coordination."""
from __future__ import annotations

from gobot.rl.common.distributed import cpu_state
from gobot.rl.training.distributed import DistributedTraining

__all__ = ["DistributedTraining", "cpu_state"]
