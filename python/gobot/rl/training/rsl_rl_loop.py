"""Shared RSL-RL rollout, GAE, error-synchronization, and PPO update step."""
from __future__ import annotations

import time
import torch


def update_policy(algorithm, environment, observation, steps, record=None, distributed=None, timings=None):
    """Use RSL-RL's rollout, GAE and PPO update without modifying the optimizer."""
    from rsl_rl.utils import check_nan

    def clock():
        device = getattr(environment, "device", "cpu")
        if str(device).startswith("cuda"):
            torch.cuda.synchronize(device)
        return time.monotonic()

    started = clock() if timings is not None else 0.0
    error = None
    try:
        with torch.inference_mode():
            for _ in range(steps):
                action = algorithm.act(observation)
                observation, reward, done, extras = environment.step(action)
                check_nan(observation, reward, done)
                algorithm.process_env_step(observation, reward, done, extras)
                if record is not None:
                    record(action, reward, done, extras)
            collected = clock() if timings is not None else 0.0
            algorithm.compute_returns(observation)
    except Exception as caught:
        error = caught
    if distributed is not None:
        distributed.check_error(error, phase="rollout")
    elif error is not None:
        raise error
    losses = algorithm.update()
    if timings is not None:
        timings.update(collection_s=collected - started, learning_s=clock() - collected)
    return observation, losses


__all__ = ["update_policy"]
