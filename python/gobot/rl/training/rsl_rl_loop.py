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
    explained_variance = None
    storage = getattr(algorithm, "storage", None)
    if (
        storage is not None
        and hasattr(storage, "returns")
        and hasattr(storage, "values")
    ):
        with torch.no_grad():
            returns = storage.returns.detach().reshape(-1).float()
            values = storage.values.detach().reshape(-1).float()
            if returns.numel() > 1:
                var_returns = torch.var(returns, unbiased=False)
                if bool(torch.isfinite(var_returns)) and float(var_returns) > 1.0e-8:
                    ev = 1.0 - torch.var(returns - values, unbiased=False) / var_returns
                    if bool(torch.isfinite(ev)):
                        explained_variance = float(ev.item())
    losses = algorithm.update()
    if explained_variance is not None and "explained_variance" not in losses:
        losses = {**losses, "explained_variance": explained_variance}
    if timings is not None:
        timings.update(collection_s=collected - started, learning_s=clock() - collected)
    return observation, losses


__all__ = ["update_policy"]
