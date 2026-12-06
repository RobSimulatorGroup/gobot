"""Low-level, algorithm-agnostic PyTorch distributed primitives.

Dependency boundary: belongs to ``gobot.rl.common`` and may depend only on the
Python standard library, NumPy, PyTorch, and core ``gobot`` APIs.
"""

from __future__ import annotations

import hashlib
import os

import torch
import torch.distributed as dist


def parse_torchrun_env(device: str) -> tuple[str, int, int, int]:
    """Resolve ``(device, rank, local_rank, world_size)`` from torchrun env vars.

    When ``WORLD_SIZE == 1`` (or unset), ``RANK`` and ``LOCAL_RANK`` are ignored
    and default to ``0`` so stale single-process environment variables never break
    local runs.
    """
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0")) if world > 1 else 0
    local = int(os.environ.get("LOCAL_RANK", "0")) if world > 1 else 0
    if world < 1 or not 0 <= rank < world or local < 0:
        raise ValueError("invalid torchrun rank or world size")
    if device.startswith("cuda") and world > 1:
        device = f"cuda:{local}"
    return device, rank, local, world


def cpu_state(value):
    """Keep gathered checkpoints off peer GPUs and independent of live buffers."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_state(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(cpu_state(item) for item in value)
    return value


def state_digest(state) -> str:
    """Compute a deterministic SHA-256 digest of a nested tensor/Python state."""
    digest = hashlib.sha256()

    def visit(value):
        if torch.is_tensor(value):
            v = value.detach().cpu().contiguous()
            digest.update(str((v.dtype, tuple(v.shape))).encode())
            digest.update(v.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(value, dict):
            for key in sorted(value, key=str):
                digest.update(repr(key).encode())
                visit(value[key])
        elif isinstance(value, (list, tuple)):
            for item in value:
                visit(item)
        else:
            digest.update(repr(value).encode())

    visit(state)
    return digest.hexdigest()


def gather_object_to_rank0(value, *, world_size: int, is_rank0: bool):
    """Gather arbitrary picklable objects from every rank onto rank 0."""
    if world_size == 1:
        return [value]
    values = [None] * world_size if is_rank0 else None
    dist.gather_object(value, values, dst=0)
    return values


@torch.no_grad()
def broadcast_module(module, *, world_size: int, src: int = 0) -> None:
    """Broadcast all module parameters and buffers from ``src`` to every rank."""
    if world_size > 1:
        for value in (*module.parameters(), *module.buffers()):
            dist.broadcast(value, src=src)


class GradientReducer:
    """One fused collective per optimizer step, with a fixed active parameter set.

    The first eager warmup verifies the gradient layout on all ranks. An inactive
    encoder retains grad=None (and no optimizer state), as in the single-GPU run.
    Rank-dependent/changed layouts fail rather than silently pairing wrong grads.
    """

    def __init__(self):
        self.layout = None

    @torch.no_grad()
    def __call__(self, parameters):
        if not dist.is_initialized() or dist.get_world_size() == 1:
            return
        layout = tuple(
            (tuple(p.shape), p.dtype, p.grad is not None) for p in parameters
        )
        if self.layout is None:
            layouts = [None] * dist.get_world_size()
            dist.all_gather_object(layouts, layout)
            if any(item != layout for item in layouts):
                raise RuntimeError(
                    "gradient layout differs across official learner ranks"
                )
            self.layout = layout
        elif layout != self.layout:
            raise RuntimeError("official learner gradient layout changed after warmup")
        grads = [p.grad for p in parameters if p.grad is not None]
        # Current official models are FP32; bucket by dtype to keep this generic.
        for dtype in dict.fromkeys(g.dtype for g in grads):
            group = [g for g in grads if g.dtype == dtype]
            flat = torch.cat([g.reshape(-1) for g in group])
            dist.all_reduce(flat)
            flat.div_(dist.get_world_size())
            offset = 0
            for grad in group:
                grad.copy_(flat[offset : offset + grad.numel()].view_as(grad))
                offset += grad.numel()


__all__ = [
    "GradientReducer",
    "broadcast_module",
    "cpu_state",
    "gather_object_to_rank0",
    "parse_torchrun_env",
    "state_digest",
]
