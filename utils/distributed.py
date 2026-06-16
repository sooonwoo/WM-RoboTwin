"""Distributed and reproducibility helpers."""

from __future__ import annotations

import os
import torch
import torch.distributed as dist


def setup_distributed() -> tuple[int, int, int]:
    """Initialize NCCL under torchrun, or return single-process defaults."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        world = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
    else:
        rank, world, local_rank = 0, 1, 0

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    return rank, world, local_rank


def seed_everything(seed: int, rank: int) -> None:
    torch.manual_seed(seed + rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed + rank)


def is_main(rank: int) -> bool:
    return rank == 0


def maybe_barrier() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
