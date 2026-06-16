"""Optional experiment logging helpers."""

from __future__ import annotations

from pathlib import Path

import wandb


def init_wandb(args, out_dir: Path, enabled: bool) -> bool:
    if not enabled:
        return False
    wandb.init(
        project=args.wandb_project,
        name=args.wandb_run_name,
        config=vars(args),
        dir=str(out_dir),
        resume="allow" if args.resume_from else None,
    )
    return True


def finish_wandb(enabled: bool) -> None:
    if not enabled:
        return
    wandb.finish()


def rank0_logger(rank: int):
    def log(message: str) -> None:
        if rank == 0:
            print(f"[rank0] {message}", flush=True)

    return log
