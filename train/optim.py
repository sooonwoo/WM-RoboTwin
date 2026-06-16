"""Optimizer and learning-rate schedule construction."""

from __future__ import annotations

import math

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader


def build_optimizer_and_scheduler(
    args,
    dit: torch.nn.Module,
    train_loader: DataLoader,
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler, int, int]:
    optimizer = AdamW(
        (p for p in dit.parameters() if p.requires_grad),
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        eps=args.adam_eps,
        weight_decay=args.weight_decay,
    )

    steps_per_epoch = max(
        1, math.ceil(len(train_loader) / args.gradient_accumulation_steps)
    )
    max_train_steps = steps_per_epoch * args.num_train_epochs

    def lr_lambda(step: int) -> float:
        if step < args.lr_warmup_steps:
            return float(step + 1) / float(max(1, args.lr_warmup_steps))
        progress = (step - args.lr_warmup_steps) / max(
            1, max_train_steps - args.lr_warmup_steps
        )
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = LambdaLR(optimizer, lr_lambda=lr_lambda)
    return optimizer, scheduler, steps_per_epoch, max_train_steps


__all__ = ["build_optimizer_and_scheduler"]
