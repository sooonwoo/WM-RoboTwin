"""Sigma sampling helpers for flow-matching training."""

from __future__ import annotations

import argparse

import torch


def apply_flow_shift(sigma: torch.Tensor, shift: float) -> torch.Tensor:
    if shift == 1.0:
        return sigma
    return shift * sigma / (1.0 + (shift - 1.0) * sigma)


def shifted_logit_normal(
    batch: int,
    mean: float,
    std: float,
    shift: float,
    device: torch.device,
) -> torch.Tensor:
    """Logit-normal sigma sampler with shift, shape (B,) float32 in (0, 1)."""
    u = torch.normal(mean, std, size=(batch,), device=device)
    return apply_flow_shift(torch.sigmoid(u), shift)


def shifted_beta(
    batch: int,
    alpha: float,
    beta: float,
    shift: float,
    device: torch.device,
) -> torch.Tensor:
    """Beta(alpha, beta) sigma sampler with shift, shape (B,) float32 in (0, 1)."""
    dist = torch.distributions.Beta(
        torch.tensor(float(alpha)), torch.tensor(float(beta))
    )
    sigma = dist.sample((batch,)).to(device=device, dtype=torch.float32)
    return apply_flow_shift(sigma, shift)


def shifted_uniform(
    batch: int,
    shift: float,
    device: torch.device,
) -> torch.Tensor:
    """Uniform raw sigma sampler with shift, shape (B,) float32 in (0, 1)."""
    sigma = torch.rand((batch,), device=device, dtype=torch.float32)
    return apply_flow_shift(sigma, shift)


def sample_sigmas(
    args: argparse.Namespace, batch: int, device: torch.device
) -> torch.Tensor:
    """Dispatch per-sample sigma sampling based on --sigma_sampling."""
    if args.sigma_sampling == "uniform":
        return shifted_uniform(batch, args.flow_shift, device)
    if args.sigma_sampling == "logit_normal":
        return shifted_logit_normal(
            batch,
            args.logit_mean,
            args.logit_std,
            args.flow_shift,
            device,
        )
    if args.sigma_sampling == "beta":
        return shifted_beta(
            batch,
            args.sigma_beta_alpha,
            args.sigma_beta_beta,
            args.flow_shift,
            device,
        )
    raise ValueError(f"unknown --sigma_sampling: {args.sigma_sampling!r}")


__all__ = [
    "apply_flow_shift",
    "sample_sigmas",
    "shifted_beta",
    "shifted_logit_normal",
    "shifted_uniform",
]
