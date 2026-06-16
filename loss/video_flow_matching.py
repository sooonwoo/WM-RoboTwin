"""Video latent helpers for Wan flow-matching loss."""

from __future__ import annotations

import torch

from wan.utils.utils import masks_like


def compute_seq_len(z_shape: tuple[int, ...], patch_size: tuple[int, int, int]) -> int:
    """Token count for a latent of shape (z_dim, F', H', W') under patch_size."""
    _, frames, height, width = z_shape
    return frames * (height // patch_size[1]) * (width // patch_size[2])


def build_per_token_timestep(
    sigma: torch.Tensor,
    z_shape: tuple[int, ...],
    seq_len: int,
    patch_size: tuple[int, int, int],
    num_train_timesteps: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token timestep and frame-0 mask.

    Returns ``(timestep_token (1, seq_len), mask (z_dim, F', H', W'))``.
    The timestep is 0 at frame-0 tokens and ``sigma * num_train_timesteps``
    elsewhere, matching the inference-time WanModel call.
    """
    z_dim, frames, height, width = z_shape
    dummy = torch.ones(z_dim, frames, height, width, dtype=sigma.dtype, device=device)
    _, mask = masks_like([dummy], zero=True)
    mask = mask[0]

    timestep_value = sigma * num_train_timesteps
    sub = mask[0][:, :: patch_size[1], :: patch_size[2]]
    timestep = (sub * timestep_value).flatten()
    pad = seq_len - timestep.size(0)
    if pad > 0:
        timestep = torch.cat([timestep, timestep.new_ones(pad) * timestep_value])
    return timestep.unsqueeze(0), mask


def apply_video_flow_noise(
    z: torch.Tensor,
    epsilon: torch.Tensor,
    sigma: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    z_t = (1.0 - sigma) * z + sigma * epsilon
    return (1.0 - mask) * z + mask * z_t


def masked_video_flow_losses(
    pred: torch.Tensor,
    z: torch.Tensor,
    epsilon: torch.Tensor,
    mask: torch.Tensor,
    *,
    use_depth: bool,
    rgb_channels: int,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    target = (epsilon - z).to(pred.dtype)
    squared_error = (pred.float() - target.float()).pow(2) * mask.float()
    mask_float = mask.float()

    if use_depth:
        rgb_loss = squared_error[:rgb_channels].sum() / mask_float[
            :rgb_channels
        ].sum().clamp_min(1.0)
        depth_loss = squared_error[rgb_channels:].sum() / mask_float[
            rgb_channels:
        ].sum().clamp_min(1.0)
        return rgb_loss, depth_loss

    loss = squared_error.sum() / mask_float.sum().clamp_min(1.0)
    return loss, None


def validate_autoregressive_latent_frames(
    latent_frames: int,
    latent_frames_per_chunk: int,
) -> None:
    target_frames = latent_frames - 1
    if target_frames < latent_frames_per_chunk:
        raise ValueError(
            "autoregressive teacher forcing requires at least one "
            f"full target block: latent_frames={latent_frames}, "
            f"latent_frames_per_chunk={latent_frames_per_chunk}"
        )
    if target_frames % latent_frames_per_chunk != 0:
        raise ValueError(
            "autoregressive teacher forcing requires "
            "(latent_frames - 1) divisible by --latent_frames_per_chunk: "
            f"latent_frames={latent_frames}, "
            f"latent_frames_per_chunk={latent_frames_per_chunk}"
        )


__all__ = [
    "apply_video_flow_noise",
    "build_per_token_timestep",
    "compute_seq_len",
    "masked_video_flow_losses",
    "validate_autoregressive_latent_frames",
]
